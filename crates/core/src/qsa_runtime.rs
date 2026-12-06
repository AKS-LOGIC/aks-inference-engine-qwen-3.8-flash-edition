//! C2 runtime shape: per-step sparse selection in the protocol the kernels consume.
//!
//! `qsa` answers *which* keys a query attends to; this module turns that into the wire form:
//! a fixed-width `int32` row of positions in the **paged KV** address space, `-1` for unused
//! slots, plus `topk_length` for the growing prefix and the `attn_sink` scale. The address
//! encoding (`page * page_size + offset`) and the sink formula come from FlashMLA's sparse
//! protocol (survey §13); its kernels are SM100/SM103-only, so AKS adopts the protocol and
//! writes its own SM120A kernels.
//!
//! Everything here is host-side and deterministic, which is what makes G6 testable: the
//! selection is the part that must match the baseline bit-for-bit, not the attention math.

use crate::dsa_proto;
use crate::qsa::{self, IDX_BLOCK};

/// One step's selection for one KV head.
#[derive(Debug, Clone, PartialEq)]
pub struct Selection {
    /// Paged-KV addresses, length = the block width; `-1` marks an unused slot.
    pub indices: Vec<i32>,
    /// Valid prefix length; the kernel reads `indices[..topk_length]`.
    pub topk_length: u32,
    /// `attn_sink` in the log domain, applied as `exp(lse)/(exp(lse)+exp(sink))`.
    pub sink: Option<f64>,
    /// Page count implied by the addresses (diagnostic for the pool sizing).
    pub pages: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct RuntimeOpts {
    /// Keys the query may attend to (top-K budget).
    pub top_k: usize,
    /// KV page size in tokens; addresses are `page * page_size + offset`.
    pub page_size: usize,
    /// Sparse fast path below this many keys the selection is dense (all valid, no `-1`).
    pub dense_below: usize,
    pub sink: Option<f64>,
    pub opts: qsa::QsaOpts,
}

impl Default for RuntimeOpts {
    fn default() -> Self {
        RuntimeOpts {
            // measured from the checkpoint: index_top_k 2048, one shared index-K head
            top_k: 2048,
            page_size: 64,
            dense_below: 2051,
            sink: None,
            opts: qsa::QsaOpts::default(),
        }
    }
}

/// The width of one selection row: `min(n_kv, top_k + IDX_BLOCK - 1)`, the parity rule from
/// Strata's `qsa_parity.cpp` — the extra `IDX_BLOCK - 1` slots cover a partial trailing block.
pub fn width(n_kv: usize, top_k: usize) -> usize {
    n_kv.min(top_k + IDX_BLOCK - 1)
}

/// Select for one query over `n_kv` scored keys. `scores` is the QSA score vector (the
/// `qsa::indexer_scores` output for this head), length >= n_kv.
pub fn select_step(scores: &[f64], n_kv: usize, o: &RuntimeOpts) -> Selection {
    assert!(scores.len() >= n_kv, "scores {} < n_kv {n_kv}", scores.len());
    let w = width(n_kv, o.top_k);
    let mut indices = vec![dsa_proto::INVALID_INDEX; w];
    if n_kv == 0 {
        return Selection {
            indices,
            topk_length: 0,
            sink: o.sink,
            pages: 0,
        };
    }
    // Dense fast path: the window already fits in the row, so every position is valid and the
    // selection is the identity (the branch FlashMLA's topk_length subsumes).
    if n_kv <= o.dense_below && n_kv <= w {
        for (i, slot) in indices.iter_mut().enumerate().take(n_kv) {
            *slot = dsa_proto::encode_index(0, o.page_size, i);
        }
        return Selection {
            topk_length: n_kv as u32,
            pages: n_kv.div_ceil(o.page_size),
            sink: o.sink,
            indices,
        };
    }
    // Sparse: take the top scores in the parity's order, then map to paged addresses.
    // qsa::select applies the parity's width rule and tie order itself
    let chosen = qsa::select(scores, n_kv, o.top_k);
    for (slot, &pos) in indices.iter_mut().zip(chosen.iter()) {
        *slot = dsa_proto::encode_index(pos / o.page_size, o.page_size, pos % o.page_size);
    }
    let pages = indices
        .iter()
        .filter(|i| **i >= 0)
        .map(|i| (*i as usize) / o.page_size)
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    Selection {
        indices,
        topk_length: chosen.len() as u32,
        sink: o.sink,
        pages,
    }
}

/// Per-query index budget for a step of `n_queries` queries (the protocol's `topk_length`).
pub fn growing_topk_lengths(n_queries: usize, top_k: usize) -> Vec<u32> {
    dsa_proto::growing_topk_length(n_queries, top_k, IDX_BLOCK)
}

/// Bytes of `int32` index buffer one token needs on one QSA layer: the selection row.
/// The indexer has a **single** shared K head (`indexer_kv_heads = 1`), and parity sums the
/// per-head ReLU scores into one score vector, so 24 query heads share one row per layer.
pub fn index_bytes_per_token_layer(g: &crate::Geometry) -> usize {
    let top_k = g.indexer_blocks as usize * IDX_BLOCK;
    width(usize::MAX, top_k) * std::mem::size_of::<i32>()
}

/// Bytes per token per decode step: every QSA layer carries its own selection.
pub fn index_bytes_per_token(g: &crate::Geometry) -> usize {
    index_bytes_per_token_layer(g) * g.qsa_layers as usize
}

/// The batched allocation the kernel signature is sized against.
pub fn index_bytes_step(g: &crate::Geometry, batch: usize) -> usize {
    index_bytes_per_token(g) * batch
}

/// Apply the sink to a log-sum-exp, in the log domain (no exp/overflow round trip).
pub fn sink_scale(lse: f64, sink: f64) -> f64 {
    dsa_proto::sink_scale(lse, sink)
}

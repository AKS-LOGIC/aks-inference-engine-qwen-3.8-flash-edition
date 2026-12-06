//! The KV/index cache **contract** shared with the DSA ecosystem.
//!
//! FlashMLA (deepseek-ai, MIT, 2026.09.30) documents the kernel interface its sparse
//! attention uses; the kernels are SM100/SM103-only, so AKS cannot link them on this SM120
//! card — the *protocol* is what transfers, and matching it keeps the engine portable to
//! any DSA-style kernel:
//!
//! * `indices_in_kvcache[i][j][k] = page_block_index * page_block_size + offset_in_page`,
//!   with `-1` marking an invalid slot; the kernel then does not consult the block table.
//! * `topk_length[j]` limits how many of the selected indices query `j` attends to. This is
//!   how a growing / short-sequence budget is expressed — no separate dense pass needed.
//! * `attn_sink` adds a softmax denominator term: the output is scaled by
//!   `exp(lse) / (exp(lse) + exp(sink))`, and `lse`/`max_logits` are left alone.
//! * FP4 KV is **NVFP4**: one e4m3 scale per 16 values, payload packed 2 per byte, the
//!   even-indexed value in the low nibble — 4.5 bits per element, matching AKS's format.

use crate::Geometry;

/// Page-block sizes the paged cache uses (512 in the plan; 1 and 4 for parity fixtures,
/// as Strata's parity suite exercises).
pub fn encode_index(page: usize, page_size: usize, offset: usize) -> i32 {
    (page * page_size + offset) as i32
}

pub const INVALID_INDEX: i32 = -1;

/// Decode an `indices_in_kvcache` entry back to (page, offset).
pub fn decode_index(v: i32, page_size: usize) -> Option<(usize, usize)> {
    if v < 0 {
        return None;
    }
    Some(((v as usize) / page_size, (v as usize) % page_size))
}

/// `attn_sink` scaling: `exp(lse) / (exp(lse) + exp(sink))`, computed in the log domain so
/// large LSEs cannot overflow.
pub fn sink_scale(lse: f64, sink: f64) -> f64 {
    // 1 / (1 + exp(sink - lse))
    1.0 / (1.0 + (sink - lse).exp())
}

/// Per-query index budget. `topk_length[j] = min(topk, j + 1 + R - 1)` models a growing
/// budget (a query can never attend past its own position's block tail).
pub fn growing_topk_length(n_queries: usize, topk: usize, block: usize) -> Vec<u32> {
    (0..n_queries)
        .map(|j| (j + block).min(topk) as u32)
        .collect()
}

/// NVFP4 KV bytes per token: payload at 4 bits plus one e4m3 scale per 16 elements.
/// 4.5 bits/element exactly, the format FlashMLA calls "fp4" (288 B for a 512-dim token).
pub fn kv_bytes_per_token_nvfp4(g: &Geometry) -> u64 {
    // K and V both grow, one head_dim each, only on QSA layers
    let elems = g.qsa_layers * g.kv_heads * g.head_dim * 2;
    elems * 9 / 16
}

//! Wide-`W` (`2048`) fused prefill width constants and multi-chunk dispatch planner
//! (`prefill_dispatch.rs`).
//!
//! All legacy eager prompt-MMA / prompt-tile host split-K planners are deleted;
//! `fused_prefill` (Wide-`W` `2048`) is the sole prefill path.
//!
//! This module encodes the host-side chunking, sparse-indexer transition,
//! exact `q_win` Q-tile windowing inside `SB3_QSA_SCORES` / `idx_cand_{a,b}`
//! (mirroring `rustgpu/src/kernels/fused_st_attn_part.rs:7956-7958, 8822-8847`),
//! and KV-VMM page-backing geometry for multi-chunk `W = 2048` prefill (including
//! `54,336`-token and `262,144`-token prompts under `AGENTS = 5` concurrency).

use crate::KV_PAGE_TOKENS;

/// Wide-`W` Blackwell Tensor Core prefill chunk width (`PRE_W_MAX = 2048`).
pub const PREFILL_CHUNK_WIDE_MAX: usize = 2048;

/// Sequence-length threshold (`total_seq > 2051`) where QSA prefill switches
/// from dense causal attention to sparse Top-512 Lightning Indexer attention
/// (`rustgpu/src/kernels/fused_st_attn_part.rs:10327`).
///
/// For a `W = 2048` multi-chunk prompt starting at `pos0 = 0`:
/// - Chunk 0 (`0..2048`, `total_seq = 2048 <= 2051`): `sparse_active = false` (dense).
/// - Chunk 1 (`2048..4096`, `total_seq = 4096 > 2051`): `sparse_active = true` (sparse).
pub const QSA_SPARSE_ACTIVATION_SEQ: usize = 2_051;

/// Tokens pooled into one compressed FP8 QSA Lightning Indexer key block (`128 B/block`).
pub const QSA_INDEXER_BLOCK_TOKENS: usize = 4;

/// Top-K compressed blocks selected per query row by `select_top512_l1`.
pub const QSA_TOPK_BLOCKS: usize = 512;

/// L1 `select_top512_l1` chunk width in compressed blocks (`4,096` blocks = `16,384` tokens).
pub const QSA_IDX_CHUNK_BLOCKS: usize = 4_096;

/// `SB3_QSA_SCORES` f32 capacity (`16,777,216` f32 = `64 MiB`, `fused_st_attn_part.rs:7956`).
pub const QSA_IDX_MAX_SCORES_F32: usize = 16_777_216;

/// `idx_cand_a` u64 capacity (`2,097,152` u64 = `16 MiB`, `fused_st_attn_part.rs:7957`).
pub const QSA_IDX_MAX_CAND_A_U64: usize = 2_097_152;

/// `idx_cand_b` u64 capacity (`262,144` u64 = `2 MiB`, `fused_st_attn_part.rs:7958`).
pub const QSA_IDX_MAX_CAND_B_U64: usize = 262_144;

/// Fixed `SB3_QSA_SCORES` scratch arena bytes in `PrefillArena` (`64 MiB`).
pub const QSA_SCORES_ARENA_BYTES: usize = QSA_IDX_MAX_SCORES_F32 * 4;

/// Number of `512`-token KV-VMM pages spanned by one full `W = 2048` prefill chunk (`4` pages).
pub const PREFILL_WIDE_PAGES_PER_CHUNK: usize = PREFILL_CHUNK_WIDE_MAX / KV_PAGE_TOKENS;

/// Exact Q-row window (`q_win`) tiled by `fused_st_attn_part.rs:8822-8847` inside
/// `SB3_QSA_SCORES` (`64 MiB`), `idx_cand_a` (`16 MiB`), and `idx_cand_b` (`2 MiB`) when
/// scoring all `total_idx_blocks` compressed indexer blocks per pass.
pub const fn qsa_idx_q_win(rows: usize, total_idx_blocks: usize) -> usize {
    if rows == 0 || total_idx_blocks == 0 {
        return 0;
    }
    let n_chunks = total_idx_blocks.div_ceil(QSA_IDX_CHUNK_BLOCKS);
    let n_groups = n_chunks.div_ceil(8);
    let w_scores = QSA_IDX_MAX_SCORES_F32 / total_idx_blocks;
    let w_cand_a = if n_chunks > 1 {
        QSA_IDX_MAX_CAND_A_U64 / (n_chunks * QSA_TOPK_BLOCKS)
    } else {
        rows
    };
    let w_cand_b = if n_chunks > 8 {
        QSA_IDX_MAX_CAND_B_U64 / (n_groups * QSA_TOPK_BLOCKS)
    } else {
        rows
    };
    let m1 = if rows < w_scores { rows } else { w_scores };
    let m2 = if m1 < w_cand_a { m1 } else { w_cand_a };
    let m3 = if m2 < w_cand_b { m2 } else { w_cand_b };
    let q_win = if m3 == 0 { 1 } else { m3 };
    if q_win > 16 { q_win & !15 } else { q_win }
}

/// Host-side dispatch descriptor for one `fused_prefill` chunk launch within a
/// multi-chunk Wide-`W` prefill span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WideChunkDescriptor {
    /// Zero-based chunk ordinal inside the planned span.
    pub chunk_idx: usize,
    /// Absolute logical start position (`pos0`) for row 0 of this chunk.
    pub pos0: usize,
    /// Live token rows executed by this chunk (`1..=PREFILL_CHUNK_WIDE_MAX`).
    pub rows: usize,
    /// Cumulative sequence length after this chunk (`pos0 + rows`).
    pub total_seq: usize,
    /// Whether `total_seq > QSA_SPARSE_ACTIVATION_SEQ` (`2051`), activating the QSA
    /// sparse Lightning Indexer path in `fused_st_attn_part.rs`.
    pub sparse_active: bool,
    /// Compressed QSA indexer blocks visible to this chunk (`total_seq >> 2`).
    pub total_idx_blocks: usize,
    /// Number of `4096`-block L1 `select_top512_l1` chunks (`ceil(total_idx_blocks / 4096)`).
    pub idx_score_chunks: usize,
    /// Number of `8`-chunk L2 reduction groups (`ceil(idx_score_chunks / 8)`).
    pub idx_l2_groups: usize,
    /// Exact Q-row tile width `q_win` per `idx_score_mma_window` pass (`<= rows`, snapped
    /// down to a multiple of `16` when `> 16`, mirroring `fused_st_attn_part.rs:8839-8846`).
    pub q_win: usize,
    /// Number of sequential `q_win` passes over `rows` (`ceil(rows / q_win)`).
    pub idx_q_passes: usize,
    /// Whether `idx_cand_a` reduction scratch is required (`sparse_active && idx_score_chunks > 1`).
    pub needs_cand_a: bool,
    /// Whether `idx_cand_b` second-level reduction scratch is required (`sparse_active && idx_score_chunks > 8`).
    pub needs_cand_b: bool,
    /// First `512`-token KV-VMM page index touched by `[pos0, pos0 + rows)`.
    pub kv_page_start: usize,
    /// Exclusive end `512`-token KV-VMM page index required for `0..pos0 + rows`.
    pub kv_page_end: usize,
}

impl WideChunkDescriptor {
    /// Exact bytes written to `SB3_QSA_SCORES` per `idx_score_mma_window` Q-tile pass
    /// (`q_win * total_idx_blocks * 4 B`, always `<= QSA_SCORES_ARENA_BYTES = 64 MiB`).
    pub const fn score_window_bytes(&self) -> usize {
        if self.sparse_active {
            self.q_win * self.total_idx_blocks * 4
        } else {
            0
        }
    }

    /// Number of `512`-token KV-VMM pages covered by this chunk (`kv_page_end - kv_page_start`).
    pub const fn kv_pages_touched(&self) -> usize {
        self.kv_page_end.saturating_sub(self.kv_page_start)
    }
}

/// Validated multi-chunk Wide-`W` (`<= 2048`) host prefill dispatch plan.
///
/// Guarantees:
/// - Exact contiguous coverage of `[pos0, pos0 + delta)` with `1 <= rows <= chunk_w <= 2048`.
/// - Zero `i32` position-bank overflow (`pos0 + delta <= cslot <= i32::MAX`).
/// - Every sparse chunk's `q_win * total_idx_blocks * 4` score window fits strictly inside
///   `QSA_SCORES_ARENA_BYTES` (`64 MiB`) and `total_idx_blocks * 4 <= QSA_SCORES_ARENA_BYTES`.
/// - Exact KV-VMM page-backing range (`512`-token pages) and sparse-indexer transition index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WidePrefillPlan {
    pos0: usize,
    delta: usize,
    chunk_w: usize,
    cslot: usize,
    chunk_count: usize,
}

impl WidePrefillPlan {
    /// Construct and validate a Wide-`W` multi-chunk prefill plan for `[pos0, pos0 + delta)`.
    pub fn new(pos0: usize, delta: usize, chunk_w: usize, cslot: usize) -> Result<Self, String> {
        if delta == 0 {
            return Err("wide prefill plan: delta must be > 0".to_string());
        }
        if chunk_w == 0 || chunk_w > PREFILL_CHUNK_WIDE_MAX {
            return Err(format!(
                "wide prefill plan: chunk_w {chunk_w} outside 1..={PREFILL_CHUNK_WIDE_MAX}"
            ));
        }
        if cslot == 0 || cslot > i32::MAX as usize {
            return Err(format!(
                "wide prefill plan: cslot {cslot} outside 1..={}",
                i32::MAX
            ));
        }
        let end = pos0.checked_add(delta).ok_or_else(|| {
            format!("wide prefill plan: pos0 ({pos0}) + delta ({delta}) overflows usize")
        })?;
        if end > cslot {
            return Err(format!(
                "wide prefill plan: end position {end} exceeds slot capacity {cslot}"
            ));
        }
        let max_idx_blocks = end >> 2;
        let single_row_score_bytes = max_idx_blocks
            .checked_mul(4)
            .ok_or_else(|| "wide prefill plan: indexer score byte overflow".to_string())?;
        if single_row_score_bytes > QSA_SCORES_ARENA_BYTES {
            return Err(format!(
                "wide prefill plan: 1-row score footprint {single_row_score_bytes} B > SB3_QSA_SCORES ({QSA_SCORES_ARENA_BYTES} B)"
            ));
        }
        if end > QSA_SPARSE_ACTIVATION_SEQ {
            let last_rows = {
                let rem = delta % chunk_w;
                if rem == 0 { chunk_w } else { rem }
            };
            let q_win = qsa_idx_q_win(last_rows, max_idx_blocks);
            let win_bytes = q_win
                .checked_mul(max_idx_blocks)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| "wide prefill plan: q_win score window byte overflow".to_string())?;
            if win_bytes > QSA_SCORES_ARENA_BYTES {
                return Err(format!(
                    "wide prefill plan: q_win={q_win} * blocks={max_idx_blocks} * 4 = {win_bytes} B > SB3_QSA_SCORES ({QSA_SCORES_ARENA_BYTES} B)"
                ));
            }
        }
        let chunk_count = delta.div_ceil(chunk_w);
        Ok(Self {
            pos0,
            delta,
            chunk_w,
            cslot,
            chunk_count,
        })
    }

    pub const fn pos0(&self) -> usize {
        self.pos0
    }

    pub const fn delta(&self) -> usize {
        self.delta
    }

    pub const fn chunk_w(&self) -> usize {
        self.chunk_w
    }

    pub const fn cslot(&self) -> usize {
        self.cslot
    }

    pub const fn end_pos(&self) -> usize {
        self.pos0 + self.delta
    }

    pub const fn chunk_count(&self) -> usize {
        self.chunk_count
    }

    /// Inclusive-start / exclusive-end `512`-token KV-VMM pages required for `[pos0, pos0 + delta)`.
    pub const fn kv_vmm_page_range(&self) -> (usize, usize) {
        let start = self.pos0 / KV_PAGE_TOKENS;
        let end = (self.pos0 + self.delta).div_ceil(KV_PAGE_TOKENS);
        (start, end)
    }

    /// Total `512`-token KV-VMM pages needed to back `0..(pos0 + delta)`.
    pub const fn total_kv_vmm_pages_backed(&self) -> usize {
        (self.pos0 + self.delta).div_ceil(KV_PAGE_TOKENS)
    }

    /// Describe chunk `chunk_idx` (`0..self.chunk_count()`).
    pub const fn chunk(&self, chunk_idx: usize) -> Option<WideChunkDescriptor> {
        if chunk_idx >= self.chunk_count {
            return None;
        }
        let rel_off = chunk_idx * self.chunk_w;
        let rem = self.delta - rel_off;
        let rows = if rem < self.chunk_w { rem } else { self.chunk_w };
        let pos0 = self.pos0 + rel_off;
        let total_seq = pos0 + rows;
        let sparse_active = total_seq > QSA_SPARSE_ACTIVATION_SEQ;
        let total_idx_blocks = total_seq >> 2;
        let idx_score_chunks = total_idx_blocks.div_ceil(QSA_IDX_CHUNK_BLOCKS);
        let idx_l2_groups = idx_score_chunks.div_ceil(8);
        let q_win = if sparse_active {
            qsa_idx_q_win(rows, total_idx_blocks)
        } else {
            rows
        };
        let idx_q_passes = rows.div_ceil(q_win);
        let needs_cand_a = sparse_active && idx_score_chunks > 1;
        let needs_cand_b = sparse_active && idx_score_chunks > 8;
        let kv_page_start = pos0 / KV_PAGE_TOKENS;
        let kv_page_end = total_seq.div_ceil(KV_PAGE_TOKENS);
        Some(WideChunkDescriptor {
            chunk_idx,
            pos0,
            rows,
            total_seq,
            sparse_active,
            total_idx_blocks,
            idx_score_chunks,
            idx_l2_groups,
            q_win,
            idx_q_passes,
            needs_cand_a,
            needs_cand_b,
            kv_page_start,
            kv_page_end,
        })
    }

    /// Zero-based index of the first chunk where `sparse_active` becomes `true`, if any.
    pub fn sparse_transition_chunk(&self) -> Option<usize> {
        for i in 0..self.chunk_count {
            if let Some(c) = self.chunk(i)
                && c.sparse_active
            {
                return Some(i);
            }
        }
        None
    }

    /// Iterate all chunk descriptors in execution order without heap allocation.
    pub fn iter(&self) -> WidePrefillPlanIter {
        WidePrefillPlanIter {
            plan: *self,
            next_idx: 0,
        }
    }
}

/// Zero-allocation iterator over [`WideChunkDescriptor`]s in a [`WidePrefillPlan`].
#[derive(Debug, Clone, Copy)]
pub struct WidePrefillPlanIter {
    plan: WidePrefillPlan,
    next_idx: usize,
}

impl Iterator for WidePrefillPlanIter {
    type Item = WideChunkDescriptor;

    fn next(&mut self) -> Option<Self::Item> {
        let item = self.plan.chunk(self.next_idx)?;
        self.next_idx += 1;
        Some(item)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.plan.chunk_count.saturating_sub(self.next_idx);
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for WidePrefillPlanIter {}

const _: () = assert!(PREFILL_CHUNK_WIDE_MAX == 2048);
const _: () = assert!(PREFILL_CHUNK_WIDE_MAX.is_multiple_of(64));
const _: () = assert!(PREFILL_CHUNK_WIDE_MAX.is_multiple_of(KV_PAGE_TOKENS));
const _: () = assert!(PREFILL_WIDE_PAGES_PER_CHUNK == 4);
// 54,336-token multi-chunk boundary & exact q_win invariants:
// 26 * 2048 = 53,248 (104 VMM pages), + 1088 tail = 107 pages; 13,584 idx blocks -> q_win=1024 -> 55.64 MiB <= 64 MiB.
const _: () = assert!(54_336usize.div_ceil(PREFILL_CHUNK_WIDE_MAX) == 27);
const _: () = assert!(26 * PREFILL_CHUNK_WIDE_MAX == 53_248);
const _: () = assert!(53_248usize / KV_PAGE_TOKENS == 104);
const _: () = assert!(54_336usize.div_ceil(KV_PAGE_TOKENS) == 107);
const _: () = assert!(PREFILL_CHUNK_WIDE_MAX <= QSA_SPARSE_ACTIVATION_SEQ);
const _: () = assert!(2 * PREFILL_CHUNK_WIDE_MAX > QSA_SPARSE_ACTIVATION_SEQ);
const _: () = assert!(qsa_idx_q_win(1088, 54_336 >> 2) == 1024);
const _: () = assert!(qsa_idx_q_win(2048, 53_248 >> 2) == 1024);
const _: () = assert!(qsa_idx_q_win(2048, 53_248 >> 2) * (53_248 >> 2) * 4 <= QSA_SCORES_ARENA_BYTES);
// 262,144-token full-context exact q_win invariants:
// 128 chunks, 512 VMM pages, 65,536 idx blocks -> 16 chunks, 2 groups, q_win=256 -> 67,108,864 B == 64 MiB exact.
const _: () = assert!(262_144usize / PREFILL_CHUNK_WIDE_MAX == 128);
const _: () = assert!(262_144usize / KV_PAGE_TOKENS == 512);
const _: () = assert!((262_144usize >> 2).div_ceil(QSA_IDX_CHUNK_BLOCKS) == 16);
const _: () = assert!(qsa_idx_q_win(PREFILL_CHUNK_WIDE_MAX, 262_144 >> 2) == 256);
const _: () = assert!(
    qsa_idx_q_win(PREFILL_CHUNK_WIDE_MAX, 262_144 >> 2) * (262_144 >> 2) * 4
        == QSA_SCORES_ARENA_BYTES
);
// 1M-token context (250,000 blocks -> q_win = 64 -> 64,000,000 B <= 64 MiB).
const _: () = assert!(qsa_idx_q_win(PREFILL_CHUNK_WIDE_MAX, 1_000_000 >> 2) == 64);
const _: () = assert!(
    qsa_idx_q_win(PREFILL_CHUNK_WIDE_MAX, 1_000_000 >> 2) * (1_000_000 >> 2) * 4
        <= QSA_SCORES_ARENA_BYTES
);

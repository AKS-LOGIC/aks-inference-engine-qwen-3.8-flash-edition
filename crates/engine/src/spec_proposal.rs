//! Speculative verification column limits & fused draft slab geometry (`spec_proposal.rs`).
//!
//! Compile-time-pinned geometry constants shared across `fused_args.rs` and `native_engine.rs`.

/// Maximum verify columns in one block (matches `VERIFY_PAD_MAX = 16` in `native_engine.rs`
/// and `aks_core::capacity::VERIFY_PAD_MAX`).
pub const MAX_VERIFY_COLUMNS: usize = 16;

/// Maximum number of draft/lookup proposals in columns `1..16` (column 0 is the anchor).
pub const MAX_PROPOSAL_COLUMNS: usize = MAX_VERIFY_COLUMNS - 1;

/// Fork snapshots the resident GDN rollback scratch can hold open at once.
pub const MAX_TREE_FORK_SLOTS: usize = 8;

const _: () = assert!(MAX_TREE_FORK_SLOTS >= (MAX_VERIFY_COLUMNS - 1) / 2);

// -----------------------------------------------------------------------------
// Fused draft output slab geometry (`FUSED_DRAFT_OUT_SID` / `FUSED_DRAFT_OUT_SLOT`)
// -----------------------------------------------------------------------------

/// `ARG_STRIDE` from `CONTRACT.md` / `rustgpu/src/kernels/fused.rs`:
/// every stage owns 64 u64 slots of the one args blob.
pub const FUSED_ARG_STRIDE: usize = 64;

/// `D_MAX` from `CONTRACT.md`: highest drafter stage id + 1 (`96 * 64 = 6144` u64 = 48 KB).
pub const FUSED_D_MAX: usize = 96;

/// `D_BASE` from `CONTRACT.md`: drafter stage ids start at 64.
pub const FUSED_D_BASE: usize = 64;

/// Topmost drafter window carrying the fused draft output slab address.
pub const FUSED_DRAFT_OUT_SID: usize = FUSED_D_MAX - 1;

/// Absolute u64 slot in the args blob (`95 * 64 = 6080`) for `d_fused_draft_out`.
pub const FUSED_DRAFT_OUT_SLOT: usize = FUSED_DRAFT_OUT_SID * FUSED_ARG_STRIDE;

/// Upper bound of the draft block.
pub const FUSED_DRAFT_MAX_BLOCK: usize = 8;

/// Upper bound of prediction slots in one round: `block_size - 1`.
pub const FUSED_DRAFT_MAX_STEPS: usize = FUSED_DRAFT_MAX_BLOCK - 1;

/// Candidates kept per slot.
pub const FUSED_DRAFT_TOP_K: usize = 16;

/// Candidate-selector bilinear rank.
pub const FUSED_DRAFT_RANK: usize = 256;

/// Mask placeholder staged into draft input rows `1..B`.
pub const FUSED_DRAFT_MASK_TOKEN_ID: u32 = 248_077;

/// Shared vocabulary bound.
pub const FUSED_DRAFT_VOCAB: usize = 248_320;

/// Word offsets within the fused draft output slab (`u32` words).
pub const FUSED_DRAFT_TOKEN_WORD0: usize = 0;
pub const FUSED_DRAFT_CAND_WORD0: usize = FUSED_DRAFT_TOKEN_WORD0 + FUSED_DRAFT_MAX_BLOCK;
pub const FUSED_DRAFT_UNARY_WORD0: usize =
    FUSED_DRAFT_CAND_WORD0 + FUSED_DRAFT_MAX_STEPS * FUSED_DRAFT_TOP_K;
pub const FUSED_DRAFT_TRANS_WORD0: usize =
    FUSED_DRAFT_UNARY_WORD0 + FUSED_DRAFT_MAX_STEPS * FUSED_DRAFT_TOP_K;
pub const FUSED_DRAFT_RANK_WORD0: usize = FUSED_DRAFT_TRANS_WORD0
    + FUSED_DRAFT_MAX_STEPS.saturating_sub(1) * FUSED_DRAFT_TOP_K * FUSED_DRAFT_TOP_K;

/// Total slab size in words: `3560` words = `14,240` bytes for `B = 8`.
pub const FUSED_DRAFT_OUT_WORDS: usize =
    FUSED_DRAFT_RANK_WORD0 + FUSED_DRAFT_MAX_STEPS * FUSED_DRAFT_RANK;

/// Slab size in bytes (`3560 * 4 = 14,240` B).
pub const FUSED_DRAFT_OUT_BYTES: usize = FUSED_DRAFT_OUT_WORDS * 4;

/// Sparse `DraftTreeQ` row count (`7` draft slots / tree nodes) and width (`16` candidates).
pub const FUSED_DRAFT_TREE_Q_SLOTS: usize = FUSED_DRAFT_MAX_STEPS;
pub const FUSED_DRAFT_TREE_Q_FLOATS: usize = FUSED_DRAFT_TREE_Q_SLOTS * FUSED_DRAFT_TOP_K;

/// Word capacity of `d_selector_proj` (`K81_OUT`, word `5186`, `400 KiB`):
/// - `[0 .. 112)`: sparse `DraftTreeQ` `q_probs[7][16]` (`f32`)
/// - `[128 .. 16384)`: Phase-2 CTA Top-2/LSE stats scratch when selector writes raw logits to `d_logits`
/// - `[16384 .. 100608)`: Phase-2 per-CTA Top-16 `(val, local_idx)` partials (`7 * 376 * 16 * 2 = 84,224` words)
pub const FUSED_DRAFT_SELECTOR_PROJ_WORDS: usize = 102_400;
pub const FUSED_DRAFT_SELECTOR_STATS_OFF: usize = 128;
pub const FUSED_DRAFT_SELECTOR_TOPK_OFF: usize = 16_384;

/// Sparse proposal distribution recorded by GPU `CandidateSelector` (`7 x 16` top candidates +
/// normalized probabilities) for lossless `T > 0` speculative rejection sampling.
#[derive(Debug, Clone, PartialEq)]
pub struct DraftTreeQ {
    pub cand_ids: [[u32; FUSED_DRAFT_TOP_K]; FUSED_DRAFT_MAX_STEPS],
    pub unary_logits: [[f32; FUSED_DRAFT_TOP_K]; FUSED_DRAFT_MAX_STEPS],
    pub q_probs: [[f32; FUSED_DRAFT_TOP_K]; FUSED_DRAFT_MAX_STEPS],
}

impl DraftTreeQ {
    /// Reconstructs sparse `DraftTreeQ` from `d_fused_draft_out` (`CAND`/`UNARY`) and
    /// `d_selector_proj[0..112]` (`q_probs`).
    pub fn from_slabs(draft_out: &[u32; FUSED_DRAFT_OUT_WORDS], selector_proj: &[f32]) -> Self {
        let mut cand_ids = [[0u32; FUSED_DRAFT_TOP_K]; FUSED_DRAFT_MAX_STEPS];
        let mut unary_logits = [[0.0f32; FUSED_DRAFT_TOP_K]; FUSED_DRAFT_MAX_STEPS];
        let mut q_probs = [[0.0f32; FUSED_DRAFT_TOP_K]; FUSED_DRAFT_MAX_STEPS];
        for s in 0..FUSED_DRAFT_MAX_STEPS {
            for k in 0..FUSED_DRAFT_TOP_K {
                let off = s * FUSED_DRAFT_TOP_K + k;
                cand_ids[s][k] = draft_out[FUSED_DRAFT_CAND_WORD0 + off];
                unary_logits[s][k] = f32::from_bits(draft_out[FUSED_DRAFT_UNARY_WORD0 + off]);
                if off < selector_proj.len() {
                    q_probs[s][k] = selector_proj[off];
                }
            }
        }
        Self {
            cand_ids,
            unary_logits,
            q_probs,
        }
    }

    /// Returns the draft proposal probability `q(tok_id)` at draft slot `step` (`0.0` outside Top-16).
    #[inline]
    pub fn prob_for(&self, step: usize, tok_id: u32) -> f32 {
        if step >= FUSED_DRAFT_MAX_STEPS {
            return 0.0;
        }
        for k in 0..FUSED_DRAFT_TOP_K {
            if self.cand_ids[step][k] == tok_id {
                return self.q_probs[step][k];
            }
        }
        0.0
    }
}

/// Zero-allocation stack-resident token block for one speculative round (`len <= 8`).
/// Replaces per-round heap `Vec<u32>` allocations on the hot `run_spec_round_gpu_bridged` path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecTokenBlock {
    tokens: [u32; FUSED_DRAFT_MAX_BLOCK],
    len: usize,
}

impl SpecTokenBlock {
    #[inline(always)]
    pub const fn new() -> Self {
        Self {
            tokens: [0u32; FUSED_DRAFT_MAX_BLOCK],
            len: 0,
        }
    }

    #[inline(always)]
    pub fn from_i32_prefix(src: &[i32]) -> Self {
        let len = src.len().min(FUSED_DRAFT_MAX_BLOCK);
        let mut tokens = [0u32; FUSED_DRAFT_MAX_BLOCK];
        for (dst, &v) in tokens[..len].iter_mut().zip(&src[..len]) {
            *dst = v as u32;
        }
        Self { tokens, len }
    }

    #[inline(always)]
    pub fn from_u32_slice(src: &[u32]) -> Self {
        let len = src.len().min(FUSED_DRAFT_MAX_BLOCK);
        let mut tokens = [0u32; FUSED_DRAFT_MAX_BLOCK];
        tokens[..len].copy_from_slice(&src[..len]);
        Self { tokens, len }
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[u32] {
        &self.tokens[..self.len]
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Default for SpecTokenBlock {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl std::ops::Deref for SpecTokenBlock {
    type Target = [u32];

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<I: std::slice::SliceIndex<[u32]>> std::ops::Index<I> for SpecTokenBlock {
    type Output = I::Output;

    #[inline(always)]
    fn index(&self, index: I) -> &Self::Output {
        std::ops::Index::index(self.as_slice(), index)
    }
}

const _: () = assert!(FUSED_DRAFT_MAX_BLOCK == 8);
const _: () = assert!(FUSED_DRAFT_MAX_STEPS == 7);
const _: () = assert!(FUSED_DRAFT_TOP_K == 16);
const _: () = assert!(FUSED_DRAFT_RANK == 256);
const _: () = assert!(FUSED_DRAFT_MASK_TOKEN_ID != 0);
const _: () = assert!((FUSED_DRAFT_MASK_TOKEN_ID as usize) < FUSED_DRAFT_VOCAB);
const _: () = assert!(
    FUSED_DRAFT_TOKEN_WORD0 + FUSED_DRAFT_MAX_BLOCK == FUSED_DRAFT_CAND_WORD0
);
const _: () = assert!(
    FUSED_DRAFT_CAND_WORD0 + FUSED_DRAFT_MAX_STEPS * FUSED_DRAFT_TOP_K == FUSED_DRAFT_UNARY_WORD0
);
const _: () = assert!(
    FUSED_DRAFT_UNARY_WORD0 + FUSED_DRAFT_MAX_STEPS * FUSED_DRAFT_TOP_K == FUSED_DRAFT_TRANS_WORD0
);
const _: () = assert!(
    FUSED_DRAFT_TRANS_WORD0
        + (FUSED_DRAFT_MAX_STEPS - 1) * FUSED_DRAFT_TOP_K * FUSED_DRAFT_TOP_K
        == FUSED_DRAFT_RANK_WORD0
);
const _: () = assert!(
    FUSED_DRAFT_RANK_WORD0 + FUSED_DRAFT_MAX_STEPS * FUSED_DRAFT_RANK == FUSED_DRAFT_OUT_WORDS
);
const _: () = assert!(FUSED_DRAFT_OUT_WORDS == 3560);

/// Frozen-width fused verify window anchors (cross-checked against `verify_m4.rs`
/// by `tools/v10_count.py`).
pub mod wide_bank {
    use super::MAX_VERIFY_COLUMNS;

    /// Mirror of `verify_m4::wide_window::WIDE_ROWS`.
    pub const WIDE_VERIFY_ROWS: usize = 64;

    /// Mirror of `verify_m4::wide_window::WIDE_ROWS_PER_CTA`.
    pub const WIDE_ROWS_PER_CTA: usize = 8;

    /// Byte stride between consecutive rows of the mask bank.
    pub const MASK_ROW_STRIDE_BYTES: usize = 8;

    /// Byte stride for `u32` banks (tokens, parents-as-i32, rope).
    pub const WORD_ROW_STRIDE_BYTES: usize = 4;

    const _: () = assert!(WIDE_VERIFY_ROWS == 64);
    const _: () = assert!(WIDE_VERIFY_ROWS.is_multiple_of(WIDE_ROWS_PER_CTA));
    const _: () = assert!(MAX_VERIFY_COLUMNS < 32);
    const _: () = assert!(MAX_VERIFY_COLUMNS < WIDE_VERIFY_ROWS);
}

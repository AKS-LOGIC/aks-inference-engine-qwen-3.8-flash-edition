//! DFlash 2 Forward Buffers, Context KV Hooks & Fused Staging (`dflash2_forward.rs`).
//!
//! Owns the per-session device scratch & 2048-slot context KV ring buffers,
//! target `lm_head` vocabulary slicing, prefill context-KV commit hooks, and
//! fused draft round input staging for `incoai/Qwen3.8-Flash-Next-DFlash2`.

use anyhow::Result;
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr, PinnedHostSlice};
use std::sync::Arc;

use crate::draft_vocab::DraftVocab;

// -----------------------------------------------------------------------------
// Canonical Architectural Constants (`incoai/Qwen3.8-Flash-Next-DFlash2`)
// -----------------------------------------------------------------------------

pub const DFLASH2_NUM_LAYERS: usize = 5;
pub const DFLASH2_HIDDEN_SIZE: usize = 2560;
pub const DFLASH2_NUM_Q_HEADS: usize = 32;
pub const DFLASH2_NUM_KV_HEADS: usize = 8;
pub const DFLASH2_HEAD_DIM: usize = 128;
pub const DFLASH2_Q_DIM: usize = DFLASH2_NUM_Q_HEADS * DFLASH2_HEAD_DIM; // 4096
pub const DFLASH2_KV_DIM: usize = DFLASH2_NUM_KV_HEADS * DFLASH2_HEAD_DIM; // 1024
pub const DFLASH2_INTERMEDIATE_SIZE: usize = 7680;
pub const DFLASH2_NUM_TAPS: usize = 5;
pub const DFLASH2_TARGET_LAYERS: [usize; 5] = [5, 15, 25, 35, 45];
pub const DFLASH2_FEATURE_DIM: usize = DFLASH2_NUM_TAPS * DFLASH2_HIDDEN_SIZE; // 12800
pub const DFLASH2_CONV_KERNEL_SIZE: usize = 2;
pub const DFLASH2_CONV_GROUP_SIZE: usize = 16;
pub const DFLASH2_CONV_NUM_GROUPS: usize = DFLASH2_HIDDEN_SIZE / DFLASH2_CONV_GROUP_SIZE; // 160
pub const DFLASH2_CONV_PROJ_DIM: usize = 2 * DFLASH2_CONV_KERNEL_SIZE * DFLASH2_CONV_NUM_GROUPS; // 640
pub const DFLASH2_CONV_STAGE_COEF_DIM: usize = DFLASH2_CONV_PROJ_DIM / 2; // 320
pub const DFLASH2_SLIDING_WINDOW: usize = 2048;
pub const DFLASH2_ROPE_THETA: f32 = 10000.0;
pub const DFLASH2_RMS_NORM_EPS: f32 = 1e-6;
pub const DFLASH2_DEFAULT_BLOCK_SIZE: usize = 8;
pub const DFLASH2_MASK_TOKEN_ID: u32 = 248_077;
pub const DFLASH2_VOCAB_SIZE: usize = 248_320;
pub const DFLASH2_SELECTOR_RANK: usize = 256;
pub const DFLASH2_SELECTOR_TOP_K: usize = 16;
pub const DFLASH2_HC_STREAMS: usize = 4;
pub const DFLASH2_HC_DIM: usize = DFLASH2_HC_STREAMS * DFLASH2_HIDDEN_SIZE; // 10240

const _: () = assert!(
    DFLASH2_NUM_LAYERS == 5
        && DFLASH2_HIDDEN_SIZE == 2560
        && DFLASH2_Q_DIM == 4096
        && DFLASH2_KV_DIM == 1024
        && DFLASH2_FEATURE_DIM == 12800
        && DFLASH2_CONV_PROJ_DIM == 640
        && DFLASH2_CONV_STAGE_COEF_DIM == 320
        && DFLASH2_SLIDING_WINDOW == 2048
        && DFLASH2_HC_DIM == 10240
);

// -----------------------------------------------------------------------------
// Pure CPU Geometry & Planning Helpers
// -----------------------------------------------------------------------------

/// Lightweight runtime configuration for a DFlash 2 forward pass.
#[derive(Debug, Clone, PartialEq)]
pub struct DFlash2ForwardConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub block_size: usize,
    pub sliding_window: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub mask_token_id: u32,
    pub vocab_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub target_layer_ids: [usize; 5],
}

impl Default for DFlash2ForwardConfig {
    fn default() -> Self {
        Self {
            hidden_size: DFLASH2_HIDDEN_SIZE,
            num_layers: DFLASH2_NUM_LAYERS,
            num_q_heads: DFLASH2_NUM_Q_HEADS,
            num_kv_heads: DFLASH2_NUM_KV_HEADS,
            head_dim: DFLASH2_HEAD_DIM,
            intermediate_size: DFLASH2_INTERMEDIATE_SIZE,
            block_size: DFLASH2_DEFAULT_BLOCK_SIZE,
            sliding_window: DFLASH2_SLIDING_WINDOW,
            rope_theta: DFLASH2_ROPE_THETA,
            rms_norm_eps: DFLASH2_RMS_NORM_EPS,
            mask_token_id: DFLASH2_MASK_TOKEN_ID,
            vocab_size: DFLASH2_VOCAB_SIZE,
            selector_rank: DFLASH2_SELECTOR_RANK,
            selector_top_k: DFLASH2_SELECTOR_TOP_K,
            target_layer_ids: DFLASH2_TARGET_LAYERS,
        }
    }
}

impl DFlash2ForwardConfig {
    #[inline]
    pub fn num_draft_slots(&self) -> usize {
        self.block_size.saturating_sub(1)
    }
}

/// Window-94 device ABI slot carrying optional `AKS_DRAFT_MARGIN_MIN` (`f32::to_bits()`; `0` = off).
/// Mirrors `rustgpu/src/kernels/fused_draft.rs::W94_DRAFT_MARGIN_MIN`.
pub const W94_DRAFT_MARGIN_MIN: usize = 94 * 64 + 58; // 6074
/// Window-94 device ABI slot carrying optional 64 B [`DraftMarginTelemetry`] output pointer.
/// Mirrors `rustgpu/src/kernels/fused_draft.rs::W94_DRAFT_MARGIN_TELEM_PTR`.
pub const W94_DRAFT_MARGIN_TELEM_PTR: usize = 94 * 64 + 59; // 6075
/// Canonical solo speculative verify width (`8` nodes) required when `SPEC_FLAG_TREE2_VERIFY` is armed.
pub const TREE2_VERIFY_WIDTH: usize = crate::fused_args_draft::TREE2_VERIFY_WIDTH;
/// Number of persistent resident CTAs (`FUSED_CTAS`) striding `d_logits` CTA partial planes.
pub const DRAFT_MARGIN_TELEM_CTAS: usize = 376;
/// Number of `f32` words per draft slot written at `d_logits + 5 * nt * 376 + row * 8`.
pub const DRAFT_MARGIN_TELEM_ROW_WORDS: usize = 8;

/// Exact 64-byte GPU -> host logit-margin confidence summary written by the winning CTA's Warp 0
/// in `fused_st_dq_lm_head::finalize_draft_margin_telemetry_warp0`.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DraftMarginTelemetry {
    pub margins: [f32; 8],
    pub nt: u32,
    pub conf_w: u32,
    pub rec_w: u32,
    pub pass_mask: u32,
    pub min_margin: f32,
    pub mean_margin: f32,
    pub margin_min: f32,
    pub top1_mass_min: f32,
}

const _: () = assert!(
    W94_DRAFT_MARGIN_MIN == 6074
        && W94_DRAFT_MARGIN_TELEM_PTR == 6075
        && W94_DRAFT_MARGIN_TELEM_PTR < crate::fused_args_draft::W94_TREE2_PACKED_MASK_WORD
        && crate::fused_args_draft::W94_TREE2_WIN_PATH_PTR_WORD
            < crate::fused_args_draft::D_DRAFT_OUT_START
        && TREE2_VERIFY_WIDTH == 8
        && std::mem::size_of::<DraftMarginTelemetry>() == 64
        && std::mem::align_of::<DraftMarginTelemetry>() == 64
);

/// Zero-alloc fill of `[anchor_tok, mask_token_id, ..., mask_token_id]` into a caller slice.
#[inline]
pub fn fill_draft_block_ids(out: &mut [i32], anchor_tok: u32, mask_token_id: u32) {
    if let Some((first, rest)) = out.split_first_mut() {
        *first = anchor_tok as i32;
        rest.fill(mask_token_id as i32);
    }
}

/// Builds the input block token IDs `[anchor_tok, mask_token_id, ..., mask_token_id]`.
pub fn build_draft_block_ids(anchor_tok: u32, block_size: usize, mask_token_id: u32) -> Vec<i32> {
    let mut ids = vec![mask_token_id as i32; block_size];
    if !ids.is_empty() {
        ids[0] = anchor_tok as i32;
    }
    ids
}

/// Computes `(ctx_pos_base, n_ctx, ring_tail)` over a ring buffer of capacity `sliding_window`
/// holding `total_ctx_tokens` committed prefix tokens `[0..total_ctx_tokens)`.
#[inline]
pub fn dflash2_ctx_window_layout(
    total_ctx_tokens: usize,
    sliding_window: usize,
) -> (i64, usize, usize) {
    if sliding_window == 0 || total_ctx_tokens == 0 {
        return (0, 0, 0);
    }
    if total_ctx_tokens <= sliding_window {
        (0, total_ctx_tokens, 0)
    } else {
        let ctx_pos_base = (total_ctx_tokens - sliding_window) as i64;
        let ring_tail = total_ctx_tokens % sliding_window;
        (ctx_pos_base, sliding_window, ring_tail)
    }
}

/// Computes `(ctx_pos_base, n_ctx, ring_tail)` when the drafter context ring
/// is only populated starting at `ctx_valid_from`.
#[inline]
pub fn dflash2_ctx_window_layout_valid(
    total_ctx_tokens: usize,
    sliding_window: usize,
    ctx_valid_from: usize,
) -> (i64, usize, usize) {
    let valid_avail = total_ctx_tokens.saturating_sub(ctx_valid_from);
    if sliding_window == 0 {
        return (total_ctx_tokens as i64, 0, 0);
    }
    if valid_avail == 0 {
        return (total_ctx_tokens as i64, 0, total_ctx_tokens % sliding_window);
    }
    if valid_avail <= sliding_window {
        let ctx_pos_base = ctx_valid_from as i64;
        let ring_tail = ctx_valid_from % sliding_window;
        (ctx_pos_base, valid_avail, ring_tail)
    } else {
        dflash2_ctx_window_layout(total_ctx_tokens, sliding_window)
    }
}

/// Multi-session DFlash2 context-ring VRAM allocation policy (`MULTISESS_BATCH_ABI_CONTRACT.md` §3.4).
#[inline]
pub const fn dflash2_ctx_ring_slots_for_agents(agents: usize) -> usize {
    if agents <= 5 {
        agents
    } else {
        4
    }
}

/// Returns `true` iff session slot `slot_idx` under `agents` concurrent sessions should
/// allocate full `[sliding_window, 1024]` FP32 DFlash2 context KV rings (`false` = `[2]` sentinel).
#[inline]
pub const fn dflash2_ctx_ring_slot_policy(agents: usize, slot_idx: usize) -> bool {
    slot_idx < dflash2_ctx_ring_slots_for_agents(agents)
}

/// Computes the `d_taps` / `d_ctx_hidden` row capacity (`max_chunk`) for a session slot:
/// - Resident full-ring slots (`full_rings == true`, slots `0..5` for `agents <= 5` or `0..4`
///   for `agents > 5`) size up to `PREFILL_CHUNK_WIDE_MAX` (`2048`, `120 MiB/slot`) so `2048`-tok
///   prefill runs in ONE single `W = 2048` pass + ONE `fused_draft_ctx` pass under `AKS_SPEC=1`.
/// - Pooled sentinel slots (`full_rings == false`) stay compact at `block_size.max(16)`.
#[inline]
pub const fn dflash2_max_chunk_for_slot(
    max_chunk: usize,
    block_size: usize,
    full_rings: bool,
) -> usize {
    let b = if block_size > 0 { block_size } else { 1 };
    if full_rings {
        let wide = crate::prefill_plan::PREFILL_CHUNK_WIDE_MAX;
        let m = if max_chunk > wide { max_chunk } else { wide };
        if m > b { m } else { b }
    } else if b > 16 {
        b
    } else {
        16
    }
}

/// Optional host-RAM snapshot of a session's DFlash2 sliding-window context KV rings.
#[derive(Clone)]
pub struct DFlash2CtxSnapshot {
    pub win: usize,
    pub ctx_len: usize,
    pub ctx_valid_from: usize,
    pub rows_captured: usize,
    pub k_rings: Vec<Vec<f32>>,
    pub v_rings: Vec<Vec<f32>>,
}

impl DFlash2CtxSnapshot {
    pub fn host_bytes(&self) -> usize {
        let k_bytes: usize = self
            .k_rings
            .iter()
            .map(|v| v.len() * std::mem::size_of::<f32>())
            .sum();
        let v_bytes: usize = self
            .v_rings
            .iter()
            .map(|v| v.len() * std::mem::size_of::<f32>())
            .sum();
        k_bytes + v_bytes
    }
}

/// Device ring pointers + validity metadata for async Tier-L2 pinned D2H/H2D
/// snapshot/restore of a session slot's DFlash2 sliding-window context KV rings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftCtxTransferDesc {
    pub win: usize,
    pub ctx_len: usize,
    pub ctx_valid_from: usize,
    pub rows_captured: usize,
    pub k_ptrs: Vec<u64>,
    pub v_ptrs: Vec<u64>,
}

impl DraftCtxTransferDesc {
    #[inline]
    pub fn num_layers(&self) -> usize {
        self.k_ptrs.len().min(self.v_ptrs.len())
    }

    #[inline]
    pub fn per_ring_bytes(&self) -> usize {
        self.rows_captured
            .saturating_mul(DFLASH2_KV_DIM)
            .saturating_mul(std::mem::size_of::<f32>())
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.per_ring_bytes()
            .saturating_mul(self.num_layers())
            .saturating_mul(2)
    }

    #[inline]
    pub fn has_valid_rows(&self) -> bool {
        self.rows_captured > 0
            && self.rows_captured <= self.win
            && self.ctx_valid_from < self.ctx_len
            && !self.k_ptrs.is_empty()
            && self.k_ptrs.len() == self.v_ptrs.len()
            && self.k_ptrs.iter().all(|&p| p != 0)
            && self.v_ptrs.iter().all(|&p| p != 0)
    }
}

/// Builds the 32-byte `[n_ctx, ctx_pos_base, blk_pos_base, ring_tail]` metadata quad.
#[inline]
pub fn build_draft_meta(
    total_ctx_tokens: usize,
    sliding_window: usize,
    blk_pos_base: usize,
) -> [i64; 4] {
    let (ctx_pos_base, n_ctx, ring_tail) =
        dflash2_ctx_window_layout(total_ctx_tokens, sliding_window);
    [
        n_ctx as i64,
        ctx_pos_base,
        blk_pos_base as i64,
        ring_tail as i64,
    ]
}

/// Variant of [`build_draft_meta`] honoring `ctx_valid_from`.
#[inline]
pub fn build_draft_meta_valid(
    total_ctx_tokens: usize,
    sliding_window: usize,
    ctx_valid_from: usize,
    blk_pos_base: usize,
) -> [i64; 4] {
    let (ctx_pos_base, n_ctx, ring_tail) =
        dflash2_ctx_window_layout_valid(total_ctx_tokens, sliding_window, ctx_valid_from);
    [
        n_ctx as i64,
        ctx_pos_base,
        blk_pos_base as i64,
        ring_tail as i64,
    ]
}

/// Computes the exact subslice `(local_start, local_len)` of a prefill chunk
/// `[chunk_pos .. chunk_pos + chunk_len)` that falls inside the tail `sliding_window`
/// of a prompt of length `total_prompt_len`.
#[inline]
pub fn prefill_chunk_window_slice(
    chunk_pos: usize,
    chunk_len: usize,
    total_prompt_len: usize,
    sliding_window: usize,
) -> Option<(usize, usize)> {
    if chunk_len == 0 || sliding_window == 0 {
        return None;
    }
    let window_start = total_prompt_len.saturating_sub(sliding_window);
    let chunk_end = chunk_pos.saturating_add(chunk_len);
    if chunk_end <= window_start {
        return None;
    }
    let keep_start = chunk_pos.max(window_start);
    let local_start = keep_start - chunk_pos;
    let local_len = chunk_end - keep_start;
    Some((local_start, local_len))
}

// -----------------------------------------------------------------------------
// Native MXFP8 Target Head Slicing for Draft Vocabulary
// -----------------------------------------------------------------------------

/// GPU-resident sliced native MXFP8 target `lm_head`, scale buffer, and `local_to_global` LUT.
pub struct SlicedTargetHeadGpu {
    pub lm_head: CudaSlice<u8>,
    pub lm_head_s: Option<CudaSlice<u8>>,
    pub d_local_to_global: CudaSlice<u32>,
    pub head_fp8: bool,
    pub head_vocab: usize,
    pub dram_reduction_pct: f64,
}

/// Slices host-resident native MXFP8 target `lm_head` (`F8_E4M3`) + `lm_head.weight_scale`
/// (`UE8M0/32`) down to the `DraftVocab` subset and uploads the contiguous rows (plus
/// `local_to_global` LUT) to GPU.
pub fn slice_target_head_for_draft_vocab(
    stream: &Arc<CudaStream>,
    draft_vocab: &DraftVocab,
    full_weights_host: &[u8],
    full_scales_host: &[u8],
    hidden: usize,
) -> Result<SlicedTargetHeadGpu> {
    let sliced = draft_vocab
        .slice_fp8_head(
            full_weights_host,
            full_scales_host,
            hidden,
            crate::draft_vocab::FP8_SCALE_GROUP,
            crate::draft_vocab::HEAD_CTA_TILE,
        )
        .map_err(|e| anyhow::anyhow!("DraftVocab::slice_fp8_head failed: {e}"))?;
    let dram_reduction_pct = sliced.geometry.dram_reduction_fraction() * 100.0;
    let mut d_head = crate::graph_cache::alloc_zeros::<u8>(stream, sliced.weights.len())?;
    let mut d_head_s = crate::graph_cache::alloc_zeros::<u8>(stream, sliced.scales.len())?;
    let mut d_local_to_global =
        crate::graph_cache::alloc_zeros::<u32>(stream, sliced.local_to_global.len())?;
    stream.memcpy_htod(&sliced.weights, &mut d_head)?;
    stream.memcpy_htod(&sliced.scales, &mut d_head_s)?;
    stream.memcpy_htod(&sliced.local_to_global, &mut d_local_to_global)?;
    Ok(SlicedTargetHeadGpu {
        lm_head: d_head,
        lm_head_s: Some(d_head_s),
        d_local_to_global,
        head_fp8: true,
        head_vocab: sliced.geometry.logical_vocab,
        dram_reduction_pct,
    })
}

// -----------------------------------------------------------------------------
// Per-Session Device Scratch & Context KV Ring Buffers
// -----------------------------------------------------------------------------

/// Cached raw CUDA device addresses of all per-session drafter buffers, populated once at
/// allocation time so `rebind_draft_session_blob` executes zero `device_ptr(stream)` CUDA
/// driver calls on prefill chunks, round 0, chunk transitions, or multi-session switches.
#[derive(Debug, Clone, Copy)]
pub struct DraftSessionCachedPtrs {
    pub d_taps: u64,
    pub d_ctx_hidden: u64,
    pub d_block_ids: u64,
    pub d_draft_ids: u64,
    pub d_embed_hc: u64,
    pub d_residual: u64,
    pub d_h_norm: u64,
    pub d_h_conv: u64,
    pub d_h_tmp: u64,
    pub d_conv_coef: u64,
    pub d_q_blk: u64,
    pub d_k_blk: u64,
    pub d_v_blk: u64,
    pub d_attn_out: u64,
    pub d_mlp_act: u64,
    pub d_selector_proj: u64,
    pub d_logits: u64,
    pub d_draft_meta: u64,
    pub ctx_k_ring: [u64; DFLASH2_NUM_LAYERS],
    pub ctx_v_ring: [u64; DFLASH2_NUM_LAYERS],
    pub ctx_k_lin: [u64; DFLASH2_NUM_LAYERS],
    pub ctx_v_lin: [u64; DFLASH2_NUM_LAYERS],
    pub part_vals: u64,
    pub part_idx: u64,
}

/// Per-session device scratch + 2048-slot context KV ring buffers for DFlash 2.
pub struct DFlash2ForwardBuffers {
    pub config: DFlash2ForwardConfig,
    /// Maximum prefill/append chunk width supported by `d_taps`/`d_ctx_hidden`.
    pub max_chunk: usize,
    /// Target taps for current token or chunk: `[max_chunk, 12800]` f32.
    pub d_taps: CudaSlice<f32>,
    /// Projected context hidden states: `[max_chunk, 2560]` f32.
    pub d_ctx_hidden: CudaSlice<f32>,
    /// Per-layer context K ring buffer: `5 x [sliding_window, 1024]` f32.
    pub d_ctx_k_ring: Vec<CudaSlice<f32>>,
    /// Per-layer context V ring buffer: `5 x [sliding_window, 1024]` f32.
    pub d_ctx_v_ring: Vec<CudaSlice<f32>>,
    /// Unused linear twin K/V slots retained as 8 B sentinels for `DraftSources`.
    pub d_ctx_k_lin: Vec<CudaSlice<f32>>,
    pub d_ctx_v_lin: Vec<CudaSlice<f32>>,
    /// Input token IDs for `[anchor, MASK x (B-1)]`: `[B]` i32 (Tier-0D L2 arena).
    pub d_block_ids_i32: crate::graph_cache::DevBuf<i32>,
    /// Output token IDs `[anchor, draft_1..draft_{B-1}]`: `[B]` u32 (Tier-0D L2 arena).
    pub d_draft_ids: crate::graph_cache::DevBuf<u32>,
    /// Scratch for `embed_batch`'s 4-stream HC output: `[B, 4, 2560]` f32 (Tier-0D L2 arena).
    pub d_embed_hc: crate::graph_cache::DevBuf<f32>,
    /// Residual stream `[B, 2560]` f32 (Tier-0D L2 arena).
    pub d_residual: crate::graph_cache::DevBuf<f32>,
    /// Normalized activation `[B, 2560]` f32 (Tier-0D L2 arena).
    pub d_h_norm: crate::graph_cache::DevBuf<f32>,
    /// Conv output staging `[B, 2560]` f32 (Tier-0D L2 arena).
    pub d_h_conv: crate::graph_cache::DevBuf<f32>,
    /// Sublayer projection output staging `[B, 2560]` f32 (Tier-0D L2 arena).
    pub d_h_tmp: crate::graph_cache::DevBuf<f32>,
    /// Dynamic conv finish coefficient staging `[B, 320]` f32 (Tier-0D L2 arena).
    pub d_conv_coef: crate::graph_cache::DevBuf<f32>,
    /// Block Q `[B, 4096]` f32 (Tier-0D L2 arena).
    pub d_q_blk: crate::graph_cache::DevBuf<f32>,
    /// Block K `[B, 1024]` f32 (Tier-0D L2 arena).
    pub d_k_blk: crate::graph_cache::DevBuf<f32>,
    /// Block V `[B, 1024]` f32 (Tier-0D L2 arena).
    pub d_v_blk: crate::graph_cache::DevBuf<f32>,
    /// Attention output `[B, 4096]` f32 (Tier-0D L2 arena).
    pub d_attn_out: crate::graph_cache::DevBuf<f32>,
    /// SwiGLU activation buffer `[B, 7680]` f32 (Tier-0D L2 arena).
    pub d_mlp_act: crate::graph_cache::DevBuf<f32>,
    /// Candidate-selector output & Phase-2 Top-16/stats scratch (`FUSED_DRAFT_SELECTOR_PROJ_WORDS`
    /// f32s = 400 KiB: `[0..112)` holds sparse `DraftTreeQ`, `[128..100608)` holds LM-head stats/Top-16).
    pub d_selector_proj: crate::graph_cache::DevBuf<f32>,
    /// Target LM-head logits over prediction slots `[B-1, head_vocab]` f32.
    pub d_logits: CudaSlice<f32>,
    /// Split-vocab head reduction partial values `[B-1, 64]` f32 (Tier-0D L2 arena).
    pub d_head_part_vals: crate::graph_cache::DevBuf<f32>,
    /// Split-vocab head reduction partial indices `[B-1, 64]` i32 (Tier-0D L2 arena).
    pub d_head_part_idx: crate::graph_cache::DevBuf<i32>,
    /// Device-resident `[n_ctx, ctx_pos_base, blk_pos_base, ring_tail]` quad (`[4]` i64).
    pub d_draft_meta: crate::graph_cache::DevBuf<i64>,
    /// Pinned host staging for `[anchor, MASK x (B-1)]` (`[B]` i32).
    pub h_block_ids_i32: PinnedHostSlice<i32>,
    /// Pinned host staging for `[anchor, MASK x (B-1)]` (`[B]` u32).
    pub h_draft_ids: PinnedHostSlice<u32>,
    /// Pinned host staging for `[n_ctx, ctx_pos_base, blk_pos_base, ring_tail]` (`[4]` i64).
    pub h_draft_meta: PinnedHostSlice<i64>,
    /// Pinned host staging (`64` f32 = `256 B`) for zero-alloc GPU logit-margin telemetry readback.
    _h_margin_telem: PinnedHostSlice<f32>,
    h_block_ids_ptr: usize,
    h_draft_ids_ptr: usize,
    h_draft_meta_ptr: usize,
    h_margin_telem_ptr: usize,
    /// `true` once `d_block_ids_i32[1..block_size]` on device holds `mask_token_id` so steady-state
    /// neural rounds only patch the 4-byte anchor `d_block_ids_i32[0]` instead of re-filling `[1..b]`.
    block_ids_masks_synced: bool,
    /// Round counter read by `native_engine.rs`.
    pub draft_rounds: u64,
    /// Draft block size for the current round (`<= config.block_size`).
    pub draft_block: usize,
    /// Number of committed context tokens currently populated in `d_ctx_k_ring` / `d_ctx_v_ring`.
    pub ctx_len: usize,
    /// Per-session armed prefill ctx-KV commit.
    pub pending_ctx_commit: Option<DraftCtxCommit>,
    /// Earliest prompt position present in `d_ctx_k_ring` / `d_ctx_v_ring`.
    pub ctx_valid_from: usize,
    /// Boot-cached raw CUDA device pointers for all 39 per-session buffers.
    pub cached_ptrs: DraftSessionCachedPtrs,
}

impl DFlash2ForwardBuffers {
    pub fn allocate_with_arena_slot(
        stream: &Arc<CudaStream>,
        config: &DFlash2ForwardConfig,
        max_chunk: usize,
        head_vocab: usize,
        mut hot: Option<&mut crate::graph_cache::HotArena>,
        full_rings: bool,
    ) -> Result<Self> {
        let b = config.block_size.max(1);
        let h = config.hidden_size;
        let w = config.sliding_window;
        let mc = dflash2_max_chunk_for_slot(max_chunk, b, full_rings);
        let draft_slots = config.num_draft_slots().max(1);

        // B14 boot guard: refuse AKS_GRAPH when set to anything other than unset or "0".
        let aks_graph = std::env::var("AKS_GRAPH").unwrap_or_default();
        let aks_graph = aks_graph.trim();
        anyhow::ensure!(
            aks_graph.is_empty() || aks_graph == "0",
            "[fused] LADDER GUARD tag=AKS_FUSED_DRAFT_GRAPH_STATE site=draft_graph_state verdict=REFUSE \
             — AKS_FUSED=1 refuses arm=DRAFT captured-graph replay: \
             AKS_GRAPH={aks_graph} asks for the removed captured `mode::DRAFT` graph; \
             unset AKS_GRAPH (or set AKS_GRAPH=0) to boot the fused draft program."
        );
        validate_draft_env_guards()?;

        let mut d_ctx_k_ring = Vec::with_capacity(config.num_layers);
        let mut d_ctx_v_ring = Vec::with_capacity(config.num_layers);
        let mut d_ctx_k_lin = Vec::with_capacity(config.num_layers);
        let mut d_ctx_v_lin = Vec::with_capacity(config.num_layers);
        let ring_elems = if full_rings { w * DFLASH2_KV_DIM } else { 2 };
        for _ in 0..config.num_layers {
            d_ctx_k_ring.push(crate::graph_cache::alloc_zeros::<f32>(stream, ring_elems)?);
            d_ctx_v_ring.push(crate::graph_cache::alloc_zeros::<f32>(stream, ring_elems)?);
            d_ctx_k_lin.push(crate::graph_cache::alloc_zeros::<f32>(stream, 2)?);
            d_ctx_v_lin.push(crate::graph_cache::alloc_zeros::<f32>(stream, 2)?);
        }

        let ctx = stream.context();
        let mut h_block_ids_i32 = unsafe { ctx.alloc_pinned::<i32>(b)? };
        {
            let slice = h_block_ids_i32.as_mut_slice()?;
            slice[0] = 0;
            slice[1..b].fill(config.mask_token_id as i32);
        }
        let mut h_draft_ids = unsafe { ctx.alloc_pinned::<u32>(b)? };
        {
            let slice = h_draft_ids.as_mut_slice()?;
            slice[0] = 0;
            slice[1..b].fill(config.mask_token_id);
        }
        let h_draft_meta = unsafe { ctx.alloc_pinned::<i64>(4)? };
        let h_margin_telem =
            unsafe { ctx.alloc_pinned::<f32>(8 * DRAFT_MARGIN_TELEM_ROW_WORDS)? };
        let h_block_ids_ptr = h_block_ids_i32.as_slice()?.as_ptr() as usize;
        let h_draft_ids_ptr = h_draft_ids.as_slice()?.as_ptr() as usize;
        let h_draft_meta_ptr = h_draft_meta.as_slice()?.as_ptr() as usize;
        let h_margin_telem_ptr = h_margin_telem.as_slice()?.as_ptr() as usize;

        let d_taps = crate::graph_cache::alloc_zeros::<f32>(stream, mc * DFLASH2_FEATURE_DIM)?;
        let d_ctx_hidden = crate::graph_cache::alloc_zeros::<f32>(stream, mc * h)?;
        let d_block_ids_i32 =
            crate::graph_cache::DevBuf::alloc_or_carve(stream, hot.as_deref_mut(), b)?;
        let d_draft_ids =
            crate::graph_cache::DevBuf::alloc_or_carve(stream, hot.as_deref_mut(), b)?;
        let d_embed_hc = crate::graph_cache::DevBuf::alloc_or_carve(
            stream,
            hot.as_deref_mut(),
            b * DFLASH2_HC_DIM,
        )?;
        let d_residual =
            crate::graph_cache::DevBuf::alloc_or_carve(stream, hot.as_deref_mut(), b * h)?;
        let d_h_norm =
            crate::graph_cache::DevBuf::alloc_or_carve(stream, hot.as_deref_mut(), b * h)?;
        let d_h_conv =
            crate::graph_cache::DevBuf::alloc_or_carve(stream, hot.as_deref_mut(), b * h)?;
        let d_h_tmp =
            crate::graph_cache::DevBuf::alloc_or_carve(stream, hot.as_deref_mut(), b * h)?;
        let d_conv_coef = crate::graph_cache::DevBuf::alloc_or_carve(
            stream,
            hot.as_deref_mut(),
            b * DFLASH2_CONV_STAGE_COEF_DIM,
        )?;
        let d_q_blk = crate::graph_cache::DevBuf::alloc_or_carve(
            stream,
            hot.as_deref_mut(),
            b * DFLASH2_Q_DIM,
        )?;
        let d_k_blk = crate::graph_cache::DevBuf::alloc_or_carve(
            stream,
            hot.as_deref_mut(),
            b * DFLASH2_KV_DIM,
        )?;
        let d_v_blk = crate::graph_cache::DevBuf::alloc_or_carve(
            stream,
            hot.as_deref_mut(),
            b * DFLASH2_KV_DIM,
        )?;
        let d_attn_out = crate::graph_cache::DevBuf::alloc_or_carve(
            stream,
            hot.as_deref_mut(),
            b * DFLASH2_Q_DIM,
        )?;
        let d_mlp_act = crate::graph_cache::DevBuf::alloc_or_carve(
            stream,
            hot.as_deref_mut(),
            b * config.intermediate_size,
        )?;
        // CandidateSelector `DraftTreeQ` (`[0..112)`) + Phase-2 CTA stats/Top-16 scratch (`400 KiB`,
        // allocated directly in VRAM via `None` so it never displaces L2-hot arena slices).
        let d_selector_proj = crate::graph_cache::DevBuf::alloc_or_carve(
            stream,
            None,
            crate::spec_proposal::FUSED_DRAFT_SELECTOR_PROJ_WORDS,
        )?;
        let d_logits = crate::graph_cache::alloc_zeros::<f32>(stream, draft_slots * head_vocab)?;
        let d_head_part_vals = crate::graph_cache::DevBuf::alloc_or_carve(
            stream,
            hot.as_deref_mut(),
            draft_slots * 64,
        )?;
        let d_head_part_idx = crate::graph_cache::DevBuf::alloc_or_carve(
            stream,
            hot.as_deref_mut(),
            draft_slots * 64,
        )?;
        let d_draft_meta = crate::graph_cache::DevBuf::alloc_or_carve(stream, hot, 4)?;

        let cached_ptrs = {
            use cudarc::driver::DevicePtr as _;
            let pf = |s: &dyn cudarc::driver::DevicePtr<f32>| s.device_ptr(stream).0;
            let mut ctx_k_ring = [0u64; DFLASH2_NUM_LAYERS];
            let mut ctx_v_ring = [0u64; DFLASH2_NUM_LAYERS];
            let mut ctx_k_lin = [0u64; DFLASH2_NUM_LAYERS];
            let mut ctx_v_lin = [0u64; DFLASH2_NUM_LAYERS];
            let nl = d_ctx_k_ring.len().min(DFLASH2_NUM_LAYERS);
            for l in 0..nl {
                ctx_k_ring[l] = pf(&d_ctx_k_ring[l]);
                ctx_v_ring[l] = pf(&d_ctx_v_ring[l]);
                ctx_k_lin[l] = pf(&d_ctx_k_lin[l]);
                ctx_v_lin[l] = pf(&d_ctx_v_lin[l]);
            }
            DraftSessionCachedPtrs {
                d_taps: pf(&d_taps),
                d_ctx_hidden: pf(&d_ctx_hidden),
                d_block_ids: d_block_ids_i32.device_ptr(stream).0,
                d_draft_ids: d_draft_ids.device_ptr(stream).0,
                d_embed_hc: pf(&d_embed_hc),
                d_residual: pf(&d_residual),
                d_h_norm: pf(&d_h_norm),
                d_h_conv: pf(&d_h_conv),
                d_h_tmp: pf(&d_h_tmp),
                d_conv_coef: pf(&d_conv_coef),
                d_q_blk: pf(&d_q_blk),
                d_k_blk: pf(&d_k_blk),
                d_v_blk: pf(&d_v_blk),
                d_attn_out: pf(&d_attn_out),
                d_mlp_act: pf(&d_mlp_act),
                d_selector_proj: pf(&d_selector_proj),
                d_logits: pf(&d_logits),
                d_draft_meta: d_draft_meta.device_ptr(stream).0,
                ctx_k_ring,
                ctx_v_ring,
                ctx_k_lin,
                ctx_v_lin,
                part_vals: pf(&d_head_part_vals),
                part_idx: d_head_part_idx.device_ptr(stream).0,
            }
        };

        Ok(Self {
            config: config.clone(),
            max_chunk: mc,
            d_taps,
            d_ctx_hidden,
            d_ctx_k_ring,
            d_ctx_v_ring,
            d_ctx_k_lin,
            d_ctx_v_lin,
            d_block_ids_i32,
            d_draft_ids,
            d_embed_hc,
            d_residual,
            d_h_norm,
            d_h_conv,
            d_h_tmp,
            d_conv_coef,
            d_q_blk,
            d_k_blk,
            d_v_blk,
            d_attn_out,
            d_mlp_act,
            d_selector_proj,
            d_logits,
            d_head_part_vals,
            d_head_part_idx,
            d_draft_meta,
            h_block_ids_i32,
            h_draft_ids,
            h_draft_meta,
            _h_margin_telem: h_margin_telem,
            h_block_ids_ptr,
            h_draft_ids_ptr,
            h_draft_meta_ptr,
            h_margin_telem_ptr,
            block_ids_masks_synced: false,
            draft_rounds: 0,
            draft_block: config.block_size.max(2),
            ctx_len: 0,
            pending_ctx_commit: None,
            ctx_valid_from: 0,
            cached_ptrs,
        })
    }

    /// Stage `[anchor_tok, MASK, ...]` and optional `[n_ctx, ctx_pos_base, blk_pos_base, ring_tail]`
    /// into pre-allocated pinned buffers and enqueue async H2D copies onto `stream`.
    /// Uses boot-cached raw device pointers (`0` `device_ptr_mut` calls) and elides redundant
    /// `MASK` refills + `[1..b]` H2D payload bytes once `d_block_ids_i32[1..b]` is clean on GPU.
    unsafe fn stage_round_inputs(
        &mut self,
        stream: &Arc<CudaStream>,
        anchor_tok: u32,
        meta: Option<[i64; 4]>,
    ) -> Result<()> {
        let b = self.config.block_size.max(1);
        let cu = stream.cu_stream();
        unsafe {
            let block_ids = std::slice::from_raw_parts_mut(self.h_block_ids_ptr as *mut i32, b);
            block_ids[0] = anchor_tok as i32;
            let block_copy_len = if self.block_ids_masks_synced {
                1
            } else {
                if b > 1 {
                    block_ids[1..b].fill(self.config.mask_token_id as i32);
                }
                b
            };
            cudarc::driver::result::memcpy_htod_async(
                self.cached_ptrs.d_block_ids,
                &block_ids[..block_copy_len],
                cu,
            )?;
            self.block_ids_masks_synced = true;

            let draft_ids = std::slice::from_raw_parts_mut(self.h_draft_ids_ptr as *mut u32, b);
            draft_ids[0] = anchor_tok;
            cudarc::driver::result::memcpy_htod_async(
                self.cached_ptrs.d_draft_ids,
                &draft_ids[..1],
                cu,
            )?;

            if let Some(m) = meta {
                let meta_buf = std::slice::from_raw_parts_mut(self.h_draft_meta_ptr as *mut i64, 4);
                meta_buf.copy_from_slice(&m);
                cudarc::driver::result::memcpy_htod_async(
                    self.cached_ptrs.d_draft_meta,
                    meta_buf,
                    cu,
                )?;
            }
        }
        Ok(())
    }

    /// Stage `[anchor_tok, copy_toks...]` into `d_block_ids_i32` for a `CopyIndex`-bypassed
    /// fused speculative round. When `meta` is `None` (preceding round ran
    /// `SPEC_FLAG_GPU_SPEC_ADVANCE`), only the `<= 32 B` `d_block_ids_i32[0..width]` H2D patch
    /// is enqueued (leaving GPU-advanced `d_draft_ids[0]` and `d_draft_meta[0..4]` intact).
    unsafe fn stage_copy_index_inputs(
        &mut self,
        stream: &Arc<CudaStream>,
        anchor_tok: u32,
        copy_toks: &[u32],
        meta: Option<[i64; 4]>,
    ) -> Result<()> {
        let b = self.config.block_size.max(1);
        let width = (1 + copy_toks.len()).clamp(1, b);
        let cu = stream.cu_stream();
        // CopyIndex overwrites `d_block_ids_i32[1..width]`, so next neural round must restore MASKs.
        self.block_ids_masks_synced = false;
        unsafe {
            let block_ids = std::slice::from_raw_parts_mut(self.h_block_ids_ptr as *mut i32, b);
            block_ids[0] = anchor_tok as i32;
            for (i, &tok) in copy_toks.iter().take(width.saturating_sub(1)).enumerate() {
                block_ids[1 + i] = tok as i32;
            }
            if width < b {
                block_ids[width..b].fill(self.config.mask_token_id as i32);
            }
            cudarc::driver::result::memcpy_htod_async(
                self.cached_ptrs.d_block_ids,
                &block_ids[..width],
                cu,
            )?;
            if let Some(m) = meta {
                let draft_ids = std::slice::from_raw_parts_mut(self.h_draft_ids_ptr as *mut u32, b);
                draft_ids[0] = anchor_tok;
                cudarc::driver::result::memcpy_htod_async(
                    self.cached_ptrs.d_draft_ids,
                    &draft_ids[..1],
                    cu,
                )?;
                let meta_buf = std::slice::from_raw_parts_mut(self.h_draft_meta_ptr as *mut i64, 4);
                meta_buf.copy_from_slice(&m);
                cudarc::driver::result::memcpy_htod_async(
                    self.cached_ptrs.d_draft_meta,
                    meta_buf,
                    cu,
                )?;
            }
        }
        Ok(())
    }

    /// Enqueue a zero-alloc, zero-sync async D2H copy (`<= 256 B`) of the GPU-computed per-slot
    /// logit-margin & EVICT telemetry rows at `d_logits + 5 * nt * 376` into `h_margin_telem`.
    /// Callers piggyback this copy on their existing round stream sync, then call
    /// [`Self::decode_staged_margin_telemetry`].
    ///
    /// # Safety
    /// `self` and its pinned `h_margin_telem` host buffer must outlive all work enqueued on
    /// `stream`, and no concurrent reader/writer may alias `h_margin_telem` before stream sync.
    pub unsafe fn enqueue_margin_telemetry_readback(
        &self,
        stream: &Arc<CudaStream>,
        nt: usize,
    ) -> Result<usize> {
        let nt_eff = nt.min(8);
        if nt_eff == 0 {
            return Ok(0);
        }
        let base_elems = 5 * nt * DRAFT_MARGIN_TELEM_CTAS;
        let count_elems = nt_eff * DRAFT_MARGIN_TELEM_ROW_WORDS;
        anyhow::ensure!(
            base_elems + count_elems <= self.d_logits.len(),
            "enqueue_margin_telemetry_readback: telemetry slice {}..{} escapes d_logits len {}",
            base_elems,
            base_elems + count_elems,
            self.d_logits.len()
        );
        let src_ptr = self.cached_ptrs.d_logits + (base_elems * std::mem::size_of::<f32>()) as u64;
        let cu = stream.cu_stream();
        unsafe {
            let dst = std::slice::from_raw_parts_mut(
                self.h_margin_telem_ptr as *mut f32,
                count_elems,
            );
            cudarc::driver::result::memcpy_dtoh_async(dst, src_ptr, cu)?;
        }
        Ok(nt_eff)
    }

    /// Decode the pinned telemetry rows staged by [`Self::enqueue_margin_telemetry_readback`]
    /// after stream completion (`0` heap allocations), returning `(DraftMarginTelemetry, top1_masses)`.
    ///
    /// # Safety
    /// The stream on which [`Self::enqueue_margin_telemetry_readback`] was issued must have
    /// synchronized so no DMA write into `h_margin_telem` is still in flight.
    pub unsafe fn decode_staged_margin_telemetry(
        &self,
        nt: usize,
    ) -> (DraftMarginTelemetry, [f32; 8]) {
        let nt_eff = nt.min(8);
        let count_elems = nt_eff * DRAFT_MARGIN_TELEM_ROW_WORDS;
        let rows = unsafe {
            std::slice::from_raw_parts(self.h_margin_telem_ptr as *const f32, count_elems)
        };
        let margin_min = draft_margin_min().unwrap_or(0.0);
        decode_draft_margin_telemetry_rows(rows, nt_eff, margin_min)
    }

    /// Compute the adapted next-round verify width `W` from GPU logit-margin telemetry,
    /// combining `EvictCalibParams` and `AKS_DRAFT_MARGIN_MIN` with zero heap allocations.
    #[inline]
    pub fn recommend_next_width_from_telemetry(
        &self,
        telem: &DraftMarginTelemetry,
        top1_masses: &[f32],
        params: &crate::fused_args_draft::EvictCalibParams,
        max_allowed: usize,
    ) -> usize {
        let nt_eff = (telem.nt as usize).min(7).min(top1_masses.len());
        if nt_eff == 0 {
            return max_allowed.clamp(1, self.config.block_size.min(8));
        }
        select_adaptive_verify_width(
            &top1_masses[..nt_eff],
            &telem.margins[..nt_eff],
            params,
            max_allowed.min(self.config.block_size),
        )
    }

    /// Mode-aware variant of [`Self::recommend_next_width_from_telemetry`] honoring Wave-6
    /// `SPEC_FLAG_TREE2_VERIFY` (`1 << 8`) alongside `SPEC_FLAG_GPU_SPEC_ADVANCE` (`1 << 6`)
    /// and `W94_DRAFT_MARGIN_*`:
    /// - Solo Tree-2 rounds (`tree2_mode_active(spec_mode_flags)`) require width `8`
    ///   (`TREE2_VERIFY_WIDTH`) whenever `max_allowed >= 8 && self.config.block_size >= 8`,
    ///   preventing EVICT/margin clamping from shrinking the canonical 8-node tree.
    /// - Linear and `CopyIndex` rounds preserve existing EVICT + `AKS_DRAFT_MARGIN_MIN`
    ///   adaptive width selection verbatim.
    #[inline]
    pub fn recommend_next_width_for_mode(
        &self,
        telem: &DraftMarginTelemetry,
        top1_masses: &[f32],
        params: &crate::fused_args_draft::EvictCalibParams,
        max_allowed: usize,
        spec_mode_flags: u64,
    ) -> usize {
        let cap = max_allowed.min(self.config.block_size);
        if tree2_mode_active(spec_mode_flags) && cap >= TREE2_VERIFY_WIDTH {
            return TREE2_VERIFY_WIDTH;
        }
        self.recommend_next_width_from_telemetry(telem, top1_masses, params, max_allowed)
    }

    /// Enqueue async `cuMemsetD8Async` zeroing across all per-session GPU draft buffers
    /// (context rings, taps, hidden/block scratch, logits, head reduction partials, and
    /// device staging/metadata) so stale state never leaks across requests (`#1291` #1).
    pub fn zero_gpu_buffers(&mut self, stream: &Arc<CudaStream>) -> Result<()> {
        stream.memset_zeros(&mut self.d_taps)?;
        stream.memset_zeros(&mut self.d_ctx_hidden)?;
        for s in &mut self.d_ctx_k_ring {
            stream.memset_zeros(s)?;
        }
        for s in &mut self.d_ctx_v_ring {
            stream.memset_zeros(s)?;
        }
        for s in &mut self.d_ctx_k_lin {
            stream.memset_zeros(s)?;
        }
        for s in &mut self.d_ctx_v_lin {
            stream.memset_zeros(s)?;
        }
        stream.memset_zeros(&mut self.d_block_ids_i32)?;
        stream.memset_zeros(&mut self.d_draft_ids)?;
        stream.memset_zeros(&mut self.d_embed_hc)?;
        stream.memset_zeros(&mut self.d_residual)?;
        stream.memset_zeros(&mut self.d_h_norm)?;
        stream.memset_zeros(&mut self.d_h_conv)?;
        stream.memset_zeros(&mut self.d_h_tmp)?;
        stream.memset_zeros(&mut self.d_conv_coef)?;
        stream.memset_zeros(&mut self.d_q_blk)?;
        stream.memset_zeros(&mut self.d_k_blk)?;
        stream.memset_zeros(&mut self.d_v_blk)?;
        stream.memset_zeros(&mut self.d_attn_out)?;
        stream.memset_zeros(&mut self.d_mlp_act)?;
        stream.memset_zeros(&mut self.d_selector_proj)?;
        stream.memset_zeros(&mut self.d_logits)?;
        stream.memset_zeros(&mut self.d_head_part_vals)?;
        stream.memset_zeros(&mut self.d_head_part_idx)?;
        stream.memset_zeros(&mut self.d_draft_meta)?;
        self.block_ids_masks_synced = false;
        Ok(())
    }

    /// Reads back the sparse `DraftTreeQ` (`7 x 16` floats) from `d_selector_proj[0..112]`
    /// paired with `CAND`/`UNARY` from `d_fused_draft_out`.
    ///
    /// # Safety
    /// `stream` must be synchronized or ordered after the draft round writing `d_selector_proj`.
    pub unsafe fn read_draft_tree_q(
        &self,
        stream: &Arc<CudaStream>,
        draft_out_slab: &[u32; crate::spec_proposal::FUSED_DRAFT_OUT_WORDS],
    ) -> Result<crate::spec_proposal::DraftTreeQ> {
        let n = crate::spec_proposal::FUSED_DRAFT_TREE_Q_FLOATS.min(self.d_selector_proj.len());
        let mut q_host = vec![0.0f32; n];
        stream.memcpy_dtoh(&self.d_selector_proj.slice(0..n), &mut q_host)?;
        Ok(crate::spec_proposal::DraftTreeQ::from_slabs(
            draft_out_slab,
            &q_host,
        ))
    }

    /// Mark `d_block_ids_i32[1..b]` dirty (e.g., after multi-agent batched drafting packs
    /// multi-session anchor/mask IDs into slot 0) so the next single-session round restores MASKs.
    #[inline]
    pub fn mark_block_ids_dirty(&mut self) {
        self.block_ids_masks_synced = false;
    }

    pub fn reset_context(&mut self, stream: &Arc<CudaStream>) -> Result<()> {
        self.ctx_len = 0;
        self.ctx_valid_from = 0;
        self.pending_ctx_commit = None;
        self.zero_gpu_buffers(stream)
    }

    pub fn reset_context_from(&mut self, valid_from: usize) {
        self.ctx_len = valid_from;
        self.ctx_valid_from = valid_from;
        self.pending_ctx_commit = None;
    }

    /// Advance host-tracked `ctx_len` after verified decode tokens commit to the sliding ring,
    /// keeping `ctx_valid_from` clamped inside `[new_ctx_len.saturating_sub(win), new_ctx_len]`.
    #[inline]
    pub fn advance_ctx_len(&mut self, new_ctx_len: usize) {
        let win = self.config.sliding_window;
        self.ctx_len = new_ctx_len;
        if win > 0 {
            self.ctx_valid_from = self
                .ctx_valid_from
                .max(new_ctx_len.saturating_sub(win))
                .min(new_ctx_len);
        } else {
            self.ctx_valid_from = new_ctx_len;
        }
    }

    /// Returns `true` iff this session slot owns full `[sliding_window, 1024]` FP32
    /// DFlash2 context KV rings (as opposed to `[2]`-f32 VRAM-pooled sentinel slices).
    #[inline]
    pub fn has_full_ctx_rings(&self) -> bool {
        let need = self.config.sliding_window.saturating_mul(DFLASH2_KV_DIM);
        need > 0
            && self.d_ctx_k_ring.len() == self.config.num_layers
            && self.d_ctx_v_ring.len() == self.config.num_layers
            && self.d_ctx_k_ring.iter().all(|s| s.len() >= need && s.len() > 2)
            && self.d_ctx_v_ring.iter().all(|s| s.len() >= need && s.len() > 2)
    }

    /// Resynchronize drafter context-ring validity after plain/batched decode steps.
    #[inline]
    pub fn sync_after_plain_steps(&mut self, new_pos: usize) {
        if self.ctx_len < new_pos {
            self.reset_context_from(new_pos);
        }
    }

    #[inline]
    pub fn pending_ctx_commit(&self) -> Option<DraftCtxCommit> {
        self.pending_ctx_commit
    }

    #[inline]
    pub fn take_pending_ctx_commit(&mut self) -> Option<DraftCtxCommit> {
        self.pending_ctx_commit.take()
    }

    #[inline]
    pub fn arm_pending_ctx_commit(&mut self, commit: DraftCtxCommit) {
        self.pending_ctx_commit = Some(commit);
    }

    /// Snapshot the active window rows `[0 .. min(pos_end, win))` across all 5 draft layers.
    ///
    /// # Safety
    /// `stream` must be ordered after any prior kernel writes to `self.d_ctx_{k,v}_ring` and
    /// share the same CUDA context as `self`.
    pub unsafe fn snapshot_context(
        &self,
        stream: &Arc<CudaStream>,
        pos_end: usize,
    ) -> Result<DFlash2CtxSnapshot> {
        anyhow::ensure!(
            self.has_full_ctx_rings(),
            "dflash2 snapshot_context refused: session slot holds sentinel [2] ctx rings (full_rings=false)"
        );
        let win = self.config.sliding_window;
        let valid_from = if self.ctx_len >= pos_end {
            self.ctx_valid_from
                .max(self.ctx_len.saturating_sub(win))
                .min(pos_end)
        } else {
            pos_end
        };
        let rows_captured = if valid_from < pos_end {
            pos_end.min(win)
        } else {
            0
        };
        let elems = rows_captured * DFLASH2_KV_DIM;
        let mut k_rings = Vec::with_capacity(self.d_ctx_k_ring.len());
        let mut v_rings = Vec::with_capacity(self.d_ctx_v_ring.len());
        if elems > 0 {
            for (kr, vr) in self.d_ctx_k_ring.iter().zip(self.d_ctx_v_ring.iter()) {
                let mut hk = vec![0.0f32; elems];
                let mut hv = vec![0.0f32; elems];
                stream.memcpy_dtoh(&kr.slice(0..elems), &mut hk)?;
                stream.memcpy_dtoh(&vr.slice(0..elems), &mut hv)?;
                k_rings.push(hk);
                v_rings.push(hv);
            }
        }
        Ok(DFlash2CtxSnapshot {
            win,
            ctx_len: pos_end,
            ctx_valid_from: valid_from,
            rows_captured,
            k_rings,
            v_rings,
        })
    }

    /// Restore a previously captured DFlash2 sliding-window context tail onto `stream`.
    ///
    /// # Safety
    /// `stream` must belong to the CUDA context owning `self.d_ctx_{k,v}_ring` and have no
    /// overlapping un-synchronized reads/writes to those rings.
    pub unsafe fn restore_context(
        &mut self,
        stream: &Arc<CudaStream>,
        snap: &DFlash2CtxSnapshot,
    ) -> Result<()> {
        anyhow::ensure!(
            self.has_full_ctx_rings(),
            "dflash2 restore_context refused: session slot holds sentinel [2] ctx rings (full_rings=false)"
        );
        let elems = snap.rows_captured * DFLASH2_KV_DIM;
        if elems > 0 {
            anyhow::ensure!(
                snap.win == self.config.sliding_window
                    && snap.k_rings.len() == self.d_ctx_k_ring.len()
                    && snap.v_rings.len() == self.d_ctx_v_ring.len(),
                "dflash2 ctx snapshot geometry mismatch: snap(win={}, layers={}) vs live(win={}, layers={})",
                snap.win,
                snap.k_rings.len(),
                self.config.sliding_window,
                self.d_ctx_k_ring.len(),
            );
            for ((hk, hv), (kr, vr)) in snap
                .k_rings
                .iter()
                .zip(snap.v_rings.iter())
                .zip(self.d_ctx_k_ring.iter_mut().zip(self.d_ctx_v_ring.iter_mut()))
            {
                anyhow::ensure!(
                    hk.len() == elems
                        && hv.len() == elems
                        && kr.len() >= elems
                        && vr.len() >= elems,
                    "dflash2 ctx snapshot element mismatch: expected {elems} elems"
                );
                stream.memcpy_htod(hk, &mut kr.slice_mut(0..elems))?;
                stream.memcpy_htod(hv, &mut vr.slice_mut(0..elems))?;
            }
        }
        self.ctx_len = snap.ctx_len;
        self.ctx_valid_from = snap.ctx_valid_from.min(snap.ctx_len);
        self.pending_ctx_commit = None;
        Ok(())
    }

    /// Return device ring pointers and validity metadata for async Tier-L2 pinned snapshot
    /// or restore of this session slot's DFlash2 sliding-window context KV rings.
    ///
    /// Returns `None` for sentinel (`!has_full_ctx_rings()`) slots. For full-ring slots,
    /// `k_ptrs`/`v_ptrs` are always populated (even when `rows_captured == 0` on a fresh
    /// destination slot about to receive an async H2D restore).
    pub fn ctx_ring_ptrs_and_meta(
        &self,
        stream: &Arc<CudaStream>,
        pos_end: usize,
    ) -> Option<DraftCtxTransferDesc> {
        if !self.has_full_ctx_rings() {
            return None;
        }
        let win = self.config.sliding_window;
        let valid_from = if self.ctx_len >= pos_end {
            self.ctx_valid_from
                .max(self.ctx_len.saturating_sub(win))
                .min(pos_end)
        } else {
            pos_end
        };
        let rows_captured = if valid_from < pos_end {
            pos_end.min(win)
        } else {
            0
        };
        let nl = self.d_ctx_k_ring.len().min(self.d_ctx_v_ring.len());
        let (k_ptrs, v_ptrs) = if nl <= DFLASH2_NUM_LAYERS {
            (
                self.cached_ptrs.ctx_k_ring[..nl].to_vec(),
                self.cached_ptrs.ctx_v_ring[..nl].to_vec(),
            )
        } else {
            let k_ptrs: Vec<u64> = self
                .d_ctx_k_ring
                .iter()
                .map(|s| s.device_ptr(stream).0)
                .collect();
            let v_ptrs: Vec<u64> = self
                .d_ctx_v_ring
                .iter()
                .map(|s| s.device_ptr(stream).0)
                .collect();
            (k_ptrs, v_ptrs)
        };
        Some(DraftCtxTransferDesc {
            win,
            ctx_len: pos_end,
            ctx_valid_from: valid_from,
            rows_captured,
            k_ptrs,
            v_ptrs,
        })
    }

    /// Apply DFlash2 context-ring validity metadata after an async Tier-L2 H2D restore retires.
    #[inline]
    pub fn apply_restored_context_meta(&mut self, ctx_len: usize, ctx_valid_from: usize) {
        self.ctx_len = ctx_len;
        self.ctx_valid_from = ctx_valid_from.min(ctx_len);
        self.pending_ctx_commit = None;
    }
}

// -----------------------------------------------------------------------------
// Prefill Context-KV Commit Hook
// -----------------------------------------------------------------------------

#[inline]
fn draft_ctx_debug_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("AKS_DRAFT_CTX_DEBUG")
            .map(|v| {
                let s = v.trim();
                !s.is_empty() && s != "0" && !s.eq_ignore_ascii_case("false")
            })
            .unwrap_or(false)
    })
}

fn append_ctx_hidden_to_kv_rings(
    bufs: &mut DFlash2ForwardBuffers,
    n_tokens: usize,
    pos_base: usize,
) -> Result<()> {
    anyhow::ensure!(
        n_tokens > 0,
        "AKS_FUSED=1 refuses arm=DRAFT site=append_ctx_hidden_to_kv_rings pos_base {pos_base}: \
         zero-row ctx-KV commit refused"
    );
    anyhow::ensure!(
        n_tokens <= bufs.max_chunk,
        "AKS_FUSED=1 refuses arm=DRAFT site=append_ctx_hidden_to_kv_rings pos_base {pos_base}: \
         rows {n_tokens} exceeds d_taps/d_ctx_hidden capacity max_chunk {}",
        bufs.max_chunk
    );
    anyhow::ensure!(
        bufs.has_full_ctx_rings(),
        "AKS_FUSED=1 refuses arm=DRAFT site=append_ctx_hidden_to_kv_rings pos_base {pos_base}: \
         session slot does not own full sliding-window ctx KV rings"
    );
    let win = bufs.config.sliding_window;
    anyhow::ensure!(
        win > 0,
        "AKS_FUSED=1 refuses arm=DRAFT site=append_ctx_hidden_to_kv_rings: sliding_window == 0"
    );
    crate::fused_args_draft::set_draft_prefill_commit(n_tokens as u64, pos_base as i64)?;
    if bufs.ctx_len < pos_base || pos_base < bufs.ctx_valid_from {
        bufs.ctx_valid_from = pos_base;
    }
    let new_ctx_len = pos_base + n_tokens;
    bufs.ctx_len = new_ctx_len;
    bufs.ctx_valid_from = bufs
        .ctx_valid_from
        .max(new_ctx_len.saturating_sub(win))
        .min(new_ctx_len);
    let (ctx_pos_base, n_ctx, ring_tail) =
        dflash2_ctx_window_layout_valid(new_ctx_len, win, bufs.ctx_valid_from);
    bufs.arm_pending_ctx_commit(DraftCtxCommit {
        pos_base,
        rows: n_tokens,
        win,
        ctx_pos_base,
        n_ctx,
        ring_tail,
    });
    if draft_ctx_debug_enabled() {
        eprintln!(
            "[fused] tag=AKS_FUSED_DRAFT_CTX_KV_APPEND site=append_ctx_hidden_to_kv_rings verdict=ARMED arm=DRAFT rows={n_tokens} positions={pos_base}..{new_ctx_len} win={win} valid_from={} layout=(ctx_pos_base {ctx_pos_base}, n_ctx {n_ctx}, ring_tail {ring_tail})",
            bufs.ctx_valid_from,
        );
    }
    Ok(())
}

/// Prefill hook: arms fused prompt-chunk rows `[chunk_pos .. chunk_pos + chunk_len)` into
/// DFlash 2's 2048-slot sliding-window context KV.
pub fn launch_dflash2_prefill_context_hook(
    bufs: &mut DFlash2ForwardBuffers,
    chunk_pos: usize,
    chunk_len: usize,
    total_prompt_len: usize,
) -> Result<()> {
    let win = bufs.config.sliding_window;
    let scope = prefill_ctx_scope(chunk_pos, chunk_len, total_prompt_len, win)?;
    let chunk_end = chunk_pos + chunk_len;
    if let Some(prior) = bufs.pending_ctx_commit()
        && prior.rows > 0
    {
        eprintln!(
            "[fused] LADDER GUARD tag=AKS_FUSED_DRAFT_CTX_KV_APPEND site=launch_dflash2_prefill_context_hook verdict=REFUSE arm=DRAFT why=armed commit for rows {}..{} of a {total_prompt_len}-row prompt was never drained before chunk {chunk_pos}..{chunk_end}",
            prior.pos_base,
            prior.pos_base + prior.rows,
        );
        anyhow::bail!(
            "AKS_FUSED=1 refuses arm=DRAFT site=launch_dflash2_prefill_context_hook: the ctx-KV \
             commit armed for prompt rows {}..{} of {total_prompt_len} was still undrained when \
             chunk {chunk_pos}..{chunk_end} arrived — drain buf.take_pending_ctx_commit() and \
             launch fused_draft_ctx before staging the next chunk",
            prior.pos_base,
            prior.pos_base + prior.rows,
        );
    }
    match scope {
        PrefillCtxScope::OutsideWindow { ctx_base, ctx_end } => {
            if draft_ctx_debug_enabled() {
                eprintln!(
                    "[fused] tag=AKS_FUSED_DRAFT_CTX_KV_APPEND site=launch_dflash2_prefill_context_hook verdict=VERIFIED_NOOP arm=DRAFT rows_not_committed={chunk_len} chunk={chunk_pos}..{chunk_end} attended_window={ctx_base}..{ctx_end} win={win}",
                );
            }
            Ok(())
        }
        PrefillCtxScope::InWindow {
            local_start,
            local_len,
        } => append_ctx_hidden_to_kv_rings(bufs, local_len, chunk_pos + local_start),
    }
}

/// One fused prefill-time ctx-KV commit published to `fused_args_draft` and awaiting launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftCtxCommit {
    pub pos_base: usize,
    pub rows: usize,
    pub win: usize,
    pub ctx_pos_base: i64,
    pub n_ctx: usize,
    pub ring_tail: usize,
}

enum PrefillCtxScope {
    InWindow { local_start: usize, local_len: usize },
    OutsideWindow { ctx_base: i64, ctx_end: i64 },
}

fn prefill_ctx_scope(
    chunk_pos: usize,
    chunk_len: usize,
    total_prompt_len: usize,
    win: usize,
) -> Result<PrefillCtxScope> {
    anyhow::ensure!(
        chunk_len > 0,
        "AKS_FUSED=1 refuses arm=DRAFT site=prefill_ctx_scope: chunk_len == 0 at pos {chunk_pos} of \
         a {total_prompt_len}-row prompt"
    );
    anyhow::ensure!(
        win > 0,
        "AKS_FUSED=1 refuses arm=DRAFT site=prefill_ctx_scope: sliding_window == 0"
    );
    if let Some((local_start, local_len)) =
        prefill_chunk_window_slice(chunk_pos, chunk_len, total_prompt_len, win)
    {
        anyhow::ensure!(
            local_len > 0 && local_len <= chunk_len && local_start + local_len <= chunk_len,
            "AKS_FUSED=1 refuses arm=DRAFT site=prefill_ctx_scope: window slice {local_start} + \
             {local_len} escapes chunk {chunk_pos}..{}",
            chunk_pos + chunk_len
        );
        Ok(PrefillCtxScope::InWindow {
            local_start,
            local_len,
        })
    } else {
        let (ctx_base, n_ctx, _ring_tail) = dflash2_ctx_window_layout(total_prompt_len, win);
        Ok(PrefillCtxScope::OutsideWindow {
            ctx_base,
            ctx_end: ctx_base + n_ctx as i64,
        })
    }
}

// -----------------------------------------------------------------------------
// Fused Draft Round Staging & Guarded Env Probes
// -----------------------------------------------------------------------------

/// Read-only `AKS_DRAFT_PROF` environment probe (preserved for `noopt_guard` inventory).
pub fn draft_prof_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("AKS_DRAFT_PROF").is_ok())
}

/// Read-only `AKS_DRAFT_CONV_DUMP` path probe (cached via `OnceLock`, preserved for `noopt_guard`).
pub fn draft_conv_dump_path() -> Option<String> {
    static V: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    V.get_or_init(|| std::env::var("AKS_DRAFT_CONV_DUMP").ok())
        .clone()
}

/// Optional logit-margin confidence floor `AKS_DRAFT_MARGIN_MIN` (cached via `OnceLock`).
/// When set to a finite positive float (e.g. `AKS_DRAFT_MARGIN_MIN=1.25`), clamps the adaptive
/// speculative width `W` to the longest contiguous draft prefix with `top1 - top2 >= margin_min`.
pub fn draft_margin_min() -> Option<f32> {
    static V: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let raw = std::env::var("AKS_DRAFT_MARGIN_MIN").ok()?;
        let parsed = raw.trim().parse::<f32>().ok()?;
        if parsed.is_finite() && parsed > 0.0 {
            Some(parsed)
        } else {
            None
        }
    })
}

/// Packed `u64` word (`f32::to_bits()` or `0`) for stamping `W94_DRAFT_MARGIN_MIN` (`6074`).
#[inline]
pub fn draft_margin_min_bits() -> u64 {
    draft_margin_min().map_or(0u64, |v| u64::from(v.to_bits()))
}

/// Boot-time refusal for deprecated eager conv A/B switch (`AKS_CONV_SPLIT`) plus
/// guarded `AKS_DRAFT_CONV_DUMP` probe (cached via `OnceLock`, preserved for `noopt_guard`).
pub fn validate_draft_env_guards() -> Result<()> {
    static CONV_SPLIT_SET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let conv_split_set = *CONV_SPLIT_SET.get_or_init(|| std::env::var("AKS_CONV_SPLIT").is_ok());
    anyhow::ensure!(
        !conv_split_set,
        "AKS_FUSED=1 refuses arm=DRAFT the AKS_CONV_SPLIT eager conv A/B switch: \
         exporting AKS_CONV_SPLIT re-selects a removed non-fused eager conv kernel — \
         unset AKS_CONV_SPLIT"
    );
    static CONV_DUMP_OS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let _ = draft_prof_on();
    let _ = draft_conv_dump_path();
    let _ = *CONV_DUMP_OS.get_or_init(|| std::env::var_os("AKS_DRAFT_CONV_DUMP").is_some());
    let _ = draft_margin_min();
    Ok(())
}

/// Stages `[anchor_tok, MASK x (B-1)]` and `[n_ctx, ctx_pos_base, blk_pos_base, ring_tail]`
/// for the next fused draft launch.
///
/// # Safety
/// `bufs` and its pinned staging buffers must outlive all work enqueued on `stream`, and
/// `stream` must belong to the CUDA context owning `bufs`.
pub unsafe fn stage_fused_draft_round(
    stream: &Arc<CudaStream>,
    bufs: &mut DFlash2ForwardBuffers,
    anchor_tok: u32,
    blk_pos_base: usize,
    block: usize,
) -> Result<()> {
    bufs.draft_block = block.clamp(2, bufs.config.block_size);
    let win_cap = bufs.config.sliding_window;
    let meta = build_draft_meta_valid(bufs.ctx_len, win_cap, bufs.ctx_valid_from, blk_pos_base);
    unsafe { bufs.stage_round_inputs(stream, anchor_tok, Some(meta)) }
}

/// Stages `[anchor_tok, copy_toks...]` into `d_block_ids_i32` for a `CopyIndex`-bypassed fused
/// spec round (`W94_SPEC_COPY_TOKS_PTR = &d_block_ids_i32[1]`), valid for both greedy (`T <= 0`)
/// and GPU-native stochastic Gumbel-Max (`T > 0`, `top_p >= 1.0 && top_k == 0 && min_p <= 0.0`).
/// When `skip_meta_stage` is true (previous round executed `SPEC_FLAG_GPU_SPEC_ADVANCE`), skips
/// `d_draft_ids`/`d_draft_meta` H2D and issues only the `<= 32 B` `d_block_ids_i32` async H2D so
/// no stale tokens survive.
///
/// # Safety
/// `bufs` and its pinned staging buffers must outlive all work enqueued on `stream`, and
/// `stream` must belong to the CUDA context owning `bufs`.
pub unsafe fn stage_copy_index_round(
    stream: &Arc<CudaStream>,
    bufs: &mut DFlash2ForwardBuffers,
    anchor_tok: u32,
    copy_toks: &[u32],
    blk_pos_base: usize,
    skip_meta_stage: bool,
) -> Result<()> {
    let width = (1 + copy_toks.len()).clamp(2, bufs.config.block_size);
    bufs.draft_block = width;
    let meta = if skip_meta_stage {
        None
    } else {
        let win_cap = bufs.config.sliding_window;
        Some(build_draft_meta_valid(
            bufs.ctx_len,
            win_cap,
            bufs.ctx_valid_from,
            blk_pos_base,
        ))
    };
    unsafe { bufs.stage_copy_index_inputs(stream, anchor_tok, copy_toks, meta) }
}

/// Host reference twin of the on-GPU EVICT adaptive verify-width selector.
#[inline]
pub fn select_evict_verify_width(
    top1_masses: &[f32],
    margins: &[f32],
    params: &crate::fused_args_draft::EvictCalibParams,
    max_allowed: usize,
) -> usize {
    let n_slots = top1_masses.len().min(margins.len()).min(7);
    let w_max = params
        .w_max
        .clamp(1, 8)
        .min((n_slots + 1) as u32)
        .min(max_allowed.clamp(1, 8) as u32);
    let w_min = params.w_min.clamp(1, 8).min(w_max);
    if n_slots == 0 || w_min >= w_max {
        return w_max as usize;
    }

    let mut surv = 1.0f32;
    let mut exp_acc = 1.0f32;
    let mut best_u = -1.0f32;
    let mut best_w = w_min;
    let mut pow_502_512 = (502.0f32 / 512.0f32) * (502.0f32 / 512.0f32);

    for s in 0..(w_max as usize - 1) {
        let margin = margins[s].clamp(0.0, 32.0);
        let mass = top1_masses[s].clamp(1e-4, 0.9999);
        let logit_m = (mass / (1.0 - mass)).ln();
        let z = params.a_logit * logit_m + params.b_margin * margin + params.bias[s.min(6)];
        let p_i = 1.0f32 / (1.0f32 + (-z).exp());
        surv *= p_i;
        exp_acc += surv;

        let w_cand = (s as u32) + 2;
        let n_uniq = 512.0f32 * (1.0f32 - pow_502_512);
        pow_502_512 *= 502.0f32 / 512.0f32;
        let n_grp = 10.0f32 + (1.0f32 - params.rho_ema) * (n_uniq - 10.0f32);
        let t_hat = params.c_draft_ms
            + params.c_base_verify_ms
            + n_grp * params.c_per_grp_ms
            + (w_cand as f32) * params.c_ovh_per_w_ms;
        if w_cand >= w_min {
            let u = exp_acc / t_hat.max(0.1);
            if u >= best_u {
                best_u = u;
                best_w = w_cand;
            }
        }
    }
    best_w.clamp(w_min, w_max) as usize
}

/// Online EMA routing-correlation updater from `SpecRingSlot::ng_live_sum`.
#[inline]
pub fn update_evict_rho_ema(
    params: &mut crate::fused_args_draft::EvictCalibParams,
    ng_live_sum: u32,
    n_layers: u32,
    live_rows: u32,
) {
    if n_layers == 0 || live_rows <= 1 || ng_live_sum == 0 {
        return;
    }
    let avg_ng = (ng_live_sum as f32) / (n_layers as f32);
    let indep_uniq = 512.0f32 * (1.0f32 - (502.0f32 / 512.0f32).powi(live_rows as i32));
    let denom = (indep_uniq - 10.0f32).max(1.0f32);
    let obs_rho = (1.0f32 - ((avg_ng - 10.0f32) / denom)).clamp(0.0, 0.85);
    params.rho_ema = (0.90f32 * params.rho_ema + 0.10f32 * obs_rho).clamp(0.0, 0.85);
}

/// Unpack the 32-bit summary word stored by `fused_st_dq_lm_head::finalize_draft_margin_telemetry_warp0`
/// in `tbase[7]` (`(rec_w, conf_w, pass_mask)`).
#[inline]
pub const fn unpack_draft_margin_summary(summary_bits: u32) -> (usize, usize, u32) {
    let rec_w = (summary_bits & 0xFF) as usize;
    let conf_w = ((summary_bits >> 8) & 0xFF) as usize;
    let pass_mask = (summary_bits >> 16) & 0xFFFF;
    (rec_w, conf_w, pass_mask)
}

/// Clamp candidate verify width to the longest contiguous draft prefix whose top-2 logit margin
/// `margin_t = best_v - second_v` meets `margin_min` (returns `w_max` unchanged if `margin_min <= 0`).
#[inline]
pub fn draft_margin_clamp_width(
    margins: &[f32],
    margin_min: f32,
    w_min: usize,
    w_max: usize,
) -> usize {
    let hi = w_max.max(1);
    let lo = w_min.clamp(1, hi);
    if !margin_min.is_finite() || margin_min <= 0.0 {
        return hi;
    }
    let max_slots = margins.len().min(hi.saturating_sub(1));
    let mut conf_slots = 0usize;
    while conf_slots < max_slots {
        let m = margins[conf_slots];
        if !m.is_finite() || m < margin_min {
            break;
        }
        conf_slots += 1;
    }
    (1 + conf_slots).clamp(lo, hi)
}

/// Combined EVICT + `AKS_DRAFT_MARGIN_MIN` adaptive verify-width selector (zero heap allocations).
/// Honors `select_evict_verify_width` and additionally clamps to the contiguous margin-confident
/// prefix whenever `AKS_DRAFT_MARGIN_MIN` is armed.
#[inline]
pub fn select_adaptive_verify_width(
    top1_masses: &[f32],
    margins: &[f32],
    params: &crate::fused_args_draft::EvictCalibParams,
    max_allowed: usize,
) -> usize {
    let evict_w = select_evict_verify_width(top1_masses, margins, params, max_allowed);
    if let Some(margin_min) = draft_margin_min() {
        let w_min = (params.w_min as usize).clamp(1, evict_w.max(1));
        draft_margin_clamp_width(margins, margin_min, w_min, evict_w)
    } else {
        evict_w
    }
}

/// Returns `true` iff `spec_mode_flags` selects solo Wave-6 Tree-2 verification
/// (`SPEC_FLAG_TREE2_VERIFY` armed and `SPEC_FLAG_COPY_INDEX_BYPASS` clear, because
/// `CopyIndex` always verifies linear suffix tokens).
#[inline]
pub const fn tree2_mode_active(spec_mode_flags: u64) -> bool {
    (spec_mode_flags & crate::fused_args_draft::SPEC_FLAG_TREE2_VERIFY) != 0
        && (spec_mode_flags & crate::fused_args_draft::SPEC_FLAG_COPY_INDEX_BYPASS) == 0
}

/// Mode-aware adaptive verify-width selector:
/// - On solo Tree-2 rounds (`tree2_mode_active(spec_mode_flags)`), keeps full canonical
///   width `8` (`TREE2_VERIFY_WIDTH`) whenever `max_allowed >= TREE2_VERIFY_WIDTH` so
///   EVICT / `W94_DRAFT_MARGIN_*` never shrink the 8-node tree.
/// - On linear and `CopyIndex` rounds, delegates verbatim to [`select_adaptive_verify_width`].
#[inline]
pub fn select_adaptive_verify_width_for_mode(
    top1_masses: &[f32],
    margins: &[f32],
    params: &crate::fused_args_draft::EvictCalibParams,
    max_allowed: usize,
    spec_mode_flags: u64,
) -> usize {
    if tree2_mode_active(spec_mode_flags) && max_allowed >= TREE2_VERIFY_WIDTH {
        return TREE2_VERIFY_WIDTH;
    }
    select_adaptive_verify_width(top1_masses, margins, params, max_allowed)
}

/// Decode `nt` x 8-f32 GPU telemetry rows from `d_logits + 5 * nt * 376` into a 64-byte
/// [`DraftMarginTelemetry`] summary and per-slot `top1_masses` array (`0` heap allocations).
pub fn decode_draft_margin_telemetry_rows(
    rows: &[f32],
    nt: usize,
    margin_min: f32,
) -> (DraftMarginTelemetry, [f32; 8]) {
    let nt_eff = nt.min(8).min(rows.len() / DRAFT_MARGIN_TELEM_ROW_WORDS);
    let mut telem = DraftMarginTelemetry {
        nt: nt_eff as u32,
        margin_min: if margin_min.is_finite() && margin_min > 0.0 {
            margin_min
        } else {
            0.0
        },
        ..DraftMarginTelemetry::default()
    };
    let mut top1_masses = [0.0f32; 8];
    if nt_eff == 0 {
        telem.conf_w = 1;
        telem.rec_w = 1;
        return (telem, top1_masses);
    }

    let mut sum_margin = 0.0f32;
    let mut min_margin = f32::INFINITY;
    let mut min_mass = f32::INFINITY;
    let mut pass_mask = 0u32;
    for r in 0..nt_eff {
        let base = r * DRAFT_MARGIN_TELEM_ROW_WORDS;
        let m = rows[base + 4];
        let p = rows[base + 5];
        telem.margins[r] = m;
        top1_masses[r] = p;
        sum_margin += m;
        if m < min_margin {
            min_margin = m;
        }
        if p < min_mass {
            min_mass = p;
        }
        if telem.margin_min <= 0.0 || (m.is_finite() && m >= telem.margin_min) {
            pass_mask |= 1u32 << (r as u32);
        }
    }
    let valid_mask = (1u32 << (nt_eff as u32)) - 1u32;
    let fail_mask = valid_mask & !pass_mask;
    let conf_slots = if fail_mask == 0 {
        nt_eff as u32
    } else {
        fail_mask.trailing_zeros()
    };
    let conf_w = conf_slots + 1;

    // Prefer GPU-packed `rec_w` when present and non-zero in slot 0's `tbase[7]`, intersected with
    // host `margin_min` clamp if `AKS_DRAFT_MARGIN_MIN` is armed.
    let (gpu_rec_w, _gpu_conf_w, _gpu_mask) = unpack_draft_margin_summary(rows[7].to_bits());
    let base_rec = if gpu_rec_w >= 1 && gpu_rec_w <= nt_eff + 1 {
        gpu_rec_w as u32
    } else {
        conf_w
    };
    telem.conf_w = conf_w;
    telem.rec_w = if telem.margin_min > 0.0 {
        base_rec.min(conf_w)
    } else {
        base_rec
    };
    telem.pass_mask = pass_mask;
    telem.min_margin = min_margin;
    telem.mean_margin = sum_margin / (nt_eff as f32);
    telem.top1_mass_min = min_mass;
    (telem, top1_masses)
}

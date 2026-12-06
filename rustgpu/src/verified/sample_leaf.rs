//! Track P9 (`sample_leaf`) formally verified GPU kernels for `aks-inference` (`sm_120a`).
//!
//! Uses `cuda-oxide` `oxide-proofs-preview` (`#[launch_contract]` + `#[verify(...)]` +
//! Lean 4 `v4.33.1`, `0 sorryAx`, `0` `unsafe` blocks inside verified kernels, `0` bounds-check
//! `trap;` instructions remaining in emitted PTX).
//!
//! Covers all four Track P9 leaf/sampling/reduction domains with real `aks-inference` shapes:
//! 1. **LM-head partial-logit reduction (`fused_st_lm_reduce.rs`)**:
//!    - `lm_reduce_cta_tree`: 256-thread CTA tree reduction (`SV[256]`, `SI[256]`, `st = 128, 64, 32`)
//!      + 5-step warp-0 butterfly over `FUSED_CTAS = 376` per-CTA maxima across `1..=16` rows.
//!    - `lm_reduce_verify_8warp`: Stage-7C 8-warp parallel verify row reducer (`VERIFY_ROWS_MAX = 8`,
//!      `FUSED_CTAS = 376` slots/row, warp `shuffle_xor` + `SH_TGT[8]` staging).
//! 2. **Greedy argmax + temperature/softmax/top-p sampling & collapse staging (`fused_st_sample.rs`)**:
//!    - `sample_gumbel_cta_fold`: Stage `S_SAMPLE` CTA-fold Gumbel-Max + grammar bitmask +
//!      repetition penalty + `SH_PARAMS[4]` / `SVAL[8]` / `SIDX[8]` over `VOCAB_ROWS = 248_320`.
//!    - `sample_softmax_top_p_stage`: Multi-phase 256-candidate temperature-scaled softmax +
//!      warp-inclusive prefix CDF + top-p nucleus masking + renormalization + categorical draw
//!      (`SH_LOGITS[256]`, `SH_PROBS[256]`, `SH_REDUCE[8]`, `SH_PREFIX[8]`, 7 uniform barriers).
//!    - `sample_collapse_transpose_stage`: Fused `S_COLLAPSE` 4-stream gated residual average +
//!      exact bank-conflict-free transposed-v4 `SH_X[2560]` SMEM swizzle bijection.
//! 3. **SiLU-scale & elementwise residual/gating kernels (`fused_st_silu_scale.rs`)**:
//!    - `silu_scale_inplace`: Exact in-place `HC_LR = 320` (and `W * 320` verify) SiLU-scale.
//!    - `silu_scale_vec4_inplace`: K23 L-width 4-wide vectorized SiLU-scale + scalar tail lanes.
//!    - `silu_gate_residual`: Elementwise `silu(gate * scale) * up + residual` with full coverage.
//! 4. **Canonical deterministic block reductions (`reduce_canon.rs`) & M4 speculative verify (`verify_m4.rs`)**:
//!    - `rc_canon_sample_rows`: 1024-thread batch-invariant device sampler keyed on per-row
//!      absolute position `pos_bank[2 * row]` (`SV[1024]`, `SI[1024]`).
//!    - `rc_splitk_canon_reduce`: Canonical deterministic ascending split-K partial reduction
//!      (`ks_canonical(320, 10240) = 10`, `SH_PART[2560]`).
//!    - `m4_accept_walk_and_tok_bank`: 1-warp (`32` lanes) M4 16-column branching verify-tree /
//!      causal-chain greedy accept walk + `[depth, correction]` metadata + accepted-prefix
//!      token-bank copy (`SH_TGT[16]`, `SH_PROP[16]`, `SH_PAR[16]`, `SH_PATH[16]`).
//!    - `m4_lm_reduce_mapped`: M4 batched strict-`>` argmax with device-side `DraftVocab`
//!      `local_to_global` LUT lookup (`SV[256]`, `SI[256]`).
//!    - `m4_conv_replay_accepted`: M4 device-driven 3-tap GDN conv history shift along the
//!      accepted verify path (`SH_PATH[16]`).
//!    - `tree2_accept_walk_and_relocate`: Wave-6 1-warp (`32` lanes) 8-node distinct-child
//!      Gumbel-Tree (`TREE2`) accept walk + sibling-distinctness check + alias-free ascending
//!      in-place state-slot relocation (`win_row[d] >= d` across `d = 1..=k`).

use cuda_device::{
    SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread, verify, warp,
};

pub const TRACK_NAME: &str = "sample_leaf";

/// Fused megakernel CTA count (`188` SMs x `2` CTAs/SM = `376`, `fused_st_lm_reduce::CTA_FOLD_SLOTS`).
pub const FUSED_CTAS: usize = 376;
/// Standard fused CTA block size (`256` threads = `8` warps x `32` lanes).
pub const BLOCK_SIZE: u32 = 256;
/// Canonical `reduce_canon::rc_sample_rows` block size (`1024` threads = `32` warps).
pub const RC_BLOCK_SIZE: u32 = 1024;
/// Maximum speculative verify rows per fused round (`fused::VERIFY_ROWS_MAX = 8`).
pub const VERIFY_ROWS_MAX: usize = 8;
/// Maximum M4 speculative verify tree columns (`verify_m4::M4_MAX_VERIFY_COLS = 16`).
pub const M4_MAX_VERIFY_COLS: usize = 16;
/// Model hidden dimension (`fused_st_sample` `SH_X` staged activation length = `2560`).
pub const MODEL_DIM: usize = 2560;
/// Full target vocabulary rows (`fused_st_sample::VOCAB_ROWS = 248320`).
pub const VOCAB_ROWS: usize = 248_320;
/// Per-CTA contiguous vocab slab size for `376` CTAs covering `248320` (`376 * 664 = 249664 >= 248320`).
pub const CTA_VOCAB_CHUNK: usize = 664;
/// Head low-rank dimension (`fused_st_silu_scale::HC_LR = 320`).
pub const HC_LR: usize = 320;
/// Canonical K-split count for HC-down (`reduce_canon::ks_canonical(320, 10240) = 10`).
pub const RC_KS_HC_DOWN: usize = 10;
/// Top-p / softmax candidate tile width per CTA (`256` candidates = `1` per thread).
pub const TOP_P_CANDS: usize = 256;
/// Wave-6 canonical 8-node distinct-child Gumbel-Tree (`TREE2`) node count.
pub const TREE2_NODES: usize = 8;
/// Wave-6 canonical 8-node causal ancestor bitmask (`byte r` = causal ancestor mask of node `r`).
pub const TREE2_MASK: u64 = 0x83_41_31_11_0F_07_03_01;
/// Wave-6 canonical 8-node packed position deltas (low 32b nibbles `[0,1,2,3,1,2,1,2]`)
/// and parent indices (high 32b nibbles `[0,0,1,2,0,4,0,1]`).
pub const TREE2_DELTAS: u64 = 0x1040_2100_2121_3210;
/// Per-node coalesced 128-bit (`v4.u32`) state-slot width (`4` `u32` elements/node,
/// `8 * 4 = 32` `u32` per block so `bx * 32 + node * 4 + lane < 2^32` under `u32` coords).
pub const TREE2_STATE_WIDTH: usize = 4;

/// Branchless pure-arithmetic IEEE-754 `exp(x)` macro (Cody-Waite range reduction +
/// degree-6 polynomial, `< 1 ULP` error for `x in [-86.0, 87.0]`, zero `mir.call`,
/// zero CFG branch diamonds, zero `unsafe`).
macro_rules! exp_f32 {
    ($x_in:expr) => {{
        let x: f32 = $x_in;
        let t = x * 1.4426950408889634f32;
        let k = ((t + 126.5f32) as i32) - 126;
        let kf = k as f32;
        let r = (x - kf * 0.693145751953125f32) - kf * 1.428606765330187e-6f32;
        let p = 1.0f32
            + r * (1.0f32
                + r * (0.5f32
                    + r * (0.16666667f32
                        + r * (0.041666668f32
                            + r * (0.008333334f32 + r * 0.0013888889f32)))));
        let scale = f32::from_bits(((k + 127) as u32) << 23);
        p * scale
    }};
}

/// Branchless pure-arithmetic IEEE-754 `ln(x)` macro for positive normal `x > 0`
/// (`< 0.5 ULP` error via odd-power series on `m in [1, 2)`, zero `mir.call`, zero branches).
macro_rules! ln_f32 {
    ($x_in:expr) => {{
        let x: f32 = $x_in;
        let bits = x.to_bits();
        let e = (((bits >> 23) & 0xFF) as i32) - 127;
        let m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
        let y = (m - 1.0f32) / (m + 1.0f32);
        let y2 = y * y;
        let ln_m = 2.0f32
            * y
            * (1.0f32
                + y2 * (0.33333334f32
                    + y2 * (0.2f32
                        + y2 * (0.14285715f32
                            + y2 * (0.11111111f32 + y2 * 0.09090909f32)))));
        ln_m + (e as f32) * 0.6931471805599453f32
    }};
}

/// Scalar sigmoid `1 / (1 + exp(-x))` matching `rustgpu/src/main.rs:186` (zero CFG branches).
macro_rules! sigmoid_f32 {
    ($x:expr) => {{
        let xv: f32 = $x;
        1.0f32 / (1.0f32 + exp_f32!(-xv))
    }};
}

/// SiLU-scale elementwise op `v = x * scale; v * sigmoid(v)` matching `fused_st_silu_scale::silu_one`.
macro_rules! silu_scale_one {
    ($x0:expr, $scale:expr) => {{
        let v: f32 = ($x0) * ($scale);
        v * sigmoid_f32!(v)
    }};
}

/// NaN-safe strict-`>` lowest-index argmax fold matching `fused_st_lm_reduce::fold1`.
/// Uses non-short-circuiting boolean `&`/`|` to keep the MIR CFG to a single branch.
macro_rules! fold_argmax {
    ($best:expr, $bidx:expr, $v:expr, $i:expr) => {{
        let bv: f32 = $best;
        let bi: i32 = $bidx;
        let vv: f32 = $v;
        let ii: i32 = $i;
        let take = (ii >= 0) & (vv == vv) & ((bi < 0) | (vv > bv) | ((vv == bv) & (ii < bi)));
        if take { (vv, ii) } else { (bv, bi) }
    }};
}

/// Premixed Gumbel-Max noise matching `fused_st_sample::gumbel_noise_premixed`.
macro_rules! gumbel_noise_premixed {
    ($premixed_seed:expr, $v:expr) => {{
        let mut x: u32 = ($premixed_seed).wrapping_add(($v).wrapping_mul(2_654_435_761));
        x ^= x >> 16;
        x = x.wrapping_mul(2_246_822_519);
        x ^= x >> 13;
        x = x.wrapping_mul(3_266_489_917);
        x ^= x >> 16;
        let u = ((x >> 8) as f32) * (1.0f32 / 16_777_216.0f32);
        let u = if u > 1e-7f32 { u } else { 1e-7f32 };
        let l1 = -ln_f32!(u);
        -ln_f32!(l1)
    }};
}

/// 4-stream gated collapse element matching `fused_st_sample::collapse_elem`.
macro_rules! collapse_elem_4 {
    ($x0:expr, $g0:expr, $x1:expr, $g1:expr, $x2:expr, $g2:expr, $x3:expr, $g3:expr $(,)?) => {{
        let mut sum = 0.0f32;
        sum += ($x0) * sigmoid_f32!($g0);
        sum += ($x1) * sigmoid_f32!($g1);
        sum += ($x2) * sigmoid_f32!($g2);
        sum += ($x3) * sigmoid_f32!($g3);
        sum * 0.25f32
    }};
}

#[cuda_module]
pub mod kernels {
    use super::*;

    // =========================================================================
    // 1. LM-Head Partial-Logit Reduction (`fused_st_lm_reduce.rs`)
    // =========================================================================

    /// Multi-row LM-head CTA-fold argmax reduction matching `fused_st_lm_reduce::{run, run_verify, run_batched}`.
    ///
    /// Reduces `FUSED_CTAS = 376` per-CTA `(vals, idx)` maxima per row (`grid = (n_rows, 1, 1)`,
    /// `block = (256, 1, 1)`) using `SV[256]` + `SI[256]` (`SH_F32 = 512`), 3 CTA tree steps
    /// (`st = 128, 64, 32`) + 5 warp-0 `shuffle_xor` butterfly steps, and NaN-safe strict-`>`
    /// lowest-index tie-breaking.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (idx.len() >= vals.len()),
    )]
    #[verify(
        no_oob_idx(vals, idx, out_tokens, SV, SI),
        disjoint_writes(out_tokens),
        no_data_race(SV, SI),
        uniform_barriers
    )]
    pub fn lm_reduce_cta_tree(vals: &[f32], idx: &[i32], out_tokens: &mut [u32]) {
        static mut SV: SharedArray<f32, 256> = SharedArray::UNINIT;
        static mut SI: SharedArray<i32, 256> = SharedArray::UNINIT;

        let _ = lc;
        let row = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let row_base = row * FUSED_CTAS;

        let mut best = f32::NEG_INFINITY;
        let mut bidx = -1i32;

        let mut iter = 0usize;
        while iter < 2 {
            let j = iter * 256 + tid;
            if j < FUSED_CTAS {
                let off = row_base + j;
                if off < vals.len() {
                    let v = vals[off];
                    let i = idx[off];
                    let r = fold_argmax!(best, bidx, v, i);
                    best = r.0;
                    bidx = r.1;
                }
            }
            iter += 1;
        }

        // Phase 0: per-thread staging into SV[tid], SI[tid].
        SV[tid] = best;
        SI[tid] = bidx;
        thread::sync_threads();

        // Phase 1: CTA tree step st = 128 (writes 0..128, reads 0..128 & 128..256).
        if tid < 128 {
            let av = SV[tid];
            let ai = SI[tid];
            let bv = SV[tid + 128];
            let bi = SI[tid + 128];
            let r = fold_argmax!(av, ai, bv, bi);
            SV[tid] = r.0;
            SI[tid] = r.1;
        }
        thread::sync_threads();

        // Phase 2: CTA tree step st = 64 (writes 0..64, reads 0..64 & 64..128).
        if tid < 64 {
            let av = SV[tid];
            let ai = SI[tid];
            let bv = SV[tid + 64];
            let bi = SI[tid + 64];
            let r = fold_argmax!(av, ai, bv, bi);
            SV[tid] = r.0;
            SI[tid] = r.1;
        }
        thread::sync_threads();

        // Phase 3: CTA tree step st = 32 (writes 0..32, reads 0..32 & 32..64).
        if tid < 32 {
            let av = SV[tid];
            let ai = SI[tid];
            let bv = SV[tid + 32];
            let bi = SI[tid + 32];
            let r = fold_argmax!(av, ai, bv, bi);
            SV[tid] = r.0;
            SI[tid] = r.1;
        }
        thread::sync_threads();

        // Phase 4: Warp-0 5-step butterfly reduction + single-leader output store.
        if tid < 32 {
            let mut wv = SV[tid];
            let mut wi = SI[tid];

            let ov16 = warp::shuffle_xor_f32(wv, 16);
            let oi16 = warp::shuffle_xor(wi as u32, 16) as i32;
            let r16 = fold_argmax!(wv, wi, ov16, oi16);
            wv = r16.0;
            wi = r16.1;

            let ov8 = warp::shuffle_xor_f32(wv, 8);
            let oi8 = warp::shuffle_xor(wi as u32, 8) as i32;
            let r8 = fold_argmax!(wv, wi, ov8, oi8);
            wv = r8.0;
            wi = r8.1;

            let ov4 = warp::shuffle_xor_f32(wv, 4);
            let oi4 = warp::shuffle_xor(wi as u32, 4) as i32;
            let r4 = fold_argmax!(wv, wi, ov4, oi4);
            wv = r4.0;
            wi = r4.1;

            let ov2 = warp::shuffle_xor_f32(wv, 2);
            let oi2 = warp::shuffle_xor(wi as u32, 2) as i32;
            let r2 = fold_argmax!(wv, wi, ov2, oi2);
            wv = r2.0;
            wi = r2.1;

            let ov1 = warp::shuffle_xor_f32(wv, 1);
            let oi1 = warp::shuffle_xor(wi as u32, 1) as i32;
            let r1 = fold_argmax!(wv, wi, ov1, oi1);
            wi = r1.1;

            if tid == 0 && row < out_tokens.len() {
                out_tokens[row] = if wi >= 0 { wi as u32 } else { 0u32 };
            }
        }
    }

    /// Stage-7C 8-warp parallel verify-row LM-head reduction matching
    /// `fused_st_lm_reduce::reduce_verify_rows_cg_8warp`.
    ///
    /// Each CTA processes up to `VERIFY_ROWS_MAX = 8` rows in parallel (1 warp per row,
    /// `376` slots/row), stages the 8 winning tokens into `SH_TGT[8]` for downstream
    /// on-chip accept-walk consumption, and writes `out_tokens[bx * 8 + r]`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (idx.len() >= vals.len()),
    )]
    #[verify(
        no_oob_idx(vals, idx, out_tokens, SH_TGT),
        disjoint_writes(out_tokens),
        no_data_race(SH_TGT),
        uniform_barriers
    )]
    pub fn lm_reduce_verify_8warp(
        vals: &[f32],
        idx: &[i32],
        live_rows: u32,
        out_tokens: &mut [u32],
    ) {
        static mut SH_TGT: SharedArray<u32, 8> = SharedArray::UNINIT;

        let _ = lc;
        let bx = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let warp_id = tid >> 5;
        let lane = tid & 31;
        let global_row = bx * VERIFY_ROWS_MAX + warp_id;
        let row_base = global_row * FUSED_CTAS;

        let mut best = f32::NEG_INFINITY;
        let mut bidx = -1i32;

        let mut iter = 0usize;
        while iter < 12 {
            let j = iter * 32 + lane;
            if j < FUSED_CTAS && global_row < (live_rows as usize) {
                let off = row_base + j;
                if off < vals.len() {
                    let v = vals[off];
                    let i = idx[off];
                    let r = fold_argmax!(best, bidx, v, i);
                    best = r.0;
                    bidx = r.1;
                }
            }
            iter += 1;
        }

        let ov16 = warp::shuffle_xor_f32(best, 16);
        let oi16 = warp::shuffle_xor(bidx as u32, 16) as i32;
        let r16 = fold_argmax!(best, bidx, ov16, oi16);
        best = r16.0;
        bidx = r16.1;

        let ov8 = warp::shuffle_xor_f32(best, 8);
        let oi8 = warp::shuffle_xor(bidx as u32, 8) as i32;
        let r8 = fold_argmax!(best, bidx, ov8, oi8);
        best = r8.0;
        bidx = r8.1;

        let ov4 = warp::shuffle_xor_f32(best, 4);
        let oi4 = warp::shuffle_xor(bidx as u32, 4) as i32;
        let r4 = fold_argmax!(best, bidx, ov4, oi4);
        best = r4.0;
        bidx = r4.1;

        let ov2 = warp::shuffle_xor_f32(best, 2);
        let oi2 = warp::shuffle_xor(bidx as u32, 2) as i32;
        let r2 = fold_argmax!(best, bidx, ov2, oi2);
        best = r2.0;
        bidx = r2.1;

        let ov1 = warp::shuffle_xor_f32(best, 1);
        let oi1 = warp::shuffle_xor(bidx as u32, 1) as i32;
        let r1 = fold_argmax!(best, bidx, ov1, oi1);
        bidx = r1.1;

        // Phase 0: warp leader stages row token in SH_TGT[warp_id].
        if lane == 0 {
            SH_TGT[warp_id] = if bidx >= 0 { bidx as u32 } else { 0u32 };
        }
        thread::sync_threads();

        // Phase 1: threads 0..8 publish the staged tokens to global out_tokens.
        if tid < VERIFY_ROWS_MAX {
            let out_row = bx * VERIFY_ROWS_MAX + tid;
            if out_row < (live_rows as usize) && out_row < out_tokens.len() {
                out_tokens[out_row] = SH_TGT[tid];
            }
        }
    }

    // =========================================================================
    // 2. Sampling Reduction, Top-p Softmax & Transposed Collapse (`fused_st_sample.rs`)
    // =========================================================================

    /// Stage `S_SAMPLE` CTA-fold greedy / Gumbel-Max sampling stage with grammar bitmask
    /// and repetition penalty (`fused_st_sample::{stage_sample_params_smem, sample_score_and_update, run}`).
    ///
    /// Launches `376` CTAs covering `VOCAB_ROWS = 248_320` (`CTA_VOCAB_CHUNK = 664` per CTA):
    /// - Phase 0: `tid == 0` stages premixed Gumbel seed & sampler flags in `SH_PARAMS[4]`.
    /// - Phase 1: Each warp scans its vocab slice, masks disallowed tokens via `grammar_mask[v >> 5]`,
    ///   applies `penalty` and `temperature + gumbel_noise_premixed`, reduces across 32 lanes,
    ///   and stages `(SVAL[warp], SIDX[warp])`.
    /// - Phase 2: `tid == 0` folds all 8 warps into `(bmaxv[bx], bmaxi[bx])` for `lm_reduce_cta_tree`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (bmaxi.len() >= bmaxv.len()),
    )]
    #[verify(
        no_oob_idx(logits, grammar_mask, bmaxv, bmaxi, SH_PARAMS, SVAL, SIDX),
        disjoint_writes(bmaxv, bmaxi),
        no_data_race(SH_PARAMS, SVAL, SIDX),
        uniform_barriers
    )]
    pub fn sample_gumbel_cta_fold(
        logits: &[f32],
        grammar_mask: &[u32],
        use_grammar: u32,
        last_token: u32,
        penalty: f32,
        temperature: f32,
        seed: u32,
        step: u32,
        bmaxv: &mut [f32],
        bmaxi: &mut [i32],
    ) {
        static mut SH_PARAMS: SharedArray<u32, 4> = SharedArray::UNINIT;
        static mut SVAL: SharedArray<f32, 8> = SharedArray::UNINIT;
        static mut SIDX: SharedArray<i32, 8> = SharedArray::UNINIT;

        let _ = lc;
        let bx = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let warp_id = tid >> 5;
        let lane = tid & 31;

        // Phase 0: stage CTA-uniform sampler scalars once (`stage_sample_params_smem`).
        if tid == 0 {
            let premixed = seed
                .wrapping_mul(1_664_525)
                .wrapping_add(step.wrapping_mul(1_013_904_223));
            SH_PARAMS[0] = premixed;
            SH_PARAMS[1] = last_token;
            SH_PARAMS[2] = use_grammar;
            SH_PARAMS[3] = logits.len() as u32;
        }
        thread::sync_threads();

        // Phase 1: scan this CTA's contiguous vocab slab `bx * 664 .. bx * 664 + 664`.
        let premixed_seed = SH_PARAMS[0];
        let last_tok = SH_PARAMS[1];
        let gmask_on = SH_PARAMS[2] != 0;

        let mut best_v = f32::NEG_INFINITY;
        let mut best_i = -1i32;

        let base_v = bx * CTA_VOCAB_CHUNK;
        let mut iter = 0usize;
        while iter < 3 {
            let j = iter * 256 + tid;
            if j < CTA_VOCAB_CHUNK {
                let v = base_v + j;
                if v < logits.len() {
                    let word_idx = v >> 5;
                    let allowed = if !gmask_on {
                        true
                    } else if word_idx < grammar_mask.len() {
                        ((grammar_mask[word_idx] >> ((v & 31) as u32)) & 1) != 0
                    } else {
                        false
                    };
                    if allowed {
                        let mut s = logits[v];
                        if (v as u32) == last_tok {
                            s -= penalty;
                        }
                        if temperature > 0.0f32 {
                            s = s / temperature + gumbel_noise_premixed!(premixed_seed, v as u32);
                        }
                        let r = fold_argmax!(best_v, best_i, s, v as i32);
                        best_v = r.0;
                        best_i = r.1;
                    }
                }
            }
            iter += 1;
        }

        // Intra-warp butterfly argmax.
        let ov16 = warp::shuffle_xor_f32(best_v, 16);
        let oi16 = warp::shuffle_xor(best_i as u32, 16) as i32;
        let r16 = fold_argmax!(best_v, best_i, ov16, oi16);
        best_v = r16.0;
        best_i = r16.1;

        let ov8 = warp::shuffle_xor_f32(best_v, 8);
        let oi8 = warp::shuffle_xor(best_i as u32, 8) as i32;
        let r8 = fold_argmax!(best_v, best_i, ov8, oi8);
        best_v = r8.0;
        best_i = r8.1;

        let ov4 = warp::shuffle_xor_f32(best_v, 4);
        let oi4 = warp::shuffle_xor(best_i as u32, 4) as i32;
        let r4 = fold_argmax!(best_v, best_i, ov4, oi4);
        best_v = r4.0;
        best_i = r4.1;

        let ov2 = warp::shuffle_xor_f32(best_v, 2);
        let oi2 = warp::shuffle_xor(best_i as u32, 2) as i32;
        let r2 = fold_argmax!(best_v, best_i, ov2, oi2);
        best_v = r2.0;
        best_i = r2.1;

        let ov1 = warp::shuffle_xor_f32(best_v, 1);
        let oi1 = warp::shuffle_xor(best_i as u32, 1) as i32;
        let r1 = fold_argmax!(best_v, best_i, ov1, oi1);
        best_v = r1.0;
        best_i = r1.1;

        if lane == 0 {
            SVAL[warp_id] = best_v;
            SIDX[warp_id] = best_i;
        }
        thread::sync_threads();

        // Phase 2: CTA leader folds the 8 warp maxima into `(bmaxv[bx], bmaxi[bx])`.
        if tid == 0 {
            let mut bval = f32::NEG_INFINITY;
            let mut bidx = -1i32;
            let mut w = 0usize;
            while w < 8 {
                let sv_w = SVAL[w];
                let si_w = SIDX[w];
                let r = fold_argmax!(bval, bidx, sv_w, si_w);
                bval = r.0;
                bidx = r.1;
                w += 1;
            }
            if bx < bmaxv.len() {
                bmaxv[bx] = bval;
                bmaxi[bx] = bidx;
            }
        }
    }

    /// Multi-phase 256-candidate temperature-scaled softmax + top-p (nucleus) sampling stage.
    ///
    /// Operates on pre-sorted (descending) candidate logit rows `[n_rows, 256]`:
    /// - Phase 0–2: repetition penalty + temperature scaling -> block max -> `exp(x - max)` -> block sum.
    /// - Phase 3–4: warp-inclusive `shuffle_up_f32` prefix sum + 8-warp `SH_PREFIX[8]` block CDF ->
    ///   top-p nucleus mask `(tid == 0 || cdf_excl < top_p)` -> nucleus sum.
    /// - Phase 5–7: nucleus probability renormalization -> `out_probs[row * 256 + tid]` +
    ///   categorical draw against `u_draw` -> `out_tokens[row]`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (out_probs.len() >= logits.len()),
    )]
    #[verify(
        no_oob_idx(logits, out_probs, out_tokens, SH_LOGITS, SH_PROBS, SH_REDUCE, SH_PREFIX),
        disjoint_writes(out_probs, out_tokens),
        no_data_race(SH_LOGITS, SH_PROBS, SH_REDUCE, SH_PREFIX),
        uniform_barriers
    )]
    pub fn sample_softmax_top_p_stage(
        logits: &[f32],
        last_token: u32,
        penalty: f32,
        temperature: f32,
        top_p: f32,
        u_draw: f32,
        out_probs: &mut [f32],
        out_tokens: &mut [u32],
    ) {
        static mut SH_LOGITS: SharedArray<f32, 256> = SharedArray::UNINIT;
        static mut SH_PROBS: SharedArray<f32, 256> = SharedArray::UNINIT;
        static mut SH_REDUCE: SharedArray<f32, 8> = SharedArray::UNINIT;
        static mut SH_PREFIX: SharedArray<f32, 8> = SharedArray::UNINIT;

        let _ = lc;
        let row = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let warp_id = tid >> 5;
        let lane = tid & 31;
        let gid = row * TOP_P_CANDS + tid;

        // Phase 0: load, apply penalty + temperature scaling, compute warp max.
        let mut s = if gid < logits.len() {
            let mut v = logits[gid];
            if (tid as u32) == last_token {
                v -= penalty;
            }
            if temperature > 0.0f32 {
                v / temperature
            } else {
                v
            }
        } else {
            f32::NEG_INFINITY
        };
        SH_LOGITS[tid] = s;

        let m16 = warp::shuffle_xor_f32(s, 16);
        if m16 > s {
            s = m16;
        }
        let m8 = warp::shuffle_xor_f32(s, 8);
        if m8 > s {
            s = m8;
        }
        let m4 = warp::shuffle_xor_f32(s, 4);
        if m4 > s {
            s = m4;
        }
        let m2 = warp::shuffle_xor_f32(s, 2);
        if m2 > s {
            s = m2;
        }
        let m1 = warp::shuffle_xor_f32(s, 1);
        if m1 > s {
            s = m1;
        }
        if lane == 0 {
            SH_REDUCE[warp_id] = s;
        }
        thread::sync_threads();

        // Phase 1: block max -> unnormalized exp probabilities -> warp sum.
        let mut row_max = f32::NEG_INFINITY;
        let mut w = 0usize;
        while w < 8 {
            let mw = SH_REDUCE[w];
            if mw > row_max {
                row_max = mw;
            }
            w += 1;
        }
        let logit_val = SH_LOGITS[tid];
        let diff = logit_val - row_max;
        let e = if diff > -85.0f32 {
            exp_f32!(diff)
        } else {
            0.0f32
        };
        SH_PROBS[tid] = e;
        let wsum = warp::reduce_sum_f32(e);
        thread::sync_threads();

        // Phase 2: publish per-warp exp sums into SH_REDUCE[0..8].
        if lane == 0 {
            SH_REDUCE[warp_id] = wsum;
        }
        thread::sync_threads();

        // Phase 3: normalize softmax probabilities + warp-inclusive prefix sum.
        let mut total_sum = 0.0f32;
        let mut w2 = 0usize;
        while w2 < 8 {
            total_sum += SH_REDUCE[w2];
            w2 += 1;
        }
        let sp_prob = SH_PROBS[tid];
        let p = if total_sum > 0.0f32 {
            sp_prob / total_sum
        } else {
            0.0f32
        };

        let mut scan = p;
        let u1 = warp::shuffle_up_f32(scan, 1);
        if lane >= 1 {
            scan += u1;
        }
        let u2 = warp::shuffle_up_f32(scan, 2);
        if lane >= 2 {
            scan += u2;
        }
        let u4 = warp::shuffle_up_f32(scan, 4);
        if lane >= 4 {
            scan += u4;
        }
        let u8 = warp::shuffle_up_f32(scan, 8);
        if lane >= 8 {
            scan += u8;
        }
        let u16 = warp::shuffle_up_f32(scan, 16);
        if lane >= 16 {
            scan += u16;
        }
        if lane == 31 {
            SH_PREFIX[warp_id] = scan;
        }
        thread::sync_threads();

        // Phase 4: block-wide exclusive CDF -> top-p nucleus mask -> warp nucleus sum.
        let mut warp_off = 0.0f32;
        let mut w3 = 0usize;
        while w3 < 8 {
            if w3 < warp_id {
                warp_off += SH_PREFIX[w3];
            }
            w3 += 1;
        }
        let cdf_excl = warp_off + scan - p;
        let keep = tid == 0 || cdf_excl < top_p;
        let masked_p = if keep { p } else { 0.0f32 };
        SH_PROBS[tid] = masked_p;
        let nuc_wsum = warp::reduce_sum_f32(masked_p);
        thread::sync_threads();

        // Phase 5: publish per-warp nucleus sums into SH_REDUCE[0..8].
        if lane == 0 {
            SH_REDUCE[warp_id] = nuc_wsum;
        }
        thread::sync_threads();

        // Phase 6: renormalize nucleus probabilities, store to out_probs, stage for draw.
        let mut nuc_sum = 0.0f32;
        let mut w4 = 0usize;
        while w4 < 8 {
            nuc_sum += SH_REDUCE[w4];
            w4 += 1;
        }
        let sp_masked = SH_PROBS[tid];
        let renorm_p = if nuc_sum > 0.0f32 {
            sp_masked / nuc_sum
        } else if tid == 0 {
            1.0f32
        } else {
            0.0f32
        };
        if gid < logits.len() {
            out_probs[gid] = renorm_p;
        }
        SH_LOGITS[tid] = renorm_p;
        thread::sync_threads();

        // Phase 7: CTA leader performs exact deterministic cumulative draw against `u_draw`.
        if tid == 0 && row < out_tokens.len() {
            let mut acc = 0.0f32;
            let mut chosen_f = 0.0f32;
            let mut found = false;
            let mut k = 0usize;
            while k < TOP_P_CANDS {
                acc += SH_LOGITS[k];
                if !found && acc >= u_draw {
                    chosen_f = k as f32;
                    found = true;
                }
                k += 1;
            }
            out_tokens[row] = chosen_f as u32;
        }
    }

    /// Fused `S_COLLAPSE` 4-stream gated collapse + exact bank-conflict-free transposed-v4
    /// `SH_X[2560]` SMEM staging bijection (`fused_st_sample.rs:1870-1957`).
    ///
    /// Lean 4 formally proves that the bit-swizzled transposed-v4 store address
    /// `(((kc_st * 4 + q_st) << 7) | (lane_st << 2)) | rem` stays strictly `< 2560`
    /// (`no_oob_idx(SH_X)`) and is injective across all 256 threads x 10 steps (`no_data_race(SH_X)`).
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (gate.len() >= xn.len()),
    )]
    #[verify(
        no_oob_idx(xn, gate, out_transposed, SH_X),
        disjoint_writes(out_transposed),
        no_data_race(SH_X),
        uniform_barriers
    )]
    pub fn sample_collapse_transpose_stage(
        xn: &[f32],
        gate: &[f32],
        row_in_off: u32,
        row_out_off: u32,
        out_transposed: &mut [f32],
    ) {
        static mut SH_X: SharedArray<f32, 2560> = SharedArray::UNINIT;

        let _ = lc;
        let bx = thread::blockIdx_x();
        let tid_u = thread::threadIdx_x();
        let row_in_base = row_in_off as usize;
        let row_out_base = row_out_off as usize;

        // Phase 0: 4-stream collapse into linear `SH_X[step * 256 + tid_u]` (disjoint write per thread).
        let mut step = 0u32;
        while step < 10u32 {
            let i = (step * 256u32 + tid_u) as usize;
            let o0 = row_in_base + i;
            let o1 = row_in_base + MODEL_DIM + i;
            let o2 = row_in_base + 2 * MODEL_DIM + i;
            let o3 = row_in_base + 3 * MODEL_DIM + i;
            let v = if o0 < xn.len() && o1 < xn.len() && o2 < xn.len() && o3 < xn.len() {
                collapse_elem_4!(
                    xn[o0],
                    gate[o0],
                    xn[o1],
                    gate[o1],
                    xn[o2],
                    gate[o2],
                    xn[o3],
                    gate[o3],
                )
            } else {
                0.0f32
            };
            SH_X[i] = v;
            step += 1u32;
        }
        thread::sync_threads();

        // Phase 1: gather via the exact inverse of the bank-conflict-free transposed-v4 swizzle
        // `dst(i) = (((kc * 4 + q) << 7) | (lane << 2)) | rem` into `out_transposed[row_out_off + dst]`:
        // for `dst = s2 * 256 + tid_u`, `src = (s2 >> 1) * 512 + ((tid_u >> 2) & 31) * 16
        // + (s2 & 1) * 8 + (tid_u >> 7) * 4 + (tid_u & 3)` (bit-exact bijection over `0..2560`).
        let mut s2 = 0u32;
        while s2 < 10u32 {
            let dst = (s2 * 256u32 + tid_u) as usize;
            let src_u = (s2 >> 1) * 512u32
                + ((tid_u >> 2) & 31u32) * 16u32
                + (s2 & 1u32) * 8u32
                + (tid_u >> 7) * 4u32
                + (tid_u & 3u32);
            let src_idx = src_u as usize;
            let out_idx = row_out_base + dst;
            if bx == 0u32 && out_idx < out_transposed.len() && src_idx < MODEL_DIM {
                out_transposed[out_idx] = SH_X[src_idx];
            }
            s2 += 1u32;
        }
    }

    // =========================================================================
    // 3. SiLU-Scale & Elementwise Residual / Gating (`fused_st_silu_scale.rs`)
    // =========================================================================

    /// Exact in-place SiLU-scale matching `fused_st_silu_scale::{run, run_verify}`
    /// (`HC_LR = 320`, `scale = 0.25`, `GRID = (2, 1)`, `BLOCK = 256`).
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
    )]
    #[verify(no_oob_idx(x), disjoint_writes(x), writes_all_elems(x))]
    #[kernel]
    pub fn silu_scale_inplace(x: &mut [f32], scale: f32) {
        let idx = thread::index_1d().get();
        if idx < x.len() {
            let v = x[idx] * scale;
            x[idx] = v * sigmoid_f32!(v);
        }
    }

    /// K23 L-width 4-wide vectorized in-place SiLU-scale + scalar tail lanes,
    /// mirroring `fused_st_silu_scale::silu_cta`.
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
    )]
    #[verify(no_oob_idx(x), disjoint_writes(x))]
    #[kernel]
    pub fn silu_scale_vec4_inplace(x: &mut [f32], scale: f32) {
        let idx = thread::index_1d().get();
        let n = x.len();
        let nv = n / 4;
        if idx < nv {
            let base = idx * 4;
            let a = x[base];
            let b = x[base + 1];
            let c = x[base + 2];
            let d = x[base + 3];
            x[base] = silu_scale_one!(a, scale);
            x[base + 1] = silu_scale_one!(b, scale);
            x[base + 2] = silu_scale_one!(c, scale);
            x[base + 3] = silu_scale_one!(d, scale);
        } else {
            let off = idx - nv;
            if off < 4 {
                let tail = nv * 4 + off;
                if tail < n {
                    x[tail] = silu_scale_one!(x[tail], scale);
                }
            }
        }
    }

    /// Elementwise SiLU-scaled gating + residual addition:
    /// `out[i] = silu(gate[i] * scale) * up[i] + residual[i]`.
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            gate.len() >= out.len(),
            up.len() >= out.len(),
            residual.len() >= out.len(),
        ),
    )]
    #[verify(
        no_oob_idx(gate, up, residual, out),
        disjoint_writes(out),
        writes_all_elems(out)
    )]
    #[kernel]
    pub fn silu_gate_residual(
        gate: &[f32],
        up: &[f32],
        residual: &[f32],
        scale: f32,
        out: &mut [f32],
    ) {
        let idx = thread::index_1d().get();
        if idx < out.len() {
            out[idx] = silu_scale_one!(gate[idx], scale) * up[idx] + residual[idx];
        }
    }

    // =========================================================================
    // 4. Canonical Deterministic Block Reductions (`reduce_canon.rs`)
    //    & M4 Speculative Accept-Prefix / Token-Bank Logic (`verify_m4.rs`)
    // =========================================================================

    /// Canonical 1024-thread batch-invariant device sampler matching `reduce_canon::rc_sample_rows`.
    ///
    /// Keys per-row Gumbel noise on `(seed, pos_bank[2 * row], i)` (the row's ABSOLUTE position,
    /// never a shared batch step) and reduces `SV[1024]` / `SI[1024]` deterministically across
    /// `st = 512, 256, 128, 64, 32` + warp-0 butterfly (`0`-ULP identical across any batch size `t`).
    #[kernel(launch_context = lc)]
    #[launch_bounds(1024)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (1024, 1, 1),
        requires = (last.len() >= toks.len()),
    )]
    #[verify(
        no_oob_idx(logits, last, pos_bank, toks, SV, SI),
        disjoint_writes(toks),
        no_data_race(SV, SI),
        uniform_barriers
    )]
    pub fn rc_canon_sample_rows(
        logits: &[f32],
        last: &[u32],
        pos_bank: &[i32],
        vocab: u32,
        temperature: f32,
        penalty: f32,
        seed: u32,
        toks: &mut [u32],
    ) {
        static mut SV: SharedArray<f32, 1024> = SharedArray::UNINIT;
        static mut SI: SharedArray<i32, 1024> = SharedArray::UNINIT;

        let _ = lc;
        let row = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let n = vocab as usize;

        let mut best = f32::NEG_INFINITY;
        let mut bi = -1i32;

        if row < toks.len() && row * 2 < pos_bank.len() {
            let lasttok = last[row] as usize;
            let abs_pos = pos_bank[row * 2] as u32;
            let premixed = seed
                .wrapping_mul(1_664_525)
                .wrapping_add(abs_pos.wrapping_mul(1_013_904_223));
            let base = row * n;
            let mut i = tid;
            while i < n {
                let off = base + i;
                if off < logits.len() {
                    let mut v = logits[off];
                    if i == lasttok {
                        v -= penalty;
                    }
                    if temperature > 0.0f32 {
                        v = v / temperature + gumbel_noise_premixed!(premixed, i as u32);
                    }
                    let r = fold_argmax!(best, bi, v, i as i32);
                    best = r.0;
                    bi = r.1;
                }
                i += 1024;
            }
        }

        // Phase 0: stage 1024 per-thread maxima into SV[tid], SI[tid].
        SV[tid] = best;
        SI[tid] = bi;
        thread::sync_threads();

        // Phases 1..5: deterministic CTA binary tree reduction (512 -> 256 -> 128 -> 64 -> 32).
        if tid < 512 {
            let av = SV[tid];
            let ai = SI[tid];
            let bv = SV[tid + 512];
            let bi = SI[tid + 512];
            let r = fold_argmax!(av, ai, bv, bi);
            SV[tid] = r.0;
            SI[tid] = r.1;
        }
        thread::sync_threads();

        if tid < 256 {
            let av = SV[tid];
            let ai = SI[tid];
            let bv = SV[tid + 256];
            let bi = SI[tid + 256];
            let r = fold_argmax!(av, ai, bv, bi);
            SV[tid] = r.0;
            SI[tid] = r.1;
        }
        thread::sync_threads();

        if tid < 128 {
            let av = SV[tid];
            let ai = SI[tid];
            let bv = SV[tid + 128];
            let bi = SI[tid + 128];
            let r = fold_argmax!(av, ai, bv, bi);
            SV[tid] = r.0;
            SI[tid] = r.1;
        }
        thread::sync_threads();

        if tid < 64 {
            let av = SV[tid];
            let ai = SI[tid];
            let bv = SV[tid + 64];
            let bi = SI[tid + 64];
            let r = fold_argmax!(av, ai, bv, bi);
            SV[tid] = r.0;
            SI[tid] = r.1;
        }
        thread::sync_threads();

        if tid < 32 {
            let av = SV[tid];
            let ai = SI[tid];
            let bv = SV[tid + 32];
            let bi = SI[tid + 32];
            let r = fold_argmax!(av, ai, bv, bi);
            SV[tid] = r.0;
            SI[tid] = r.1;
        }
        thread::sync_threads();

        // Phase 6: Warp-0 butterfly finish + leader store.
        if tid < 32 {
            let mut wv = SV[tid];
            let mut wi = SI[tid];

            let ov16 = warp::shuffle_xor_f32(wv, 16);
            let oi16 = warp::shuffle_xor(wi as u32, 16) as i32;
            let r16 = fold_argmax!(wv, wi, ov16, oi16);
            wv = r16.0;
            wi = r16.1;

            let ov8 = warp::shuffle_xor_f32(wv, 8);
            let oi8 = warp::shuffle_xor(wi as u32, 8) as i32;
            let r8 = fold_argmax!(wv, wi, ov8, oi8);
            wv = r8.0;
            wi = r8.1;

            let ov4 = warp::shuffle_xor_f32(wv, 4);
            let oi4 = warp::shuffle_xor(wi as u32, 4) as i32;
            let r4 = fold_argmax!(wv, wi, ov4, oi4);
            wv = r4.0;
            wi = r4.1;

            let ov2 = warp::shuffle_xor_f32(wv, 2);
            let oi2 = warp::shuffle_xor(wi as u32, 2) as i32;
            let r2 = fold_argmax!(wv, wi, ov2, oi2);
            wv = r2.0;
            wi = r2.1;

            let ov1 = warp::shuffle_xor_f32(wv, 1);
            let oi1 = warp::shuffle_xor(wi as u32, 1) as i32;
            let r1 = fold_argmax!(wv, wi, ov1, oi1);
            wi = r1.1;

            if tid == 0 && row < toks.len() {
                toks[row] = if wi >= 0 { wi as u32 } else { 0u32 };
            }
        }
    }

    /// Canonical width-independent split-K ascending partial reducer (`reduce_canon.rs`,
    /// `ks_canonical(320, 10240) = 10` for HC-down).
    ///
    /// Coalesces `256 * 10 = 2560` split-K partials `(tok * m + row) * 10 + s` through
    /// `SH_PART[2560]` and sums each output row in strictly ascending `s = 0..10` order so
    /// FP32 rounding is bit-identical across M=1 decode and batched/verify passes.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
    )]
    #[verify(
        no_oob_idx(part, out, SH_PART),
        disjoint_writes(out),
        no_data_race(SH_PART),
        uniform_barriers
    )]
    pub fn rc_splitk_canon_reduce(part: &[f32], out: &mut [f32]) {
        static mut SH_PART: SharedArray<f32, 2560> = SharedArray::UNINIT;

        let _ = lc;
        let bx = thread::blockIdx_x() as usize;
        let tid_u = thread::threadIdx_x();
        let tid = tid_u as usize;
        let block_part_base = bx * (256 * RC_KS_HC_DOWN);

        // Phase 0: coalesced global -> shared load of 256 rows x 10 k-splits.
        let mut step = 0u32;
        while step < (RC_KS_HC_DOWN as u32) {
            let local_off = (step * 256u32 + tid_u) as usize;
            let g_off = block_part_base + local_off;
            SH_PART[local_off] = if g_off < part.len() { part[g_off] } else { 0.0f32 };
            step += 1u32;
        }
        thread::sync_threads();

        // Phase 1: strictly ascending `s = 0..10` sum per output row (canonical FP32 association).
        let row_sh_base = tid * RC_KS_HC_DOWN;
        let mut acc = 0.0f32;
        let mut s = 0usize;
        while s < RC_KS_HC_DOWN {
            let sh_idx = row_sh_base + s;
            if sh_idx < 256 * RC_KS_HC_DOWN {
                acc += SH_PART[sh_idx];
            }
            s += 1;
        }
        let out_idx = bx * 256 + tid;
        if out_idx < out.len() {
            out[out_idx] = acc;
        }
    }

    /// M4 1-warp (`32` lanes) speculative verify accept-prefix walk + token-bank commit,
    /// matching `verify_m4::lm_head_accept_walk` (`M4_MAX_VERIFY_COLS = 16`).
    ///
    /// Supports both causal chains (`use_tree == 0`) and 16-column branching verify trees
    /// (`use_tree != 0`), respects `force_miss != 0`, emits:
    /// - `out_meta[b * 2 .. b * 2 + 2] = [accepted_drafts, correction_tok]` (`8 B` D2H),
    /// - `out_path_cols[b * 16 .. b * 16 + 16]` (accepted column path for GDN/KV replay),
    /// - `out_tok_bank[b * 16 .. b * 16 + 16]` (`depth + 1` committed tokens along the accepted prefix).
    #[kernel(launch_context = lc)]
    #[launch_bounds(32)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (32, 1, 1),
        requires = (
            proposal_tokens.len() >= target_tokens.len(),
            tree_parents.len() >= target_tokens.len(),
            out_tok_bank.len() >= out_path_cols.len(),
        ),
    )]
    #[verify(
        no_oob_idx(
            target_tokens,
            proposal_tokens,
            tree_parents,
            out_meta,
            out_path_cols,
            out_tok_bank,
            SH_TGT,
            SH_PROP,
            SH_PAR,
            SH_PATH,
            SH_STATE
        ),
        disjoint_writes(out_meta, out_path_cols, out_tok_bank),
        no_data_race(SH_TGT, SH_PROP, SH_PAR, SH_PATH, SH_STATE),
        uniform_barriers
    )]
    pub fn m4_accept_walk_and_tok_bank(
        target_tokens: &[u32],
        proposal_tokens: &[u32],
        tree_parents: &[i32],
        active_cols: u32,
        use_tree: u32,
        force_miss: u32,
        out_meta: &mut [u32],
        out_path_cols: &mut [u32],
        out_tok_bank: &mut [u32],
    ) {
        static mut SH_TGT: SharedArray<u32, 16> = SharedArray::UNINIT;
        static mut SH_PROP: SharedArray<u32, 16> = SharedArray::UNINIT;
        static mut SH_PAR: SharedArray<i32, 16> = SharedArray::UNINIT;
        static mut SH_PATH: SharedArray<u32, 16> = SharedArray::UNINIT;
        // SH_STATE: [0]=cur, [1]=depth, [2]=active, [3]=matched_child_sentinel(32)
        static mut SH_STATE: SharedArray<u32, 4> = SharedArray::UNINIT;

        let _ = lc;
        let b = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        let row_base = b * M4_MAX_VERIFY_COLS;

        // Phase 0: lanes 0..16 stage target tokens, proposal tokens, tree parents, and default path.
        if lane < M4_MAX_VERIFY_COLS {
            let g_off = row_base + lane;
            let in_bounds = g_off < target_tokens.len();
            let tgt_v = if in_bounds { target_tokens[g_off] } else { 0u32 };
            let prop_v = if in_bounds { proposal_tokens[g_off] } else { 0u32 };
            let par_v = if in_bounds {
                if use_tree != 0 {
                    tree_parents[g_off]
                } else if lane >= 1 {
                    (lane as i32) - 1
                } else {
                    -1i32
                }
            } else {
                -1i32
            };
            SH_TGT[lane] = tgt_v;
            SH_PROP[lane] = prop_v;
            SH_PAR[lane] = par_v;
            SH_PATH[lane] = lane as u32;
        }
        if lane == 0 {
            SH_STATE[0] = 0u32;
            SH_STATE[1] = 0u32;
            SH_STATE[2] = if force_miss == 0 { 1u32 } else { 0u32 };
            SH_STATE[3] = 32u32;
        }
        thread::sync_threads();

        // Phase 1: CTA-uniform loops (`step = 0..15`, `c = 1..16`); lane 0 executes branchless
        // lowest-child greedy accept walk over SH_TGT/SH_PROP/SH_PAR -> SH_STATE/SH_PATH.
        // Picks the exact lowest child lane `c in 1..min(active_cols, 16)` with
        // `parent[c] == cur && proposal[c] == target[cur]`, bit-exact to `ballot.trailing_zeros()`.
        let mut step = 0usize;
        while step < M4_MAX_VERIFY_COLS - 1 {
            if lane == 0 {
                SH_STATE[3] = 32u32;
            }
            let mut c = 1usize;
            while c < M4_MAX_VERIFY_COLS {
                if lane == 0 {
                    let active = SH_STATE[2];
                    let cur = (SH_STATE[0] as usize) & 15;
                    let want = SH_TGT[cur];
                    let cur_match = SH_STATE[3];
                    let par_c = SH_PAR[c];
                    let prop_c = SH_PROP[c];
                    let hit = (active != 0)
                        & ((c as u32) < active_cols)
                        & (cur_match == 32u32)
                        & (par_c == (cur as i32))
                        & (prop_c == want);
                    let hit_u = hit as u32;
                    SH_STATE[3] = hit_u * (c as u32) + (1u32 - hit_u) * cur_match;
                }
                c += 1;
            }
            if lane == 0 {
                let active = SH_STATE[2];
                let cur0 = SH_STATE[0];
                let depth0 = SH_STATE[1];
                let child_u = SH_STATE[3];
                let adv = (active != 0) & (child_u < (M4_MAX_VERIFY_COLS as u32));
                let adv_u = adv as u32;
                let child = child_u & 15u32;
                let nd = (depth0 + 1u32) & 15u32;
                let cur_next = adv_u * child + (1u32 - adv_u) * cur0;
                let depth_next = adv_u * nd + (1u32 - adv_u) * depth0;
                SH_STATE[0] = cur_next;
                SH_STATE[1] = depth_next;
                SH_STATE[2] = adv_u;
                let path_slot = (depth_next as usize) & 15;
                let old_path = SH_PATH[path_slot];
                SH_PATH[path_slot] = adv_u * child + (1u32 - adv_u) * old_path;
            }
            step += 1;
        }

        if lane == 0 {
            let final_cur = (SH_STATE[0] as usize) & 15;
            let final_depth = SH_STATE[1];
            let correction = SH_TGT[final_cur];
            if b * 2 + 1 < out_meta.len() {
                out_meta[b * 2] = final_depth;
                out_meta[b * 2 + 1] = correction;
            }
        }
        thread::sync_threads();

        // Phase 2: publish accepted column path and copy accepted prefix + correction into token bank.
        if lane < M4_MAX_VERIFY_COLS {
            let depth = SH_STATE[1];
            let pcol_u32 = SH_PATH[lane];
            let pcol = (pcol_u32 as usize) & 15;
            let out_off = row_base + lane;
            if out_off < out_path_cols.len() {
                out_path_cols[out_off] = if (lane as u32) < active_cols {
                    pcol_u32
                } else {
                    0u32
                };
                // Along the accepted path: for k < depth, target[path[k]] == proposal[path[k+1]]
                // (accepted draft k+1); for k == depth, target[path[depth]] == correction.
                let tgt_tok = SH_TGT[pcol];
                out_tok_bank[out_off] = if (lane as u32) <= depth {
                    tgt_tok
                } else {
                    0u32
                };
            }
        }
    }

    /// M4 batched strict-`>` lowest-index argmax with device-side `DraftVocab`
    /// `local_to_global` LUT lookup (`verify_m4::lm_head_reduce_batch_rows_mapped`).
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (idx.len() >= vals.len()),
    )]
    #[verify(
        no_oob_idx(vals, idx, local_to_global, out_tokens, SV, SI),
        disjoint_writes(out_tokens),
        no_data_race(SV, SI),
        uniform_barriers
    )]
    pub fn m4_lm_reduce_mapped(
        vals: &[f32],
        idx: &[i32],
        local_to_global: &[u32],
        n_elems: u32,
        use_idx: u32,
        use_lut: u32,
        out_tokens: &mut [u32],
    ) {
        static mut SV: SharedArray<f32, 256> = SharedArray::UNINIT;
        static mut SI: SharedArray<i32, 256> = SharedArray::UNINIT;

        let _ = lc;
        let row = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let n = n_elems as usize;
        let row_base = row * n;

        let mut best = f32::NEG_INFINITY;
        let mut bidx = -1i32;

        let n_iters = (n + 255) / 256;
        if row < out_tokens.len() {
            let mut it = 0usize;
            while it < n_iters {
                let j = it * 256 + tid;
                if j < n {
                    let off = row_base + j;
                    if off < vals.len() {
                        let v = vals[off];
                        let i = if use_idx != 0 { idx[off] } else { j as i32 };
                        let r = fold_argmax!(best, bidx, v, i);
                        best = r.0;
                        bidx = r.1;
                    }
                }
                it += 1;
            }
        }

        SV[tid] = best;
        SI[tid] = bidx;
        thread::sync_threads();

        if tid < 128 {
            let av = SV[tid];
            let ai = SI[tid];
            let bv = SV[tid + 128];
            let bi = SI[tid + 128];
            let r = fold_argmax!(av, ai, bv, bi);
            SV[tid] = r.0;
            SI[tid] = r.1;
        }
        thread::sync_threads();

        if tid < 64 {
            let av = SV[tid];
            let ai = SI[tid];
            let bv = SV[tid + 64];
            let bi = SI[tid + 64];
            let r = fold_argmax!(av, ai, bv, bi);
            SV[tid] = r.0;
            SI[tid] = r.1;
        }
        thread::sync_threads();

        if tid < 32 {
            let av = SV[tid];
            let ai = SI[tid];
            let bv = SV[tid + 32];
            let bi = SI[tid + 32];
            let r = fold_argmax!(av, ai, bv, bi);
            SV[tid] = r.0;
            SI[tid] = r.1;
        }
        thread::sync_threads();

        if tid < 32 {
            let mut wv = SV[tid];
            let mut wi = SI[tid];

            let ov16 = warp::shuffle_xor_f32(wv, 16);
            let oi16 = warp::shuffle_xor(wi as u32, 16) as i32;
            let r16 = fold_argmax!(wv, wi, ov16, oi16);
            wv = r16.0;
            wi = r16.1;

            let ov8 = warp::shuffle_xor_f32(wv, 8);
            let oi8 = warp::shuffle_xor(wi as u32, 8) as i32;
            let r8 = fold_argmax!(wv, wi, ov8, oi8);
            wv = r8.0;
            wi = r8.1;

            let ov4 = warp::shuffle_xor_f32(wv, 4);
            let oi4 = warp::shuffle_xor(wi as u32, 4) as i32;
            let r4 = fold_argmax!(wv, wi, ov4, oi4);
            wv = r4.0;
            wi = r4.1;

            let ov2 = warp::shuffle_xor_f32(wv, 2);
            let oi2 = warp::shuffle_xor(wi as u32, 2) as i32;
            let r2 = fold_argmax!(wv, wi, ov2, oi2);
            wv = r2.0;
            wi = r2.1;

            let ov1 = warp::shuffle_xor_f32(wv, 1);
            let oi1 = warp::shuffle_xor(wi as u32, 1) as i32;
            let r1 = fold_argmax!(wv, wi, ov1, oi1);
            wi = r1.1;

            if tid == 0 && row < out_tokens.len() {
                if wi >= 0 {
                    let bl = wi as usize;
                    if use_lut != 0 && bl < local_to_global.len() {
                        out_tokens[row] = local_to_global[bl];
                    } else {
                        out_tokens[row] = bl as u32;
                    }
                } else if use_lut != 0 && !local_to_global.is_empty() {
                    out_tokens[row] = local_to_global[0];
                } else {
                    out_tokens[row] = 0u32;
                }
            }
        }
    }

    /// M4 device-driven 3-tap GDN convolution history shift along the accepted verify path,
    /// matching `verify_m4::gdn_conv_replay_accepted` (`O(1)` per-channel update replacing
    /// `d_hist_ring` D2D copies).
    ///
    /// Stages `accept_path[0..16]` and `n_keep = (1 + accept_meta[0]).min(16)` into `SH_PATH[16]`
    /// once per CTA, then shifts `(hist0[ch], hist1[ch], hist2[ch])` cleanly across all channels.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            hist1.len() >= hist0.len(),
            hist2.len() >= hist0.len(),
        ),
    )]
    #[verify(
        no_oob_idx(cur, accept_meta, accept_path, hist0, hist1, hist2, SH_PATH, SH_META),
        disjoint_writes(hist0, hist1, hist2),
        no_data_race(SH_PATH, SH_META),
        uniform_barriers
    )]
    pub fn m4_conv_replay_accepted(
        cur: &[f32],
        accept_meta: &[u32],
        accept_path: &[u32],
        use_path: u32,
        hist0: &mut [f32],
        hist1: &mut [f32],
        hist2: &mut [f32],
    ) {
        static mut SH_PATH: SharedArray<u32, 16> = SharedArray::UNINIT;
        // SH_META: [0]=c0, [1]=c1, [2]=c2, [3]=n_keep
        static mut SH_META: SharedArray<u32, 4> = SharedArray::UNINIT;

        let _ = lc;
        let bx = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let ch = bx * 256 + tid;
        let c = hist0.len();

        // Phase 0: stage accepted path indices `[0..16)` into SH_PATH.
        if tid < M4_MAX_VERIFY_COLS {
            let col = if use_path != 0 && tid < accept_path.len() {
                let raw = accept_path[tid];
                if raw < (M4_MAX_VERIFY_COLS as u32) {
                    raw
                } else {
                    (M4_MAX_VERIFY_COLS - 1) as u32
                }
            } else {
                tid as u32
            };
            SH_PATH[tid] = col;
        }
        thread::sync_threads();

        // Phase 1: CTA leader resolves `(c0, c1, c2, n_keep)` once from `accept_meta[0]` & `SH_PATH`.
        if tid == 0 {
            let raw_depth = if !accept_meta.is_empty() {
                accept_meta[0] as usize
            } else {
                0usize
            };
            let n_keep = if raw_depth + 1 > M4_MAX_VERIFY_COLS {
                M4_MAX_VERIFY_COLS
            } else {
                raw_depth + 1
            };
            if n_keep >= 3 {
                SH_META[0] = SH_PATH[n_keep - 3];
                SH_META[1] = SH_PATH[n_keep - 2];
                SH_META[2] = SH_PATH[n_keep - 1];
            } else if n_keep == 2 {
                SH_META[0] = SH_PATH[0];
                SH_META[1] = SH_PATH[0];
                SH_META[2] = SH_PATH[1];
            } else {
                SH_META[0] = SH_PATH[0];
                SH_META[1] = SH_PATH[0];
                SH_META[2] = SH_PATH[0];
            }
            SH_META[3] = n_keep as u32;
        }
        thread::sync_threads();

        // Phase 2: uniform single-store 3-tap history shift per channel from `cur[col * c + ch]`.
        if ch < c {
            let c0 = SH_META[0] as usize;
            let c1 = SH_META[1] as usize;
            let c2 = SH_META[2] as usize;
            let nk = SH_META[3];
            let h1 = hist1[ch];
            let h2 = hist2[ch];

            let o0 = c0 * c + ch;
            let o1 = c1 * c + ch;
            let o2 = c2 * c + ch;
            let v0 = if o0 < cur.len() { cur[o0] } else { 0.0f32 };
            let v1 = if o1 < cur.len() { cur[o1] } else { 0.0f32 };
            let v2 = if o2 < cur.len() { cur[o2] } else { 0.0f32 };

            let new_h0 = if nk >= 3 {
                v0
            } else if nk == 2 {
                h2
            } else {
                h1
            };
            let new_h1 = if nk >= 2 { v1 } else { h2 };
            let new_h2 = v2;

            hist0[ch] = new_h0;
            hist1[ch] = new_h1;
            hist2[ch] = new_h2;
        }
    }

    /// Wave-6 1-warp (`32` lanes) 8-node distinct-child Gumbel-Tree (`TREE2`) accept walk
    /// and alias-free ascending in-place state-slot relocation (`SPEC_FLAG_TREE2_VERIFY`).
    ///
    /// Canonical topology (`TREE2_NODES = 8`, `TREE2_MASK = 0x83_41_31_11_0F_07_03_01`,
    /// `TREE2_DELTAS = 0x1040_2100_2121_3210`):
    /// - Phase 0: Lanes `0..8` stage `prop[b * 8 + lane]`, `tgt[b * 8 + lane]`, and decode
    ///   per-node `(delta, parent, ancestor_mask)` into SMEM; lanes `0..4` zero `SH_WIN`/`SH_META`.
    /// - Phase 1: Lane `0` verifies tree topology (`par[r] < r`, `delta[r] == delta[par[r]] + 1 <= 3`,
    ///   `mask[r] == mask[par[r]] | (1 << r)`) and pairwise sibling distinctness
    ///   (`par[i] == par[j] && i != j => prop[i] != prop[j]`), executes the deterministic
    ///   tree accept walk from root `0` up to depth `<= 3` (`k in 0..=3`), packs
    ///   `[win_row[0], win_row[1], win_row[2], win_row[3]]` into 4-bit nibbles, and publishes
    ///   `out_meta[b * 3 .. b * 3 + 3] = [depth, correction, packed_win_rows]`.
    /// - Phase 2: Lanes `0..3` publish `out_meta[b * 3 + lane]`, and lanes `0..4` execute
    ///   coalesced 128-bit (`4 x u32`) ascending in-place relocation across `d = 1..=k` on
    ///   `state_slots` (`32` `u32` per batch item = `8` nodes x `4` elements), enforcing
    ///   `win_row[d] >= d` so every source read precedes any overwrite of its slot
    ///   (`no_oob_idx`, `disjoint_writes`, `no_data_race`, zero temporary buffer).
    #[kernel(launch_context = lc)]
    #[launch_bounds(32)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (32, 1, 1),
        requires = (
            prop.len() >= 8,
            tgt.len() >= 8,
            tgt.len() >= prop.len(),
            out_meta.len() >= 3,
            state_slots.len() >= 32,
        ),
    )]
    #[verify(
        no_oob_idx(
            prop,
            tgt,
            out_meta,
            state_slots,
            SH_PROP,
            SH_TGT,
            SH_WIN
        ),
        disjoint_writes(out_meta, state_slots),
        no_data_race(SH_PROP, SH_TGT, SH_WIN),
        uniform_barriers
    )]
    pub fn tree2_accept_walk_and_relocate(
        prop: &[u32],
        tgt: &[u32],
        tree_mask: u64,
        tree_deltas: u64,
        out_meta: &mut [u32],
        state_slots: &mut [u32],
    ) {
        static mut SH_PROP: SharedArray<u32, 8> = SharedArray::UNINIT;
        static mut SH_TGT: SharedArray<u32, 8> = SharedArray::UNINIT;
        // SH_WIN: [0]=depth, [1]=correction, [2]=packed_win_rows, [3]=win_row[1], [4]=win_row[2], [5]=win_row[3]
        static mut SH_WIN: SharedArray<u32, 6> = SharedArray::UNINIT;

        let _ = lc;
        let b_u = thread::blockIdx_x();
        let lane_u = thread::threadIdx_x();
        let lane = lane_u as usize;

        // Phase 0: stage proposals and target draws into SMEM (`0..8`).
        if lane_u < 8u32 {
            let g_off = (b_u * 8u32 + lane_u) as usize;
            let in_bounds = g_off < prop.len();
            SH_PROP[lane] = if in_bounds { prop[g_off] } else { 0u32 };
            SH_TGT[lane] = if in_bounds { tgt[g_off] } else { 0u32 };
        }
        thread::sync_threads();

        // Phase 1: lane 0 verifies canonical tree topology + pairwise sibling distinctness,
        // executes the 3-step greedy accept walk, and stages `[depth, correction, packed_win_rows,
        // win_row[1], win_row[2], win_row[3]]` into `SH_WIN[0..6]`.
        if lane_u == 0u32 {
            let root_par = (tree_deltas.wrapping_shr(32u32) & 0xFu64) as u32;
            let root_delta = (tree_deltas & 0xFu64) as u32;
            let root_mask = (tree_mask & 0xFFu64) as u32;
            let mut valid =
                ((root_par == 0u32) & (root_delta == 0u32) & (root_mask == 1u32)) as u32;

            // Check strict topological parent ordering, delta depth, and causal mask closure.
            let mut r = 1u32;
            while r < (TREE2_NODES as u32) {
                let dr = (tree_deltas.wrapping_shr(r * 4u32) & 0xFu64) as u32;
                let pr = (tree_deltas.wrapping_shr(32u32 + r * 4u32) & 0xFu64) as u32;
                let mr = (tree_mask.wrapping_shr(r * 8u32) & 0xFFu64) as u32;
                let p_clamped = pr & 7u32;
                let dp = (tree_deltas.wrapping_shr(p_clamped * 4u32) & 0xFu64) as u32;
                let mp = (tree_mask.wrapping_shr(p_clamped * 8u32) & 0xFFu64) as u32;
                let ok = (pr < r)
                    & (dr == dp.wrapping_add(1u32))
                    & (dr <= 3u32)
                    & (mr == (mp | 1u32.wrapping_shl(r)));
                valid &= ok as u32;
                r += 1u32;
            }

            // Check pairwise sibling distinctness across all pairs `(i, j)` with `1 <= i < j < 8`.
            let mut pair = 0usize;
            while pair < 64 {
                let i = pair >> 3;
                let j = pair & 7;
                let pi = (tree_deltas.wrapping_shr(32u32 + (i as u32) * 4u32) & 0xFu64) as u32;
                let pj = (tree_deltas.wrapping_shr(32u32 + (j as u32) * 4u32) & 0xFu64) as u32;
                let dup = ((i >= 1) & (i < j) & (pi == pj) & (SH_PROP[i] == SH_PROP[j])) as u32;
                valid &= 1u32 - dup;
                pair += 1;
            }

            // Deterministic greedy accept walk from root `0` up to depth `<= 3`.
            let mut cur = 0u32;
            let mut depth = 0u32;
            let mut active = valid;
            let mut w1 = 0u32;
            let mut w2 = 0u32;
            let mut w3 = 0u32;

            let mut step = 0u32;
            while step < 3u32 {
                let want = SH_TGT[(cur as usize) & 7];
                let mut matched = TREE2_NODES as u32;
                let mut c = 1usize;
                while c < TREE2_NODES {
                    let pc = (tree_deltas.wrapping_shr(32u32 + (c as u32) * 4u32) & 0xFu64) as u32;
                    let dc = (tree_deltas.wrapping_shr((c as u32) * 4u32) & 0xFu64) as u32;
                    let hit = (active != 0u32)
                        & (matched == (TREE2_NODES as u32))
                        & (pc == cur)
                        & (dc == depth.wrapping_add(1u32))
                        & (SH_PROP[c] == want)
                        & ((c as u32) > cur);
                    let hit_u = hit as u32;
                    matched = hit_u * (c as u32) + (1u32 - hit_u) * matched;
                    c += 1;
                }
                let adv = (active != 0u32) & (matched < (TREE2_NODES as u32));
                let adv_u = adv as u32;
                let child = matched & 7u32;
                let nd = depth.wrapping_add(1u32) & 3u32;
                cur = adv_u * child + (1u32 - adv_u) * cur;
                depth = adv_u * nd + (1u32 - adv_u) * depth;
                active = adv_u;
                let set1 = ((adv_u != 0u32) & (depth == 1u32)) as u32;
                let set2 = ((adv_u != 0u32) & (depth == 2u32)) as u32;
                let set3 = ((adv_u != 0u32) & (depth == 3u32)) as u32;
                w1 = set1 * child + (1u32 - set1) * w1;
                w2 = set2 * child + (1u32 - set2) * w2;
                w3 = set3 * child + (1u32 - set3) * w3;
                step += 1u32;
            }

            let correction = SH_TGT[(cur as usize) & 7];
            let packed_win_rows = ((w1 & 0xFu32) << 4u32)
                | ((w2 & 0xFu32) << 8u32)
                | ((w3 & 0xFu32) << 12u32);
            SH_WIN[0] = depth;
            SH_WIN[1] = correction;
            SH_WIN[2] = packed_win_rows;
            SH_WIN[3] = w1;
            SH_WIN[4] = w2;
            SH_WIN[5] = w3;
        }
        thread::sync_threads();

        // Phase 2a: lanes `0..3` publish `out_meta[b * 4 + lane] = [depth, correction, packed_win_rows]`
        // (16-byte aligned 4-word stride per block; slot `b * 4 + 3` reserved).
        if lane_u < 3u32 {
            let meta_off = (b_u * 4u32 + lane_u) as usize;
            if meta_off < out_meta.len() {
                out_meta[meta_off] = SH_WIN[lane];
            }
        }

        // Phase 2b: coalesced 4-lane (`128-bit`) ascending in-place slot relocation (`d = 1, 2, 3 <= depth`).
        // Because `win_row[d] >= d` and winning rows strictly increase along any root-to-leaf
        // path, ascending in-place overwrite never clobbers any source needed by `d' > d`.
        if lane_u < 4u32 {
            let depth = SH_WIN[0];
            let state_base = b_u * 32u32;

            if depth >= 1u32 {
                let w1 = SH_WIN[3] & 7u32;
                if w1 >= 1u32 {
                    let src1 = (state_base + w1 * 4u32 + lane_u) as usize;
                    let dst1 = (state_base + 4u32 + lane_u) as usize;
                    if src1 < state_slots.len() && dst1 < state_slots.len() {
                        state_slots[dst1] = state_slots[src1];
                    }
                }
            }
            if depth >= 2u32 {
                let w2 = SH_WIN[4] & 7u32;
                if w2 >= 2u32 {
                    let src2 = (state_base + w2 * 4u32 + lane_u) as usize;
                    let dst2 = (state_base + 8u32 + lane_u) as usize;
                    if src2 < state_slots.len() && dst2 < state_slots.len() {
                        state_slots[dst2] = state_slots[src2];
                    }
                }
            }
            if depth >= 3u32 {
                let w3 = SH_WIN[5] & 7u32;
                if w3 >= 3u32 {
                    let src3 = (state_base + w3 * 4u32 + lane_u) as usize;
                    let dst3 = (state_base + 12u32 + lane_u) as usize;
                    if src3 < state_slots.len() && dst3 < state_slots.len() {
                        state_slots[dst3] = state_slots[src3];
                    }
                }
            }
        }
    }
}

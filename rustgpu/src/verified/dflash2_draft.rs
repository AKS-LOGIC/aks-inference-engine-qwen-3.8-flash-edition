//! Track P4 (`dflash2_draft`): Formally verified DFlash2 5-layer speculative drafter kernels
//! (`incoai/Qwen3.8-Flash-Next-DFlash2`) using `cuda-oxide` `oxide-proofs-preview`
//! (`#[launch_contract]` + `#[verify(...)]` + Lean 4 `v4.33.1`, `0 sorryAx`).
//!
//! # Independent Architectural & Allocation Specification (Anti-Circularity)
//! Every dimension, buffer capacity, SMEM bound, and launch contract below is derived strictly from
//! the independent model geometry and host device allocations — never from kernel loops:
//! - `crates/core/src/lib.rs` (`FLASH_NEXT`): `hidden = 2560`, `vocab = 248_320`, `hc_count = 4`
//!   (`hc_dim = 10_240`), `layers = 48`.
//! - `crates/engine/src/dflash2_forward.rs:19-44` & `DFlash2ForwardBuffers::allocate_with_arena_slot`
//!   (`:737-832`): `num_layers = 5`, `target_layers = [5, 15, 25, 35, 45]`, `feature_dim = 12_800`,
//!   `q_dim = 4096` (`32 x 128`), `kv_dim = 1024` (`8 x 128`), `gqa = 4`, `intermediate = 7680`,
//!   `conv_groups = 160` (`x 16 ch = 2560`), `sliding_window = 2048` (`d_ctx_{k,v}_ring = 2,097,152`
//!   f32/layer), `block_size <= 8` (`W = 4` long-context cap, `W = 8` short-context), `eps = 1e-6`,
//!   `rope_theta = 10_000.0`.
//! - `crates/engine/src/draft_vocab.rs:5,24,32,35`: sliced hot-token draft vocab `79_591` rows
//!   (`< 248_320`), `HEAD_CTA_TILE = 8`, `FP8_SCALE_GROUP = 32` (`80` groups for `2560`).
//! - Fused CTA budget (`rustgpu/src/kernels/fused.rs`): `FUSED_THREADS = 256`, `FUSED_CTAS = 376`,
//!   Bank-0 SMEM arena ceiling `<= 24,576 B` (`6,144` f32 words; CTA SMEM `48 KiB`).
//!
//! # Verified Kernel Inventory (`12` kernels, `0` `unsafe` blocks, Bank-0 SMEM `<= 24,576 B`)
//! 1.  `dq_residual_vec_add`            — 1D residual add (`fused_st_dq_vec_add.rs` SID 89)
//! 2.  `dq_extract_stream0_hc`          — 4-stream HC stream-0 extract (`fused_st_dq_extract_stream0.rs` SID 85)
//! 3.  `dq_tap_hc_mean_batch`           — 5-tap 4-stream HC mean concat (`fused_st_dq_tap_hc_mean_batch.rs` SID 83)
//! 4.  `dq_rmsnorm_2560`                — 2560-dim Bank-0 SMEM cached RMSNorm (`fused_st_dq_rmsnorm.rs` / `final_norm`)
//! 5.  `dq_conv2_step_160`              — 160-group x 16-ch balanced 4-subwarp 2-tap dynamic depthwise conv (SID 69)
//! 6.  `dq_qkv_head_norm_rope_ring`     — 128-dim Q/K head RMSNorm + NeoX RoPE + 2048-slot circular KV ring (SID 75/87)
//! 7.  `dq_block_attn_gqa4_tile`        — `T = 16` KV SMEM tiled GQA-4 sliding-window attn (8/8 warps @ `W = 4`, SID 73)
//! 8.  `dq_mlp_swiglu_2560_7680`        — 2560 -> 7680 Bank-0 staging + 8-warp Gate/Up reduce + SwiGLU (SID 79)
//! 9.  `dq_out_proj_conv_add_4096_2560` — 2-chunk 4096 -> 2560 proj + fused `conv2_finish` + residual add (SID 77)
//! 10. `dq_tap_proj_12800_2560`         — 5-chunk 12800 -> 2560 target-tap projection (SID 64)
//! 11. `dq_lm_head_argmax_2560`         — 2560-dim sliced `lm_head` vocab sweep + argmax + `l2g` remap (SID 90/91)
//! 12. `dq_mxfp8_stage_quant_80g`       — 80-group (2560-col) quad-butterfly E4M3 amax/scale Bank-0 SMEM staging

use cuda_device::{
    SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread, verify, warp,
};

pub const TRACK_NAME: &str = "dflash2_draft";

/// Independent architectural constants from `aks_core::FLASH_NEXT`, `dflash2_forward.rs`,
/// and `draft_vocab.rs`.
pub const BLOCK_SIZE: u32 = 256;
pub const HEAD_BLOCK_SIZE: u32 = 128;
pub const WARPS_PER_BLOCK: usize = 8;
pub const FLASH_NEXT_HC_COUNT: usize = 4;
pub const FLASH_NEXT_HC_DIM: usize = FLASH_NEXT_HC_COUNT * DFLASH2_HIDDEN_SIZE; // 10_240
pub const FLASH_NEXT_FULL_VOCAB: u32 = 248_320;
pub const DFLASH2_SLICED_DRAFT_VOCAB: u32 = 79_591;
pub const DFLASH2_NUM_LAYERS: usize = 5;
pub const DFLASH2_HIDDEN_SIZE: usize = 2560;
pub const DFLASH2_ROW_STRIDE_POW2: usize = 4096;
pub const DFLASH2_SCALE_STRIDE_POW2: usize = 128;
pub const DFLASH2_NUM_Q_HEADS: usize = 32;
pub const DFLASH2_NUM_KV_HEADS: usize = 8;
pub const DFLASH2_HEAD_DIM: usize = 128;
pub const DFLASH2_HALF_HEAD_DIM: usize = 64;
pub const DFLASH2_Q_DIM: usize = 4096;
pub const DFLASH2_KV_DIM: usize = 1024;
pub const DFLASH2_GQA_RATIO: usize = 4;
pub const DFLASH2_INTERMEDIATE_SIZE: usize = 7680;
pub const DFLASH2_NUM_TAPS: usize = 5;
pub const DFLASH2_FEATURE_DIM: usize = 12800;
pub const DFLASH2_CONV_GROUP_SIZE: usize = 16;
pub const DFLASH2_CONV_NUM_GROUPS: usize = 160;
pub const DFLASH2_SLIDING_WINDOW: usize = 2048;
pub const DFLASH2_DRAFT_BLOCK_SIZE: usize = 8;
pub const DFLASH2_LONG_CTX_W: usize = 4;
pub const DFLASH2_KV_TILE: usize = 16;
pub const DFLASH2_MXFP8_GROUP_SIZE: usize = 32;
pub const DFLASH2_MXFP8_GROUPS_2560: usize = 80;
pub const DFLASH2_RMS_NORM_EPS: f32 = 1e-6;
pub const DFLASH2_ROPE_THETA: f64 = 10_000.0;

const _: () = assert!(
    DFLASH2_HIDDEN_SIZE == 10 * (BLOCK_SIZE as usize)
        && FLASH_NEXT_HC_DIM == 4 * DFLASH2_HIDDEN_SIZE
        && DFLASH2_Q_DIM == DFLASH2_NUM_Q_HEADS * DFLASH2_HEAD_DIM
        && DFLASH2_KV_DIM == DFLASH2_NUM_KV_HEADS * DFLASH2_HEAD_DIM
        && DFLASH2_GQA_RATIO == DFLASH2_NUM_Q_HEADS / DFLASH2_NUM_KV_HEADS
        && DFLASH2_CONV_NUM_GROUPS * DFLASH2_CONV_GROUP_SIZE == DFLASH2_HIDDEN_SIZE
        && DFLASH2_FEATURE_DIM == DFLASH2_NUM_TAPS * DFLASH2_HIDDEN_SIZE
        && DFLASH2_MXFP8_GROUPS_2560 * DFLASH2_MXFP8_GROUP_SIZE == DFLASH2_HIDDEN_SIZE
        && DFLASH2_SLIDING_WINDOW == 2048
        && DFLASH2_SLICED_DRAFT_VOCAB < FLASH_NEXT_FULL_VOCAB
);

/// Branch-free IEEE-754 `|x|` (clears sign bit; zero CFG diamonds before barriers).
macro_rules! dq_abs_f32 {
    ($x:expr) => {
        f32::from_bits(($x as f32).to_bits() & 0x7fff_ffffu32)
    };
}

/// Branch-free IEEE-754 `max(a, b)` for finite values (zero CFG diamonds before barriers).
macro_rules! dq_max_f32 {
    ($a:expr, $b:expr) => {{
        let __a: f32 = $a;
        let __b: f32 = $b;
        0.5f32 * ((__a + __b) + dq_abs_f32!(__a - __b))
    }};
}

/// Branch-free IEEE-754 `min(a, b)` for finite values (zero CFG diamonds before barriers).
macro_rules! dq_min_f32 {
    ($a:expr, $b:expr) => {{
        let __a: f32 = $a;
        let __b: f32 = $b;
        0.5f32 * ((__a + __b) - dq_abs_f32!(__a - __b))
    }};
}

/// Pure-Rust IEEE-754 `1 / sqrt(x)` macro (bit-level seed + 3 Newton-Raphson iterations).
/// Lexically expanded inline: zero `mir.call`, zero `unsafe`, zero branches, `< 1 ULP` error.
macro_rules! dq_rsqrt_f32 {
    ($x:expr) => {{
        let __x: f32 = $x;
        let __half = 0.5f32 * __x;
        let mut __y = f32::from_bits(0x5f37_5a86u32.wrapping_sub(__x.to_bits() >> 1));
        __y = __y * (1.5f32 - __half * __y * __y);
        __y = __y * (1.5f32 - __half * __y * __y);
        __y = __y * (1.5f32 - __half * __y * __y);
        __y
    }};
}

/// Branch-free IEEE-754 `exp(x)` macro via magic-constant rounding + Cody-Waite `2^k * exp(r)`
/// (`|r| <= ln(2)/2`) + degree-6 polynomial. Zero `mir.call`, zero `unsafe`, zero CFG branches.
macro_rules! dq_exp_f32 {
    ($x:expr) => {{
        let __xc = dq_min_f32!(dq_max_f32!($x as f32, -87.0f32), 88.0f32);
        let __fx = __xc * 1.4426950408889634f32;
        let __kf = (__fx + 12_582_912.0f32) - 12_582_912.0f32;
        let __k = __kf as i32;
        let __r = (__xc - __kf * 0.693359375f32) + __kf * 2.12194440e-4f32;
        let __p = 1.0f32
            + __r * (1.0f32
                + __r * (0.5f32
                    + __r * (0.16666667f32
                        + __r * (0.041666668f32
                            + __r * (0.008333334f32 + __r * 0.0013888889f32)))));
        let __scale = f32::from_bits(((__k + 127) as u32) << 23);
        __p * __scale
    }};
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// 1. 1D residual vector add (`fused_st_dq_vec_add.rs` SID 89):
    ///    `residual[i] = residual[i] + delta[i]` over `d_residual` / `d_h_conv` (`[B * 2560]`).
    ///    Proves global `no_oob_idx`, `disjoint_writes`, and full coverage `writes_all_elems`.
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (delta.len() >= residual.len()),
    )]
    #[verify(
        no_oob_idx(delta, residual),
        disjoint_writes(residual),
        writes_all_elems(residual)
    )]
    #[kernel]
    pub fn dq_residual_vec_add(delta: &[f32], residual: &mut [f32]) {
        let idx = thread::index_1d().get();
        if idx < residual.len() {
            residual[idx] = residual[idx] + delta[idx];
        }
    }

    /// 2. 4-stream Hyper-Connection stream-0 extraction (`fused_st_dq_extract_stream0.rs` SID 85):
    ///    Pulls stream 0 of `d_embed_hc[B, 4, 2560]` (`FLASH_NEXT.hc_count = 4`, `hidden = 2560`)
    ///    into `d_residual[B, 2560]` on the exact production `grid = (10 * B, 1)` layout.
    ///    Proves `no_oob_idx`, `disjoint_writes`, and full coverage `writes_all_elems`.
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (embed_hc.len() >= residual.len()),
    )]
    #[verify(
        no_oob_idx(embed_hc, residual),
        disjoint_writes(residual),
        writes_all_elems(residual)
    )]
    #[kernel]
    pub fn dq_extract_stream0_hc(embed_hc: &[f32], residual: &mut [f32]) {
        let idx = thread::index_1d().get();
        if idx < residual.len() {
            let tok = idx / 2560;
            let col = idx % 2560;
            let src = tok * 10240 + col;
            let val = if src < embed_hc.len() { embed_hc[src] } else { 0.0f32 };
            residual[idx] = val;
        }
    }

    /// 3. 5-tap 4-stream HC mean concatenation (`fused_st_dq_tap_hc_mean_batch.rs` SID 83):
    ///    Averages the `4` HC streams (`FLASH_NEXT.hc_count = 4`: `s0, s1, s2, s3`) across all
    ///    5 target tap layers (`[5, 15, 25, 35, 45]` -> `B * 12,800` elems).
    ///    Proves `no_oob_idx(s0, s1, s2, s3, taps_out)`, `disjoint_writes(taps_out)`, and `writes_all_elems(taps_out)`.
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            s0.len() >= taps_out.len(),
            s1.len() >= taps_out.len(),
            s2.len() >= taps_out.len(),
            s3.len() >= taps_out.len(),
        ),
    )]
    #[verify(
        no_oob_idx(s0, s1, s2, s3, taps_out),
        disjoint_writes(taps_out),
        writes_all_elems(taps_out)
    )]
    #[kernel]
    pub fn dq_tap_hc_mean_batch(
        s0: &[f32],
        s1: &[f32],
        s2: &[f32],
        s3: &[f32],
        taps_out: &mut [f32],
    ) {
        let idx = thread::index_1d().get();
        if idx < taps_out.len() {
            taps_out[idx] = 0.25f32 * (s0[idx] + s1[idx] + s2[idx] + s3[idx]);
        }
    }

    /// 4. 2560-dim Bank-0 SMEM-cached RMSNorm (`fused_st_dq_rmsnorm.rs` & `fused_st_dq_final_norm.rs`):
    ///    1 CTA per draft token (`B in 1..=8`), 256 threads (`10` strided elements/thread = `2560`).
    ///    - `X_TILE[2560]` (`10,240 B`) caches `x[bx, 0..2560]` in Bank-0 SMEM.
    ///    - `WARP_SQ[8]` (`32 B`) reduces 8 warp sums across `thread::sync_threads()`.
    ///    - Writes exact `2560` normalized elements per token into 4096-aligned output slabs.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
    )]
    #[verify(
        no_oob_idx(x, w, out, X_TILE, WARP_SQ),
        disjoint_writes(out),
        no_data_race(X_TILE, WARP_SQ),
        uniform_barriers
    )]
    pub fn dq_rmsnorm_2560(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
        static mut X_TILE: SharedArray<f32, 2560> = SharedArray::UNINIT;
        static mut WARP_SQ: SharedArray<f32, 8> = SharedArray::UNINIT;

        let _ = lc;
        let bx = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let warp_id = tid >> 5;
        let lane = tid & 31;

        let mut sq = 0.0f32;
        let mut k = 0usize;
        while k < 10 {
            let col = k * 256 + tid;
            let in_idx = bx * 2560 + col;
            let v = if in_idx < x.len() { x[in_idx] } else { 0.0f32 };
            X_TILE[col] = v;
            sq += v * v;
            k += 1;
        }
        let wsq = warp::reduce_sum_f32(sq);
        if lane == 0 {
            WARP_SQ[warp_id] = wsq;
        }
        thread::sync_threads();

        let mut tot = 0.0f32;
        let mut wi = 0usize;
        while wi < 8 {
            tot += WARP_SQ[wi];
            wi += 1;
        }
        let inv_rms = dq_rsqrt_f32!(tot / 2560.0f32 + eps);

        let mut k2 = 0usize;
        while k2 < 10 {
            let col = k2 * 256 + tid;
            let out_idx = bx * 4096 + col;
            if out_idx < out.len() && col < w.len() {
                out[out_idx] = X_TILE[col] * inv_rms * w[col];
            }
            k2 += 1;
        }
    }

    /// 5. 160-group x 16-ch balanced 4-subwarp 2-tap dynamic depthwise conv (`fused_st_dq_conv2_step.rs`):
    ///    1 CTA per conv group `g in 0..160` (`160 * 16 = 2560` channels), up to `B = 8` tokens.
    ///    - Phase 0: 8 warps = `2` taps (`tid >> 7`) x `4` sub-warps (`(tid >> 5) & 3`) each dot
    ///      `640` balanced columns (`k * 128 + (tid & 127)`, `k in 0..20`);
    ///      `lane == 0` publishes `DELTA_SH[tap*32 + t*4 + sub_w]`; `tid < 32` stages `BASE_K[tid]`.
    ///    - Phase 1 (`tid < 128`): sums the 4 sub-warp partials and writes exact zero-padding
    ///      grouped `[160, 8, 16]` causal 2-tap conv output at `out[g * 128 + tid]`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
    )]
    #[verify(
        no_oob_idx(x, kernel_proj, base_kernel, out, DELTA_SH, BASE_K),
        disjoint_writes(out),
        no_data_race(DELTA_SH, BASE_K),
        uniform_barriers
    )]
    pub fn dq_conv2_step_160(
        x: &[f32],
        kernel_proj: &[f32],
        base_kernel: &[f32],
        n_toks: u32,
        out: &mut [f32],
    ) {
        static mut DELTA_SH: SharedArray<f32, 64> = SharedArray::UNINIT;
        static mut BASE_K: SharedArray<f32, 32> = SharedArray::UNINIT;

        let _ = lc;
        let g = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let tap = tid >> 7;
        let warp_id = tid >> 5;
        let lane = tid & 31;
        let col_lo = tid & 127;

        let row_d = tap * 160 + g;
        let mut t = 0usize;
        while t < 8 {
            let mut acc = 0.0f32;
            if (t as u32) < n_toks && g < 160 {
                let mut k = 0usize;
                while k < 20 {
                    let col = k * 128 + col_lo;
                    let w_idx = row_d * 2560 + col;
                    let x_idx = t * 2560 + col;
                    if w_idx < kernel_proj.len() && x_idx < x.len() {
                        acc += kernel_proj[w_idx] * x[x_idx];
                    }
                    k += 1;
                }
            }
            let wsum = warp::reduce_sum_f32(acc);
            if lane == 0 {
                DELTA_SH[t * 8 + warp_id] = wsum;
            }
            t += 1;
        }

        if tid < 32 {
            let tk = tid >> 4;
            let cl = tid & 15;
            let b_idx = tk * 2560 + g * 16 + cl;
            BASE_K[tid] = if g < 160 && b_idx < base_kernel.len() {
                base_kernel[b_idx]
            } else {
                0.0f32
            };
        }
        thread::sync_threads();

        if tid < 128 && g < 160 {
            let tok = tid >> 4;
            let cl = tid & 15;
            if (tok as u32) < n_toks {
                let mut d0 = 0.0f32;
                let mut d1 = 0.0f32;
                let mut sw = 0usize;
                while sw < 4 {
                    d0 += DELTA_SH[tok * 8 + sw];
                    d1 += DELTA_SH[tok * 8 + 4 + sw];
                    sw += 1;
                }
                let c0 = BASE_K[cl] + d0;
                let c1 = BASE_K[16 + cl] + d1;
                let c = g * 16 + cl;
                let cur_idx = tok * 2560 + c;
                let x_cur = if cur_idx < x.len() { x[cur_idx] } else { 0.0f32 };
                let x_prev = if tok > 0 {
                    let prev_idx = (tok - 1) * 2560 + c;
                    if prev_idx < x.len() { x[prev_idx] } else { 0.0f32 }
                } else {
                    0.0f32
                };
                let dst = g * 128 + tid;
                if dst < out.len() {
                    out[dst] = c0 * x_cur + c1 * x_prev;
                }
            }
        }
    }

    /// 6. 128-dim Q/K per-head RMSNorm + NeoX half-rotation RoPE + circular 2048-slot KV ring
    ///    write (`fused_st_dq_qkv_prep_dev.rs` SID 75 & `fused_st_dq_kv_prep_bf16.rs` SID 87):
    ///    1 CTA per `(tok, h)` head (`bx < 64`: `tok = bx >> 3 < 8`, `h = bx & 7 < 8`),
    ///    `block = (128, 1, 1)` = exact `DFLASH2_HEAD_DIM = 128` threads (4 warps).
    ///    Proves ring wraparound `(((pos_base % 2048) + tok) % 2048)` stays strictly disjoint
    ///    across all `(tok < 8, h < 8, d < 128)` slots in `d_ctx_k_ring[2048, 8, 128]`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (128, 1, 1),
        requires = (cos_tbl.len() >= sin_tbl.len()),
    )]
    #[verify(
        no_oob_idx(k_in, norm_w, cos_tbl, sin_tbl, k_ring, HEAD_TILE, WARP_SQ, ROT_TILE),
        disjoint_writes(k_ring),
        no_data_race(HEAD_TILE, WARP_SQ, ROT_TILE),
        uniform_barriers
    )]
    pub fn dq_qkv_head_norm_rope_ring(
        k_in: &[f32],
        norm_w: &[f32],
        cos_tbl: &[f32],
        sin_tbl: &[f32],
        pos_base: u32,
        n_toks: u32,
        eps: f32,
        k_ring: &mut [f32],
    ) {
        static mut HEAD_TILE: SharedArray<f32, 128> = SharedArray::UNINIT;
        static mut WARP_SQ: SharedArray<f32, 4> = SharedArray::UNINIT;
        static mut ROT_TILE: SharedArray<f32, 128> = SharedArray::UNINIT;

        let _ = lc;
        let bx = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let warp_id = tid >> 5;
        let lane = tid & 31;
        let tok = bx >> 3;
        let h = bx & 7;

        let in_idx = bx * 128 + tid;
        let v = if bx < 64 && (tok as u32) < n_toks && in_idx < k_in.len() {
            k_in[in_idx]
        } else {
            0.0f32
        };
        let nw = if tid < norm_w.len() { norm_w[tid] } else { 1.0f32 };
        HEAD_TILE[tid] = v * nw;
        let wsq = warp::reduce_sum_f32(v * v);
        if lane == 0 {
            WARP_SQ[warp_id] = wsq;
        }
        thread::sync_threads();

        let tot = WARP_SQ[0] + WARP_SQ[1] + WARP_SQ[2] + WARP_SQ[3];
        let inv_rms = dq_rsqrt_f32!(tot / 128.0f32 + eps);

        if tid < 64 {
            let x0 = HEAD_TILE[tid] * inv_rms;
            let x1 = HEAD_TILE[tid + 64] * inv_rms;
            let cs_idx = tok * 64 + tid;
            let (cos_v, sin_v) = if cs_idx < sin_tbl.len() {
                (cos_tbl[cs_idx], sin_tbl[cs_idx])
            } else {
                (1.0f32, 0.0f32)
            };
            ROT_TILE[tid] = x0 * cos_v - x1 * sin_v;
            ROT_TILE[tid + 64] = x1 * cos_v + x0 * sin_v;
        }
        thread::sync_threads();

        if bx < 64 && (tok as u32) < n_toks {
            let slot = (((pos_base as usize) % 2048) + tok) % 2048;
            let dst = slot * 1024 + h * 128 + tid;
            if dst < k_ring.len() {
                k_ring[dst] = ROT_TILE[tid];
            }
        }
    }

    /// 7. Cooperative `T = 16` KV SMEM tiled GQA-4 sliding-window attention (`fused_st_dq_block_attn_dev.rs`):
    ///    `grid = (32, 1)` = `W = 4` tokens x `8` KV heads (`bx = tok * 8 + h_kv < 32`),
    ///    `block = (128, 1, 1)` = `4` warps (`1` warp per GQA Q-head `g = tid >> 5` in `0..4`).
    ///    Bank-0 SMEM `SH_K[2048] + SH_V[2048] + SH_OUT[512] = 18,432 B <= 24,576 B`.
    ///    Cooperatively stages `16 x 128` K/V vectors from the 2048-slot circular ring (`(ring_pos + s) % 2048`)
    ///    and updates exact running online-softmax state `(m_state, l_state, acc_out)` across arbitrarily many
    ///    tiles up to the full `2048`-slot sliding window (`128` tiles).
    #[kernel(launch_context = lc)]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (128, 1, 1),
        requires = (q_in.len() >= acc_out.len(), k_ring.len() >= v_ring.len(), m_state.len() >= l_state.len()),
    )]
    #[verify(
        no_oob_idx(q_in, k_ring, v_ring, m_state, l_state, acc_out, SH_K, SH_V, SH_OUT, SH_M, SH_L),
        disjoint_writes(m_state, l_state, acc_out),
        no_data_race(SH_K, SH_V, SH_OUT, SH_M, SH_L),
        uniform_barriers
    )]
    pub fn dq_block_attn_gqa4_tile(
        q_in: &[f32],
        k_ring: &[f32],
        v_ring: &[f32],
        ring_pos: u32,
        m_state: &mut [f32],
        l_state: &mut [f32],
        acc_out: &mut [f32],
    ) {
        static mut SH_K: SharedArray<f32, 2048> = SharedArray::UNINIT;
        static mut SH_V: SharedArray<f32, 2048> = SharedArray::UNINIT;
        static mut SH_OUT: SharedArray<f32, 512> = SharedArray::UNINIT;
        static mut SH_M: SharedArray<f32, 4> = SharedArray::UNINIT;
        static mut SH_L: SharedArray<f32, 4> = SharedArray::UNINIT;

        let _ = lc;
        let bx = thread::blockIdx_x() as usize; // tok * 8 + h_kv (< 32)
        let tid = thread::threadIdx_x() as usize; // 0..128
        let g = tid >> 5; // 0..4 (GQA Q-head within KV group)
        let lane = tid & 31; // 0..32
        let h_kv = bx & 7; // 0..8

        // Phase 0: Cooperatively stage `16 x 128 = 2048` K & V floats from the 2048-slot ring,
        // plus running online-softmax state `(m_state, l_state, acc_out)`.
        let pos_u = ring_pos as usize;
        let mut s = 0usize;
        while s < 16 {
            let phys = (pos_u + s) % 2048;
            let kv_idx = (phys * 8 + h_kv) * 128 + tid;
            let (kv_k, kv_v) = if kv_idx < v_ring.len() {
                (k_ring[kv_idx], v_ring[kv_idx])
            } else {
                (0.0f32, 0.0f32)
            };
            SH_K[s * 128 + tid] = kv_k;
            SH_V[s * 128 + tid] = kv_v;
            s += 1;
        }
        let mut c0 = 0usize;
        while c0 < 4 {
            let a_idx = bx * 512 + c0 * 128 + tid;
            SH_OUT[c0 * 128 + tid] = if a_idx < acc_out.len() { acc_out[a_idx] } else { 0.0f32 };
            c0 += 1;
        }
        if tid < 4 {
            let st_i = bx * 4 + tid;
            SH_M[tid] = if st_i < l_state.len() { m_state[st_i] } else { -80.0f32 };
            SH_L[tid] = if st_i < l_state.len() { l_state[st_i] } else { 0.0f32 };
        }
        thread::sync_threads();

        // Load this warp's Q head and running `(m, l, a0..a3)`.
        let q_base = bx * 512 + g * 128;
        let q0 = if q_base + lane < acc_out.len() { q_in[q_base + lane] } else { 0.0f32 };
        let q1 = if q_base + 32 + lane < acc_out.len() { q_in[q_base + 32 + lane] } else { 0.0f32 };
        let q2 = if q_base + 64 + lane < acc_out.len() { q_in[q_base + 64 + lane] } else { 0.0f32 };
        let q3 = if q_base + 96 + lane < acc_out.len() { q_in[q_base + 96 + lane] } else { 0.0f32 };

        let mut a0 = SH_OUT[tid];
        let mut a1 = SH_OUT[128 + tid];
        let mut a2 = SH_OUT[256 + tid];
        let mut a3 = SH_OUT[384 + tid];

        let mut m = SH_M[g];
        let mut l = SH_L[g];

        let scale = 0.08838834764831845f32; // 1 / sqrt(128)
        let mut t = 0usize;
        while t < 16 {
            let k0 = SH_K[t * 128 + lane];
            let k1 = SH_K[t * 128 + 32 + lane];
            let k2 = SH_K[t * 128 + 64 + lane];
            let k3 = SH_K[t * 128 + 96 + lane];
            let sc = warp::reduce_sum_f32(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3) * scale;

            let v0 = SH_V[t * 128 + lane];
            let v1 = SH_V[t * 128 + 32 + lane];
            let v2 = SH_V[t * 128 + 64 + lane];
            let v3 = SH_V[t * 128 + 96 + lane];

            let mn = dq_max_f32!(sc, m);
            let corr = dq_exp_f32!(m - mn);
            let wgt = dq_exp_f32!(sc - mn);
            a0 = a0 * corr + wgt * v0;
            a1 = a1 * corr + wgt * v1;
            a2 = a2 * corr + wgt * v2;
            a3 = a3 * corr + wgt * v3;
            l = l * corr + wgt;
            m = mn;
            t += 1;
        }
        thread::sync_threads();

        // Write updated accumulators & `(m, l)` back to SMEM, then flush via disjoint coalesced stores.
        SH_OUT[tid] = a0;
        SH_OUT[128 + tid] = a1;
        SH_OUT[256 + tid] = a2;
        SH_OUT[384 + tid] = a3;
        if lane == 0 {
            SH_M[g] = m;
            SH_L[g] = l;
        }
        thread::sync_threads();

        if tid < 4 {
            let st_o = bx * 4 + tid;
            if st_o < l_state.len() {
                m_state[st_o] = SH_M[tid];
                l_state[st_o] = SH_L[tid];
            }
        }
        let mut c1 = 0usize;
        while c1 < 4 {
            let o_idx = bx * 512 + c1 * 128 + tid;
            let val = SH_OUT[c1 * 128 + tid];
            if o_idx < acc_out.len() {
                acc_out[o_idx] = val;
            }
            c1 += 1;
        }
    }

    /// 8. 2560 -> 7680 Bank-0 SMEM Gate/Up split-K + SwiGLU epilogue (`fused_st_dq_mlp_swiglu.rs`):
    ///    1 CTA per 8-row tile (`960 * 8 = 7680` exact `DFLASH2_INTERMEDIATE_SIZE`),
    ///    `SH_X[2560] + SH_GATE_PART[64] + SH_UP_PART[64] = 10,752 B <= 24,576 B`.
    ///    8 warps split `K = 2560` as `10` strided warp-stripes (`s * 256 + tid`).
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (gate_w.len() >= up_w.len()),
    )]
    #[verify(
        no_oob_idx(x, gate_w, up_w, act_out, SH_X, SH_GATE_PART, SH_UP_PART),
        disjoint_writes(act_out),
        no_data_race(SH_X, SH_GATE_PART, SH_UP_PART),
        uniform_barriers
    )]
    pub fn dq_mlp_swiglu_2560_7680(
        x: &[f32],
        gate_w: &[f32],
        up_w: &[f32],
        act_out: &mut [f32],
    ) {
        static mut SH_X: SharedArray<f32, 2560> = SharedArray::UNINIT;
        static mut SH_GATE_PART: SharedArray<f32, 64> = SharedArray::UNINIT;
        static mut SH_UP_PART: SharedArray<f32, 64> = SharedArray::UNINIT;

        let _ = lc;
        let tile = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let warp_id = tid >> 5;
        let lane = tid & 31;

        let mut k = 0usize;
        while k < 10 {
            let col = k * 256 + tid;
            SH_X[col] = if col < x.len() { x[col] } else { 0.0f32 };
            k += 1;
        }
        thread::sync_threads();

        let mut r = 0usize;
        while r < 8 {
            let row_g = tile * 8 + r;
            let mut g_acc = 0.0f32;
            let mut u_acc = 0.0f32;
            let mut s = 0usize;
            while s < 10 {
                let col = s * 256 + tid;
                let xv = SH_X[col];
                let w_idx = row_g * 2560 + col;
                if w_idx < up_w.len() {
                    g_acc += xv * gate_w[w_idx];
                    u_acc += xv * up_w[w_idx];
                }
                s += 1;
            }
            let g_w = warp::reduce_sum_f32(g_acc);
            let u_w = warp::reduce_sum_f32(u_acc);
            if lane == 0 {
                SH_GATE_PART[r * 8 + warp_id] = g_w;
                SH_UP_PART[r * 8 + warp_id] = u_w;
            }
            r += 1;
        }
        thread::sync_threads();

        if tid < 8 {
            let mut g_sum = 0.0f32;
            let mut u_sum = 0.0f32;
            let mut w = 0usize;
            while w < 8 {
                g_sum += SH_GATE_PART[tid * 8 + w];
                u_sum += SH_UP_PART[tid * 8 + w];
                w += 1;
            }
            let silu = g_sum / (1.0f32 + dq_exp_f32!(-g_sum));
            let out_idx = tile * 8 + tid;
            if out_idx < act_out.len() {
                act_out[out_idx] = silu * u_sum;
            }
        }
    }

    /// 9. 2-chunk 4096 -> 2560 Out-Proj + fused `conv2_finish` + residual add (`fused_st_dq_out_proj.rs`):
    ///    1 CTA per 8 output rows (`320 * 8 = 2560`), `2` Bank-0 chunks of `2048` cols
    ///    (`SH_X[2048] + SH_RED[128] = 8,704 B <= 24,576 B`), write-once `SH_RED[ch*64 + r*8 + warp_id]`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (base_k.len() >= residual.len()),
    )]
    #[verify(
        no_oob_idx(attn_out, o_w, base_k, coef, residual, SH_X, SH_RED),
        disjoint_writes(residual),
        no_data_race(SH_X, SH_RED),
        uniform_barriers
    )]
    pub fn dq_out_proj_conv_add_4096_2560(
        attn_out: &[f32],
        o_w: &[f32],
        base_k: &[f32],
        coef: &[f32],
        residual: &mut [f32],
    ) {
        static mut SH_X: SharedArray<f32, 2048> = SharedArray::UNINIT;
        static mut SH_RED: SharedArray<f32, 128> = SharedArray::UNINIT;

        let _ = lc;
        let bx = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let warp_id = tid >> 5;
        let lane = tid & 31;

        // Chunk 0 (`0..2048`): straight-line barrier phase (no `sync_threads()` inside loop).
        {
            let mut k = 0usize;
            while k < 8 {
                let c_loc = k * 256 + tid;
                SH_X[c_loc] = if c_loc < attn_out.len() { attn_out[c_loc] } else { 0.0f32 };
                k += 1;
            }
            thread::sync_threads();

            let mut r = 0usize;
            while r < 8 {
                let row_g = bx * 8 + r;
                let mut acc = 0.0f32;
                let mut s = 0usize;
                while s < 8 {
                    let c_loc = s * 256 + tid;
                    let xv = SH_X[c_loc];
                    let w_idx = row_g * 4096 + c_loc;
                    if w_idx < o_w.len() {
                        acc += xv * o_w[w_idx];
                    }
                    s += 1;
                }
                let ws = warp::reduce_sum_f32(acc);
                if lane == 0 {
                    SH_RED[r * 8 + warp_id] = ws;
                }
                r += 1;
            }
            thread::sync_threads();
        }
        // Chunk 1 (`2048..4096`): straight-line barrier phase.
        {
            let mut k = 0usize;
            while k < 8 {
                let c_loc = k * 256 + tid;
                let g_col = 2048 + c_loc;
                SH_X[c_loc] = if g_col < attn_out.len() { attn_out[g_col] } else { 0.0f32 };
                k += 1;
            }
            thread::sync_threads();

            let mut r = 0usize;
            while r < 8 {
                let row_g = bx * 8 + r;
                let mut acc = 0.0f32;
                let mut s = 0usize;
                while s < 8 {
                    let c_loc = s * 256 + tid;
                    let xv = SH_X[c_loc];
                    let w_idx = row_g * 4096 + 2048 + c_loc;
                    if w_idx < o_w.len() {
                        acc += xv * o_w[w_idx];
                    }
                    s += 1;
                }
                let ws = warp::reduce_sum_f32(acc);
                if lane == 0 {
                    SH_RED[64 + r * 8 + warp_id] = ws;
                }
                r += 1;
            }
            thread::sync_threads();
        }

        if tid < 8 {
            let mut sum = 0.0f32;
            let mut c2 = 0usize;
            while c2 < 2 {
                let mut w = 0usize;
                while w < 8 {
                    sum += SH_RED[c2 * 64 + tid * 8 + w];
                    w += 1;
                }
                c2 += 1;
            }
            let r_global = bx * 8 + tid;
            let g = r_global >> 4;
            if r_global < residual.len() {
                let b0 = base_k[r_global];
                let d0 = if g < coef.len() { coef[g] } else { 0.0f32 };
                residual[r_global] = residual[r_global] + (b0 + d0) * sum;
            }
        }
    }

    /// 10. 5-tap 12800 -> 2560 Target-Tap Projection (`fused_st_dq_tap_proj.rs` SID 64):
    ///     Projects each of the 5 target-layer HC-mean taps (`[5, 15, 25, 35, 45]` = `5 x 2560 = 12800`
    ///     cols) via Bank-0 `SH_TAPS[2560] + SH_RED[64]` (`10,496 B <= 24,576 B`) and accumulates into
    ///     disjoint `2560`-dim `ctx_hidden` (`320 * 8 = 2560`). Invoked for `tap_idx = 0..5`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
    )]
    #[verify(
        no_oob_idx(taps, fc_w, out, SH_TAPS, SH_RED),
        disjoint_writes(out),
        no_data_race(SH_TAPS, SH_RED),
        uniform_barriers
    )]
    pub fn dq_tap_proj_12800_2560(taps: &[f32], fc_w: &[f32], tap_idx: u32, out: &mut [f32]) {
        static mut SH_TAPS: SharedArray<f32, 2560> = SharedArray::UNINIT;
        static mut SH_RED: SharedArray<f32, 64> = SharedArray::UNINIT;

        let _ = lc;
        let bx = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let warp_id = tid >> 5;
        let lane = tid & 31;
        let k_base = (tap_idx as usize) * 2560;

        let mut k = 0usize;
        while k < 10 {
            let c_loc = k * 256 + tid;
            let g_col = k_base + c_loc;
            SH_TAPS[c_loc] = if g_col < taps.len() { taps[g_col] } else { 0.0f32 };
            k += 1;
        }
        thread::sync_threads();

        let mut r = 0usize;
        while r < 8 {
            let row_g = bx * 8 + r;
            let mut acc = 0.0f32;
            let mut s = 0usize;
            while s < 10 {
                let c_loc = s * 256 + tid;
                let xv = SH_TAPS[c_loc];
                let w_idx = row_g * 12800 + k_base + c_loc;
                if w_idx < fc_w.len() {
                    acc += xv * fc_w[w_idx];
                }
                s += 1;
            }
            let ws = warp::reduce_sum_f32(acc);
            if lane == 0 {
                SH_RED[r * 8 + warp_id] = ws;
            }
            r += 1;
        }
        thread::sync_threads();

        if tid < 8 {
            let mut sum = 0.0f32;
            let mut w = 0usize;
            while w < 8 {
                sum += SH_RED[tid * 8 + w];
                w += 1;
            }
            let r_global = bx * 8 + tid;
            if r_global < out.len() {
                out[r_global] = out[r_global] + sum;
            }
        }
    }

    /// 11. 2560-dim Sliced `lm_head` Vocab Sweep + Online Argmax + `l2g` Remap (`fused_st_dq_lm_head.rs`):
    ///     Stages `x[2560]` once into Bank-0 `SH_X[2560]` (`10,240 B`), sweeps `n_steps * 8` vocab rows
    ///     per CTA (`79,591`-row non-aligned TensorFold sliced `DraftVocab`) across 8 warps, reduces
    ///     CTA argmax through `SH_MAX_VAL[8]`/`SH_MAX_IDX[8]`, and maps winning local IDs via `l2g`
    ///     to global token IDs (`< 248_320`) into disjoint `(cta_vals[bx], cta_ids[bx])`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (cta_vals.len() >= cta_ids.len()),
    )]
    #[verify(
        no_oob_idx(x, head_w, l2g, cta_vals, cta_ids, SH_X, SH_MAX_VAL, SH_MAX_IDX),
        disjoint_writes(cta_vals, cta_ids),
        no_data_race(SH_X, SH_MAX_VAL, SH_MAX_IDX),
        uniform_barriers
    )]
    pub fn dq_lm_head_argmax_2560(
        x: &[f32],
        head_w: &[f32],
        l2g: &[u32],
        n_steps: u32,
        vocab: u32,
        cta_vals: &mut [f32],
        cta_ids: &mut [u32],
    ) {
        static mut SH_X: SharedArray<f32, 2560> = SharedArray::UNINIT;
        static mut SH_MAX_VAL: SharedArray<f32, 8> = SharedArray::UNINIT;
        static mut SH_MAX_IDX: SharedArray<f32, 8> = SharedArray::UNINIT;

        let _ = lc;
        let bx = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let warp_id = tid >> 5;
        let lane = tid & 31;

        let mut k = 0usize;
        while k < 10 {
            let col = k * 256 + tid;
            SH_X[col] = if col < x.len() { x[col] } else { 0.0f32 };
            k += 1;
        }
        thread::sync_threads();

        let steps = n_steps as usize;
        let vocab_u = vocab as usize;
        let row_start = bx * (steps * 8);
        let mut best_val = f32::NEG_INFINITY;
        let mut best_idx_f = 0.0f32;

        let mut step = 0usize;
        while step < steps {
            let row = row_start + step * 8 + warp_id;
            let mut acc = 0.0f32;
            let mut s = 0usize;
            while s < 80 {
                let col = s * 32 + lane;
                let xv = SH_X[col];
                let w_idx = row * 2560 + col;
                if row < vocab_u && w_idx < head_w.len() {
                    acc += xv * head_w[w_idx];
                }
                s += 1;
            }
            let logit = warp::reduce_sum_f32(acc);
            if row < vocab_u && logit > best_val {
                best_val = logit;
                best_idx_f = row as f32;
            }
            step += 1;
        }

        if lane == 0 {
            SH_MAX_VAL[warp_id] = best_val;
            SH_MAX_IDX[warp_id] = best_idx_f;
        }
        thread::sync_threads();

        if tid == 0 {
            let mut win_v = f32::NEG_INFINITY;
            let mut win_i_f = 0.0f32;
            let mut w = 0usize;
            while w < 8 {
                let v = SH_MAX_VAL[w];
                let idx_f = SH_MAX_IDX[w];
                if v > win_v {
                    win_v = v;
                    win_i_f = idx_f;
                }
                w += 1;
            }
            let win_i = win_i_f as usize;
            let mapped = if win_i < l2g.len() {
                l2g[win_i]
            } else {
                win_i as u32
            };
            if bx < cta_ids.len() {
                cta_vals[bx] = win_v;
                cta_ids[bx] = mapped;
            }
        }
    }

    /// 12. 80-group (2560-col) MXFP8 quad-butterfly amax/scale Bank-0 SMEM staging
    ///     (mirrors `tc_stage_x_e4m3_groups::<80>` shared by all 5 MXFP8 DFlash2 stages):
    ///     4 lanes/group (`q = tid & 3`, `quad = tid >> 2`) cooperatively reduce group-32 `amax`
    ///     via `shuffle_xor_f32(1/2)`, `q == 0` publishes per-group scale into `SH_SC[g]` (`g < 80`),
    ///     and all 4 lanes stage scaled values into `SH_Q[g*32 + q*8 + j]` (`10,560 B <= 24,576 B`).
    ///     Writes 128-strided group scales (`80` active/row) and 4096-strided dequantized rows (`2560` active).
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
    )]
    #[verify(
        no_oob_idx(x_in, x_deq_out, scales_out, SH_Q, SH_SC),
        disjoint_writes(x_deq_out, scales_out),
        no_data_race(SH_Q, SH_SC),
        uniform_barriers
    )]
    pub fn dq_mxfp8_stage_quant_80g(
        x_in: &[f32],
        x_deq_out: &mut [f32],
        scales_out: &mut [f32],
    ) {
        static mut SH_Q: SharedArray<f32, 2560> = SharedArray::UNINIT;
        static mut SH_SC: SharedArray<f32, 80> = SharedArray::UNINIT;

        let _ = lc;
        let bx = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let quad = tid >> 2; // 0..64
        let q = tid & 3; // 0..4

        // Pass 0: groups 0..64 (all 256 threads unconditional -> uniform control flow).
        {
            let g = quad;
            let mut amax = 0.0f32;
            let mut j = 0usize;
            while j < 8 {
                let col = g * 32 + q * 8 + j;
                let g_idx = bx * 2560 + col;
                let v = if g_idx < x_in.len() { x_in[g_idx] } else { 0.0f32 };
                let av = dq_abs_f32!(v);
                amax = dq_max_f32!(amax, av);
                j += 1;
            }
            let s1 = warp::shuffle_xor_f32(amax, 1);
            amax = dq_max_f32!(amax, s1);
            let s2 = warp::shuffle_xor_f32(amax, 2);
            amax = dq_max_f32!(amax, s2);
            let scale = if amax > 0.0f32 { amax / 448.0f32 } else { 1.0f32 };
            let inv_s = 1.0f32 / scale;
            if q == 0 {
                SH_SC[g] = scale;
            }
            let mut j2 = 0usize;
            while j2 < 8 {
                let col = g * 32 + q * 8 + j2;
                let g_idx = bx * 2560 + col;
                let v = if g_idx < x_in.len() { x_in[g_idx] } else { 0.0f32 };
                SH_Q[col] = v * inv_s;
                j2 += 1;
            }
        }

        // Pass 1: tail groups 64..80 (`tid < 64` -> coordinate-guarded, clean join before barrier).
        if tid < 64 {
            let g = 64 + quad;
            let mut amax = 0.0f32;
            let mut j = 0usize;
            while j < 8 {
                let col = g * 32 + q * 8 + j;
                let g_idx = bx * 2560 + col;
                let v = if g_idx < x_in.len() { x_in[g_idx] } else { 0.0f32 };
                let av = dq_abs_f32!(v);
                amax = dq_max_f32!(amax, av);
                j += 1;
            }
            let s1 = warp::shuffle_xor_f32(amax, 1);
            amax = dq_max_f32!(amax, s1);
            let s2 = warp::shuffle_xor_f32(amax, 2);
            amax = dq_max_f32!(amax, s2);
            let scale = if amax > 0.0f32 { amax / 448.0f32 } else { 1.0f32 };
            let inv_s = 1.0f32 / scale;
            if q == 0 {
                SH_SC[g] = scale;
            }
            let mut j2 = 0usize;
            while j2 < 8 {
                let col = g * 32 + q * 8 + j2;
                let g_idx = bx * 2560 + col;
                let v = if g_idx < x_in.len() { x_in[g_idx] } else { 0.0f32 };
                SH_Q[col] = v * inv_s;
                j2 += 1;
            }
        }
        thread::sync_threads();

        if tid < 80 {
            let s_idx = bx * 128 + tid;
            if s_idx < scales_out.len() {
                scales_out[s_idx] = SH_SC[tid];
            }
        }
        let mut k = 0usize;
        while k < 10 {
            let col = k * 256 + tid;
            let o_idx = bx * 4096 + col;
            if o_idx < x_deq_out.len() {
                x_deq_out[o_idx] = SH_Q[col] * SH_SC[col >> 5];
            }
            k += 1;
        }
    }
}

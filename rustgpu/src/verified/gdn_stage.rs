//! Formally verified GDN (Gated DeltaNet) stage kernels for `aks-inference` on `sm_120a`.
//!
//! Specification derived directly from the independent `Qwen3.8-Flash-Next` architecture
//! (`crates/core/src/lib.rs:44-71, 114-116` `FLASH_NEXT`: `hidden = 2560`, `gdn_layers = 36`,
//! `gdn_state_bytes = 36 * 48 * 128 * 128 * 4`) and host device-buffer capacities in
//! `crates/engine/src/native_engine.rs:5484-5491, 5949` (`d_qkv = 10240`, `d_z = 6144`,
//! `d_alpha = 48`, `d_beta = 48`, `d_decay = 48`, `d_beta_s = 48`, `d_gdn_tmp = 10240`,
//! `d_gdn_out = 6144`, `sess.hist = 36 * 3 * 10240` f32, `FUSED_THREADS = 256`).
//!
//! Covers all four GDN pipeline stages from `rustgpu/src/kernels/fused_st_gdn_{multi,conv,step,l2}.rs`
//! using `cuda-oxide` `oxide-proofs-preview` (`#[launch_contract]` + `#[verify(...)]` + Lean 4,
//! `0 sorryAx`, `0` `unsafe` blocks, `0` bounds-check `trap;` instructions in emitted PTX):
//!
//! 1. **GDN Multi-Projection QKV/Z/Alpha/Beta Tiling & Epilogue** (`fused_st_gdn_multi.rs`):
//!    - `gdn_multi_proj_tile`: `D = 2560` staged once per CTA in `X_STAGE: SharedArray<f32, 2560>`,
//!      `80` 32-element MXFP8-style scale groups/row, `16,480` total rows (`0..10240` QKV +
//!      `10240..16384` Z + `16384..16432` alpha + `16432..16480` beta = `48` V-heads x `128` dim
//!      + `32` QK-heads x `128` dim) with provably disjoint warp-leader writes to `proj_out`.
//!    - `gdn_multi_decay_beta_epilogue`: `48`-head decay (`exp(softplus(alpha + dt_bias) * -exp(a_log))`)
//!      and `sigmoid(beta)` epilogue (`no_oob_idx`, `disjoint_writes`, `writes_all_elems`).
//! 2. **GDN Causal Conv1d `SharedArray` Ring / Sliding Window** (`fused_st_gdn_conv.rs`):
//!    - `gdn_causal_conv1d_ring`: `10,240` channels (`40` CTAs x `256` threads = `80` heads x `128`),
//!      4-tap causal sliding window in `CONV_RING: SharedArray<f32, 1024>` (`4 x 256`), SiLU activation,
//!      absorbed dual-half Q+K L2 normalization (`L2_WARP: SharedArray<f32, 8>`), and rolled 3-row
//!      halo writeback across `1..=8` verify tokens (`no_oob_idx`, `no_data_race`, `disjoint_writes`,
//!      `uniform_barriers`).
//! 3. **GDN Delta-Rule State Recurrence** (`fused_st_gdn_step.rs`):
//!    - `gdn_delta_rule_step`: `48` heads x `128` rows x `128` cols (`786,432` f32 state, `GQA = 3`,
//!      `384` CTAs = `48` heads x `8` 16-col tiles), `SM_KV: SharedArray<f32, 192>` (`8` warps x `24`
//!      stride) warp-leader staging (`lane < 2`), `SM_DELTA: SharedArray<f32, 24>`, `SM_O: SharedArray<f32, 192>`,
//!      CTA reductions, in-place state update `S = S * g + k * delta`, and scaled output projection
//!      (`no_oob_idx`, `no_data_race`, `disjoint_writes`, `uniform_barriers`).
//! 4. **GDN L2 Normalization + Gated Group RMSNorm** (`fused_st_gdn_l2.rs`, `fused_st_gdn_step.rs`):
//!    - `gdn_l2norm_qk_heads`: `32` Q+K heads (`16 Q + 16 K`) x `128` dim (`4,096` f32), warp +
//!      `WARP_SQ: SharedArray<f32, 4>` reduction (`no_oob_idx`, `no_data_race`, `disjoint_writes`,
//!      `writes_all_elems`, `uniform_barriers`).
//!    - `gdn_gated_group_rmsnorm`: `48` V-heads x `128` dim (`6,144` f32/token) gated group RMSNorm
//!      supporting both `SiLU(z) * rms(o) * gamma` and production `sigmoid(z) * rms(o) * gamma`
//!      (`no_oob_idx`, `no_data_race`, `disjoint_writes`, `writes_all_elems`, `uniform_barriers`).

use cuda_device::{
    SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread, verify, warp,
};

/// Model hidden dimension `D` (`FLASH_NEXT.hidden = 2560`).
pub const GDN_HIDDEN_D: usize = 2560;
/// Number of 32-element weight scale groups along `D` (`2560 / 32 = 80`).
pub const GDN_SCALE_GROUPS: usize = 80;
/// Number of Q and K heads (`16 Q + 16 K = 32` QK heads).
pub const GDN_NUM_QK_HEADS: usize = 16;
/// Number of V / Z / alpha / beta heads (`48`, `GQA = 3`).
pub const GDN_NUM_V_HEADS: usize = 48;
/// Per-head dimension (`128`).
pub const GDN_HEAD_DIM: usize = 128;
/// GQA ratio (`48 / 16 = 3`).
pub const GDN_GQA: usize = 3;
/// Packed QKV channel count (`(16 + 16 + 48) * 128 = 10,240`, `native_engine.rs:5484`).
pub const GDN_QKV_CH: usize = 10_240;
/// Z/gate channel count (`48 * 128 = 6,144`, `native_engine.rs:5485`).
pub const GDN_Z_CH: usize = 6_144;
/// Total rows in `gdn_multi` (`10240 + 6144 + 48 + 48 = 16,480`).
pub const GDN_MULTI_TOTAL_ROWS: usize = 16_480;
/// Grid CTAs for 256-thread `gdn_multi_proj_tile` (`16,480 / 8 warps = 2,060`).
pub const GDN_MULTI_GRID_X: u32 = 2_060;
/// Total Q+K normalized heads (`16 Q + 16 K = 32`).
pub const GDN_QK_TOTAL_HEADS: usize = 32;
/// Conv1d CTA count (`10,240 / 256 = 40`, CTAs `0..16` own the 32 Q+K heads).
pub const GDN_CONV_GRID_X: u32 = 40;
/// Conv1d causal tap count (`4`: 3-row halo + current token).
pub const GDN_CONV_TAPS: usize = 4;
/// Conv1d history halo rows (`3`, `native_engine.rs:5949`).
pub const GDN_CONV_HALO_ROWS: usize = 3;
/// Maximum verify token rows per call (`VERIFY_ROWS_MAX = 8`).
pub const GDN_VERIFY_ROWS_MAX: usize = 8;
/// Column tiles per head for `gdn_delta_rule_step` (`128 / 8 = 16`, exact `fused_st_gdn_step.rs:30`).
pub const GDN_STEP_COL_TILES: usize = 16;
/// Grid CTAs for `gdn_delta_rule_step` (`48` heads x `16` 8-col tiles = `768`, exact `NV_TILES`).
pub const GDN_STEP_CTAS: u32 = 768;
/// Per-head state matrix size (`128 * 128 = 16,384` f32).
pub const GDN_HEAD_STRIDE: usize = 16_384;
/// Full 48-head single-layer state size (`48 * 16,384 = 786,432` f32, `FLASH_NEXT.gdn_state_bytes / 36 / 4`).
pub const GDN_STATE_ELEMS: usize = 786_432;
/// Output projection scale (`1 / sqrt(128)`).
pub const GDN_Q_SCALE: f32 = 0.088_388_35;
/// RMSNorm / L2Norm epsilon (`1e-6`).
pub const GDN_NORM_EPS: f32 = 1e-6;
/// `log2(e)` for Cody-Waite `exp_f32` range reduction.
const LOG2_E_F32: f32 = core::f32::consts::LOG2_E;
/// Cody-Waite high/low split of `ln(2)` (`LN_2_HI + LN_2_LO == ln(2)` to ~40 bits).
const LN_2_HI_F32: f32 = 0.693_145_751_953_125;
const LN_2_LO_F32: f32 = 1.428_606_765_330_187e-6;
const LN_2_F32: f32 = core::f32::consts::LN_2;

/// Locked Wave-6 Tree-2 canonical causal ancestor mask (`byte r` = ancestor mask for node `r`).
pub const TREE2_CANONICAL_MASK: u64 = 0x83_41_31_11_0F_07_03_01;
/// Locked Wave-6 Tree-2 canonical packed deltas & parents:
/// low 32b nibbles `pos_delta(r) = [0, 1, 2, 3, 1, 2, 1, 2]`,
/// high 32b nibbles `parent_row(r) = [0, 0, 1, 2, 0, 4, 0, 1]`.
pub const TREE2_CANONICAL_DELTAS: u64 = 0x1040_2100_2121_3210;
pub const TREE2_NODES: usize = 8;

const _: () = assert!(
    ((TREE2_CANONICAL_DELTAS >> 32) & 0xF) == 0
        && ((TREE2_CANONICAL_DELTAS >> 36) & 0xF) == 0
        && ((TREE2_CANONICAL_DELTAS >> 40) & 0xF) == 1
        && ((TREE2_CANONICAL_DELTAS >> 44) & 0xF) == 2
        && ((TREE2_CANONICAL_DELTAS >> 48) & 0xF) == 0
        && ((TREE2_CANONICAL_DELTAS >> 52) & 0xF) == 4
        && ((TREE2_CANONICAL_DELTAS >> 56) & 0xF) == 0
        && ((TREE2_CANONICAL_DELTAS >> 60) & 0xF) == 1
        && ((TREE2_CANONICAL_MASK >> 56) & 0xFF) == 0x83
);

#[cuda_module]
pub mod kernels {
    use super::*;

    /// Pure-Rust IEEE-754 reciprocal square root (`1 / sqrt(x)`) for positive normal `f32`.
    ///
    /// Macro-expanded before MIR lowering (`0` `mir.call`, `0` `nvvm.scalar_math`, `0` `unsafe`):
    /// bit-level IEEE-754 initial guess + 3 Newton-Raphson iterations (< 1e-7 relative error).
    macro_rules! rsqrt_f32 {
        ($x:expr) => {{
            let x_val: f32 = $x;
            let half_x = 0.5f32 * x_val;
            let i = 0x5f37_5a86u32.wrapping_sub(x_val.to_bits() >> 1);
            let mut y = f32::from_bits(i);
            y = y * (1.5f32 - half_x * y * y);
            y = y * (1.5f32 - half_x * y * y);
            y = y * (1.5f32 - half_x * y * y);
            y
        }};
    }

    /// Pure-Rust branchless IEEE-754 `exp(x)` via IEEE-754 magic round-to-nearest-even
    /// (`+ 1.5 * 2^23 - 1.5 * 2^23`), Cody-Waite range reduction (`|r| <= ln(2)/2`), and
    /// degree-6 Horner polynomial (< 2e-7 relative error across `[-80, 80]`), `0` branches, `0` `unsafe`.
    macro_rules! exp_f32 {
        ($x:expr) => {{
            let x_val: f32 = $x;
            let kf = x_val * LOG2_E_F32;
            let kf_int = (kf + 12_582_912.0f32) - 12_582_912.0f32;
            let ki: i32 = kf_int as i32;
            let r = (x_val - kf_int * LN_2_HI_F32) - kf_int * LN_2_LO_F32;
            let poly = 1.0f32
                + r * (1.0f32
                    + r * (0.5f32
                        + r * (0.166_666_67f32
                            + r * (0.041_666_668f32
                                + r * (0.008_333_334f32 + r * 0.001_388_888_9f32)))));
            let pow2 = f32::from_bits((ki.wrapping_add(127) as u32) << 23);
            poly * pow2
        }};
    }

    /// Pure-Rust branchless IEEE-754 `ln(x)` for positive normal `f32` via exponent extraction
    /// and degree-13 odd-power `atanh` series on `[1, 2)` (< 1 ULP), `0` branches, `0` `unsafe`.
    macro_rules! ln_f32 {
        ($x:expr) => {{
            let x_val: f32 = $x;
            let bits = x_val.to_bits();
            let e = ((bits >> 23) as i32).wrapping_sub(127);
            let m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
            let u = (m - 1.0f32) / (m + 1.0f32);
            let u2 = u * u;
            let ln_m = 2.0f32
                * u
                * (1.0f32
                    + u2 * (0.333_333_34f32
                        + u2 * (0.2f32
                            + u2 * (0.142_857_15f32
                                + u2 * (0.111_111_11f32
                                    + u2 * (0.090_909_09f32 + u2 * 0.076_923_08f32))))));
            (e as f32) * LN_2_F32 + ln_m
        }};
    }

    /// Pure-Rust branchless IEEE-754 `sigmoid(x) = 1 / (1 + exp(-x))`, `0` branches, `0` `unsafe`.
    macro_rules! sigmoid_f32 {
        ($x:expr) => {{ 1.0f32 / (1.0f32 + exp_f32!(-($x))) }};
    }

    /// 1a. GDN Multi-Projection QKV/Z/Alpha/Beta Tiled GEMV (`16,480 x 2,560`, `BLOCK = 256`).
    ///
    /// Mirrors `fused_st_gdn_multi.rs` and `FLASH_NEXT` (`D = 2560`, `M0 = 10240` QKV,
    /// `M1 = 6144` Z, `M2 = 48` alpha, `M3 = 48` beta -> `16,480` packed output rows):
    /// - Phase 0 stages `x[0..2560]` into `X_STAGE: SharedArray<f32, 2560>` in 10 coalesced
    ///   256-thread strides (`kc * 256 + tid`).
    /// - Phase 1 assigns each warp (`warp_id = tid / 32`, `lane = tid % 32`) a unique global row
    ///   `g_row = bx * 8 + warp_id` across `80` 32-element scale groups (`2,560` dims), reduces via
    ///   `warp::reduce_sum_f32`, and writes `proj_out[g_row]` under `lane == 0` with provably
    ///   disjoint global writes across all `2,060 x 8 = 16,480` warps.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            x.len() >= 2560,
            w_q8.len() >= 16480 * 2560,
            w_scales.len() >= 16480 * 80,
            proj_out.len() >= 16480,
        ),
    )]
    #[verify(
        no_oob_idx(X_STAGE, proj_out),
        no_data_race(X_STAGE),
        disjoint_writes(proj_out),
        uniform_barriers
    )]
    pub fn gdn_multi_proj_tile(
        x: &[f32],
        w_q8: &[u8],
        w_scales: &[f32],
        proj_out: &mut [f32],
    ) {
        static mut X_STAGE: SharedArray<f32, 2560> = SharedArray::UNINIT;

        let _ = lc;
        let bx = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;

        // Phase 0: Stage all D = 2560 input activations once per CTA (10 x 256).
        let mut kc = 0usize;
        while kc < 10 {
            let x_idx = kc * 256 + tid;
            let xv = if x_idx < x.len() { x[x_idx] } else { 0.0f32 };
            X_STAGE[x_idx] = xv;
            kc += 1;
        }
        thread::sync_threads();

        // Phase 1: 8 warps/CTA compute 8 rows of [16480 x 2560] and write `proj_out[g_row]`.
        let warp_id = tid / 32;
        let lane = tid % 32;
        let g_row = bx * 8 + warp_id;
        if g_row < proj_out.len() {
            let mut acc = 0.0f32;
            let mut grp = 0usize;
            while grp < 80 {
                let k_idx = grp * 32 + lane;
                let w_idx = g_row * 2560 + k_idx;
                let s_idx = g_row * 80 + grp;
                let w_byte = if w_idx < w_q8.len() { w_q8[w_idx] } else { 128u8 };
                let sc = if s_idx < w_scales.len() {
                    w_scales[s_idx]
                } else {
                    0.0f32
                };
                let w_val = ((w_byte as f32) - 128.0f32) * sc;
                acc += w_val * X_STAGE[k_idx];
                grp += 1;
            }
            let dot = warp::reduce_sum_f32(acc);
            if lane == 0 {
                proj_out[g_row] = dot;
            }
        }
    }

    /// 1b. GDN 48-Head Decay & Beta Squash Epilogue (`fused_st_gdn_multi.rs:2168-2172`).
    ///
    /// Computes `decay[h] = exp(softplus(alpha[h] + dt_bias[h]) * (-exp(a_log[h])))` and
    /// `beta_s[h] = sigmoid(beta[h])` across all `48` V-heads with full `writes_all_elems`
    /// coverage on both `decay` and `beta_s`.
    #[launch_contract(
        domain = 1,
        block = (64, 1, 1),
        requires = (
            alpha.len() >= decay.len(),
            beta.len() >= beta_s.len(),
            a_log.len() >= decay.len(),
            dt_bias.len() >= decay.len(),
            beta_s.len() == decay.len(),
        ),
    )]
    #[verify(
        no_oob_idx(alpha, beta, a_log, dt_bias, decay, beta_s),
        disjoint_writes(decay, beta_s),
        writes_all_elems(decay, beta_s)
    )]
    #[kernel]
    pub fn gdn_multi_decay_beta_epilogue(
        alpha: &[f32],
        beta: &[f32],
        a_log: &[f32],
        dt_bias: &[f32],
        decay: &mut [f32],
        beta_s: &mut [f32],
    ) {
        let h = thread::index_1d().get();
        if h < decay.len() {
            let a = -exp_f32!(a_log[h]);
            let xx = alpha[h] + dt_bias[h];
            // Branchless softplus `ln(1 + exp(xx))` (exact across `xx <= 80` in f32).
            let sp = ln_f32!(1.0f32 + exp_f32!(xx));
            decay[h] = exp_f32!(sp * a);
        }
        if h < beta_s.len() {
            beta_s[h] = sigmoid_f32!(beta[h]);
        }
    }

    /// 2. GDN Causal 4-Tap Conv1d `SharedArray` Ring / Sliding Window + Absorbed Q/K L2 Norm.
    ///
    /// Mirrors `fused_st_gdn_conv.rs` (`CHANNELS = 10,240`, `GRID = 40`, `BLOCK = 256`,
    /// `HALO_ROWS = 3`, `QK_CTAS = 16` = 32 Q+K heads, `1..=8` verify tokens):
    /// - `CONV_RING: SharedArray<f32, 1024>` (`4` ring slots x `256` channels) holds the 3-row
    ///   history halo plus the incoming token row, rotating modulo 4 across `t in 0..n_tok`.
    /// - `L2_WARP: SharedArray<f32, 8>` stages per-warp `y^2` partial sums (4 warps per 128-dim
    ///   head x 2 heads/CTA) for absorbed Q+K L2 normalization (`ch < 4,096`).
    /// - `out` stores channel-major verify outputs `[10,240][8]` (`out[ch * 8 + t]`, `81,920` f32 =
    ///   `VERIFY_W * GDN_CONV_CH`) so each thread owns a provably disjoint 8-slot slice of `out`.
    /// - Epilogue commits the final 3 rolled halo rows to `hist_out[3][10240]`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            n_tok >= 1,
            n_tok <= 8,
            cur.len() >= n_tok * 10240,
            hist_in.len() >= 30720,
            weights.len() >= 40960,
            out.len() >= 81920,
            hist_out.len() >= 30720,
        ),
    )]
    #[verify(
        no_oob_idx(CONV_RING, L2_WARP, out, hist_out),
        no_data_race(CONV_RING, L2_WARP),
        disjoint_writes(out, hist_out),
        uniform_barriers
    )]
    pub fn gdn_causal_conv1d_ring(
        n_tok: u32,
        cur: &[f32],
        hist_in: &[f32],
        weights: &[f32],
        out: &mut [f32],
        hist_out: &mut [f32],
    ) {
        static mut CONV_RING: SharedArray<f32, 1024> = SharedArray::UNINIT;
        static mut L2_WARP: SharedArray<f32, 8> = SharedArray::UNINIT;

        let _ = lc;
        let ch = thread::index_1d().get();
        let tid = thread::threadIdx_x() as usize;
        let warp_id = tid / 32;
        let lane = tid % 32;
        let half = tid / 128;

        // Phase 0: Load 3-row halo into circular ring slots 0..3 and load 4 tap weights (single guard).
        let mut h0 = 0.0f32;
        let mut h1 = 0.0f32;
        let mut h2 = 0.0f32;
        let mut w0 = 0.0f32;
        let mut w1 = 0.0f32;
        let mut w2 = 0.0f32;
        let mut w3 = 0.0f32;
        let w_base = ch * 4;
        if ch < 10_240 && 20_480 + ch < hist_in.len() && w_base + 3 < weights.len() {
            h0 = hist_in[ch];
            h1 = hist_in[10_240 + ch];
            h2 = hist_in[20_480 + ch];
            w0 = weights[w_base];
            w1 = weights[w_base + 1];
            w2 = weights[w_base + 2];
            w3 = weights[w_base + 3];
        }
        CONV_RING[tid] = h0;
        CONV_RING[256 + tid] = h1;
        CONV_RING[512 + tid] = h2;
        CONV_RING[768 + tid] = 0.0f32;

        // Phase 1..N: Slide 4-tap circular ring over `t in 0..8` (active for `t < n_tok`).
        // Channel-major write `out[ch * 8 + t]` gives each channel thread an exclusive 8-slot lane
        // (`8 * (ch1 - ch2) + (t1 - t2) != 0`), keeping barriers CTA-uniform across all 8 steps.
        let n_tok_u = n_tok as usize;
        let mut t = 0usize;
        while t < 8 {
            let s0 = t % 4;
            let s1 = (t + 1) % 4;
            let s2 = (t + 2) % 4;
            let s3 = (t + 3) % 4;

            let cur_idx = t * 10_240 + ch;
            let mut y = 0.0f32;
            if t < n_tok_u {
                let x_t = if cur_idx < cur.len() {
                    cur[cur_idx]
                } else {
                    0.0f32
                };
                CONV_RING[s3 * 256 + tid] = x_t;

                let acc = w0 * CONV_RING[s0 * 256 + tid]
                    + w1 * CONV_RING[s1 * 256 + tid]
                    + w2 * CONV_RING[s2 * 256 + tid]
                    + w3 * CONV_RING[s3 * 256 + tid];
                y = acc * sigmoid_f32!(acc);
            }

            let wsq = warp::reduce_sum_f32(y * y);
            if lane == 0 {
                L2_WARP[warp_id] = wsq;
            }
            thread::sync_threads();

            let h_base = half * 4;
            let sq = (L2_WARP[h_base] + L2_WARP[h_base + 1])
                + (L2_WARP[h_base + 2] + L2_WARP[h_base + 3]);
            let scale = rsqrt_f32!(sq + 1e-6f32);
            let y_final = if ch < 4_096 { y * scale } else { y };
            let out_idx = ch * 8 + t;
            if ch < 10_240 && t < n_tok_u && out_idx < out.len() {
                out[out_idx] = y_final;
            }
            thread::sync_threads();
            t += 1;
        }

        // Epilogue: Commit final rolled 3-row halo from ring positions `(n_tok + 0..3) % 4`.
        if ch < 10_240 && 20_480 + ch < hist_out.len() {
            let e0 = n_tok_u % 4;
            let e1 = (n_tok_u + 1) % 4;
            let e2 = (n_tok_u + 2) % 4;
            hist_out[ch] = CONV_RING[e0 * 256 + tid];
            hist_out[10_240 + ch] = CONV_RING[e1 * 256 + tid];
            hist_out[20_480 + ch] = CONV_RING[e2 * 256 + tid];
        }
    }

    /// 3. GDN Delta-Rule State Recurrence (`48` heads x `128` dim, `SM_KV[0..192]`, `768` CTAs).
    ///
    /// Mirrors `fused_st_gdn_step.rs` (`NV_TILES = 48 * 16 = 768`, `STEP_COL_TILE = 8`,
    /// `gdn_step_tile_delta` + `gdn_step_tile_out`):
    /// - `48` V-heads x `16` 8-col tiles = `768` CTAs covering all `48 x 128 x 128 = 786,432`
    ///   state elements in coalesced 4x1 tiled bijection `(h = bx / 16, col_tile = bx % 16,
    ///   row_quad = tid / 8, col = tid % 8, r_off = 0..4)` -> `s_base = idx * 4` (`h_qk = h / 3`, `GQA = 3`).
    /// - Each thread owns 4 contiguous rows `[row_base..row_base+4]` of 1 column in registers (`0` loops!),
    ///   reduces across 4 intra-warp row-quads via `shuffle_xor_f32(16, 8)`, and warp leaders
    ///   (`lane < 8`) stage into `SM_KV: SharedArray<f32, 192>` (`8` warps x `24`-col stride).
    /// - `SM_DELTA: SharedArray<f32, 24>`: CTA reduction over all 8 warps computes
    ///   `delta[c] = (v[h, c] - g * sum_w(SM_KV[w*24 + c])) * beta[h]`.
    /// - Updates `state[h, c, r] = state[h, c, r] * g + k[h/3, r] * delta[c]` in place with
    ///   provably disjoint writes across all `768 x 256` threads.
    /// - `SM_O: SharedArray<f32, 192>`: warp-leader staging + CTA reduction outputs
    ///   `oo[h, c] = GDN_Q_SCALE * (q[h/3]^T S_new[:, c])`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            q.len() >= 2048,
            k.len() >= 2048,
            v.len() >= 6144,
            decay.len() >= 48,
            beta.len() >= 48,
            state.len() >= 786432,
            oo.len() >= 6144,
        ),
    )]
    #[verify(
        no_oob_idx(state, oo, SM_KV, SM_DELTA, SM_O),
        no_data_race(SM_KV, SM_DELTA, SM_O),
        disjoint_writes(state, oo),
        uniform_barriers
    )]
    pub fn gdn_delta_rule_step(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        decay: &[f32],
        beta: &[f32],
        state: &mut [f32],
        oo: &mut [f32],
    ) {
        static mut SM_KV: SharedArray<f32, 192> = SharedArray::UNINIT;
        static mut SM_DELTA: SharedArray<f32, 24> = SharedArray::UNINIT;
        static mut SM_O: SharedArray<f32, 192> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d().get();
        let bx = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let warp_id = tid / 32;
        let lane = tid % 32;
        let row_quad = tid / 8;
        let col_in_tile = tid % 8;
        let r0 = row_quad * 4;

        let h = bx / 16;
        let h_qk = h / 3;
        let qk0 = h_qk * 128 + r0;

        let mut k0 = 0.0f32;
        let mut k1 = 0.0f32;
        let mut k2 = 0.0f32;
        let mut k3 = 0.0f32;
        let mut q0 = 0.0f32;
        let mut q1 = 0.0f32;
        let mut q2 = 0.0f32;
        let mut q3 = 0.0f32;
        let mut g = 0.0f32;
        let mut b = 0.0f32;
        if qk0 + 3 < k.len() && qk0 + 3 < q.len() && h < decay.len() && h < beta.len() {
            k0 = k[qk0];
            k1 = k[qk0 + 1];
            k2 = k[qk0 + 2];
            k3 = k[qk0 + 3];
            q0 = q[qk0];
            q1 = q[qk0 + 1];
            q2 = q[qk0 + 2];
            q3 = q[qk0 + 3];
            g = decay[h];
            b = beta[h];
        }

        // Exact coalesced bijection with `[48 heads][128 rows][128 cols]` = `786,432` f32:
        // tile `(h = bx/16, col_tile = bx%16, row_quad = tid/8, col = tid%8, r_off = 0..4)`.
        let s_base = idx * 4;

        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        if s_base + 3 < state.len() {
            s0 = state[s_base];
            s1 = state[s_base + 1];
            s2 = state[s_base + 2];
            s3 = state[s_base + 3];
        }

        // Phase 0: `kv = S^T k` across 16 rows/warp, XOR-reduce (16, 8), stage via `lane < 8` into `SM_KV[0..192)`.
        let mut kv = (s0 * k0 + s1 * k1) + (s2 * k2 + s3 * k3);
        kv += warp::shuffle_xor_f32(kv, 16);
        kv += warp::shuffle_xor_f32(kv, 8);
        if warp_id < 8 && lane < 8 {
            let sm_idx = warp_id * 24 + lane;
            if sm_idx < 192 {
                SM_KV[sm_idx] = kv;
            }
        }
        thread::sync_threads();

        // Phase 1: 8-warp CTA reduction over `SM_KV[0..192)` -> `SM_DELTA[0..8)`.
        if tid < 8 {
            let mut t = 0.0f32;
            let mut w = 0usize;
            while w < 8 {
                let r_idx = w * 24 + tid;
                if r_idx < 192 {
                    t += SM_KV[r_idx];
                }
                w += 1;
            }
            let v_idx = bx * 8 + tid;
            let v_col = if v_idx < v.len() { v[v_idx] } else { 0.0f32 };
            SM_DELTA[tid] = (v_col - g * t) * b;
        }
        thread::sync_threads();

        // Phase 2: Rank-1 state update `S = S * g + k * delta` + coalesced writeback + output projection -> `SM_O[0..192)`.
        let d = SM_DELTA[col_in_tile];
        s0 = s0 * g + k0 * d;
        s1 = s1 * g + k1 * d;
        s2 = s2 * g + k2 * d;
        s3 = s3 * g + k3 * d;
        if s_base + 3 < state.len() {
            state[s_base] = s0;
            state[s_base + 1] = s1;
            state[s_base + 2] = s2;
            state[s_base + 3] = s3;
        }

        let mut o = (s0 * q0 + s1 * q1) + (s2 * q2 + s3 * q3);
        o += warp::shuffle_xor_f32(o, 16);
        o += warp::shuffle_xor_f32(o, 8);
        if warp_id < 8 && lane < 8 {
            let sm_idx = warp_id * 24 + lane;
            if sm_idx < 192 {
                SM_O[sm_idx] = o;
            }
        }
        thread::sync_threads();

        // Phase 3: 8-warp CTA output reduction over `SM_O[0..192)` -> `oo[bx * 8 + tid]`.
        if tid < 8 {
            let mut t = 0.0f32;
            let mut w = 0usize;
            while w < 8 {
                let r_idx = w * 24 + tid;
                if r_idx < 192 {
                    t += SM_O[r_idx];
                }
                w += 1;
            }
            let o_idx = bx * 8 + tid;
            if o_idx < oo.len() {
                oo[o_idx] = t * 0.088_388_35f32;
            }
        }
    }

    /// 4a. GDN L2 Normalization for Q+K Heads (`32` heads x `128` dim = `4,096` f32).
    ///
    /// Mirrors `fused_st_gdn_l2.rs` (`l2norm_heads_kernel`): 128-thread block = 4 warps
    /// reducing `v^2` via `warp::reduce_sum_f32` + `WARP_SQ: SharedArray<f32, 4>`, discharging
    /// `no_oob_idx`, `no_data_race`, `disjoint_writes`, `writes_all_elems`, and `uniform_barriers`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (128, 1, 1),
        requires = (x_in.len() >= x_out.len()),
    )]
    #[verify(
        no_oob_idx(x_in, x_out, WARP_SQ),
        no_data_race(WARP_SQ),
        disjoint_writes(x_out),
        writes_all_elems(x_out),
        uniform_barriers
    )]
    pub fn gdn_l2norm_qk_heads(x_in: &[f32], x_out: &mut [f32]) {
        static mut WARP_SQ: SharedArray<f32, 4> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d().get();
        let tid = thread::threadIdx_x() as usize;
        let warp_id = tid / 32;
        let lane = tid % 32;

        let v = if idx < x_out.len() { x_in[idx] } else { 0.0f32 };
        let wsq = warp::reduce_sum_f32(v * v);
        if lane == 0 {
            WARP_SQ[warp_id] = wsq;
        }
        thread::sync_threads();

        let sq = (WARP_SQ[0] + WARP_SQ[1]) + (WARP_SQ[2] + WARP_SQ[3]);
        let scale = rsqrt_f32!(sq + 1e-6f32);
        if idx < x_out.len() {
            x_out[idx] = v * scale;
        }
    }

    /// 4b. GDN Gated Group RMSNorm (`48` heads x `128` dim = `6,144` f32/token).
    ///
    /// Mirrors `fused_st_gdn_step.rs` (`gdn_step_norm_row`): computes per-head RMS over `128`
    /// channels via `warp::reduce_sum_f32` + `WARP_SQ: SharedArray<f32, 4>`, then applies either
    /// `SiLU(z) * rms(o) * gamma` (`use_silu != 0`) or production `sigmoid(z) * rms(o) * gamma`
    /// (`use_silu == 0`), proving `no_oob_idx`, `no_data_race`, `disjoint_writes`, `writes_all_elems`,
    /// and `uniform_barriers`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (128, 1, 1),
        requires = (
            oo.len() >= out.len(),
            z.len() >= out.len(),
            gamma.len() >= out.len(),
        ),
    )]
    #[verify(
        no_oob_idx(oo, z, gamma, out, WARP_SQ),
        no_data_race(WARP_SQ),
        disjoint_writes(out),
        writes_all_elems(out),
        uniform_barriers
    )]
    pub fn gdn_gated_group_rmsnorm(
        use_silu: u32,
        oo: &[f32],
        z: &[f32],
        gamma: &[f32],
        out: &mut [f32],
    ) {
        static mut WARP_SQ: SharedArray<f32, 4> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d().get();
        let tid = thread::threadIdx_x() as usize;
        let warp_id = tid / 32;
        let lane = tid % 32;

        let o = if idx < out.len() { oo[idx] } else { 0.0f32 };
        let wsq = warp::reduce_sum_f32(o * o);
        if lane == 0 {
            WARP_SQ[warp_id] = wsq;
        }
        thread::sync_threads();

        let sq = (WARP_SQ[0] + WARP_SQ[1]) + (WARP_SQ[2] + WARP_SQ[3]);
        let rms = rsqrt_f32!(sq / 128.0f32 + 1e-6f32);
        if idx < out.len() {
            let zv = z[idx];
            let sig_z = sigmoid_f32!(zv);
            let silu_f = (use_silu & 1) as f32;
            let gate = (1.0f32 - silu_f) * sig_z + silu_f * (zv * sig_z);
            out[idx] = o * rms * gamma[idx] * gate;
        }
    }

    /// 5a. Wave-6 Tree-2 Parent-Indexed GDN Causal Conv1d Recurrence + Winning-Leaf Halo Extraction.
    ///
    /// Evaluates the 4-tap causal Conv1d + SiLU + absorbed Q/K L2 normalization across all `8`
    /// verify tree nodes using `parent_row(r)` unpacked from the high 32 bits of
    /// `TREE2_CANONICAL_DELTAS = 0x1040_2100_2121_3210` (`[0, 0, 1, 2, 0, 4, 0, 1]`), staging
    /// the 3 initial halo rows + 8 node inputs in `SH_ROWS[11 * 256]` (`11,264 B`) and committing
    /// the winning-leaf (`win_leaf_row < 8`) 3-row post-halo into `hist_out[3][10240]`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            win_leaf_row < 8,
            cur.len() >= 81920,
            hist_in.len() >= 30720,
            weights.len() >= 40960,
            out.len() >= 81920,
            hist_out.len() >= 30720,
        ),
    )]
    #[verify(
        no_oob_idx(cur, hist_in, weights, out, hist_out, SH_ROWS, SH_PRE, SH_HALO, L2_WARP),
        no_data_race(SH_ROWS, SH_PRE, SH_HALO, L2_WARP),
        disjoint_writes(out, hist_out),
        uniform_barriers
    )]
    pub fn gdn_tree2_conv1d_recurrence(
        tree_deltas: u64,
        win_leaf_row: u32,
        cur: &[f32],
        hist_in: &[f32],
        weights: &[f32],
        out: &mut [f32],
        hist_out: &mut [f32],
    ) {
        /// `3` pre-round halo rows (`0..3`) + `8` Tree-2 node input rows (`3..11`) x `256` ch (`11,264 B`).
        static mut SH_ROWS: SharedArray<f32, 2816> = SharedArray::UNINIT;
        /// Packed pre-node 3-row halo indices (`i0 | (i1<<4) | (i2<<8)`, `i_k in 0..11`) per node (`32 B`).
        static mut SH_PRE: SharedArray<u32, 8> = SharedArray::UNINIT;
        /// Packed post-node 3-row halo indices (`e0 | (e1<<4) | (e2<<8)`, `e_k in 0..11`) per node (`32 B`).
        static mut SH_HALO: SharedArray<u32, 8> = SharedArray::UNINIT;
        /// Per-warp `y^2` partials for absorbed dual-half Q/K L2 norm (`32 B`).
        static mut L2_WARP: SharedArray<f32, 8> = SharedArray::UNINIT;

        let _ = lc;
        let ch = thread::index_1d().get();
        let tid = thread::threadIdx_x() as usize;
        let warp_id = tid / 32;
        let lane = tid % 32;
        let half = tid / 128;

        // Phase 0: Thread 0 builds parent-indexed packed 3-row halo maps from `tree_deltas`
        // high 32b nibbles (`parent_row(r) < r` for `r > 0`), while all 256 threads stage `SH_ROWS`.
        if tid == 0 {
            SH_PRE[0] = 0x210u32; // [0, 1, 2]
            SH_HALO[0] = 0x321u32; // [1, 2, 3]
            let mut r = 1usize;
            while r < TREE2_NODES {
                let raw_p = ((tree_deltas >> ((32 + r * 4) & 63)) & 0xF) as usize;
                let p = if raw_p < r { raw_p } else { 0usize };
                let pre_p = SH_HALO[p];
                SH_PRE[r] = pre_p;
                SH_HALO[r] = ((pre_p >> 4) & 0xFFu32) | (((3 + r) as u32) << 8);
                r += 1;
            }
        }

        let mut h0 = 0.0f32;
        let mut h1 = 0.0f32;
        let mut h2 = 0.0f32;
        let mut w0 = 0.0f32;
        let mut w1 = 0.0f32;
        let mut w2 = 0.0f32;
        let mut w3 = 0.0f32;
        let w_base = ch * 4;
        if ch < 10_240 && 20_480 + ch < hist_in.len() && w_base + 3 < weights.len() {
            h0 = hist_in[ch];
            h1 = hist_in[10_240 + ch];
            h2 = hist_in[20_480 + ch];
            w0 = weights[w_base];
            w1 = weights[w_base + 1];
            w2 = weights[w_base + 2];
            w3 = weights[w_base + 3];
        }
        SH_ROWS[tid] = h0;
        SH_ROWS[256 + tid] = h1;
        SH_ROWS[512 + tid] = h2;
        let mut nr = 0usize;
        while nr < TREE2_NODES {
            let cur_idx = nr * 10_240 + ch;
            SH_ROWS[(3 + nr) * 256 + tid] = if ch < 10_240 && cur_idx < cur.len() {
                cur[cur_idx]
            } else {
                0.0f32
            };
            nr += 1;
        }
        thread::sync_threads();

        // Phase 1: Evaluate all 8 Tree-2 nodes with parent-indexed 4-tap causal conv + Q/K L2 norm.
        let mut r = 0usize;
        while r < TREE2_NODES {
            let pre_packed = SH_PRE[r];
            let i0 = (pre_packed & 0xFu32) as usize;
            let i1 = ((pre_packed >> 4) & 0xFu32) as usize;
            let i2 = ((pre_packed >> 8) & 0xFu32) as usize;
            let v0 = if i0 < 11 { SH_ROWS[i0 * 256 + tid] } else { 0.0f32 };
            let v1 = if i1 < 11 { SH_ROWS[i1 * 256 + tid] } else { 0.0f32 };
            let v2 = if i2 < 11 { SH_ROWS[i2 * 256 + tid] } else { 0.0f32 };
            let v3 = SH_ROWS[(3 + r) * 256 + tid];
            let acc = w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3;
            let y = acc * sigmoid_f32!(acc);

            let wsq = warp::reduce_sum_f32(y * y);
            if lane == 0 {
                L2_WARP[warp_id] = wsq;
            }
            thread::sync_threads();

            let h_base = half * 4;
            let sq = (L2_WARP[h_base] + L2_WARP[h_base + 1])
                + (L2_WARP[h_base + 2] + L2_WARP[h_base + 3]);
            let scale = rsqrt_f32!(sq + 1e-6f32);
            let y_final = if ch < 4_096 { y * scale } else { y };
            let out_idx = ch * 8 + r;
            if ch < 10_240 && out_idx < out.len() {
                out[out_idx] = y_final;
            }
            thread::sync_threads();
            r += 1;
        }

        // Epilogue: Extract winning-leaf (`win_leaf_row < 8`) committed 3-row halo into `hist_out`.
        if ch < 10_240 && 20_480 + ch < hist_out.len() {
            let wl = (win_leaf_row as usize) & 7;
            let ep_packed = SH_HALO[wl];
            let e0 = (ep_packed & 0xFu32) as usize;
            let e1 = ((ep_packed >> 4) & 0xFu32) as usize;
            let e2 = ((ep_packed >> 8) & 0xFu32) as usize;
            hist_out[ch] = if e0 < 11 { SH_ROWS[e0 * 256 + tid] } else { 0.0f32 };
            hist_out[10_240 + ch] = if e1 < 11 { SH_ROWS[e1 * 256 + tid] } else { 0.0f32 };
            hist_out[20_480 + ch] = if e2 < 11 { SH_ROWS[e2 * 256 + tid] } else { 0.0f32 };
        }
    }

    /// 5b. Wave-6 Tree-2 Parent-Indexed GDN Delta-Rule State Recurrence + Winning-Leaf Extraction.
    ///
    /// Executes the exact 48-head x 128x128 (`786,432` f32, `3,072` CTAs = `48` heads x `64`
    /// 2-col tiles, `128` rows x `2` cols = `256` threads/CTA = `1` state elem/thread) GDN
    /// delta-rule recurrence across all `8` Tree-2 verify nodes where node `0` starts from
    /// `state_init` and each node `r in 1..8` branches from `state_tree[idx * 8 + parent_row(r)]`
    /// (`parent_row(r)` from high 32 bits of `TREE2_CANONICAL_DELTAS`), then extracts
    /// `state_tree[idx * 8 + win_leaf_row]` into `state_commit[idx]`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            win_leaf_row < 8,
            q.len() >= 16384,
            k.len() >= 16384,
            v.len() >= 49152,
            decay.len() >= 384,
            beta.len() >= 384,
            state_init.len() >= 786432,
            state_tree.len() >= 6291456,
            state_commit.len() >= 786432,
            oo_tree.len() >= 49152,
        ),
    )]
    #[verify(
        no_oob_idx(
            q,
            k,
            v,
            decay,
            beta,
            state_init,
            state_tree,
            state_commit,
            oo_tree,
            SH_PAR,
            SM_KV,
            SM_DELTA,
            SM_O
        ),
        no_data_race(SH_PAR, SM_KV, SM_DELTA, SM_O),
        disjoint_writes(state_tree, state_commit, oo_tree),
        uniform_barriers
    )]
    pub fn gdn_tree2_delta_rule_recurrence(
        tree_deltas: u64,
        win_leaf_row: u32,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        decay: &[f32],
        beta: &[f32],
        state_init: &[f32],
        state_tree: &mut [f32],
        state_commit: &mut [f32],
        oo_tree: &mut [f32],
    ) {
        static mut SH_PAR: SharedArray<u32, 8> = SharedArray::UNINIT;
        static mut SM_KV: SharedArray<f32, 16> = SharedArray::UNINIT;
        static mut SM_DELTA: SharedArray<f32, 2> = SharedArray::UNINIT;
        static mut SM_O: SharedArray<f32, 16> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d().get();
        let bx = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let warp_id = tid / 32;
        let lane = tid % 32;
        let row_i = tid / 2;
        let col_loc = tid % 2;
        let h = bx / 64;
        let h_qk = h / 3;
        let tree_base = idx * TREE2_NODES;

        // Phase 0: Unpack parent map `parent_row(r)` from high 32b nibbles of `tree_deltas`.
        if tid < TREE2_NODES {
            let raw_p = ((tree_deltas >> ((32 + tid * 4) & 63)) & 0xF) as usize;
            let valid_p = if tid == 0 {
                0usize
            } else if raw_p < tid {
                raw_p
            } else {
                0usize
            };
            SH_PAR[tid] = valid_p as u32;
        }
        thread::sync_threads();

        // Phase 1: Topological parent-indexed delta-rule recurrence over `r in 0..8`.
        let mut r = 0usize;
        while r < TREE2_NODES {
            let raw_p = (SH_PAR[r] & 7) as usize;
            let p = if raw_p < r { raw_p } else { 0usize };

            let qk_idx = r * 2_048 + h_qk * 128 + row_i;
            let hb = r * 48 + h;
            let mut k_val = 0.0f32;
            let mut q_val = 0.0f32;
            let mut g = 0.0f32;
            let mut b = 0.0f32;
            let mut s = 0.0f32;
            if bx < 3_072 {
                if qk_idx < k.len() && qk_idx < q.len() && hb < decay.len() && hb < beta.len() {
                    k_val = k[qk_idx];
                    q_val = q[qk_idx];
                    g = decay[hb];
                    b = beta[hb];
                }
                if r == 0 {
                    if idx < state_init.len() {
                        s = state_init[idx];
                    }
                } else {
                    let par_idx = tree_base + p;
                    if par_idx < state_tree.len() {
                        s = state_tree[par_idx];
                    }
                }
            }

            let mut kv = s * k_val;
            kv += warp::shuffle_xor_f32(kv, 16);
            kv += warp::shuffle_xor_f32(kv, 8);
            kv += warp::shuffle_xor_f32(kv, 4);
            kv += warp::shuffle_xor_f32(kv, 2);
            if warp_id < 8 && lane < 2 {
                let sm_idx = warp_id * 2 + lane;
                if sm_idx < 16 {
                    SM_KV[sm_idx] = kv;
                }
            }
            thread::sync_threads();

            if tid < 2 {
                let t = ((SM_KV[tid] + SM_KV[2 + tid]) + (SM_KV[4 + tid] + SM_KV[6 + tid]))
                    + ((SM_KV[8 + tid] + SM_KV[10 + tid]) + (SM_KV[12 + tid] + SM_KV[14 + tid]));
                let v_idx = r * GDN_Z_CH + bx * 2 + tid;
                let v_col = if bx < 3_072 && v_idx < v.len() {
                    v[v_idx]
                } else {
                    0.0f32
                };
                SM_DELTA[tid] = (v_col - g * t) * b;
            }
            thread::sync_threads();

            let d = SM_DELTA[col_loc];
            let s_new = s * g + k_val * d;
            if bx < 3_072 {
                let dst_idx = tree_base + r;
                if dst_idx < state_tree.len() {
                    state_tree[dst_idx] = s_new;
                }
            }

            let mut o = s_new * q_val;
            o += warp::shuffle_xor_f32(o, 16);
            o += warp::shuffle_xor_f32(o, 8);
            o += warp::shuffle_xor_f32(o, 4);
            o += warp::shuffle_xor_f32(o, 2);
            if warp_id < 8 && lane < 2 {
                let sm_idx = warp_id * 2 + lane;
                if sm_idx < 16 {
                    SM_O[sm_idx] = o;
                }
            }
            thread::sync_threads();

            if bx < 3_072 && tid < 2 {
                let t = ((SM_O[tid] + SM_O[2 + tid]) + (SM_O[4 + tid] + SM_O[6 + tid]))
                    + ((SM_O[8 + tid] + SM_O[10 + tid]) + (SM_O[12 + tid] + SM_O[14 + tid]));
                let o_idx = (bx * 2 + tid) * TREE2_NODES + r;
                if o_idx < oo_tree.len() {
                    oo_tree[o_idx] = t * 0.088_388_35f32;
                }
            }
            thread::sync_threads();
            r += 1;
        }

        // Epilogue: Extract winning-leaf (`win_leaf_row < 8`) committed state into `state_commit`.
        if bx < 3_072 {
            let wl = (win_leaf_row as usize) & 7;
            let win_idx = tree_base + wl;
            if win_idx < state_tree.len() && idx < state_commit.len() {
                state_commit[idx] = state_tree[win_idx];
            }
        }
    }
}

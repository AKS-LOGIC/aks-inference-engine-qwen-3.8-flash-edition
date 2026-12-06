//! Formally verified QSA Q/K/V projection indexing, NeoX RoPE + QK RMSNorm
//! swizzled staging, K8V4 quantize & paged-KV packing, and `out_proj` verify-8
//! 512-dim staging + 188-CTA pair half-reduction epilogue (`oxide-proofs-preview`).
//!
//! Every kernel below carries real `Qwen3.8-Flash-Next` (`FLASH_NEXT` + `native_engine.rs`)
//! model dimensions, zero `unsafe` blocks inside `#[verify(...)]` bodies, Lean 4 `v4.33.1`
//! (`0 sorryAx`) proofs, and zero bounds-check `trap;` instructions in emitted SM120 PTX:
//!
//! 1. `qsa_qkv_merged_tile_proj` (`fused_st_qsa_q.rs` / `fused_st_qsa_kv.rs`):
//!    Merged 832-tile (`2` KV halves x `416` 16-row tiles = `24x512` Q + `2x256` K + `2x256` V)
//!    MXFP8 projection across `W <= 8` verify rows with 8-warp `SH_RED[1024]` reduction.
//! 2. `qsa_qkv_slot_deinterleave_1d` (`fused_st_qsa_q.rs` / `qsa_kv.rs`):
//!    1D `writes_all_elems` de-interleave of `[W, 24, 512]` `[Q(256), Gate(256)]` slots.
//! 3. `qsa_x_e4m3_stage_n8` (`fused_st_qsa_q.rs::stage_qsa_x_e4m3_n8`):
//!    Cooperative `W <= 8` activation E4M3 + UE8M0 quantization staging into
//!    `SH_XE[5120]` (`20,480 B`) + `SH_XS[640]` (`640 B`) = `21,120 B`.
//! 4. `qsa_qk_rmsnorm_neox_rope_swizzle` (`fused_st_qsa_prep.rs`):
//!    4-phase CTA RMSNorm (`RED[8]`) + in-place NeoX split-half `(i, i+32)` RoPE (`STAGE[256]`)
//!    + Normalized Sylvester H256 + exact `q_prep_to_qsm_warp` bank-conflict-free XOR swizzle
//!    `q_r * 32 + ((r ^ q_r) << 2) + q_lo` (`QSM_SWZ[256]`).
//! 5. `qsa_k8v4_quant_paged_pack` (`fused_st_qsa_prep.rs` / `qsa_kv.rs`):
//!    Whole-CTA uniform-barrier H256 + K8 (FP8 E4M3 + UE8M0/128) & V4 (NVFP4 E2M1 + E4M3/16)
//!    staging (`ROT[256]`, `SH_KCODE[64]`, `SH_KSCALE[2]`, `SH_VCODE[32]`, `SH_VSCALE[16]`)
//!    and paged-KV slot packing (`pagetbl[si * max_pages + (pos >> 9)] * 512 + (pos & 511)`).
//! 6. `out_proj_verify8_512_stage_dot` (`fused_st_out_proj.rs`):
//!    376-CTA (`2` halves x `188` CTAs, `13..=14` rows/CTA over `N = 2560`, `K = 6144`)
//!    6-stage x 512-dim XOR-swizzled `X_SH[4096]` (`16,384 B`, `lo ^ (hi & 7)`) activation
//!    staging + `SH_META[4]` + MXFP8 half-warp dot product into disjoint `part_out[2, 8, 2560]`.
//! 7. `out_proj_pair_half_reduce_epilogue` (`fused_st_out_proj.rs`):
//!    188-CTA pair half-reduction epilogue (`SH_H0[128]`, `SH_H1[128]`) folding half-0 + half-1
//!    with Warp-0 coalesced writeback, finite clamp, and pad-row zeroing (`W <= 8`, `N = 2560`).

use cuda_device::{
    SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread, verify, warp,
};

pub const TRACK_NAME: &str = "qsa_prep_out";

/// Standard CTA block width (`256` threads = `8` warps = `16` half-warps).
pub const BLOCK_SIZE: u32 = 256;

// ---- QSA Q/K/V projection geometry (`FLASH_NEXT`: 24 Q heads x 512, 2 KV heads x 256, D=2560) ----
pub const QSA_Q_HEADS: usize = 24;
pub const QSA_Q_FULL_DIM: usize = 512;
pub const QSA_HEAD_DIM: usize = 256;
pub const QSA_M_Q: usize = QSA_Q_HEADS * QSA_Q_FULL_DIM; // 12,288
/// Power-of-2 padded per-token Q output stride (`16,384 = 2^14 >= 12,288`) for exact `disjoint_writes`.
pub const QSA_M_Q_PAD: usize = 16_384;
pub const QSA_KV_HEADS: usize = 2;
pub const QSA_M_KV: usize = QSA_KV_HEADS * QSA_HEAD_DIM; // 512
pub const QSA_K_DIM: usize = 2560;
pub const QSA_K_GROUPS: usize = QSA_K_DIM / 32; // 80
pub const QSA_VERIFY_W: usize = 8;
pub const QSA_Q_HALF_TILES: usize = (QSA_M_Q / 2) / 16; // 384
pub const QSA_KV_HALF_TILES: usize = (QSA_M_KV / 2) / 16; // 16
pub const QSA_HALF_TILES: usize = QSA_Q_HALF_TILES + 2 * QSA_KV_HALF_TILES; // 416
pub const QSA_TOTAL_TILES: usize = 2 * QSA_HALF_TILES; // 832
pub const QSA_SH_XE_WORDS: usize = (QSA_VERIFY_W * QSA_K_DIM) / 4; // 5,120 u32 = 20,480 B
pub const QSA_SH_XS_BYTES: usize = QSA_VERIFY_W * QSA_K_GROUPS; // 640 u8

// ---- QSA RoPE & K8V4 paged-KV cache geometry (`FLASH_NEXT`: rotary_dim=64, 9,648 B/tok) ----
pub const QSA_ROPE_PAIRS: usize = 32; // n_rot = 64
pub const KV_PAGE_SIZE: usize = 512;
pub const K_BYTES_PER_POS: usize = 512; // 2 heads x 256 FP8 E4M3 bytes
pub const K_SCALE_PER_POS: usize = 4; // 2 heads x 2 UE8M0 bytes
pub const V_BYTES_PER_POS: usize = 256; // 2 heads x 128 packed NVFP4 bytes
pub const V_SCALE_PER_POS: usize = 32; // 2 heads x 16 E4M3 G16 bytes

// ---- `out_proj` Stage-7C verify-8 geometry (`N=2560`, `K=6144=24*256`, `376=2*188` CTAs) ----
pub const OUT_N_ROWS: usize = 2560;
pub const OUT_K_DIM: usize = 6144;
pub const OUT_K_HALF: usize = OUT_K_DIM / 2; // 3,072
pub const OUT_K_GROUPS: usize = OUT_K_DIM / 32; // 192
pub const OUT_K_HALF_GROUPS: usize = OUT_K_HALF / 32; // 96
pub const OUT_STAGE_K: usize = 512;
pub const OUT_STAGES_PER_HALF: usize = OUT_K_HALF / OUT_STAGE_K; // 6
pub const OUT_HALF_CTAS: usize = 188;
pub const OUT_TOTAL_CTAS: usize = 2 * OUT_HALF_CTAS; // 376
pub const OUT_VER_HALF_STRIDE: usize = QSA_VERIFY_W * OUT_N_ROWS; // 20,480
/// Power-of-2 CTA-local slot stride (`8` verify tokens x `16` row slots = `128 = 2^7`).
pub const OUT_CTA_SLOTS: usize = QSA_VERIFY_W * 16; // 128
pub const OUT_HALF_CTA_SLOTS: usize = OUT_HALF_CTAS * OUT_CTA_SLOTS; // 24,064

// ---- Locked Wave-6 Tree-2 ABI specification (8-node distinct-child Gumbel tree) ----
/// `byte r` = causal ancestor bitmask over verify slots `0..8` for node `r` in
/// `[0: r0, 1: a1, 2: a2, 3: a3, 4: b1, 5: b2, 6: c1, 7: d2]`.
pub const TREE2_CANONICAL_MASK: u64 = 0x83_41_31_11_0F_07_03_01;
/// Low 32b nibbles: `pos_delta(r) = [0, 1, 2, 3, 1, 2, 1, 2]`;
/// High 32b nibbles: `parent_row(r) = [0, 0, 1, 2, 0, 4, 0, 1]`.
pub const TREE2_CANONICAL_DELTAS: u64 = 0x1040_2100_2121_3210;
pub const TREE2_NODES: usize = 8;
pub const TREE2_MAX_DEPTH: usize = 3;
pub const TREE2_MAX_POS0: u32 = 1_048_576;

const _: () = assert!(
    ((TREE2_CANONICAL_MASK >> 0) & 0xFF) == 0x01
        && ((TREE2_CANONICAL_MASK >> 8) & 0xFF) == 0x03
        && ((TREE2_CANONICAL_MASK >> 16) & 0xFF) == 0x07
        && ((TREE2_CANONICAL_MASK >> 24) & 0xFF) == 0x0F
        && ((TREE2_CANONICAL_MASK >> 32) & 0xFF) == 0x11
        && ((TREE2_CANONICAL_MASK >> 40) & 0xFF) == 0x31
        && ((TREE2_CANONICAL_MASK >> 48) & 0xFF) == 0x41
        && ((TREE2_CANONICAL_MASK >> 56) & 0xFF) == 0x83
        && ((TREE2_CANONICAL_DELTAS >> 0) & 0xF) == 0
        && ((TREE2_CANONICAL_DELTAS >> 4) & 0xF) == 1
        && ((TREE2_CANONICAL_DELTAS >> 8) & 0xF) == 2
        && ((TREE2_CANONICAL_DELTAS >> 12) & 0xF) == 3
        && ((TREE2_CANONICAL_DELTAS >> 16) & 0xF) == 1
        && ((TREE2_CANONICAL_DELTAS >> 20) & 0xF) == 2
        && ((TREE2_CANONICAL_DELTAS >> 24) & 0xF) == 1
        && ((TREE2_CANONICAL_DELTAS >> 28) & 0xF) == 2
        && ((TREE2_CANONICAL_DELTAS >> 32) & 0xF) == 0
        && ((TREE2_CANONICAL_DELTAS >> 36) & 0xF) == 0
        && ((TREE2_CANONICAL_DELTAS >> 40) & 0xF) == 1
        && ((TREE2_CANONICAL_DELTAS >> 44) & 0xF) == 2
        && ((TREE2_CANONICAL_DELTAS >> 48) & 0xF) == 0
        && ((TREE2_CANONICAL_DELTAS >> 52) & 0xF) == 4
        && ((TREE2_CANONICAL_DELTAS >> 56) & 0xF) == 0
        && ((TREE2_CANONICAL_DELTAS >> 60) & 0xF) == 1
);

// Independent `FLASH_NEXT` (`crates/core/src/lib.rs`) & `native_engine.rs` capacity invariants:
const _: () = assert!(
    QSA_M_Q == 24 * 512
        && QSA_M_KV == 2 * 256
        && QSA_K_DIM == 2560
        && QSA_ROPE_PAIRS * 2 == 64
        && (K_BYTES_PER_POS + K_SCALE_PER_POS + V_BYTES_PER_POS + V_SCALE_PER_POS) == 804
        && 12 * 804 == 9_648
        && QSA_SH_XE_WORDS * 4 + QSA_SH_XS_BYTES == 21_120
        && QSA_SH_XE_WORDS * 4 + QSA_SH_XS_BYTES <= 24_576
        && OUT_TOTAL_CTAS == 376
        && OUT_N_ROWS == 2560
        && OUT_K_DIM == 24 * 256
        && OUT_VER_HALF_STRIDE * 2 * 4 == 163_840
        && OUT_VER_HALF_STRIDE * 2 * 4 <= 7_340_032
        && QSA_VERIFY_W * OUT_STAGE_K * 4 + 16 <= 24_576
);

// =============================================================================
// Branchless AST-level inline macros (ZERO CFG diamonds, ZERO `mir.call`, ZERO `unsafe`)
// =============================================================================

/// Branchless finite absolute value: clears sign bit and zeros NaN/Inf (`0` CFG branches).
macro_rules! f32_abs_finite {
    ($x:expr) => {{
        let bits = ($x).to_bits() & 0x7FFF_FFFFu32;
        let is_fin = (bits < 0x7F80_0000u32) as u32;
        f32::from_bits(bits & 0u32.wrapping_sub(is_fin))
    }};
}

/// Branchless max of two non-negative finite `f32` values via IEEE-754 bit order (`0` branches).
macro_rules! f32_max_nonneg {
    ($a:expr, $b:expr) => {{
        let ab = ($a).to_bits();
        let bb = ($b).to_bits();
        let a_ge = (ab >= bb) as u32;
        let mask = 0u32.wrapping_sub(a_ge);
        f32::from_bits((ab & mask) | (bb & !mask))
    }};
}

macro_rules! f32_is_finite_bits {
    ($x:expr) => {
        (($x).to_bits() & 0x7F80_0000u32) != 0x7F80_0000u32
    };
}

/// Pure IEEE-754 bit-seed + 4-step Newton-Raphson `1 / sqrt(x)` (`< 1 ULP`, `0` branches).
macro_rules! f32_rsqrt_exact {
    ($x:expr) => {{
        let xv: f32 = $x;
        let half = 0.5f32 * xv;
        let i = 0x5f37_5a86u32.wrapping_sub(xv.to_bits() >> 1);
        let mut y = f32::from_bits(i);
        y = y * (1.5f32 - half * y * y);
        y = y * (1.5f32 - half * y * y);
        y = y * (1.5f32 - half * y * y);
        y = y * (1.5f32 - half * y * y);
        y
    }};
}

/// Branchless FP8 E4M3FN byte -> `f32` (`0` CFG branches, bit-exact to `main.rs::e4m3_to_f32`).
macro_rules! e4m3_to_f32 {
    ($b:expr) => {{
        let b_u32 = ($b) as u32;
        let sign_bit = (b_u32 & 0x80u32) << 24;
        let e = (b_u32 >> 3) & 0xFu32;
        let m = (b_u32 & 7u32) as f32;
        let is_norm = (e != 0) as u32;
        let sub_val = (m * 0.125f32) * f32::from_bits(121u32 << 23);
        let norm_val = (1.0f32 + m * 0.125f32) * f32::from_bits((e + 120u32) << 23);
        let mask = 0u32.wrapping_sub(is_norm);
        let mag_bits = (norm_val.to_bits() & mask) | (sub_val.to_bits() & !mask);
        f32::from_bits(mag_bits | sign_bit)
    }};
}

/// Branchless UE8M0 byte -> `2^(b - 127)` (`0` CFG branches, bit-exact to `main.rs::e8m0_to_f32`).
macro_rules! e8m0_to_f32 {
    ($b:expr) => {{
        let b_u32 = ($b) as u32;
        let nz = (b_u32 != 0) as u32;
        let mask = 0u32.wrapping_sub(nz);
        let bits = ((b_u32 << 23) & mask) | ((1u32 << 22) & !mask);
        f32::from_bits(bits)
    }};
}

/// Branchless unsigned magnitude -> FP8 E4M3FN byte (`0` CFG branches, saturates to `0x7E`).
macro_rules! enc_e4m3_mag {
    ($v:expr) => {{
        let vf: f32 = $v;
        let pos_m = 0u32.wrapping_sub((vf > 0.0f32) as u32);
        let bits = vf.to_bits();
        let exp_raw = (bits >> 23) & 0xFFu32;
        let mant = (bits & 0x7F_FFFFu32) as f32 * (1.0f32 / 8_388_608.0f32);
        let m3_raw = (mant * 8.0f32 + 0.5f32) as u32;
        let carry = (m3_raw >= 8u32) as u32;
        let exp_adj = exp_raw.wrapping_add(carry);
        let m3 = m3_raw & 0u32.wrapping_sub(1u32 - carry);

        // Subnormal range (`0 < vf < 2^-6`, `exp_raw < 121`): scale by `512 = 2^9` (`mm = 8` -> `0x08` smallest normal).
        let sub_m = 0u32.wrapping_sub((exp_raw < 121u32) as u32);
        let mm_raw = (vf * 512.0f32 + 0.5f32) as u32;
        let mm_gt8 = 0u32.wrapping_sub((mm_raw > 8u32) as u32);
        let sub_code = (8u32 & mm_gt8) | (mm_raw & !mm_gt8);

        // Normal range (`vf >= 2^-6`, `exp_raw >= 121`, `ee = exp_adj - 120 in 1..=15`, saturate at `0x7E = 448.0`).
        let norm_m = 0u32.wrapping_sub((exp_raw >= 121u32) as u32);
        let ee_raw = exp_adj.wrapping_sub(120u32);
        let norm_raw = (ee_raw << 3) | (m3 & 7u32);
        let is_ovf = 0u32.wrapping_sub(((ee_raw > 15u32) | (norm_raw >= 0x7Fu32)) as u32);
        let norm_code = (0x7Eu32 & is_ovf) | (norm_raw & !is_ovf);

        let code = (sub_code & sub_m) | (norm_code & norm_m);
        (code & pos_m) as u8
    }};
}

/// Branchless signed FP8 E4M3FN encoding (`val * inv`, `0` CFG branches).
macro_rules! enc_e4m3_signed {
    ($val:expr, $inv:expr) => {{
        let x: f32 = ($val) * ($inv);
        let mag = enc_e4m3_mag!(f32_abs_finite!(x)) as u32;
        let sgn = ((x < 0.0f32) as u32) << 7;
        (mag | sgn) as u8
    }};
}

/// Branchless UE8M0 scale byte for MXFP8 E4M3 (`0` CFG branches, bit-exact to `pm_ue8m0_for_e4m3`).
macro_rules! ue8m0_for_e4m3 {
    ($amax:expr) => {{
        let am: f32 = $amax;
        let zero_m = 0u32.wrapping_sub((am <= 0.0f32) as u32);
        let d = am * (1.0f32 / 448.0f32);
        let tiny_m = 0u32.wrapping_sub((d <= f32::from_bits(1u32 << 23)) as u32);
        let exp_raw = d.to_bits().wrapping_add(0x7F_FFFFu32) >> 23;
        let lt1_m = 0u32.wrapping_sub((exp_raw < 1u32) as u32);
        let gt254_m = 0u32.wrapping_sub((exp_raw > 254u32) as u32);
        let exp_c1 = (1u32 & lt1_m) | (exp_raw & !lt1_m);
        let exp_c2 = (254u32 & gt254_m) | (exp_c1 & !gt254_m);
        let nz_val = (1u32 & tiny_m) | (exp_c2 & !tiny_m);
        ((127u32 & zero_m) | (nz_val & !zero_m)) as u8
    }};
}

/// Branchless reciprocal `2^(-(sb - 127))` (`0` CFG branches, bit-exact to `pm_ue8m0_inv`).
macro_rules! ue8m0_inv {
    ($sb:expr) => {{
        let sb_u32 = ($sb) as u32;
        let is_254 = (sb_u32 == 254u32) as u32;
        let mask = 0u32.wrapping_sub(is_254);
        let bits = ((1u32 << 22) & mask) | ((254u32.wrapping_sub(sb_u32) << 23) & !mask);
        f32::from_bits(bits)
    }};
}

/// Branchless nearest NVFP4 E2M1 nibble encoder (`0` CFG branches, bit-exact to `q_e2m1_dev`).
macro_rules! q_e2m1 {
    ($v:expr) => {{
        let vf: f32 = $v;
        let a = f32::from_bits(vf.to_bits() & 0x7FFF_FFFFu32);
        let finite = (a < 1e30f32) as u32;
        let mag = ((a > 0.25f32) as u32)
            + ((a > 0.75f32) as u32)
            + ((a > 1.25f32) as u32)
            + ((a > 1.75f32) as u32)
            + ((a > 2.5f32) as u32)
            + ((a > 3.5f32) as u32)
            + ((a > 5.0f32) as u32);
        let sign = ((vf < 0.0f32) as u32) << 3;
        ((mag & 0u32.wrapping_sub(finite)) | sign) as u8
    }};
}

/// Branchless in-warp Sylvester Hadamard butterfly across `strides` (`0` inner `if` diamonds!).
/// Uses `p + sgn * v` where `sgn = +1.0` when `(lane & stride) == 0` and `-1.0` otherwise.
macro_rules! hadamard_warp_step {
    ($v:expr, $lane_u:expr, $stride:expr) => {{
        let val: f32 = $v;
        let sgn = 1.0f32 - 2.0f32 * ((($lane_u & ($stride)) != 0) as u32 as f32);
        warp::shuffle_xor_f32(val, $stride) + sgn * val
    }};
}

macro_rules! half_warp_reduce_sum_f32 {
    ($v:expr) => {{
        let mut s: f32 = $v;
        s += warp::shuffle_xor_f32(s, 8);
        s += warp::shuffle_xor_f32(s, 4);
        s += warp::shuffle_xor_f32(s, 2);
        s += warp::shuffle_xor_f32(s, 1);
        s
    }};
}

#[cuda_module]
pub mod kernels {
    use super::*;

    // =========================================================================
    // 1a. QSA Q/K/V merged tile projection & output-slot routing (`W <= 8`)
    //     Models `fused_st_qsa_q.rs::qsa_s7c_f4_ver_tc_core` (`s7c_f4_resolve_tile`,
    //     `832` 16-row tiles = `2` `kvh` halves x (`384` Q + `16` K + `16` V))
    //     with 8-warp `SH_RED[1024]` K-slice reduction (`K = 2560 = 80 x 32`).
    // =========================================================================
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            n_rows >= 1,
            n_rows <= 8,
            x.len() >= 20480,
            w_q.len() >= 31457280,
            s_q.len() >= 983040,
            w_k.len() >= 1310720,
            s_k.len() >= 40960,
            w_v.len() >= 1310720,
            s_v.len() >= 40960,
            out_q.len() >= 131072,
            out_k.len() >= 4096,
            out_v.len() >= 4096,
        ),
    )]
    #[verify(
        no_oob_idx(x, w_q, s_q, w_k, s_k, w_v, s_v, out_q, out_k, out_v, SH_RED, SH_TILE),
        disjoint_writes(out_q, out_k, out_v),
        no_data_race(SH_RED, SH_TILE),
        uniform_barriers
    )]
    pub fn qsa_qkv_merged_tile_proj(
        x: &[f32],
        w_q: &[u8],
        s_q: &[u8],
        w_k: &[u8],
        s_k: &[u8],
        w_v: &[u8],
        s_v: &[u8],
        n_rows: u32,
        out_q: &mut [f32],
        out_k: &mut [f32],
        out_v: &mut [f32],
    ) {
        /// 8-warp x 8-token x 16-row reduction staging (`4,096 B`, exact `qsa_s7c_f4_ver_tc_core` tile).
        static mut SH_RED: SharedArray<f32, 1024> = SharedArray::UNINIT;
        /// CTA-uniform resolved tile descriptor `[row_base, kind (0=Q,1=K,2=V)]` (`8 B`).
        static mut SH_TILE: SharedArray<u32, 2> = SharedArray::UNINIT;

        let _ = lc;
        let bx = thread::blockIdx_x() as usize;
        let nr = n_rows as usize;
        let tid = thread::threadIdx_x() as usize;
        let wy = tid >> 5; // 0..8 (K-slice warp, 10 MXFP8 groups = 320 cols/warp)
        let tok_half = (tid >> 4) & 1; // 0..2 (4 verify tokens per half-warp)
        let r_loc = tid & 15; // 0..16 (row inside 16-row tile)

        if tid == 0 {
            let kvh = bx / QSA_HALF_TILES;
            let lt = bx % QSA_HALF_TILES;
            let is_q = (lt < QSA_Q_HALF_TILES) as usize;
            let is_k = ((lt >= QSA_Q_HALF_TILES) as usize)
                & ((lt < QSA_Q_HALF_TILES + QSA_KV_HALF_TILES) as usize);
            let is_v = (lt >= QSA_Q_HALF_TILES + QSA_KV_HALF_TILES) as usize;
            let r_q = (kvh * QSA_Q_HALF_TILES + lt) * 16;
            let r_k = (kvh * QSA_KV_HALF_TILES + lt.wrapping_sub(QSA_Q_HALF_TILES)) * 16;
            let r_v = (kvh * QSA_KV_HALF_TILES
                + lt.wrapping_sub(QSA_Q_HALF_TILES + QSA_KV_HALF_TILES))
                * 16;
            SH_TILE[0] = (is_q * r_q + is_k * r_k + is_v * r_v) as u32;
            SH_TILE[1] = (is_k + 2 * is_v) as u32;
        }
        thread::sync_threads();

        let row_base = SH_TILE[0] as usize;
        let kind = SH_TILE[1];
        let row = row_base + r_loc;

        // Phase 0: Unconditional depth-2 K-slice loop (`dt in 0..4`, `k_loc in 0..320`, `SH_RED[dt * 256 + tid]`).
        let mut dt = 0usize;
        while dt < 4 {
            let tok = tok_half * 4 + dt;
            let mut acc = 0.0f32;
            let mut k_loc = 0usize;
            while k_loc < 320 {
                if bx < QSA_TOTAL_TILES {
                    let g = wy * 10 + (k_loc >> 5);
                    let k = wy * 320 + k_loc;
                    let s_idx = row * QSA_K_GROUPS + g;
                    let w_idx = row * QSA_K_DIM + k;
                    let (sb, wb) = if kind == 0 {
                        if s_idx < s_q.len() && w_idx < w_q.len() {
                            (s_q[s_idx], w_q[w_idx])
                        } else {
                            (127u8, 0u8)
                        }
                    } else if kind == 1 {
                        if s_idx < s_k.len() && w_idx < w_k.len() {
                            (s_k[s_idx], w_k[w_idx])
                        } else {
                            (127u8, 0u8)
                        }
                    } else if s_idx < s_v.len() && w_idx < w_v.len() {
                        (s_v[s_idx], w_v[w_idx])
                    } else {
                        (127u8, 0u8)
                    };
                    let x_idx = tok * QSA_K_DIM + k;
                    let xv = if x_idx < x.len() { x[x_idx] } else { 0.0f32 };
                    acc += e4m3_to_f32!(wb) * e8m0_to_f32!(sb) * xv;
                }
                k_loc += 1;
            }
            SH_RED[dt * 256 + tid] = acc;
            dt += 1;
        }

        thread::sync_threads();

        // Phase 1: 128 threads reduce the 8 warp partials per `(tok, rl)` and route to Q/K/V.
        // Zero unsigned subtractions + power-of-2 strides (`QSA_M_Q_PAD = 16384`, `QSA_M_KV = 512`, `16`).
        if tid < 128 {
            let tok = tid >> 4; // 0..8
            let rl = tid & 15; // 0..16
            let r_dt = tok & 3; // 0..4
            let r_half = tok >> 2; // 0..2
            let mut sum = 0.0f32;
            let mut w = 0usize;
            while w < 8 {
                let r_idx = r_dt * 256 + w * 32 + r_half * 16 + rl;
                if r_idx < 1024 {
                    sum += SH_RED[r_idx];
                }
                w += 1;
            }
            if tok < nr {
                if bx < 384 {
                    let o_idx = tok * QSA_M_Q_PAD + bx * 16 + rl;
                    if o_idx < out_q.len() {
                        out_q[o_idx] = sum;
                    }
                }
                if bx >= 384 && bx < 400 {
                    let o_idx = tok * QSA_M_KV + (bx & 15) * 16 + rl;
                    if o_idx < out_k.len() {
                        out_k[o_idx] = sum;
                    }
                }
                if bx >= 400 && bx < 416 {
                    let o_idx = tok * QSA_M_KV + (bx & 15) * 16 + rl;
                    if o_idx < out_v.len() {
                        out_v[o_idx] = sum;
                    }
                }
                if bx >= 416 && bx < 800 {
                    let o_idx = tok * QSA_M_Q_PAD + bx * 16 + rl;
                    if o_idx < out_q.len() {
                        out_q[o_idx] = sum;
                    }
                }
                if bx >= 800 && bx < 816 {
                    let o_idx = tok * QSA_M_KV + 256 + (bx & 15) * 16 + rl;
                    if o_idx < out_k.len() {
                        out_k[o_idx] = sum;
                    }
                }
                if bx >= 816 && bx < QSA_TOTAL_TILES {
                    let o_idx = tok * QSA_M_KV + 256 + (bx & 15) * 16 + rl;
                    if o_idx < out_v.len() {
                        out_v[o_idx] = sum;
                    }
                }
            }
        }
    }

    // =========================================================================
    // 1b. QSA Q/Gate 24x512 output-slot de-interleave (`writes_all_elems`, 1D)
    //     Maps `[W, 24, 512]` (`[Q_h(256), Gate_h(256)]`) -> `[W, 2, 24, 256]`.
    // =========================================================================
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (qfull.len() >= out_split.len()),
    )]
    #[verify(
        no_oob_idx(qfull, out_split),
        disjoint_writes(out_split),
        writes_all_elems(out_split)
    )]
    #[kernel]
    pub fn qsa_qkv_slot_deinterleave_1d(qfull: &[f32], out_split: &mut [f32]) {
        let idx = thread::index_1d().get();
        if idx < out_split.len() {
            let tok = idx / QSA_M_Q;
            let rem = idx % QSA_M_Q;
            let half_sel = rem / 6144; // 0 = Q query, 1 = sigmoid gate
            let sub = rem % 6144;
            let head = sub / QSA_HEAD_DIM; // 0..24
            let d = sub % QSA_HEAD_DIM; // 0..256
            let src_idx = tok * QSA_M_Q + head * QSA_Q_FULL_DIM + half_sel * QSA_HEAD_DIM + d;
            out_split[idx] = if src_idx < qfull.len() {
                qfull[src_idx]
            } else {
                0.0f32
            };
        }
    }

    // =========================================================================
    // 1c. QSA `W <= 8` cooperative E4M3 + UE8M0 activation staging (`21,120 B`)
    //     Exact `[kc: 5][j: 8][band: 2][sl: 16][t_in: 4]` word layout and
    //     `[kc: 5][sl: 16][tok: 8]` scale layout of `stage_qsa_x_e4m3_n8`.
    // =========================================================================
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            n_rows >= 1,
            n_rows <= 8,
            x.len() >= 20480,
            out_xe.len() >= 5120,
            out_xs.len() >= 640,
        ),
    )]
    #[verify(
        no_oob_idx(x, out_xe, out_xs, SH_XE, SH_XS, SH_LUT),
        disjoint_writes(out_xe, out_xs),
        no_data_race(SH_XE, SH_XS, SH_LUT),
        uniform_barriers
    )]
    pub fn qsa_x_e4m3_stage_n8(
        x: &[f32],
        n_rows: u32,
        out_xe: &mut [u32],
        out_xs: &mut [u8],
    ) {
        /// 4-token-packed swizzled E4M3 activations: `5 * 8 * 2 * 16 * 4 = 5,120 u32` (`20,480 B`).
        static mut SH_XE: SharedArray<u32, 5120> = SharedArray::UNINIT;
        /// Per-group UE8M0 scales: `5 * 16 * 8 = 640 u8` (`640 B`).
        static mut SH_XS: SharedArray<u8, 640> = SharedArray::UNINIT;
        /// Per-thread intra-1024-word readback swizzle offset (`1,024 B`, total `22,144 B <= 24,576 B`).
        static mut SH_LUT: SharedArray<u32, 256> = SharedArray::UNINIT;

        let _ = lc;
        let bx = thread::blockIdx_x() as usize;
        let nr = n_rows as usize;
        let tid = thread::threadIdx_x() as usize;
        // 1 warp per verify token (`tok = tid >> 5` in `0..8`), 80 MXFP8 groups (`5 x 16`).
        let tok = tid >> 5; // 0..8
        let lane = tid & 31; // 0..32

        let lut_sl = (tid >> 2) & 15;
        let lut_tok = ((tid >> 6) & 1) * 4 + (tid & 3);
        let lut_jlo = tid >> 7;
        SH_LUT[tid] = (lut_sl * 64 + lut_tok * 8 + lut_jlo) as u32;

        // Phase 0: All 8 warps iterate `g in 0..80` -> exact 640 `(tok, g)` pairs.
        // 2-variable linear bijection `SH_XE[g * 64 + (tid >> 2)]` & `SH_XS[g * 8 + tok]`.
        let mut g = 0usize;
        while g < QSA_K_GROUPS {
            let x_idx = tok * QSA_K_DIM + g * 32 + lane;
            let (w4, sb) = if bx < 1 && tok < nr {
                let v = if x_idx < x.len() { x[x_idx] } else { 0.0f32 };
                let av = f32_abs_finite!(v);
                let mut amax = f32_max_nonneg!(av, warp::shuffle_xor_f32(av, 16));
                amax = f32_max_nonneg!(amax, warp::shuffle_xor_f32(amax, 8));
                amax = f32_max_nonneg!(amax, warp::shuffle_xor_f32(amax, 4));
                amax = f32_max_nonneg!(amax, warp::shuffle_xor_f32(amax, 2));
                amax = f32_max_nonneg!(amax, warp::shuffle_xor_f32(amax, 1));
                let scale_b = ue8m0_for_e4m3!(amax);
                let qsc = ue8m0_inv!(scale_b);
                let q0 = enc_e4m3_signed!(v, qsc) as u32;
                let q1 = warp::shuffle_xor(q0, 1);
                let q2 = warp::shuffle_xor(q0, 2);
                let q3 = warp::shuffle_xor(q1, 2);
                let packed = (q0 & 0xFF)
                    | ((q1 & 0xFF) << 8)
                    | ((q2 & 0xFF) << 16)
                    | ((q3 & 0xFF) << 24);
                (packed, scale_b)
            } else {
                (0u32, 127u8)
            };

            if (lane & 3) == 0 {
                SH_XE[g * 64 + (tid >> 2)] = w4;
            }
            if lane == 0 {
                SH_XS[g * QSA_VERIFY_W + tok] = sb;
            }
            g += 1;
        }

        thread::sync_threads();

        // Phase 1: Cooperative readback publishing exact production swizzled layout
        // `[kc:5][j:8][band:2][sl:16][t_in:4]` (`5,120 u32`) & `[g:80][tok:8]` (`640 u8`).
        if bx < 1 {
            let lut_off = SH_LUT[tid] as usize;
            let mut wi = 0usize;
            while wi < 20 {
                let idx = wi * 256 + tid;
                let src = (wi >> 2) * 1024 + lut_off + (wi & 3) * 2;
                if src < QSA_SH_XE_WORDS && idx < out_xe.len() {
                    out_xe[idx] = SH_XE[src];
                }
                wi += 1;
            }
            let mut si = 0usize;
            while si < 3 {
                let idx = si * 256 + tid;
                if idx < QSA_SH_XS_BYTES && idx < out_xs.len() {
                    out_xs[idx] = SH_XS[idx];
                }
                si += 1;
            }
        }
    }

    // =========================================================================
    // 2. NeoX RoPE + QK RMSNorm + H256 + Bank-Conflict-Free Swizzled `QSM_SWZ`
    //    Models `fused_st_qsa_prep.rs::q_prep_rot_d` & `q_prep_to_qsm_warp`
    //    across `24` Q heads x `W <= 8` verify rows (`HEAD_DIM = 256`, `N_ROT = 64`).
    // =========================================================================
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            n_rows >= 1,
            n_rows <= 8,
            qfull.len() >= 98304,
            q_norm.len() >= 256,
            rope_cos.len() >= 256,
            rope_sin.len() >= 256,
            out_q.len() >= 49152,
            out_q_swz.len() >= 49152,
        ),
    )]
    #[verify(
        no_oob_idx(qfull, q_norm, rope_cos, rope_sin, out_q, out_q_swz, RED, STAGE, QSM_SWZ),
        disjoint_writes(out_q, out_q_swz),
        no_data_race(RED, STAGE, QSM_SWZ),
        uniform_barriers
    )]
    pub fn qsa_qk_rmsnorm_neox_rope_swizzle(
        qfull: &[f32],
        q_norm: &[f32],
        rope_cos: &[f32],
        rope_sin: &[f32],
        n_rows: u32,
        out_q: &mut [f32],
        out_q_swz: &mut [f32],
    ) {
        /// 8-warp partial RMS sum-of-squares staging (`32 B`).
        static mut RED: SharedArray<f32, 8> = SharedArray::UNINIT;
        /// 256-dim normalized + NeoX split-half RoPE staging row (`1,024 B`).
        static mut STAGE: SharedArray<f32, 256> = SharedArray::UNINIT;
        /// Bank-conflict-free XOR-swizzled H256 tile `q_r * 32 + ((r ^ q_r) << 2) + q_lo` (`1,024 B`).
        static mut QSM_SWZ: SharedArray<f32, 256> = SharedArray::UNINIT;

        let _ = lc;
        let bx = thread::blockIdx_x() as usize;
        let nr = n_rows as usize;
        let tid = thread::threadIdx_x() as usize;
        let tid_u = thread::threadIdx_x();
        let lane = tid & 31;
        let warp_id = tid >> 5;

        // Phase 0: Load `qfull[tok, head, 0..256]` (`tok * 12288 + head * 512 == bx * 512` exact!)
        // & `q_norm[0..256]`, warp-reduce sum of squares. Zero `/ 24` in `qfull` indexing.
        let q_idx = bx * QSA_Q_FULL_DIM + tid;
        let x = if bx < nr * QSA_Q_HEADS && q_idx < qfull.len() {
            qfull[q_idx]
        } else {
            0.0f32
        };
        let qnv = if tid < q_norm.len() { q_norm[tid] } else { 0.0f32 };
        let warp_ss = warp::reduce_sum_f32(x * x);
        if lane == 0 {
            RED[warp_id] = warp_ss;
        }
        thread::sync_threads();

        // Phase 1: Sum 8 warp partials and write RMSNorm output into `STAGE[0..256]`.
        let mut tot = 0.0f32;
        let mut w = 0usize;
        while w < 8 {
            tot += RED[w];
            w += 1;
        }
        let sc = f32_rsqrt_exact!(tot / 256.0f32 + 1e-6f32);
        STAGE[tid] = x * sc * (qnv + 1.0f32);
        thread::sync_threads();

        // Phase 2: In-place NeoX split-half RoPE on pairs `(i, i + 32)` for `i in 0..32`.
        if tid < QSA_ROPE_PAIRS {
            let tok = bx / QSA_Q_HEADS;
            let r_idx = tok * QSA_ROPE_PAIRS + tid;
            let (c2, s2) = if bx < nr * QSA_Q_HEADS && r_idx < rope_cos.len() && r_idx < rope_sin.len() {
                (rope_cos[r_idx], rope_sin[r_idx])
            } else {
                (1.0f32, 0.0f32)
            };
            let u = STAGE[tid];
            let v = STAGE[tid + 32];
            STAGE[tid] = u * c2 - v * s2;
            STAGE[tid + 32] = v * c2 + u * s2;
        }
        thread::sync_threads();

        // Phase 3: Cooperative 256-thread Normalized Sylvester H256 (5 in-warp stages ->
        // 3 cross-warp stages via `STAGE[tid ^ 32/64/128]`, every store at `STAGE[tid]`).
        let mut hv = STAGE[tid];
        thread::sync_threads();
        hv = hadamard_warp_step!(hv, tid_u, 1u32);
        hv = hadamard_warp_step!(hv, tid_u, 2u32);
        hv = hadamard_warp_step!(hv, tid_u, 4u32);
        hv = hadamard_warp_step!(hv, tid_u, 8u32);
        hv = hadamard_warp_step!(hv, tid_u, 16u32);
        STAGE[tid] = hv;
        thread::sync_threads();

        let p5 = STAGE[tid ^ 32];
        thread::sync_threads();
        let s5 = 1.0f32 - 2.0f32 * (((tid & 32) != 0) as u32 as f32);
        let hv5 = p5 + s5 * hv;
        STAGE[tid] = hv5;
        thread::sync_threads();

        let p6 = STAGE[tid ^ 64];
        thread::sync_threads();
        let s6 = 1.0f32 - 2.0f32 * (((tid & 64) != 0) as u32 as f32);
        let hv6 = p6 + s6 * hv5;
        STAGE[tid] = hv6;
        thread::sync_threads();

        let p7 = STAGE[tid ^ 128];
        thread::sync_threads();
        let s7 = 1.0f32 - 2.0f32 * (((tid & 128) != 0) as u32 as f32);
        STAGE[tid] = (p7 + s7 * hv6) * 0.0625f32;
        thread::sync_threads();

        // Exact inverse-swizzled 256-thread store `QSM_SWZ[tid]` (`fused_st_qsa_prep.rs:757`).
        let q_r_w = tid >> 5; // 0..8
        let swz_w = (tid >> 2) & 7; // 0..8
        let q_lo_w = tid & 3; // 0..4
        let src_stage = ((swz_w ^ q_r_w) & 7) * 32 + q_lo_w * 8 + q_r_w;
        QSM_SWZ[tid] = if src_stage < 256 { STAGE[src_stage] } else { 0.0f32 };
        thread::sync_threads();

        // Phase 4: All 256 threads publish physical swizzled tile AND logical unswizzled Q row.
        if bx < nr * QSA_Q_HEADS {
            let o_idx = bx * QSA_HEAD_DIM + tid;
            if o_idx < out_q_swz.len() {
                out_q_swz[o_idx] = QSM_SWZ[tid];
            }
            let q_r = tid & 7;
            let q_hi = (tid >> 5) & 7; // r in 0..8
            let q_lo = (tid >> 3) & 3; // lane >> 3 in 0..4
            let swz_idx = q_r * 32 + ((q_hi ^ q_r) & 7) * 4 + q_lo;
            if swz_idx < 256 && o_idx < out_q.len() {
                out_q[o_idx] = QSM_SWZ[swz_idx];
            }
        }
    }

    // =========================================================================
    // 3a. K8 Quantize & Paged-KV Slot Packing (`k_stage_pack_warp` / `kv_phys_pos`)
    //     Normalized Sylvester H256 + FP8 E4M3 + UE8M0/128 scale staging (`SH_KCODE`,
    //     `SH_KSCALE`) + paged-KV slot writes (`kc`, `ks`) with whole-CTA barriers.
    // =========================================================================
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            max_pages >= 1,
            pool_pages >= 1,
            pool_pages <= 4096,
            si <= 1024,
            kstage.len() >= 512,
            cta_kcode.len() >= 128,
            cta_kscale.len() >= 4,
        ),
    )]
    #[verify(
        no_oob_idx(kstage, pagetbl, kc, ks, cta_kcode, cta_kscale, ROT, SH_KCODE, SH_KSCALE, SH_PPAGE),
        disjoint_writes(kc, ks, cta_kcode, cta_kscale),
        no_data_race(ROT, SH_KCODE, SH_KSCALE, SH_PPAGE),
        uniform_barriers
    )]
    pub fn qsa_k8_quant_paged_pack(
        kstage: &[f32],
        pagetbl: &[u32],
        si: u32,
        logical_pos: u32,
        max_pages: u32,
        pool_pages: u32,
        kc: &mut [u8],
        ks: &mut [u8],
        cta_kcode: &mut [u32],
        cta_kscale: &mut [u32],
    ) {
        /// H256 scratchpad (`1,024 B`, every store at `ROT[tid]`).
        static mut ROT: SharedArray<f32, 256> = SharedArray::UNINIT;
        /// CTA-local K FP8 E4M3 codes (`256 B`, exact `64 u32` packed words).
        static mut SH_KCODE: SharedArray<u8, 256> = SharedArray::UNINIT;
        /// CTA-local K UE8M0 scales (`2 u32`, 1 per 128 dims).
        static mut SH_KSCALE: SharedArray<u32, 2> = SharedArray::UNINIT;
        /// CTA-uniform resolved physical page (`4 B`).
        static mut SH_PPAGE: SharedArray<u32, 1> = SharedArray::UNINIT;

        let _ = lc;
        let h = thread::blockIdx_x() as usize; // 0..2 KV heads
        let lpage = (logical_pos >> 9) as usize;
        let off = (logical_pos & 511) as usize;
        let max_p = max_pages as usize;
        let pool_p = pool_pages as usize;
        let si_u = si as usize;
        let tid = thread::threadIdx_x() as usize;
        let tid_u = thread::threadIdx_x();

        // Thread 0 resolves physical page into `SH_PPAGE[0]` with zero `u32` phi merge.
        if tid == 0 {
            SH_PPAGE[0] = u32::MAX;
            let pt_idx = si_u * max_p + lpage;
            if h < QSA_KV_HEADS && lpage < max_p && pt_idx < pagetbl.len() {
                SH_PPAGE[0] = pagetbl[pt_idx];
            }
        }

        // ---- Phase 0: 256-thread Normalized Sylvester H256 -> ROT[0..256] ----
        let k_src = h * QSA_HEAD_DIM + tid;
        let mut kv = if h < QSA_KV_HEADS && k_src < kstage.len() {
            kstage[k_src]
        } else {
            0.0f32
        };
        kv = hadamard_warp_step!(kv, tid_u, 1u32);
        kv = hadamard_warp_step!(kv, tid_u, 2u32);
        kv = hadamard_warp_step!(kv, tid_u, 4u32);
        kv = hadamard_warp_step!(kv, tid_u, 8u32);
        kv = hadamard_warp_step!(kv, tid_u, 16u32);
        ROT[tid] = kv;
        thread::sync_threads();

        let ppage = SH_PPAGE[0] as usize;
        let p5 = ROT[tid ^ 32];
        thread::sync_threads();
        let s5 = 1.0f32 - 2.0f32 * (((tid & 32) != 0) as u32 as f32);
        let kv5 = p5 + s5 * kv;
        ROT[tid] = kv5;
        thread::sync_threads();

        let p6 = ROT[tid ^ 64];
        thread::sync_threads();
        let s6 = 1.0f32 - 2.0f32 * (((tid & 64) != 0) as u32 as f32);
        let kv6 = p6 + s6 * kv5;
        ROT[tid] = kv6;
        thread::sync_threads();

        let p7 = ROT[tid ^ 128];
        thread::sync_threads();
        let s7 = 1.0f32 - 2.0f32 * (((tid & 128) != 0) as u32 as f32);
        ROT[tid] = (p7 + s7 * kv6) * 0.0625f32;
        thread::sync_threads();

        // ---- Phase 1: FP8 E4M3 + UE8M0/128 -> SH_KCODE/SH_KSCALE + paged kc/ks ----
        if tid < 32 {
            let mut local = 0.0f32;
            let mut j = 0usize;
            while j < 8 {
                let rv = ROT[tid * 8 + j];
                local = f32_max_nonneg!(local, f32_abs_finite!(rv));
                j += 1;
            }
            let mut mx = f32_max_nonneg!(local, warp::shuffle_xor_f32(local, 1));
            mx = f32_max_nonneg!(mx, warp::shuffle_xor_f32(mx, 2));
            mx = f32_max_nonneg!(mx, warp::shuffle_xor_f32(mx, 4));
            mx = f32_max_nonneg!(mx, warp::shuffle_xor_f32(mx, 8));

            let scale_code = ue8m0_for_e4m3!(mx);
            let inv = ue8m0_inv!(scale_code);

            let mut k_i = 0usize;
            while k_i < 8 {
                let rv = ROT[tid * 8 + k_i];
                let c = enc_e4m3_signed!(rv, inv);
                SH_KCODE[tid * 8 + k_i] = c;
                if h < QSA_KV_HEADS && ppage < pool_p {
                    let wp = ppage * KV_PAGE_SIZE + off;
                    let k_idx = wp * K_BYTES_PER_POS + h * QSA_HEAD_DIM + tid * 8 + k_i;
                    if k_idx < kc.len() {
                        kc[k_idx] = c;
                    }
                }
                k_i += 1;
            }
            if (tid & 15) == 0 {
                SH_KSCALE[tid >> 4] = scale_code as u32;
                if h < QSA_KV_HEADS && ppage < pool_p {
                    let wp = ppage * KV_PAGE_SIZE + off;
                    let ks_idx = wp * K_SCALE_PER_POS + h * 2 + (tid >> 4);
                    if ks_idx < ks.len() {
                        ks[ks_idx] = scale_code;
                    }
                }
            }
        }
        thread::sync_threads();

        // ---- Phase 2: CTA-wide consumer readback of packed K8 SMEM (`p == raw_pos` path) ----
        if h < QSA_KV_HEADS {
            if tid < 64 && h * 64 + tid < cta_kcode.len() {
                let b0 = SH_KCODE[tid * 4] as u32;
                let b1 = SH_KCODE[tid * 4 + 1] as u32;
                let b2 = SH_KCODE[tid * 4 + 2] as u32;
                let b3 = SH_KCODE[tid * 4 + 3] as u32;
                cta_kcode[h * 64 + tid] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            if tid < 2 && h * 2 + tid < cta_kscale.len() {
                cta_kscale[h * 2 + tid] = SH_KSCALE[tid];
            }
        }
    }

    // =========================================================================
    // 3b. V4 Quantize & Paged-KV Slot Packing (`v_pack_warp` / `kv_phys_pos`)
    //     Normalized Sylvester H256 + NVFP4 E2M1 + E4M3 G16 scale staging (`SH_VCODE`,
    //     `SH_VSCALE`) + paged-KV slot writes (`vc`, `vs`) with whole-CTA barriers.
    // =========================================================================
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            max_pages >= 1,
            pool_pages >= 1,
            pool_pages <= 4096,
            si <= 1024,
            vstage.len() >= 512,
            cta_vcode.len() >= 64,
            cta_vscale.len() >= 32,
        ),
    )]
    #[verify(
        no_oob_idx(vstage, pagetbl, vc, vs, cta_vcode, cta_vscale, ROT, SH_VCODE, SH_VSCALE, SH_PPAGE),
        disjoint_writes(vc, vs, cta_vcode, cta_vscale),
        no_data_race(ROT, SH_VCODE, SH_VSCALE, SH_PPAGE),
        uniform_barriers
    )]
    pub fn qsa_v4_quant_paged_pack(
        vstage: &[f32],
        pagetbl: &[u32],
        si: u32,
        logical_pos: u32,
        max_pages: u32,
        pool_pages: u32,
        vc: &mut [u8],
        vs: &mut [u8],
        cta_vcode: &mut [u32],
        cta_vscale: &mut [u32],
    ) {
        /// H256 scratchpad (`1,024 B`, every store at `ROT[tid]`).
        static mut ROT: SharedArray<f32, 256> = SharedArray::UNINIT;
        /// CTA-local packed V NVFP4 nibbles (`128 B`, exact `32 u32` packed words).
        static mut SH_VCODE: SharedArray<u8, 128> = SharedArray::UNINIT;
        /// CTA-local V E4M3 G16 scales (`16 u32`, 1 per 16 dims).
        static mut SH_VSCALE: SharedArray<u32, 16> = SharedArray::UNINIT;
        /// CTA-uniform resolved physical page (`4 B`).
        static mut SH_PPAGE: SharedArray<u32, 1> = SharedArray::UNINIT;

        let _ = lc;
        let h = thread::blockIdx_x() as usize; // 0..2 KV heads
        let lpage = (logical_pos >> 9) as usize;
        let off = (logical_pos & 511) as usize;
        let max_p = max_pages as usize;
        let pool_p = pool_pages as usize;
        let si_u = si as usize;
        let tid = thread::threadIdx_x() as usize;
        let tid_u = thread::threadIdx_x();

        if tid == 0 {
            SH_PPAGE[0] = u32::MAX;
            let pt_idx = si_u * max_p + lpage;
            if h < QSA_KV_HEADS && lpage < max_p && pt_idx < pagetbl.len() {
                SH_PPAGE[0] = pagetbl[pt_idx];
            }
        }

        // ---- Phase 0: 256-thread Normalized Sylvester H256 -> ROT[0..256] ----
        let v_src = h * QSA_HEAD_DIM + tid;
        let mut vv = if h < QSA_KV_HEADS && v_src < vstage.len() {
            vstage[v_src]
        } else {
            0.0f32
        };
        vv = hadamard_warp_step!(vv, tid_u, 1u32);
        vv = hadamard_warp_step!(vv, tid_u, 2u32);
        vv = hadamard_warp_step!(vv, tid_u, 4u32);
        vv = hadamard_warp_step!(vv, tid_u, 8u32);
        vv = hadamard_warp_step!(vv, tid_u, 16u32);
        ROT[tid] = vv;
        thread::sync_threads();

        let ppage = SH_PPAGE[0] as usize;
        let p5 = ROT[tid ^ 32];
        thread::sync_threads();
        let s5 = 1.0f32 - 2.0f32 * (((tid & 32) != 0) as u32 as f32);
        let vv5 = p5 + s5 * vv;
        ROT[tid] = vv5;
        thread::sync_threads();

        let p6 = ROT[tid ^ 64];
        thread::sync_threads();
        let s6 = 1.0f32 - 2.0f32 * (((tid & 64) != 0) as u32 as f32);
        let vv6 = p6 + s6 * vv5;
        ROT[tid] = vv6;
        thread::sync_threads();

        let p7 = ROT[tid ^ 128];
        thread::sync_threads();
        let s7 = 1.0f32 - 2.0f32 * (((tid & 128) != 0) as u32 as f32);
        ROT[tid] = (p7 + s7 * vv6) * 0.0625f32;
        thread::sync_threads();

        // ---- Phase 1: NVFP4 E2M1 + E4M3 G16 -> SH_VCODE/SH_VSCALE + paged vc/vs ----
        if tid < 32 {
            let mut local = 0.0f32;
            let mut j = 0usize;
            while j < 8 {
                let rv = ROT[tid * 8 + j];
                local = f32_max_nonneg!(local, f32_abs_finite!(rv));
                j += 1;
            }
            let mx = f32_max_nonneg!(local, warp::shuffle_xor_f32(local, 1));
            let is_z = 0u32.wrapping_sub((mx == 0.0f32) as u32);
            let sd_bits = (0.5f32.to_bits() & is_z) | ((mx / 6.0f32).to_bits() & !is_z);
            let sb = enc_e4m3_mag!(f32::from_bits(sd_bits));
            let sf = e4m3_to_f32!(sb);

            let g = tid >> 1; // 0..16
            let mut vj = 0usize;
            while vj < 4 {
                let d0 = tid * 8 + vj * 2;
                let r0 = ROT[d0];
                let r1 = ROT[d0 + 1];
                let byte = q_e2m1!(r0 / sf) | (q_e2m1!(r1 / sf) << 4);
                SH_VCODE[tid * 4 + vj] = byte;
                if h < QSA_KV_HEADS && ppage < pool_p {
                    let wp = ppage * KV_PAGE_SIZE + off;
                    let v_idx = wp * V_BYTES_PER_POS + h * 128 + g * 8 + (tid & 1) * 4 + vj;
                    if v_idx < vc.len() {
                        vc[v_idx] = byte;
                    }
                }
                vj += 1;
            }
            if (tid & 1) == 0 {
                SH_VSCALE[g] = sb as u32;
                if h < QSA_KV_HEADS && ppage < pool_p {
                    let wp = ppage * KV_PAGE_SIZE + off;
                    let vs_idx = wp * V_SCALE_PER_POS + h * 16 + g;
                    if vs_idx < vs.len() {
                        vs[vs_idx] = sb;
                    }
                }
            }
        }
        thread::sync_threads();

        // ---- Phase 2: CTA-wide consumer readback of packed V4 SMEM (`p == raw_pos` path) ----
        if h < QSA_KV_HEADS {
            if tid < 32 && h * 32 + tid < cta_vcode.len() {
                let b0 = SH_VCODE[tid * 4] as u32;
                let b1 = SH_VCODE[tid * 4 + 1] as u32;
                let b2 = SH_VCODE[tid * 4 + 2] as u32;
                let b3 = SH_VCODE[tid * 4 + 3] as u32;
                cta_vcode[h * 32 + tid] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            if tid < 16 && h * 16 + tid < cta_vscale.len() {
                cta_vscale[h * 16 + tid] = SH_VSCALE[tid];
            }
        }
    }

    // =========================================================================
    // 4a. `out_proj` 512-dim XOR-Swizzled Verify-8 Activation Staging & Half-CTA Dot
    //     Models `fused_st_out_proj.rs::stage_x_out_proj_verify8_512` &
    //     `out_proj_mxfp8_half_verify8_inner`: `376` CTAs (`2` halves x `188` CTAs,
    //     `13..=14` rows/CTA over `N = 2560`, `K = 6144 = 2 x 6 x 512`).
    // =========================================================================
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            nrows >= 1,
            nrows <= 8,
            x_tile.len() >= 49152,
            w.len() >= 15728640,
            sc.len() >= 491520,
            part_out.len() >= 48128,
        ),
    )]
    #[verify(
        no_oob_idx(x_tile, w, sc, part_out, X_SH, SH_META, SH_ACC, SH_SWZ_OFF, SH_RBASE),
        disjoint_writes(part_out),
        no_data_race(X_SH, SH_META, SH_ACC, SH_SWZ_OFF, SH_RBASE),
        uniform_barriers
    )]
    pub fn out_proj_verify8_512_stage_dot(
        x_tile: &[f32],
        w: &[u8],
        sc: &[u8],
        nrows: u32,
        part_out: &mut [f32],
    ) {
        /// `8` verify tokens x `512` floats (`16,384 B`) with exact XOR swizzle `lo ^ (hi & 7)`.
        static mut X_SH: SharedArray<f32, 4096> = SharedArray::UNINIT;
        /// CTA-uniform metadata stash matching `VER_SH_META_OFF_B` (`16 B`).
        static mut SH_META: SharedArray<u32, 4> = SharedArray::UNINIT;
        /// CTA-local `[8 tokens][16 rows]` running stage accumulator (`512 B`).
        static mut SH_ACC: SharedArray<f32, 128> = SharedArray::UNINIT;
        /// Per-thread inverse-XOR intra-half source offset (`1,024 B`).
        static mut SH_SWZ_OFF: SharedArray<u32, 256> = SharedArray::UNINIT;
        /// Per-thread stage-0 weight/scale row base `r_my * 12 + h_half * 6` (`1,024 B`, total `18,960 B <= 24,576 B`).
        static mut SH_RBASE: SharedArray<u32, 256> = SharedArray::UNINIT;

        let _ = lc;
        let bx = thread::blockIdx_x() as usize;
        let nr = nrows as usize;
        let tid = thread::threadIdx_x() as usize;
        let h_half = bx / OUT_HALF_CTAS; // 0..2 (when bx < 376)
        let lx = bx % OUT_HALF_CTAS; // 0..188

        // Stash exact production `fused_st_out_proj.rs` 188-CTA row slice `(r_s, n_rows)` into `SH_META`.
        let r_s0 = (lx * OUT_N_ROWS) / OUT_HALF_CTAS;
        let r_e0 = ((lx + 1) * OUT_N_ROWS) / OUT_HALF_CTAS;
        if tid == 0 {
            SH_META[0] = r_s0 as u32;
            SH_META[1] = (r_e0 - r_s0) as u32;
            SH_META[2] = h_half as u32;
            SH_META[3] = nr as u32;
        }
        if tid < 128 {
            SH_ACC[tid] = 0.0f32;
        }
        let hi_b = tid >> 5; // 0..8 (`st_hi & 7` for `idx = u * 256 + tid`)
        let swz_l = (tid >> 2) & 7; // 0..8
        let sub_b = tid & 3; // 0..4
        SH_SWZ_OFF[tid] = (hi_b * 32 + ((swz_l ^ hi_b) & 7) * 4 + sub_b) as u32;
        SH_RBASE[tid] = ((r_s0 + (tid >> 4)) * 12 + h_half * 6) as u32;
        thread::sync_threads();

        let n_rows_meta = SH_META[1] as usize;
        let swz_off = SH_SWZ_OFF[tid] as usize;
        let r_base = SH_RBASE[tid] as usize;

        let hw = tid >> 4; // 0..16 (1 output row per half-warp)
        let sl = tid & 15; // 0..16 (32-elem MXFP8 group per lane -> 512 elems/stage)

        // 6 stages x 512 K-cols = 3,072 K-cols per half-CTA (depth-2 loops, 1 access site/array!).
        let mut stage = 0usize;
        while stage < OUT_STAGES_PER_HALF {
            // Phase A: Single-site 256-thread inverse-XOR staging into `X_SH[u * 256 + tid]`.
            let mut u = 0usize;
            while u < 16 {
                let idx = u * 256 + tid;
                let st_tok = u >> 1;
                let x_idx = (st_tok * 12 + h_half * 6 + stage) * OUT_STAGE_K
                    + (u & 1) * 256
                    + swz_off;
                X_SH[idx] = if bx < OUT_TOTAL_CTAS && st_tok < nr && x_idx < x_tile.len() {
                    x_tile[x_idx]
                } else {
                    0.0f32
                };
                u += 1;
            }
            thread::sync_threads();

            // Phase B: Single flattened depth-2 loop `tk in 0..256` (`tok = tk >> 5`, `k_i = tk & 31`).
            let s_idx = (r_base + stage) * 16 + sl;
            let scl_b = if bx < OUT_TOTAL_CTAS && hw < n_rows_meta && s_idx < sc.len() {
                sc[s_idx]
            } else {
                127u8
            };
            let scl = e8m0_to_f32!(scl_b);

            let mut d = 0.0f32;
            let mut tk = 0usize;
            while tk < 256 {
                let tok = tk >> 5;
                let k_i = tk & 31;
                d *= (k_i != 0) as u32 as f32;
                let w_idx = (r_base + stage) * OUT_STAGE_K + sl * 32 + k_i;
                let wb = if bx < OUT_TOTAL_CTAS && hw < n_rows_meta && w_idx < w.len() {
                    w[w_idx]
                } else {
                    0u8
                };
                let swz_k = ((tk >> 2) ^ tid) & 7;
                let x_idx = tok * OUT_STAGE_K + sl * 32 + swz_k * 4 + (tk & 3);
                let xv = if x_idx < 4096 { X_SH[x_idx] } else { 0.0f32 };
                d += e4m3_to_f32!(wb) * xv;
                if k_i == 31 {
                    let p = half_warp_reduce_sum_f32!(scl * d);
                    if sl == 0 {
                        let prev = SH_ACC[tok * 16 + hw];
                        SH_ACC[tok * 16 + hw] = prev + p;
                    }
                }
                tk += 1;
            }
            thread::sync_threads();
            stage += 1;
        }

        // Phase C: Publish CTA-slot half-partials `part_out[bx * 128 + tid]` (exact `2^7` stride!).
        if bx < OUT_TOTAL_CTAS && tid < 128 {
            let p_idx = bx * OUT_CTA_SLOTS + tid;
            if p_idx < part_out.len() {
                part_out[p_idx] = SH_ACC[tid];
            }
        }
    }

    // =========================================================================
    // 4b. `out_proj` 188-CTA Pair Half-Reduction Epilogue (`N = 2560`, `W <= 8`)
    //     Models `fused_st_out_proj.rs:2565-2620` & `2981-3040`: stages half-0 &
    //     half-1 partials into `SH_H0[128]`/`SH_H1[128]`, then performs
    //     exact `v0 + v1` reduction + non-finite clamp + pad-row zeroing.
    // =========================================================================
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            nrows >= 1,
            nrows <= 8,
            part.len() >= 48128,
            out_cta.len() >= 24064,
        ),
    )]
    #[verify(
        no_oob_idx(part, out_cta, SH_H0, SH_H1),
        disjoint_writes(out_cta),
        no_data_race(SH_H0, SH_H1),
        uniform_barriers
    )]
    pub fn out_proj_pair_half_reduce_epilogue(
        part: &[f32],
        nrows: u32,
        out_cta: &mut [f32],
    ) {
        /// Half-0 CTA-local partials `[8 tokens][16 rows]` (`512 B`).
        static mut SH_H0: SharedArray<f32, 128> = SharedArray::UNINIT;
        /// Half-1 CTA-local partials `[8 tokens][16 rows]` (`512 B`).
        static mut SH_H1: SharedArray<f32, 128> = SharedArray::UNINIT;

        let _ = lc;
        let lx = thread::blockIdx_x() as usize;
        let nr = nrows as usize;
        let tid = thread::threadIdx_x() as usize;
        let r_s = (lx * OUT_N_ROWS) / OUT_HALF_CTAS;
        let r_e = ((lx + 1) * OUT_N_ROWS) / OUT_HALF_CTAS;
        let n_rows = r_e - r_s; // 13 or 14 <= 16

        // Phase 0: 128 threads cooperatively stage half-0 and half-1 CTA-slot partials.
        if tid < 128 {
            let p0 = lx * OUT_CTA_SLOTS + tid;
            let p1 = OUT_HALF_CTA_SLOTS + lx * OUT_CTA_SLOTS + tid;
            let v0 = if lx < OUT_HALF_CTAS && p0 < part.len() {
                part[p0]
            } else {
                0.0f32
            };
            let v1 = if lx < OUT_HALF_CTAS && p1 < part.len() {
                part[p1]
            } else {
                0.0f32
            };
            SH_H0[tid] = v0;
            SH_H1[tid] = v1;
        }
        thread::sync_threads();

        // Phase 1: 128-thread coalesced pair-closing epilogue (`8 tokens x 16 row slots`,
        // exact `128 = 2^7` stride, finite clamp, pad rows `nr..8` & inactive slots `n_rows..16` zeroed).
        if lx < OUT_HALF_CTAS && nr >= 1 && nr <= QSA_VERIFY_W && tid < 128 {
            let tok = tid >> 4; // 0..8
            let r_loc = tid & 15; // 0..16
            let sum = SH_H0[tid] + SH_H1[tid];
            let ok = ((tok < nr) as u32)
                & ((r_loc < n_rows) as u32)
                & (f32_is_finite_bits!(sum) as u32);
            let val = f32::from_bits(sum.to_bits() & 0u32.wrapping_sub(ok));
            let o_idx = lx * OUT_CTA_SLOTS + tid;
            if o_idx < out_cta.len() {
                out_cta[o_idx] = val;
            }
        }
    }

    // =========================================================================
    // 5. Wave-6 Tree-2 RoPE Position-Delta Indexing, Causal Ancestor Masking &
    //    Alias-Free Ascending In-Place QSA KV Verify-Slot Relocation
    //    - `pos0 + pos_delta(r)` NeoX RoPE indexing (`r in 0..8`, low 32b nibbles
    //      of `TREE2_CANONICAL_DELTAS = 0x1040_2100_2121_3210`).
    //    - `TREE2_CANONICAL_MASK = 0x83_41_31_11_0F_07_03_01` causal ancestor
    //      bit-test over verify slots `0..8`.
    //    - Zero-temp-buffer ascending in-place QSA KV verify-slot relocation:
    //      `for d = 1..=depth: slot[pos0 + d] <- slot[pos0 + win_row[d]]` when
    //      `win_row[d] >= d` across `QSA_KV_HEADS = 2` x `QSA_HEAD_DIM = 256`
    //      (`512` channels/slot).
    // =========================================================================
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            pos0 <= 1048576,
            depth <= 3,
            kv_in.len() >= 4096,
            rope_cos.len() >= 128,
            rope_sin.len() >= 128,
            verify_scores.len() >= 64,
            win_rows.len() >= 4,
            out_rope.len() >= 4096,
            out_causal_bits.len() >= 64,
            out_masked_scores.len() >= 64,
            kv_slots.len() >= 4096,
        ),
    )]
    #[verify(
        no_oob_idx(
            kv_in,
            rope_cos,
            rope_sin,
            verify_scores,
            win_rows,
            out_rope,
            out_causal_bits,
            out_masked_scores,
            kv_slots,
            SH_DELTA,
            SH_MASK,
            SH_WIN,
            SH_STAGE
        ),
        disjoint_writes(out_rope, out_causal_bits, out_masked_scores, kv_slots),
        no_data_race(SH_DELTA, SH_MASK, SH_WIN, SH_STAGE),
        uniform_barriers
    )]
    pub fn qsa_tree2_rope_mask_kv_reloc(
        kv_in: &[f32],
        rope_cos: &[f32],
        rope_sin: &[f32],
        verify_scores: &[f32],
        win_rows: &[u32],
        pos0: u32,
        depth: u32,
        tree_mask: u64,
        tree_deltas: u64,
        out_rope: &mut [f32],
        out_causal_bits: &mut [u32],
        out_masked_scores: &mut [f32],
        kv_slots: &mut [f32],
    ) {
        /// Per-node Tree-2 position delta `pos_delta(r)` (`0..=3`, `32 B`).
        static mut SH_DELTA: SharedArray<u32, 8> = SharedArray::UNINIT;
        /// Per-node Tree-2 8-bit causal ancestor mask (`byte r` of `tree_mask`, `32 B`).
        static mut SH_MASK: SharedArray<u32, 8> = SharedArray::UNINIT;
        /// Validated winning branch row indices `[win_row[0..=3]]` (`16 B`).
        static mut SH_WIN: SharedArray<u32, 4> = SharedArray::UNINIT;
        /// 256-dim KV head staging row for in-place NeoX split-half RoPE (`1,024 B`).
        static mut SH_STAGE: SharedArray<f32, 256> = SharedArray::UNINIT;

        let _ = lc;
        let bx = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let ch = bx * QSA_HEAD_DIM + tid;
        let pos0_u = pos0 as usize;
        let depth_u = depth as usize;

        // Phase 0: Unpack locked Tree-2 ABI (`tree_deltas` low nibbles, `tree_mask` bytes,
        // and validated `win_rows[0..4]` with `win_row[0] = 0`, `d <= win_row[d] < 8`).
        if tid < TREE2_NODES {
            let delta = ((tree_deltas >> ((tid * 4) & 63)) & 0xF) as u32;
            let mask_byte = ((tree_mask >> ((tid * 8) & 63)) & 0xFF) as u32;
            SH_DELTA[tid] = delta;
            SH_MASK[tid] = mask_byte;
        }
        if tid < 4 {
            let raw_w = if tid < win_rows.len() {
                win_rows[tid]
            } else {
                tid as u32
            };
            let valid_w = if tid == 0 {
                0u32
            } else if raw_w >= (tid as u32) && raw_w < (TREE2_NODES as u32) {
                raw_w
            } else {
                tid as u32
            };
            SH_WIN[tid] = valid_w;
        }
        thread::sync_threads();

        // Phase 1: Tree-2 `pos0 + pos_delta(r)` NeoX split-half RoPE indexing across all 8 nodes.
        let mut r = 0usize;
        while r < TREE2_NODES {
            let in_idx = r * QSA_M_KV + ch;
            SH_STAGE[tid] = if bx < QSA_KV_HEADS && in_idx < kv_in.len() {
                kv_in[in_idx]
            } else {
                0.0f32
            };
            thread::sync_threads();

            if tid < QSA_ROPE_PAIRS {
                let delta = (SH_DELTA[r] & 7) as usize;
                let rope_pos = pos0_u + delta;
                let r_idx = rope_pos * QSA_ROPE_PAIRS + tid;
                let (c2, s2) = if r_idx < rope_cos.len() && r_idx < rope_sin.len() {
                    (rope_cos[r_idx], rope_sin[r_idx])
                } else {
                    (1.0f32, 0.0f32)
                };
                let u = SH_STAGE[tid];
                let v = SH_STAGE[tid + QSA_ROPE_PAIRS];
                SH_STAGE[tid] = u * c2 - v * s2;
                SH_STAGE[tid + QSA_ROPE_PAIRS] = v * c2 + u * s2;
            }
            thread::sync_threads();

            if bx < QSA_KV_HEADS {
                let out_idx = r * QSA_M_KV + ch;
                if out_idx < out_rope.len() {
                    out_rope[out_idx] = SH_STAGE[tid];
                }
            }
            thread::sync_threads();
            r += 1;
        }

        // Phase 2: `TREE2_CANONICAL_MASK` causal ancestor bit-test over verify slots `0..8`.
        if bx == 0 && tid < 64 {
            let q_node = tid >> 3;
            let k_slot = tid & 7;
            let row_mask = SH_MASK[q_node];
            let allowed = (row_mask >> ((k_slot as u32) & 31)) & 1u32;
            if tid < out_causal_bits.len() {
                out_causal_bits[tid] = allowed;
            }
            let raw_s = if tid < verify_scores.len() {
                verify_scores[tid]
            } else {
                0.0f32
            };
            if tid < out_masked_scores.len() {
                out_masked_scores[tid] = if allowed != 0 { raw_s } else { -1.0e30f32 };
            }
        }

        // Phase 3: Zero-temp-buffer ascending in-place QSA KV verify-slot relocation.
        // For `d = 1..=depth`, `win_row[d] >= d` guarantees `slot[pos0 + d] <- slot[pos0 + win_row[d]]`
        // never clobbers an unread source slot `pos0 + win_row[d']` (`d' > d => win_row[d'] >= d' > d`).
        if bx < QSA_KV_HEADS {
            let mut s = 0usize;
            while s < TREE2_MAX_DEPTH {
                let d = s + 1;
                if d <= depth_u {
                    let w_row = SH_WIN[d] as usize;
                    if w_row >= d && w_row < TREE2_NODES {
                        let src_idx = (pos0_u + w_row) * QSA_M_KV + ch;
                        let dst_idx = (pos0_u + d) * QSA_M_KV + ch;
                        if src_idx < kv_slots.len() && dst_idx < kv_slots.len() {
                            kv_slots[dst_idx] = kv_slots[src_idx];
                        }
                    }
                }
                s += 1;
            }
        }
    }
}

//! Track P7 (`moe_router_sh`): Lean-4-verified (`#[launch_contract]` + `#[verify(...)]`, `0 sorryAx`)
//! GPU kernels covering the MoE router, shared-expert Gate+Up/SwiGLU/Down, and compact `1x`
//! NVFP4/MXFP8 activation quantization stages of `aks-inference`:
//!
//! 1. `router_part5_reduce` & `router_part5_reduce_flat`:
//!    5-slice Split-K router partial reduction (`[5][8][512]` -> `[8][512]` logits, matching
//!    `fused_st_moe_router::run_s7c_verify_router_1cta_from_part5` at `DENSE_TC_ROUTER_OFF`).
//!    Proves `no_oob_idx`, `disjoint_writes`, `writes_all_elems`.
//! 2. `router_topk10_group`:
//!    MoE Top-10 warp selection (block-contiguous 16 experts/lane, strict-`>` lowest-index tie-break)
//!    + softmax normalization + 512-expert `SharedArray` histogram & 2-level warp prefix-sum grouping
//!    (`SH_SLOTS[80]`, `SH_CNT[512]`, `SH_WSUM[8]`, `SH_WOFF[8]`, matching
//!    `fused_st_moe_router::run_s7c_verify_router_1cta`).
//!    Proves `no_oob_idx`, `no_data_race`, `uniform_barriers`, `disjoint_writes`.
//! 3. `shgu_swiglu_reduce` & `shdown_mxfp8_640`:
//!    MoE Shared Gate+Up 5-slice SwiGLU reduction (`40` M16 tiles x `640`, matching
//!    `fused_st_moe_gateup::s7c_verify_phase1_track_b_tc`) and MXFP8 shared-expert down projection
//!    (`640 -> 2560`, `SH_X[8 * 640]`, matching `fused_st_moe_shdown::run_s7c_verify_shdown_20`).
//!    Proves `no_oob_idx`, `no_data_race`, `uniform_barriers`, `disjoint_writes`.
//! 4. `quant_a4_tok1x` & `quant_mxfp8_grp32`:
//!    Compact `1x` token-indexed NVFP4 activation quantization (`40` K-groups x `64`, exact E4M3
//!    scales + E2M1 nibbles matching `fused_st_quant_shared::quant_verify_a4_tok1x_tile`) and
//!    `1x` MXFP8 block-32 activation quantization (`80` K-groups x `32`, UE8M0 + E4M3 matching
//!    `fused_st_quant_shared::run_pre`).
//!    Proves `no_oob_idx`, `disjoint_writes`.
//! 5. `moe_eff_live_rows_guarded` (Wave 6):
//!    Formalizes the Window-93 `B_ROW_META_PTR (word 5952) != 0` guard for reading
//!    `B_NUM_ROWS (word 5953)` so stale `b_num_rows` from a prior `BatchDecode` round NEVER
//!    overrides `verify_w <= 8` on solo verify/spec rounds (`no_oob_idx`, `disjoint_writes`).
//! 6. `moe_max_m16_half_tile_partition` (Wave 6):
//!    Models `MAX_M = 8` vs `MAX_M = 16` (`2 x 8`-row register-disjoint half-tiles `[0..8)` and
//!    `[8..m_rows)`) covering `m_rows in 1..=16` over bounded 8-row SMEM staging
//!    (`no_oob_idx`, `disjoint_writes`, `no_data_race`, `uniform_barriers`).

use cuda_device::{
    SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread, verify, warp,
};

pub const TRACK_NAME: &str = "moe_router_sh";

/// Sentinel for inactive experts / unused group-member slots.
pub const NONE: u32 = 0xFFFF_FFFF;
/// Number of routed MoE experts (`512`).
pub const N_EXPERTS: usize = 512;
/// Experts selected per token (`10`).
pub const TOPK: usize = 10;
/// Maximum verify window (`W <= 8`).
pub const VERIFY_W: usize = 8;
/// Wave-6 half-tile row capacity (`MAX_M = 8`).
pub const MAX_M_LO: usize = 8;
/// Wave-6 batched decode / narrow-prefill row capacity (`MAX_M = 16 = 2 x 8`).
pub const MAX_M_BATCH: usize = 16;
/// Frozen fused arg-blob size (`96 * 64 = 6144` u64 words).
pub const BLOB_U64: usize = 6144;
/// Window 93 `B_ROW_META_PTR` (`93 * 64 + 0 = 5952`; `0` outside `BatchDecode`).
pub const B_ROW_META_PTR_WORD: usize = 5952;
/// Window 93 `B_NUM_ROWS` (`93 * 64 + 1 = 5953`; valid ONLY while `B_ROW_META_PTR != 0`).
pub const B_NUM_ROWS_WORD: usize = 5953;
/// `P_MOE_GU + 13` live-row word (`59 * 64 + 13 = 3789`).
pub const Q_LIVE_ROWS_WORD: usize = 3789;
/// `P_MOE_DOWN + 14` verify live-row word (`60 * 64 + 14 = 3854`).
pub const R_LIVE_ROWS_WORD: usize = 3854;
/// Window 94 EVICT adaptive verify width (`94 * 64 + 42 = 6058`).
pub const V_LIVE_ROWS_DEV_WORD: usize = 6058;
/// Window 94 spec mode flags (`94 * 64 + 50 = 6066`).
pub const SPEC_MODE_FLAGS_WORD: usize = 6066;
/// Bit 0 of `SPEC_MODE_FLAGS_WORD`: EVICT adaptive verify width armed.
pub const SPEC_FLAG_EVICT_ADAPTIVE_W: u64 = 1 << 0;
/// Number of Split-K slices for router & shared Gate+Up (`5`).
pub const N_SLICES: usize = 5;
/// Shared-expert intermediate dimension (`640 = 40 * 16`).
pub const SH_M: usize = 640;
/// Shared-expert M16 tiles (`40`).
pub const SH_TILES: usize = 40;
/// Model hidden dimension (`2560`).
pub const HIDDEN: usize = 2560;
/// NVFP4 K-groups per token (`2560 / 64 = 40`).
pub const K_GROUPS_A4: usize = 40;
/// MXFP8 K-groups per token (`2560 / 32 = 80`).
pub const K_GROUPS_A8: usize = 80;

macro_rules! fexp_expr {
    ($x:expr) => {{
        let mut t = ($x) * core::f32::consts::LOG2_E;
        if t < -125.0 {
            t = -125.0;
        }
        if t > 125.0 {
            t = 125.0;
        }
        let tr = t + 0.5;
        let mut n = tr as i32;
        if (n as f32) > tr {
            n -= 1;
        }
        let f = t - n as f32;
        const C1: f32 = 0.693_147_18;
        const C2: f32 = 0.240_226_51;
        const C3: f32 = 0.055_504_109;
        const C4: f32 = 0.009_618_129_1;
        const C5: f32 = 0.001_333_355_8;
        const C6: f32 = 0.000_154_035_3;
        const C7: f32 = 0.000_015_252_734;
        let p =
            1.0 + f * (C1 + f * (C2 + f * (C3 + f * (C4 + f * (C5 + f * (C6 + f * C7))))));
        let scale = f32::from_bits(((n + 127) as u32) << 23);
        p * scale
    }};
}

macro_rules! silu_expr {
    ($x:expr) => {{
        let xv: f32 = $x;
        if xv >= 0.0 {
            xv / (1.0 + fexp_expr!(-xv))
        } else {
            let e = fexp_expr!(xv);
            (xv * e) / (1.0 + e)
        }
    }};
}

macro_rules! e4m3_to_f32_expr {
    ($b:expr) => {{
        let bv: u32 = $b;
        let sign = if (bv & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let e = (bv >> 3) & 0xF;
        let m = (bv & 7) as f32;
        let v = if e == 0 {
            (m / 8.0) * f32::from_bits(121u32 << 23)
        } else {
            (1.0 + m / 8.0) * f32::from_bits((e + 120) << 23)
        };
        sign * v
    }};
}

macro_rules! ue8m0_to_f32_expr {
    ($sb:expr) => {{
        let s: u32 = $sb;
        if s == 0 {
            f32::from_bits(1u32 << 22)
        } else if s == 255 {
            0.0f32
        } else {
            f32::from_bits(s << 23)
        }
    }};
}

macro_rules! enc_e4m3_expr {
    ($v:expr) => {{
        let vv: f32 = $v;
        if vv <= 0.0 {
            0u32
        } else {
            let b = vv.to_bits();
            let mut e = ((b >> 23) & 0xFF) as i32 - 127;
            let mant = (b & 0x7F_FFFF) as f32 / 8_388_608.0;
            let mut m3 = (mant * 8.0 + 0.5) as i32;
            if m3 >= 8 {
                e += 1;
                m3 = 0;
            }
            if e < -6 {
                0u32
            } else if e < -5 {
                let mm = (vv * (1.0 / f32::from_bits(121u32 << 23)) * 8.0 + 0.5) as i32;
                if mm > 7 { 7u32 } else { mm as u32 }
            } else {
                let ee = if e + 7 > 15 { 15 } else { e + 7 };
                let byte = ((ee as u32) << 3) | (m3 as u32 & 7);
                if byte >= 0x7F { 0x7Eu32 } else { byte }
            }
        }
    }};
}

macro_rules! enc_e4m3_signed_expr {
    ($v:expr) => {{
        let vv: f32 = $v;
        let neg = vv < 0.0;
        let a = if neg { -vv } else { vv };
        let mag = enc_e4m3_expr!(a);
        let byte = if neg && mag != 0 { mag | 0x80 } else { mag };
        byte as u8
    }};
}

macro_rules! ue8m0_for_e4m3_expr {
    ($amax:expr) => {{
        let am: f32 = $amax;
        if am <= 0.0 {
            0u8
        } else {
            let scaled = am / 448.0;
            let bits = scaled.to_bits();
            let exp = (bits >> 23) & 0xFF;
            let mant = bits & 0x7F_FFFF;
            let bumped = if mant != 0 && exp < 254 { exp + 1 } else { exp };
            if bumped > 254 { 254u8 } else { bumped as u8 }
        }
    }};
}

macro_rules! ue8m0_inv_expr {
    ($sb:expr) => {{
        let s: u8 = $sb;
        if s == 0 {
            f32::from_bits(254u32 << 23)
        } else if s >= 254 {
            f32::from_bits(1u32 << 23)
        } else {
            f32::from_bits((254u32 - s as u32) << 23)
        }
    }};
}

macro_rules! q_e2m1_fast_expr {
    ($v:expr) => {{
        let vv: f32 = $v;
        let a = if vv < 0.0 { -vv } else { vv };
        let mut bi = 0u32;
        if a > 0.25 {
            bi += 1;
        }
        if a > 0.75 {
            bi += 1;
        }
        if a > 1.25 {
            bi += 1;
        }
        if a > 1.75 {
            bi += 1;
        }
        if a > 2.50 {
            bi += 1;
        }
        if a > 3.50 {
            bi += 1;
        }
        if a > 5.00 {
            bi += 1;
        }
        if vv < 0.0 { bi | 8 } else { bi }
    }};
}

/// Pure-Rust range-reduced `exp(x)` (degree-7 Taylor on `[-0.5, 0.5]`, `|rel err| < 2e-7`)
/// shared verbatim between device kernels and CPU references.
#[inline(always)]
pub fn fexp(x: f32) -> f32 {
    fexp_expr!(x)
}

/// Numerically stable `x * sigmoid(x)` using `fexp`.
#[inline(always)]
pub fn silu(x: f32) -> f32 {
    silu_expr!(x)
}

/// Exact E4M3FN byte -> `f32` (matches `main.rs::e4m3_to_f32` and `cvt.rn.f16x2.e4m3x2`).
#[inline(always)]
pub fn e4m3_to_f32(b: u32) -> f32 {
    e4m3_to_f32_expr!(b)
}

/// Exact UE8M0 scale byte -> `f32` (`2^(sb - 127)`, matching `fused_st_moe_shdown::mxfp8_scale_branchless`).
#[inline(always)]
pub fn ue8m0_to_f32(sb: u32) -> f32 {
    ue8m0_to_f32_expr!(sb)
}

/// Unsigned E4M3 scale encoder matching `fused_st_quant_shared::enc_e4m3` verbatim.
#[inline(always)]
pub fn enc_e4m3(v: f32) -> u32 {
    enc_e4m3_expr!(v)
}

/// Signed E4M3FN encoder (`max = 448.0`) for MXFP8 activation quantization.
#[inline(always)]
pub fn enc_e4m3_signed(v: f32) -> u8 {
    enc_e4m3_signed_expr!(v)
}

/// UE8M0 power-of-two scale exponent for MXFP8 (`amax / 448.0`, rounded up to power of 2).
#[inline(always)]
pub fn ue8m0_for_e4m3(amax: f32) -> u8 {
    ue8m0_for_e4m3_expr!(amax)
}

/// Inverse of `ue8m0_to_f32(sb)` (`2^(127 - sb)`).
#[inline(always)]
pub fn ue8m0_inv(sb: u8) -> f32 {
    ue8m0_inv_expr!(sb)
}

/// Branchless nearest E2M1 nibble quantizer matching `fused_st_quant_shared::q_e2m1_fast` verbatim.
#[inline(always)]
pub fn q_e2m1_fast(v: f32) -> u32 {
    q_e2m1_fast_expr!(v)
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// (1a) MoE 5-slice Split-K router partial reduction (`[5][8][512]` -> `[8][512]` logits)
    /// in exact ascending `((((p0 + p1) + p2) + p3) + p4)` order of
    /// `fused_st_moe_router::run_s7c_verify_router_1cta_from_part5`.
    /// Proves `no_oob_idx(p0..p4, logits)`, `disjoint_writes(logits)`, `writes_all_elems(logits)`.
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            p0.len() >= logits.len(),
            p1.len() >= logits.len(),
            p2.len() >= logits.len(),
            p3.len() >= logits.len(),
            p4.len() >= logits.len(),
        ),
    )]
    #[verify(
        no_oob_idx(p0, p1, p2, p3, p4, logits),
        disjoint_writes(logits),
        writes_all_elems(logits)
    )]
    #[kernel]
    pub fn router_part5_reduce(
        p0: &[f32],
        p1: &[f32],
        p2: &[f32],
        p3: &[f32],
        p4: &[f32],
        logits: &mut [f32],
    ) {
        let i = thread::index_1d().get();
        if i < logits.len() {
            logits[i] = (((p0[i] + p1[i]) + p2[i]) + p3[i]) + p4[i];
        }
    }

    /// (1b) Single-buffer contiguous `[5][8][512]` (`20,480` f32) -> `[8][512]` (`4,096` f32)
    /// Split-K router partial reduction matching `DENSE_TC_ROUTER_OFF` strided by `8 * 512 = 4096`.
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (part.len() >= 20480, logits.len() >= 4096),
    )]
    #[verify(no_oob_idx(part, logits), disjoint_writes(logits))]
    #[kernel]
    pub fn router_part5_reduce_flat(part: &[f32], logits: &mut [f32]) {
        let i = thread::index_1d().get();
        if i < 4096 && i < logits.len() && 20480 <= part.len() {
            let s0 = part[i];
            let s1 = part[i + 4096];
            let s2 = part[i + 8192];
            let s3 = part[i + 12288];
            let s4 = part[i + 16384];
            logits[i] = (((s0 + s1) + s2) + s3) + s4;
        }
    }

    /// (2) MoE Top-10 warp selection + softmax normalization + 512-expert `SharedArray` histogram
    /// + 2-level warp prefix-sum grouping (`SH_SLOTS[80]`, `SH_CNT[512]`, `SH_WSUM[8]`, `SH_WOFF[8]`,
    /// plus per-thread warp-staging `SH_TOP_S[256]`, `SH_TOP_W[256]`, `SH_USED[256]`),
    /// matching `fused_st_moe_router::run_s7c_verify_router_1cta` (single-CTA, `FLASH_NEXT`:
    /// `experts = 512`, `experts_per_tok = 10`, `VERIFY_W <= 8`, SMEM = `5,504 B <= 24,576 B`).
    /// - Phase 0a: All 8 warps load their 16 block-contiguous logits (`16` experts/lane) into
    ///   registers once, run 10 unrolled-inner-scan rounds of warp butterfly argmax (strict `>`,
    ///   lowest-index tie-break) + softmax normalization into per-thread `SH_TOP_S[tid]`/`SH_TOP_W[tid]`.
    /// - Phase 0b: Threads `tid < 80` compact `[8][32] -> [8][10]` into `SH_SLOTS[tid]`
    ///   (`NONE` for inactive rows `r >= live`), `slots[tid]`, and `rw[tid]`.
    /// - Phase 1: Owner-computes race-free 512-expert histogram (`SH_CNT[2*tid]`, `SH_CNT[2*tid+1]`).
    /// - Phase 2: Intra-warp inclusive prefix scan (`warp::shuffle_up` by `1, 2, 4, 8, 16`) -> `SH_WSUM[warp]`.
    /// - Phase 3: Warp 0 prefix scan over `SH_WSUM[0..8]` -> `SH_WOFF[0..8]` + total `ng[0]`.
    /// - Phase 4: Per-expert count (`e_cnt[512]`), exclusive group rank (`e_grp[512]`), and
    ///   16-padded ascending member list (`e_mem[512 * 16]`), statically in-bounds and disjoint.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            logits.len() >= 4096,
            slots.len() >= 80,
            rw.len() >= 80,
            e_cnt.len() >= 512,
            e_grp.len() >= 512,
            e_mem.len() >= 8192,
            ng.len() >= 1,
        ),
    )]
    #[verify(
        no_oob_idx(
            logits, slots, rw, e_cnt, e_grp, e_mem, ng,
            SH_SLOTS, SH_CNT, SH_WSUM, SH_WOFF, SH_TOP_S, SH_TOP_W, SH_USED
        ),
        disjoint_writes(slots, rw, e_cnt, e_grp, e_mem, ng),
        no_data_race(SH_SLOTS, SH_CNT, SH_WSUM, SH_WOFF, SH_TOP_S, SH_TOP_W, SH_USED),
        uniform_barriers
    )]
    pub fn router_topk10_group(
        logits: &[f32],
        live_rows: u32,
        slots: &mut [u32],
        rw: &mut [f32],
        e_cnt: &mut [u32],
        e_grp: &mut [u32],
        e_mem: &mut [u32],
        ng: &mut [u32],
    ) {
        static mut SH_SLOTS: SharedArray<u32, 80> = SharedArray::UNINIT;
        static mut SH_CNT: SharedArray<u32, 512> = SharedArray::UNINIT;
        static mut SH_WSUM: SharedArray<u32, 8> = SharedArray::UNINIT;
        static mut SH_WOFF: SharedArray<u32, 8> = SharedArray::UNINIT;
        static mut SH_TOP_S: SharedArray<u32, 256> = SharedArray::UNINIT;
        static mut SH_TOP_W: SharedArray<f32, 256> = SharedArray::UNINIT;
        static mut SH_USED: SharedArray<u32, 256> = SharedArray::UNINIT;

        let _ = lc;
        let tid = thread::threadIdx_x() as usize;
        let bx = thread::blockIdx_x() as usize;
        let warp_i = tid / 32;
        let lane = tid % 32;
        let live = if live_rows < 8 {
            live_rows as usize
        } else {
            8usize
        };

        // ---- Phase 0a: 10-round warp Top-10 (`tid * 16 + j` = `warp_i * 512 + lane * 16 + j`) ----
        let base_l = tid * 16;
        let ok_l = bx == 0 && warp_i < live && 4096 <= logits.len();
        SH_USED[tid] = 0u32;
        SH_TOP_S[tid] = NONE;
        SH_TOP_W[tid] = 0.0f32;

        let lo = (lane * 16) as u32;
        let mut k = 0usize;
        while k < 10 {
            let used = SH_USED[tid];
            let mut best = f32::NEG_INFINITY;
            let mut bidx_f = 512.0f32;
            let mut j = 0usize;
            while j < 16 {
                let v = if ok_l && (used & (1u32 << (j as u32))) == 0 {
                    logits[base_l + j]
                } else {
                    f32::NEG_INFINITY
                };
                if v > best {
                    best = v;
                    bidx_f = (lo + (j as u32)) as f32;
                }
                j += 1;
            }
            let mut bidx = bidx_f as u32;

            // Full 32-lane butterfly argmax with strict-`>` lowest-index tie-break.
            macro_rules! bfly {
                ($off:expr) => {{
                    let ov = warp::shuffle_xor_f32(best, $off);
                    let oi = warp::shuffle_xor(bidx, $off);
                    if ov > best || (ov == best && oi < bidx) {
                        best = ov;
                        bidx = oi;
                    }
                }};
            }
            bfly!(16);
            bfly!(8);
            bfly!(4);
            bfly!(2);
            bfly!(1);

            let new_used = if bidx >= lo && bidx < lo + 16 {
                used | (1u32 << (bidx - lo))
            } else {
                used
            };
            SH_USED[tid] = new_used;
            if lane == k {
                SH_TOP_S[tid] = if warp_i < live { bidx } else { NONE };
                SH_TOP_W[tid] = best;
            }
            k += 1;
        }

        let my_topv = SH_TOP_W[tid];
        let base = warp::shuffle_f32(my_topv, 0);
        let my_exp = if lane < 10 && warp_i < live {
            fexp_expr!(my_topv - base)
        } else {
            0.0f32
        };
        let sum = ((((((((warp::shuffle_f32(my_exp, 0) + warp::shuffle_f32(my_exp, 1))
            + warp::shuffle_f32(my_exp, 2))
            + warp::shuffle_f32(my_exp, 3))
            + warp::shuffle_f32(my_exp, 4))
            + warp::shuffle_f32(my_exp, 5))
            + warp::shuffle_f32(my_exp, 6))
            + warp::shuffle_f32(my_exp, 7))
            + warp::shuffle_f32(my_exp, 8))
            + warp::shuffle_f32(my_exp, 9);
        SH_TOP_W[tid] = if lane < 10 && warp_i < live {
            my_exp / sum
        } else {
            0.0f32
        };
        thread::sync_threads();

        // ---- Phase 0b: compact `[8][32]` -> dense `[8][10]` in `SH_SLOTS[80]`, `slots[80]`, `rw[80]` ----
        if tid < 80 {
            let r = tid / 10;
            let c = tid % 10;
            let src = r * 32 + c;
            let s_val = if src < 256 { SH_TOP_S[src] } else { NONE };
            let w_val = if src < 256 { SH_TOP_W[src] } else { 0.0f32 };
            SH_SLOTS[tid] = s_val;
            if bx == 0 && r < live && tid < slots.len() && tid < rw.len() {
                slots[tid] = s_val;
                rw[tid] = w_val;
            }
        }
        thread::sync_threads();

        // ---- Phase 1: owner-computes 512-expert histogram (`SH_CNT[2*tid]`, `SH_CNT[2*tid+1]`) ----
        let e0 = tid * 2;
        let e1 = e0 + 1;
        let mut c0 = 0u32;
        let mut c1 = 0u32;
        let mut i = 0usize;
        while i < 80 {
            let raw = SH_SLOTS[i];
            if raw < 512 {
                if raw as usize == e0 {
                    c0 += 1;
                }
                if raw as usize == e1 {
                    c1 += 1;
                }
            }
            i += 1;
        }
        SH_CNT[e0] = c0;
        SH_CNT[e1] = c1;
        thread::sync_threads();

        // ---- Phase 2: intra-warp inclusive prefix scan -> `SH_WSUM[warp]` ----
        let g0 = if SH_CNT[e0] > 0 { 1u32 } else { 0u32 };
        let g1 = if SH_CNT[e1] > 0 { 1u32 } else { 0u32 };
        let s = g0 + g1;
        let mut scan = s;
        let x1 = warp::shuffle_up(scan, 1);
        if lane >= 1 {
            scan += x1;
        }
        let x2 = warp::shuffle_up(scan, 2);
        if lane >= 2 {
            scan += x2;
        }
        let x4 = warp::shuffle_up(scan, 4);
        if lane >= 4 {
            scan += x4;
        }
        let x8 = warp::shuffle_up(scan, 8);
        if lane >= 8 {
            scan += x8;
        }
        let x16 = warp::shuffle_up(scan, 16);
        if lane >= 16 {
            scan += x16;
        }
        if lane == 31 {
            SH_WSUM[warp_i] = scan;
        }
        thread::sync_threads();

        // ---- Phase 3: Warp 0 scans the 8 warp totals -> `SH_WOFF[0..8]` + `ng[0]` ----
        if warp_i == 0 {
            let v = if lane < 8 { SH_WSUM[lane] } else { 0u32 };
            let mut wscan = v;
            let w1 = warp::shuffle_up(wscan, 1);
            if lane >= 1 {
                wscan += w1;
            }
            let w2 = warp::shuffle_up(wscan, 2);
            if lane >= 2 {
                wscan += w2;
            }
            let w4 = warp::shuffle_up(wscan, 4);
            if lane >= 4 {
                wscan += w4;
            }
            if lane < 8 {
                SH_WOFF[lane] = wscan - v;
            }
            if lane == 7 && bx == 0 && 1 <= ng.len() {
                ng[0] = wscan;
            }
        }
        thread::sync_threads();

        // ---- Phase 4: per-expert group rank + 16-padded ascending member scatter (flat loops) ----
        let excl = SH_WOFF[warp_i] + (scan - s);
        if bx == 0 && 512 <= e_cnt.len() && 512 <= e_grp.len() && 8192 <= e_mem.len() {
            e_cnt[e0] = c0;
            e_cnt[e1] = c1;
            e_grp[e0] = if c0 > 0 { excl } else { NONE };
            e_grp[e1] = if c1 > 0 { excl + g0 } else { NONE };

            // Expert `e0` ascending member list (`16`-padded with `first` or `NONE`).
            let mbase0 = e0 * 16;
            let mut pos0 = 0usize;
            let mut first0 = 0u32;
            let mut q0 = 0usize;
            while q0 < 80 {
                let raw = SH_SLOTS[q0];
                if raw < 512 && raw as usize == e0 {
                    if pos0 == 0 {
                        first0 = q0 as u32;
                    }
                    if pos0 < 16 {
                        e_mem[mbase0 + pos0] = q0 as u32;
                    }
                    pos0 += 1;
                }
                q0 += 1;
            }
            let mut p0 = 0usize;
            while p0 < 16 {
                if p0 >= pos0 {
                    e_mem[mbase0 + p0] = if pos0 > 0 { first0 } else { NONE };
                }
                p0 += 1;
            }

            // Expert `e1` ascending member list (`16`-padded with `first` or `NONE`).
            let mbase1 = e1 * 16;
            let mut pos1 = 0usize;
            let mut first1 = 0u32;
            let mut q1 = 0usize;
            while q1 < 80 {
                let raw = SH_SLOTS[q1];
                if raw < 512 && raw as usize == e1 {
                    if pos1 == 0 {
                        first1 = q1 as u32;
                    }
                    if pos1 < 16 {
                        e_mem[mbase1 + pos1] = q1 as u32;
                    }
                    pos1 += 1;
                }
                q1 += 1;
            }
            let mut p1 = 0usize;
            while p1 < 16 {
                if p1 >= pos1 {
                    e_mem[mbase1 + p1] = if pos1 > 0 { first1 } else { NONE };
                }
                p1 += 1;
            }
        }
    }

    /// (3a) MoE Shared Gate+Up 5-slice SwiGLU reduction (`40` M16 tiles x `640`, matching
    /// `fused_st_moe_gateup::s7c_verify_phase1_track_b_tc` at `DENSE_TC_SH_OFF`).
    /// CTA `bx in 0..40` stages all `5 * 256 = 1280` floats (`[slice:5][proj:2][tok:8][r:16]`)
    /// into `SH_PART[1280]`, syncs, reduces Gate and Up in ascending slice order `0..5`, and
    /// writes `sh_out[tok * 640 + bx * 16 + r] = silu(gs) * us`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1))]
    #[verify(
        no_oob_idx(part, sh_out, SH_PART),
        disjoint_writes(sh_out),
        no_data_race(SH_PART),
        uniform_barriers
    )]
    pub fn shgu_swiglu_reduce(part: &[f32], live_rows: u32, sh_out: &mut [f32]) {
        static mut SH_PART: SharedArray<f32, 1280> = SharedArray::UNINIT;

        let _ = lc;
        let tid = thread::threadIdx_x() as usize;
        let bx = thread::blockIdx_x() as usize;
        let base = bx * 1280;
        let mut k = 0usize;
        while k < 10 {
            let idx = base + tid + k * 128;
            SH_PART[tid + k * 128] = if idx < part.len() {
                part[idx]
            } else {
                0.0f32
            };
            k += 1;
        }
        thread::sync_threads();

        let tok = tid / 16;
        let r = tid % 16;
        let gs = (((SH_PART[tid] + SH_PART[256 + tid]) + SH_PART[512 + tid]) + SH_PART[768 + tid])
            + SH_PART[1024 + tid];
        let us = (((SH_PART[128 + tid] + SH_PART[384 + tid]) + SH_PART[640 + tid])
            + SH_PART[896 + tid])
            + SH_PART[1152 + tid];
        if (tok as u32) < live_rows && bx < 40 {
            let v = silu_expr!(gs) * us;
            let col = bx * 16 + r;
            if tok == 0 {
                if col < sh_out.len() {
                    sh_out[col] = v;
                }
            } else if tok == 1 {
                if 640 + col < sh_out.len() {
                    sh_out[640 + col] = v;
                }
            } else if tok == 2 {
                if 1280 + col < sh_out.len() {
                    sh_out[1280 + col] = v;
                }
            } else if tok == 3 {
                if 1920 + col < sh_out.len() {
                    sh_out[1920 + col] = v;
                }
            } else if tok == 4 {
                if 2560 + col < sh_out.len() {
                    sh_out[2560 + col] = v;
                }
            } else if tok == 5 {
                if 3200 + col < sh_out.len() {
                    sh_out[3200 + col] = v;
                }
            } else if tok == 6 {
                if 3840 + col < sh_out.len() {
                    sh_out[3840 + col] = v;
                }
            } else if 4480 + col < sh_out.len() {
                sh_out[4480 + col] = v;
            }
        }
    }

    /// (3b) MoE Shared-expert down projection `640 -> 2560` across `live <= 8` verify tokens
    /// with MXFP8 weights (`w[row * 640 + k]` E4M3, `sc[row * 20 + g]` UE8M0 block-32 scales,
    /// matching `fused_st_moe_shdown::run_s7c_verify_shdown_20`): stages `x[0..live][0..640]`
    /// once into `SH_X[5120]`, warp `w` of CTA `bx in 0..320` owns output row `bx * 8 + w`,
    /// lanes `0..20` accumulate all `20` K-groups of 32 elements, and `warp::reduce_sum_f32`
    /// reduces each token's dot product before lane `0` writes `out[t * 2560 + row]`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1))]
    #[verify(
        no_oob_idx(w, sc, x, out, SH_X),
        disjoint_writes(out),
        no_data_race(SH_X),
        uniform_barriers
    )]
    pub fn shdown_mxfp8_640(w: &[u8], sc: &[u8], x: &[f32], live_rows: u32, out: &mut [f32]) {
        static mut SH_X: SharedArray<f32, 5120> = SharedArray::UNINIT;

        let _ = lc;
        let tid = thread::threadIdx_x() as usize;
        let bx = thread::blockIdx_x() as usize;
        let live = if live_rows < 8 {
            live_rows as usize
        } else {
            8usize
        };
        let mut k = 0usize;
        while k < 20 {
            let q = tid + k * 256;
            let t = q / 640;
            SH_X[q] = if t < live && q < x.len() {
                x[q]
            } else {
                0.0f32
            };
            k += 1;
        }
        thread::sync_threads();

        let warp_i = tid / 32;
        let lane = tid % 32;
        let row = bx * 8 + warp_i;
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut a4 = 0.0f32;
        let mut a5 = 0.0f32;
        let mut a6 = 0.0f32;
        let mut a7 = 0.0f32;
        let wbase = row * 640 + lane * 32;
        if lane < 20 && row * 20 + lane < sc.len() {
            let scl = ue8m0_to_f32_expr!(sc[row * 20 + lane] as u32);
            let xg = lane * 32;
            let mut j = 0usize;
            while j < 32 {
                let wi = wbase + j;
                let wb = if wi < w.len() { w[wi] as u32 } else { 0u32 };
                let wf = e4m3_to_f32_expr!(wb);
                a0 += wf * SH_X[xg + j];
                a1 += wf * SH_X[640 + xg + j];
                a2 += wf * SH_X[1280 + xg + j];
                a3 += wf * SH_X[1920 + xg + j];
                a4 += wf * SH_X[2560 + xg + j];
                a5 += wf * SH_X[3200 + xg + j];
                a6 += wf * SH_X[3840 + xg + j];
                a7 += wf * SH_X[4480 + xg + j];
                j += 1;
            }
            a0 *= scl;
            a1 *= scl;
            a2 *= scl;
            a3 *= scl;
            a4 *= scl;
            a5 *= scl;
            a6 *= scl;
            a7 *= scl;
        }
        let s0 = warp::reduce_sum_f32(a0);
        let s1 = warp::reduce_sum_f32(a1);
        let s2 = warp::reduce_sum_f32(a2);
        let s3 = warp::reduce_sum_f32(a3);
        let s4 = warp::reduce_sum_f32(a4);
        let s5 = warp::reduce_sum_f32(a5);
        let s6 = warp::reduce_sum_f32(a6);
        let s7 = warp::reduce_sum_f32(a7);
        if lane == 0 && bx < 320 {
            if 0 < live && row < out.len() {
                out[row] = s0;
            }
            if 1 < live && 2560 + row < out.len() {
                out[2560 + row] = s1;
            }
            if 2 < live && 5120 + row < out.len() {
                out[5120 + row] = s2;
            }
            if 3 < live && 7680 + row < out.len() {
                out[7680 + row] = s3;
            }
            if 4 < live && 10240 + row < out.len() {
                out[10240 + row] = s4;
            }
            if 5 < live && 12800 + row < out.len() {
                out[12800 + row] = s5;
            }
            if 6 < live && 15360 + row < out.len() {
                out[15360 + row] = s6;
            }
            if 7 < live && 17920 + row < out.len() {
                out[17920 + row] = s7;
            }
        }
    }

    /// (4a) Compact `1x` token-indexed NVFP4 activation quantization matching
    /// `fused_st_quant_shared::quant_verify_a4_tok1x_tile` (`40` K-groups x `64` = `2560` / token):
    /// warp `w` of CTA `bx` encodes tile `tile = bx * 8 + w = tok * 40 + ki` across all 32 lanes
    /// (2 elements/lane, 8-lane sub-block amax, E4M3 scale, E2M1 nibble packing), writing the
    /// 32-byte code tile `a4[tile * 8 .. +8]` (`lane < 2`) and packed 4xE4M3 scale `asc[tile]`
    /// (`lane == 0`), `0`-ULP bit-identical to the fused kernel.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1))]
    #[verify(no_oob_idx(x, a4, asc), disjoint_writes(a4, asc))]
    pub fn quant_a4_tok1x(x: &[f32], rows: u32, a4: &mut [u32], asc: &mut [u32]) {
        let _ = lc;
        let tid = thread::threadIdx_x() as usize;
        let bx = thread::blockIdx_x() as usize;
        let warp_i = tid / 32;
        let lane = tid % 32;
        let tile = bx * 8 + warp_i;
        let tok = tile / 40;
        let ki = tile % 40;
        let xb = tok * 2560 + ki * 64;
        if tok < rows as usize
            && xb + 64 <= x.len()
            && tile * 8 + 8 <= a4.len()
            && tile < asc.len()
        {
            let x0 = x[xb + lane * 2];
            let x1 = x[xb + lane * 2 + 1];
            let ab0 = if x0 < 0.0 { -x0 } else { x0 };
            let ab1 = if x1 < 0.0 { -x1 } else { x1 };
            let mut amax = if ab0 > ab1 { ab0 } else { ab1 };
            let m1 = warp::shuffle_xor_f32(amax, 1);
            if m1 > amax {
                amax = m1;
            }
            let m2 = warp::shuffle_xor_f32(amax, 2);
            if m2 > amax {
                amax = m2;
            }
            let m4 = warp::shuffle_xor_f32(amax, 4);
            if m4 > amax {
                amax = m4;
            }
            let sd = if amax == 0.0 { 0.5 } else { amax / 6.0 };
            let sb = enc_e4m3_expr!(sd);
            let sf = e4m3_to_f32_expr!(sb);
            let byte = q_e2m1_fast_expr!(x0 / sf) | (q_e2m1_fast_expr!(x1 / sf) << 4);
            let ln = lane as u32;
            let qbase = ln & 28;
            let word = warp::shuffle(byte, qbase)
                | (warp::shuffle(byte, qbase | 1) << 8)
                | (warp::shuffle(byte, qbase | 2) << 16)
                | (warp::shuffle(byte, qbase | 3) << 24);
            let base_l = (ln & 1) << 4;
            let v0 = warp::shuffle(word, base_l);
            let v1 = warp::shuffle(word, base_l + 4);
            let v2 = warp::shuffle(word, base_l + 8);
            let v3 = warp::shuffle(word, base_l + 12);
            let quad = warp::shuffle(sb, 0)
                | (warp::shuffle(sb, 8) << 8)
                | (warp::shuffle(sb, 16) << 16)
                | (warp::shuffle(sb, 24) << 24);
            if lane < 2 {
                let o = tile * 8 + lane * 4;
                a4[o] = v0;
                a4[o + 1] = v1;
                a4[o + 2] = v2;
                a4[o + 3] = v3;
            }
            if lane == 0 {
                asc[tile] = quad;
            }
        }
    }

    /// (4b) Compact `1x` MXFP8 block-32 activation quantization matching
    /// `fused_st_quant_shared::run_pre` (`80` K-groups x `32` = `2560` / token):
    /// warp `w` of CTA `bx` quantizes 32-element group `grp = bx * 8 + w = tok * 80 + g` into
    /// UE8M0 scale `sc[grp]` (`lane == 0`) and signed E4M3 codes `a8[grp * 32 + lane]`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1))]
    #[verify(no_oob_idx(x, a8, sc), disjoint_writes(a8, sc))]
    pub fn quant_mxfp8_grp32(x: &[f32], rows: u32, a8: &mut [u8], sc: &mut [u8]) {
        let _ = lc;
        let tid = thread::threadIdx_x() as usize;
        let bx = thread::blockIdx_x() as usize;
        let warp_i = tid / 32;
        let lane = tid % 32;
        let grp = bx * 8 + warp_i;
        let tok = grp / 80;
        let g = grp % 80;
        let base = tok * 2560 + g * 32;
        if tok < rows as usize
            && base + 32 <= x.len()
            && grp * 32 + 32 <= a8.len()
            && grp < sc.len()
        {
            let v = x[base + lane];
            let mut amax = if v < 0.0 { -v } else { v };
            let m16 = warp::shuffle_xor_f32(amax, 16);
            if m16 > amax {
                amax = m16;
            }
            let m8 = warp::shuffle_xor_f32(amax, 8);
            if m8 > amax {
                amax = m8;
            }
            let m4 = warp::shuffle_xor_f32(amax, 4);
            if m4 > amax {
                amax = m4;
            }
            let m2 = warp::shuffle_xor_f32(amax, 2);
            if m2 > amax {
                amax = m2;
            }
            let m1 = warp::shuffle_xor_f32(amax, 1);
            if m1 > amax {
                amax = m1;
            }
            let sb = ue8m0_for_e4m3_expr!(amax);
            let sv = v * ue8m0_inv_expr!(sb);
            a8[grp * 32 + lane] = enc_e4m3_signed_expr!(sv);
            if lane == 0 {
                sc[grp] = sb;
            }
        }
    }

    /// (5) Wave-6 Guarded Effective Live-Row Resolution (`moe_eff_live_rows_guarded`):
    /// Formalizes the Window-93 `B_ROW_META_PTR (word 5952) != 0` guard for reading
    /// `B_NUM_ROWS (word 5953)` across `moe_router` / `moe_gateup` / `moe_shdown` / `quant_shared`:
    /// - When `B_ROW_META_PTR (5952) != 0` and `0 < B_NUM_ROWS (5953) <= rows_u`, returns `b_rows`
    ///   (`src = 1`, active `BatchDecode` round).
    /// - When `B_ROW_META_PTR (5952) == 0` (solo verify/spec/prefill), any stale `B_NUM_ROWS` left
    ///   over from a prior `BatchDecode` round is STRICTLY IGNORED so it NEVER overrides
    ///   `verify_w <= 8`: solo verify resolves via EVICT (`6066`/`6058`, `src = 2`), host
    ///   `R_LIVE_ROWS` (`3854`, `src = 3`), optional `Q_LIVE_ROWS` (`3789`, `src = 4`), or `rows_u`
    ///   (`src = 0`).
    /// - Emits per-row active flags `out_row_active[i * 16 + r] = (r < eff)` proving exact live
    ///   coverage with zero out-of-bounds reads/writes (`no_oob_idx`, `disjoint_writes`).
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            args_blobs.len() >= 6144,
            rows_in.len() >= out_eff.len(),
            use_q_fallback.len() >= out_eff.len(),
            out_src.len() >= out_eff.len(),
            out_row_active.len() >= 16,
        ),
    )]
    #[verify(
        no_oob_idx(args_blobs, rows_in, use_q_fallback, out_eff, out_src, out_row_active),
        disjoint_writes(out_eff, out_src, out_row_active)
    )]
    pub fn moe_eff_live_rows_guarded(
        args_blobs: &[u64],
        rows_in: &[u32],
        use_q_fallback: &[u32],
        out_eff: &mut [u32],
        out_src: &mut [u32],
        out_row_active: &mut [u32],
    ) {
        let _ = lc;
        let tid = thread::threadIdx_x() as usize;
        let bx = thread::blockIdx_x() as usize;
        let i = bx * 256 + tid;
        let base = i * BLOB_U64;
        let rbase = i * MAX_M_BATCH;
        let p_meta = base + B_ROW_META_PTR_WORD;
        let p_brows = base + B_NUM_ROWS_WORD;
        let p_rlive = base + R_LIVE_ROWS_WORD;
        let p_flags = base + SPEC_MODE_FLAGS_WORD;
        let p_vrows = base + V_LIVE_ROWS_DEV_WORD;
        let p_qlive = base + Q_LIVE_ROWS_WORD;
        if i < out_eff.len()
            && i < rows_in.len()
            && i < use_q_fallback.len()
            && i < out_src.len()
            && p_meta < args_blobs.len()
            && p_brows < args_blobs.len()
            && p_rlive < args_blobs.len()
            && p_flags < args_blobs.len()
            && p_vrows < args_blobs.len()
            && p_qlive < args_blobs.len()
        {
            let rows_u = rows_in[i];
            let b_meta_ptr = args_blobs[p_meta];
            let b_rows = args_blobs[p_brows] as u32;
            let r_live = args_blobs[p_rlive] as u32;
            let spec_flags = args_blobs[p_flags];
            let v_rows = args_blobs[p_vrows] as u32;
            let q_live = args_blobs[p_qlive] as u32;
            let q_en = use_q_fallback[i];

            // 100% branchless Window-93/94 guarded live-row resolution (zero CFG path explosion):
            // `B_NUM_ROWS` (word 5953) is ONLY honored when `B_ROW_META_PTR` (word 5952) != 0.
            let use_b = ((b_meta_ptr != 0) as u32)
                & ((b_rows > 0) as u32)
                & ((b_rows <= rows_u) as u32);
            let in_ver = (rows_u <= VERIFY_W as u32) as u32;
            let evict_ok = (((spec_flags & SPEC_FLAG_EVICT_ADAPTIVE_W) != 0) as u32)
                & ((v_rows > 0) as u32)
                & ((v_rows <= rows_u) as u32)
                & (((r_live == 0) as u32) | ((r_live == v_rows) as u32));
            let use_v = (1u32 - use_b) & in_ver & evict_ok;
            let r_ok = ((r_live > 0) as u32) & ((r_live <= rows_u) as u32);
            let use_r = (1u32 - use_b) & (1u32 - use_v) & in_ver & r_ok;
            let q_ok = ((q_en != 0) as u32) & ((q_live > 0) as u32) & ((q_live <= rows_u) as u32);
            let use_q = (1u32 - use_b) & (1u32 - use_v) & (1u32 - use_r) & in_ver & q_ok;
            let use_fb = 1u32 - use_b - use_v - use_r - use_q;

            let eff = use_b * b_rows
                + use_v * v_rows
                + use_r * r_live
                + use_q * q_live
                + use_fb * rows_u;
            let src = use_b + use_v * 2u32 + use_r * 3u32 + use_q * 4u32;

            out_eff[i] = eff;
            out_src[i] = src;

            let mut r = 0usize;
            while r < MAX_M_BATCH {
                let dst = rbase + r;
                if dst < out_row_active.len() {
                    out_row_active[dst] = ((r as u32) < eff) as u32;
                }
                r += 1;
            }
        }
    }

    /// (6) Wave-6 `MAX_M = 8` vs `MAX_M = 16` Half-Tile Partition (`moe_max_m16_half_tile_partition`):
    /// Models `2 x 8`-row register-disjoint half-tiles (`lo8 = [0..min(eff_m, 8))` and
    /// `hi8 = [8..eff_m)`) over a single bounded 8-row SMEM staging buffer `SH_HALF_X[5120]`
    /// + `SH_WARP_OUT[128]` (`20,992 B <= 24 KiB`, matching `shdown_mxfp8_640` / `run_s7c_verify_shdown_20`):
    /// - `max_m_cap = 8` (`MAX_M = 8` verify regime) caps `eff_m <= 8` (`hi8` inactive).
    /// - `max_m_cap = 16` (`MAX_M = 16` batch/narrow-prefill regime) covers `m_rows in 1..=16`
    ///   across two strictly disjoint 8-row passes, holding at most 8 accumulators live per pass
    ///   and tagging each written `(row, col)` with `1` (lo8) or `2` (hi8) in `out_half_tag`.
    /// - Proves `no_oob_idx`, `disjoint_writes`, `no_data_race`, `uniform_barriers`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            w.len() >= 1638400,
            sc.len() >= 51200,
            x.len() >= 10240,
            out.len() >= 40960,
            out_half_tag.len() >= 40960,
        ),
    )]
    #[verify(
        no_oob_idx(w, sc, x, out, out_half_tag, SH_HALF_X, SH_WARP_OUT),
        disjoint_writes(out, out_half_tag),
        no_data_race(SH_HALF_X, SH_WARP_OUT),
        uniform_barriers
    )]
    pub fn moe_max_m16_half_tile_partition(
        w: &[u8],
        sc: &[u8],
        x: &[f32],
        m_rows: u32,
        max_m_cap: u32,
        out: &mut [f32],
        out_half_tag: &mut [u32],
    ) {
        static mut SH_HALF_X: SharedArray<f32, 5120> = SharedArray::UNINIT;
        static mut SH_WARP_OUT: SharedArray<f32, 128> = SharedArray::UNINIT;

        let _ = lc;
        let tid = thread::threadIdx_x() as usize;
        let bx = thread::blockIdx_x() as usize;
        let warp_i = tid / 32;
        let lane = tid % 32;
        let row = bx * 8 + warp_i;
        let m_lim = m_rows as usize;
        let cap_lim = max_m_cap as usize;

        // ---- Interval 0: Stage Half-Tile 0 (`lo8`: rows `[0..min(eff_m, 8))`) into `SH_HALF_X[5120]` ----
        let mut k0 = 0usize;
        while k0 < 20 {
            let q = tid + k0 * 256;
            let t = q / 640;
            SH_HALF_X[q] = if t < m_lim && t < cap_lim && q < x.len() {
                x[q]
            } else {
                0.0f32
            };
            k0 += 1;
        }
        thread::sync_threads();

        // ---- Interval 1: Half-Tile 0 MXFP8 dot (`8` live accs `a0..a7`) -> `SH_WARP_OUT[w*16 + 0..8]` ----
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut a4 = 0.0f32;
        let mut a5 = 0.0f32;
        let mut a6 = 0.0f32;
        let mut a7 = 0.0f32;
        let wbase = row * 640 + lane * 32;
        let sc_i = row * 20 + lane;
        if lane < 20 && sc_i < sc.len() {
            let scl = f32::from_bits((sc[sc_i] as u32) << 23);
            let xg = lane * 32;
            let mut j = 0usize;
            while j < 32 {
                let wi = wbase + j;
                let wb = if wi < w.len() { w[wi] as u32 } else { 0u32 };
                let wf = e4m3_to_f32_expr!(wb);
                a0 += wf * SH_HALF_X[xg + j];
                a1 += wf * SH_HALF_X[640 + xg + j];
                a2 += wf * SH_HALF_X[1280 + xg + j];
                a3 += wf * SH_HALF_X[1920 + xg + j];
                a4 += wf * SH_HALF_X[2560 + xg + j];
                a5 += wf * SH_HALF_X[3200 + xg + j];
                a6 += wf * SH_HALF_X[3840 + xg + j];
                a7 += wf * SH_HALF_X[4480 + xg + j];
                j += 1;
            }
            a0 *= scl;
            a1 *= scl;
            a2 *= scl;
            a3 *= scl;
            a4 *= scl;
            a5 *= scl;
            a6 *= scl;
            a7 *= scl;
        }
        let s0 = warp::reduce_sum_f32(a0);
        let s1 = warp::reduce_sum_f32(a1);
        let s2 = warp::reduce_sum_f32(a2);
        let s3 = warp::reduce_sum_f32(a3);
        let s4 = warp::reduce_sum_f32(a4);
        let s5 = warp::reduce_sum_f32(a5);
        let s6 = warp::reduce_sum_f32(a6);
        let s7 = warp::reduce_sum_f32(a7);
        if lane == 0 {
            let ob = warp_i * 16;
            SH_WARP_OUT[ob] = s0;
            SH_WARP_OUT[ob + 1] = s1;
            SH_WARP_OUT[ob + 2] = s2;
            SH_WARP_OUT[ob + 3] = s3;
            SH_WARP_OUT[ob + 4] = s4;
            SH_WARP_OUT[ob + 5] = s5;
            SH_WARP_OUT[ob + 6] = s6;
            SH_WARP_OUT[ob + 7] = s7;
        }
        thread::sync_threads();

        // ---- Interval 2: Stage Half-Tile 1 (`hi8`: rows `[8..min(eff_m, 16))`) into `SH_HALF_X[5120]` ----
        let mut k1 = 0usize;
        while k1 < 20 {
            let q = tid + k1 * 256;
            let t = q / 640;
            let xi1 = 5120 + q;
            SH_HALF_X[q] = if 8 + t < m_lim && 8 + t < cap_lim && xi1 < x.len() {
                x[xi1]
            } else {
                0.0f32
            };
            k1 += 1;
        }
        thread::sync_threads();

        // ---- Interval 3: Half-Tile 1 MXFP8 dot (`8` fresh accs `b0..b7`) -> `SH_WARP_OUT[w*16 + 8..16]` ----
        let mut b0 = 0.0f32;
        let mut b1 = 0.0f32;
        let mut b2 = 0.0f32;
        let mut b3 = 0.0f32;
        let mut b4 = 0.0f32;
        let mut b5 = 0.0f32;
        let mut b6 = 0.0f32;
        let mut b7 = 0.0f32;
        if lane < 20 && sc_i < sc.len() {
            let scl = f32::from_bits((sc[sc_i] as u32) << 23);
            let xg = lane * 32;
            let mut j2 = 0usize;
            while j2 < 32 {
                let wi = wbase + j2;
                let wb = if wi < w.len() { w[wi] as u32 } else { 0u32 };
                let wf = e4m3_to_f32_expr!(wb);
                b0 += wf * SH_HALF_X[xg + j2];
                b1 += wf * SH_HALF_X[640 + xg + j2];
                b2 += wf * SH_HALF_X[1280 + xg + j2];
                b3 += wf * SH_HALF_X[1920 + xg + j2];
                b4 += wf * SH_HALF_X[2560 + xg + j2];
                b5 += wf * SH_HALF_X[3200 + xg + j2];
                b6 += wf * SH_HALF_X[3840 + xg + j2];
                b7 += wf * SH_HALF_X[4480 + xg + j2];
                j2 += 1;
            }
            b0 *= scl;
            b1 *= scl;
            b2 *= scl;
            b3 *= scl;
            b4 *= scl;
            b5 *= scl;
            b6 *= scl;
            b7 *= scl;
        }
        let h0 = warp::reduce_sum_f32(b0);
        let h1 = warp::reduce_sum_f32(b1);
        let h2 = warp::reduce_sum_f32(b2);
        let h3 = warp::reduce_sum_f32(b3);
        let h4 = warp::reduce_sum_f32(b4);
        let h5 = warp::reduce_sum_f32(b5);
        let h6 = warp::reduce_sum_f32(b6);
        let h7 = warp::reduce_sum_f32(b7);
        if lane == 0 {
            let ob = warp_i * 16;
            SH_WARP_OUT[ob + 8] = h0;
            SH_WARP_OUT[ob + 9] = h1;
            SH_WARP_OUT[ob + 10] = h2;
            SH_WARP_OUT[ob + 11] = h3;
            SH_WARP_OUT[ob + 12] = h4;
            SH_WARP_OUT[ob + 13] = h5;
            SH_WARP_OUT[ob + 14] = h6;
            SH_WARP_OUT[ob + 15] = h7;
        }
        thread::sync_threads();

        // ---- Interval 4: Bijective per-col write-out `out[row * 16 + t]` (tag 1=lo8, 2=hi8) ----
        if lane == 0 && bx < 320 {
            let base_o = row * 16;
            let ob = warp_i * 16;
            let mut t = 0usize;
            while t < 16 {
                let dst = base_o + t;
                if t < m_lim && t < cap_lim && dst < out.len() && dst < out_half_tag.len() {
                    out[dst] = SH_WARP_OUT[ob + t];
                    out_half_tag[dst] = 1u32 + ((t >= 8) as u32);
                }
                t += 1;
            }
        }
    }
}

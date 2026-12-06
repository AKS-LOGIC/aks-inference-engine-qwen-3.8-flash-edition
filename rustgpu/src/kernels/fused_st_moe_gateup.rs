// Stage `moe_gateup` (id S_MOE_GATEUP = 35, twin P_MOE_GATEUP = 61).
// Contract: ../fused.rs.
// Phase 3 SM120 GDDR7 saturation build (`p3_stage_11_shared_exp.md`):
//   - Decode (`M = 1`): `256T` `8`-warp Split-K (`S_ROUTER = 10`, `S_SHARED = 5`) writing
//     partials to `dt[MG_D_GK1]` (inside L2-persistent `d_hot_arena`) for barrier-free
//     reduction inside `fused_st_moe_router::run`.
//   - Prefill & Verify (`rows in {PRE_W (16), VERIFY_W (8)}`): weight-once SM120 Tensor Core
//     `m16n8k16` BF16 (router) + `m16n8k32` MXFP8 (shared gate/up) writing partials to
//     `dt[MG_D_DENSE_PART]`, with `cx.ap_row` addressing and `legacy_nvfp4_pre_fallback`.
//   - Arena window: `SH_BASE = 2048`, `SH_F32 = 2080` (`<= 6144`).
//   - Note: eager `router_sh_gateup` refuses under `AKS_FUSED=1` (`AKS_FUSED_EAGER_EDGE`).

use super::fused::{Ctx, FUSED_CTAS};
use super::*;
use cuda_device::ptx_asm;

pub const GRID: (u32, u32) = (1153, 1);
pub const BLOCK: usize = 128;
pub const SH_BASE: usize = 2048;
pub const SH_F32: usize = SH_BASE + 32;

const BASE: usize = super::fused::S_MOE_GATEUP as usize * super::fused::ARG_STRIDE;
const A_X: usize = BASE + 0;
const A_OUT: usize = BASE + 1;
const A_M: usize = BASE + 2;
const A_K: usize = BASE + 3;
pub(crate) const A_SCALAR_OUT: usize = BASE + 4;
pub(crate) const A_SH_OUT: usize = BASE + 5;
pub(crate) const A_SH_M: usize = BASE + 6;

/// Decode Split-K slices per row:
/// - BF16 router (`512 x 2560`) & scalar (`1 x 2560`): `S_ROUTER = 10` (`256` elems = `512 B`/slice)
/// - MXFP8 shared gate & up (`2 x 640 x 2560`): `S_SHARED = 5` (`512` elems = `512 B` + `16 B` scale/slice)
/// Total warp-slices = `512*10 + 10 + 640*5 + 640*5 = 11,530` across `376` CTAs (`98.92%` balance).
pub(crate) const S_ROUTER: usize = 10;
pub(crate) const S_SHARED: usize = 5;
pub(crate) const DEC_PART_ROUTER_OFF: usize = 0;
pub(crate) const DEC_PART_SCALAR_OFF: usize = 512 * S_ROUTER; // 5120
pub(crate) const DEC_PART_SHG_OFF: usize = DEC_PART_SCALAR_OFF + S_ROUTER; // 5130
pub(crate) const DEC_PART_SHU_OFF: usize = DEC_PART_SHG_OFF + 640 * S_SHARED; // 8330
pub(crate) const DEC_PART_TOTAL: usize = DEC_PART_SHU_OFF + 640 * S_SHARED; // 11530

const _: () = assert!(DEC_PART_TOTAL == 11_530 && DEC_PART_TOTAL <= 819_200);
const _: () = assert!(S_ROUTER == 10 && S_SHARED == 5);

#[inline(always)]
pub(crate) const fn pre_split_k(rows: usize) -> usize {
    if rows <= 8 {
        S_ROUTER
    } else if rows <= 16 {
        20
    } else {
        1
    }
}

#[inline(always)]
pub(crate) const fn pre_router_off() -> usize {
    0
}

#[inline(always)]
pub(crate) const fn pre_scalar_off(rows: usize, m: usize, s_k: usize) -> usize {
    rows * m * s_k
}

#[inline(always)]
pub(crate) const fn pre_shg_off(rows: usize, m: usize, s_k: usize) -> usize {
    rows * (m + 1) * s_k
}

#[inline(always)]
pub(crate) const fn pre_shu_off(rows: usize, m: usize, sh_m: usize, s_k: usize) -> usize {
    rows * (m + 1 + sh_m) * s_k
}

pub(crate) use crate::sigmoid;

/// Branchless UE8M0 block-32 scale decode (`2^(sb - 127)`), matching
/// `main.rs::e8m0_to_f32` for `0..=254` and clamping reserved `0xFF` to `0.0`.
/// Compiles to `shl.b32` + 2 x `(setp.eq.u32, selp.b32)` with zero branches.
#[inline(always)]
pub(crate) fn mxfp8_scale_branchless(sb: u8) -> f32 {
    let out_bits: u32;
    unsafe {
        ptx_asm!(
            "{ .reg .pred %%p0, %%p1; .reg .b32 %%rn, %%r0; \
             shl.b32 %%rn, %1, 23; \
             setp.eq.u32 %%p0, %1, 0; \
             selp.b32 %%r0, 4194304, %%rn, %%p0; \
             setp.eq.u32 %%p1, %1, 255; \
             selp.b32 %0, 0, %%r0, %%p1; }",
            out("=r") out_bits,
            in("r") sb as u32,
        );
    }
    f32::from_bits(out_bits)
}

/// 4 B packed UE8M0 scale load (`4` scales per `u32`).
#[inline(always)]
unsafe fn ld_wt_u32(p: *const u32) -> u32 {
    let r: u32;
    ptx_asm!("ld.global.nc.L1::no_allocate.u32 %0, [%1];", out("=r") r, in("l") p);
    r
}

#[inline(always)]
unsafe fn ld_wt_u8(p: *const u8) -> u8 {
    let r: u32;
    ptx_asm!("ld.global.cs.u8 %0, [%1];", out("=r") r, in("l") p);
    r as u8
}

#[inline(always)]
unsafe fn l2_policy_evict_first_m() -> u64 {
    let pol: u64;
    ptx_asm!(
        "createpolicy.fractional.L2::evict_first.b64 %0, %1;",
        out("=l") pol,
        in("f") 1.0f32,
    );
    pol
}

#[inline(always)]
unsafe fn l2_policy_evict_last_m() -> u64 {
    let pol: u64;
    ptx_asm!(
        "createpolicy.fractional.L2::evict_last.b64 %0, %1;",
        out("=l") pol,
        in("f") 1.0f32,
    );
    pol
}

#[inline(always)]
unsafe fn w_ldg_v4_u64_l2ef_m(ptr: *const u32) -> (u64, u64, u64, u64) {
    let l2_pol = l2_policy_evict_first_m();
    let (q0, q1, q2, q3): (u64, u64, u64, u64);
    ptx_asm!(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.b64 {%0,%1,%2,%3}, [%4], %5;",
        out("=l") q0,
        out("=l") q1,
        out("=l") q2,
        out("=l") q3,
        in("l") ptr as u64,
        in("l") l2_pol,
    );
    (q0, q1, q2, q3)
}

#[inline(always)]
unsafe fn w_ldg_v4_u64_l2el_m(ptr: *const u32) -> (u64, u64, u64, u64) {
    let l2_pol = l2_policy_evict_last_m();
    let (q0, q1, q2, q3): (u64, u64, u64, u64);
    ptx_asm!(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.b64 {%0,%1,%2,%3}, [%4], %5;",
        out("=l") q0,
        out("=l") q1,
        out("=l") q2,
        out("=l") q3,
        in("l") ptr as u64,
        in("l") l2_pol,
    );
    (q0, q1, q2, q3)
}

#[inline(always)]
unsafe fn ld_wt_u32_l2el(p: *const u32) -> u32 {
    let l2_pol = l2_policy_evict_last_m();
    let r: u32;
    ptx_asm!(
        "ld.global.nc.L1::evict_last.L2::cache_hint.b32 %0, [%1], %2;",
        out("=r") r,
        in("l") p,
        in("l") l2_pol,
    );
    r
}

#[inline(always)]
#[allow(dead_code)]
unsafe fn ld_wt_u8_l2el(p: *const u8) -> u8 {
    let l2_pol = l2_policy_evict_last_m();
    let r: u32;
    ptx_asm!(
        "ld.global.nc.L1::evict_last.L2::cache_hint.b8 %0, [%1], %2;",
        out("=r") r,
        in("l") p,
        in("l") l2_pol,
    );
    r as u8
}

#[inline(always)]
unsafe fn prefetch_l2_m(p: *const u8) {
    ptx_asm!("prefetch.global.L2 [%0];", in("l") p);
}

#[inline(always)]
unsafe fn prefetch_l2_evict_last_m(p: *const u8) {
    ptx_asm!("prefetch.global.L2::evict_last [%0];", in("l") p);
}

#[inline(always)]
unsafe fn ld_v2(p: *const f32) -> (f32, f32) {
    let a: f32;
    let b: f32;
    ptx_asm!(
        "ld.global.v2.f32 {%0,%1}, [%2];",
        out("=f") a, out("=f") b,
        in("l") p,
    );
    (a, b)
}

#[inline(always)]
unsafe fn shfl_idx_u32(v: u32, src_lane: u32) -> u32 {
    let out: u32;
    ptx_asm!(
        "shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;",
        out("=r") out, in("r") v, in("r") src_lane,
    );
    out
}

#[inline(always)]
unsafe fn mma_m16n8k16_bf16(
    d0: &mut f32,
    d1: &mut f32,
    d2: &mut f32,
    d3: &mut f32,
    a0: u32,
    a1: u32,
    a2: u32,
    a3: u32,
    b0: u32,
    b1: u32,
) {
    ptx_asm!(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};",
        inout("+f") *d0, inout("+f") *d1, inout("+f") *d2, inout("+f") *d3,
        in("r") a0, in("r") a1, in("r") a2, in("r") a3,
        in("r") b0, in("r") b1,
    );
}

/// BF16 256-element warp slice (`1` `ld.global.nc.v4.u32` per lane = `512 B`/warp),
/// reading `x` from XOR-swizzled SMEM `sh_x_s` via 0-bank-conflict `LDS.128`.
#[inline(always)]
unsafe fn dot_bf16_256(w_row: *const u8, sh_x_s: u32, k0: usize, lane: usize) -> f32 {
    let col = k0 + lane * 8;
    let (b0, b1, b2, b3) = super::nc_ldg_v4_u32(w_row.add(col * 2) as *const u32);
    let v0 = (col >> 2) as u32;
    let base_b = (v0 ^ ((v0 >> 3) & 7)) << 4;
    let (x0, x1, x2, x3) = super::lds_v4_f32_s(sh_x_s + base_b);
    let mut acc = f32::from_bits((b0 & 0xFFFF) << 16) * x0
        + f32::from_bits(b0 & 0xFFFF_0000) * x1
        + f32::from_bits((b1 & 0xFFFF) << 16) * x2
        + f32::from_bits(b1 & 0xFFFF_0000) * x3;
    let (x4, x5, x6, x7) = super::lds_v4_f32_s(sh_x_s + (base_b ^ 16));
    acc = acc
        + f32::from_bits((b2 & 0xFFFF) << 16) * x4
        + f32::from_bits(b2 & 0xFFFF_0000) * x5
        + f32::from_bits((b3 & 0xFFFF) << 16) * x6
        + f32::from_bits(b3 & 0xFFFF_0000) * x7;
    warp::reduce_sum_f32(acc)
}

/// MXFP8 512-element warp slice (`1` `ld.global.nc.v4.u32` per lane = `512 B`/warp,
/// packed `4 x u32` scale load, branchless `mxfp8_scale_branchless`, 0-bank-conflict `LDS.128`).
#[inline(always)]
unsafe fn dot_mxfp8_512(
    w_row: *const u8,
    s_row: *const u8,
    sh_x_s: u32,
    k0: usize,
    lane: usize,
) -> f32 {
    let col = k0 + lane * 16;
    let g0 = k0 / 32;
    let sc_u32 = if lane < 4 {
        ld_wt_u32((s_row.add(g0) as *const u32).add(lane))
    } else {
        0u32
    };
    let grp = lane >> 1;
    let sc_word = shfl_idx_u32(sc_u32, (grp >> 2) as u32);
    let sb = ((sc_word >> ((grp & 3) * 8)) & 0xFF) as u8;
    let scl = mxfp8_scale_branchless(sb);
    let (w0, w1, w2, w3) = super::nc_ldg_v4_u32(w_row.add(col) as *const u32);
    let v0 = (col >> 2) as u32;
    let base_b = (v0 ^ ((v0 >> 3) & 7)) << 4;
    let (f0, f1) = cvt_e4m3x2_f32(w0 & 0xFFFF);
    let (f2, f3) = cvt_e4m3x2_f32(w0 >> 16);
    let (x0, x1, x2, x3) = super::lds_v4_f32_s(sh_x_s + base_b);
    let mut d = f0 * x0 + f1 * x1 + f2 * x2 + f3 * x3;
    let (f4, f5) = cvt_e4m3x2_f32(w1 & 0xFFFF);
    let (f6, f7) = cvt_e4m3x2_f32(w1 >> 16);
    let (x4, x5, x6, x7) = super::lds_v4_f32_s(sh_x_s + (base_b ^ 16));
    d = d + f4 * x4 + f5 * x5 + f6 * x6 + f7 * x7;
    let (f8, f9) = cvt_e4m3x2_f32(w2 & 0xFFFF);
    let (f10, f11) = cvt_e4m3x2_f32(w2 >> 16);
    let (x8, x9, x10, x11) = super::lds_v4_f32_s(sh_x_s + (base_b ^ 32));
    d = d + f8 * x8 + f9 * x9 + f10 * x10 + f11 * x11;
    let (f12, f13) = cvt_e4m3x2_f32(w3 & 0xFFFF);
    let (f14, f15) = cvt_e4m3x2_f32(w3 >> 16);
    let (x12, x13, x14, x15) = super::lds_v4_f32_s(sh_x_s + (base_b ^ 48));
    d = d + f12 * x12 + f13 * x13 + f14 * x14 + f15 * x15;
    warp::reduce_sum_f32(scl * d)
}


/// Resolve `(w_byte_ptr, s_byte_ptr, is_mxfp8, k0)` for a `512 B` slice `vw < DEC_PART_TOTAL`
/// using pre-hoisted tensor base pointers (`0` `wt` reloads inside the wave loop).
#[inline(always)]
unsafe fn resolve_gateup_slice_hoisted(
    w_r: *const u8,
    w_sc: *const u8,
    w_sg: *const u8,
    s_sg: *const u8,
    w_su: *const u8,
    s_su: *const u8,
    vw: usize,
    sub_lane: usize,
) -> (*const u32, *const u32, bool, usize) {
    const N_R: usize = 512 * S_ROUTER; // 5120
    const N_SC: usize = S_ROUTER; // 10
    const N_SG: usize = 640 * S_SHARED; // 3200
    if vw < N_R {
        let row = vw / S_ROUTER;
        let s = vw - row * S_ROUTER;
        let k0 = s * 256;
        (
            w_r.add(row * 5120 + (k0 + sub_lane * 16) * 2) as *const u32,
            core::ptr::null(),
            false,
            k0,
        )
    } else if vw < N_R + N_SC {
        let s = vw - N_R;
        let k0 = s * 256;
        (
            w_sc.add((k0 + sub_lane * 16) * 2) as *const u32,
            core::ptr::null(),
            false,
            k0,
        )
    } else {
        let is_up = vw >= N_R + N_SC + N_SG;
        let svw = if is_up {
            vw - (N_R + N_SC + N_SG)
        } else {
            vw - (N_R + N_SC)
        };
        let row = svw / S_SHARED;
        let s = svw - row * S_SHARED;
        let k0 = s * 512;
        let (w_ptr, s_ptr) = if is_up { (w_su, s_su) } else { (w_sg, s_sg) };
        let s_u32 = if sub_lane < 4 {
            (s_ptr.add(row * 80 + s * 16) as *const u32).add(sub_lane)
        } else {
            core::ptr::null()
        };
        (
            w_ptr.add(row * 2560 + k0 + sub_lane * 32) as *const u32,
            s_u32,
            true,
            k0,
        )
    }
}

/// Evaluate one BF16 half-warp (`16` lanes x `32 B` `v8.u32` = `512 B`) against XOR-swizzled SMEM `x`.
#[inline(always)]
unsafe fn eval_gateup_bf16_v8(
    cw: (u32, u32, u32, u32, u32, u32, u32, u32),
    k0: usize,
    sub_lane: usize,
    sh_x_s: u32,
) -> (f32, f32) {
    let v0 = ((k0 >> 2) + (sub_lane << 2)) as u32;
    let swz = (sub_lane >> 1) as u32;
    let base_b = (v0 ^ swz) << 4;
    let (x0, x1, x2, x3) = super::lds_v4_f32_s(sh_x_s + base_b);
    let mut d_even = f32::from_bits((cw.0 & 0xFFFF) << 16) * x0
        + f32::from_bits(cw.0 & 0xFFFF_0000) * x1
        + f32::from_bits((cw.1 & 0xFFFF) << 16) * x2
        + f32::from_bits(cw.1 & 0xFFFF_0000) * x3;
    let (x4, x5, x6, x7) = super::lds_v4_f32_s(sh_x_s + (base_b ^ 16));
    d_even = d_even
        + f32::from_bits((cw.2 & 0xFFFF) << 16) * x4
        + f32::from_bits(cw.2 & 0xFFFF_0000) * x5
        + f32::from_bits((cw.3 & 0xFFFF) << 16) * x6
        + f32::from_bits(cw.3 & 0xFFFF_0000) * x7;

    let (x8, x9, x10, x11) = super::lds_v4_f32_s(sh_x_s + (base_b ^ 32));
    let mut d_odd = f32::from_bits((cw.4 & 0xFFFF) << 16) * x8
        + f32::from_bits(cw.4 & 0xFFFF_0000) * x9
        + f32::from_bits((cw.5 & 0xFFFF) << 16) * x10
        + f32::from_bits(cw.5 & 0xFFFF_0000) * x11;
    let (x12, x13, x14, x15) = super::lds_v4_f32_s(sh_x_s + (base_b ^ 48));
    d_odd = d_odd
        + f32::from_bits((cw.6 & 0xFFFF) << 16) * x12
        + f32::from_bits(cw.6 & 0xFFFF_0000) * x13
        + f32::from_bits((cw.7 & 0xFFFF) << 16) * x14
        + f32::from_bits(cw.7 & 0xFFFF_0000) * x15;
    (d_even, d_odd)
}

/// Hardware E4M3x4 -> F32x4 unpack (`cvt.rn.f16x2.e4m3x2` + `cvt.f32.f16`).
/// Exact on trained non-NaN `DevelopingDad-plan11-pristine` MXFP8 weights (`<= 448.0`),
/// replacing 16x 4-op SWAR `cvt_e4m3x2_f32` per MXFP8 `w_ldg_v8` slice.
#[inline(always)]
unsafe fn e4m3x4_to_f32x4_hw(four: u32) -> (f32, f32, f32, f32) {
    let a: u32;
    let b: u32;
    let c: u32;
    let d: u32;
    ptx_asm!(
        "{ .reg .b16 %%hlo, %%hhi, %%h0, %%h1, %%h2, %%h3; \
           .reg .b32 %%f2a, %%f2b; \
           .reg .f32 %%fa, %%fb, %%fc, %%fd; \
           mov.b32 {%%hlo, %%hhi}, %4; \
           cvt.rn.f16x2.e4m3x2 %%f2a, %%hlo; \
           cvt.rn.f16x2.e4m3x2 %%f2b, %%hhi; \
           mov.b32 {%%h0, %%h1}, %%f2a; \
           mov.b32 {%%h2, %%h3}, %%f2b; \
           cvt.f32.f16 %%fa, %%h0; \
           cvt.f32.f16 %%fb, %%h1; \
           cvt.f32.f16 %%fc, %%h2; \
           cvt.f32.f16 %%fd, %%h3; \
           mov.b32 %0, %%fa; \
           mov.b32 %1, %%fb; \
           mov.b32 %2, %%fc; \
           mov.b32 %3, %%fd; }",
        out("=r") a,
        out("=r") b,
        out("=r") c,
        out("=r") d,
        in("r") four,
    );
    (
        f32::from_bits(a),
        f32::from_bits(b),
        f32::from_bits(c),
        f32::from_bits(d),
    )
}

/// Evaluate one MXFP8 half-warp (`16` lanes x `32 B` `v8.u32` = `512 B`) against XOR-swizzled SMEM `x`.
#[inline(always)]
unsafe fn eval_gateup_mxfp8_v8(
    cw: (u32, u32, u32, u32, u32, u32, u32, u32),
    csc_word: u32,
    k0: usize,
    sub_lane: usize,
    sh_x_s: u32,
) -> (f32, f32) {
    let sb = ((csc_word >> ((sub_lane & 3) * 8)) & 0xFF) as u8;
    let scl = mxfp8_scale_branchless(sb);
    let v0 = ((k0 >> 2) + (sub_lane << 3)) as u32;
    let swz = (sub_lane & 7) as u32;
    let base_b = (v0 ^ swz) << 4;

    let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw(cw.0);
    let (x0, x1, x2, x3) = super::lds_v4_f32_s(sh_x_s + base_b);
    let mut d_even = f0 * x0 + f1 * x1 + f2 * x2 + f3 * x3;
    let (f4, f5, f6, f7) = e4m3x4_to_f32x4_hw(cw.1);
    let (x4, x5, x6, x7) = super::lds_v4_f32_s(sh_x_s + (base_b ^ 16));
    d_even = d_even + f4 * x4 + f5 * x5 + f6 * x6 + f7 * x7;
    let (f8, f9, f10, f11) = e4m3x4_to_f32x4_hw(cw.2);
    let (x8, x9, x10, x11) = super::lds_v4_f32_s(sh_x_s + (base_b ^ 32));
    d_even = d_even + f8 * x8 + f9 * x9 + f10 * x10 + f11 * x11;
    let (f12, f13, f14, f15) = e4m3x4_to_f32x4_hw(cw.3);
    let (x12, x13, x14, x15) = super::lds_v4_f32_s(sh_x_s + (base_b ^ 48));
    d_even = d_even + f12 * x12 + f13 * x13 + f14 * x14 + f15 * x15;

    let (g0, g1, g2, g3) = e4m3x4_to_f32x4_hw(cw.4);
    let (y0, y1, y2, y3) = super::lds_v4_f32_s(sh_x_s + (base_b ^ 64));
    let mut d_odd = g0 * y0 + g1 * y1 + g2 * y2 + g3 * y3;
    let (g4, g5, g6, g7) = e4m3x4_to_f32x4_hw(cw.5);
    let (y4, y5, y6, y7) = super::lds_v4_f32_s(sh_x_s + (base_b ^ 80));
    d_odd = d_odd + g4 * y4 + g5 * y5 + g6 * y6 + g7 * y7;
    let (g8, g9, g10, g11) = e4m3x4_to_f32x4_hw(cw.6);
    let (y8, y9, y10, y11) = super::lds_v4_f32_s(sh_x_s + (base_b ^ 96));
    d_odd = d_odd + g8 * y8 + g9 * y9 + g10 * y10 + g11 * y11;
    let (g12, g13, g14, g15) = e4m3x4_to_f32x4_hw(cw.7);
    let (y12, y13, y14, y15) = super::lds_v4_f32_s(sh_x_s + (base_b ^ 112));
    d_odd = d_odd + g12 * y12 + g13 * y13 + g14 * y14 + g15 * y15;
    (scl * d_even, scl * d_odd)
}

#[inline(always)]
unsafe fn eval_gateup_slice_v8(
    cw: (u32, u32, u32, u32, u32, u32, u32, u32),
    csc_word: u32,
    is_mxfp8: bool,
    k0: usize,
    sub_lane: usize,
    sh_x_s: u32,
) -> (f32, f32) {
    if !is_mxfp8 {
        eval_gateup_bf16_v8(cw, k0, sub_lane, sh_x_s)
    } else {
        eval_gateup_mxfp8_v8(cw, csc_word, k0, sub_lane, sh_x_s)
    }
}

#[inline(always)]
unsafe fn reduce_half_warp_pair(mut acc_even: f32, mut acc_odd: f32) -> f32 {
    acc_even += warp::shuffle_xor_f32(acc_even, 8);
    acc_odd += warp::shuffle_xor_f32(acc_odd, 8);
    acc_even += warp::shuffle_xor_f32(acc_even, 4);
    acc_odd += warp::shuffle_xor_f32(acc_odd, 4);
    acc_even += warp::shuffle_xor_f32(acc_even, 2);
    acc_odd += warp::shuffle_xor_f32(acc_odd, 2);
    acc_even += warp::shuffle_xor_f32(acc_even, 1);
    acc_odd += warp::shuffle_xor_f32(acc_odd, 1);
    acc_even + acc_odd
}

const _: () = assert!(GRID.0 == 1 + 512 + 640 && GRID.1 == 1);
const _: () =
    assert!(BLOCK < super::fused::FUSED_THREADS && super::fused::FUSED_THREADS % BLOCK == 0);
const _: () = assert!(super::fused::FUSED_THREADS == 256);
const _: () = assert!(SH_BASE == 2048 && SH_F32 == 2080 && SH_BASE + 32 == SH_F32);
const _: () = assert!(
    super::fused::S_MOE_GATEUP == 35
        && A_X == BASE
        && A_SH_M == BASE + 6
        && A_SH_M < BASE + super::fused::ARG_STRIDE
);

/// Decode (`M = 1`) `256T` `S=10`/`S=5` Split-K `moe_gateup`.
/// Partials are written to `dt[MG_D_GK1]` (inside L2-persistent `d_hot_arena`)
/// and reduced barrier-free inside `+15..+17` (`fused_st_moe_router::run`).
#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    let wt = cx.wt as *const u64;
    let b = l as usize * super::MG_W_STRIDE;

    let x = cx.ap::<f32>(A_X);
    let m = cx.a64(A_M) as i32;
    let k = cx.a64(A_K) as i32;
    let sh_m = cx.a64(A_SH_M) as i32;
    let part_base = if cx.dt != 0 {
        *((cx.dt as *const u64).add(super::MG_D_GK1)) as *mut f32
    } else {
        core::ptr::null_mut()
    };

    if !cx.is_barrier_walk()
        && (x.is_null()
            || cx.a64(A_OUT) == 0
            || cx.a64(A_SCALAR_OUT) == 0
            || cx.a64(A_SH_OUT) == 0
            || part_base.is_null()
            || *wt.add(b + super::MG_W_ROUTER) == 0
            || *wt.add(b + super::MG_W_SHSCALAR) == 0
            || *wt.add(b + super::MG_W_SHG_W) == 0
            || *wt.add(b + super::MG_W_SHG_S) == 0
            || *wt.add(b + super::MG_W_SHU_W) == 0
            || *wt.add(b + super::MG_W_SHU_S) == 0
            || m != 512
            || k != 2560
            || sh_m != 640)
    {
        cuda_device::ptx_asm!("trap;");
    }
    if cx.is_barrier_walk() {
        return;
    }

    if *wt.add(b + super::MG_W_TRUNK_MXFP8) == 0 {
        super::refuse_trap();
    }
    let kk = k as usize;
    let n_r = (m as usize) * S_ROUTER;
    let n_sc = S_ROUTER;
    let n_sg = (sh_m as usize) * S_SHARED;
    let n_su = (sh_m as usize) * S_SHARED;
    let nv = n_r + n_sc + n_sg + n_su;

    // Pre-stage d_cur[0..2560] (10,240 B) into SMEM once per layer in XOR-swizzled
    // `v4` layout `swz(v) = v ^ ((v >> 3) & 7)` (`v = elem >> 2` in `0..640`):
    // 0-bank-conflict `STS.128` AND 0-bank-conflict `LDS.128` across BF16 (`sub_lane * 16`),
    // MXFP8 (`sub_lane * 32`), and v4 fallback slices with 0 extra SMEM words.
    let sh_x = cx.sh_f32(0);
    let sh_x_s = shared::cvta_generic_to_shared_u32(sh_x as *const u8);
    let n_v4 = (kk >> 2) as u32;
    let mut v = cx.tid as u32;
    while v < n_v4 {
        let (x0, x1, x2, x3) = super::ld_v4_f32(x.add((v << 2) as usize));
        let dst_v = v ^ ((v >> 3) & 7);
        super::sts_v4_f32_s(sh_x_s + (dst_v << 4), x0, x1, x2, x3);
        v += 256;
    }
    thread::sync_threads();

    let warp = thread::threadIdx_y() as usize;
    let lane = cx.tid & 31;

    let w_r = *wt.add(b + super::MG_W_ROUTER);
    let w_sc = *wt.add(b + super::MG_W_SHSCALAR);
    let w_sg = *wt.add(b + super::MG_W_SHG_W);
    let w_su = *wt.add(b + super::MG_W_SHU_W);
    let aligned32 = ((w_r | w_sc | w_sg | w_su) & 31) == 0;

    if aligned32 {
        // Stage-2 hoisted-pointer Half-Warp Paired LDG.256 (v8.u32, 1,024 B/warp) DEPTH=2:
        // zero `wt` reloads inside the wave schedule, unrolled 2-wave served path where
        // Wave 1 (`vwi1 >= 6016 > 5130`) is 100% branch-free pure MXFP8 (`sh_gate`/`sh_up`).
        let w_rp = w_r as *const u8;
        let w_scp = w_sc as *const u8;
        let w_sgp = w_sg as *const u8;
        let s_sgp = *wt.add(b + super::MG_W_SHG_S) as *const u8;
        let w_sup = w_su as *const u8;
        let s_sup = *wt.add(b + super::MG_W_SHU_S) as *const u8;

        let half = (lane >> 4) & 1; // 0 or 1
        let sub_lane = lane & 15; // 0..16
        let sc_src = ((half << 4) | (sub_lane >> 2)) as u32;
        let pair_stride = FUSED_CTAS * 16; // 6016 slices/wave (2 waves total for 11,530 slices)
        let vw_start = (warp * FUSED_CTAS + cx.bx) * 2 + half;

        if FUSED_CTAS == 376 && nv == DEC_PART_TOTAL {
            // Wave 0 (`vw_start < 6016 < 8330`): router / scalar BF16 or `sh_gate` MXFP8.
            let (wp0, sp0, is_mx0, k0_0) = resolve_gateup_slice_hoisted(
                w_rp, w_scp, w_sgp, s_sgp, w_sup, s_sup, vw_start, sub_lane,
            );
            let w8_0 = super::w_ldg_v8(wp0);
            let sc4_0 = if !sp0.is_null() { ld_wt_u32(sp0) } else { 0u32 };

            // Wave 1 (`vwi1 = vw_start + 6016 >= 6016 > 5130`): 100% pure MXFP8 (`sh_gate`/`sh_up`),
            // issued in flight BEFORE evaluating Wave 0 (full 32 KB/SM Depth-2 overlap).
            let vwi1 = vw_start + pair_stride;
            let active1 = vwi1 < DEC_PART_TOTAL;
            let (w8_1, sc4_1, k0_1) = if active1 {
                let is_up = vwi1 >= DEC_PART_SHU_OFF;
                let svw = if is_up {
                    vwi1 - DEC_PART_SHU_OFF
                } else {
                    vwi1 - DEC_PART_SHG_OFF
                };
                let row = svw / S_SHARED;
                let s = svw - row * S_SHARED;
                let k0 = s * 512;
                let (wp, sp) = if is_up {
                    (w_sup, s_sup)
                } else {
                    (w_sgp, s_sgp)
                };
                let w8 = super::w_ldg_v8(wp.add(row * 2560 + k0 + sub_lane * 32) as *const u32);
                let sc4 = if sub_lane < 4 {
                    ld_wt_u32((sp.add(row * 80 + s * 16) as *const u32).add(sub_lane))
                } else {
                    0u32
                };
                (w8, sc4, k0)
            } else {
                ((0, 0, 0, 0, 0, 0, 0, 0), 0u32, 0usize)
            };

            let csc0 = shfl_idx_u32(sc4_0, sc_src);
            let (e0, o0) = eval_gateup_slice_v8(w8_0, csc0, is_mx0, k0_0, sub_lane, sh_x_s);
            let sum0 = reduce_half_warp_pair(e0, o0);
            if sub_lane == 0 {
                *part_base.add(vw_start) = sum0;
            }

            let csc1 = shfl_idx_u32(sc4_1, sc_src);
            let (e1, o1) = if active1 {
                eval_gateup_mxfp8_v8(w8_1, csc1, k0_1, sub_lane, sh_x_s)
            } else {
                (0.0f32, 0.0f32)
            };
            let sum1 = reduce_half_warp_pair(e1, o1);
            if active1 && sub_lane == 0 {
                *part_base.add(vwi1) = sum1;
            }
            return;
        }

        let n_waves = (nv + pair_stride - 1) / pair_stride;

        macro_rules! issue_v8_slice {
            ($vw_idx:expr) => {{
                let vwi: usize = $vw_idx;
                if vwi < nv {
                    let (wp, sp, is_mx, k0) = resolve_gateup_slice_hoisted(
                        w_rp, w_scp, w_sgp, s_sgp, w_sup, s_sup, vwi, sub_lane,
                    );
                    let w8 = super::w_ldg_v8(wp);
                    let sc4 = if !sp.is_null() { ld_wt_u32(sp) } else { 0u32 };
                    (w8, sc4, is_mx, k0)
                } else {
                    ((0, 0, 0, 0, 0, 0, 0, 0), 0u32, false, 0usize)
                }
            }};
        }

        let mut p0 = issue_v8_slice!(vw_start);
        let mut p1 = if n_waves > 1 {
            issue_v8_slice!(vw_start + pair_stride)
        } else {
            ((0, 0, 0, 0, 0, 0, 0, 0), 0u32, false, 0usize)
        };

        let mut wv = 0usize;
        while wv < n_waves {
            let cur = p0;
            p0 = p1;
            if wv + 2 < n_waves {
                p1 = issue_v8_slice!(vw_start + (wv + 2) * pair_stride);
            }
            let vwi = vw_start + wv * pair_stride;
            let csc_word = shfl_idx_u32(cur.1, sc_src);
            let (acc_even, acc_odd) = if vwi < nv {
                eval_gateup_slice_v8(cur.0, csc_word, cur.2, cur.3, sub_lane, sh_x_s)
            } else {
                (0.0f32, 0.0f32)
            };
            let tot = reduce_half_warp_pair(acc_even, acc_odd);
            if vwi < nv && sub_lane == 0 {
                *part_base.add(vwi) = tot;
            }
            wv += 1;
        }
        return;
    }

    let stride = FUSED_CTAS * 8;
    let mut vw = warp * FUSED_CTAS + cx.bx;

    while vw < nv {
        if vw < n_r {
            let row = vw / S_ROUTER;
            let s = vw % S_ROUTER;
            let w = *wt.add(b + super::MG_W_ROUTER) as *const u8;
            let t = dot_bf16_256(w.add(row * kk * 2), sh_x_s, s * 256, lane);
            if lane == 0 {
                *part_base.add(DEC_PART_ROUTER_OFF + row * S_ROUTER + s) = t;
            }
        } else if vw < n_r + n_sc {
            let s = vw - n_r;
            let scalar_w = *wt.add(b + super::MG_W_SHSCALAR) as *const u8;
            let t = dot_bf16_256(scalar_w, sh_x_s, s * 256, lane);
            if lane == 0 {
                *part_base.add(DEC_PART_SCALAR_OFF + s) = t;
            }
        } else {
            let is_up = vw >= n_r + n_sc + n_sg;
            let svw = if is_up {
                vw - (n_r + n_sc + n_sg)
            } else {
                vw - (n_r + n_sc)
            };
            let row = svw / S_SHARED;
            let s = svw % S_SHARED;
            let (w_ptr, s_ptr, out_off) = if is_up {
                (
                    *wt.add(b + super::MG_W_SHU_W) as *const u8,
                    *wt.add(b + super::MG_W_SHU_S) as *const u8,
                    DEC_PART_SHU_OFF,
                )
            } else {
                (
                    *wt.add(b + super::MG_W_SHG_W) as *const u8,
                    *wt.add(b + super::MG_W_SHG_S) as *const u8,
                    DEC_PART_SHG_OFF,
                )
            };
            let groups = kk / 32;
            let t = dot_mxfp8_512(
                w_ptr.add(row * kk),
                s_ptr.add(row * groups),
                sh_x_s,
                s * 512,
                lane,
            );
            if lane == 0 {
                *part_base.add(out_off + row * S_SHARED + s) = t;
            }
        }
        vw += stride;
    }
}

const A_GU_NCTR: usize = super::fused::S_MOE_GU as usize * super::fused::ARG_STRIDE + 11;
const A_R_SLOT_MAP: usize = super::fused::S_MOE_ROUTER as usize * super::fused::ARG_STRIDE + 8;
const A_R_RW: usize = super::fused::S_MOE_ROUTER as usize * super::fused::ARG_STRIDE + 9;
const A_R_NE: usize = super::fused::S_MOE_ROUTER as usize * super::fused::ARG_STRIDE + 10;
const A_R_LOGITS: usize = super::fused::S_MOE_ROUTER as usize * super::fused::ARG_STRIDE + 21;
const SH_PART_OFF: usize = 2560;
/// Stage-5 F5 geometry & disjoint `d_moe_nctr` layout compile-time tripwires:
/// - SMEM: `sh_x[0..2560)` + `sh_part[2560..2592)` = `2,592` f32 words (`10,368 B <= 24,576 B`).
/// - Whole-row router ownership: `137 * 2 + 239 * 1 = 513` rows (`512` router + `1` scalar).
/// - Whole-pair shared ownership: `137 * 1 + 239 * 2 = 615` atomic-free pairs + `25` split pairs
///   (`250` slices across `bx in 126..376`, `30..31` slices/CTA = `98.92%` balance).
/// - 2-level folded router arrival: `18 * 20 + 16 = 376` CTAs on `d_moe_nctr` `keys 0..=19` word `+2`.
/// - Split shared pairs: `25` lines on `d_moe_nctr` `keys 21..=45` word `+2` (`max word 722 < 4,145`,
///   strictly disjoint from `moe_gu` words `+0/+1` and `moe_down` `keys 100..259` word `+0`).
const F5_TWO_R_CTAS: usize = 137;
const F5_WHOLE_SH_PAIRS: usize = F5_TWO_R_CTAS + (FUSED_CTAS - F5_TWO_R_CTAS) * 2; // 615
const F5_SPLIT_SH_PAIRS: usize = 640 - F5_WHOLE_SH_PAIRS; // 25
const F5_EXTRA_BX_START: usize = FUSED_CTAS - F5_SPLIT_SH_PAIRS * 10; // 126
const F5_NCTR_ROUTER_ROOT_KEY: usize = 19;
const F5_NCTR_SH_SPLIT_BASE_KEY: usize = 21;

const _: () = assert!(SH_PART_OFF == 2560 && SH_PART_OFF + 32 == 2592);
const _: () = assert!(SH_PART_OFF + 32 <= super::fused::ARENA_WIRED_MAX);
const _: () = assert!(F5_TWO_R_CTAS * 2 + (FUSED_CTAS - F5_TWO_R_CTAS) == 512 + 1);
const _: () = assert!(F5_WHOLE_SH_PAIRS == 615 && F5_SPLIT_SH_PAIRS == 25);
const _: () = assert!(F5_EXTRA_BX_START == 126 && FUSED_CTAS - F5_EXTRA_BX_START == 250);
const _: () = assert!(18 * 20 + 16 == FUSED_CTAS);
const _: () = assert!(
    F5_NCTR_ROUTER_ROOT_KEY < F5_NCTR_SH_SPLIT_BASE_KEY
        && (F5_NCTR_SH_SPLIT_BASE_KEY + F5_SPLIT_SH_PAIRS - 1) * 16 + 2 < 4145
);

#[inline(always)]
unsafe fn red_release_gpu_add_u64(p: *mut u64) {
    ptx_asm!(
        "red.release.gpu.global.add.u64 [%0], 1;",
        in("l") p,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn ld_acquire_gpu_u64(p: *const u64) -> u64 {
    let v: u64;
    ptx_asm!(
        "ld.acquire.gpu.global.u64 %0, [%1];",
        out("=l") v,
        in("l") p,
        clobber("memory"),
    );
    v
}

#[inline(always)]
unsafe fn ld_relaxed_gpu_u64_gu(p: *const u64) -> u64 {
    let v: u64;
    ptx_asm!(
        "ld.relaxed.gpu.global.u64 %0, [%1];",
        out("=l") v,
        in("l") p,
        clobber("memory"),
    );
    v
}

#[inline(always)]
unsafe fn st_relaxed_gpu_u64(p: *mut u64, v: u64) {
    ptx_asm!(
        "st.relaxed.gpu.global.u64 [%0], %1;",
        in("l") p,
        in("l") v,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn ld_cg_f32_gu(p: *const f32) -> f32 {
    let v: f32;
    ptx_asm!(
        "ld.global.cg.f32 %0, [%1];",
        out("=f") v,
        in("l") p,
    );
    v
}

#[inline(always)]
unsafe fn st_cg_f32_gu(p: *mut f32, v: f32) {
    ptx_asm!(
        "st.global.cg.f32 [%0], %1;",
        in("l") p,
        in("f") v,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn lds_v2_f32_gu(saddr: u32) -> (f32, f32) {
    let a: f32;
    let b: f32;
    ptx_asm!(
        "ld.shared.v2.f32 {%0,%1}, [%2];",
        out("=f") a,
        out("=f") b,
        in("r") saddr,
    );
    (a, b)
}

/// Exact ascending `s = 0..10` FP32 sum of 10 contiguous SMEM partials (`8 B`-aligned `base_s`).
#[inline(always)]
unsafe fn reduce_10_smem_asc(base_s: u32) -> f32 {
    let (p0, p1) = lds_v2_f32_gu(base_s);
    let (p2, p3) = lds_v2_f32_gu(base_s + 8);
    let (p4, p5) = lds_v2_f32_gu(base_s + 16);
    let (p6, p7) = lds_v2_f32_gu(base_s + 24);
    let (p8, p9) = lds_v2_f32_gu(base_s + 32);
    (((((((((0.0f32 + p0) + p1) + p2) + p3) + p4) + p5) + p6) + p7) + p8) + p9
}

/// Stage-5 F5 single-interval fused `moe_gateup + moe_router + quant_shared` (`0` internal grid
/// barriers, `0` spinning CTAs, `0` `d_gk1` router partials, `10,368 B <= 24,576 B` SMEM,
/// `0`-ULP exact vs `gateup_batch8_verify_pre`):
/// 1. **Whole-Row Router Ownership + Zero-Prologue Wave-0 Pre-Issue**:
///    - CTAs `0..137` (`137` CTAs) own `2` whole BF16 rows (`r_a = bx`, `r_b = 376 + bx` with
///      `512` = `w_shscalar` on CTA `136`; `warps 0..1` issue `2x w_ldg_v8`, `warps 2..7` `1x`).
///    - CTAs `137..376` (`239` CTAs) own `1` whole BF16 row (`r_a = bx` on `warps 0..4`) + `6`
///      opening MXFP8 slices of `p0` (`warps 5..7`). `100%` homogeneous warps (`0` divergence).
///    - All Wave-0 `w_ldg_v8` issue BEFORE staging `d_cur` into XOR-swizzled `sh_x[0..2560)` +
///      `bar.sync`. Whole rows reduce in exact ascending `s = 0..10` order in `sh_part[0..20)`
///      and write `1..2` final logits directly to `d_router_logits` + `d_sh_scalar`.
/// 2. **2-Level 19-Line Folded Last-CTA-Wins Router Arrival + Zero-Barrier 1-Warp `topk10`**:
///    - `tid == 0` signals `d_moe_nctr` group line `g = bx / 20` (`keys 0..=18`, word `+2`,
///      `18 x 20 + 1 x 16 = 376`, self-resetting) -> root `key 19` word `+2` (`19` arrivals,
///      self-resetting). ONLY the single last-arriving CTA broadcasts `is_router_winner` via
///      `shfl_idx(0)` to Warp 0 ONLY and runs `topk10_from_logits_1warp` (`fence.acquire.gpu`,
///      `4x ld.global.cg.v4.f32`, `0` SMEM, `0` CTA barriers) overlapped with Wave-1 DRAM RTT.
/// 3. **Whole-Pair Shared Ownership (`615/640 = 96.1%` atomic-free) + Overlapped `quant_shared`**:
///    - CTAs `0..137` own `1` whole Shared Gate+Up pair (`p0 = bx`); CTAs `137..376` own `2`
///      whole pairs (`p0 = 137 + (bx - 137)*2`, `p1 = p0 + 1`), reducing in `sh_part[10..30)`
///      disjoint from router `sh_part[0..20)` (`0` extra CTA barrier).
///    - Remaining `25` shared pairs (`615..640`, `250` slices) distribute `1` extra slice across
///      `bx in 126..376` (`30..31` slices/CTA = `98.92%` balance) on self-resetting `d_moe_nctr`
///      `keys 21..=45` word `+2` (`10` arrivals/line, ascending `s = 0..5` SwiGLU).
///    - Wave-1 MXFP8 `w_ldg_v8` issues right after Wave-0 stores, overlapping
///      `quant_shared::run_fused_from_smem` (`376` CTAs `warp 0` + `24` 30-slice CTAs `warp 1`)
///      and `topk10_from_logits_1warp` directly with Wave-1 DRAM RTT.
#[inline(always)]
pub(crate) unsafe fn run_fused_gateup_router_quant(cx: &Ctx, l: u32) {
    let wt = cx.wt as *const u64;
    let b = l as usize * super::MG_W_STRIDE;

    let x = cx.ap::<f32>(A_X);
    let m = cx.a64(A_M) as i32;
    let k = cx.a64(A_K) as i32;
    let sh_m = cx.a64(A_SH_M) as i32;
    let nctr = cx.ap::<u64>(A_GU_NCTR);
    let part_base = if cx.dt != 0 {
        *((cx.dt as *const u64).add(super::MG_D_GK1)) as *mut f32
    } else {
        core::ptr::null_mut()
    };

    if !cx.is_barrier_walk()
        && (x.is_null()
            || cx.a64(A_OUT) == 0
            || cx.a64(A_SCALAR_OUT) == 0
            || cx.a64(A_SH_OUT) == 0
            || nctr.is_null()
            || part_base.is_null()
            || cx.a64(A_R_SLOT_MAP) == 0
            || cx.a64(A_R_RW) == 0
            || cx.a64(A_R_LOGITS) == 0
            || cx.a64(A_R_NE) as i32 != 512
            || *wt.add(b + super::MG_W_ROUTER) == 0
            || *wt.add(b + super::MG_W_SHSCALAR) == 0
            || *wt.add(b + super::MG_W_SHG_W) == 0
            || *wt.add(b + super::MG_W_SHG_S) == 0
            || *wt.add(b + super::MG_W_SHU_W) == 0
            || *wt.add(b + super::MG_W_SHU_S) == 0
            || m != 512
            || k != 2560
            || sh_m != 640)
    {
        super::refuse_trap();
    }
    super::fused_st_quant_shared::validate_decode_window(cx);
    if cx.is_barrier_walk() {
        return;
    }

    if *wt.add(b + super::MG_W_TRUNK_MXFP8) == 0 {
        super::refuse_trap();
    }
    let kk = k as usize;
    let n_r = (m as usize) * S_ROUTER;
    let n_sc = S_ROUTER;
    let n_sg = (sh_m as usize) * S_SHARED;
    let n_su = (sh_m as usize) * S_SHARED;
    let nv = n_r + n_sc + n_sg + n_su;

    let warp = thread::threadIdx_y() as usize;
    let lane = cx.tid & 31;

    let w_r = *wt.add(b + super::MG_W_ROUTER);
    let w_sc = *wt.add(b + super::MG_W_SHSCALAR);
    let w_sg = *wt.add(b + super::MG_W_SHG_W);
    let s_sg = *wt.add(b + super::MG_W_SHG_S);
    let w_su = *wt.add(b + super::MG_W_SHU_W);
    let s_su = *wt.add(b + super::MG_W_SHU_S);
    let aligned32 = (((w_r | w_sc | w_sg | w_su) & 31) == 0) && (((s_sg | s_su) & 3) == 0);

    let sh_x = cx.sh_f32(0);
    let mut sh_x_s = shared::cvta_generic_to_shared_u32(sh_x as *const u8);
    let n_v4 = (kk >> 2) as u32;

    if aligned32 && FUSED_CTAS == 376 && nv == DEC_PART_TOTAL {
        // ---- Phase 1: Pre-issue Wave-0 w_ldg_v8 BEFORE staging sh_x + bar.sync ----
        {
            let w_rp = w_r as *const u8;
            let w_scp = w_sc as *const u8;
            let half = (lane >> 4) & 1;
            let sub_lane = lane & 15;
            let sc_src = ((half << 4) | (sub_lane >> 2)) as u32;
            let hw = warp * 2 + half;
            let is_two_r = cx.bx < F5_TWO_R_CTAS;
            let is_mx0 = !is_two_r && warp >= 5;
            let has_0b = is_two_r && warp < 2;

            let (wp0, sp0, k0_0) = if !is_mx0 {
                if hw < S_ROUTER {
                    let k0 = hw * 256;
                    (
                        w_rp.add(cx.bx * 5120 + (k0 + sub_lane * 16) * 2) as *const u32,
                        core::ptr::null(),
                        k0,
                    )
                } else {
                    let s = hw - S_ROUTER;
                    let k0 = s * 256;
                    let row_pb = if cx.bx == F5_TWO_R_CTAS - 1 {
                        w_scp
                    } else {
                        w_rp.add((FUSED_CTAS + cx.bx) * 5120)
                    };
                    (
                        row_pb.add((k0 + sub_lane * 16) * 2) as *const u32,
                        core::ptr::null(),
                        k0,
                    )
                }
            } else {
                let p0 = F5_TWO_R_CTAS + (cx.bx - F5_TWO_R_CTAS) * 2;
                let loc = hw - S_ROUTER; // 0..6: Gate 0..5, Up 0
                let is_up = loc >= S_SHARED;
                let s = if is_up { loc - S_SHARED } else { loc };
                let k0 = s * 512;
                let (wp_b, sp_b) = if is_up {
                    (w_su as *const u8, s_su as *const u8)
                } else {
                    (w_sg as *const u8, s_sg as *const u8)
                };
                let s_u32 = if sub_lane < 4 {
                    (sp_b.add(p0 * 80 + s * 16) as *const u32).add(sub_lane)
                } else {
                    core::ptr::null()
                };
                (
                    wp_b.add(p0 * 2560 + k0 + sub_lane * 32) as *const u32,
                    s_u32,
                    k0,
                )
            };
            let w8_0 = super::w_ldg_v8(wp0);
            let sc4_0 = if is_mx0 && sub_lane < 4 {
                ld_wt_u32(sp0)
            } else {
                0u32
            };
            let w8_0b = if has_0b {
                let row_pb = if cx.bx == F5_TWO_R_CTAS - 1 {
                    w_scp
                } else {
                    w_rp.add((FUSED_CTAS + cx.bx) * 5120)
                };
                let k0_b = (6 + hw) * 256;
                super::w_ldg_v8(row_pb.add((k0_b + sub_lane * 16) * 2) as *const u32)
            } else {
                (0, 0, 0, 0, 0, 0, 0, 0)
            };

            // Stage d_cur[0..2560] into XOR-swizzled SMEM while Wave-0 loads are in flight.
            let mut v = cx.tid as u32;
            while v < n_v4 {
                let (x0, x1, x2, x3) = super::ld_v4_f32(x.add((v << 2) as usize));
                let dst_v = v ^ ((v >> 3) & 7);
                super::sts_v4_f32_s(sh_x_s + (dst_v << 4), x0, x1, x2, x3);
                v += 256;
            }
            thread::sync_threads();

            // Wave-0 evaluation: 100% homogeneous warps (`0` intra-warp BF16/MXFP8 divergence).
            let sh_part = cx.sh_f32(SH_PART_OFF);
            if !is_mx0 {
                let (e0, o0) = eval_gateup_bf16_v8(w8_0, k0_0, sub_lane, sh_x_s);
                let sum0 = reduce_half_warp_pair(e0, o0);
                if sub_lane == 0 {
                    *sh_part.add(hw) = sum0;
                }
                if has_0b {
                    let (eb, ob) = eval_gateup_bf16_v8(w8_0b, (6 + hw) * 256, sub_lane, sh_x_s);
                    let sumb = reduce_half_warp_pair(eb, ob);
                    if sub_lane == 0 {
                        *sh_part.add(16 + hw) = sumb;
                    }
                }
            } else {
                let csc0 = shfl_idx_u32(sc4_0, sc_src);
                let (e0, o0) = eval_gateup_mxfp8_v8(w8_0, csc0, k0_0, sub_lane, sh_x_s);
                let sum0 = reduce_half_warp_pair(e0, o0);
                if sub_lane == 0 {
                    *sh_part.add(hw) = sum0;
                }
            }
            thread::sync_threads();
        }

        // Register-pressure fence: free all Wave-0 GPRs before Router arrival + Wave-1 MXFP8.
        let mut args_u = cx.args;
        let mut wt_u = cx.wt;
        let mut dt_u = cx.dt;
        let mut l_u = l;
        let mut bx_u = cx.bx as u32;
        let mut tid_u = cx.tid as u32;
        ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+l") wt_u,
            inout("+l") dt_u,
            inout("+r") l_u,
            inout("+r") bx_u,
            inout("+r") tid_u,
            inout("+r") sh_x_s,
            clobber("memory"),
        );

        let bx = bx_u as usize;
        let cx2 = Ctx {
            bx,
            tid: tid_u as usize,
            dt: dt_u,
            wt: wt_u,
            args: args_u,
            aux: 0,
        };
        let warp2 = (tid_u >> 5) as usize;
        let lane2 = (tid_u & 31) as usize;
        let half2 = (lane2 >> 4) & 1;
        let sub_lane2 = lane2 & 15;
        let sc_src2 = ((half2 << 4) | (sub_lane2 >> 2)) as u32;
        let hw2 = warp2 * 2 + half2;
        let sh_part2 = cx2.sh_f32(SH_PART_OFF);
        let sh_p_s = shared::cvta_generic_to_shared_u32(sh_part2 as *const u8);

        // ---- Phase 2A: Issue Wave-1 pure MXFP8 w_ldg_v8 FIRST (all 8 warps, hides RTT under router + quant) ----
        let (active1, is_extra1, sh_dst1, row1, loc1) = if bx < F5_TWO_R_CTAS {
            if hw2 < 10 {
                (true, false, 20 + hw2, bx, hw2)
            } else if hw2 == 10 && bx >= F5_EXTRA_BX_START {
                let e_idx = bx - F5_EXTRA_BX_START;
                (
                    true,
                    true,
                    0usize,
                    F5_WHOLE_SH_PAIRS + e_idx / 10,
                    e_idx % 10,
                )
            } else {
                (false, false, 0usize, 0usize, 0usize)
            }
        } else if hw2 < 4 {
            let p0 = F5_TWO_R_CTAS + (bx - F5_TWO_R_CTAS) * 2;
            (true, false, 16 + hw2, p0, 6 + hw2)
        } else if hw2 < 14 {
            let p1 = F5_TWO_R_CTAS + (bx - F5_TWO_R_CTAS) * 2 + 1;
            (true, false, 20 + (hw2 - 4), p1, hw2 - 4)
        } else if hw2 == 14 {
            let e_idx = bx - F5_EXTRA_BX_START;
            (
                true,
                true,
                0usize,
                F5_WHOLE_SH_PAIRS + e_idx / 10,
                e_idx % 10,
            )
        } else {
            (false, false, 0usize, 0usize, 0usize)
        };

        let (w8_1, sc4_1, k0_1) = if active1 {
            let wt2 = wt_u as *const u64;
            let b2 = l_u as usize * super::MG_W_STRIDE;
            let is_up1 = loc1 >= S_SHARED;
            let s1 = if is_up1 { loc1 - S_SHARED } else { loc1 };
            let k0 = s1 * 512;
            let (wp_b, sp_b) = if is_up1 {
                (
                    *wt2.add(b2 + super::MG_W_SHU_W) as *const u8,
                    *wt2.add(b2 + super::MG_W_SHU_S) as *const u8,
                )
            } else {
                (
                    *wt2.add(b2 + super::MG_W_SHG_W) as *const u8,
                    *wt2.add(b2 + super::MG_W_SHG_S) as *const u8,
                )
            };
            let w8 = super::w_ldg_v8(wp_b.add(row1 * 2560 + k0 + sub_lane2 * 32) as *const u32);
            let sc4 = if sub_lane2 < 4 {
                ld_wt_u32((sp_b.add(row1 * 80 + s1 * 16) as *const u32).add(sub_lane2))
            } else {
                0u32
            };
            (w8, sc4, k0)
        } else {
            ((0, 0, 0, 0, 0, 0, 0, 0), 0u32, 0usize)
        };

        // ---- Phase 2B: Whole-row router reduce + fire-and-forget `red.release` (0 ATOMG, 0 CCTL.IVALL) ----
        // `bx == 0` relaxed-polls `r_flag == FUSED_CTAS`, resets, and runs `topk10_from_logits_1warp`
        // (which emits `fence.acquire.gpu;` on winner). All other 375 CTAs never block or flush L1.
        let mut is_router_winner = 0u32;
        if warp2 == 0 {
            if tid_u == 0 {
                let logits = cx2.ap::<f32>(A_R_LOGITS);
                let acc_a = reduce_10_smem_asc(sh_p_s);
                st_cg_f32_gu(logits.add(bx), acc_a);
                if bx < F5_TWO_R_CTAS {
                    let acc_b = reduce_10_smem_asc(sh_p_s + 40);
                    if bx == F5_TWO_R_CTAS - 1 {
                        let sc_out = cx2.ap::<f32>(A_SCALAR_OUT);
                        st_cg_f32_gu(sc_out, acc_b);
                    } else {
                        st_cg_f32_gu(logits.add(FUSED_CTAS + bx), acc_b);
                    }
                }
                let nctr_p = cx2.ap::<u64>(A_GU_NCTR);
                let r_flag = nctr_p.add(F5_NCTR_ROUTER_ROOT_KEY * 16 + 2);
                red_release_gpu_add_u64(r_flag);
                if bx == 0 {
                    while ld_relaxed_gpu_u64_gu(r_flag) != FUSED_CTAS as u64 {}
                    st_relaxed_gpu_u64(r_flag, 0);
                    is_router_winner = 1u32;
                }
            }
            is_router_winner = shfl_idx_u32(is_router_winner, 0);
        }

        // ---- Phase 2C: Overlap 1-warp topk10 (1 CTA) + quant_shared (400 tiles) with Wave-1 RTT ----
        if warp2 == 0 && is_router_winner != 0 {
            super::fused_st_moe_router::topk10_from_logits_1warp(args_u, lane2 as u32);
        }
        if warp2 == 0 || (warp2 == 1 && bx < 24) {
            let x_u64 = *((args_u + A_X as u64 * 8) as *const u64);
            super::fused_st_quant_shared::run_fused_from_smem(args_u, sh_x_s, x_u64, bx_u, tid_u);
        }

        // ---- Phase 2D: Wave-1 MXFP8 evaluation + non-L1-wiping `red.release` split-pair arrival ----
        let csc1 = shfl_idx_u32(sc4_1, sc_src2);
        let (e1, o1) = if active1 {
            eval_gateup_mxfp8_v8(w8_1, csc1, k0_1, sub_lane2, sh_x_s)
        } else {
            (0.0f32, 0.0f32)
        };
        let sum1 = reduce_half_warp_pair(e1, o1);
        let mut sp_winner = false;
        if active1 && sub_lane2 == 0 {
            if is_extra1 {
                let e_idx = bx - F5_EXTRA_BX_START;
                let sp = e_idx / 10;
                let part_p = *((dt_u as *const u64).add(super::MG_D_GK1)) as *mut f32;
                st_cg_f32_gu(part_p.add(DEC_PART_SHG_OFF + e_idx), sum1);
                let nctr_p = cx2.ap::<u64>(A_GU_NCTR);
                let sp_flag = nctr_p.add((F5_NCTR_SH_SPLIT_BASE_KEY + sp) * 16 + 2);
                red_release_gpu_add_u64(sp_flag);
                sp_winner = (e_idx % 10) == 9;
            } else {
                *sh_part2.add(sh_dst1) = sum1;
            }
        }
        thread::sync_threads();

        if tid_u == 0 || (bx >= F5_TWO_R_CTAS && tid_u == 1) {
            let (pair_row, base_off_bytes) = if bx < F5_TWO_R_CTAS {
                (bx, 20u32 * 4)
            } else if tid_u == 0 {
                (F5_TWO_R_CTAS + (bx - F5_TWO_R_CTAS) * 2, 10u32 * 4)
            } else {
                (F5_TWO_R_CTAS + (bx - F5_TWO_R_CTAS) * 2 + 1, 20u32 * 4)
            };
            let b_s = sh_p_s + base_off_bytes;
            let (g0, g1) = lds_v2_f32_gu(b_s);
            let (g2, g3) = lds_v2_f32_gu(b_s + 8);
            let (g4, u0) = lds_v2_f32_gu(b_s + 16);
            let (u1, u2) = lds_v2_f32_gu(b_s + 24);
            let (u3, u4) = lds_v2_f32_gu(b_s + 32);
            let gs = ((((0.0f32 + g0) + g1) + g2) + g3) + g4;
            let us = ((((0.0f32 + u0) + u1) + u2) + u3) + u4;
            let sh_out = cx2.ap::<f32>(A_SH_OUT);
            *sh_out.add(pair_row) = gs * sigmoid(gs) * us;
        } else if sp_winner {
            let sp = (bx - F5_EXTRA_BX_START) / 10;
            let nctr_p = cx2.ap::<u64>(A_GU_NCTR);
            let sp_flag = nctr_p.add((F5_NCTR_SH_SPLIT_BASE_KEY + sp) * 16 + 2);
            while ld_relaxed_gpu_u64_gu(sp_flag) != 10 {}
            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            st_relaxed_gpu_u64(sp_flag, 0);
            let part_p = *((dt_u as *const u64).add(super::MG_D_GK1)) as *const f32;
            let p = part_p.add(DEC_PART_SHG_OFF + sp * 10);
            let gs = ((((0.0f32 + ld_cg_f32_gu(p)) + ld_cg_f32_gu(p.add(1)))
                + ld_cg_f32_gu(p.add(2)))
                + ld_cg_f32_gu(p.add(3)))
                + ld_cg_f32_gu(p.add(4));
            let us = ((((0.0f32 + ld_cg_f32_gu(p.add(5))) + ld_cg_f32_gu(p.add(6)))
                + ld_cg_f32_gu(p.add(7)))
                + ld_cg_f32_gu(p.add(8)))
                + ld_cg_f32_gu(p.add(9));
            let sh_out = cx2.ap::<f32>(A_SH_OUT);
            *sh_out.add(F5_WHOLE_SH_PAIRS + sp) = gs * sigmoid(gs) * us;
        }
        return;
    }

    let mut v = cx.tid as u32;
    while v < n_v4 {
        let (x0, x1, x2, x3) = super::ld_v4_f32(x.add((v << 2) as usize));
        let dst_v = v ^ ((v >> 3) & 7);
        super::sts_v4_f32_s(sh_x_s + (dst_v << 4), x0, x1, x2, x3);
        v += 256;
    }
    thread::sync_threads();
    let flag_router = nctr.add(2);

    let stride = FUSED_CTAS * 8;
    let mut vw = warp * FUSED_CTAS + cx.bx;
    while vw < nv {
        if vw < n_r {
            let row = vw / S_ROUTER;
            let s = vw % S_ROUTER;
            let w = *wt.add(b + super::MG_W_ROUTER) as *const u8;
            let t = dot_bf16_256(w.add(row * kk * 2), sh_x_s, s * 256, lane);
            if lane == 0 {
                *part_base.add(DEC_PART_ROUTER_OFF + row * S_ROUTER + s) = t;
            }
        } else if vw < n_r + n_sc {
            let s = vw - n_r;
            let scalar_w = *wt.add(b + super::MG_W_SHSCALAR) as *const u8;
            let t = dot_bf16_256(scalar_w, sh_x_s, s * 256, lane);
            if lane == 0 {
                *part_base.add(DEC_PART_SCALAR_OFF + s) = t;
            }
        } else {
            let is_up = vw >= n_r + n_sc + n_sg;
            let svw = if is_up {
                vw - (n_r + n_sc + n_sg)
            } else {
                vw - (n_r + n_sc)
            };
            let row = svw / S_SHARED;
            let s = svw % S_SHARED;
            let (w_ptr, s_ptr, out_off) = if is_up {
                (
                    *wt.add(b + super::MG_W_SHU_W) as *const u8,
                    *wt.add(b + super::MG_W_SHU_S) as *const u8,
                    DEC_PART_SHU_OFF,
                )
            } else {
                (
                    *wt.add(b + super::MG_W_SHG_W) as *const u8,
                    *wt.add(b + super::MG_W_SHG_S) as *const u8,
                    DEC_PART_SHG_OFF,
                )
            };
            let groups = kk / 32;
            let t = dot_mxfp8_512(
                w_ptr.add(row * kk),
                s_ptr.add(row * groups),
                sh_x_s,
                s * 512,
                lane,
            );
            if lane == 0 {
                *part_base.add(out_off + row * S_SHARED + s) = t;
            }
        }
        vw += stride;
    }
    thread::sync_threads();
    if cx.tid == 0 {
        red_release_gpu_add_u64(flag_router);
    }
    if cx.bx == 0 {
        if cx.tid == 0 {
            while ld_acquire_gpu_u64(flag_router as *const u64) != FUSED_CTAS as u64 {}
            st_relaxed_gpu_u64(flag_router, 0);
        }
        thread::sync_threads();
        super::fused_st_moe_router::reduce_and_topk10_dec_fast(cx.args, cx.dt, cx.tid as u32);
        thread::sync_threads();
        let sh_out = cx.ap::<f32>(A_SH_OUT);
        let mut r = cx.tid;
        while r < sh_m as usize {
            let gp = part_base.add(DEC_PART_SHG_OFF + r * S_SHARED);
            let up = part_base.add(DEC_PART_SHU_OFF + r * S_SHARED);
            let gs = (((ld_cg_f32_gu(gp) + ld_cg_f32_gu(gp.add(1))) + ld_cg_f32_gu(gp.add(2)))
                + ld_cg_f32_gu(gp.add(3)))
                + ld_cg_f32_gu(gp.add(4));
            let us = (((ld_cg_f32_gu(up) + ld_cg_f32_gu(up.add(1))) + ld_cg_f32_gu(up.add(2)))
                + ld_cg_f32_gu(up.add(3)))
                + ld_cg_f32_gu(up.add(4));
            *sh_out.add(r) = gs * sigmoid(gs) * us;
            r += 256;
        }
    }
    super::fused_st_quant_shared::run(cx, l);
}

/// Stage-7 `S7-F5` (`-96` grid barriers: `B8 -48`, `B9 -48`) Unified MoE counter map in
/// `d_moe_nctr` (`keys 512..605`, strictly disjoint from `0..480` legacy/prefill/verify keys
/// and well below `d_moe_nctr` capacity `17,920` keys).
const S7_F5_CTR_BASE: usize = 512;
const S7_F5_KEY_ROUTER_ARR: usize = S7_F5_CTR_BASE + 0; // 512 (self-reset at 256)
const S7_F5_KEY_ROUTER_GEN: usize = S7_F5_CTR_BASE + 1; // 513 (monotonic my_gen)
const S7_F5_KEY_SH_ARR: usize = S7_F5_CTR_BASE + 2; // 514 (self-reset at 120)
const S7_F5_KEY_SH_GEN: usize = S7_F5_CTR_BASE + 3; // 515 (monotonic my_gen)
const S7_F5_KEY_FB_ARR1: usize = S7_F5_CTR_BASE + 88; // 600 (fallback sync 1)
const S7_F5_KEY_FB_GEN1: usize = S7_F5_CTR_BASE + 89; // 601
const S7_F5_KEY_FB_ARR2: usize = S7_F5_CTR_BASE + 90; // 602 (fallback sync 2)
const S7_F5_KEY_FB_GEN2: usize = S7_F5_CTR_BASE + 91; // 603
const S7_F5_KEY_GEN: usize = S7_F5_CTR_BASE + 92; // 604 (monotonic per-call S7-F5 gen)

const A_GU_BASE_S7: usize = super::fused::S_MOE_GU as usize * super::fused::ARG_STRIDE;
const A_GU_CODES_S7: usize = A_GU_BASE_S7 + 0;
const A_GU_SCALES_S7: usize = A_GU_BASE_S7 + 1;
const A_GU_WSC_S7: usize = A_GU_BASE_S7 + 2;
const A_GU_K_S7: usize = A_GU_BASE_S7 + 12;
const A_GU_N_S7: usize = A_GU_BASE_S7 + 13;
const A_GU_SPK_S7: usize = A_GU_BASE_S7 + 14;

const A_DN_BASE_S7: usize = super::fused::S_MOE_DOWN as usize * super::fused::ARG_STRIDE;
const A_DN_DOWN16_S7: usize = A_DN_BASE_S7 + 9;
const A_DN_FINAL_OUT_S7: usize = A_DN_BASE_S7 + 10;
const A_DN_K_S7: usize = A_DN_BASE_S7 + 12;
const A_DN_N_S7: usize = A_DN_BASE_S7 + 13;
const A_DN_SPK_S7: usize = A_DN_BASE_S7 + 14;

const A_SD_BASE_S7: usize = super::fused::S_MOE_SHDOWN as usize * super::fused::ARG_STRIDE;
const A_SD_X_S7: usize = A_SD_BASE_S7 + 2;
const A_SD_OUT_S7: usize = A_SD_BASE_S7 + 3;
const A_SD_M_S7: usize = A_SD_BASE_S7 + 4;
const A_SD_K_S7: usize = A_SD_BASE_S7 + 5;

const _: () = assert!(
    S7_F5_KEY_ROUTER_ARR == 512
        && S7_F5_KEY_ROUTER_GEN == 513
        && S7_F5_KEY_SH_ARR == 514
        && S7_F5_KEY_SH_GEN == 515
        && S7_F5_KEY_FB_ARR1 == 600
        && S7_F5_KEY_GEN == 604
        && (S7_F5_KEY_GEN + 1) * 16 <= 286_720,
    "S7-F5 unified counter map mismatch or overflow"
);

#[inline(always)]
unsafe fn st_release_gpu_u64_gu(p: *mut u64, v: u64) {
    ptx_asm!(
        "st.release.gpu.global.u64 [%0], %1;",
        in("l") p,
        in("l") v,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn atom_release_u64_gu(p: *mut u64, v: u64) -> u64 {
    let old: u64;
    ptx_asm!(
        "atom.release.gpu.global.add.u64 %0, [%1], %2;",
        out("=l") old,
        in("l") p,
        in("l") v,
        clobber("memory"),
    );
    old
}

#[inline(always)]
unsafe fn st_shared_f32_gu(saddr: u32, v: f32) {
    ptx_asm!(
        "st.shared.f32 [%0], %1;",
        in("r") saddr,
        in("f") v,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn snap_u64_ro_gu(v: u64) -> u64 {
    let out: u64;
    ptx_asm!("mov.u64 %0, %1;", out("=l") out, in("l") v, clobber("memory"));
    out
}

#[inline(always)]
unsafe fn snap_u32_ro_gu(v: u32) -> u32 {
    let out: u32;
    ptx_asm!("mov.u32 %0, %1;", out("=r") out, in("r") v, clobber("memory"));
    out
}

#[inline(always)]
unsafe fn eval_gateup_bf16_v4_u64(
    cw: (u64, u64, u64, u64),
    k0: usize,
    sub_lane: usize,
    sh_x_s: u32,
) -> (f32, f32) {
    eval_gateup_bf16_v8(
        (
            cw.0 as u32,
            (cw.0 >> 32) as u32,
            cw.1 as u32,
            (cw.1 >> 32) as u32,
            cw.2 as u32,
            (cw.2 >> 32) as u32,
            cw.3 as u32,
            (cw.3 >> 32) as u32,
        ),
        k0,
        sub_lane,
        sh_x_s,
    )
}

#[inline(always)]
unsafe fn eval_gateup_mxfp8_v4_u64(
    cw: (u64, u64, u64, u64),
    csc_word: u32,
    k0: usize,
    sub_lane: usize,
    sh_x_s: u32,
) -> (f32, f32) {
    eval_gateup_mxfp8_v8(
        (
            cw.0 as u32,
            (cw.0 >> 32) as u32,
            cw.1 as u32,
            (cw.1 >> 32) as u32,
            cw.2 as u32,
            (cw.2 >> 32) as u32,
            cw.3 as u32,
            (cw.3 >> 32) as u32,
        ),
        csc_word,
        k0,
        sub_lane,
        sh_x_s,
    )
}

/// Stage-7 `S7-F7` Wave-0 preload token (`10` GPRs `<= 12` GPRs) passed from `fused.rs` across
/// split-phase `B7` (`POST_HC_FFN`) into `run_s7_f5_unified`.
pub(crate) struct F5Wave0Preload {
    w0: (u64, u64, u64, u64),
    sc0: u32,
    valid: u32,
}

impl F5Wave0Preload {
    #[inline(always)]
    pub(crate) const fn empty() -> Self {
        Self {
            w0: (0, 0, 0, 0),
            sc0: 0,
            valid: 0,
        }
    }
}

/// Stage-7E `S7-F7` Wave-0 preloader called by `fused.rs` between `b_arrive!()` and
/// `b_wait!(2, l, POST_HC_FFN)` at `B7`. Strictly read-only on `cx`/`l` (0 traps, 0 spills):
/// pre-issues balanced `176/200` Track A (`bx < 176`: `161 x 3 + 15 x 2 = 513` BF16 router +
/// `w_shscalar` rows, handling `row == 512 -> w_sc` on `bx == 175`) and Track B (`176..376`:
/// `40 x 4 + 160 x 3 = 640` MXFP8 shared Gate/Up pairs) into registers under `B7` RTT.
#[inline(always)]
pub(crate) unsafe fn preload_f5_wave0(cx: &Ctx, l: u32) -> F5Wave0Preload {
    if cx.is_barrier_walk() || cx.wt == 0 || cx.args == 0 || FUSED_CTAS != 376 || cx.bx >= 376 {
        return F5Wave0Preload::empty();
    }
    let m = cx.a64(A_M) as i32;
    let k = cx.a64(A_K) as i32;
    let sh_m = cx.a64(A_SH_M) as i32;
    if m != 512 || k != 2560 || sh_m != 640 {
        return F5Wave0Preload::empty();
    }
    let wt = cx.wt as *const u64;
    let b = (l as usize) * super::MG_W_STRIDE;
    if *wt.add(b + super::MG_W_TRUNK_MXFP8) == 0 {
        return F5Wave0Preload::empty();
    }
    let w_r = *wt.add(b + super::MG_W_ROUTER);
    let w_sc = *wt.add(b + super::MG_W_SHSCALAR);
    let w_sg = *wt.add(b + super::MG_W_SHG_W);
    let s_sg = *wt.add(b + super::MG_W_SHG_S);
    let w_su = *wt.add(b + super::MG_W_SHU_W);
    let s_su = *wt.add(b + super::MG_W_SHU_S);
    if w_r == 0
        || w_sc == 0
        || w_sg == 0
        || s_sg == 0
        || w_su == 0
        || s_su == 0
        || (((w_r | w_sc | w_sg | w_su) & 31) != 0)
        || (((s_sg | s_su) & 3) != 0)
    {
        return F5Wave0Preload::empty();
    }

    let tid = cx.tid;
    let warp = tid >> 5;
    let lane = tid & 31;
    let half = (lane >> 4) & 1;
    let sub_lane = lane & 15;
    let hw = (warp << 1) + half;

    if cx.bx < 176 {
        let is_3row = cx.bx < 161;
        let r0 = if is_3row {
            cx.bx * 3
        } else {
            483 + (cx.bx - 161) * 2
        };
        let row = r0 + if hw < S_ROUTER { 0 } else { 1 };
        let s = if hw < S_ROUTER { hw } else { hw - S_ROUTER };
        let k0 = s * 256;
        let wp = if row == 512 {
            (w_sc as *const u8).add((k0 + sub_lane * 16) * 2) as *const u32
        } else {
            (w_r as *const u8).add(row * 5120 + (k0 + sub_lane * 16) * 2) as *const u32
        };
        let w0 = w_ldg_v4_u64_l2ef_m(wp);
        // Zero-GPR Wave-1 L2 prefetch overlapped directly with `B7` barrier RTT.
        let has_w1 = if is_3row { hw < 14 } else { hw < 4 };
        if has_w1 && (sub_lane & 3) == 0 {
            let k0_1 = if hw < 4 {
                (6 + hw) * 256
            } else {
                (hw - 4) * 256
            };
            let wp1 = if hw < 4 {
                if r0 + 1 == 512 {
                    (w_sc as *const u8).add((k0_1 + sub_lane * 16) * 2)
                } else {
                    (w_r as *const u8).add((r0 + 1) * 5120 + (k0_1 + sub_lane * 16) * 2)
                }
            } else {
                (w_r as *const u8).add((r0 + 2) * 5120 + (k0_1 + sub_lane * 16) * 2)
            };
            prefetch_l2_m(wp1);
        }
        F5Wave0Preload {
            w0,
            sc0: 0,
            valid: 1,
        }
    } else {
        let t_sh = cx.bx - 176;
        let p0 = if t_sh < 40 {
            t_sh * 4
        } else {
            160 + (t_sh - 40) * 3
        };
        let pair_off = if hw < 10 { 0 } else { 1 };
        let loc = if hw < 10 { hw } else { hw - 10 };
        let is_up = loc >= S_SHARED;
        let s = if is_up { loc - S_SHARED } else { loc };
        let row = p0 + pair_off;
        let k0 = s * 512;
        let (wp_b, sp_b) = if is_up {
            (w_su as *const u8, s_su as *const u8)
        } else {
            (w_sg as *const u8, s_sg as *const u8)
        };
        let w0 = w_ldg_v4_u64_l2ef_m(wp_b.add(row * 2560 + k0 + sub_lane * 32) as *const u32);
        let sc0 = if sub_lane < 4 {
            ld_wt_u32_l2el((sp_b.add(row * 80 + s * 16) as *const u32).add(sub_lane))
        } else {
            0u32
        };
        // Zero-GPR Wave-1 & Wave-2 L2 prefetches overlapped directly with `B7` barrier RTT.
        let n_slices = if t_sh < 40 { 40usize } else { 30usize };
        if (sub_lane & 3) == 0 {
            let idx1 = 16 + hw;
            if idx1 < n_slices {
                let pair_off1 = ((idx1 as u32 * 6_554) >> 16) as usize;
                let loc1 = idx1 - pair_off1 * 10;
                let is_up1 = loc1 >= S_SHARED;
                let s1 = if is_up1 { loc1 - S_SHARED } else { loc1 };
                let row1 = p0 + pair_off1;
                let (wp1_b, sp1_b) = if is_up1 {
                    (w_su as *const u8, s_su as *const u8)
                } else {
                    (w_sg as *const u8, s_sg as *const u8)
                };
                prefetch_l2_m(wp1_b.add(row1 * 2560 + s1 * 512 + sub_lane * 32));
                if sub_lane == 0 {
                    prefetch_l2_evict_last_m(sp1_b.add(row1 * 80 + s1 * 16));
                }
            }
            let idx2 = 32 + hw;
            if n_slices > 32 && idx2 < n_slices {
                let pair_off2 = ((idx2 as u32 * 6_554) >> 16) as usize;
                let loc2 = idx2 - pair_off2 * 10;
                let is_up2 = loc2 >= S_SHARED;
                let s2 = if is_up2 { loc2 - S_SHARED } else { loc2 };
                let row2 = p0 + pair_off2;
                let (wp2_b, sp2_b) = if is_up2 {
                    (w_su as *const u8, s_su as *const u8)
                } else {
                    (w_sg as *const u8, s_sg as *const u8)
                };
                prefetch_l2_m(wp2_b.add(row2 * 2560 + s2 * 512 + sub_lane * 32));
                if sub_lane == 0 {
                    prefetch_l2_evict_last_m(sp2_b.add(row2 * 80 + s2 * 16));
                }
            }
        }
        F5Wave0Preload { w0, sc0, valid: 1 }
    }
}

/// Stage-7E Phase-1 Track A (`bx in 0..176`): balanced `161 x 3 + 15 x 2 = 513` BF16 rows
/// (`512` router rows + `row 512 = w_shscalar` on `bx == 175`) + `quant_shared` `m_blk == 0`
/// (`tiles 0..40`, `bx < 40 && warp == 0`), reusing dead `sh_x[0..30]` after `bar.sync`
/// (`10,240 B` peak SMEM). The 176th arriver runs 1-warp `topk10_from_logits_1warp`,
/// CTA-barriers, and publishes `KEY_ROUTER_GEN = my_gen`.
#[inline(always)]
unsafe fn s7_f5_phase1_track_a(
    args_u: u64,
    wt_u: u64,
    l_u: u32,
    bx_u: u32,
    tid_u: u32,
    sh_x_s: u32,
    my_gen: u64,
    preload: F5Wave0Preload,
) {
    let bx = bx_u as usize;
    let is_3row = bx < 161;
    let r0 = if is_3row {
        bx * 3
    } else {
        483 + (bx - 161) * 2
    };
    let tid = tid_u as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let half = (lane >> 4) & 1;
    let sub_lane = lane & 15;
    let hw = (warp << 1) + half;

    let wt = wt_u as *const u64;
    let b = (l_u as usize) * super::MG_W_STRIDE;
    let w_rp = *wt.add(b + super::MG_W_ROUTER) as *const u8;
    let w_scp = *wt.add(b + super::MG_W_SHSCALAR) as *const u8;

    let s0 = if hw < S_ROUTER { hw } else { hw - S_ROUTER };
    let k0_0 = s0 * 256;
    let w0_a = if preload.valid != 0 {
        preload.w0
    } else {
        let row0 = r0 + if hw < S_ROUTER { 0 } else { 1 };
        let wp0 = if row0 == 512 {
            w_scp.add((k0_0 + sub_lane * 16) * 2) as *const u32
        } else {
            w_rp.add(row0 * 5120 + (k0_0 + sub_lane * 16) * 2) as *const u32
        };
        w_ldg_v4_u64_l2ef_m(wp0)
    };

    // Stage `d_cur[0..2560]` into XOR-swizzled `sh_x` (`10,240 B`) under Wave-0 RTT.
    let x = super::arg_u64(args_u, A_X) as *const f32;
    let mut v = tid_u;
    while v < 640 {
        let (x0, x1, x2, x3) = super::ld_v4_f32(x.add((v << 2) as usize));
        let dst_v = v ^ ((v >> 3) & 7);
        super::sts_v4_f32_s(sh_x_s + (dst_v << 4), x0, x1, x2, x3);
        v += 256;
    }
    thread::sync_threads();

    // Issue Wave-1 (`r0 + 1` slices 6..10 on `hw < 4`, plus `r0 + 2` slices 0..10 on `is_3row, hw 4..14`).
    let has_w1 = if is_3row { hw < 14 } else { hw < 4 };
    let k0_1 = if hw < 4 {
        (6 + hw) * 256
    } else {
        (hw - 4) * 256
    };
    let w1_a = if has_w1 {
        let wp1 = if hw < 4 {
            if r0 + 1 == 512 {
                w_scp.add((k0_1 + sub_lane * 16) * 2) as *const u32
            } else {
                w_rp.add((r0 + 1) * 5120 + (k0_1 + sub_lane * 16) * 2) as *const u32
            }
        } else {
            w_rp.add((r0 + 2) * 5120 + (k0_1 + sub_lane * 16) * 2) as *const u32
        };
        w_ldg_v4_u64_l2ef_m(wp1)
    } else {
        (0, 0, 0, 0)
    };

    // Overlap `quant_shared` (`tiles 0..40`, `m_blk == 0` only) directly with Wave-1 DRAM RTT.
    if bx < 40 && warp == 0 {
        let x_u64 = super::arg_u64(args_u, A_X);
        super::fused_st_quant_shared::run_fused_from_smem(args_u, sh_x_s, x_u64, bx_u, tid_u);
    }

    // Evaluate Wave-0 and Wave-1 into registers (`sh_x` remains read-only until `sync_threads()`).
    let (e0, o0) = eval_gateup_bf16_v4_u64(w0_a, k0_0, sub_lane, sh_x_s);
    let sum0 = reduce_half_warp_pair(e0, o0);
    let sum1 = if has_w1 {
        let (e1, o1) = eval_gateup_bf16_v4_u64(w1_a, k0_1, sub_lane, sh_x_s);
        reduce_half_warp_pair(e1, o1)
    } else {
        0.0f32
    };
    thread::sync_threads();

    // `sh_x` is now dead (`run_fused_from_smem` also ordered CTA-wide): reuse `sh_x[0..30]` (`120 B`).
    if sub_lane == 0 {
        st_shared_f32_gu(sh_x_s + ((hw as u32) << 2), sum0);
        if has_w1 {
            st_shared_f32_gu(sh_x_s + (((16 + hw) as u32) << 2), sum1);
        }
    }
    thread::sync_threads();

    let nctr = super::arg_u64(args_u, A_GU_NCTR) as *mut u64;
    let mut is_router_winner = 0u32;
    if warp == 0 {
        if tid_u == 0 {
            let logits = super::arg_u64(args_u, A_R_LOGITS) as *mut f32;
            st_cg_f32_gu(logits.add(r0), reduce_10_smem_asc(sh_x_s));
            if r0 + 1 == 512 {
                let sc_out = super::arg_u64(args_u, A_SCALAR_OUT) as *mut f32;
                st_cg_f32_gu(sc_out, reduce_10_smem_asc(sh_x_s + 40));
            } else {
                st_cg_f32_gu(logits.add(r0 + 1), reduce_10_smem_asc(sh_x_s + 40));
            }
            if is_3row {
                st_cg_f32_gu(logits.add(r0 + 2), reduce_10_smem_asc(sh_x_s + 80));
            }
            let arr_p = nctr.add(S7_F5_KEY_ROUTER_ARR * 16);
            let old = atom_release_u64_gu(arr_p, 1);
            if old + 1 == 176 {
                ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                st_relaxed_gpu_u64(arr_p, 0);
                is_router_winner = 1u32;
            }
        }
        is_router_winner = shfl_idx_u32(is_router_winner, 0);
        if is_router_winner != 0 {
            super::fused_st_moe_router::topk10_from_logits_1warp(args_u, lane as u32);
        }
    }
    // CTA-scoped barrier guarantees all 10 lanes' `d_slot`/`d_rweights` stores from
    // `topk10_from_logits_1warp` happen-before `tid_u == 0` publishes `KEY_ROUTER_GEN`.
    thread::sync_threads();
    if tid_u == 0 && is_router_winner != 0 {
        st_release_gpu_u64_gu(nctr.add(S7_F5_KEY_ROUTER_GEN * 16), my_gen);
    }
}

/// Stage-7E Phase-1 Track B (`bx in 176..376`): balanced atomic-free whole-pair Shared Gate+Up
/// (`40 x 4 + 160 x 3 = 640` pairs, `0` split pairs, `0` `d_gk1` traffic, `10,240 B` peak SMEM).
/// Runs 2-3 Depth=2 MXFP8 `w_ldg_v4_u64` waves (skipping Wave 2 on `160` 3-pair CTAs), writes
/// `d_sh_m[p0..p0+n_pairs]` via `st_cg_f32_gu`, and publishes `KEY_SH_GEN = my_gen` on the 200th
/// Track B arrival.
#[inline(always)]
unsafe fn s7_f5_phase1_track_b(
    args_u: u64,
    wt_u: u64,
    l_u: u32,
    bx_u: u32,
    tid_u: u32,
    sh_x_s: u32,
    my_gen: u64,
    preload: F5Wave0Preload,
) {
    let t_sh = (bx_u - 176) as usize;
    let n_pairs = if t_sh < 40 { 4usize } else { 3usize };
    let p0 = if t_sh < 40 {
        t_sh * 4
    } else {
        160 + (t_sh - 40) * 3
    };
    let n_slices = n_pairs * 10; // 40 or 30

    let tid = tid_u as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let half = (lane >> 4) & 1;
    let sub_lane = lane & 15;
    let sc_src = ((half << 4) | (sub_lane >> 2)) as u32;
    let hw = (warp << 1) + half;

    let wt = wt_u as *const u64;
    let b = (l_u as usize) * super::MG_W_STRIDE;
    let w_sg = *wt.add(b + super::MG_W_SHG_W) as *const u8;
    let s_sg = *wt.add(b + super::MG_W_SHG_S) as *const u8;
    let w_su = *wt.add(b + super::MG_W_SHU_W) as *const u8;
    let s_su = *wt.add(b + super::MG_W_SHU_S) as *const u8;

    macro_rules! load_tb_wave {
        ($w_idx:expr) => {{
            let idx = ($w_idx) * 16 + hw;
            if idx < n_slices {
                let pair_off = ((idx as u32 * 6_554) >> 16) as usize;
                let loc = idx - pair_off * 10;
                let is_up = loc >= S_SHARED;
                let s = if is_up { loc - S_SHARED } else { loc };
                let row = p0 + pair_off;
                let k0 = s * 512;
                let (wp_b, sp_b) = if is_up { (w_su, s_su) } else { (w_sg, s_sg) };
                let w = super::w_ldg_v4_u64(
                    wp_b.add(row * 2560 + k0 + sub_lane * 32) as *const u32,
                );
                let sc = if sub_lane < 4 {
                    ld_wt_u32_l2el((sp_b.add(row * 80 + s * 16) as *const u32).add(sub_lane))
                } else {
                    0u32
                };
                (w, sc, k0, true)
            } else {
                ((0u64, 0u64, 0u64, 0u64), 0u32, 0usize, false)
            }
        }};
    }

    let loc0 = if hw < 10 { hw } else { hw - 10 };
    let k0_0 = (if loc0 >= S_SHARED { loc0 - S_SHARED } else { loc0 }) * 512;
    let (w0, sc0) = if preload.valid != 0 {
        (preload.w0, preload.sc0)
    } else {
        let (w, sc, _, _) = load_tb_wave!(0usize);
        (w, sc)
    };

    // Stage `d_cur[0..2560]` into XOR-swizzled `sh_x` (`10,240 B`) under Wave-0 RTT.
    let x = super::arg_u64(args_u, A_X) as *const f32;
    let mut v = tid_u;
    while v < 640 {
        let (x0, x1, x2, x3) = super::ld_v4_f32(x.add((v << 2) as usize));
        let dst_v = v ^ ((v >> 3) & 7);
        super::sts_v4_f32_s(sh_x_s + (dst_v << 4), x0, x1, x2, x3);
        v += 256;
    }
    if preload.valid == 0 && n_slices > 32 && (sub_lane & 3) == 0 {
        let idx2 = 32 + hw;
        if idx2 < n_slices {
            let pair_off2 = ((idx2 as u32 * 6_554) >> 16) as usize;
            let loc2 = idx2 - pair_off2 * 10;
            let is_up2 = loc2 >= S_SHARED;
            let s2 = if is_up2 { loc2 - S_SHARED } else { loc2 };
            let row2 = p0 + pair_off2;
            let (wp2_b, sp2_b) = if is_up2 { (w_su, s_su) } else { (w_sg, s_sg) };
            prefetch_l2_m(wp2_b.add(row2 * 2560 + s2 * 512 + sub_lane * 32));
            if sub_lane == 0 {
                prefetch_l2_evict_last_m(sp2_b.add(row2 * 80 + s2 * 16));
            }
        }
    }
    thread::sync_threads();

    // Depth=2 pipelined MXFP8 evaluation across 2-3 waves (100% warp-homogeneous; `n_slices` is even).
    let (w1, sc1, k0_1, act1) = load_tb_wave!(1usize);
    let csc0 = shfl_idx_u32(sc0, sc_src);
    let (e0, o0) = eval_gateup_mxfp8_v4_u64(w0, csc0, k0_0, sub_lane, sh_x_s);
    let sum0 = reduce_half_warp_pair(e0, o0);

    let (w2, sc2, k0_2, act2) = if n_slices > 32 {
        load_tb_wave!(2usize)
    } else {
        ((0u64, 0u64, 0u64, 0u64), 0u32, 0usize, false)
    };
    let csc1 = shfl_idx_u32(sc1, sc_src);
    let sum1 = if act1 {
        let (e1, o1) = eval_gateup_mxfp8_v4_u64(w1, csc1, k0_1, sub_lane, sh_x_s);
        reduce_half_warp_pair(e1, o1)
    } else {
        0.0f32
    };

    let sum2 = if n_slices > 32 {
        let csc2 = shfl_idx_u32(sc2, sc_src);
        if act2 {
            let (e2, o2) = eval_gateup_mxfp8_v4_u64(w2, csc2, k0_2, sub_lane, sh_x_s);
            reduce_half_warp_pair(e2, o2)
        } else {
            0.0f32
        }
    } else {
        0.0f32
    };
    thread::sync_threads();

    // `sh_x` is dead: reuse `sh_x[0..40]` (`160 B`) for per-pair ascending SwiGLU reduction.
    if sub_lane == 0 {
        st_shared_f32_gu(sh_x_s + ((hw as u32) << 2), sum0);
        if act1 {
            st_shared_f32_gu(sh_x_s + (((16 + hw) as u32) << 2), sum1);
        }
        if act2 {
            st_shared_f32_gu(sh_x_s + (((32 + hw) as u32) << 2), sum2);
        }
    }
    thread::sync_threads();

    if tid < n_pairs {
        let b_s = sh_x_s + ((tid * 10) as u32) * 4;
        let (g0, g1) = lds_v2_f32_gu(b_s);
        let (g2, g3) = lds_v2_f32_gu(b_s + 8);
        let (g4, u0) = lds_v2_f32_gu(b_s + 16);
        let (u1, u2) = lds_v2_f32_gu(b_s + 24);
        let (u3, u4) = lds_v2_f32_gu(b_s + 32);
        let gs = ((((0.0f32 + g0) + g1) + g2) + g3) + g4;
        let us = ((((0.0f32 + u0) + u1) + u2) + u3) + u4;
        let sh_out = super::arg_u64(args_u, A_SH_OUT) as *mut f32;
        st_cg_f32_gu(sh_out.add(p0 + tid), gs * sigmoid(gs) * us);
    }
    thread::sync_threads();

    if tid_u == 0 {
        let nctr = super::arg_u64(args_u, A_GU_NCTR) as *mut u64;
        let arr_p = nctr.add(S7_F5_KEY_SH_ARR * 16);
        let old = atom_release_u64_gu(arr_p, 1);
        if old + 1 == 200 {
            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            st_relaxed_gpu_u64(arr_p, 0);
            st_release_gpu_u64_gu(nctr.add(S7_F5_KEY_SH_GEN * 16), my_gen);
        }
    }
}

/// Internal `FUSED_CTAS`-CTA barrier on disjoint `d_moe_nctr` keys used ONLY by the non-production
/// fallback arm of `run_s7_f5_unified` (guarantees synthetic/NVFP4 tests work without `B8`/`B9`).
#[inline(always)]
unsafe fn s7_f5_fallback_sync(
    nctr: *mut u64,
    tid_u: u32,
    arr_key: usize,
    gen_key: usize,
    my_gen: u64,
    bump_global_gen: bool,
) {
    thread::sync_threads();
    if tid_u == 0 {
        let arr_p = nctr.add(arr_key * 16);
        let gen_p = nctr.add(gen_key * 16);
        let old = atom_release_u64_gu(arr_p, 1);
        if old + 1 == FUSED_CTAS as u64 {
            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            st_relaxed_gpu_u64(arr_p, 0);
            if bump_global_gen {
                atom_release_u64_gu(nctr.add(S7_F5_KEY_GEN * 16), 1);
            }
            st_release_gpu_u64_gu(gen_p, my_gen);
        }
        while ld_relaxed_gpu_u64_gu(gen_p as *const u64) != my_gen {}
    }
    thread::sync_threads();
    ptx_asm!("fence.acquire.gpu;", clobber("memory"));
}

/// Stage-7E `S7-F5` Unified MoE Fusion (`F5 + moe_gu + moe_shdown + moe_down` in ONE single
/// grid-barrier-free region between `B7` and `B10`, eliminating `96` grid barriers: `B8 -48`,
/// `B9 -48`, peak SMEM `<= 10,240 B <= 24,576 B`, `0`-ULP bit-exact Verify parity):
/// - **Phase 1**: Balanced `176/200` Dual-Track GateUp (`bx < 176` Track A BF16 router +
///   `quant_shared` tiles `0..40` -> `topk10` -> `KEY_ROUTER_GEN`; `bx >= 176` Track B atomic-free
///   whole-pair Shared Gate+Up -> `KEY_SH_GEN`), consuming `preload: F5Wave0Preload` across `B7`.
/// - **Phase 2 & 3 (SM-Spread Role Dispatch, `96.76%` roof eff)**:
///   - `26` CTAs (`bx >= 324 && (bx & 1) == 0`): dedicated `run_s7_f5_shdown_16` (`12 x 3 + 14 x 2`
///     = `64` tiles, `79.2 KB` max/CTA).
///   - `350` CTAs (`10` experts x `35` CTAs): `run_s7_f5_gu_expert` (`KEY_ROUTER_GEN -> KEY_EXP_GEN+e`)
///     paired with `run_s7_f5_down_expert` (`KEY_EXP_GEN+e -> KEY_TILE_ARR+t` target `51` ->
///     self-closing `finalize_tile40_s7_f5`, `80.6 KB` max combined/CTA).
#[inline(always)]
pub(crate) unsafe fn run_s7_f5_unified(cx: &Ctx, l: u32, preload: F5Wave0Preload) {
    if cx.is_barrier_walk() {
        return;
    }

    let wt = cx.wt as *const u64;
    let b = (l as usize) * super::MG_W_STRIDE;
    let x = cx.ap::<f32>(A_X);
    let m = cx.a64(A_M) as i32;
    let k = cx.a64(A_K) as i32;
    let sh_m = cx.a64(A_SH_M) as i32;
    let nctr = cx.ap::<u64>(A_GU_NCTR);

    if x.is_null()
        || cx.a64(A_OUT) == 0
        || cx.a64(A_SCALAR_OUT) == 0
        || cx.a64(A_SH_OUT) == 0
        || nctr.is_null()
        || cx.a64(A_R_SLOT_MAP) == 0
        || cx.a64(A_R_RW) == 0
        || cx.a64(A_R_LOGITS) == 0
        || cx.a64(A_R_NE) as i32 != 512
        || *wt.add(b + super::MG_W_ROUTER) == 0
        || *wt.add(b + super::MG_W_SHSCALAR) == 0
        || *wt.add(b + super::MG_W_SHG_W) == 0
        || *wt.add(b + super::MG_W_SHG_S) == 0
        || *wt.add(b + super::MG_W_SHU_W) == 0
        || *wt.add(b + super::MG_W_SHU_S) == 0
        || m != 512
        || k != 2560
        || sh_m != 640
    {
        super::refuse_trap();
    }
    super::fused_st_quant_shared::validate_decode_window(cx);

    let my_gen = ld_relaxed_gpu_u64_gu(nctr.add(S7_F5_KEY_GEN * 16) as *const u64).wrapping_add(1);

    if *wt.add(b + super::MG_W_TRUNK_MXFP8) == 0 {
        super::refuse_trap();
    }
    let w_r = *wt.add(b + super::MG_W_ROUTER);
    let w_sc = *wt.add(b + super::MG_W_SHSCALAR);
    let w_sg = *wt.add(b + super::MG_W_SHG_W);
    let s_sg = *wt.add(b + super::MG_W_SHG_S);
    let w_su = *wt.add(b + super::MG_W_SHU_W);
    let s_su = *wt.add(b + super::MG_W_SHU_S);
    let aligned32 = (((w_r | w_sc | w_sg | w_su) & 31) == 0) && (((s_sg | s_su) & 3) == 0);

    let fast_s7_f5 = aligned32
        && FUSED_CTAS == 376
        && cx.a64(A_GU_N_S7) == 640
        && cx.a64(A_GU_K_S7) == 2560
        && cx.a64(A_GU_SPK_S7) == 8
        && cx.a64(A_GU_CODES_S7) != 0
        && cx.a64(A_GU_SCALES_S7) != 0
        && cx.a64(A_GU_WSC_S7) != 0
        && cx.a64(A_DN_N_S7) == 2560
        && cx.a64(A_DN_K_S7) == 640
        && cx.a64(A_DN_SPK_S7) == 10
        && cx.a64(A_DN_DOWN16_S7) != 0
        && cx.a64(A_DN_FINAL_OUT_S7) != 0
        && cx.a64(A_SD_M_S7) == 2560
        && cx.a64(A_SD_K_S7) == 640
        && cx.a64(A_SD_X_S7) != 0
        && cx.a64(A_SD_OUT_S7) != 0
        && *wt.add(b + super::MG_W_SHD_W) != 0
        && *wt.add(b + super::MG_W_SHD_S) != 0
        && *wt.add(b + super::MG_W_T2C) != 0
        && *wt.add(b + super::MG_W_T2S) != 0
        && *wt.add(b + super::MG_W_WS2) != 0;

    if fast_s7_f5 {
        // Strictly read-only snapshots of outer kernel params so `decode_round` keeps LDC remat.
        let args_u = snap_u64_ro_gu(cx.args);
        let wt_u = snap_u64_ro_gu(cx.wt);
        let dt_u = snap_u64_ro_gu(cx.dt);
        let l_u = snap_u32_ro_gu(l);
        let bx_u = snap_u32_ro_gu(cx.bx as u32);
        let tid_u = snap_u32_ro_gu(cx.tid as u32);
        let gen_u = snap_u64_ro_gu(my_gen);
        let sh_x_s = shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);

        // ---- Phase 1: Balanced 176/200 Dual-Track GateUp + Router TopK10 + Quant-Shared ----
        if bx_u < 176 {
            s7_f5_phase1_track_a(args_u, wt_u, l_u, bx_u, tid_u, sh_x_s, gen_u, preload);
        } else {
            s7_f5_phase1_track_b(args_u, wt_u, l_u, bx_u, tid_u, sh_x_s, gen_u, preload);
        }

        // ---- Phase 1 -> Phase 2 opaque register-lifetime fence ----
        let mut args2 = args_u;
        let mut wt2 = wt_u;
        let mut dt2 = dt_u;
        let mut l2 = l_u;
        let mut bx2 = bx_u;
        let mut tid2 = tid_u;
        let mut gen2 = gen_u;
        ptx_asm!(
            "",
            inout("+l") args2,
            inout("+l") wt2,
            inout("+l") dt2,
            inout("+r") l2,
            inout("+r") bx2,
            inout("+r") tid2,
            inout("+l") gen2,
            clobber("memory"),
        );
        let cx2 = Ctx {
            bx: bx2 as usize,
            tid: tid2 as usize,
            dt: dt2,
            wt: wt2,
            args: args2,
            aux: 0,
        };

        // ---- Phase 2 & 3: SM-Spread Role Dispatch (26 shdown CTAs + 350 routed expert CTAs) ----
        if bx2 >= 324 && (bx2 & 1) == 0 {
            let sd_cta = (bx2 - 324) >> 1;
            super::fused_st_moe_shdown::run_s7_f5_shdown_16(&cx2, l2, sd_cta, gen2);
        } else {
            let r_cta = if bx2 < 324 {
                bx2
            } else {
                324 + ((bx2 - 324) >> 1)
            };
            let e_u = (r_cta * 1_873) >> 16; // r_cta / 35, exact for 0..350
            let lcta_u = r_cta - e_u * 35;
            super::fused_st_moe_gu::run_s7_f5_gu_expert(&cx2, l2, e_u, lcta_u, gen2);
            thread::sync_threads();

            // ---- Phase 2 -> Phase 3 opaque register-lifetime fence ----
            let mut args3 = args2;
            let mut wt3 = wt2;
            let mut dt3 = dt2;
            let mut l3 = l2;
            let mut bx3 = bx2;
            let mut tid3 = tid2;
            let mut e3 = e_u;
            let mut lcta3 = lcta_u;
            let mut gen3 = gen2;
            ptx_asm!(
                "",
                inout("+l") args3,
                inout("+l") wt3,
                inout("+l") dt3,
                inout("+r") l3,
                inout("+r") bx3,
                inout("+r") tid3,
                inout("+r") e3,
                inout("+r") lcta3,
                inout("+l") gen3,
                clobber("memory"),
            );
            let cx3 = Ctx {
                bx: bx3 as usize,
                tid: tid3 as usize,
                dt: dt3,
                wt: wt3,
                args: args3,
                aux: 0,
            };
            super::fused_st_moe_down::run_s7_f5_down_expert(&cx3, l3, e3, lcta3, gen3);
        }
        return;
    }

    // Non-production fallback (`!trunk_mxfp8` / unaligned / synthetic shapes): preserves exact
    // 3-stage semantics without grid barriers `B8`/`B9` using disjoint internal counter barriers.
    run_fused_gateup_router_quant(cx, l);
    s7_f5_fallback_sync(nctr, cx.tid as u32, S7_F5_KEY_FB_ARR1, S7_F5_KEY_FB_GEN1, my_gen, true);
    super::fused_st_moe_gu::run(cx, l);
    s7_f5_fallback_sync(nctr, cx.tid as u32, S7_F5_KEY_FB_ARR2, S7_F5_KEY_FB_GEN2, my_gen, false);
    super::fused_st_moe_down::run(cx, l);
}

const PBASE: usize = 61 * super::fused::ARG_STRIDE;
const P_X: usize = PBASE + 0;
const P_M: usize = PBASE + 1;
const P_K: usize = PBASE + 2;
const P_OUT: usize = PBASE + 3;
pub(crate) const P_SCALAR_OUT: usize = PBASE + 4;
pub(crate) const P_SH_OUT: usize = PBASE + 5;
pub(crate) const P_SH_M: usize = PBASE + 6;
const P_X_STRIDE: usize = PBASE + 7;
const P_OUT_STRIDE: usize = PBASE + 8;
pub(crate) const P_SCALAR_STRIDE: usize = PBASE + 9;
pub(crate) const P_SH_STRIDE: usize = PBASE + 10;
pub(crate) const P_ROWS: usize = PBASE + 11;
/// Wide-`W` (`WIDE_W_ABI_CONTRACT.md` §2.2, SID 61 `+12..=16`):
/// pre-quantized input (`b.cur_e4m3`/`b.cur_sc`), fused shared SwiGLU MXFP8 output
/// (`b.sh_e4m3`/`b.sh_sc`), and `GU_FLAGS` (bit 0 = `wide_tc_sk1_fused_swiglu`).
const P_X_E4M3: usize = PBASE + 12;
const P_X_SC: usize = PBASE + 13;
const P_SH_E4M3: usize = PBASE + 14;
const P_SH_SC: usize = PBASE + 15;
pub(crate) const P_GU_FLAGS: usize = PBASE + 16;
/// Bit 1 of `P_GU_FLAGS` (`3920`): `0` (default) selects native Blackwell Tensor Core
/// verify/batch MoE (`AKS_VERIFY_TC=1`); `1` selects legacy `0-ULP` SIMT / `SPK=8`
/// verify/batch fallback (`AKS_VERIFY_SIMT_0ULP=1` or `AKS_VERIFY_TC=0`).
pub(crate) const P_GU_FLAG_VERIFY_SIMT_0ULP: u64 = 1 << 1;
const WIDE_W_MAX: i64 = 2048;

const GU_Q_LIVE_ROWS_WORD: usize = super::fused::P_MOE_GU as usize * super::fused::ARG_STRIDE + 13;
const GU_R_LIVE_ROWS_WORD: usize =
    super::fused::P_MOE_DOWN as usize * super::fused::ARG_STRIDE + 14;
const GU_B_ROW_META_PTR_WORD: usize = 93 * super::fused::ARG_STRIDE;
const GU_B_NUM_ROWS_WORD: usize = 93 * super::fused::ARG_STRIDE + 1;
const GU_V_LIVE_ROWS_DEV_WORD: usize = 94 * super::fused::ARG_STRIDE + 42;
const GU_SPEC_MODE_FLAGS_WORD: usize = 94 * super::fused::ARG_STRIDE + 50;
const GU_SPEC_FLAG_EVICT_ADAPTIVE_W: u64 = 1 << 0;

const _: () = assert!(
    PBASE == 3904
        && P_ROWS == 3915
        && P_GU_FLAGS == 3920
        && GU_Q_LIVE_ROWS_WORD == 3789
        && GU_R_LIVE_ROWS_WORD == 3854
        && GU_B_ROW_META_PTR_WORD == 5952
        && GU_B_NUM_ROWS_WORD == 5953
        && GU_V_LIVE_ROWS_DEV_WORD == 6058
        && GU_SPEC_MODE_FLAGS_WORD == 6066
);

/// Effective active row count for verify/batch `moe_gateup` (`1..=rows_u`), matching
/// `fused_st_moe_router::eff_live_rows` / `fused_st_moe_shdown::shdown_eff_live_rows` and
/// `moe_router_sh::moe_eff_live_rows_guarded`: `B_NUM_ROWS` (`5953`) is ONLY honored while
/// `B_ROW_META_PTR` (`5952`) is non-zero (`BatchDecode`), preventing stale batch width from
/// poisoning solo verify/spec/Tree-2 rounds.
#[inline(always)]
unsafe fn gu_eff_live_rows(args_u: u64, rows_u: u32) -> u32 {
    if *((args_u + GU_B_ROW_META_PTR_WORD as u64 * 8) as *const u64) != 0 {
        let b_rows = *((args_u + GU_B_NUM_ROWS_WORD as u64 * 8) as *const u64) as u32;
        if b_rows > 0 && b_rows <= rows_u {
            return b_rows;
        }
    }
    if rows_u <= super::fused::VERIFY_W as u32 {
        let r_live = *((args_u + GU_R_LIVE_ROWS_WORD as u64 * 8) as *const u64) as u32;
        let spec_flags = *((args_u + GU_SPEC_MODE_FLAGS_WORD as u64 * 8) as *const u64);
        if (spec_flags & GU_SPEC_FLAG_EVICT_ADAPTIVE_W) != 0 {
            let mut v_rows =
                *((args_u + GU_V_LIVE_ROWS_DEV_WORD as u64 * 8) as *const u64) as u32;
            ptx_asm!("", inout("+r") v_rows);
            if v_rows > 0 && v_rows <= rows_u && (r_live == 0 || r_live == v_rows) {
                return v_rows;
            }
        }
        if r_live > 0 && r_live <= rows_u {
            let mut lr = r_live;
            ptx_asm!("", inout("+r") lr);
            return lr;
        }
        let q_live = *((args_u + GU_Q_LIVE_ROWS_WORD as u64 * 8) as *const u64) as u32;
        if q_live > 0 && q_live <= rows_u {
            let mut lr = q_live;
            ptx_asm!("", inout("+r") lr);
            return lr;
        }
    }
    rows_u
}
const _: () = assert!(
    PBASE >= super::fused::S_MAX as usize * super::fused::ARG_STRIDE
        && P_GU_FLAGS < super::fused::D_BASE as usize * super::fused::ARG_STRIDE,
    "P_MOE_GATEUP sits in the [S_MAX, D_BASE) headroom, not on a base id"
);
const _: () = assert!(GRID.0 == 1 + 512 + 640);

#[inline(always)]
unsafe fn router_mma_slice(
    cx: &Ctx,
    w: *const u8,
    x_stride_bytes: u64,
    part_base: *mut f32,
    m: usize,
    kk: usize,
    s_k: usize,
    row0: usize,
    tok_base: usize,
    rows: usize,
    k_start: usize,
    k_slice: usize,
    s: usize,
    lane: u32,
) {
    let rr = (lane >> 2) as usize;
    let q = (lane & 3) as usize;
    let r0 = row0 + rr;
    let r1 = r0 + 8;
    let tok_col = tok_base + rr;
    let tok_live = tok_col < rows;
    let xp_row = if tok_live {
        cx.ap_row::<f32>(P_X, tok_col as u32, x_stride_bytes) as *const f32
    } else {
        core::ptr::null()
    };

    let mut d0 = 0.0f32;
    let mut d1 = 0.0f32;
    let mut d2 = 0.0f32;
    let mut d3 = 0.0f32;
    let mut k_cur = k_start;
    let k_end = k_start + k_slice;
    while k_cur < k_end {
        let (u0, u1, u2, u3) =
            super::nc_ldg_v4_u32(w.add(r0 * kk * 2 + (k_cur + q * 8) * 2) as *const u32);
        let (v0, v1, v2, v3) =
            super::nc_ldg_v4_u32(w.add(r1 * kk * 2 + (k_cur + q * 8) * 2) as *const u32);
        let (w0, w1, w2, w3) = quad_transpose_4x4(u0, u1, u2, u3, lane);
        let (z0, z1, z2, z3) = quad_transpose_4x4(v0, v1, v2, v3, lane);

        let (b0_lo, b1_lo, b0_hi, b1_hi) = if tok_live {
            let xp = xp_row.add(k_cur + q * 2);
            let (l0, l1) = ld_v2(xp);
            let (l8, l9) = ld_v2(xp.add(8));
            let (h0, h1) = ld_v2(xp.add(16));
            let (h8, h9) = ld_v2(xp.add(24));
            (
                cvt_rn_bf16x2(l0, l1),
                cvt_rn_bf16x2(l8, l9),
                cvt_rn_bf16x2(h0, h1),
                cvt_rn_bf16x2(h8, h9),
            )
        } else {
            (0u32, 0u32, 0u32, 0u32)
        };
        mma_m16n8k16_bf16(
            &mut d0, &mut d1, &mut d2, &mut d3, w0, z0, w1, z1, b0_lo, b1_lo,
        );
        mma_m16n8k16_bf16(
            &mut d0, &mut d1, &mut d2, &mut d3, w2, z2, w3, z3, b0_hi, b1_hi,
        );
        k_cur += 32;
    }

    let tok0 = tok_base + q * 2;
    let tok1 = tok0 + 1;
    let r_off = pre_router_off();
    if tok0 < rows {
        *part_base.add(r_off + (tok0 * m + r0) * s_k + s) = d0;
        *part_base.add(r_off + (tok0 * m + r1) * s_k + s) = d2;
    }
    if tok1 < rows {
        *part_base.add(r_off + (tok1 * m + r0) * s_k + s) = d1;
        *part_base.add(r_off + (tok1 * m + r1) * s_k + s) = d3;
    }
}

#[inline(always)]
unsafe fn quant_k32_b(
    xp_row: *const f32,
    tok_live: bool,
    k0: usize,
    crow: usize,
    lane_u32: u32,
) -> (u32, u32, u32) {
    let mut x0 = 0.0f32;
    let mut x1 = 0.0f32;
    let mut x2 = 0.0f32;
    let mut x3 = 0.0f32;
    let mut x4 = 0.0f32;
    let mut x5 = 0.0f32;
    let mut x6 = 0.0f32;
    let mut x7 = 0.0f32;
    if tok_live {
        let xp = xp_row.add(k0 + crow);
        let v0 = super::ld_v4_f32(xp);
        let v1 = super::ld_v4_f32(xp.add(16));
        x0 = v0.0;
        x1 = v0.1;
        x2 = v0.2;
        x3 = v0.3;
        x4 = v1.0;
        x5 = v1.1;
        x6 = v1.2;
        x7 = v1.3;
    }
    let mut amax = 0.0f32;
    amax = finite_abs_max(amax, x0);
    amax = finite_abs_max(amax, x1);
    amax = finite_abs_max(amax, x2);
    amax = finite_abs_max(amax, x3);
    amax = finite_abs_max(amax, x4);
    amax = finite_abs_max(amax, x5);
    amax = finite_abs_max(amax, x6);
    amax = finite_abs_max(amax, x7);
    let _ = lane_u32;
    let sh1 = warp::shuffle_xor_f32(amax, 1);
    if sh1 > amax {
        amax = sh1;
    }
    let sh2 = warp::shuffle_xor_f32(amax, 2);
    if sh2 > amax {
        amax = sh2;
    }
    let sb = super::prompt_mma::pm_ue8m0_for_e4m3(amax);
    let qsc = super::prompt_mma::pm_ue8m0_inv(sb);
    let b0 = (super::prompt_mma::pm_cvt_e4m3x2(scale_finite(x0, qsc), scale_finite(x1, qsc))
        as u32)
        | ((super::prompt_mma::pm_cvt_e4m3x2(scale_finite(x2, qsc), scale_finite(x3, qsc)) as u32)
            << 16);
    let b1 = (super::prompt_mma::pm_cvt_e4m3x2(scale_finite(x4, qsc), scale_finite(x5, qsc))
        as u32)
        | ((super::prompt_mma::pm_cvt_e4m3x2(scale_finite(x6, qsc), scale_finite(x7, qsc)) as u32)
            << 16);
    (b0, b1, sb as u32)
}

#[inline(always)]
unsafe fn shared_gu_mma_slice(
    cx: &Ctx,
    wt: *const u64,
    b: usize,
    x_stride_bytes: u64,
    part_base: *mut f32,
    m: usize,
    sh_m: usize,
    kk: usize,
    s_k: usize,
    row0: usize,
    tok_base: usize,
    rows: usize,
    k_start: usize,
    k_slice: usize,
    s: usize,
    lane: u32,
) {
    let groups = kk / 32;
    let rr = (lane >> 2) as usize;
    let q = (lane & 3) as usize;
    let crow = q * 4;
    let r0 = row0 + rr;
    let r1 = r0 + 8;

    let sfa_rr = (((lane & 1) << 3) | (lane >> 2)) as usize;
    let sfa_lo = sfa_rr & 15;
    let sfa_hi = if sfa_lo + 4 < 16 { sfa_lo + 4 } else { sfa_lo };
    let r_sfa0 = row0 + sfa_lo;
    let r_sfa1 = row0 + sfa_hi;

    let tok_col = tok_base + rr;
    let tok_live = tok_col < rows;
    let xp_row = if tok_live {
        cx.ap_row::<f32>(P_X, tok_col as u32, x_stride_bytes) as *const f32
    } else {
        core::ptr::null()
    };

    let mut dg0 = 0.0f32;
    let mut dg1 = 0.0f32;
    let mut dg2 = 0.0f32;
    let mut dg3 = 0.0f32;
    let mut du0 = 0.0f32;
    let mut du1 = 0.0f32;
    let mut du2 = 0.0f32;
    let mut du3 = 0.0f32;

    let mut k_cur = k_start;
    let k_end = k_start + k_slice;
    while k_cur < k_end {
        let g = k_cur / 32;
        let (b0_a, b1_a, sfb_a) = quant_k32_b(xp_row, tok_live, k_cur, crow, lane);
        let (b0_b, b1_b, sfb_b) = quant_k32_b(xp_row, tok_live, k_cur + 32, crow, lane);

        // Gate weights (k64 = 2 x m16n8k32 steps via ld.global.nc.v4.u32 + 4x4 transpose).
        {
            let wg = *wt.add(b + super::MG_W_SHG_W) as *const u8;
            let sg = *wt.add(b + super::MG_W_SHG_S) as *const u8;
            let (gu0, gu1, gu2, gu3) =
                super::nc_ldg_v4_u32(wg.add(r0 * kk + k_cur + q * 16) as *const u32);
            let (gv0, gv1, gv2, gv3) =
                super::nc_ldg_v4_u32(wg.add(r1 * kk + k_cur + q * 16) as *const u32);
            let (gw0, gw1, gw2, gw3) = quad_transpose_4x4(gu0, gu1, gu2, gu3, lane);
            let (gz0, gz1, gz2, gz3) = quad_transpose_4x4(gv0, gv1, gv2, gv3, lane);
            let sf_ga = (ld_wt_u8(sg.add(r_sfa0 * groups + g)) as u32)
                | ((ld_wt_u8(sg.add(r_sfa1 * groups + g)) as u32) << 8);
            let sf_gb = (ld_wt_u8(sg.add(r_sfa0 * groups + g + 1)) as u32)
                | ((ld_wt_u8(sg.add(r_sfa1 * groups + g + 1)) as u32) << 8);
            super::mma_m16n8k32_e4m3(
                &mut dg0, &mut dg1, &mut dg2, &mut dg3, gw0, gz0, gw1, gz1, b0_a, b1_a, sf_ga,
                sfb_a,
            );
            super::mma_m16n8k32_e4m3(
                &mut dg0, &mut dg1, &mut dg2, &mut dg3, gw2, gz2, gw3, gz3, b0_b, b1_b, sf_gb,
                sfb_b,
            );
        }

        // Up weights reusing identical B activation fragments `(b0_{a,b}, b1_{a,b}, sfb_{a,b})`.
        {
            let wu = *wt.add(b + super::MG_W_SHU_W) as *const u8;
            let su = *wt.add(b + super::MG_W_SHU_S) as *const u8;
            let (uu0, uu1, uu2, uu3) =
                super::nc_ldg_v4_u32(wu.add(r0 * kk + k_cur + q * 16) as *const u32);
            let (uv0, uv1, uv2, uv3) =
                super::nc_ldg_v4_u32(wu.add(r1 * kk + k_cur + q * 16) as *const u32);
            let (uw0, uw1, uw2, uw3) = quad_transpose_4x4(uu0, uu1, uu2, uu3, lane);
            let (uz0, uz1, uz2, uz3) = quad_transpose_4x4(uv0, uv1, uv2, uv3, lane);
            let sf_ua = (ld_wt_u8(su.add(r_sfa0 * groups + g)) as u32)
                | ((ld_wt_u8(su.add(r_sfa1 * groups + g)) as u32) << 8);
            let sf_ub = (ld_wt_u8(su.add(r_sfa0 * groups + g + 1)) as u32)
                | ((ld_wt_u8(su.add(r_sfa1 * groups + g + 1)) as u32) << 8);
            super::mma_m16n8k32_e4m3(
                &mut du0, &mut du1, &mut du2, &mut du3, uw0, uz0, uw1, uz1, b0_a, b1_a, sf_ua,
                sfb_a,
            );
            super::mma_m16n8k32_e4m3(
                &mut du0, &mut du1, &mut du2, &mut du3, uw2, uz2, uw3, uz3, b0_b, b1_b, sf_ub,
                sfb_b,
            );
        }

        k_cur += 64;
    }

    let tok0 = tok_base + q * 2;
    let tok1 = tok0 + 1;
    let shg_off = pre_shg_off(rows, m, s_k);
    let shu_off = pre_shu_off(rows, m, sh_m, s_k);
    if tok0 < rows {
        *part_base.add(shg_off + (tok0 * sh_m + r0) * s_k + s) = dg0;
        *part_base.add(shg_off + (tok0 * sh_m + r1) * s_k + s) = dg2;
        *part_base.add(shu_off + (tok0 * sh_m + r0) * s_k + s) = du0;
        *part_base.add(shu_off + (tok0 * sh_m + r1) * s_k + s) = du2;
    }
    if tok1 < rows {
        *part_base.add(shg_off + (tok1 * sh_m + r0) * s_k + s) = dg1;
        *part_base.add(shg_off + (tok1 * sh_m + r1) * s_k + s) = dg3;
        *part_base.add(shu_off + (tok1 * sh_m + r0) * s_k + s) = du1;
        *part_base.add(shu_off + (tok1 * sh_m + r1) * s_k + s) = du3;
    }
}

#[inline(always)]
unsafe fn scalar_8tok_slice(
    mut args_u: u64,
    wt_u: u64,
    mut dt_u: u64,
    l_u: u32,
    mut tok_base_u: u32,
    mut s_u: u32,
    mut tid_u: u32,
) {
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut a4 = 0.0f32;
    let mut a5 = 0.0f32;
    let mut a6 = 0.0f32;
    let mut a7 = 0.0f32;
    {
        let cxl = Ctx {
            bx: 0,
            tid: tid_u as usize,
            dt: dt_u,
            wt: wt_u,
            args: args_u,
            aux: 0,
        };
        let wt = wt_u as *const u64;
        let b = (l_u as usize) * super::MG_W_STRIDE;
        let scalar_w = *wt.add(b + super::MG_W_SHSCALAR) as *const u8;
        let x_stride_bytes = cxl.a64(P_X_STRIDE) * 4;
        let rows_u = cxl.a64(P_ROWS) as u32;
        let kk_u = cxl.a64(P_K) as u32;
        let sk_u = pre_split_k(rows_u as usize) as u32;
        let ks_u = kk_u / sk_u;
        let lane_u = tid_u & 31;
        let mut k_cur = s_u * ks_u;
        let k_end = k_cur + ks_u;
        while k_cur < k_end {
            let col = k_cur + (lane_u << 3);
            if col < k_end {
                let (b0, b1, b2, b3) =
                    super::nc_ldg_v4_u32(scalar_w.add((col as usize) * 2) as *const u32);
                let w0 = f32::from_bits((b0 & 0xFFFF) << 16);
                let w1 = f32::from_bits(b0 & 0xFFFF_0000);
                let w2 = f32::from_bits((b1 & 0xFFFF) << 16);
                let w3 = f32::from_bits(b1 & 0xFFFF_0000);
                let w4 = f32::from_bits((b2 & 0xFFFF) << 16);
                let w5 = f32::from_bits(b2 & 0xFFFF_0000);
                let w6 = f32::from_bits((b3 & 0xFFFF) << 16);
                let w7 = f32::from_bits(b3 & 0xFFFF_0000);
                macro_rules! dot_sc {
                    ($acc:ident, $r:expr) => {{
                        let rr = tok_base_u + $r;
                        if rr < rows_u {
                            let xr = cxl.ap_row::<f32>(P_X, rr, x_stride_bytes) as *const f32;
                            let x0 = super::ld_v4_f32(xr.add(col as usize));
                            let x1 = super::ld_v4_f32(xr.add((col + 4) as usize));
                            $acc += w0 * x0.0
                                + w1 * x0.1
                                + w2 * x0.2
                                + w3 * x0.3
                                + w4 * x1.0
                                + w5 * x1.1
                                + w6 * x1.2
                                + w7 * x1.3;
                        }
                    }};
                }
                dot_sc!(a0, 0);
                dot_sc!(a1, 1);
                dot_sc!(a2, 2);
                dot_sc!(a3, 3);
                dot_sc!(a4, 4);
                dot_sc!(a5, 5);
                dot_sc!(a6, 6);
                dot_sc!(a7, 7);
            }
            k_cur += 256;
        }
    }
    // R2 zero-spill fence: separate dot-loop live ranges (scalar_w/x_stride/w0..w7)
    // from epilogue store pointers (part_base/sc_off/m/s_k) -> kills L1145 spill.
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") dt_u,
        inout("+r") tok_base_u,
        inout("+r") s_u,
        inout("+r") tid_u,
        inout("+f") a0,
        inout("+f") a1,
        inout("+f") a2,
        inout("+f") a3,
        inout("+f") a4,
        inout("+f") a5,
        inout("+f") a6,
        inout("+f") a7,
        clobber("memory"),
    );
    let part_base = *((dt_u as *const u64).add(super::MG_D_DENSE_PART)) as *mut f32;
    let rows = *((args_u + P_ROWS as u64 * 8) as *const u64) as usize;
    let m = *((args_u + P_M as u64 * 8) as *const u64) as usize;
    let s_k = pre_split_k(rows);
    let tok_base = tok_base_u as usize;
    let s = s_u as usize;
    let lane = (tid_u & 31) as usize;
    let sc_off = pre_scalar_off(rows, m, s_k);
    macro_rules! store_sc {
        ($acc:ident, $r:expr) => {{
            let t = warp::reduce_sum_f32($acc);
            if lane == 0 && tok_base + $r < rows {
                *part_base.add(sc_off + (tok_base + $r) * s_k + s) = t;
            }
        }};
    }
    store_sc!(a0, 0);
    store_sc!(a1, 1);
    store_sc!(a2, 2);
    store_sc!(a3, 3);
    store_sc!(a4, 4);
    store_sc!(a5, 5);
    store_sc!(a6, 6);
    store_sc!(a7, 7);
}


/// Weight-once `batch8` FP32-`x` kernel for `VERIFY_W = 8` (`rows <= 8`, `trunk_mxfp8`),
/// matching `M = 1` `moe_gateup::run` (`dot_bf16_256` with `S_ROUTER = 10` and `dot_mxfp8_512`
/// with `S_SHARED = 5`) 0-ULP bit-for-bit, while zero-padding `s in 5..10` for shared gate/up.
/// Native Blackwell TC twin of `gateup_batch8_verify_pre` (default ON when
/// `P_GU_FLAGS & P_GU_FLAG_VERIFY_SIMT_0ULP == 0`):
/// - `bx in 0..160`: `32` Router M16 tiles x `5` K-slices (`512` K each) using `LDG.E.256`
///   + `mma.sync.aligned.m16n8k16` BF16 on `1x` SMEM-converted `x[0..live_u]`.
/// - `bx == 160`: exact `w_shscalar` BF16 10-slice partial write for `0..live_u`.
/// - `bx in 176..376`: `40` Shared Gate+Up M16 tiles x `5` K-slices (`512` K each) using
///   `LDG.E.256` + `mma_m16n8k32_e4m3` (`QMMA.SF`) on `1x` SMEM-quantized `x_e4m3`/`x_sc`.
/// Writes `d_dense_part` in the exact `S_ROUTER = 10` layout read by `reduce_gateup_router_pre`
/// and `reduce_gateup_sh_pre` (`0` atomics, `<= 16,384 B` Bank 0 SMEM).
#[inline(always)]
unsafe fn gateup_batch8_verify_tc_pre(
    args_u: u64,
    wt_u: u64,
    dt_u: u64,
    bx_u: u32,
    tid_u: u32,
    l_u: u32,
    rows_u: u32,
    live_u: u32,
) {
    let cx = Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt: dt_u,
        wt: wt_u,
        args: args_u,
        aux: 0,
    };
    let sh_s = (shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8) + 15) & !15;
    let part_base = *((dt_u as *const u64).add(super::MG_D_DENSE_PART)) as *mut f32;
    let wt = wt_u as *const u64;
    let b = (l_u as usize) * super::MG_W_STRIDE;
    let x_base = super::arg_u64(args_u, P_X) as *const f32;
    let rows_us = rows_u as usize;
    let s_k = S_ROUTER;
    let warp = tid_u >> 5;
    let lane = tid_u & 31;

    if bx_u < 160 {
        let tile = (bx_u * 13_108) >> 16; // bx_u / 5, exact for 0..160
        let s = bx_u - tile * 5;
        let r0 = tile << 4;
        let k_w = s * 512 + (warp << 6);
        let w_rp = *wt.add(b + super::MG_W_ROUTER) as *const u8;
        let r_l = lane >> 1;
        let h32 = lane & 1;

        let cw0 = super::w_ldg_v4_u64(
            w_rp.add(((r0 + r_l) as usize) * 5120 + ((k_w + (h32 << 4)) as usize) * 2) as *const u32,
        );
        let cw1 = super::w_ldg_v4_u64(
            w_rp.add(((r0 + r_l) as usize) * 5120 + ((k_w + 32 + (h32 << 4)) as usize) * 2)
                as *const u32,
        );

        let warp_x_s = sh_s + (warp << 10);
        let warp_w_s = sh_s + 8_192 + (warp << 10);
        let mut hk = 0u32;
        while hk < 2 {
            let mut sub = 0u32;
            while sub < 2 {
                let v_i = (sub << 5) + lane;
                let t_l = v_i >> 3;
                let k4 = v_i & 7;
                let c16 = k4 >> 1;
                let swz = c16 ^ ((t_l >> 1) & 3);
                let packed = if t_l < live_u {
                    let xp = x_base.add((t_l as usize) * 2560 + (k_w + (hk << 5) + (k4 << 2)) as usize);
                    let v = super::ld_v4_f32(xp);
                    (cvt_rn_bf16x2(v.0, v.1) as u64) | ((cvt_rn_bf16x2(v.2, v.3) as u64) << 32)
                } else {
                    0u64
                };
                st_shared_u64_gu(
                    warp_x_s + (hk << 9) + (t_l << 6) + (swz << 4) + ((k4 & 1) << 3),
                    packed,
                );
                sub += 1;
            }
            hk += 1;
        }

        let a_mat = lane >> 3;
        let a_r = (lane & 7) + ((a_mat & 1) << 3);
        let a_sw = (a_r >> 1) & 3;
        let a_off_k0 = (a_r << 6) + (((a_mat >> 1) ^ a_sw) << 4);
        let a_off_k1 = (a_r << 6) + (((2 + (a_mat >> 1)) ^ a_sw) << 4);
        let b_mat = (lane >> 3) & 1;
        let b_r = lane & 7;
        let b_sw = (b_r >> 1) & 3;
        let b_off_k0 = (b_r << 6) + ((b_mat ^ b_sw) << 4);
        let b_off_k1 = (b_r << 6) + (((2 + b_mat) ^ b_sw) << 4);
        let w_swz0 = (h32 << 1) ^ ((r_l >> 1) & 3);
        let w_swz1 = w_swz0 ^ 1;

        let mut d0 = 0.0f32;
        let mut d1 = 0.0f32;
        let mut d2 = 0.0f32;
        let mut d3 = 0.0f32;

        macro_rules! eval_r_k32 {
            ($cw:expr, $x_base_s:expr) => {{
                let dst = warp_w_s + (r_l << 6);
                sts_v2_u64_s_gu(dst + (w_swz0 << 4), $cw.0, $cw.1);
                sts_v2_u64_s_gu(dst + (w_swz1 << 4), $cw.2, $cw.3);
                ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
                {
                    let (a0, a1, a2, a3, b0, b1): (u32, u32, u32, u32, u32, u32);
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                        out("=r") a0, out("=r") a1, out("=r") a2, out("=r") a3,
                        in("r") (warp_w_s + a_off_k0),
                    );
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                        out("=r") b0, out("=r") b1,
                        in("r") (($x_base_s) + b_off_k0),
                    );
                    mma_m16n8k16_bf16(&mut d0, &mut d1, &mut d2, &mut d3, a0, a1, a2, a3, b0, b1);
                }
                {
                    let (a0, a1, a2, a3, b0, b1): (u32, u32, u32, u32, u32, u32);
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                        out("=r") a0, out("=r") a1, out("=r") a2, out("=r") a3,
                        in("r") (warp_w_s + a_off_k1),
                    );
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                        out("=r") b0, out("=r") b1,
                        in("r") (($x_base_s) + b_off_k1),
                    );
                    mma_m16n8k16_bf16(&mut d0, &mut d1, &mut d2, &mut d3, a0, a1, a2, a3, b0, b1);
                }
            }};
        }

        eval_r_k32!(cw0, warp_x_s);
        ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        eval_r_k32!(cw1, warp_x_s + 512);
        thread::sync_threads();

        let rr = lane >> 2;
        let t0 = (lane & 3) << 1;
        let w_red = sh_s + (warp << 9);
        st_shared_f32_gu(w_red + (((t0 << 4) + rr) << 2), d0);
        st_shared_f32_gu(w_red + (((t0 << 4) + rr + 8) << 2), d2);
        st_shared_f32_gu(w_red + ((((t0 + 1) << 4) + rr) << 2), d1);
        st_shared_f32_gu(w_red + ((((t0 + 1) << 4) + rr + 8) << 2), d3);
        thread::sync_threads();

        if tid_u < (live_u << 4) {
            let tok = tid_u >> 4;
            let row_l = tid_u & 15;
            let mut sum = 0.0f32;
            let mut w_i = 0u32;
            while w_i < 8 {
                sum += ld_shared_f32_gu(sh_s + (w_i << 9) + (((tok << 4) + row_l) << 2));
                w_i += 1;
            }
            let r_off = pre_router_off();
            let base = r_off + ((tok as usize) * 512 + (r0 + row_l) as usize) * s_k;
            *part_base.add(base + s as usize) = sum;
            *part_base.add(base + s as usize + 5) = 0.0f32;
        }
    } else if bx_u == 160 {
        let half = (lane >> 4) & 1;
        let sub_lane = lane & 15;
        let hw = (warp << 1) + half;
        if hw < S_ROUTER as u32 {
            let w_scp = *wt.add(b + super::MG_W_SHSCALAR) as *const u8;
            let k0 = hw * 256;
            let cw = super::w_ldg_v4_u64(
                w_scp.add(((k0 + sub_lane * 16) * 2) as usize) as *const u32,
            );
            eval_gateup_bf16_v4_u64_batch8_global(
                cw,
                x_base.add((k0 + sub_lane * 16) as usize),
                live_u,
                sub_lane,
                sh_s,
                hw,
                16,
            );
        }
        thread::sync_threads();
        if tid_u < live_u * (S_ROUTER as u32) {
            let tok = tid_u / (S_ROUTER as u32);
            let s_i = tid_u - tok * (S_ROUTER as u32);
            let sc_off = pre_scalar_off(rows_us, 512, s_k);
            *part_base.add(sc_off + (tok as usize) * s_k + s_i as usize) =
                ld_shared_f32_gu(sh_s + (((tok << 4) + s_i) << 2));
        }
    } else if bx_u >= 176 {
        let t_sh = bx_u - 176;
        let tile = (t_sh * 13_108) >> 16; // t_sh / 5, exact for 0..200
        let s = t_sh - tile * 5;
        let r0 = tile << 4;
        let k_w = s * 512 + (warp << 6);
        let g_w = k_w >> 5;
        let r_l = lane >> 1;
        let half_k = lane & 1;

        let w_sg = *wt.add(b + super::MG_W_SHG_W) as *const u8;
        let s_sg = *wt.add(b + super::MG_W_SHG_S) as *const u8;
        let w_su = *wt.add(b + super::MG_W_SHU_W) as *const u8;
        let s_su = *wt.add(b + super::MG_W_SHU_S) as *const u8;

        let cwg = super::w_ldg_v4_u64(
            w_sg.add(((r0 + r_l) as usize) * 2560 + (k_w + (half_k << 5)) as usize) as *const u32,
        );
        let scg = ld_wt_u8(s_sg.add(((r0 + r_l) as usize) * 80 + (g_w + half_k) as usize));
        let cwu = super::w_ldg_v4_u64(
            w_su.add(((r0 + r_l) as usize) * 2560 + (k_w + (half_k << 5)) as usize) as *const u32,
        );
        let scu = ld_wt_u8(s_su.add(((r0 + r_l) as usize) * 80 + (g_w + half_k) as usize));

        let warp_x_s = sh_s + (warp << 9);
        let warp_sfb_s = sh_s + 4_096 + (warp << 4);
        let warp_sfa_s = sh_s + 4_224 + (warp << 5);
        let warp_w_s = sh_s + 4_480 + (warp << 10);

        let h16 = lane >> 4;
        let in16 = lane & 12;
        let mut hk = 0u32;
        while hk < 2 {
            let mut tok = 0u32;
            while tok < 8 {
                let swz_h = h16 ^ ((tok >> 2) & 1);
                if tok < live_u {
                    let v = *x_base.add((tok as usize) * 2560 + (k_w + (hk << 5) + lane) as usize);
                    let av_bits = v.to_bits() & 0x7FFF_FFFF;
                    let amax = f32::from_bits(super::redux_max_u32(if av_bits > 0x7F80_0000 {
                        0u32
                    } else {
                        av_bits
                    }));
                    let sb = super::prompt_mma::pm_ue8m0_for_e4m3(amax);
                    let sv = scale_finite(v, super::prompt_mma::pm_ue8m0_inv(sb));
                    let nb = warp::shuffle_xor_f32(sv, 1);
                    let p2 = super::prompt_mma::pm_cvt_e4m3x2(sv, nb) as u32;
                    let p2_hi = shfl_idx_u32(p2, lane ^ 2);
                    if (lane & 3) == 0 {
                        st_shared_u32_gu(
                            warp_x_s + (hk << 8) + (tok << 5) + (swz_h << 4) + in16,
                            p2 | (p2_hi << 16),
                        );
                    }
                    if lane == 0 {
                        st_shared_u8_gu(warp_sfb_s + (hk << 3) + tok, sb);
                    }
                } else {
                    if (lane & 3) == 0 {
                        st_shared_u32_gu(
                            warp_x_s + (hk << 8) + (tok << 5) + (swz_h << 4) + in16,
                            0u32,
                        );
                    }
                    if lane == 0 {
                        st_shared_u8_gu(warp_sfb_s + (hk << 3) + tok, 0u8);
                    }
                }
                tok += 1;
            }
            hk += 1;
        }
        ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));

        let rr = lane >> 2;
        let sfa_lo = (((lane & 1) << 3) | rr) & 15;
        let sfa_hi = if sfa_lo + 4 < 16 { sfa_lo + 4 } else { sfa_lo };
        let a_row_ld = lane & 15;
        let a_h_ld = (lane >> 4) ^ ((a_row_ld >> 2) & 1);
        let a_ld_off = (a_row_ld << 5) + (a_h_ld << 4);
        let b_row_ld = lane & 7;
        let b_h_ld = ((lane >> 3) & 1) ^ ((b_row_ld >> 2) & 1);
        let b_ld_off = (b_row_ld << 5) + (b_h_ld << 4);
        let w_swz0 = (r_l >> 2) & 1;

        let (b0_0, b0_1, b1_0, b1_1): (u32, u32, u32, u32);
        ptx_asm!(
            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
            out("=r") b0_0, out("=r") b0_1, in("r") warp_x_s + b_ld_off,
        );
        ptx_asm!(
            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
            out("=r") b1_0, out("=r") b1_1, in("r") warp_x_s + 256 + b_ld_off,
        );
        let sfb0 = ld_shared_u8_gu(warp_sfb_s + rr);
        let sfb1 = ld_shared_u8_gu(warp_sfb_s + 8 + rr);

        let mut dg0 = 0.0f32;
        let mut dg1 = 0.0f32;
        let mut dg2 = 0.0f32;
        let mut dg3 = 0.0f32;
        let mut du0 = 0.0f32;
        let mut du1 = 0.0f32;
        let mut du2 = 0.0f32;
        let mut du3 = 0.0f32;

        macro_rules! eval_sh_proj {
            ($cw:expr, $scb:expr, $d0:ident, $d1:ident, $d2:ident, $d3:ident) => {{
                let dst = warp_w_s + (half_k << 9) + (r_l << 5);
                sts_v2_u64_s_gu(dst + (w_swz0 << 4), $cw.0, $cw.1);
                sts_v2_u64_s_gu(dst + ((w_swz0 ^ 1) << 4), $cw.2, $cw.3);
                st_shared_u8_gu(warp_sfa_s + (half_k << 4) + r_l, $scb);
                ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
                {
                    let (a0, a1, a2, a3): (u32, u32, u32, u32);
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                        out("=r") a0, out("=r") a1, out("=r") a2, out("=r") a3,
                        in("r") (warp_w_s + a_ld_off),
                    );
                    let sfa = ld_shared_u8_gu(warp_sfa_s + sfa_lo)
                        | (ld_shared_u8_gu(warp_sfa_s + sfa_hi) << 8);
                    super::mma_m16n8k32_e4m3(
                        &mut $d0, &mut $d1, &mut $d2, &mut $d3, a0, a1, a2, a3, b0_0, b0_1, sfa,
                        sfb0,
                    );
                }
                {
                    let (a0, a1, a2, a3): (u32, u32, u32, u32);
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                        out("=r") a0, out("=r") a1, out("=r") a2, out("=r") a3,
                        in("r") (warp_w_s + 512 + a_ld_off),
                    );
                    let sfa = ld_shared_u8_gu(warp_sfa_s + 16 + sfa_lo)
                        | (ld_shared_u8_gu(warp_sfa_s + 16 + sfa_hi) << 8);
                    super::mma_m16n8k32_e4m3(
                        &mut $d0, &mut $d1, &mut $d2, &mut $d3, a0, a1, a2, a3, b1_0, b1_1, sfa,
                        sfb1,
                    );
                }
            }};
        }

        eval_sh_proj!(cwg, scg, dg0, dg1, dg2, dg3);
        ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        eval_sh_proj!(cwu, scu, du0, du1, du2, du3);
        thread::sync_threads();

        let t0 = (lane & 3) << 1;
        let w_red = sh_s + (warp << 10);
        st_shared_f32_gu(w_red + (((t0 << 4) + rr) << 2), dg0);
        st_shared_f32_gu(w_red + (((t0 << 4) + rr + 8) << 2), dg2);
        st_shared_f32_gu(w_red + ((((t0 + 1) << 4) + rr) << 2), dg1);
        st_shared_f32_gu(w_red + ((((t0 + 1) << 4) + rr + 8) << 2), dg3);
        st_shared_f32_gu(w_red + 512 + (((t0 << 4) + rr) << 2), du0);
        st_shared_f32_gu(w_red + 512 + (((t0 << 4) + rr + 8) << 2), du2);
        st_shared_f32_gu(w_red + 512 + ((((t0 + 1) << 4) + rr) << 2), du1);
        st_shared_f32_gu(w_red + 512 + ((((t0 + 1) << 4) + rr + 8) << 2), du3);
        thread::sync_threads();

        let proj = tid_u >> 7;
        let tok = (tid_u >> 4) & 7;
        let row_l = tid_u & 15;
        if tok < live_u {
            let mut sum = 0.0f32;
            let mut w_i = 0u32;
            let p_off = (proj << 9) + (((tok << 4) + row_l) << 2);
            while w_i < 8 {
                sum += ld_shared_f32_gu(sh_s + (w_i << 10) + p_off);
                w_i += 1;
            }
            let out_off = if proj == 0 {
                pre_shg_off(rows_us, 512, s_k)
            } else {
                pre_shu_off(rows_us, 512, 640, s_k)
            };
            let base = out_off + ((tok as usize) * 640 + (r0 + row_l) as usize) * s_k;
            *part_base.add(base + s as usize) = sum;
            *part_base.add(base + s as usize + 5) = 0.0f32;
        }
    }
}

#[inline(always)]
unsafe fn gateup_batch8_verify_pre(
    args_u: u64,
    wt_u: u64,
    dt_u: u64,
    bx_u: u32,
    tid_u: u32,
    l_u: u32,
) {
    let mut args_u = args_u;
    let mut wt_u = wt_u;
    let mut dt_u = dt_u;
    let mut bx_u = bx_u;
    let mut tid_u = tid_u;
    let mut l_u = l_u;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") wt_u,
        inout("+l") dt_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    let cx = Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt: dt_u,
        wt: wt_u,
        args: args_u,
        aux: 0,
    };
    let wt = wt_u as *const u64;
    let b = l_u as usize * super::MG_W_STRIDE;
    let part_base = *((dt_u as *const u64).add(super::MG_D_DENSE_PART)) as *mut f32;
    let m_u = cx.a64(P_M) as u32;
    let sh_m_u = cx.a64(P_SH_M) as u32;
    let kk_u = cx.a64(P_K) as u32;
    let rows_u = cx.a64(P_ROWS) as u32;
    let live_u = gu_eff_live_rows(args_u, rows_u);
    let simt_0ulp = (cx.a64(P_GU_FLAGS) & P_GU_FLAG_VERIFY_SIMT_0ULP) != 0;
    if !simt_0ulp
        && FUSED_CTAS == 376
        && m_u == 512
        && sh_m_u == 640
        && kk_u == 2560
        && rows_u <= super::fused::VERIFY_W as u32
        && !part_base.is_null()
        && (((*wt.add(b + super::MG_W_ROUTER)
            | *wt.add(b + super::MG_W_SHSCALAR)
            | *wt.add(b + super::MG_W_SHG_W)
            | *wt.add(b + super::MG_W_SHU_W))
            & 31)
            == 0)
        && (((*wt.add(b + super::MG_W_SHG_S) | *wt.add(b + super::MG_W_SHU_S)) & 3) == 0)
    {
        gateup_batch8_verify_tc_pre(args_u, wt_u, dt_u, bx_u, tid_u, l_u, rows_u, live_u);
        return;
    }
    let x_stride_bytes = cx.a64(P_X_STRIDE) * 4;
    let m_us = m_u as usize;
    let sh_m_us = sh_m_u as usize;
    let kk = kk_u as usize;
    let rows_us = rows_u as usize;
    let live_us = live_u as usize;

    let s_k = S_ROUTER;
    let n_r = m_u * (S_ROUTER as u32);
    let n_sc = S_ROUTER as u32;
    let n_sg = sh_m_u * (S_SHARED as u32);
    let n_su = sh_m_u * (S_SHARED as u32);
    let nv = n_r + n_sc + n_sg + n_su;
    let r_off = pre_router_off();
    let sc_off = pre_scalar_off(rows_us, m_us, s_k);
    let shg_off = pre_shg_off(rows_us, m_us, s_k);
    let shu_off = pre_shu_off(rows_us, m_us, sh_m_us, s_k);

    let warp = tid_u >> 5;
    let lane = (tid_u & 31) as usize;
    let stride = (FUSED_CTAS as u32) * 8;
    let mut vw = warp * (FUSED_CTAS as u32) + bx_u;

    while vw < nv {
        if vw < n_r + n_sc {
            let is_sc = vw >= n_r;
            let (w_ptr, row, s) = if is_sc {
                (
                    *wt.add(b + super::MG_W_SHSCALAR) as *const u8,
                    0usize,
                    (vw - n_r) as usize,
                )
            } else {
                (
                    *wt.add(b + super::MG_W_ROUTER) as *const u8,
                    (vw / (S_ROUTER as u32)) as usize,
                    (vw % (S_ROUTER as u32)) as usize,
                )
            };
            let col = s * 256 + lane * 8;
            let (b0, b1, b2, b3) =
                super::nc_ldg_v4_u32(w_ptr.add(row * kk * 2 + col * 2) as *const u32);
            let w0 = f32::from_bits((b0 & 0xFFFF) << 16);
            let w1 = f32::from_bits(b0 & 0xFFFF_0000);
            let w2 = f32::from_bits((b1 & 0xFFFF) << 16);
            let w3 = f32::from_bits(b1 & 0xFFFF_0000);
            let w4 = f32::from_bits((b2 & 0xFFFF) << 16);
            let w5 = f32::from_bits(b2 & 0xFFFF_0000);
            let w6 = f32::from_bits((b3 & 0xFFFF) << 16);
            let w7 = f32::from_bits(b3 & 0xFFFF_0000);

            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            let mut a2 = 0.0f32;
            let mut a3 = 0.0f32;
            macro_rules! bf16_tok {
                ($acc:ident, $r:expr) => {{
                    if $r < live_us {
                        let xr = cx.ap_row::<f32>(P_X, $r as u32, x_stride_bytes) as *const f32;
                        let x0 = super::ld_v4_f32(xr.add(col));
                        let x1 = super::ld_v4_f32(xr.add(col + 4));
                        $acc = w0 * x0.0
                            + w1 * x0.1
                            + w2 * x0.2
                            + w3 * x0.3
                            + w4 * x1.0
                            + w5 * x1.1
                            + w6 * x1.2
                            + w7 * x1.3;
                    }
                }};
            }
            macro_rules! bf16_store {
                ($acc:ident, $r:expr) => {{
                    if $r < live_us {
                        let t = warp::reduce_sum_f32($acc);
                        if lane == 0 {
                            if is_sc {
                                *part_base.add(sc_off + $r * s_k + s) = t;
                            } else {
                                *part_base.add(r_off + ($r * m_us + row) * s_k + s) = t;
                            }
                        }
                    }
                }};
            }
            // Two 4-token batches keep weight-once + 0-ULP order while cutting live LDG.128 GPRs in half.
            bf16_tok!(a0, 0);
            bf16_tok!(a1, 1);
            bf16_tok!(a2, 2);
            bf16_tok!(a3, 3);
            bf16_store!(a0, 0);
            bf16_store!(a1, 1);
            bf16_store!(a2, 2);
            bf16_store!(a3, 3);
            if live_us > 4 {
                a0 = 0.0f32;
                a1 = 0.0f32;
                a2 = 0.0f32;
                a3 = 0.0f32;
                bf16_tok!(a0, 4);
                bf16_tok!(a1, 5);
                bf16_tok!(a2, 6);
                bf16_tok!(a3, 7);
                bf16_store!(a0, 4);
                bf16_store!(a1, 5);
                bf16_store!(a2, 6);
                bf16_store!(a3, 7);
            }
        } else {
            let is_up = vw >= n_r + n_sc + n_sg;
            let svw = if is_up {
                vw - (n_r + n_sc + n_sg)
            } else {
                vw - (n_r + n_sc)
            };
            let row = (svw / (S_SHARED as u32)) as usize;
            let s = (svw % (S_SHARED as u32)) as usize;
            let (w_ptr, s_ptr, out_off) = if is_up {
                (
                    *wt.add(b + super::MG_W_SHU_W) as *const u8,
                    *wt.add(b + super::MG_W_SHU_S) as *const u8,
                    shu_off,
                )
            } else {
                (
                    *wt.add(b + super::MG_W_SHG_W) as *const u8,
                    *wt.add(b + super::MG_W_SHG_S) as *const u8,
                    shg_off,
                )
            };
            let k0 = s * 512;
            let col = k0 + lane * 16;
            let groups = kk / 32;
            let g0 = k0 / 32;
            let sb_raw = if lane < 16 {
                ld_wt_u8(s_ptr.add(row * groups + g0 + lane)) as u32
            } else {
                0u32
            };
            let sb = shfl_idx_u32(sb_raw, (lane >> 1) as u32) as u8;
            let scl = mxfp8_scale_branchless(sb);
            let (w0, w1, w2, w3) = super::nc_ldg_v4_u32(w_ptr.add(row * kk + col) as *const u32);
            let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw(w0);
            let (f4, f5, f6, f7) = e4m3x4_to_f32x4_hw(w1);
            let (f8, f9, f10, f11) = e4m3x4_to_f32x4_hw(w2);
            let (f12, f13, f14, f15) = e4m3x4_to_f32x4_hw(w3);

            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            let mut a2 = 0.0f32;
            let mut a3 = 0.0f32;
            macro_rules! mxfp8_tok {
                ($acc:ident, $r:expr) => {{
                    if $r < live_us {
                        let xr = cx.ap_row::<f32>(P_X, $r as u32, x_stride_bytes) as *const f32;
                        let xa0 = super::ld_v4_f32(xr.add(col));
                        let xa1 = super::ld_v4_f32(xr.add(col + 4));
                        let xa2 = super::ld_v4_f32(xr.add(col + 8));
                        let xa3 = super::ld_v4_f32(xr.add(col + 12));
                        let d = f0 * xa0.0
                            + f1 * xa0.1
                            + f2 * xa0.2
                            + f3 * xa0.3
                            + f4 * xa1.0
                            + f5 * xa1.1
                            + f6 * xa1.2
                            + f7 * xa1.3
                            + f8 * xa2.0
                            + f9 * xa2.1
                            + f10 * xa2.2
                            + f11 * xa2.3
                            + f12 * xa3.0
                            + f13 * xa3.1
                            + f14 * xa3.2
                            + f15 * xa3.3;
                        $acc = scl * d;
                    }
                }};
            }
            macro_rules! mxfp8_store {
                ($acc:ident, $r:expr) => {{
                    if $r < live_us {
                        let t = warp::reduce_sum_f32($acc);
                        if lane == 0 {
                            let base = out_off + ($r * sh_m_us + row) * s_k;
                            *part_base.add(base + s) = t;
                            *part_base.add(base + s + S_SHARED) = 0.0f32;
                        }
                    }
                }};
            }
            mxfp8_tok!(a0, 0);
            mxfp8_tok!(a1, 1);
            mxfp8_tok!(a2, 2);
            mxfp8_tok!(a3, 3);
            mxfp8_store!(a0, 0);
            mxfp8_store!(a1, 1);
            mxfp8_store!(a2, 2);
            mxfp8_store!(a3, 3);
            if live_us > 4 {
                a0 = 0.0f32;
                a1 = 0.0f32;
                a2 = 0.0f32;
                a3 = 0.0f32;
                mxfp8_tok!(a0, 4);
                mxfp8_tok!(a1, 5);
                mxfp8_tok!(a2, 6);
                mxfp8_tok!(a3, 7);
                mxfp8_store!(a0, 4);
                mxfp8_store!(a1, 5);
                mxfp8_store!(a2, 6);
                mxfp8_store!(a3, 7);
            }
        }
        vw += stride;
    }
}


#[inline(always)]
unsafe fn gateup_mma_pre(args_u: u64, wt_u: u64, dt_u: u64, bx_u: u32, tid_u: u32, l_u: u32) {
    let mut args_u = args_u;
    let mut wt_u = wt_u;
    let mut dt_u = dt_u;
    let mut bx_u = bx_u;
    let mut tid_u = tid_u;
    let mut l_u = l_u;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") wt_u,
        inout("+l") dt_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    let cx = Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt: dt_u,
        wt: wt_u,
        args: args_u,
        aux: 0,
    };
    let wt = wt_u as *const u64;
    let b = l_u as usize * super::MG_W_STRIDE;
    let part_base = *((dt_u as *const u64).add(super::MG_D_DENSE_PART)) as *mut f32;
    let rows_u = cx.a64(P_ROWS) as u32;
    let m_u = cx.a64(P_M) as u32;
    let kk_u = cx.a64(P_K) as u32;
    let x_stride_bytes = cx.a64(P_X_STRIDE) * 4;
    let s_k = pre_split_k(rows_u as usize) as u32;
    let k_slice = kk_u / s_k;
    let n_octets = (rows_u + 7) / 8;

    let n_r_tiles = m_u / 16; // 32
    let n_r_items = n_r_tiles * s_k * n_octets;

    let warp = tid_u >> 5;
    let lane = tid_u & 31;
    let stride = (FUSED_CTAS as u32) * 8;
    let mut item = warp * (FUSED_CTAS as u32) + bx_u;
    while item < n_r_items {
        let oct = item % n_octets;
        let tmp = item / n_octets;
        let s = tmp % s_k;
        let tile = tmp / s_k;
        let w_router = *wt.add(b + super::MG_W_ROUTER) as *const u8;
        router_mma_slice(
            &cx,
            w_router,
            x_stride_bytes,
            part_base,
            m_u as usize,
            kk_u as usize,
            s_k as usize,
            (tile * 16) as usize,
            (oct * 8) as usize,
            rows_u as usize,
            (s * k_slice) as usize,
            k_slice as usize,
            s as usize,
            lane,
        );
        item += stride;
    }
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") wt_u,
        inout("+l") dt_u,
        inout("+r") item,
        inout("+r") l_u,
        clobber("memory"),
    );
    let cx2 = Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt: dt_u,
        wt: wt_u,
        args: args_u,
        aux: 0,
    };
    let wt2 = wt_u as *const u64;
    let b2 = l_u as usize * super::MG_W_STRIDE;
    let part2 = *((dt_u as *const u64).add(super::MG_D_DENSE_PART)) as *mut f32;
    let rows2 = cx2.a64(P_ROWS) as u32;
    let m2 = cx2.a64(P_M) as u32;
    let sh_m2 = cx2.a64(P_SH_M) as u32;
    let kk2 = cx2.a64(P_K) as u32;
    let x_sb2 = cx2.a64(P_X_STRIDE) * 4;
    let sk2 = pre_split_k(rows2 as usize) as u32;
    let ks2 = kk2 / sk2;
    let noct2 = (rows2 + 7) / 8;
    let nr2 = (m2 / 16) * sk2 * noct2;
    let ns2 = (sh_m2 / 16) * sk2 * noct2;
    while item < nr2 + ns2 {
        let sitem = item - nr2;
        let oct = sitem % noct2;
        let tmp = sitem / noct2;
        let s = tmp % sk2;
        let tile = tmp / sk2;
        shared_gu_mma_slice(
            &cx2,
            wt2,
            b2,
            x_sb2,
            part2,
            m2 as usize,
            sh_m2 as usize,
            kk2 as usize,
            sk2 as usize,
            (tile * 16) as usize,
            (oct * 8) as usize,
            rows2 as usize,
            (s * ks2) as usize,
            ks2 as usize,
            s as usize,
            tid_u & 31,
        );
        item += stride;
    }
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") wt_u,
        inout("+l") dt_u,
        inout("+r") item,
        inout("+r") l_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    // R2 zero-spill snipe (L1763/L1766): rebase item onto [0, sc_nv), use shift fast-path for
    // noct <= 2 (all M <= 16 batched decode / verify), and fence so only 7 regs stay live across
    // scalar_8tok_slice instead of 24+ outer-loop pointers/dims.
    let (mut sc_item, mut sc_nv) = {
        let rows3 = *((args_u + P_ROWS as u64 * 8) as *const u64) as u32;
        let m3 = *((args_u + P_M as u64 * 8) as *const u64) as u32;
        let sh_m3 = *((args_u + P_SH_M as u64 * 8) as *const u64) as u32;
        let sk3 = pre_split_k(rows3 as usize) as u32;
        let noct3 = (rows3 + 7) >> 3;
        let base3 = ((m3 >> 4) + (sh_m3 >> 4)) * sk3 * noct3;
        (item.wrapping_sub(base3), sk3 * noct3)
    };
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") wt_u,
        inout("+l") dt_u,
        inout("+r") sc_item,
        inout("+r") sc_nv,
        inout("+r") l_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    while sc_item < sc_nv {
        let rows_l = *((args_u + P_ROWS as u64 * 8) as *const u64) as u32;
        let noct_l = (rows_l + 7) >> 3;
        let (oct, s) = if noct_l == 1 {
            (0u32, sc_item)
        } else if noct_l == 2 {
            (sc_item & 1, sc_item >> 1)
        } else {
            (sc_item % noct_l, sc_item / noct_l)
        };
        scalar_8tok_slice(args_u, wt_u, dt_u, l_u, oct << 3, s, tid_u);
        sc_item += (FUSED_CTAS as u32) * 8;
        cuda_device::ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+l") wt_u,
            inout("+l") dt_u,
            inout("+r") sc_item,
            inout("+r") sc_nv,
            inout("+r") l_u,
            inout("+r") tid_u,
            clobber("memory"),
        );
    }
}

/// CUTLASS-style L2 `AlongM` serpentine CTA swizzle (`GROUP_N = 1 << GROUP_N_LOG2`).
/// Division-free fast path (`tn_tot <= 20` -> `<= 3` strips, `width in {8, 4, 2, 1}`) eliminates
/// `u32` division scratch-GPR spikes (`I2F`/`MUFU.RCP`) inside persistent wide-`W` TC loops.
#[inline(always)]
fn swizzle_tile_along_m<const GROUP_N_LOG2: u32>(vb: u32, tm_tot: u32, tn_tot: u32) -> (u32, u32) {
    let gn = 1u32 << GROUP_N_LOG2;
    let tiles_per_strip = tm_tot << GROUP_N_LOG2;
    let mut strip = 0u32;
    let mut rem = vb;
    if rem >= tiles_per_strip {
        rem -= tiles_per_strip;
        strip += 1;
    }
    if rem >= tiles_per_strip {
        rem -= tiles_per_strip;
        strip += 1;
    }
    while rem >= tiles_per_strip {
        rem -= tiles_per_strip;
        strip += 1;
        unsafe {
            ptx_asm!("", inout("+r") rem);
        }
    }
    let n0 = strip << GROUP_N_LOG2;
    let width = if n0 + gn <= tn_tot { gn } else { tn_tot - n0 };
    let (tm_raw, tn_off) = if width == gn {
        (rem >> GROUP_N_LOG2, rem & (gn - 1))
    } else if width == 4 {
        (rem >> 2, rem & 3)
    } else if width == 2 {
        (rem >> 1, rem & 1)
    } else if width == 1 {
        (rem, 0)
    } else {
        let mut q = 0u32;
        let mut r = rem;
        while r >= width {
            r -= width;
            q += 1;
            unsafe {
                ptx_asm!("", inout("+r") r);
            }
        }
        (q, r)
    };
    let tm = if (strip & 1) == 0 {
        tm_raw
    } else {
        tm_tot - 1 - tm_raw
    };
    (tm, n0 + tn_off)
}

#[inline(always)]
unsafe fn cp_async16_gu(dst: *mut u8, src: *const u8) {
    let d = shared::cvta_generic_to_shared_u32(dst as *const u8);
    ptx_asm!(
        "cp.async.cg.shared.global [%0], [%1], 16;",
        in("r") d,
        in("l") src,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn cp_commit_gu() {
    ptx_asm!("cp.async.commit_group;", clobber("memory"));
}

#[inline(always)]
unsafe fn cp_wait_gu(n: u32) {
    match n {
        0 => ptx_asm!("cp.async.wait_group 0;", clobber("memory")),
        1 => ptx_asm!("cp.async.wait_group 1;", clobber("memory")),
        _ => ptx_asm!("cp.async.wait_group 2;", clobber("memory")),
    }
}

#[inline(always)]
unsafe fn ld_ca_v4_u32(p: *const u32) -> (u32, u32, u32, u32) {
    let a: u32;
    let b: u32;
    let c: u32;
    let d: u32;
    ptx_asm!(
        "ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];",
        out("=r") a,
        out("=r") b,
        out("=r") c,
        out("=r") d,
        in("l") p,
    );
    (a, b, c, d)
}

/// Pass 1 of wide-`W` `P_MOE_GATEUP`: `s_k = 1` SMEM-tiled BF16 `m16n8k16` router GEMM
/// (`512 x 2560`, `BM_TOK = 64, BN_ROW = 32, BK = 32, NS = 3`, `18,432 B <= 24,576 B`),
/// 1 wave at `W = 1024` (`256` tiles), 2x less `W_router` traffic, XOR-swizzled `ldmatrix`,
/// and coalesced `st_v4_f32` epilogue transpose (`8,192 B` reusing `sm`).
#[inline(always)]
unsafe fn gateup_wide_router_bf16(
    cx: &Ctx,
    mut args_u: u64,
    mut wt_u: u64,
    mut bx_u: u32,
    mut tid_u: u32,
    mut l_u: u32,
) {
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") wt_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    let cxl = Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt: 0,
        wt: wt_u,
        args: args_u,
        aux: 0,
    };
    let rows_u = cxl.a64(P_ROWS) as u32;
    let m_u = cxl.a64(P_M) as u32;
    let kk_u = cxl.a64(P_K) as u32;
    let x_stride_bytes = cxl.a64(P_X_STRIDE) * 4;
    let wt = wt_u as *const u64;
    let w_router = *wt.add(l_u as usize * super::MG_W_STRIDE + super::MG_W_ROUTER) as *const u8;

    const NS_R: usize = 3;
    const STAGE_R: usize = 6144; // 2048 B W (32x32 bf16) + 4096 B X (64x32 bf16)
    const _: () = assert!(
        NS_R * STAGE_R + 16 <= super::fused::ARENA_WIRED_MAX * 4
            && 64 * 32 * 4 <= NS_R * STAGE_R
    );
    let sm = ((cx.sh_f32(0) as usize + 15) & !15) as *mut u8;

    let tm_tot = (rows_u + 63) >> 6;
    let tn_tot = m_u >> 5;
    let nv = tm_tot * tn_tot;
    let k_steps = kk_u >> 5;
    let wid = (tid_u >> 5) as usize;
    let lane = tid_u & 31;
    let rr = (lane >> 2) as usize;
    let q = (lane & 3) as usize;
    let wm = wid & 1;
    let wn = wid >> 1;
    let r0_w = wm * 16;
    let t0_w = wn * 16;
    let tid = tid_u as usize;

    let a_mat = (lane >> 3) as usize;
    let a_r = ((lane & 7) + ((a_mat as u32 & 1) << 3)) as usize;
    let a_sw = (a_r >> 1) & 3;
    let a_off_k0 = (r0_w + a_r) * 64 + ((a_mat >> 1) ^ a_sw) * 16;
    let a_off_k1 = (r0_w + a_r) * 64 + ((2 + (a_mat >> 1)) ^ a_sw) * 16;

    let b_mat = ((lane >> 3) & 1) as usize;
    let b_r = (lane & 7) as usize;
    let b_sw = (b_r >> 1) & 3;
    let b_off0_k0 = (t0_w + b_r) * 64 + (b_mat ^ b_sw) * 16;
    let b_off0_k1 = (t0_w + b_r) * 64 + ((2 + b_mat) ^ b_sw) * 16;
    let b_off1_k0 = (t0_w + 8 + b_r) * 64 + (b_mat ^ b_sw) * 16;
    let b_off1_k1 = (t0_w + 8 + b_r) * 64 + ((2 + b_mat) ^ b_sw) * 16;

    macro_rules! stage_router_k32 {
        ($st_ptr:expr, $k0:expr, $tok_base:expr, $row_base:expr) => {{
            let st_p: *mut u8 = $st_ptr;
            let k0_v: usize = $k0;
            if tid < 128 {
                let r_l = tid >> 2;
                let c_l = tid & 3;
                let swz = c_l ^ ((r_l >> 1) & 3);
                let w_row_base = ($row_base + r_l) * (kk_u as usize);
                cp_async16_gu(
                    st_p.add(r_l * 64 + swz * 16),
                    w_router.add((w_row_base + k0_v) * 2 + c_l * 16),
                );
                // Deeper +2-K-step (128 B = 1 cache line) L2::evict_last weight prefetch across tm_tot tiles.
                if c_l == 0 && k0_v + 64 < kk_u as usize {
                    prefetch_l2_evict_last_m(w_router.add((w_row_base + k0_v + 64) * 2));
                }
            }
            let x_sm = st_p.add(2048);
            let mut sub = 0usize;
            while sub < 2 {
                let v_i = tid + sub * 256;
                let t_l = v_i >> 3;
                let k4 = v_i & 7;
                let c16 = k4 >> 1;
                let swz = c16 ^ ((t_l >> 1) & 3);
                let gtok = $tok_base + t_l;
                let (p0, p1) = if gtok < rows_u as usize {
                    let xp = cxl
                        .ap_row::<f32>(P_X, gtok as u32, x_stride_bytes)
                        .add(k0_v + k4 * 4);
                    let v = super::ld_v4_f32(xp);
                    (cvt_rn_bf16x2(v.0, v.1), cvt_rn_bf16x2(v.2, v.3))
                } else {
                    (0u32, 0u32)
                };
                *(x_sm.add(t_l * 64 + swz * 16 + (k4 & 1) * 8) as *mut u64) =
                    (p0 as u64) | ((p1 as u64) << 32);
                sub += 1;
            }
        }};
    }

    let mut vb = bx_u;
    while vb < nv {
        let (tm, tn) = swizzle_tile_along_m::<3>(vb, tm_tot, tn_tot);
        let tok_base = (tm * 64) as usize;
        if tok_base >= rows_u as usize {
            vb += FUSED_CTAS as u32;
            continue;
        }
        let row_base = (tn * 32) as usize;
        let has_t0 = tok_base + t0_w < rows_u as usize;
        let has_t1 = tok_base + t0_w + 8 < rows_u as usize;

        let mut d0 = 0.0f32;
        let mut d1 = 0.0f32;
        let mut d2 = 0.0f32;
        let mut d3 = 0.0f32;
        let mut d4 = 0.0f32;
        let mut d5 = 0.0f32;
        let mut d6 = 0.0f32;
        let mut d7 = 0.0f32;

        // Prime first NS_R - 1 stages.
        let mut pf = 0u32;
        while pf < (NS_R as u32 - 1) {
            if pf < k_steps {
                stage_router_k32!(
                    sm.add((pf as usize) * STAGE_R),
                    (pf * 32) as usize,
                    tok_base,
                    row_base
                );
            }
            cp_commit_gu();
            pf += 1;
        }

        let mut ks = 0u32;
        let mut idx = 0usize;
        while ks < k_steps {
            cp_wait_gu(1);
            thread::sync_threads();
            let pfk = ks + (NS_R as u32 - 1);
            if pfk < k_steps {
                let nxt = if idx + (NS_R - 1) >= NS_R {
                    idx + (NS_R - 1) - NS_R
                } else {
                    idx + (NS_R - 1)
                };
                stage_router_k32!(
                    sm.add(nxt * STAGE_R),
                    (pfk * 32) as usize,
                    tok_base,
                    row_base
                );
            }
            cp_commit_gu();

            if has_t0 {
                let c_w = sm.add(idx * STAGE_R);
                let c_x = c_w.add(2048);
                // k16 sub-step 0 (bytes 0..31)
                {
                    let (a0, a1, a2, a3): (u32, u32, u32, u32);
                    let (b0, b1): (u32, u32);
                    let pa = shared::cvta_generic_to_shared_u32(c_w.add(a_off_k0));
                    let pb0 = shared::cvta_generic_to_shared_u32(c_x.add(b_off0_k0));
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                        out("=r") a0, out("=r") a1, out("=r") a2, out("=r") a3, in("r") pa,
                    );
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                        out("=r") b0, out("=r") b1, in("r") pb0,
                    );
                    mma_m16n8k16_bf16(&mut d0, &mut d1, &mut d2, &mut d3, a0, a1, a2, a3, b0, b1);
                    if has_t1 {
                        let (b2, b3): (u32, u32);
                        let pb1 = shared::cvta_generic_to_shared_u32(c_x.add(b_off1_k0));
                        ptx_asm!(
                            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                            out("=r") b2, out("=r") b3, in("r") pb1,
                        );
                        mma_m16n8k16_bf16(&mut d4, &mut d5, &mut d6, &mut d7, a0, a1, a2, a3, b2, b3);
                    }
                }
                // k16 sub-step 1 (bytes 32..63)
                {
                    let (a0, a1, a2, a3): (u32, u32, u32, u32);
                    let (b0, b1): (u32, u32);
                    let pa = shared::cvta_generic_to_shared_u32(c_w.add(a_off_k1));
                    let pb0 = shared::cvta_generic_to_shared_u32(c_x.add(b_off0_k1));
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                        out("=r") a0, out("=r") a1, out("=r") a2, out("=r") a3, in("r") pa,
                    );
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                        out("=r") b0, out("=r") b1, in("r") pb0,
                    );
                    mma_m16n8k16_bf16(&mut d0, &mut d1, &mut d2, &mut d3, a0, a1, a2, a3, b0, b1);
                    if has_t1 {
                        let (b2, b3): (u32, u32);
                        let pb1 = shared::cvta_generic_to_shared_u32(c_x.add(b_off1_k1));
                        ptx_asm!(
                            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                            out("=r") b2, out("=r") b3, in("r") pb1,
                        );
                        mma_m16n8k16_bf16(&mut d4, &mut d5, &mut d6, &mut d7, a0, a1, a2, a3, b2, b3);
                    }
                }
            }
            ks += 1;
            idx += 1;
            if idx == NS_R {
                idx = 0;
            }
        }
        cp_wait_gu(0);
        thread::sync_threads();

        // Coalesced epilogue transpose (`64 x 32 x 4 B = 8,192 B` reusing `sm`).
        let sm_ep = sm as *mut f32;
        let r0 = r0_w + rr;
        let r1 = r0 + 8;
        let t_l0 = t0_w + q * 2;
        let t_l1 = t_l0 + 1;
        *sm_ep.add(t_l0 * 32 + r0) = d0;
        *sm_ep.add(t_l0 * 32 + r1) = d2;
        *sm_ep.add(t_l1 * 32 + r0) = d1;
        *sm_ep.add(t_l1 * 32 + r1) = d3;
        *sm_ep.add((t_l0 + 8) * 32 + r0) = d4;
        *sm_ep.add((t_l0 + 8) * 32 + r1) = d6;
        *sm_ep.add((t_l1 + 8) * 32 + r0) = d5;
        *sm_ep.add((t_l1 + 8) * 32 + r1) = d7;
        thread::sync_threads();

        let out_stride_bytes = cxl.a64(P_OUT_STRIDE) * 4;
        let mut step = 0usize;
        while step < 2 {
            let v_i = step * 256 + tid;
            let t_loc = v_i >> 3;
            let r_v4 = (v_i & 7) << 2;
            let gtok = tok_base + t_loc;
            if gtok < rows_u as usize {
                let s_off = t_loc * 32 + r_v4;
                let e0 = *sm_ep.add(s_off);
                let e1 = *sm_ep.add(s_off + 1);
                let e2 = *sm_ep.add(s_off + 2);
                let e3 = *sm_ep.add(s_off + 3);
                let out_p = cxl.ap_row::<f32>(P_OUT, gtok as u32, out_stride_bytes);
                super::st_v4_f32(out_p.add(row_base + r_v4), e0, e1, e2, e3);
            }
            step += 1;
        }
        thread::sync_threads();
        vb += FUSED_CTAS as u32;
    }
}

/// Pass 2 of wide-`W` `P_MOE_GATEUP`: `1 x 2560` shared scalar gate -> `P_SCALAR_OUT[0..rows]`
/// (`0 B` SMEM, `0 B` `d_dense_part`, 1 warp per token across all `3,008` warps).
#[inline(always)]
unsafe fn gateup_wide_scalar_bf16(
    mut args_u: u64,
    mut wt_u: u64,
    mut bx_u: u32,
    mut tid_u: u32,
    mut l_u: u32,
) {
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") wt_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    let cxl = Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt: 0,
        wt: wt_u,
        args: args_u,
        aux: 0,
    };
    let rows_u = cxl.a64(P_ROWS) as u32;
    let kk_u = cxl.a64(P_K) as usize;
    let x_stride_bytes = cxl.a64(P_X_STRIDE) * 4;
    let sc_stride_bytes = cxl.a64(P_SCALAR_STRIDE) * 4;
    let wt = wt_u as *const u64;
    let w_sc = *wt.add(l_u as usize * super::MG_W_STRIDE + super::MG_W_SHSCALAR) as *const u8;

    let warp = tid_u >> 5;
    let lane = (tid_u & 31) as usize;
    let stride = (FUSED_CTAS as u32) * 8;
    let mut tok = warp * (FUSED_CTAS as u32) + bx_u;
    while tok < rows_u {
        let xp = cxl.ap_row::<f32>(P_X, tok, x_stride_bytes) as *const f32;
        let mut acc = 0.0f32;
        let mut c = lane * 8;
        while c < kk_u {
            let (w0, w1, w2, w3) = ld_ca_v4_u32(w_sc.add(c * 2) as *const u32);
            let x0 = super::ld_v4_f32(xp.add(c));
            let x1 = super::ld_v4_f32(xp.add(c + 4));
            acc = f32::from_bits((w0 & 0xFFFF) << 16).mul_add(x0.0, acc);
            acc = f32::from_bits(w0 & 0xFFFF_0000).mul_add(x0.1, acc);
            acc = f32::from_bits((w1 & 0xFFFF) << 16).mul_add(x0.2, acc);
            acc = f32::from_bits(w1 & 0xFFFF_0000).mul_add(x0.3, acc);
            acc = f32::from_bits((w2 & 0xFFFF) << 16).mul_add(x1.0, acc);
            acc = f32::from_bits(w2 & 0xFFFF_0000).mul_add(x1.1, acc);
            acc = f32::from_bits((w3 & 0xFFFF) << 16).mul_add(x1.2, acc);
            acc = f32::from_bits(w3 & 0xFFFF_0000).mul_add(x1.3, acc);
            c += 256;
        }
        let sum = warp::reduce_sum_f32(acc);
        if lane == 0 {
            let dst = cxl.ap_row::<f32>(P_SCALAR_OUT, tok, sc_stride_bytes);
            *dst = sum;
        }
        tok += stride;
    }
}

/// Stage-6 XOR-swizzled stage helper for Pass 3 of wide-`W` `P_MOE_GATEUP`
/// (`BM_TOK = 64, BN_ROW = 32, BK = 32`, `4,288 B/stage`, `NS = 4` = `17,152 B <= 24,576 B`).
#[inline(always)]
unsafe fn stage_wide_shgu_k32(
    mut args_u: u64,
    mut wt_u: u64,
    mut l_u: u32,
    mut kk_u: u32,
    mut rows_u: u32,
    tok_base: usize,
    row_base: usize,
    k0: usize,
    mut tid_u: u32,
    st_ptr: *mut u8,
) {
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") wt_u,
        inout("+r") l_u,
        inout("+r") kk_u,
        inout("+r") rows_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    let tid = tid_u as usize;
    let kk = kk_u as usize;
    let groups = kk >> 5;
    let rows = rows_u as usize;
    let wt = wt_u as *const u64;
    let b = l_u as usize * super::MG_W_STRIDE;
    let d_ax = st_ptr;
    let d_sfa = st_ptr.add(2048);
    let d_wg = st_ptr.add(2112);
    let d_sfg = st_ptr.add(3136);
    let d_wu = st_ptr.add(3200);
    let d_sfu = st_ptr.add(4224);
    let g = k0 >> 5;

    // 1. All 256 threads issue 16 B cp.async.cg in 1 balanced wave with 1-bit XOR swizzle:
    //    tid 0..64 -> W_g (32x32), tid 64..128 -> W_u (32x32), tid 128..256 -> A_x (64x32),
    //    plus deeper +4-K-step (128 B cache line) L2::evict_last weight+scale prefetches.
    if tid < 64 {
        let wg = *wt.add(b + super::MG_W_SHG_W) as *const u8;
        let r_l = tid >> 1;
        let h = tid & 1;
        let swz_h = h ^ ((r_l >> 2) & 1);
        let row_off = (row_base + r_l) * kk + k0;
        cp_async16_gu(d_wg.add(r_l * 32 + swz_h * 16), wg.add(row_off + h * 16));
        if h == 0 && k0 + 128 < kk {
            prefetch_l2_evict_last_m(wg.add(row_off + 128));
        }
    } else if tid < 128 {
        let wu = *wt.add(b + super::MG_W_SHU_W) as *const u8;
        let t2 = tid - 64;
        let r_l = t2 >> 1;
        let h = t2 & 1;
        let swz_h = h ^ ((r_l >> 2) & 1);
        let row_off = (row_base + r_l) * kk + k0;
        cp_async16_gu(d_wu.add(r_l * 32 + swz_h * 16), wu.add(row_off + h * 16));
        if h == 0 && k0 + 128 < kk {
            prefetch_l2_evict_last_m(wu.add(row_off + 128));
        }
    } else {
        let x_e4m3 = super::arg_u64(args_u, P_X_E4M3) as *const u8;
        let t2 = tid - 128;
        let t_l = t2 >> 1;
        let h = t2 & 1;
        let swz_h = h ^ ((t_l >> 2) & 1);
        let gtok = tok_base + t_l;
        if gtok < rows {
            cp_async16_gu(
                d_ax.add(t_l * 32 + swz_h * 16),
                x_e4m3.add(gtok * kk + k0 + h * 16),
            );
        } else {
            *(d_ax.add(t_l * 32 + swz_h * 16) as *mut u128) = 0;
        }
    }

    // 2. Scales: SF_g (0..32), SF_u (32..64), SFA_x (64..128) + +4-group L2::evict_last prefetch.
    if tid < 32 {
        let sg = *wt.add(b + super::MG_W_SHG_S) as *const u8;
        let s_off = (row_base + tid) * groups + g;
        *d_sfg.add(tid) = *sg.add(s_off);
        if (tid & 3) == 0 && g + 4 < groups {
            prefetch_l2_evict_last_m(sg.add(s_off + 4));
        }
    } else if tid < 64 {
        let su = *wt.add(b + super::MG_W_SHU_S) as *const u8;
        let r_l = tid - 32;
        let s_off = (row_base + r_l) * groups + g;
        *d_sfu.add(r_l) = *su.add(s_off);
        if (r_l & 3) == 0 && g + 4 < groups {
            prefetch_l2_evict_last_m(su.add(s_off + 4));
        }
    } else if tid < 128 {
        let x_sc = super::arg_u64(args_u, P_X_SC) as *const u8;
        let t_l = tid - 64;
        let gtok = tok_base + t_l;
        *d_sfa.add(t_l) = if gtok < rows {
            *x_sc.add(gtok * groups + g)
        } else {
            0u8
        };
    }
}

/// Pass 3 of wide-`W` `P_MOE_GATEUP`: `s_k = 1` fused Shared Gate+Up MXFP8 `QMMA.SF` TC
/// (`640 x 2560`, `BM_TOK = 64, BN_ROW = 32, BK = 32, NS = 4`, `17,152 B <= 24,576 B`),
/// 1 wave at `W = 1024` (`320` tiles across `376` CTAs), 2x less `W_g`/`W_u` traffic,
/// XOR-swizzled `ldmatrix`, and coalesced `sm_ep[64][32]` (`8,192 B` reusing `sm`) for
/// `P_SH_OUT` (`f32`) AND optional pre-quantized MXFP8 `b.sh_e4m3`/`b.sh_sc`.
#[inline(always)]
unsafe fn gateup_wide_shgu_mxfp8(
    cx: &Ctx,
    mut args_u: u64,
    mut wt_u: u64,
    mut bx_u: u32,
    mut tid_u: u32,
    mut l_u: u32,
) {
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") wt_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        clobber("memory"),
    );

    const NS_S: usize = 4;
    const STAGE_S: usize = 4288; // 2048 A + 64 SFA + 1024 Wg + 64 SFg + 1024 Wu + 64 SFu
    const _: () = assert!(
        NS_S * STAGE_S + 16 <= super::fused::ARENA_WIRED_MAX * 4
            && 64 * 32 * 4 <= NS_S * STAGE_S
    );

    let mut vb = bx_u;
    loop {
        let rows_cur = *((args_u + P_ROWS as u64 * 8) as *const u64) as u32;
        let sh_m_cur = *((args_u + P_SH_M as u64 * 8) as *const u64) as u32;
        let tm_tot = (rows_cur + 63) >> 6;
        let tn_tot = sh_m_cur >> 5;
        if vb >= tm_tot * tn_tot {
            break;
        }
        let (tm, tn) = swizzle_tile_along_m::<3>(vb, tm_tot, tn_tot);
        let mut tok_base_u = tm << 6;
        if tok_base_u >= rows_cur {
            vb += FUSED_CTAS as u32;
            continue;
        }
        let mut tn_u = tn;
        let mut kk_u = *((args_u + P_K as u64 * 8) as *const u64) as u32;
        let mut rows_u = rows_cur;
        ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+l") wt_u,
            inout("+r") tid_u,
            inout("+r") l_u,
            inout("+r") vb,
            inout("+r") tok_base_u,
            inout("+r") tn_u,
            inout("+r") kk_u,
            inout("+r") rows_u,
            clobber("memory"),
        );

        let sm = ((cx.sh_f32(0) as usize + 15) & !15) as *mut u8;
        let tok_base = tok_base_u as usize;
        let row_base = (tn_u << 5) as usize;
        let k_steps = kk_u >> 5;

        let mut dg0 = 0.0f32;
        let mut dg1 = 0.0f32;
        let mut dg2 = 0.0f32;
        let mut dg3 = 0.0f32;
        let mut dg4 = 0.0f32;
        let mut dg5 = 0.0f32;
        let mut dg6 = 0.0f32;
        let mut dg7 = 0.0f32;
        let mut du0 = 0.0f32;
        let mut du1 = 0.0f32;
        let mut du2 = 0.0f32;
        let mut du3 = 0.0f32;
        let mut du4 = 0.0f32;
        let mut du5 = 0.0f32;
        let mut du6 = 0.0f32;
        let mut du7 = 0.0f32;

        let mut pf = 0u32;
        while pf < (NS_S as u32 - 1) {
            if pf < k_steps {
                stage_wide_shgu_k32(
                    args_u,
                    wt_u,
                    l_u,
                    kk_u,
                    rows_u,
                    tok_base,
                    row_base,
                    (pf * 32) as usize,
                    tid_u,
                    sm.add((pf as usize) * STAGE_S),
                );
            }
            cp_commit_gu();
            pf += 1;
        }

        let mut ks = 0u32;
        let mut idx = 0usize;
        while ks < k_steps {
            cp_wait_gu(2);
            thread::sync_threads();
            let pfk = ks + (NS_S as u32 - 1);
            if pfk < k_steps {
                let nxt = (idx + (NS_S - 1)) & 3;
                stage_wide_shgu_k32(
                    args_u,
                    wt_u,
                    l_u,
                    kk_u,
                    rows_u,
                    tok_base,
                    row_base,
                    (pfk * 32) as usize,
                    tid_u,
                    sm.add(nxt * STAGE_S),
                );
            }
            cp_commit_gu();

            let st = sm.add(idx * STAGE_S);
            let c_ax = st;
            let c_sfa = st.add(2048);
            let c_wg = st.add(2112);
            let c_sfg = st.add(3136);
            let c_wu = st.add(3200);
            let c_sfu = st.add(4224);

            let mut tid_m = tid_u;
            ptx_asm!("", inout("+r") tid_m);
            let wid_m = (tid_m >> 5) as usize;
            let t0_w = (wid_m >> 1) * 16;
            if tok_base + t0_w < rows_u as usize {
                let has_t1 = tok_base + t0_w + 8 < rows_u as usize;
                let lane_m = tid_m & 31;
                let rr = (lane_m >> 2) as usize;
                let r0_w = (wid_m & 1) * 16;
                let sfa_rr = (((lane_m & 1) << 3) | (lane_m >> 2)) as usize;
                let sfa_lo = sfa_rr & 15;
                let sfa_hi = if sfa_lo + 4 < 16 { sfa_lo + 4 } else { sfa_lo };
                let a_row_ld = (lane_m & 15) as usize;
                let a_h_ld = ((lane_m >> 4) as usize) ^ ((a_row_ld >> 2) & 1);
                let a_ld_off = (r0_w + a_row_ld) * 32 + a_h_ld * 16;
                let b_row_ld = (lane_m & 7) as usize;
                let b_h_ld = (((lane_m >> 3) & 1) as usize) ^ ((b_row_ld >> 2) & 1);
                let b_ld_off = b_row_ld * 32 + b_h_ld * 16;

                let (b0_0, b0_1): (u32, u32);
                let pb0 = shared::cvta_generic_to_shared_u32(c_ax.add(t0_w * 32 + b_ld_off));
                ptx_asm!(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                    out("=r") b0_0, out("=r") b0_1, in("r") pb0,
                );
                let sfb0 = *c_sfa.add(t0_w + rr) as u32;
                let (b1_0, b1_1, sfb1) = if has_t1 {
                    let (x0, x1): (u32, u32);
                    let pb1 =
                        shared::cvta_generic_to_shared_u32(c_ax.add((t0_w + 8) * 32 + b_ld_off));
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                        out("=r") x0, out("=r") x1, in("r") pb1,
                    );
                    (x0, x1, *c_sfa.add(t0_w + 8 + rr) as u32)
                } else {
                    (0u32, 0u32, 0u32)
                };

                {
                    let (a0, a1, a2, a3): (u32, u32, u32, u32);
                    let pa = shared::cvta_generic_to_shared_u32(c_wg.add(a_ld_off));
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                        out("=r") a0, out("=r") a1, out("=r") a2, out("=r") a3, in("r") pa,
                    );
                    let sf_g = (*c_sfg.add(r0_w + sfa_lo) as u32)
                        | ((*c_sfg.add(r0_w + sfa_hi) as u32) << 8);
                    super::mma_m16n8k32_e4m3(
                        &mut dg0, &mut dg1, &mut dg2, &mut dg3, a0, a1, a2, a3, b0_0, b0_1, sf_g,
                        sfb0,
                    );
                    if has_t1 {
                        super::mma_m16n8k32_e4m3(
                            &mut dg4, &mut dg5, &mut dg6, &mut dg7, a0, a1, a2, a3, b1_0, b1_1,
                            sf_g, sfb1,
                        );
                    }
                }
                {
                    let (a0, a1, a2, a3): (u32, u32, u32, u32);
                    let pa = shared::cvta_generic_to_shared_u32(c_wu.add(a_ld_off));
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                        out("=r") a0, out("=r") a1, out("=r") a2, out("=r") a3, in("r") pa,
                    );
                    let sf_u = (*c_sfu.add(r0_w + sfa_lo) as u32)
                        | ((*c_sfu.add(r0_w + sfa_hi) as u32) << 8);
                    super::mma_m16n8k32_e4m3(
                        &mut du0, &mut du1, &mut du2, &mut du3, a0, a1, a2, a3, b0_0, b0_1, sf_u,
                        sfb0,
                    );
                    if has_t1 {
                        super::mma_m16n8k32_e4m3(
                            &mut du4, &mut du5, &mut du6, &mut du7, a0, a1, a2, a3, b1_0, b1_1,
                            sf_u, sfb1,
                        );
                    }
                }
            }
            ks += 1;
            idx = (idx + 1) & 3;
        }
        cp_wait_gu(0);
        thread::sync_threads();

        // Epilogue lifetime fence: keep sh_stride_bytes / sh_e4m3 / sh_sc / sm_ep out of K-loop.
        ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+l") wt_u,
            inout("+r") tid_u,
            inout("+r") l_u,
            inout("+r") vb,
            inout("+r") tok_base_u,
            inout("+r") tn_u,
            inout("+r") rows_u,
            inout("+f") dg0,
            inout("+f") dg1,
            inout("+f") dg2,
            inout("+f") dg3,
            inout("+f") dg4,
            inout("+f") dg5,
            inout("+f") dg6,
            inout("+f") dg7,
            inout("+f") du0,
            inout("+f") du1,
            inout("+f") du2,
            inout("+f") du3,
            inout("+f") du4,
            inout("+f") du5,
            inout("+f") du6,
            inout("+f") du7,
            clobber("memory"),
        );

        let cxl = Ctx {
            bx: 0,
            tid: tid_u as usize,
            dt: 0,
            wt: wt_u,
            args: args_u,
            aux: 0,
        };
        let tok_base_e = tok_base_u as usize;
        let row_base_e = (tn_u << 5) as usize;
        let wid_e = (tid_u >> 5) as usize;
        let lane_e = tid_u & 31;
        let rr_e = (lane_e >> 2) as usize;
        let q_e = (lane_e & 3) as usize;
        let r0_we = (wid_e & 1) * 16;
        let t0_we = (wid_e >> 1) * 16;

        let sm_ep = ((cx.sh_f32(0) as usize + 15) & !15) as *mut f32;
        let t_l0 = t0_we + q_e * 2;
        let t_l1 = t_l0 + 1;
        let r_l0 = r0_we + rr_e;
        let r_l1 = r_l0 + 8;
        *sm_ep.add(t_l0 * 32 + r_l0) = dg0 * sigmoid(dg0) * du0;
        *sm_ep.add(t_l0 * 32 + r_l1) = dg2 * sigmoid(dg2) * du2;
        *sm_ep.add(t_l1 * 32 + r_l0) = dg1 * sigmoid(dg1) * du1;
        *sm_ep.add(t_l1 * 32 + r_l1) = dg3 * sigmoid(dg3) * du3;
        *sm_ep.add((t_l0 + 8) * 32 + r_l0) = dg4 * sigmoid(dg4) * du4;
        *sm_ep.add((t_l0 + 8) * 32 + r_l1) = dg6 * sigmoid(dg6) * du6;
        *sm_ep.add((t_l1 + 8) * 32 + r_l0) = dg5 * sigmoid(dg5) * du5;
        *sm_ep.add((t_l1 + 8) * 32 + r_l1) = dg7 * sigmoid(dg7) * du7;
        thread::sync_threads();

        // Coalesced 32-lane FP32 `P_SH_OUT` store + optional fused MXFP8 quant -> `b.sh_e4m3`/`b.sh_sc`.
        let sh_stride_bytes = cxl.a64(P_SH_STRIDE) * 4;
        let has_sh_mxfp8 = cxl.a64(P_SH_E4M3) != 0 && cxl.a64(P_SH_SC) != 0;
        let sh_e4m3 = cxl.a64(P_SH_E4M3) as *mut u8;
        let sh_sc = cxl.a64(P_SH_SC) as *mut u8;
        let sh_m_e = cxl.a64(P_SH_M) as u32;
        let sh_groups = (sh_m_e >> 5) as usize;
        let mut tl = wid_e;
        while tl < 64 {
            let gtok = tok_base_e + tl;
            let v = *sm_ep.add(tl * 32 + lane_e as usize);
            if gtok < rows_u as usize {
                let sh_p = cxl.ap_row::<f32>(P_SH_OUT, gtok as u32, sh_stride_bytes);
                *sh_p.add(row_base_e + lane_e as usize) = v;
            }
            if has_sh_mxfp8 {
                let av = if v.is_finite() { v.abs() } else { 0.0f32 };
                let amax = f32::from_bits(super::redux_max_u32(av.to_bits()));
                let sb = super::prompt_mma::pm_ue8m0_for_e4m3(amax);
                let sv = scale_finite(v, super::prompt_mma::pm_ue8m0_inv(sb));
                let nb = warp::shuffle_xor_f32(sv, 1);
                let p2 = super::prompt_mma::pm_cvt_e4m3x2(sv, nb) as u32;
                let p2_hi = shfl_idx_u32(p2, lane_e ^ 2);
                if gtok < rows_u as usize {
                    if lane_e == 0 {
                        *sh_sc.add(gtok * sh_groups + tn_u as usize) = sb;
                    }
                    if (lane_e & 3) == 0 {
                        *(sh_e4m3.add(gtok * (sh_m_e as usize) + row_base_e + lane_e as usize)
                            as *mut u32) = p2 | (p2_hi << 16);
                    }
                }
            }
            tl += 8;
        }
        thread::sync_threads();

        vb += FUSED_CTAS as u32;
    }
}

/// Wide-`W` (`rows in 1..=1024`, `s_k = 1`, `0 B` `d_dense_part`) `P_MOE_GATEUP` entry.
#[inline(always)]
unsafe fn gateup_wide_tc_pre(cx: &Ctx, args_u: u64, wt_u: u64, bx_u: u32, tid_u: u32, l_u: u32) {
    gateup_wide_router_bf16(cx, args_u, wt_u, bx_u, tid_u, l_u);
    gateup_wide_scalar_bf16(args_u, wt_u, bx_u, tid_u, l_u);
    gateup_wide_shgu_mxfp8(cx, args_u, wt_u, bx_u, tid_u, l_u);
}

#[inline(always)]
unsafe fn run_pre_impl<const ALLOW_WIDE: bool>(cx: &Ctx, l: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    let (trunk_mxfp8, wide_tc) = {
        let wt = cx.wt as *const u64;
        let b = l as usize * super::MG_W_STRIDE;
        let x = cx.ap::<f32>(P_X);
        let m = cx.a64(P_M) as i32;
        let k = cx.a64(P_K) as i32;
        let sh_m = cx.a64(P_SH_M) as i32;
        let xs = cx.a64(P_X_STRIDE) as i64;
        let rows = cx.a64(P_ROWS) as i64;
        let gu_flags = cx.a64(P_GU_FLAGS);
        let wide_tc = ALLOW_WIDE && ((gu_flags & 1) != 0 || rows > 16);
        let part_base = if cx.dt != 0 {
            *((cx.dt as *const u64).add(super::MG_D_DENSE_PART)) as *mut f32
        } else {
            core::ptr::null_mut()
        };

        if x.is_null()
            || cx.a64(P_OUT) == 0
            || cx.a64(P_SCALAR_OUT) == 0
            || cx.a64(P_SH_OUT) == 0
            || (!wide_tc && part_base.is_null())
            || *wt.add(b + super::MG_W_ROUTER) == 0
            || *wt.add(b + super::MG_W_SHSCALAR) == 0
            || *wt.add(b + super::MG_W_SHG_W) == 0
            || *wt.add(b + super::MG_W_SHG_S) == 0
            || *wt.add(b + super::MG_W_SHU_W) == 0
            || *wt.add(b + super::MG_W_SHU_S) == 0
            || m <= 0
            || k <= 0
            || sh_m <= 0
            || m + sh_m + 1 != GRID.0 as i32
            || k % 32 != 0
            || (k / 4) % 64 != 0
            || rows <= 0
            || rows > WIDE_W_MAX
            || xs != k as i64
            || cx.a64(P_OUT_STRIDE) as i64 != m as i64
            || cx.a64(P_SCALAR_STRIDE) as i64 != 1
            || cx.a64(P_SH_STRIDE) as i64 != sh_m as i64
        {
            cuda_device::ptx_asm!("trap;");
        }
        (*wt.add(b + super::MG_W_TRUNK_MXFP8) != 0, wide_tc)
    };

    let args_u = cx.args;
    let wt_u = cx.wt;
    let dt_u = cx.dt;
    let bx_u = cx.bx as u32;
    let tid_u = cx.tid as u32;

    if !trunk_mxfp8 {
        if !cx.is_barrier_walk() {
            super::refuse_trap();
        }
        return;
    }

    if wide_tc {
        if cx.a64(P_X_E4M3) == 0 || cx.a64(P_X_SC) == 0 {
            if !cx.is_barrier_walk() {
                super::refuse_trap();
            }
            return;
        }
        gateup_wide_tc_pre(cx, args_u, wt_u, bx_u, tid_u, l);
        return;
    }

    if cx.a64(P_ROWS) <= super::fused::VERIFY_W as u64 {
        gateup_batch8_verify_pre(args_u, wt_u, dt_u, bx_u, tid_u, l);
        return;
    }

    gateup_mma_pre(args_u, wt_u, dt_u, bx_u, tid_u, l);
}

/// Prefill & Verify (`rows in 1..=1024`, `VERIFY_W = 8`, `M <= 16` batched decode):
/// - `rows <= 8` (`VERIFY_W = 8`, `GU_FLAGS.0 == 0`): weight-once `batch8` FP32-`x` (`0`-ULP parity).
/// - `9 <= rows <= 16` (`GU_FLAGS.0 == 0`): legacy `gateup_mma_pre` (`s_k = 20`).
/// - Wide-`W` (`GU_FLAGS.0 == 1` or `rows > 16`): `s_k = 1` SMEM-tiled BF16/MXFP8 TC (`0 B` `d_dense_part`).
#[inline(always)]
pub(crate) unsafe fn run_pre(cx: &Ctx, l: u32) {
    run_pre_impl::<true>(cx, l);
}

/// Narrow (`W <= 16`) prefill/verify/batch-decode twin: statically DCEs wide-`W` TC paths.
#[inline(always)]
pub unsafe fn run_pre_narrow(cx: &Ctx, l: u32) {
    run_pre_impl::<false>(cx, l);
}

// ===========================================================================
// Stage-7C Verify Unified MoE (`6 -> 1` bar x 48 layers = `-240` barriers):
// `P_MOE_GATEUP + P_MOE_ROUTER[A1,B,C] + P_QUANT_SHARED + P_MOE_GU +
//  P_MOE_SHDOWN + P_MOE_DOWN` in ONE barrier-free region (`d_moe_nctr` keys `640..760`).
// ===========================================================================

const S7C_V_KEY_ROUTER: usize = 640; // +0: arr (176), +1: gen
const S7C_V_KEY_SH: usize = 641; // +0: arr (200), +1: gen
const S7C_V_KEY_GEN: usize = 642; // +0: monotonic per-call gen
const S7C_V_KEY_GU_ALL: usize = 643; // +0: arr (ng experts done), +1: all-GU gen
const S7C_V_KEY_FB_ARR1: usize = 750;
const S7C_V_KEY_FB_GEN1: usize = 751;
const S7C_V_KEY_FB_ARR2: usize = 752;
const S7C_V_KEY_FB_GEN2: usize = 753;
const S7C_V_KEY_FB_ARR3: usize = 754;
const S7C_V_KEY_FB_GEN3: usize = 755;
// Native Blackwell TC Phase-1 & Opt-Round-2 TMA dynamic-queue counters in `d_moe_nctr`:
// - `792..832`: 40 Shared Gate+Up M16 tile counters (1 cache line/tile)
// - `832`: dynamic 1D TMA `moe_gu` work-queue cursor (self-resets on `nv_gu + 376`)
// - `833`: dynamic 1D TMA `moe_down` work-queue cursor (self-resets on `nv_dn + 376`)
// - `834`: 16-CTA compact `1x` `quant_shared` (`bx in 160..176`) arrival + gen (`S7C_V_KEY_QUANT`)
// - `840..1240`: 800 `moe_gu` `spk=2` `(g_idx, colblk)` pair counters (2 per 128 B cache line)
const S7C_V_KEY_TC_SH_BASE: usize = 792;
pub(crate) const S7C_V_KEY_Q_GU: usize = 832;
pub(crate) const S7C_V_KEY_Q_DN: usize = 833;
pub(crate) const S7C_V_KEY_QUANT: usize = 834;
pub(crate) const S7C_V_KEY_TC_GU_PAIR_BASE: usize = 840;
// Wave-4 `M = 1..=16` (`ng <= 160`) per-expert `(exp_arr, exp_gen)` table (`80` cache lines,
// 2 experts/line at `1240..1320`, strictly disjoint from `750..755` fallback & `840..1240` pairs).
pub(crate) const S7C_V_KEY_EXP_BASE: usize = 1_240;
// L2-hot `d_dense_part` float offsets (strictly below `1_638_400` f32 = `6,553,600 B`, preserving
// `fused_st_moe_shdown.rs::shdown_mma_tile_slice` persistent zero-reset tile counters at `1_638_400..`):
// - `M <= 8` (`live_u <= 8`, preserved verbatim for `moe_tma_ring` proof & `run_s7c_verify_router_1cta_from_part5`):
//   - `[0 .. 20_480)`: Router Split-K=5 coalesced partials `[s:0..5][tok:0..8][row:0..512]`
//   - `[20_480 .. 71_680)`: Shared Gate+Up Split-K=5 partials `40 * 5 * 256`
//   - `[72_000 .. 1_300_800)`: `moe_gu` TMA `spk=2` partials (`ng <= 60` -> `<= 600` pairs)
// - `M = 9..=16` (`live_u in 9..=16`, Wave-4 multi-agent `BATCH_MODE_MULTI_SPEC`):
//   - `[0 .. 40_960)`: Router Split-K=5 coalesced partials `[s:0..5][tok:0..16][row:0..512]`
//   - `[40_960 .. 143_360)`: Shared Gate+Up Split-K=5 partials `40 * 5 * 512`
//   - `[144_000 .. 1_618_560)`: `moe_gu` TMA `spk=2` partials (`ng <= 36` -> `<= 360` pairs x `2` x `2,048`;
//     `ng >= 37` runs zero-partial `spk=1`)
pub(crate) const DENSE_TC_ROUTER_OFF: usize = 0; // 5 * 8 * 512 = 20,480 f32 (or 5 * 16 * 512 = 40,960 f32)
const DENSE_TC_SH_OFF: usize = 20_480; // 40 tiles * 5 slices * 256 f32 = 51,200 f32
const DENSE_TC_SH_OFF_B16: usize = 40_960; // 40 tiles * 5 slices * 512 f32 = 102,400 f32
pub(crate) const DENSE_TC_GU_OFF: usize = 72_000; // <= 600 pairs * 2 k_half * 1,024 f32 = 1,228,800 f32
pub(crate) const DENSE_TC_GU_OFF_B16: usize = 144_000; // <= 360 pairs * 2 k_half * 2,048 f32 = 1,474,560 f32

const P_R_BASE_S7C: usize = super::fused::P_MOE_ROUTER as usize * super::fused::ARG_STRIDE;
const P_R_LOGITS_S7C: usize = P_R_BASE_S7C + 6;
const P_R_LOGITS_STRIDE_S7C: usize = P_R_BASE_S7C + 7;
const P_R_SLOT_S7C: usize = P_R_BASE_S7C + 8;
const P_R_SLOT_STRIDE_S7C: usize = P_R_BASE_S7C + 9;
const P_R_RW_S7C: usize = P_R_BASE_S7C + 10;
const P_R_RW_STRIDE_S7C: usize = P_R_BASE_S7C + 11;
const P_R_NE_S7C: usize = P_R_BASE_S7C + 12;
const P_R_GC_S7C: usize = P_R_BASE_S7C + 20;
const P_R_GS_S7C: usize = P_R_BASE_S7C + 21;
const P_R_NG_S7C: usize = P_R_BASE_S7C + 22;

const P_GU_BASE_S7C: usize = super::fused::P_MOE_GU as usize * super::fused::ARG_STRIDE;
const P_GU_CODES_S7C: usize = P_GU_BASE_S7C + 0;
const P_GU_SCALES_S7C: usize = P_GU_BASE_S7C + 1;
const P_GU_WSC_S7C: usize = P_GU_BASE_S7C + 2;
const P_GU_SLOT_S7C: usize = P_GU_BASE_S7C + 3;
const P_GU_A4_S7C: usize = P_GU_BASE_S7C + 4;
const P_GU_ASC_S7C: usize = P_GU_BASE_S7C + 5;
const P_GU_A4D_S7C: usize = P_GU_BASE_S7C + 6;
const P_GU_ASCD_S7C: usize = P_GU_BASE_S7C + 7;
const P_GU_K_S7C: usize = P_GU_BASE_S7C + 8;
const P_GU_N_S7C: usize = P_GU_BASE_S7C + 9;

const P_DN_BASE_S7C: usize = super::fused::P_MOE_DOWN as usize * super::fused::ARG_STRIDE;
const P_DN_SLOT_S7C: usize = P_DN_BASE_S7C + 0;
const P_DN_A4_S7C: usize = P_DN_BASE_S7C + 1;
const P_DN_ASC_S7C: usize = P_DN_BASE_S7C + 2;
const P_DN_RW_S7C: usize = P_DN_BASE_S7C + 3;
const P_DN_PART_S7C: usize = P_DN_BASE_S7C + 4;
const P_DN_OUT_S7C: usize = P_DN_BASE_S7C + 5;
const P_DN_SH_S7C: usize = P_DN_BASE_S7C + 7;
const P_DN_GATE_S7C: usize = P_DN_BASE_S7C + 8;
const P_DN_NCTR_S7C: usize = P_DN_BASE_S7C + 9;
const P_DN_K_S7C: usize = P_DN_BASE_S7C + 10;
const P_DN_N_S7C: usize = P_DN_BASE_S7C + 11;

const P_QS_BASE_S7C: usize = super::fused::P_QUANT_SHARED as usize * super::fused::ARG_STRIDE;
const P_QS_X_S7C: usize = P_QS_BASE_S7C + 0;
const P_QS_X_STRIDE_S7C: usize = P_QS_BASE_S7C + 2;

const P_SD_BASE_S7C: usize = super::fused::P_MOE_SHDOWN as usize * super::fused::ARG_STRIDE;
const P_SD_X_S7C: usize = P_SD_BASE_S7C + 0;
const P_SD_OUT_S7C: usize = P_SD_BASE_S7C + 1;
const P_SD_M_S7C: usize = P_SD_BASE_S7C + 2;
const P_SD_K_S7C: usize = P_SD_BASE_S7C + 3;
const P_SD_XROW_S7C: usize = P_SD_BASE_S7C + 5;
const P_SD_OUTROW_S7C: usize = P_SD_BASE_S7C + 6;

const _: () = assert!(
    S7C_V_KEY_ROUTER == 640
        && S7C_V_KEY_SH == 641
        && S7C_V_KEY_GEN == 642
        && S7C_V_KEY_GU_ALL == 643
        && S7C_V_KEY_FB_ARR1 == 750
        && S7C_V_KEY_FB_GEN3 == 755
        && S7C_V_KEY_TC_SH_BASE == 792
        && S7C_V_KEY_Q_GU == 832
        && S7C_V_KEY_Q_DN == 833
        && S7C_V_KEY_QUANT == 834
        && S7C_V_KEY_QUANT < S7C_V_KEY_TC_GU_PAIR_BASE
        && S7C_V_KEY_TC_GU_PAIR_BASE == 840
        && S7C_V_KEY_EXP_BASE == 1_240
        && S7C_V_KEY_EXP_BASE >= S7C_V_KEY_TC_GU_PAIR_BASE + 400
        && (S7C_V_KEY_EXP_BASE + 80) * 16 <= 286_720
        && DENSE_TC_GU_OFF >= DENSE_TC_SH_OFF + 40 * 5 * 256
        && DENSE_TC_GU_OFF + 600 * 2 * 1_024 <= 1_638_400
        && DENSE_TC_SH_OFF_B16 >= DENSE_TC_ROUTER_OFF + 5 * 16 * 512
        && DENSE_TC_GU_OFF_B16 >= DENSE_TC_SH_OFF_B16 + 40 * 5 * 512
        && DENSE_TC_GU_OFF_B16 + 360 * 2 * 2_048 <= 1_638_400
        && (DENSE_TC_GU_OFF_B16 + 360 * 2 * 2_048) * 4 <= 7_424_000
        && P_DN_NCTR_S7C == 3849
        && P_SD_X_S7C == 4032
        && P_SD_OUTROW_S7C == 4038,
    "S7C Verify MoE counter key map mismatch or overflow"
);

#[inline(always)]
unsafe fn sts_v2_u64_s_gu(saddr: u32, a: u64, b: u64) {
    ptx_asm!(
        "st.shared.v2.u64 [%0], {%1,%2};",
        in("r") saddr,
        in("l") a,
        in("l") b,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn st_shared_u64_gu(saddr: u32, v: u64) {
    ptx_asm!(
        "st.shared.b64 [%0], %1;",
        in("r") saddr,
        in("l") v,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn st_shared_u8_gu(saddr: u32, v: u8) {
    ptx_asm!(
        "st.shared.u8 [%0], %1;",
        in("r") saddr,
        in("r") v as u32,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn ld_shared_u8_gu(saddr: u32) -> u32 {
    let v: u32;
    ptx_asm!("ld.shared.u8 %0, [%1];", out("=r") v, in("r") saddr);
    v
}

#[inline(always)]
unsafe fn ld_shared_f32_gu(saddr: u32) -> f32 {
    let v: f32;
    ptx_asm!("ld.shared.f32 %0, [%1];", out("=f") v, in("r") saddr);
    v
}

#[inline(always)]
unsafe fn st_shared_u32_gu(saddr: u32, v: u32) {
    ptx_asm!(
        "st.shared.b32 [%0], %1;",
        in("r") saddr,
        in("r") v,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn ld_shared_u32_gu(saddr: u32) -> u32 {
    let v: u32;
    ptx_asm!("ld.shared.b32 %0, [%1];", out("=r") v, in("r") saddr);
    v
}

/// Stage-7E global L1-hot `0`-ULP exact batch-8 twin of `eval_gateup_bf16_v4_u64`: anti-unrolled
/// `2`-token loop (`tok += 2`, `2x` fewer BF16 unpacks, `4` acc GPRs, `0` `clobber("memory")`,
/// `<= 72` peak GPRs -> `0/0/0 B` spill) preserving exact left-to-right FP32 order (`0`-ULP
/// `Plain == Spec`). Caller MUST guarantee warp-uniform invocation (`live_u` is CTA-uniform).
#[inline(always)]
unsafe fn eval_gateup_bf16_v4_u64_batch8_global(
    cw: (u64, u64, u64, u64),
    x_ptr0: *const f32,
    live_u: u32,
    sub_lane: u32,
    sh_s: u32,
    slot_idx: u32,
    row_stride: u32,
) {
    let mut tok = 0u32;
    while tok < live_u {
        ptx_asm!("", inout("+r") tok);
        let has1 = tok + 1 < live_u;
        let p0 = x_ptr0.add((tok as usize) * 2560);
        let p1 = p0.add(2560);

        let w0 = cw.0 as u32;
        let w1 = (cw.0 >> 32) as u32;
        let f0 = f32::from_bits((w0 & 0xFFFF) << 16);
        let f1 = f32::from_bits(w0 & 0xFFFF_0000);
        let f2 = f32::from_bits((w1 & 0xFFFF) << 16);
        let f3 = f32::from_bits(w1 & 0xFFFF_0000);
        let (x0, x1, x2, x3) = super::ld_v4_f32(p0);
        let mut de0 = f0 * x0 + f1 * x1 + f2 * x2 + f3 * x3;
        let mut de1 = 0.0f32;
        if has1 {
            let (a0, a1, a2, a3) = super::ld_v4_f32(p1);
            de1 = f0 * a0 + f1 * a1 + f2 * a2 + f3 * a3;
        }

        let w2 = cw.1 as u32;
        let w3 = (cw.1 >> 32) as u32;
        let f4 = f32::from_bits((w2 & 0xFFFF) << 16);
        let f5 = f32::from_bits(w2 & 0xFFFF_0000);
        let f6 = f32::from_bits((w3 & 0xFFFF) << 16);
        let f7 = f32::from_bits(w3 & 0xFFFF_0000);
        let (x4, x5, x6, x7) = super::ld_v4_f32(p0.add(4));
        de0 = de0 + f4 * x4 + f5 * x5 + f6 * x6 + f7 * x7;
        if has1 {
            let (a0, a1, a2, a3) = super::ld_v4_f32(p1.add(4));
            de1 = de1 + f4 * a0 + f5 * a1 + f6 * a2 + f7 * a3;
        }

        let w4 = cw.2 as u32;
        let w5 = (cw.2 >> 32) as u32;
        let g0 = f32::from_bits((w4 & 0xFFFF) << 16);
        let g1 = f32::from_bits(w4 & 0xFFFF_0000);
        let g2 = f32::from_bits((w5 & 0xFFFF) << 16);
        let g3 = f32::from_bits(w5 & 0xFFFF_0000);
        let (y0, y1, y2, y3) = super::ld_v4_f32(p0.add(8));
        let mut do0 = g0 * y0 + g1 * y1 + g2 * y2 + g3 * y3;
        let mut do1 = 0.0f32;
        if has1 {
            let (a0, a1, a2, a3) = super::ld_v4_f32(p1.add(8));
            do1 = g0 * a0 + g1 * a1 + g2 * a2 + g3 * a3;
        }

        let w6 = cw.3 as u32;
        let w7 = (cw.3 >> 32) as u32;
        let g4 = f32::from_bits((w6 & 0xFFFF) << 16);
        let g5 = f32::from_bits(w6 & 0xFFFF_0000);
        let g6 = f32::from_bits((w7 & 0xFFFF) << 16);
        let g7 = f32::from_bits(w7 & 0xFFFF_0000);
        let (y4, y5, y6, y7) = super::ld_v4_f32(p0.add(12));
        do0 = do0 + g4 * y4 + g5 * y5 + g6 * y6 + g7 * y7;
        if has1 {
            let (a0, a1, a2, a3) = super::ld_v4_f32(p1.add(12));
            do1 = do1 + g4 * a0 + g5 * a1 + g6 * a2 + g7 * a3;
        }

        let s0 = reduce_half_warp_pair(de0, do0);
        if sub_lane == 0 {
            st_shared_f32_gu(sh_s + ((tok * row_stride + slot_idx) << 2), s0);
        }
        if has1 {
            let s1 = reduce_half_warp_pair(de1, do1);
            if sub_lane == 0 {
                st_shared_f32_gu(sh_s + (((tok + 1) * row_stride + slot_idx) << 2), s1);
            }
        }
        tok += 2;
    }
}

/// Stage-7E global L1-hot `0`-ULP exact batch-8 twin of `eval_gateup_mxfp8_v4_u64`: anti-unrolled
/// `2`-token loop (`tok += 2`, `2x` fewer hardware `e4m3x4_to_f32x4_hw` unpacks, `4` acc GPRs,
/// `0` `clobber("memory")`, `<= 72` peak GPRs eliminating `BD_C0_C3`/`C4..C6` -> `0/0/0 B` spill)
/// while preserving exact `0`-ULP FP32 order.
#[inline(always)]
unsafe fn eval_gateup_mxfp8_v4_u64_batch8_global(
    cw: (u64, u64, u64, u64),
    scl: f32,
    x_ptr0: *const f32,
    live_u: u32,
    sub_lane: u32,
    sh_s: u32,
    slot_idx: u32,
    row_stride: u32,
) {
    let mut tok = 0u32;
    while tok < live_u {
        ptx_asm!("", inout("+r") tok);
        let has1 = tok + 1 < live_u;
        let p0 = x_ptr0.add((tok as usize) * 2560);
        let p1 = p0.add(2560);

        macro_rules! mxfp8_acc2 {
            ($w32:expr, $off:expr, $d0:ident, $d1:ident, $init:expr) => {{
                let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw($w32);
                let (x0, x1, x2, x3) = super::ld_v4_f32(p0.add($off));
                if $init {
                    $d0 = f0 * x0 + f1 * x1 + f2 * x2 + f3 * x3;
                } else {
                    $d0 = $d0 + f0 * x0 + f1 * x1 + f2 * x2 + f3 * x3;
                }
                if has1 {
                    let (a0, a1, a2, a3) = super::ld_v4_f32(p1.add($off));
                    if $init {
                        $d1 = f0 * a0 + f1 * a1 + f2 * a2 + f3 * a3;
                    } else {
                        $d1 = $d1 + f0 * a0 + f1 * a1 + f2 * a2 + f3 * a3;
                    }
                }
            }};
        }

        let mut de0 = 0.0f32;
        let mut de1 = 0.0f32;
        mxfp8_acc2!(cw.0 as u32, 0, de0, de1, true);
        mxfp8_acc2!((cw.0 >> 32) as u32, 4, de0, de1, false);
        mxfp8_acc2!(cw.1 as u32, 8, de0, de1, false);
        mxfp8_acc2!((cw.1 >> 32) as u32, 12, de0, de1, false);

        let mut do0 = 0.0f32;
        let mut do1 = 0.0f32;
        mxfp8_acc2!(cw.2 as u32, 16, do0, do1, true);
        mxfp8_acc2!((cw.2 >> 32) as u32, 20, do0, do1, false);
        mxfp8_acc2!(cw.3 as u32, 24, do0, do1, false);
        mxfp8_acc2!((cw.3 >> 32) as u32, 28, do0, do1, false);

        let s0 = reduce_half_warp_pair(scl * de0, scl * do0);
        if sub_lane == 0 {
            st_shared_f32_gu(sh_s + ((tok * row_stride + slot_idx) << 2), s0);
        }
        if has1 {
            let s1 = reduce_half_warp_pair(scl * de1, scl * do1);
            if sub_lane == 0 {
                st_shared_f32_gu(sh_s + (((tok + 1) * row_stride + slot_idx) << 2), s1);
            }
        }
        tok += 2;
    }
}

#[inline(always)]
unsafe fn st_cg_i32_gu(p: *mut i32, v: i32) {
    ptx_asm!(
        "st.global.cg.s32 [%0], %1;",
        in("l") p,
        in("r") v,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn st_cg_v4_i32_gu(p: *mut i32, a: i32, b: i32, c: i32, d: i32) {
    ptx_asm!(
        "st.global.cg.v4.s32 [%0], {%1,%2,%3,%4};",
        in("l") p,
        in("r") a,
        in("r") b,
        in("r") c,
        in("r") d,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn ld_cg_v4_f32_gu(p: *const f32) -> (f32, f32, f32, f32) {
    let (a, b, c, d): (f32, f32, f32, f32);
    ptx_asm!(
        "ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];",
        out("=f") a,
        out("=f") b,
        out("=f") c,
        out("=f") d,
        in("l") p,
    );
    (a, b, c, d)
}

#[inline(always)]
unsafe fn shfl_up_i32_gu(v: i32, delta: u32) -> i32 {
    let out: i32;
    ptx_asm!(
        "shfl.sync.up.b32 %0, %1, %2, 0x0, 0xffffffff;",
        out("=r") out,
        in("r") v,
        in("r") delta,
    );
    out
}

#[inline(always)]
unsafe fn atom_shared_add1_u32_s_gu(saddr: u32) {
    let _old: u32;
    ptx_asm!(
        "atom.shared.add.u32 %0, [%1], 1;",
        out("=r") _old,
        in("r") saddr,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn atom_shared_or_u32_s_gu(saddr: u32, mask: u32) {
    let _old: u32;
    ptx_asm!(
        "atom.shared.or.b32 %0, [%1], %2;",
        out("=r") _old,
        in("r") saddr,
        in("r") mask,
        clobber("memory"),
    );
}

/// Wave-4 1-CTA SMEM fused Verify/Batch-16 router (`live_rows in 9..=16`, `ns <= 160`,
/// `ng <= 160`, `5,956 B <= 24,576 B` Bank 0 SMEM, `0` grid barriers):
/// - `FROM_PART5 = true`: directly sums 5 coalesced Split-K=5 BF16 router slices at
///   `DENSE_TC_ROUTER_OFF` (`[s:0..5][tok:0..16][row:0..512]`) and mirrors to `P_R_LOGITS_S7C`.
/// - `FROM_PART5 = false`: reads `0-ULP` SIMT logits directly from `P_R_LOGITS_S7C`.
/// Runs 2 warp-passes (`row = warp; row += 8`) for Top-10 + softmax, then 512-bin SMEM histogram
/// + 2-level warp prefix scan + O(1) 5-word (`160`-bit) parallel bitmask grouping -> `P_R_GC_S7C`,
/// `P_R_GS_S7C` (16-padded per expert), `P_R_NG_S7C`.
#[inline(always)]
unsafe fn s7c_verify_router_1cta_batch16_impl<const FROM_PART5: bool>(
    mut args_u: u64,
    mut dt_u: u64,
    mut tid_u: u32,
    mut sh_s: u32,
    mut live_rows: u32,
) {
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") dt_u,
        inout("+r") tid_u,
        inout("+r") sh_s,
        inout("+r") live_rows,
        clobber("memory"),
    );
    const OFF_SLOTS: u32 = 0; // 160 * 4 B = 640 B
    const OFF_CNT: u32 = 640; // 512 * 4 B = 2,048 B (16 B aligned)
    const OFF_WSUM: u32 = 2_688; // 8 * 4 B = 32 B
    const OFF_WOFF: u32 = 2_720; // 8 * 4 B = 32 B
    const OFF_M: u32 = 2_752; // 160 * 5 * 4 B = 3,200 B (16 B aligned, 160-bit mask/group)
    const OFF_NG: u32 = 5_952; // 4 B (total 5,956 B << 24,576 B)
    const _: () = assert!(
        OFF_CNT % 16 == 0
            && OFF_M % 16 == 0
            && OFF_NG == 5_952
            && 15 + (OFF_NG as usize) + 4 <= 24_576
    );

    if tid_u < 128 {
        super::sts_v4_u32_s(sh_s + OFF_CNT + (tid_u << 4), 0, 0, 0, 0);
    }
    if tid_u < 200 {
        super::sts_v4_u32_s(sh_s + OFF_M + (tid_u << 4), 0, 0, 0, 0);
    }

    let warp = tid_u >> 5;
    let lane = tid_u & 31;
    let logits_base = super::arg_u64(args_u, P_R_LOGITS_S7C) as *mut f32;
    let slot_base = super::arg_u64(args_u, P_R_SLOT_S7C) as *mut i32;
    let rw_base = super::arg_u64(args_u, P_R_RW_S7C) as *mut f32;
    let part_base = if FROM_PART5 {
        *((dt_u as *const u64).add(super::MG_D_DENSE_PART)) as *const f32
    } else {
        core::ptr::null()
    };

    let mut row = warp;
    while row < live_rows {
        let blk = lane * 16;
        let row_logits = logits_base.add((row as usize) * 512);
        let (q0, q1, q2, q3) = if FROM_PART5 {
            let base0 = DENSE_TC_ROUTER_OFF + (row as usize) * 512 + blk as usize;
            let p0 = part_base.add(base0);
            let mut r0 = ld_cg_v4_f32_gu(p0);
            let mut r1 = ld_cg_v4_f32_gu(p0.add(4));
            let mut r2 = ld_cg_v4_f32_gu(p0.add(8));
            let mut r3 = ld_cg_v4_f32_gu(p0.add(12));
            let mut s = 1usize;
            while s < 5 {
                let ps = part_base.add(base0 + s * (16 * 512));
                let a0 = ld_cg_v4_f32_gu(ps);
                let a1 = ld_cg_v4_f32_gu(ps.add(4));
                let a2 = ld_cg_v4_f32_gu(ps.add(8));
                let a3 = ld_cg_v4_f32_gu(ps.add(12));
                r0 = (r0.0 + a0.0, r0.1 + a0.1, r0.2 + a0.2, r0.3 + a0.3);
                r1 = (r1.0 + a1.0, r1.1 + a1.1, r1.2 + a1.2, r1.3 + a1.3);
                r2 = (r2.0 + a2.0, r2.1 + a2.1, r2.2 + a2.2, r2.3 + a2.3);
                r3 = (r3.0 + a3.0, r3.1 + a3.1, r3.2 + a3.2, r3.3 + a3.3);
                s += 1;
            }
            let out_p = row_logits.add(blk as usize);
            if ((row_logits as usize) & 15) == 0 {
                super::st_v4_f32(out_p, r0.0, r0.1, r0.2, r0.3);
                super::st_v4_f32(out_p.add(4), r1.0, r1.1, r1.2, r1.3);
                super::st_v4_f32(out_p.add(8), r2.0, r2.1, r2.2, r2.3);
                super::st_v4_f32(out_p.add(12), r3.0, r3.1, r3.2, r3.3);
            } else {
                *out_p.add(0) = r0.0;
                *out_p.add(1) = r0.1;
                *out_p.add(2) = r0.2;
                *out_p.add(3) = r0.3;
                *out_p.add(4) = r1.0;
                *out_p.add(5) = r1.1;
                *out_p.add(6) = r1.2;
                *out_p.add(7) = r1.3;
                *out_p.add(8) = r2.0;
                *out_p.add(9) = r2.1;
                *out_p.add(10) = r2.2;
                *out_p.add(11) = r2.3;
                *out_p.add(12) = r3.0;
                *out_p.add(13) = r3.1;
                *out_p.add(14) = r3.2;
                *out_p.add(15) = r3.3;
            }
            (r0, r1, r2, r3)
        } else {
            let p = (row_logits as *const f32).add(blk as usize);
            if ((row_logits as usize) & 15) == 0 {
                (
                    ld_cg_v4_f32_gu(p),
                    ld_cg_v4_f32_gu(p.add(4)),
                    ld_cg_v4_f32_gu(p.add(8)),
                    ld_cg_v4_f32_gu(p.add(12)),
                )
            } else {
                (
                    (
                        ld_cg_f32_gu(p),
                        ld_cg_f32_gu(p.add(1)),
                        ld_cg_f32_gu(p.add(2)),
                        ld_cg_f32_gu(p.add(3)),
                    ),
                    (
                        ld_cg_f32_gu(p.add(4)),
                        ld_cg_f32_gu(p.add(5)),
                        ld_cg_f32_gu(p.add(6)),
                        ld_cg_f32_gu(p.add(7)),
                    ),
                    (
                        ld_cg_f32_gu(p.add(8)),
                        ld_cg_f32_gu(p.add(9)),
                        ld_cg_f32_gu(p.add(10)),
                        ld_cg_f32_gu(p.add(11)),
                    ),
                    (
                        ld_cg_f32_gu(p.add(12)),
                        ld_cg_f32_gu(p.add(13)),
                        ld_cg_f32_gu(p.add(14)),
                        ld_cg_f32_gu(p.add(15)),
                    ),
                )
            }
        };

        let mut used = 0u32;
        let mut my_slot = 0i32;
        let mut my_topv = 0.0f32;
        let mut k = 0u32;
        while k < 10 {
            let mut best = -1e30f32;
            let mut bidx = -1i32;
            macro_rules! chk16_b16 {
                ($idx:expr, $val:expr) => {{
                    if (used & (1u32 << $idx)) == 0 && (bidx < 0 || $val > best) {
                        best = $val;
                        bidx = (blk + $idx) as i32;
                    }
                }};
            }
            chk16_b16!(0, q0.0);
            chk16_b16!(1, q0.1);
            chk16_b16!(2, q0.2);
            chk16_b16!(3, q0.3);
            chk16_b16!(4, q1.0);
            chk16_b16!(5, q1.1);
            chk16_b16!(6, q1.2);
            chk16_b16!(7, q1.3);
            chk16_b16!(8, q2.0);
            chk16_b16!(9, q2.1);
            chk16_b16!(10, q2.2);
            chk16_b16!(11, q2.3);
            chk16_b16!(12, q3.0);
            chk16_b16!(13, q3.1);
            chk16_b16!(14, q3.2);
            chk16_b16!(15, q3.3);

            let u0 = best.to_bits();
            let ord = if (u0 & 0x7FFF_FFFF) > 0x7F80_0000 {
                0u32
            } else {
                let u = if u0 == 0x8000_0000 { 0u32 } else { u0 };
                u ^ ((((u as i32) >> 31) as u32) | 0x8000_0000)
            };
            let win_ord = super::redux_max_u32(ord);
            let win_mask = warp::ballot(ord == win_ord);
            let win_lane = win_mask.trailing_zeros();
            let win = shfl_idx_u32(bidx as u32, win_lane) as i32;
            let win_bits = shfl_idx_u32(u0, win_lane);
            let wu = win as u32;
            if wu >= blk && wu < blk + 16 {
                used |= 1u32 << (wu - blk);
            }
            if lane == k {
                my_slot = win;
                my_topv = f32::from_bits(win_bits);
            }
            k += 1;
        }
        let base = f32::from_bits(shfl_idx_u32(my_topv.to_bits(), 0));
        let my_exp = if lane < 10 {
            (my_topv - base).exp()
        } else {
            0.0f32
        };
        let exp_bits = my_exp.to_bits();
        let mut sum = 0.0f32;
        let mut i = 0u32;
        while i < 10 {
            sum += f32::from_bits(shfl_idx_u32(exp_bits, i));
            i += 1;
        }
        if lane < 10 {
            let slot_p = slot_base.add((row as usize) * 10);
            let rw_p = rw_base.add((row as usize) * 10);
            st_cg_i32_gu(slot_p.add(lane as usize), my_slot);
            st_cg_f32_gu(rw_p.add(lane as usize), my_exp / sum);
            st_shared_u32_gu(sh_s + OFF_SLOTS + ((row * 10 + lane) << 2), my_slot as u32);
        }
        row += 8;
    }
    thread::sync_threads();

    // Step 2: 512-bin SMEM histogram + 2-level warp prefix scan + O(1) 5-word bitmask grouping.
    let ns = live_rows * 10;
    if tid_u < ns {
        let raw = ld_shared_u32_gu(sh_s + OFF_SLOTS + (tid_u << 2));
        let e = raw & 511;
        atom_shared_add1_u32_s_gu(sh_s + OFF_CNT + (e << 2));
    }
    thread::sync_threads();

    let e0 = tid_u << 1;
    let e1 = e0 + 1;
    let c0 = ld_shared_u32_gu(sh_s + OFF_CNT + (e0 << 2)) as i32;
    let c1 = ld_shared_u32_gu(sh_s + OFF_CNT + (e1 << 2)) as i32;
    let g0 = if c0 > 0 { 1i32 } else { 0i32 };
    let g1 = if c1 > 0 { 1i32 } else { 0i32 };
    let s = g0 + g1;
    let mut scan = s;
    let x1 = shfl_up_i32_gu(scan, 1);
    if lane >= 1 {
        scan += x1;
    }
    let x2 = shfl_up_i32_gu(scan, 2);
    if lane >= 2 {
        scan += x2;
    }
    let x4 = shfl_up_i32_gu(scan, 4);
    if lane >= 4 {
        scan += x4;
    }
    let x8 = shfl_up_i32_gu(scan, 8);
    if lane >= 8 {
        scan += x8;
    }
    let x16 = shfl_up_i32_gu(scan, 16);
    if lane >= 16 {
        scan += x16;
    }
    if lane == 31 {
        st_shared_u32_gu(sh_s + OFF_WSUM + (warp << 2), scan as u32);
    }
    thread::sync_threads();

    if warp == 0 {
        let v = if lane < 8 {
            ld_shared_u32_gu(sh_s + OFF_WSUM + (lane << 2)) as i32
        } else {
            0i32
        };
        let mut wscan = v;
        let w1 = shfl_up_i32_gu(wscan, 1);
        if lane >= 1 {
            wscan += w1;
        }
        let w2 = shfl_up_i32_gu(wscan, 2);
        if lane >= 2 {
            wscan += w2;
        }
        let w4 = shfl_up_i32_gu(wscan, 4);
        if lane >= 4 {
            wscan += w4;
        }
        if lane < 8 {
            st_shared_u32_gu(sh_s + OFF_WOFF + (lane << 2), (wscan - v) as u32);
        }
        if lane == 7 {
            st_cg_i32_gu(super::arg_u64(args_u, P_R_NG_S7C) as *mut i32, wscan);
            st_shared_u32_gu(sh_s + OFF_NG, wscan as u32);
        }
    }
    thread::sync_threads();

    let excl_base = (ld_shared_u32_gu(sh_s + OFF_WOFF + (warp << 2)) as i32) + (scan - s);
    let grp_cnt = super::arg_u64(args_u, P_R_GC_S7C) as *mut i32;
    let grp_slot = super::arg_u64(args_u, P_R_GS_S7C) as *mut i32;

    if c0 > 0 {
        let grp0 = excl_base;
        st_shared_u32_gu(sh_s + OFF_CNT + (e0 << 2), grp0 as u32);
        st_cg_i32_gu(grp_cnt.add(grp0 as usize), c0);
    }
    if c1 > 0 {
        let grp1 = excl_base + g0;
        st_shared_u32_gu(sh_s + OFF_CNT + (e1 << 2), grp1 as u32);
        st_cg_i32_gu(grp_cnt.add(grp1 as usize), c1);
    }
    thread::sync_threads();

    if tid_u < ns {
        let raw = ld_shared_u32_gu(sh_s + OFF_SLOTS + (tid_u << 2));
        let e = raw & 511;
        let g = ld_shared_u32_gu(sh_s + OFF_CNT + (e << 2));
        atom_shared_or_u32_s_gu(
            sh_s + OFF_M + ((g * 5 + (tid_u >> 5)) << 2),
            1u32 << (tid_u & 31),
        );
    }
    thread::sync_threads();

    let ng_u = ld_shared_u32_gu(sh_s + OFF_NG);
    if tid_u < ng_u {
        let dst = grp_slot.add((tid_u as usize) * 16);
        let mut pos = 0usize;
        let mut first_ms = 0i32;
        let mut w_i = 0u32;
        while w_i < 5 {
            let mut mw = ld_shared_u32_gu(sh_s + OFF_M + ((tid_u * 5 + w_i) << 2));
            let base_bit = (w_i << 5) as i32;
            while mw != 0 {
                let bit = base_bit + mw.trailing_zeros() as i32;
                mw &= mw - 1;
                if pos == 0 {
                    first_ms = bit;
                }
                if pos < 16 {
                    st_cg_i32_gu(dst.add(pos), bit);
                }
                pos += 1;
            }
            w_i += 1;
        }
        if ((dst as usize) & 15) == 0 && pos <= 8 {
            while pos < 8 {
                st_cg_i32_gu(dst.add(pos), first_ms);
                pos += 1;
            }
            st_cg_v4_i32_gu(dst.add(8), first_ms, first_ms, first_ms, first_ms);
            st_cg_v4_i32_gu(dst.add(12), first_ms, first_ms, first_ms, first_ms);
        } else {
            while pos < 16 {
                st_cg_i32_gu(dst.add(pos), first_ms);
                pos += 1;
            }
        }
    }
}

/// Stage-7E Verify `HC_FFN -> MoE` Wave-0 preloader (`10` GPRs `<= 12` GPRs, `0` traps, `0` spills)
/// called by `fused.rs` between `bv_arrive!()` and `bv_wait!()` across all `48` verify/batch layers:
/// pre-issues balanced `176/200` Track A (`bx < 176`: `161 x 3 + 15 x 2 = 513` BF16 router +
/// `w_shscalar` rows, handling `row == 512 -> w_sc` on `bx == 175`) and Track B (`176..376`:
/// `40 x 4 + 160 x 3 = 640` MXFP8 shared Gate/Up pairs) into registers under barrier RTT.
#[inline(always)]
pub(crate) unsafe fn preload_verify_moe_wave0(cx: &Ctx, l: u32) -> F5Wave0Preload {
    if cx.is_barrier_walk() || cx.wt == 0 || cx.args == 0 || FUSED_CTAS != 376 || cx.bx >= 376 {
        return F5Wave0Preload::empty();
    }
    let rows_u = cx.a64(P_ROWS) as u32;
    if rows_u == 0
        || rows_u > super::fused::BATCH_MAX_ROWS
        || (cx.a64(P_GU_FLAGS) & 1) != 0
        || cx.a64(P_M) != 512
        || cx.a64(P_K) != 2560
        || cx.a64(P_SH_M) != 640
    {
        return F5Wave0Preload::empty();
    }
    let wt = cx.wt as *const u64;
    let b = (l as usize) * super::MG_W_STRIDE;
    if *wt.add(b + super::MG_W_TRUNK_MXFP8) == 0 {
        return F5Wave0Preload::empty();
    }
    let w_r = *wt.add(b + super::MG_W_ROUTER);
    let w_sc = *wt.add(b + super::MG_W_SHSCALAR);
    let w_sg = *wt.add(b + super::MG_W_SHG_W);
    let s_sg = *wt.add(b + super::MG_W_SHG_S);
    let w_su = *wt.add(b + super::MG_W_SHU_W);
    let s_su = *wt.add(b + super::MG_W_SHU_S);
    if w_r == 0
        || w_sc == 0
        || w_sg == 0
        || s_sg == 0
        || w_su == 0
        || s_su == 0
        || (((w_r | w_sc | w_sg | w_su) & 31) != 0)
        || (((s_sg | s_su) & 3) != 0)
    {
        return F5Wave0Preload::empty();
    }

    let tid = cx.tid;
    let warp = tid >> 5;
    let lane = tid & 31;
    let simt_0ulp = (cx.a64(P_GU_FLAGS) & P_GU_FLAG_VERIFY_SIMT_0ULP) != 0;
    let has_dense = cx.dt != 0 && *((cx.dt as *const u64).add(super::MG_D_DENSE_PART)) != 0;
    if !simt_0ulp && has_dense {
        if cx.bx < 160 {
            let tile = (cx.bx * 13_108) >> 16;
            let s = cx.bx - tile * 5;
            let r0 = tile << 4;
            let k_w = s * 512 + (warp << 6);
            let r_l = lane >> 1;
            let h32 = lane & 1;
            let wp = (w_r as *const u8).add((r0 + r_l) * 5120 + (k_w + (h32 << 4)) * 2) as *const u32;
            let w0 = w_ldg_v4_u64_l2ef_m(wp);
            // Zero-GPR L2 prefetch of second `k32` router half (`cw1`) under `bv_wait!()` RTT.
            if h32 == 0 {
                prefetch_l2_m((w_r as *const u8).add((r0 + r_l) * 5120 + (k_w + 32) * 2));
            }
            return F5Wave0Preload {
                w0,
                sc0: 0,
                valid: 1,
            };
        } else if cx.bx < 176 {
            if cx.bx == 160 && tid < 40 {
                prefetch_l2_evict_last_m((w_sc as *const u8).add(tid * 128));
            }
            return F5Wave0Preload::empty();
        } else {
            let t_sh = cx.bx - 176;
            let tile = (t_sh * 13_108) >> 16;
            let s = t_sh - tile * 5;
            let r0 = tile << 4;
            let k_w = s * 512 + (warp << 6);
            let g_w = k_w >> 5;
            let r_l = lane >> 1;
            let half_k = lane & 1;
            let w0 = w_ldg_v4_u64_l2ef_m(
                (w_sg as *const u8).add((r0 + r_l) * 2560 + k_w + (half_k << 5)) as *const u32,
            );
            let sc0 = ld_wt_u8((s_sg as *const u8).add((r0 + r_l) * 80 + g_w + half_k)) as u32;
            // Zero-GPR L2 prefetch of Shared Up (`w_su`/`s_su`) under `bv_wait!()` RTT.
            if half_k == 0 {
                prefetch_l2_m((w_su as *const u8).add((r0 + r_l) * 2560 + k_w));
                prefetch_l2_evict_last_m((s_su as *const u8).add((r0 + r_l) * 80 + g_w));
            }
            return F5Wave0Preload { w0, sc0, valid: 1 };
        }
    }

    let half = (lane >> 4) & 1;
    let sub_lane = lane & 15;
    let hw = (warp << 1) + half;

    if cx.bx < 176 {
        let is_3row = cx.bx < 161;
        let r0 = if is_3row {
            cx.bx * 3
        } else {
            483 + (cx.bx - 161) * 2
        };
        let row = r0 + if hw < S_ROUTER { 0 } else { 1 };
        let s = if hw < S_ROUTER { hw } else { hw - S_ROUTER };
        let k0 = s * 256;
        let wp = if row == 512 {
            (w_sc as *const u8).add((k0 + sub_lane * 16) * 2) as *const u32
        } else {
            (w_r as *const u8).add(row * 5120 + (k0 + sub_lane * 16) * 2) as *const u32
        };
        let w0 = w_ldg_v4_u64_l2ef_m(wp);
        // Zero-GPR Wave-1 L2 prefetch overlapped directly with `bv_wait!()` barrier RTT.
        let has_w1 = if is_3row { hw < 14 } else { hw < 4 };
        if has_w1 && (sub_lane & 3) == 0 {
            let k0_1 = if hw < 4 {
                (6 + hw) * 256
            } else {
                (hw - 4) * 256
            };
            let wp1 = if hw < 4 {
                if r0 + 1 == 512 {
                    (w_sc as *const u8).add((k0_1 + sub_lane * 16) * 2)
                } else {
                    (w_r as *const u8).add((r0 + 1) * 5120 + (k0_1 + sub_lane * 16) * 2)
                }
            } else {
                (w_r as *const u8).add((r0 + 2) * 5120 + (k0_1 + sub_lane * 16) * 2)
            };
            prefetch_l2_m(wp1);
        }
        F5Wave0Preload {
            w0,
            sc0: 0,
            valid: 1,
        }
    } else {
        let t_sh = cx.bx - 176;
        let p0 = if t_sh < 40 {
            t_sh * 4
        } else {
            160 + (t_sh - 40) * 3
        };
        let pair_off = if hw < 10 { 0 } else { 1 };
        let loc = if hw < 10 { hw } else { hw - 10 };
        let is_up = loc >= S_SHARED;
        let s = if is_up { loc - S_SHARED } else { loc };
        let row = p0 + pair_off;
        let k0 = s * 512;
        let (wp_b, sp_b) = if is_up {
            (w_su as *const u8, s_su as *const u8)
        } else {
            (w_sg as *const u8, s_sg as *const u8)
        };
        let w0 = w_ldg_v4_u64_l2ef_m(wp_b.add(row * 2560 + k0 + sub_lane * 32) as *const u32);
        let sc0 = if sub_lane < 4 {
            ld_wt_u32_l2el((sp_b.add(row * 80 + s * 16) as *const u32).add(sub_lane))
        } else {
            0u32
        };
        // Zero-GPR Wave-1 & Wave-2 L2 prefetches overlapped directly with `bv_wait!()` barrier RTT.
        let n_slices = if t_sh < 40 { 40usize } else { 30usize };
        if (sub_lane & 3) == 0 {
            let idx1 = 16 + hw;
            if idx1 < n_slices {
                let pair_off1 = ((idx1 as u32 * 6_554) >> 16) as usize;
                let loc1 = idx1 - pair_off1 * 10;
                let is_up1 = loc1 >= S_SHARED;
                let s1 = if is_up1 { loc1 - S_SHARED } else { loc1 };
                let row1 = p0 + pair_off1;
                let (wp1_b, sp1_b) = if is_up1 {
                    (w_su as *const u8, s_su as *const u8)
                } else {
                    (w_sg as *const u8, s_sg as *const u8)
                };
                prefetch_l2_m(wp1_b.add(row1 * 2560 + s1 * 512 + sub_lane * 32));
                if sub_lane == 0 {
                    prefetch_l2_evict_last_m(sp1_b.add(row1 * 80 + s1 * 16));
                }
            }
            let idx2 = 32 + hw;
            if n_slices > 32 && idx2 < n_slices {
                let pair_off2 = ((idx2 as u32 * 6_554) >> 16) as usize;
                let loc2 = idx2 - pair_off2 * 10;
                let is_up2 = loc2 >= S_SHARED;
                let s2 = if is_up2 { loc2 - S_SHARED } else { loc2 };
                let row2 = p0 + pair_off2;
                let (wp2_b, sp2_b) = if is_up2 {
                    (w_su as *const u8, s_su as *const u8)
                } else {
                    (w_sg as *const u8, s_sg as *const u8)
                };
                prefetch_l2_m(wp2_b.add(row2 * 2560 + s2 * 512 + sub_lane * 32));
                if sub_lane == 0 {
                    prefetch_l2_evict_last_m(sp2_b.add(row2 * 80 + s2 * 16));
                }
            }
        }
        F5Wave0Preload { w0, sc0, valid: 1 }
    }
}

/// Stage-7E Verify Phase-1 Track A (`bx in 0..176`): balanced `161 x 3 + 15 x 2 = 513` BF16 rows
/// (`512` router rows + `row 512 = w_shscalar` on `bx == 175`) + `1x`-unpack batch-8 evaluation +
/// compact `1x` `quant_verify_a4_tok1x_tile` (`bx < 40`, `warp < live_u`, `0` `P_A8` write,
/// `1,024 B` SMEM). The 176th arriver CTA runs all-256-thread `fence.acquire.gpu;` + 1-CTA SMEM
/// `run_s7c_verify_router_1cta`, then publishes `V_KEY_ROUTER_GEN`.
#[inline(always)]
unsafe fn s7c_verify_phase1_track_a<const MAX_M: u32>(
    args_u: u64,
    wt_u: u64,
    l_u: u32,
    bx_u: u32,
    tid_u: u32,
    sh_s: u32,
    live_u: u32,
    v_gen: u64,
    preload: F5Wave0Preload,
) {
    const OFF_WIN: u32 = 4_096; // disjoint from `run_s7c_verify_router_1cta` SMEM [0..2,432)
    let is_3row = bx_u < 161;
    let r0 = if is_3row {
        bx_u * 3
    } else {
        483 + (bx_u - 161) * 2
    };
    let warp = tid_u >> 5;
    let lane = tid_u & 31;
    let half = (lane >> 4) & 1;
    let sub_lane = lane & 15;
    let hw = (warp << 1) + half;

    let wt = wt_u as *const u64;
    let b = (l_u as usize) * super::MG_W_STRIDE;
    let w_rp = *wt.add(b + super::MG_W_ROUTER) as *const u8;
    let w_scp = *wt.add(b + super::MG_W_SHSCALAR) as *const u8;
    let x_base = super::arg_u64(args_u, P_X) as *const f32;

    let s0 = if hw < S_ROUTER as u32 { hw } else { hw - S_ROUTER as u32 };
    let k0_0 = s0 * 256;
    let w0_a = if preload.valid != 0 {
        preload.w0
    } else {
        let row0 = r0 + if hw < S_ROUTER as u32 { 0 } else { 1 };
        let wp0 = if row0 == 512 {
            w_scp.add(((k0_0 + sub_lane * 16) * 2) as usize) as *const u32
        } else {
            w_rp.add(((row0 * 5120) + (k0_0 + sub_lane * 16) * 2) as usize) as *const u32
        };
        w_ldg_v4_u64_l2ef_m(wp0)
    };

    let has_w1 = if is_3row { hw < 14 } else { hw < 4 };
    let k0_1 = if hw < 4 {
        (6 + hw) * 256
    } else {
        (hw - 4) * 256
    };
    let w1_a = if has_w1 {
        let wp1 = if hw < 4 {
            if r0 + 1 == 512 {
                w_scp.add(((k0_1 + sub_lane * 16) * 2) as usize) as *const u32
            } else {
                w_rp.add(((r0 + 1) * 5120 + (k0_1 + sub_lane * 16) * 2) as usize) as *const u32
            }
        } else {
            w_rp.add(((r0 + 2) * 5120 + (k0_1 + sub_lane * 16) * 2) as usize) as *const u32
        };
        w_ldg_v4_u64_l2ef_m(wp1)
    } else {
        (0, 0, 0, 0)
    };

    // Overlap compact `1x` `quant_shared` (`40 * live_u <= 640` tiles, `0` `P_A8`, `0` 10x repl) with RTT.
    if bx_u < 40 {
        let mut q_tok = warp;
        while q_tok < live_u {
            super::fused_st_quant_shared::quant_verify_a4_tok1x_tile(args_u, q_tok, bx_u, lane);
            q_tok += 8;
        }
    }

    // Evaluate Wave-0 & Wave-1 across all `tok in 0..live_u` via anti-unrolled 2-token loop.
    eval_gateup_bf16_v4_u64_batch8_global(
        w0_a,
        x_base.add((k0_0 + sub_lane * 16) as usize),
        live_u,
        sub_lane,
        sh_s,
        hw,
        32,
    );
    if has_w1 {
        eval_gateup_bf16_v4_u64_batch8_global(
            w1_a,
            x_base.add((k0_1 + sub_lane * 16) as usize),
            live_u,
            sub_lane,
            sh_s,
            16 + hw,
            32,
        );
    }
    thread::sync_threads();

    // Exact ascending `s = 0..10` reduction per token -> L2-coherent `P_OUT` & `P_SCALAR_OUT`.
    if tid_u < live_u {
        let logits = super::arg_u64(args_u, P_OUT) as *mut f32;
        let base_s = sh_s + (tid_u << 7); // tok * 32 * 4 B
        let row_base = (tid_u as usize) * 512;
        let r0_us = r0 as usize;
        st_cg_f32_gu(logits.add(row_base + r0_us), reduce_10_smem_asc(base_s));
        if r0 + 1 == 512 {
            let sc_out = super::arg_u64(args_u, P_SCALAR_OUT) as *mut f32;
            st_cg_f32_gu(sc_out.add(tid_u as usize), reduce_10_smem_asc(base_s + 40));
        } else {
            st_cg_f32_gu(
                logits.add(row_base + r0_us + 1),
                reduce_10_smem_asc(base_s + 40),
            );
        }
        if is_3row {
            st_cg_f32_gu(
                logits.add(row_base + r0_us + 2),
                reduce_10_smem_asc(base_s + 80),
            );
        }
    }
    thread::sync_threads();

    let nctr = super::arg_u64(args_u, P_DN_NCTR_S7C) as *mut u64;
    if tid_u == 0 {
        let arr_p = nctr.add(S7C_V_KEY_ROUTER * 16);
        let old = atom_release_u64_gu(arr_p, 1);
        let win = if old + 1 == 176 {
            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            st_relaxed_gpu_u64(arr_p, 0);
            1u32
        } else {
            0u32
        };
        st_shared_u32_gu(sh_s + OFF_WIN, win);
    }
    thread::sync_threads();

    let win_r = ld_shared_u32_gu(sh_s + OFF_WIN);
    thread::sync_threads();
    if win_r != 0 {
        ptx_asm!("fence.acquire.gpu;", clobber("memory"));
        if MAX_M <= 8 || live_u <= 8 {
            super::fused_st_moe_router::run_s7c_verify_router_1cta(args_u, tid_u, live_u);
        } else {
            s7c_verify_router_1cta_batch16_impl::<false>(args_u, 0, tid_u, sh_s, live_u);
        }
        thread::sync_threads();
        if tid_u == 0 {
            st_release_gpu_u64_gu(nctr.add(S7C_V_KEY_ROUTER * 16 + 1), v_gen);
        }
    }
}

/// Stage-7E Verify Phase-1 Track B (`bx in 176..376`): balanced atomic-free whole-pair Shared
/// Gate+Up (`40 x 4 + 160 x 3 = 640` pairs, `0 B` `d_dense_part`, `1,536 B` SMEM), narrow `u32`
/// scalars + on-demand weight pointers + zero-GPR Wave-2 `prefetch.global.L2` + anti-unrolled
/// `2`-token `e4m3x4_to_f32x4_hw` loop (`<= 74` peak GPRs, `0/0/0 B` spill across `fused_verify`,
/// `fused_spec_round`, and `fused_batch_decode`), publishing `V_KEY_SH_GEN = v_gen` on 200th arrival.
#[inline(always)]
unsafe fn s7c_verify_phase1_track_b(
    args_u: u64,
    wt_u: u64,
    l_u: u32,
    bx_u: u32,
    tid_u: u32,
    sh_s: u32,
    live_u: u32,
    v_gen: u64,
    preload: F5Wave0Preload,
) {
    let t_sh = bx_u - 176;
    let n_slices = if t_sh < 40 { 40u32 } else { 30u32 };

    let warp = tid_u >> 5;
    let lane = tid_u & 31;
    let half = (lane >> 4) & 1;
    let sub_lane = lane & 15;
    let sc_src = (half << 4) | (sub_lane >> 2);
    let hw = (warp << 1) + half;

    let x_base = super::arg_u64(args_u, P_X) as *const f32;

    macro_rules! load_vtb_wave {
        ($w_idx:expr) => {{
            let idx = ($w_idx) * 16 + hw;
            if idx < n_slices {
                let p0_l = if t_sh < 40 { t_sh * 4 } else { 160 + (t_sh - 40) * 3 };
                let pair_off = (idx * 6_554) >> 16;
                let loc = idx - pair_off * 10;
                let is_up = loc >= S_SHARED as u32;
                let s = if is_up { loc - S_SHARED as u32 } else { loc };
                let row = (p0_l + pair_off) as usize;
                let k0 = s * 512;
                let wt = wt_u as *const u64;
                let b = (l_u as usize) * super::MG_W_STRIDE;
                let (wp_b, sp_b) = if is_up {
                    (
                        *wt.add(b + super::MG_W_SHU_W) as *const u8,
                        *wt.add(b + super::MG_W_SHU_S) as *const u8,
                    )
                } else {
                    (
                        *wt.add(b + super::MG_W_SHG_W) as *const u8,
                        *wt.add(b + super::MG_W_SHG_S) as *const u8,
                    )
                };
                let w = super::w_ldg_v4_u64(
                    wp_b.add(row * 2560 + (k0 + sub_lane * 32) as usize) as *const u32,
                );
                let sc = if sub_lane < 4 {
                    ld_wt_u32_l2el(
                        (sp_b.add(row * 80 + (s * 16) as usize) as *const u32)
                            .add(sub_lane as usize),
                    )
                } else {
                    0u32
                };
                (w, sc, k0, idx, true)
            } else {
                ((0u64, 0u64, 0u64, 0u64), 0u32, 0u32, 0u32, false)
            }
        }};
    }

    macro_rules! prefetch_vtb_wave2_l2 {
        () => {{
            let idx = 32u32 + hw;
            if n_slices > 32 && idx < n_slices && (sub_lane & 3) == 0 {
                let p0_l = t_sh * 4;
                let pair_off = (idx * 6_554) >> 16;
                let loc = idx - pair_off * 10;
                let is_up = loc >= S_SHARED as u32;
                let s = if is_up { loc - S_SHARED as u32 } else { loc };
                let row = (p0_l + pair_off) as usize;
                let k0 = s * 512;
                let wt = wt_u as *const u64;
                let b = (l_u as usize) * super::MG_W_STRIDE;
                let (wp_b, sp_b) = if is_up {
                    (
                        *wt.add(b + super::MG_W_SHU_W) as *const u8,
                        *wt.add(b + super::MG_W_SHU_S) as *const u8,
                    )
                } else {
                    (
                        *wt.add(b + super::MG_W_SHG_W) as *const u8,
                        *wt.add(b + super::MG_W_SHG_S) as *const u8,
                    )
                };
                let pw = wp_b.add(row * 2560 + (k0 + sub_lane * 32) as usize);
                prefetch_l2_m(pw);
                if sub_lane == 0 {
                    let ps = sp_b.add(row * 80 + (s * 16) as usize);
                    prefetch_l2_evict_last_m(ps);
                }
            }
        }};
    }

    macro_rules! eval_vtb_wave {
        ($w:expr, $sc:expr, $k0:expr, $idx:expr, $act:expr) => {{
            let csc = shfl_idx_u32($sc, sc_src);
            if $act {
                let sb = ((csc >> ((sub_lane & 3) * 8)) & 0xFF) as u8;
                let scl = mxfp8_scale_branchless(sb);
                eval_gateup_mxfp8_v4_u64_batch8_global(
                    $w,
                    scl,
                    x_base.add(($k0 + sub_lane * 32) as usize),
                    live_u,
                    sub_lane,
                    sh_s,
                    $idx,
                    48,
                );
            }
        }};
    }

    let loc0 = if hw < 10 { hw } else { hw - 10 };
    let k0_0 = (if loc0 >= S_SHARED as u32 {
        loc0 - S_SHARED as u32
    } else {
        loc0
    }) * 512;
    let (w0, sc0) = if preload.valid != 0 {
        (preload.w0, preload.sc0)
    } else {
        let (w, sc, _, _, _) = load_vtb_wave!(0u32);
        (w, sc)
    };
    let (w1, sc1, k0_1, idx1, act1) = load_vtb_wave!(1u32);
    prefetch_vtb_wave2_l2!();
    eval_vtb_wave!(w0, sc0, k0_0, hw, true);
    eval_vtb_wave!(w1, sc1, k0_1, idx1, act1);
    if n_slices > 32 {
        let (w2, sc2, k0_2, idx2, act2) = load_vtb_wave!(2u32);
        eval_vtb_wave!(w2, sc2, k0_2, idx2, act2);
    }
    thread::sync_threads();

    let n_pairs = if t_sh < 40 { 4u32 } else { 3u32 };
    let mut tok_w = warp;
    while tok_w < live_u {
        if lane < n_pairs {
            let p0 = if t_sh < 40 {
                t_sh * 4
            } else {
                160 + (t_sh - 40) * 3
            };
            let b_s = sh_s + ((tok_w * 48 + lane * 10) << 2);
            let (g0, g1) = lds_v2_f32_gu(b_s);
            let (g2, g3) = lds_v2_f32_gu(b_s + 8);
            let (g4, u0) = lds_v2_f32_gu(b_s + 16);
            let (u1, u2) = lds_v2_f32_gu(b_s + 24);
            let (u3, u4) = lds_v2_f32_gu(b_s + 32);
            let gs = ((((0.0f32 + g0) + g1) + g2) + g3) + g4;
            let us = ((((0.0f32 + u0) + u1) + u2) + u3) + u4;
            let sh_out = super::arg_u64(args_u, P_SH_OUT) as *mut f32;
            st_cg_f32_gu(
                sh_out.add((tok_w * 640 + p0 + lane) as usize),
                gs * sigmoid(gs) * us,
            );
        }
        tok_w += 8;
    }
    thread::sync_threads();

    if tid_u == 0 {
        let nctr = super::arg_u64(args_u, P_DN_NCTR_S7C) as *mut u64;
        let arr_p = nctr.add(S7C_V_KEY_SH * 16);
        let old = atom_release_u64_gu(arr_p, 1);
        if old + 1 == 200 {
            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            st_relaxed_gpu_u64(arr_p, 0);
            st_release_gpu_u64_gu(nctr.add(S7C_V_KEY_SH * 16 + 1), v_gen);
        }
    }
}

/// Native Blackwell Tensor Core Phase-1 Track A (`bx in 0..176`, default ON when
/// `P_GU_FLAGS & P_GU_FLAG_VERIFY_SIMT_0ULP == 0`):
/// - `bx in 0..160`: `32` Router M16 tiles x `5` K-slices (`512` K/CTA = `16,384 B` BF16 weights)
///   using `LDG.E.256` (`w_ldg_v4_u64`) + `mma.sync.aligned.m16n8k16` BF16 on `1x` SMEM-converted
///   `x[0..live_u]` (`<= 16,384 B` Bank 0 SMEM), writing coalesced `[s:0..5][tok:0..8][row:0..512]`
///   slices directly to L2-hot `d_dense_part` (`0` intermediate tile atomics / `P_OUT` roundtrip).
/// - `bx in 160..176` (`16` CTAs): parallel `1x` `quant_verify_a4_tok1x_tile` (`40 * live_u <= 320`
///   tiles across `128` warps) + exact `w_shscalar` BF16 on `bx == 160` -> `P_SCALAR_OUT`.
/// All `176` CTAs bump `S7C_V_KEY_ROUTER`; the 176th arriver runs ONE `fence.acquire.gpu` +
/// `run_s7c_verify_router_1cta_from_part5` + `V_KEY_ROUTER_GEN`.
#[inline(always)]
unsafe fn s7c_verify_phase1_track_a_tc<const MAX_M: u32>(
    args_u: u64,
    wt_u: u64,
    dt_u: u64,
    l_u: u32,
    bx_u: u32,
    tid_u: u32,
    sh_s: u32,
    ext_s: u32,
    live_u: u32,
    v_gen: u64,
    preload: F5Wave0Preload,
) {
    const OFF_WIN: u32 = 4_096; // disjoint from `run_s7c_verify_router_1cta` SMEM [0..2,432)
    let warp = tid_u >> 5;
    let lane = tid_u & 31;
    let nctr = super::arg_u64(args_u, P_DN_NCTR_S7C) as *mut u64;
    let x_base = super::arg_u64(args_u, P_X) as *const f32;
    let wt = wt_u as *const u64;
    let b = (l_u as usize) * super::MG_W_STRIDE;

    let mut _phase1_a = 0u32;
    if bx_u < 160 {
        let tile = (bx_u * 13_108) >> 16; // bx_u / 5, exact for 0..160
        let s = bx_u - tile * 5;
        let r0 = tile << 4;
        let k_w = s * 512 + (warp << 6);
        let w_rp = *wt.add(b + super::MG_W_ROUTER) as *const u8;
        let r_l = lane >> 1;
        let h32 = lane & 1;

        let cw0 = if preload.valid != 0 {
            preload.w0
        } else {
            w_ldg_v4_u64_l2ef_m(
                w_rp.add(((r0 + r_l) as usize) * 5120 + ((k_w + (h32 << 4)) as usize) * 2)
                    as *const u32,
            )
        };
        let cw1 = w_ldg_v4_u64_l2ef_m(
            w_rp.add(((r0 + r_l) as usize) * 5120 + ((k_w + 32 + (h32 << 4)) as usize) * 2)
                as *const u32,
        );

        let warp_x_s = sh_s + (warp << 10);
        let warp_w_s = sh_s + 8_192 + (warp << 10);
        let warp_x_hi_s = ext_s + (warp << 10); // Bank 1 [0..8,192), used only when live_u > 8
        let mut hk = 0u32;
        while hk < 2 {
            let mut sub = 0u32;
            while sub < 2 {
                let v_i = (sub << 5) + lane;
                let t_l = v_i >> 3;
                let k4 = v_i & 7;
                let c16 = k4 >> 1;
                let swz = c16 ^ ((t_l >> 1) & 3);
                let x_off = (hk << 9) + (t_l << 6) + (swz << 4) + ((k4 & 1) << 3);
                let packed = if t_l < live_u {
                    let xp =
                        x_base.add((t_l as usize) * 2560 + (k_w + (hk << 5) + (k4 << 2)) as usize);
                    let v = super::ld_v4_f32(xp);
                    (cvt_rn_bf16x2(v.0, v.1) as u64) | ((cvt_rn_bf16x2(v.2, v.3) as u64) << 32)
                } else {
                    0u64
                };
                st_shared_u64_gu(warp_x_s + x_off, packed);
                if MAX_M > 8 && live_u > 8 {
                    let t_hi = t_l + 8;
                    let packed_hi = if t_hi < live_u {
                        let xp = x_base
                            .add((t_hi as usize) * 2560 + (k_w + (hk << 5) + (k4 << 2)) as usize);
                        let v = super::ld_v4_f32(xp);
                        (cvt_rn_bf16x2(v.0, v.1) as u64) | ((cvt_rn_bf16x2(v.2, v.3) as u64) << 32)
                    } else {
                        0u64
                    };
                    st_shared_u64_gu(warp_x_hi_s + x_off, packed_hi);
                }
                sub += 1;
            }
            hk += 1;
        }

        let a_mat = lane >> 3;
        let a_r = (lane & 7) + ((a_mat & 1) << 3);
        let a_sw = (a_r >> 1) & 3;
        let a_off_k0 = (a_r << 6) + (((a_mat >> 1) ^ a_sw) << 4);
        let a_off_k1 = (a_r << 6) + (((2 + (a_mat >> 1)) ^ a_sw) << 4);
        let b_mat = (lane >> 3) & 1;
        let b_r = lane & 7;
        let b_sw = (b_r >> 1) & 3;
        let b_off_k0 = (b_r << 6) + ((b_mat ^ b_sw) << 4);
        let b_off_k1 = (b_r << 6) + (((2 + b_mat) ^ b_sw) << 4);
        let w_swz0 = (h32 << 1) ^ ((r_l >> 1) & 3);
        let w_swz1 = w_swz0 ^ 1;

        let mut d0 = 0.0f32;
        let mut d1 = 0.0f32;
        let mut d2 = 0.0f32;
        let mut d3 = 0.0f32;
        let mut d4 = 0.0f32;
        let mut d5 = 0.0f32;
        let mut d6 = 0.0f32;
        let mut d7 = 0.0f32;

        macro_rules! eval_tc_r_k32 {
            ($cw:expr, $x_lo_s:expr, $x_hi_s:expr) => {{
                let dst = warp_w_s + (r_l << 6);
                sts_v2_u64_s_gu(dst + (w_swz0 << 4), $cw.0, $cw.1);
                sts_v2_u64_s_gu(dst + (w_swz1 << 4), $cw.2, $cw.3);
                ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
                {
                    let (a0, a1, a2, a3, b0, b1): (u32, u32, u32, u32, u32, u32);
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                        out("=r") a0, out("=r") a1, out("=r") a2, out("=r") a3,
                        in("r") (warp_w_s + a_off_k0),
                    );
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                        out("=r") b0, out("=r") b1,
                        in("r") (($x_lo_s) + b_off_k0),
                    );
                    mma_m16n8k16_bf16(&mut d0, &mut d1, &mut d2, &mut d3, a0, a1, a2, a3, b0, b1);
                    if MAX_M > 8 && live_u > 8 {
                        let (bh0, bh1): (u32, u32);
                        ptx_asm!(
                            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                            out("=r") bh0, out("=r") bh1,
                            in("r") (($x_hi_s) + b_off_k0),
                        );
                        mma_m16n8k16_bf16(
                            &mut d4, &mut d5, &mut d6, &mut d7, a0, a1, a2, a3, bh0, bh1,
                        );
                    }
                }
                {
                    let (a0, a1, a2, a3, b0, b1): (u32, u32, u32, u32, u32, u32);
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                        out("=r") a0, out("=r") a1, out("=r") a2, out("=r") a3,
                        in("r") (warp_w_s + a_off_k1),
                    );
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                        out("=r") b0, out("=r") b1,
                        in("r") (($x_lo_s) + b_off_k1),
                    );
                    mma_m16n8k16_bf16(&mut d0, &mut d1, &mut d2, &mut d3, a0, a1, a2, a3, b0, b1);
                    if MAX_M > 8 && live_u > 8 {
                        let (bh0, bh1): (u32, u32);
                        ptx_asm!(
                            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                            out("=r") bh0, out("=r") bh1,
                            in("r") (($x_hi_s) + b_off_k1),
                        );
                        mma_m16n8k16_bf16(
                            &mut d4, &mut d5, &mut d6, &mut d7, a0, a1, a2, a3, bh0, bh1,
                        );
                    }
                }
            }};
        }

        eval_tc_r_k32!(cw0, warp_x_s, warp_x_hi_s);
        ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        eval_tc_r_k32!(cw1, warp_x_s + 512, warp_x_hi_s + 512);
        thread::sync_threads();

        let rr = lane >> 2;
        let t0 = (lane & 3) << 1;
        let w_red = sh_s + (warp << 9);
        st_shared_f32_gu(w_red + (((t0 << 4) + rr) << 2), d0);
        st_shared_f32_gu(w_red + (((t0 << 4) + rr + 8) << 2), d2);
        st_shared_f32_gu(w_red + ((((t0 + 1) << 4) + rr) << 2), d1);
        st_shared_f32_gu(w_red + ((((t0 + 1) << 4) + rr + 8) << 2), d3);
        if MAX_M > 8 && live_u > 8 {
            let w_red_hi = sh_s + 4_096 + (warp << 9);
            st_shared_f32_gu(w_red_hi + (((t0 << 4) + rr) << 2), d4);
            st_shared_f32_gu(w_red_hi + (((t0 << 4) + rr + 8) << 2), d6);
            st_shared_f32_gu(w_red_hi + ((((t0 + 1) << 4) + rr) << 2), d5);
            st_shared_f32_gu(w_red_hi + ((((t0 + 1) << 4) + rr + 8) << 2), d7);
        }
        thread::sync_threads();

        // Direct coalesced slice-major store `[s:0..5][tok:0..p_stride][row:0..512]` (0 per-tile atomics!).
        let part_base = *((dt_u as *const u64).add(super::MG_D_DENSE_PART)) as *mut f32;
        if tid_u < (live_u << 4) {
            let tok = tid_u >> 4;
            let row_l = tid_u & 15;
            let is_hi = if MAX_M > 8 { tok >> 3 } else { 0u32 };
            let t8 = if MAX_M > 8 { tok & 7 } else { tok };
            let mut sum = 0.0f32;
            let mut w_i = 0u32;
            let bank_off = (is_hi << 12) + (((t8 << 4) + row_l) << 2);
            while w_i < 8 {
                sum += ld_shared_f32_gu(sh_s + (w_i << 9) + bank_off);
                w_i += 1;
            }
            let p_stride = if MAX_M <= 8 || live_u <= 8 { 8u32 } else { 16u32 };
            let p_idx = DENSE_TC_ROUTER_OFF
                + ((s * p_stride + tok) as usize) * 512
                + (r0 + row_l) as usize;
            st_cg_f32_gu(part_base.add(p_idx), sum);
        }
        thread::sync_threads();
        _phase1_a = 1u32;
    } else {
        let q_cta = bx_u - 160;
        if q_cta == 0 {
            let half = (lane >> 4) & 1;
            let sub_lane = lane & 15;
            let hw = (warp << 1) + half;
            if hw < S_ROUTER as u32 {
                let w_scp = *wt.add(b + super::MG_W_SHSCALAR) as *const u8;
                let k0 = hw * 256;
                let cw = w_ldg_v4_u64_l2el_m(
                    w_scp.add(((k0 + sub_lane * 16) * 2) as usize) as *const u32,
                );
                eval_gateup_bf16_v4_u64_batch8_global(
                    cw,
                    x_base.add((k0 + sub_lane * 16) as usize),
                    live_u,
                    sub_lane,
                    sh_s,
                    hw,
                    16,
                );
            }
            thread::sync_threads();
            if tid_u < live_u {
                let sc_out = super::arg_u64(args_u, P_SCALAR_OUT) as *mut f32;
                st_cg_f32_gu(sc_out.add(tid_u as usize), reduce_10_smem_asc(sh_s + (tid_u << 6)));
            }
        }
        let total_q = live_u * 40;
        let mut q_idx = (q_cta << 3) + warp;
        while q_idx < total_q {
            let q_tok = (q_idx * 1_639) >> 16; // q_idx / 40, exact for 0..2759 (>> 640)
            let q_ki = q_idx - q_tok * 40;
            super::fused_st_quant_shared::quant_verify_a4_tok1x_tile(args_u, q_tok, q_ki, lane);
            q_idx += 128;
        }
        thread::sync_threads();
        if tid_u == 0 {
            let q_arr_p = nctr.add(S7C_V_KEY_QUANT * 16);
            let old_q = atom_release_u64_gu(q_arr_p, 1);
            if old_q + 1 == 16 {
                ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                st_relaxed_gpu_u64(q_arr_p, 0);
                st_release_gpu_u64_gu(nctr.add(S7C_V_KEY_QUANT * 16 + 1), v_gen);
            }
        }
        _phase1_a = 2u32;
    }

    let _ = _phase1_a;
    if tid_u == 0 {
        let arr_p = nctr.add(S7C_V_KEY_ROUTER * 16);
        let old = atom_release_u64_gu(arr_p, 1);
        let win = if old + 1 == 176 {
            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            st_relaxed_gpu_u64(arr_p, 0);
            1u32
        } else {
            0u32
        };
        st_shared_u32_gu(sh_s + OFF_WIN, win);
    }
    thread::sync_threads();
    let win_r = ld_shared_u32_gu(sh_s + OFF_WIN);
    thread::sync_threads();
    if win_r != 0 {
        ptx_asm!("fence.acquire.gpu;", clobber("memory"));
        if MAX_M <= 8 || live_u <= 8 {
            super::fused_st_moe_router::run_s7c_verify_router_1cta_from_part5(
                args_u, dt_u, tid_u, live_u,
            );
        } else {
            s7c_verify_router_1cta_batch16_impl::<true>(args_u, dt_u, tid_u, sh_s, live_u);
        }
        thread::sync_threads();
        if tid_u == 0 {
            st_release_gpu_u64_gu(nctr.add(S7C_V_KEY_ROUTER * 16 + 1), v_gen);
        }
    }
}

/// Native Blackwell Tensor Core Phase-1 Track B (`bx in 176..376`, default ON when
/// `P_GU_FLAGS & P_GU_FLAG_VERIFY_SIMT_0ULP == 0`):
/// - `40` Shared Gate+Up M16 tiles x `5` K-slices (`512` K/CTA = `16,896 B` MXFP8 weights+scales).
/// - `1x` per-warp MXFP8 quantization of `x[0..live_u]` (`live_u <= 16`) into Bank 0 SMEM
///   (`<= 16,896 B` total including `warp_w_s`) + `LDG.E.256` (`w_ldg_v4_u64`) weight-once streaming
///   into `mma_m16n8k32_e4m3` (`QMMA.SF`) for both `lo8` (`0..8`) and `hi8` (`8..live_u`), storing
///   Gate warp-partials into Bank 1 (`ext_s`, `<= 8,192 B`) so peak accumulator GPRs stay at `8`!
/// - Self-closing 5-slice reduction + SwiGLU -> `P_SH_OUT[0..live_u]` + `V_KEY_SH_GEN = v_gen`
///   on the 40th completed M16 tile (`<= 16,896 B` Bank 0, `<= 8,192 B` Bank 1).
#[inline(always)]
unsafe fn s7c_verify_phase1_track_b_tc<const MAX_M: u32>(
    args_u: u64,
    wt_u: u64,
    dt_u: u64,
    l_u: u32,
    bx_u: u32,
    tid_u: u32,
    sh_s: u32,
    ext_s: u32,
    live_u: u32,
    v_gen: u64,
    preload: F5Wave0Preload,
) {
    const OFF_WIN: u32 = 8_192;
    const _: () = assert!(15 + 16_896 <= 24_576 && 8_192 <= 24_576 && 15 + (OFF_WIN as usize) + 4 <= 24_576);
    let t_sh = bx_u - 176;
    let tile = (t_sh * 13_108) >> 16; // t_sh / 5, exact for 0..200
    let s = t_sh - tile * 5;
    let r0 = tile << 4;
    let warp = tid_u >> 5;
    let lane = tid_u & 31;
    let k_w = s * 512 + (warp << 6);
    let g_w = k_w >> 5;
    let r_l = lane >> 1;
    let half_k = lane & 1;

    let wt = wt_u as *const u64;
    let b = (l_u as usize) * super::MG_W_STRIDE;
    let w_sg = *wt.add(b + super::MG_W_SHG_W) as *const u8;
    let s_sg = *wt.add(b + super::MG_W_SHG_S) as *const u8;
    let w_su = *wt.add(b + super::MG_W_SHU_W) as *const u8;
    let s_su = *wt.add(b + super::MG_W_SHU_S) as *const u8;

    let (cwg, scg) = if preload.valid != 0 {
        (preload.w0, preload.sc0 as u8)
    } else {
        (
            w_ldg_v4_u64_l2ef_m(
                w_sg.add(((r0 + r_l) as usize) * 2560 + (k_w + (half_k << 5)) as usize)
                    as *const u32,
            ),
            ld_wt_u8(s_sg.add(((r0 + r_l) as usize) * 80 + (g_w + half_k) as usize)),
        )
    };
    let cwu = w_ldg_v4_u64_l2ef_m(
        w_su.add(((r0 + r_l) as usize) * 2560 + (k_w + (half_k << 5)) as usize) as *const u32,
    );
    let scu = ld_wt_u8(s_su.add(((r0 + r_l) as usize) * 80 + (g_w + half_k) as usize));

    let x_base = super::arg_u64(args_u, P_X) as *const f32;
    let warp_x_s = sh_s + (warp << 9);
    let warp_sfb_s = sh_s + 4_096 + (warp << 4);
    let warp_sfa_s = sh_s + 4_224 + (warp << 5);
    let warp_w_s = sh_s + 4_480 + (warp << 10);
    let warp_x_hi_s = sh_s + 12_672 + (warp << 9); // [12,672..16,768), only when live_u > 8
    let warp_sfb_hi_s = sh_s + 16_768 + (warp << 4); // [16,768..16,896), only when live_u > 8

    let h16 = lane >> 4;
    let in16 = lane & 12;
    macro_rules! quant_x_sh_half {
        ($tok_off:expr, $dst_x:expr, $dst_sfb:expr) => {{
            let mut hk = 0u32;
            while hk < 2 {
                let mut t8 = 0u32;
                while t8 < 8 {
                    let swz_h = h16 ^ ((t8 >> 2) & 1);
                    let tok = ($tok_off) + t8;
                    if tok < live_u {
                        let v =
                            *x_base.add((tok as usize) * 2560 + (k_w + (hk << 5) + lane) as usize);
                        let av_bits = v.to_bits() & 0x7FFF_FFFF;
                        let amax = f32::from_bits(super::redux_max_u32(if av_bits > 0x7F80_0000 {
                            0u32
                        } else {
                            av_bits
                        }));
                        let sb = super::prompt_mma::pm_ue8m0_for_e4m3(amax);
                        let sv = scale_finite(v, super::prompt_mma::pm_ue8m0_inv(sb));
                        let nb = warp::shuffle_xor_f32(sv, 1);
                        let p2 = super::prompt_mma::pm_cvt_e4m3x2(sv, nb) as u32;
                        let p2_hi = shfl_idx_u32(p2, lane ^ 2);
                        if (lane & 3) == 0 {
                            st_shared_u32_gu(
                                ($dst_x) + (hk << 8) + (t8 << 5) + (swz_h << 4) + in16,
                                p2 | (p2_hi << 16),
                            );
                        }
                        if lane == 0 {
                            st_shared_u8_gu(($dst_sfb) + (hk << 3) + t8, sb);
                        }
                    } else {
                        if (lane & 3) == 0 {
                            st_shared_u32_gu(
                                ($dst_x) + (hk << 8) + (t8 << 5) + (swz_h << 4) + in16,
                                0u32,
                            );
                        }
                        if lane == 0 {
                            st_shared_u8_gu(($dst_sfb) + (hk << 3) + t8, 0u8);
                        }
                    }
                    t8 += 1;
                }
                hk += 1;
            }
        }};
    }
    quant_x_sh_half!(0u32, warp_x_s, warp_sfb_s);
    if MAX_M > 8 && live_u > 8 {
        quant_x_sh_half!(8u32, warp_x_hi_s, warp_sfb_hi_s);
    }
    ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));

    let rr = lane >> 2;
    let sfa_lo = (((lane & 1) << 3) | rr) & 15;
    let sfa_hi = if sfa_lo + 4 < 16 { sfa_lo + 4 } else { sfa_lo };
    let a_row_ld = lane & 15;
    let a_h_ld = (lane >> 4) ^ ((a_row_ld >> 2) & 1);
    let a_ld_off = (a_row_ld << 5) + (a_h_ld << 4);
    let b_row_ld = lane & 7;
    let b_h_ld = ((lane >> 3) & 1) ^ ((b_row_ld >> 2) & 1);
    let b_ld_off = (b_row_ld << 5) + (b_h_ld << 4);
    let w_swz0 = (r_l >> 2) & 1;

    let (b0_0, b0_1, b1_0, b1_1): (u32, u32, u32, u32);
    ptx_asm!(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
        out("=r") b0_0, out("=r") b0_1, in("r") warp_x_s + b_ld_off,
    );
    ptx_asm!(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
        out("=r") b1_0, out("=r") b1_1, in("r") warp_x_s + 256 + b_ld_off,
    );
    let sfb0 = ld_shared_u8_gu(warp_sfb_s + rr);
    let sfb1 = ld_shared_u8_gu(warp_sfb_s + 8 + rr);

    let mut d0 = 0.0f32;
    let mut d1 = 0.0f32;
    let mut d2 = 0.0f32;
    let mut d3 = 0.0f32;
    let mut d4 = 0.0f32;
    let mut d5 = 0.0f32;
    let mut d6 = 0.0f32;
    let mut d7 = 0.0f32;

    macro_rules! eval_tc_sh_proj {
        ($cw:expr, $scb:expr) => {{
            let dst = warp_w_s + (half_k << 9) + (r_l << 5);
            sts_v2_u64_s_gu(dst + (w_swz0 << 4), $cw.0, $cw.1);
            sts_v2_u64_s_gu(dst + ((w_swz0 ^ 1) << 4), $cw.2, $cw.3);
            st_shared_u8_gu(warp_sfa_s + (half_k << 4) + r_l, $scb);
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
            {
                let (a0, a1, a2, a3): (u32, u32, u32, u32);
                ptx_asm!(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                    out("=r") a0, out("=r") a1, out("=r") a2, out("=r") a3,
                    in("r") (warp_w_s + a_ld_off),
                );
                let sfa = ld_shared_u8_gu(warp_sfa_s + sfa_lo)
                    | (ld_shared_u8_gu(warp_sfa_s + sfa_hi) << 8);
                super::mma_m16n8k32_e4m3(
                    &mut d0, &mut d1, &mut d2, &mut d3, a0, a1, a2, a3, b0_0, b0_1, sfa, sfb0,
                );
                if MAX_M > 8 && live_u > 8 {
                    let (bh0, bh1): (u32, u32);
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                        out("=r") bh0, out("=r") bh1, in("r") (warp_x_hi_s + b_ld_off),
                    );
                    let sfb0_hi = ld_shared_u8_gu(warp_sfb_hi_s + rr);
                    super::mma_m16n8k32_e4m3(
                        &mut d4, &mut d5, &mut d6, &mut d7, a0, a1, a2, a3, bh0, bh1, sfa, sfb0_hi,
                    );
                }
            }
            {
                let (a0, a1, a2, a3): (u32, u32, u32, u32);
                ptx_asm!(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                    out("=r") a0, out("=r") a1, out("=r") a2, out("=r") a3,
                    in("r") (warp_w_s + 512 + a_ld_off),
                );
                let sfa = ld_shared_u8_gu(warp_sfa_s + 16 + sfa_lo)
                    | (ld_shared_u8_gu(warp_sfa_s + 16 + sfa_hi) << 8);
                super::mma_m16n8k32_e4m3(
                    &mut d0, &mut d1, &mut d2, &mut d3, a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1,
                );
                if MAX_M > 8 && live_u > 8 {
                    let (bh0, bh1): (u32, u32);
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                        out("=r") bh0, out("=r") bh1, in("r") (warp_x_hi_s + 256 + b_ld_off),
                    );
                    let sfb1_hi = ld_shared_u8_gu(warp_sfb_hi_s + 8 + rr);
                    super::mma_m16n8k32_e4m3(
                        &mut d4, &mut d5, &mut d6, &mut d7, a0, a1, a2, a3, bh0, bh1, sfa, sfb1_hi,
                    );
                }
            }
        }};
    }

    let t0 = (lane & 3) << 1;
    // 1. Evaluate Shared Gate (`cwg`) -> store per-warp partials to Bank 1 (`ext_s`), zero accs.
    eval_tc_sh_proj!(cwg, scg);
    {
        let g_red = ext_s + (warp << 9);
        st_shared_f32_gu(g_red + (((t0 << 4) + rr) << 2), d0);
        st_shared_f32_gu(g_red + (((t0 << 4) + rr + 8) << 2), d2);
        st_shared_f32_gu(g_red + ((((t0 + 1) << 4) + rr) << 2), d1);
        st_shared_f32_gu(g_red + ((((t0 + 1) << 4) + rr + 8) << 2), d3);
        if MAX_M > 8 && live_u > 8 {
            let g_red_hi = ext_s + 4_096 + (warp << 9);
            st_shared_f32_gu(g_red_hi + (((t0 << 4) + rr) << 2), d4);
            st_shared_f32_gu(g_red_hi + (((t0 << 4) + rr + 8) << 2), d6);
            st_shared_f32_gu(g_red_hi + ((((t0 + 1) << 4) + rr) << 2), d5);
            st_shared_f32_gu(g_red_hi + ((((t0 + 1) << 4) + rr + 8) << 2), d7);
        }
    }
    d0 = 0.0f32;
    d1 = 0.0f32;
    d2 = 0.0f32;
    d3 = 0.0f32;
    if MAX_M > 8 {
        d4 = 0.0f32;
        d5 = 0.0f32;
        d6 = 0.0f32;
        d7 = 0.0f32;
    }
    ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));

    // 2. Evaluate Shared Up (`cwu`) -> sync Bank 0 reads -> store per-warp partials to Bank 0 (`sh_s`).
    eval_tc_sh_proj!(cwu, scu);
    thread::sync_threads();
    {
        let u_red = sh_s + (warp << 9);
        st_shared_f32_gu(u_red + (((t0 << 4) + rr) << 2), d0);
        st_shared_f32_gu(u_red + (((t0 << 4) + rr + 8) << 2), d2);
        st_shared_f32_gu(u_red + ((((t0 + 1) << 4) + rr) << 2), d1);
        st_shared_f32_gu(u_red + ((((t0 + 1) << 4) + rr + 8) << 2), d3);
        if MAX_M > 8 && live_u > 8 {
            let u_red_hi = sh_s + 4_096 + (warp << 9);
            st_shared_f32_gu(u_red_hi + (((t0 << 4) + rr) << 2), d4);
            st_shared_f32_gu(u_red_hi + (((t0 << 4) + rr + 8) << 2), d6);
            st_shared_f32_gu(u_red_hi + ((((t0 + 1) << 4) + rr) << 2), d5);
            st_shared_f32_gu(u_red_hi + ((((t0 + 1) << 4) + rr + 8) << 2), d7);
        }
    }
    thread::sync_threads();

    let part_base = *((dt_u as *const u64).add(super::MG_D_DENSE_PART)) as *mut f32;
    let proj = tid_u >> 7; // 0 = Gate (ext_s), 1 = Up (sh_s)
    let t8 = (tid_u >> 4) & 7;
    let row_l = tid_u & 15;
    let src_bank = if proj == 0 { ext_s } else { sh_s };
    if MAX_M <= 8 || live_u <= 8 {
        if t8 < live_u {
            let mut sum = 0.0f32;
            let mut w_i = 0u32;
            let p_off = ((t8 << 4) + row_l) << 2;
            while w_i < 8 {
                sum += ld_shared_f32_gu(src_bank + (w_i << 9) + p_off);
                w_i += 1;
            }
            let p_idx = DENSE_TC_SH_OFF
                + ((tile * 5 + s) as usize) * 256
                + (proj as usize) * 128
                + ((t8 << 4) + row_l) as usize;
            st_cg_f32_gu(part_base.add(p_idx), sum);
        }
    } else {
        let mut half_tok = 0u32;
        while half_tok < 2 {
            let tok = (half_tok << 3) + t8;
            if tok < live_u {
                let mut sum = 0.0f32;
                let mut w_i = 0u32;
                let p_off = (half_tok << 12) + (((t8 << 4) + row_l) << 2);
                while w_i < 8 {
                    sum += ld_shared_f32_gu(src_bank + (w_i << 9) + p_off);
                    w_i += 1;
                }
                let p_idx = DENSE_TC_SH_OFF_B16
                    + ((tile * 5 + s) as usize) * 512
                    + (proj as usize) * 256
                    + ((tok << 4) + row_l) as usize;
                st_cg_f32_gu(part_base.add(p_idx), sum);
            }
            half_tok += 1;
        }
    }
    thread::sync_threads();

    let nctr = super::arg_u64(args_u, P_DN_NCTR_S7C) as *mut u64;
    if tid_u == 0 {
        let t_arr = nctr.add((S7C_V_KEY_TC_SH_BASE + tile as usize) * 16);
        let old = atom_release_u64_gu(t_arr, 1);
        let t_win = if old + 1 == 5 {
            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            st_relaxed_gpu_u64(t_arr, 0);
            1u32
        } else {
            0u32
        };
        st_shared_u32_gu(sh_s + OFF_WIN, t_win);
    }
    thread::sync_threads();

    if ld_shared_u32_gu(sh_s + OFF_WIN) != 0 {
        ptx_asm!("fence.acquire.gpu;", clobber("memory"));
        if tid_u < (live_u << 4) {
            let t_o = tid_u >> 4;
            let r_o = tid_u & 15;
            let (g_base, slice_stride, u_off) = if MAX_M <= 8 || live_u <= 8 {
                (
                    DENSE_TC_SH_OFF + (tile as usize) * (5 * 256) + ((t_o << 4) + r_o) as usize,
                    256usize,
                    128usize,
                )
            } else {
                (
                    DENSE_TC_SH_OFF_B16
                        + (tile as usize) * (5 * 512)
                        + ((t_o << 4) + r_o) as usize,
                    512usize,
                    256usize,
                )
            };
            let u_base = g_base + u_off;
            let gs = (((ld_cg_f32_gu(part_base.add(g_base))
                + ld_cg_f32_gu(part_base.add(g_base + slice_stride)))
                + ld_cg_f32_gu(part_base.add(g_base + slice_stride * 2)))
                + ld_cg_f32_gu(part_base.add(g_base + slice_stride * 3)))
                + ld_cg_f32_gu(part_base.add(g_base + slice_stride * 4));
            let us = (((ld_cg_f32_gu(part_base.add(u_base))
                + ld_cg_f32_gu(part_base.add(u_base + slice_stride)))
                + ld_cg_f32_gu(part_base.add(u_base + slice_stride * 2)))
                + ld_cg_f32_gu(part_base.add(u_base + slice_stride * 3)))
                + ld_cg_f32_gu(part_base.add(u_base + slice_stride * 4));
            let sh_out = super::arg_u64(args_u, P_SH_OUT) as *mut f32;
            st_cg_f32_gu(
                sh_out.add((t_o as usize) * 640 + (r0 + r_o) as usize),
                gs * sigmoid(gs) * us,
            );
        }
        thread::sync_threads();
        if tid_u == 0 {
            let arr_p = nctr.add(S7C_V_KEY_SH * 16);
            let old = atom_release_u64_gu(arr_p, 1);
            if old + 1 == 40 {
                ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                st_relaxed_gpu_u64(arr_p, 0);
                st_release_gpu_u64_gu(nctr.add(S7C_V_KEY_SH * 16 + 1), v_gen);
            }
        }
    }
}

/// Internal `FUSED_CTAS`-CTA barrier on Verify fallback `d_moe_nctr` keys `750..755`
/// (guarantees synthetic/non-MXFP8/`live_rows > 8` fallback paths never touch `VERIFY_BANK`).
/// Reloads `nctr` and derives `sub_gen` from `S7C_V_KEY_GEN` inside `tid_u == 0` so neither
/// `nctr` (`2` GPRs) nor `base_sub` (`2` GPRs) stays live across the 6 fallback stages.
#[inline(always)]
unsafe fn s7c_verify_fallback_sync(
    args_u: u64,
    tid_u: u32,
    arr_key: usize,
    gen_key: usize,
    step_tag: u64,
    bump_global_gen: bool,
) {
    ptx_asm!("bar.sync 2, 256;", clobber("memory"));
    if tid_u == 0 {
        let nctr = super::arg_u64(args_u, P_DN_NCTR_S7C) as *mut u64;
        let gen_slot = nctr.add(S7C_V_KEY_GEN * 16);
        let cur_g = ld_relaxed_gpu_u64_gu(gen_slot as *const u64);
        let mut sub_gen = if bump_global_gen {
            (cur_g.wrapping_add(1) << 3) | step_tag
        } else {
            (cur_g << 3) | step_tag
        };
        // Prevent reordering the `S7C_V_KEY_GEN` read past the `arr_p` atomic below.
        ptx_asm!("", inout("+l") sub_gen, clobber("memory"));
        let arr_p = nctr.add(arr_key * 16);
        let gen_p = nctr.add(gen_key * 16);
        let old = atom_release_u64_gu(arr_p, 1);
        if old + 1 == FUSED_CTAS as u64 {
            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            st_relaxed_gpu_u64(arr_p, 0);
            if bump_global_gen {
                atom_release_u64_gu(gen_slot, 1);
            }
            st_release_gpu_u64_gu(gen_p, sub_gen);
        }
        while ld_relaxed_gpu_u64_gu(gen_p as *const u64) != sub_gen {}
    }
    ptx_asm!("bar.sync 2, 256;", clobber("memory"));
    ptx_asm!("fence.acquire.gpu;", clobber("memory"));
}

/// Stage-7E Verify Unified MoE Fusion (`6 -> 1` bar x `48` layers = `-240` grid barriers,
/// `d_moe_nctr` keys `640..760`, `0 B` `d_dense_part` from `moe_gateup`, `0`-ULP `Plain == Spec`,
/// peak SMEM `<= 20,783 B <= 24,576 B`, `0/0/0 B` local spills):
/// - **Phase 1**: Balanced `176/200` Dual-Track `batch8` Verify GateUp (`bx < 176` Track A BF16
///   router + compact `1x` `quant_verify_a4_tok1x_tile` + 1-CTA SMEM fused `[A1]+[B]+[C]` router
///   -> `V_KEY_ROUTER_GEN`; `bx >= 176` Track B atomic-free whole-pair Shared Gate+Up ->
///   `V_KEY_SH_GEN`), with `1x` weight unpack across all `live_u <= 8` tokens.
/// - **Phase 2 & 3 (Folded `shdown` + ALL `376/376` CTAs Routed GU + Phase-Rotated Down)**:
///   - `40` SM-spread CTAs (`bx >= 296 && (bx & 1) == 0`) first run folded `run_s7c_verify_shdown_20`
///     (`1` 64-col colblk/CTA = `42.24 KB`, `20,499 B` SMEM) and map to the lightest `r_gu in 336..376`.
///   - ALL `376/376` CTAs run `run_s7c_verify_gu_unified` (`16`-col 2-Way-Warp-Split-K, `ng * 40`
///     blocks, `20,783 B` SMEM, per-expert `exp_gen[g_idx]` at `40` arrivals) followed immediately by
///     phase-rotated `run_s7c_verify_down_unified` (`r_dn = (r_gu - rem_gu) mod 376`, `11,123 B` SMEM,
///     self-closing `colblk` finalizer at `live_rows * 10 + 1`).
#[inline(always)]
pub(crate) unsafe fn run_s7c_verify_moe_unified(
    cx: &Ctx,
    l: u32,
    live_rows: u32,
    preload: F5Wave0Preload,
) {
    run_s7c_verify_moe_unified_cap::<16>(cx, l, live_rows, preload);
}

/// Re-derive effective `live_rows` locally from read-only kernel param `aux_u` (and guarded
/// `B_NUM_ROWS` when `MAX_M > 8 && B_ROW_META_PTR != 0`) behind an opaque scalar fence so
/// `live_rows` is NEVER held in a GPR across `fast_s7c_verify` or the cold fallback arm (`0 B` spill).
#[inline(always)]
unsafe fn s7c_ver_eff_live_from_aux<const MAX_M: u32>(
    args_u: u64,
    aux_u: u64,
    rows_u: u32,
) -> u32 {
    let mut lr = if MAX_M <= 8 || super::arg_u64(args_u, GU_B_ROW_META_PTR_WORD) == 0 {
        let v = (aux_u & 0xF) as u32;
        if v > super::fused::VERIFY_W {
            super::fused::VERIFY_W
        } else {
            v
        }
    } else {
        let v = (aux_u & 0x1F) as u32;
        if v != 0 {
            v
        } else {
            super::arg_u64(args_u, GU_B_NUM_ROWS_WORD) as u32
        }
    };
    ptx_asm!("", inout("+r") lr);
    if lr > 0 && lr <= rows_u {
        lr
    } else {
        rows_u
    }
}

#[inline(always)]
pub(crate) unsafe fn run_s7c_verify_moe_unified_cap<const MAX_M: u32>(
    cx: &Ctx,
    l: u32,
    live_rows: u32,
    preload: F5Wave0Preload,
) {
    let _ = live_rows;
    const {
        assert!(MAX_M == 8 || MAX_M == 16);
    }
    if cx.is_barrier_walk() {
        return;
    }

    let fast_s7c_verify = {
        let wt = cx.wt as *const u64;
        let b = (l as usize) * super::MG_W_STRIDE;
        let nctr = cx.ap::<u64>(P_DN_NCTR_S7C);
        let rows_u = cx.a64(P_ROWS) as u32;
        let eff_live = s7c_ver_eff_live_from_aux::<MAX_M>(cx.args, cx.aux, rows_u);

        if nctr.is_null() || rows_u == 0 || eff_live == 0 {
            super::refuse_trap();
        }

        if *wt.add(b + super::MG_W_TRUNK_MXFP8) == 0 {
        super::refuse_trap();
    }
        let w_r = *wt.add(b + super::MG_W_ROUTER);
        let w_sc = *wt.add(b + super::MG_W_SHSCALAR);
        let w_sg = *wt.add(b + super::MG_W_SHG_W);
        let s_sg = *wt.add(b + super::MG_W_SHG_S);
        let w_su = *wt.add(b + super::MG_W_SHU_W);
        let s_su = *wt.add(b + super::MG_W_SHU_S);
        let aligned32 = w_r != 0
            && w_sc != 0
            && w_sg != 0
            && s_sg != 0
            && w_su != 0
            && s_su != 0
            && (((w_r | w_sc | w_sg | w_su) & 31) == 0)
            && (((s_sg | s_su) & 3) == 0);

        let p_x = cx.a64(P_X);
        let p_out = cx.a64(P_OUT);
        let p_sc_out = cx.a64(P_SCALAR_OUT);
        let p_sh_out = cx.a64(P_SH_OUT);
        let p_a4 = cx.a64(P_GU_A4_S7C);
        let p_asc = cx.a64(P_GU_ASC_S7C);
        let p_sd_out = cx.a64(P_SD_OUT_S7C);
        let p_gu_flags = cx.a64(P_GU_FLAGS);

        let w_shd = *wt.add(b + super::MG_W_SHD_W);
        let s_shd = *wt.add(b + super::MG_W_SHD_S);
        let w_t2c = *wt.add(b + super::MG_W_T2C);
        let p_gu_codes = cx.a64(P_GU_CODES_S7C);
        let gu_w32_ok = p_gu_codes != 0 && {
            let cp = p_gu_codes as *const u64;
            let wg = *cp.add((l as usize) * 3);
            let wu = *cp.add((l as usize) * 3 + 1);
            wg != 0 && wu != 0 && (((wg | wu) & 31) == 0)
        };
        aligned32
            && gu_w32_ok
            && FUSED_CTAS == 376
            && rows_u <= super::fused::BATCH_MAX_ROWS
            && eff_live <= MAX_M
            && (p_gu_flags & 1) == 0
            && p_x != 0
            && (p_x & 15) == 0
            && cx.a64(P_M) == 512
            && cx.a64(P_K) == 2560
            && cx.a64(P_SH_M) == 640
            && cx.a64(P_X_STRIDE) == 2560
            && cx.a64(P_OUT_STRIDE) == 512
            && cx.a64(P_SCALAR_STRIDE) == 1
            && cx.a64(P_SH_STRIDE) == 640
            && p_out != 0
            && p_out == cx.a64(P_R_LOGITS_S7C)
            && cx.a64(P_R_LOGITS_STRIDE_S7C) == 512
            && cx.a64(P_R_NE_S7C) == 512
            && cx.a64(P_R_SLOT_S7C) != 0
            && cx.a64(P_R_SLOT_S7C) == cx.a64(P_GU_SLOT_S7C)
            && cx.a64(P_R_SLOT_S7C) == cx.a64(P_DN_SLOT_S7C)
            && cx.a64(P_R_SLOT_STRIDE_S7C) == 10
            && cx.a64(P_R_RW_S7C) != 0
            && cx.a64(P_R_RW_S7C) == cx.a64(P_DN_RW_S7C)
            && cx.a64(P_R_RW_STRIDE_S7C) == 10
            && cx.a64(P_R_GC_S7C) != 0
            && cx.a64(P_R_GS_S7C) != 0
            && cx.a64(P_R_NG_S7C) != 0
            && cx.a64(P_QS_X_S7C) == p_x
            && cx.a64(P_QS_X_STRIDE_S7C) == 2560 * 4
            && p_a4 != 0
            && (p_a4 & 15) == 0
            && p_asc != 0
            && (p_asc & 3) == 0
            && cx.a64(P_GU_SCALES_S7C) != 0
            && cx.a64(P_GU_WSC_S7C) != 0
            && cx.a64(P_GU_K_S7C) == 2560
            && cx.a64(P_GU_N_S7C) == 640
            && cx.a64(P_GU_A4D_S7C) != 0
            && (cx.a64(P_GU_A4D_S7C) & 15) == 0
            && cx.a64(P_GU_A4D_S7C) == cx.a64(P_DN_A4_S7C)
            && cx.a64(P_GU_ASCD_S7C) != 0
            && (cx.a64(P_GU_ASCD_S7C) & 3) == 0
            && cx.a64(P_GU_ASCD_S7C) == cx.a64(P_DN_ASC_S7C)
            && p_sh_out != 0
            && (p_sh_out & 15) == 0
            && p_sh_out == cx.a64(P_SD_X_S7C)
            && p_sd_out != 0
            && p_sd_out == cx.a64(P_DN_SH_S7C)
            && p_sc_out != 0
            && p_sc_out == cx.a64(P_DN_GATE_S7C)
            && cx.a64(P_SD_M_S7C) == 2560
            && cx.a64(P_SD_K_S7C) == 640
            && cx.a64(P_SD_XROW_S7C) == 640
            && cx.a64(P_SD_OUTROW_S7C) == 2560
            && cx.a64(P_DN_PART_S7C) != 0
            && cx.a64(P_DN_OUT_S7C) != 0
            && cx.a64(P_DN_K_S7C) == 640
            && cx.a64(P_DN_N_S7C) == 2560
            && w_shd != 0
            && (w_shd & 31) == 0
            && s_shd != 0
            && (s_shd & 3) == 0
            && w_t2c != 0
            && (w_t2c & 31) == 0
            && *wt.add(b + super::MG_W_T2S) != 0
            && *wt.add(b + super::MG_W_WS2) != 0
    };

    if fast_s7c_verify {
        let args_u = snap_u64_ro_gu(cx.args);
        let wt_u = snap_u64_ro_gu(cx.wt);
        let dt_u = snap_u64_ro_gu(cx.dt);
        let l_u = snap_u32_ro_gu(l);
        let bx_u = snap_u32_ro_gu(cx.bx as u32);
        let tid_u = snap_u32_ro_gu(cx.tid as u32);
        let rows_f = super::arg_u64(args_u, P_ROWS) as u32;
        let raw_live = s7c_ver_eff_live_from_aux::<MAX_M>(args_u, cx.aux, rows_f);
        let live_u = snap_u32_ro_gu(if MAX_M <= 8 && raw_live > 8 {
            8
        } else {
            raw_live
        });
        let nctr_f = super::arg_u64(args_u, P_DN_NCTR_S7C) as *const u64;
        let gen_u = snap_u64_ro_gu(
            ld_relaxed_gpu_u64_gu(nctr_f.add(S7C_V_KEY_GEN * 16)).wrapping_add(1),
        );
        let sh_s = (shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8) + 15) & !15;
        let ext_s = shared::cvta_generic_to_shared_u32(cx.sh_ext_u8(0) as *const u8);

        // ---- Phase 1: Balanced 176/200 Dual-Track Verify/Batch-16 GateUp + 1-CTA Router + Compact `1x` Quant ----
        super::fused::stimer_mark_moe(dt_u, wt_u, args_u, 0);
        let simt_0ulp = (super::arg_u64(args_u, P_GU_FLAGS) & P_GU_FLAG_VERIFY_SIMT_0ULP) != 0;
        let has_dense_tc =
            dt_u != 0 && *((dt_u as *const u64).add(super::MG_D_DENSE_PART)) != 0;
        if !simt_0ulp && has_dense_tc {
            if bx_u < 176 {
                s7c_verify_phase1_track_a_tc::<MAX_M>(
                    args_u, wt_u, dt_u, l_u, bx_u, tid_u, sh_s, ext_s, live_u, gen_u, preload,
                );
            } else {
                s7c_verify_phase1_track_b_tc::<MAX_M>(
                    args_u, wt_u, dt_u, l_u, bx_u, tid_u, sh_s, ext_s, live_u, gen_u, preload,
                );
            }
        } else if bx_u < 176 {
            s7c_verify_phase1_track_a::<MAX_M>(
                args_u, wt_u, l_u, bx_u, tid_u, sh_s, live_u, gen_u, preload,
            );
        } else {
            s7c_verify_phase1_track_b(
                args_u, wt_u, l_u, bx_u, tid_u, sh_s, live_u, gen_u, preload,
            );
        }
        thread::sync_threads();

        // ---- Phase 1 -> Phase 2a opaque register-lifetime fence ----
        let mut args2 = args_u;
        let mut wt2 = wt_u;
        let mut dt2 = dt_u;
        let mut l2 = l_u;
        let mut bx2 = bx_u;
        let mut tid2 = tid_u;
        let mut live2 = live_u;
        let mut gen2 = gen_u;
        ptx_asm!(
            "",
            inout("+l") args2,
            inout("+l") wt2,
            inout("+l") dt2,
            inout("+r") l2,
            inout("+r") bx2,
            inout("+r") tid2,
            inout("+r") live2,
            inout("+l") gen2,
            clobber("memory"),
        );
        super::fused::stimer_mark_moe(dt2, wt2, args2, 1);
        let cx2 = Ctx {
            bx: bx2 as usize,
            tid: tid2 as usize,
            dt: dt2,
            wt: wt2,
            args: args2,
            aux: 0,
        };

        // ---- Phase 2a: Folded 80-CTA Verify shdown (`32` rows = `2` m16 tiles/CTA on `296..376`) ----
        if bx2 >= 296 {
            let sd_half = bx2 - 296;
            super::fused_st_moe_shdown::run_s7c_verify_shdown_20_cap::<MAX_M>(
                &cx2, l2, sd_half, live2, gen2,
            );
            thread::sync_threads();
            super::fused::stimer_mark_moe(dt2, wt2, args2, 2);
        }

        // ---- Phase 2a -> Phase 2b opaque register-lifetime fence ----
        let mut args2b = args2;
        let mut wt2b = wt2;
        let mut dt2b = dt2;
        let mut l2b = l2;
        let mut bx2b = bx2;
        let mut tid2b = tid2;
        let mut live2b = live2;
        let mut gen2b = gen2;
        ptx_asm!(
            "",
            inout("+l") args2b,
            inout("+l") wt2b,
            inout("+l") dt2b,
            inout("+r") l2b,
            inout("+r") bx2b,
            inout("+r") tid2b,
            inout("+r") live2b,
            inout("+l") gen2b,
            clobber("memory"),
        );
        let cx2b = Ctx {
            bx: bx2b as usize,
            tid: tid2b as usize,
            dt: dt2b,
            wt: wt2b,
            args: args2b,
            aux: 0,
        };

        // ---- Phase 2b & 3: ALL 376/376 CTAs in Routed GU + Dynamic/Phase-Rotated Down ----
        let r_gu = bx2b;
        let gu_gx = super::fused_st_moe_gu::run_s7c_verify_gu_unified_cap::<MAX_M>(
            &cx2b, l2b, r_gu, live2b, gen2b,
        );
        thread::sync_threads();

        // ---- Phase 2b -> Phase 3 opaque register-lifetime fence ----
        let mut args3 = args2b;
        let mut wt3 = wt2b;
        let mut dt3 = dt2b;
        let mut l3 = l2b;
        let mut bx3 = bx2b;
        let mut tid3 = tid2b;
        let mut r_gu3 = r_gu;
        let mut live3 = live2b;
        let mut gen3 = gen2b;
        let mut gu_gx3 = gu_gx;
        ptx_asm!(
            "",
            inout("+l") args3,
            inout("+l") wt3,
            inout("+l") dt3,
            inout("+r") l3,
            inout("+r") bx3,
            inout("+r") tid3,
            inout("+r") r_gu3,
            inout("+r") live3,
            inout("+l") gen3,
            inout("+r") gu_gx3,
            clobber("memory"),
        );
        super::fused::stimer_mark_moe(dt3, wt3, args3, 3);
        let cx3 = Ctx {
            bx: bx3 as usize,
            tid: tid3 as usize,
            dt: dt3,
            wt: wt3,
            args: args3,
            aux: 0,
        };
        super::fused_st_moe_down::run_s7c_verify_down_unified_cap::<MAX_M>(
            &cx3, l3, r_gu3, live3, gen3, gu_gx3,
        );
        super::fused::stimer_mark_moe(dt3, wt3, args3, 4);
        return;
    }

    // Fallback (`!trunk_mxfp8` / unaligned / `live_rows > MAX_M` / synthetic shapes): preserves exact
    // 6-stage Verify semantics without touching `VERIFY_BANK` using disjoint `d_moe_nctr` `750..755`.
    // Re-read `(bx, tid)` freshly from special registers at each stage boundary and re-derive
    // `eff_live_fb` locally from constant kernel param `cx.aux` / `B_NUM_ROWS` right at `cxf5`
    // so neither `bx`/`tid` nor `live_rows` occupies persistent GPRs across the fallback stages.
    let mut fb_args = cx.args;
    let mut fb_wt = cx.wt;
    let mut fb_dt = cx.dt;
    let mut fb_l = l;
    macro_rules! fb_fence {
        () => {{
            let fb_bx: u32;
            let fb_tid: u32;
            ptx_asm!(
                "{ .reg .u32 %%tx, %%ty; mov.u32 %4, %%ctaid.x; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %5, %%ty, 32, %%tx; }",
                inout("+l") fb_args,
                inout("+l") fb_wt,
                inout("+l") fb_dt,
                inout("+r") fb_l,
                out("=r") fb_bx,
                out("=r") fb_tid,
                clobber("memory"),
            );
            Ctx {
                bx: fb_bx as usize,
                tid: fb_tid as usize,
                dt: fb_dt,
                wt: fb_wt,
                args: fb_args,
                aux: 0,
            }
        }};
    }

    let cxf1 = fb_fence!();
    run_pre_narrow(&cxf1, fb_l);
    s7c_verify_fallback_sync(fb_args, cxf1.tid as u32, S7C_V_KEY_FB_ARR1, S7C_V_KEY_FB_GEN1, 1, true);

    let cxf2 = fb_fence!();
    super::fused_st_moe_router::run_pre_s7c_fb_phase1(&cxf2, fb_l);
    s7c_verify_fallback_sync(fb_args, cxf2.tid as u32, S7C_V_KEY_FB_ARR2, S7C_V_KEY_FB_GEN2, 2, false);

    let cxf3 = fb_fence!();
    super::fused_st_moe_router::run_pre_s7c_fb_phase2(&cxf3);
    s7c_verify_fallback_sync(fb_args, cxf3.tid as u32, S7C_V_KEY_FB_ARR3, S7C_V_KEY_FB_GEN3, 3, false);

    let cxf4 = fb_fence!();
    super::fused_st_moe_router::run_pre_s7c_fb_phase3(&cxf4);
    thread::sync_threads();
    super::fused_st_quant_shared::run_pre(&cxf4, fb_l);
    s7c_verify_fallback_sync(fb_args, cxf4.tid as u32, S7C_V_KEY_FB_ARR1, S7C_V_KEY_FB_GEN1, 4, false);

    let cxf5 = fb_fence!();
    let rows_fb = cxf5.a64(P_ROWS) as u32;
    let eff_live_fb = s7c_ver_eff_live_from_aux::<MAX_M>(fb_args, cx.aux, rows_fb);
    super::fused_st_moe_gu::run_verify(&cxf5, fb_l, eff_live_fb);
    ptx_asm!("bar.sync 2, 256;", clobber("memory"));

    let cxf6 = fb_fence!();
    super::fused_st_moe_shdown::run_pre(&cxf6, fb_l);
    s7c_verify_fallback_sync(fb_args, cxf6.tid as u32, S7C_V_KEY_FB_ARR2, S7C_V_KEY_FB_GEN2, 5, false);

    let cxf7 = fb_fence!();
    super::fused_st_moe_down::run_pre_narrow(&cxf7, fb_l);
}

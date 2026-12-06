// Stage `hc_up` (id S_HC_UP = 3). Contract: ../fused.rs.
// Native MXFP8 (`F8_E4M3` [10240, 320] + `U8` UE8M0/32 [10240, 10]) single-path kernel
// (`inject_w` [4, 10240] remains BF16):
//   - Decode `M = 1` (`run`, `run_s7_after_down`):
//     Full-8-warp (`128` x 2-lane sub-warps) `LDG.256` (`w_ldg_v4_u64`) + hardware
//     `cvt.rn.f16x2.e4m3x2` against XOR-swizzled `sh_lo` + `tanh.approx.f32` gate;
//     under `run_s7_after_down` (`WAIT_LO_CTR`), folds `A_INJ_PART[0..16)` produced by
//     `hc_down`'s fused `mix_inject_proj` directly into `A_INJ_OUT` (0 global `xn` inject re-reads).
//   - Wide-W Prefill (`W = 17..=2048`, `run_pre_w`):
//     Native `MXFP8 m16n8k32` (`QMMA.SF`) Tensor Core (`BM=64, BN=64, BK=128`, `4x2` warps,
//     `16,896 B <= 24,576 B`), looping `c = 0..4` with coalesced FP32 `b.xn` SMEM fold +
//     `tanh.approx.f32` `0.25*sigmoid`, emitting `b.cur` + fused `b.cur_e4m3`/`b.cur_sc`
//     (`b.inject` already computed in `hc_down_mxfp8_wide_tc` `mix_inject_proj`).
//   - Verify (`M <= 8`), Batch (`M <= 16`), & Narrow Prefill (`W <= 16`)
//     (`run_s7c_verify_after_down`, `run_pre_w_narrow`, `run_verify`, `run_batched`):
//     1-wave native MXFP8 `m16n8k32` (`QMMA.SF`) reading native `A_W`/`A_SC` and `P_HC_UP+0/+1`
//     banks directly + parallel 8-warp BF16 `inject`.
// Native MXFP8 only: zero target-HC BF16 paths, zero sidecar tables, zero BF16 shadow slabs.

use super::fused::{Ctx, FUSED_CTAS};
use super::*;

pub const GRID: (u32, u32) = (2592, 1);
pub const BLOCK: usize = 128;
/// Arena window [1028, 1160) (`ARENA_FOLD_BASE = 1160`).
pub const SH_F32: usize = SH_BASE + 132;

const A0: usize = super::fused::S_HC_UP as usize * super::fused::ARG_STRIDE;
const A_W: usize = A0 + 0;
const A_SC: usize = A0 + 1;
const A_XN: usize = A0 + 2;
const A_LO: usize = A0 + 3;
const A_CUR: usize = A0 + 4;
const A_INJW: usize = A0 + 5;
const A_INJ_OUT: usize = A0 + 6;
const A_INJ_PART: usize = A0 + 7;
const A_INJ_CTR: usize = A0 + 8;
const A_M: usize = A0 + 9;
const A_K: usize = A0 + 10;
const A_KN: usize = A0 + 11;
const A_GATE: usize = A0 + 12;

/// Phase 2 Verify [32..48) slots (`S_HC_UP = 3`).
const V_LO: usize = A0 + 32;
const V_XN: usize = A0 + 33;
const V_GATE: usize = A0 + 34;

const _: () = assert!(V_GATE - A0 == 34 && V_GATE < A0 + super::fused::ARG_STRIDE);

pub const HEAD_TAP: u32 = 96;
const PRE_W: usize = 16;
const PRE_W_MAX: u32 = 2048;
const BATCH_MAX_ROWS: u32 = 16;
const VERIFY_W: u32 = super::fused::VERIFY_ROWS_MAX;
const P_BASE_UP: usize = super::fused::P_HC_UP as usize * super::fused::ARG_STRIDE; // 3584
/// Wide-`W` fused MXFP8 `cur` output slots in `P_HC_UP`:
const P_CUR_E4M3: usize = P_BASE_UP + 20; // b.cur_e4m3 [W, 2560] u8 (0 = skip E4M3 emit)
const P_CUR_SC: usize = P_BASE_UP + 21; // b.cur_sc [W, 80] u8 (0 = skip E4M3 emit)

const _: () = assert!(
    PRE_W == 16
        && PRE_W_MAX == 2048
        && BATCH_MAX_ROWS == 16
        && VERIFY_W == 8
        && P_BASE_UP == 3584
        && P_CUR_E4M3 == 3604
        && P_CUR_SC == 3605
);

use super::ld_v4_f32 as lo_ldg_v4;
use super::nc_ldg_v4_u32 as w_ldg_v4;

#[inline(always)]
unsafe fn refuse_unfilled_window() {
    ptx_asm!("trap;");
}

/// Fast Blackwell SFU `0.25 * sigmoid(x)` via `tanh.approx.f32`:
/// `0.25 * (0.5 * (1.0 + tanh_approx(0.5 * x))) = tanh_approx(0.5 * x) * 0.125 + 0.125`.
/// Folds the exact power-of-2 `1/4` stream-mean scale into the outer `0.5` (`0.125 = 2^-3`),
/// eliminating `__cuda_sm20_rcp_rn_f32_slowpath` and removing the post-sum `* 0.25` multiply.
#[inline(always)]
fn hc_sigmoid_tanh_q(x: f32) -> f32 {
    let t: f32;
    unsafe {
        ptx_asm!("tanh.approx.f32 %0, %1;", out("=f") t, in("f") x * 0.5f32);
    }
    t.mul_add(0.125f32, 0.125f32)
}

/// GPU-scope release-only 64-bit atomic add (+n): drains prior stores to GPU scope
/// without issuing `CCTL.IVALL` on non-finisher CTAs.
#[inline(always)]
unsafe fn atom_add_release_u64(ctr: *mut u64, n: u64) -> u64 {
    let old: u64;
    ptx_asm!(
        "atom.release.gpu.global.add.u64 %0, [%1], %2;",
        out("=l") old,
        in("l") ctr as *const u64 as u64,
        in("l") n,
        clobber("memory"),
    );
    old
}

#[inline(always)]
unsafe fn shfl_xor_u32(v: u32, mask: u32) -> u32 {
    let out: u32;
    ptx_asm!(
        "shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;",
        out("=r") out,
        in("r") v,
        in("r") mask,
    );
    out
}

#[inline(always)]
unsafe fn hc_up_ld_nc_u8(p: *const u8) -> u32 {
    let v: u32;
    ptx_asm!("ld.global.nc.u8 %0, [%1];", out("=r") v, in("l") p as u64);
    v
}

#[inline(always)]
unsafe fn hc_up_ld_nc_u16(p: *const u8) -> u32 {
    let v: u32;
    ptx_asm!("ld.global.nc.u16 %0, [%1];", out("=r") v, in("l") p as u64);
    v
}

#[inline(always)]
unsafe fn hc_up_ld_nc_f32(p: *const f32) -> f32 {
    let v: f32;
    ptx_asm!("ld.global.nc.f32 %0, [%1];", out("=f") v, in("l") p as u64);
    v
}

#[inline(always)]
unsafe fn hc_up_ld_nc_v4_f32(p: *const f32) -> (f32, f32, f32, f32) {
    let (a, b, c, d): (f32, f32, f32, f32);
    ptx_asm!(
        "ld.global.nc.v4.f32 {%0,%1,%2,%3}, [%4];",
        out("=f") a,
        out("=f") b,
        out("=f") c,
        out("=f") d,
        in("l") p as u64,
    );
    (a, b, c, d)
}

#[inline(always)]
unsafe fn hc_up_cp_async16_s(saddr: u32, src: *const u8) {
    ptx_asm!(
        "cp.async.cg.shared.global [%0], [%1], 16;",
        in("r") saddr,
        in("l") src as u64,
        clobber("memory"),
    );
}

/// Hardware Blackwell E4M3x4 -> F32x4 unpack (`cvt.rn.f16x2.e4m3x2` + `cvt.f32.f16`).
#[inline(always)]
unsafe fn e4m3x4_to_f32x4_hw(w_u32: u32) -> (f32, f32, f32, f32) {
    let (fa, fb, fc, fd): (f32, f32, f32, f32);
    ptx_asm!(
        "{ .reg .b16 %%hlo, %%hhi, %%h0, %%h1, %%h2, %%h3; \
           .reg .b32 %%f2a, %%f2b; \
           mov.b32 {%%hlo, %%hhi}, %4; \
           cvt.rn.f16x2.e4m3x2 %%f2a, %%hlo; \
           cvt.rn.f16x2.e4m3x2 %%f2b, %%hhi; \
           mov.b32 {%%h0, %%h1}, %%f2a; \
           mov.b32 {%%h2, %%h3}, %%f2b; \
           cvt.f32.f16 %0, %%h0; \
           cvt.f32.f16 %1, %%h1; \
           cvt.f32.f16 %2, %%h2; \
           cvt.f32.f16 %3, %%h3; }",
        out("=f") fa,
        out("=f") fb,
        out("=f") fc,
        out("=f") fd,
        in("r") w_u32,
    );
    (fa, fb, fc, fd)
}

/// Raw-`u64` single-row 32-element E4M3 x FP32 unscaled dot product against XOR-swizzled
/// SMEM `sh_lo` (`0`-way SMEM bank conflicts).
#[inline(always)]
unsafe fn dot32_e4m3_sh_u64(x_base: u32, sx16: u32, w: (u64, u64, u64, u64)) -> f32 {
    let (x0, x1, x2, x3) = super::lds_v4_f32_s(x_base + sx16);
    let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw(w.0 as u32);
    let mut d_lo = f0 * x0;
    let mut d_hi = f1 * x1;
    d_lo = f2.mul_add(x2, d_lo);
    d_hi = f3.mul_add(x3, d_hi);

    macro_rules! step {
        ($q:expr, $ww:expr) => {{
            let (x0, x1, x2, x3) = super::lds_v4_f32_s(x_base + ((($q) << 4) ^ sx16));
            let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw($ww);
            d_lo = f0.mul_add(x0, d_lo);
            d_hi = f1.mul_add(x1, d_hi);
            d_lo = f2.mul_add(x2, d_lo);
            d_hi = f3.mul_add(x3, d_hi);
        }};
    }
    step!(1u32, (w.0 >> 32) as u32);
    step!(2u32, w.1 as u32);
    step!(3u32, (w.1 >> 32) as u32);
    step!(4u32, w.2 as u32);
    step!(5u32, (w.2 >> 32) as u32);
    step!(6u32, w.3 as u32);
    step!(7u32, (w.3 >> 32) as u32);
    d_lo + d_hi
}

#[inline(always)]
unsafe fn inj_part_fold8(p: *const f32) -> f32 {
    let (a0, a1, a2, a3) = lo_ldg_v4(p);
    let mut acc = 0.0f32;
    acc += a0;
    acc += a1;
    acc += a2;
    acc += a3;
    let (b0, b1, b2, b3) = lo_ldg_v4(p.add(4));
    acc += b0;
    acc += b1;
    acc += b2;
    acc += b3;
    acc
}

const _: () = assert!(8usize * 4 == 32 && 32 % 16 == 0 && 8 % 4 == 0);

/// 8-element BF16x2 x FP32 dot product (used strictly for BF16 `inject_w`).
#[inline(always)]
fn dot8_bf16_f32(
    wf: (u32, u32, u32, u32),
    la: (f32, f32, f32, f32),
    lb: (f32, f32, f32, f32),
) -> f32 {
    let w0 = f32::from_bits((wf.0 & 0xFFFF) << 16);
    let w1 = f32::from_bits(wf.0 & 0xFFFF_0000);
    let w2 = f32::from_bits((wf.1 & 0xFFFF) << 16);
    let w3 = f32::from_bits(wf.1 & 0xFFFF_0000);
    let w4 = f32::from_bits((wf.2 & 0xFFFF) << 16);
    let w5 = f32::from_bits(wf.2 & 0xFFFF_0000);
    let w6 = f32::from_bits((wf.3 & 0xFFFF) << 16);
    let w7 = f32::from_bits(wf.3 & 0xFFFF_0000);
    (w0 * la.0 + w1 * la.1)
        + (w2 * la.2 + w3 * la.3)
        + (w4 * lb.0 + w5 * lb.1)
        + (w6 * lb.2 + w7 * lb.3)
}

/// Lazy-unpack 8-element BF16x2 x FP32 dot product for preloaded BF16 `inject_w` (`w_ldg_v4_u64`).
#[inline(always)]
fn dot8_bf16_u64_f32(
    q0: u64,
    q1: u64,
    la: (f32, f32, f32, f32),
    lb: (f32, f32, f32, f32),
) -> f32 {
    dot8_bf16_f32(
        (q0 as u32, (q0 >> 32) as u32, q1 as u32, (q1 >> 32) as u32),
        la,
        lb,
    )
}

// ===========================================================================
// Decode M = 1 Fast LDG.256 MXFP8 Pipe (`128` x 2-lane sub-warps) + BF16 inject
// ===========================================================================
/// Arena word `[2600..2602)` (`8 B` aligned) holding `hc_target: u64` stamped by
/// `fused_st_hc_down::run_s7_norm_down_up` (`S7-F6`), strictly disjoint from `sh_lo[0..320)`
/// and `sh_blk[320..460)`.
const S7_SH_TARGET_WORD: usize = 2600;
const _: () = assert!(
    S7_SH_TARGET_WORD % 2 == 0
        && 320 + 140 <= S7_SH_TARGET_WORD
        && S7_SH_TARGET_WORD + 2 <= super::fused::ARENA_WIRED_MAX
);

/// Shared Decode `M = 1` native MXFP8 `hc_up` + concurrent Warp-7 BF16 `inject`:
/// - Each CTA owns `n_items in {6, 7}` x `4` streams x `5` blocks (`64 B` = `2` lanes x `32 B`
///   `LDG.256` = `2` exact 32-element MXFP8 groups) = `120` or `140` blocks.
/// - Wave 0 (`b0 = 0..120/128`, `128` x 2-lane sub-warps) covers `100%` of 6-item CTAs and
///   `91.4%` of 7-item CTAs in ONE single `w_ldg_v4_u64` + 1 scale byte!
/// - Tail Wave 1 (`b1 = 128..140` on 7-item CTAs, `w_id == 0` only) loads the remaining 12 blocks.
/// - On the 32 6-item inject CTAs (`!head && w_id == 7 && r_m < 4`), Warp 7 pre-issues BF16
///   `inject_w` (`wi0, wi1`) in the freed `w1/w2` slots alongside its Wave-0 `up` load (`sub2 < 120`).
/// - When `WAIT_LO_CTR == true` (`run_s7_after_down`), pre-issues ALL weights BEFORE Warp 0 spins
///   on `hc_lo_ctr >= sh_target`, stages XOR-swizzled `sh_lo[0..320)`, and runs `fence.acquire.gpu`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn hc_up_decode_mxfp8_impl<const WAIT_LO_CTR: bool>(
    cx: &Ctx,
    args_u: u64,
    bx_u: u32,
    tid_u: u32,
    tap_u: u32,
    hc_lo_ctr: *mut u64,
) {
    let w_id = thread::threadIdx_y() as u32;
    let lane = tid_u & 31;
    let head = tap_u == HEAD_TAP;
    let bank_w = arg_u64(args_u, A_W) as *const u64;
    let bank_sc = arg_u64(args_u, A_SC) as *const u64;
    let w_chk = if tap_u <= HEAD_TAP && !bank_w.is_null() {
        *bank_w.add(tap_u as usize) as *const u8
    } else {
        core::ptr::null()
    };
    let sc_chk = if tap_u <= HEAD_TAP && !bank_sc.is_null() {
        *bank_sc.add(tap_u as usize) as *const u8
    } else {
        core::ptr::null()
    };
    let bank_inj = arg_u64(args_u, A_INJW) as *const u64;
    let inj_w_chk = if head || tap_u > HEAD_TAP || bank_inj.is_null() {
        0usize
    } else {
        *bank_inj.add(tap_u as usize) as usize
    };
    let m = arg_u64(args_u, A_M) as u32;
    let kk_chk = arg_u64(args_u, A_K) as u32;
    let kn_chk = arg_u64(args_u, A_KN) as u32;
    let lo_u = arg_u64(args_u, A_LO);
    let inj_part_u = arg_u64(args_u, A_INJ_PART);
    let ok = FUSED_CTAS == 376
        && tap_u <= HEAD_TAP
        && m == 2560
        && kk_chk == 320
        && kn_chk == 10240
        && !w_chk.is_null()
        && ((w_chk as usize) & 31) == 0
        && !sc_chk.is_null()
        && (head || (inj_w_chk != 0 && (inj_w_chk & 31) == 0))
        && lo_u != 0
        && (lo_u & 15) == 0
        && arg_u64(args_u, A_XN) != 0
        && arg_u64(args_u, A_CUR) != 0
        && (head
            || (arg_u64(args_u, A_INJ_OUT) != 0
                && inj_part_u != 0
                && (inj_part_u & 15) == 0
                && arg_u64(args_u, A_INJ_CTR) != 0))
        && (!head || arg_u64(args_u, A_GATE) != 0);
    if !ok {
        refuse_unfilled_window();
    }

    let sh_lo = cx.sh_f32(0);
    let sh_lo_s = shared::cvta_generic_to_shared_u32(sh_lo as *const u8);
    let f_ctas = FUSED_CTAS as u32;
    let i_s = (bx_u * 2560) / f_ctas;
    let i_e = ((bx_u + 1) * 2560) / f_ctas;
    let n_items = i_e - i_s; // 6 (72 CTAs) or 7 (304 CTAs)
    let stream_blks = n_items * 5; // 30 or 35 contiguous 64 B blocks per stream
    let n_blks = stream_blks * 4; // 120 or 140 total 64 B blocks per CTA

    let sub2 = tid_u >> 1; // 0..128 (all 8/8 warps active!)
    let sl = tid_u & 1; // 0..2 (32 B/lane = 1 exact 32-elem MXFP8 group!)

    let p_blk = bx_u / 47;
    let q_blk = bx_u - p_blk * 47;
    let r_m = (q_blk * 38) % 47;
    // Under `WAIT_LO_CTR` (`run_s7_after_down`), `hc_down` already computed the 4x4 slab
    // `inject` partials directly from SMEM `sh_x` into `A_INJ_PART[0..16)` (fused `mix_inject_proj`),
    // so `do_inj` is dead-code-eliminated here (freeing `w2` GPRs and eliminating global `xn` re-reads).
    let do_inj = !WAIT_LO_CTR && !head && w_id == 7 && r_m < 4;

    let z4 = (0u64, 0u64, 0u64, 0u64);
    // Wave 0 (`b0 = 0..120/128`): ALL 128 sub-warps pre-issue MXFP8 weights + scales.
    let (w0, sc0) = if sub2 < n_blks {
        let sub0 = sub2 / stream_blks;
        let in_s0 = sub2 - sub0 * stream_blks;
        let wr0 = w_chk.add(((sub0 * 2560 + i_s) * 320 + in_s0 * 64 + sl * 32) as usize);
        let sr0 = sc_chk.add(((sub0 * 2560 + i_s) * 10 + in_s0 * 2 + sl) as usize);
        (super::w_ldg_v4_u64(wr0 as *const u32), hc_up_ld_nc_u8(sr0))
    } else {
        (z4, 0x7Fu32)
    };
    // Tail Wave 1 (`128..140` on 7-item CTAs, `w_id == 0`) OR BF16 `inject_w` (`wi0, wi1` on `do_inj`).
    let (w1, w2, sc1) = if do_inj {
        let inject_w = inj_w_chk as *const u8;
        let base_k = p_blk as usize * 1280;
        let wr = inject_w.add((r_m as usize * 10240 + base_k) * 2);
        if lane < 4 {
            ptx_asm!(
                "prefetch.global.L2::evict_normal [%0];",
                in("l") wr.add(2048 + (lane as usize) * 128),
            );
        }
        (
            super::w_ldg_v4_u64(wr.add((lane * 32) as usize) as *const u32),
            super::w_ldg_v4_u64(wr.add((1024 + lane * 32) as usize) as *const u32),
            0x7Fu32,
        )
    } else if 128 + sub2 < n_blks {
        let b1 = 128 + sub2;
        let sub1 = b1 / stream_blks;
        let in_s1 = b1 - sub1 * stream_blks;
        let wr1 = w_chk.add(((sub1 * 2560 + i_s) * 320 + in_s1 * 64 + sl * 32) as usize);
        let sr1 = sc_chk.add(((sub1 * 2560 + i_s) * 10 + in_s1 * 2 + sl) as usize);
        (
            super::w_ldg_v4_u64(wr1 as *const u32),
            z4,
            hc_up_ld_nc_u8(sr1),
        )
    } else {
        (z4, z4, 0x7Fu32)
    };

    // Stage `lo[0..320]` (`1,280 B`) into XOR-swizzled `sh_lo[0..320)` (`i4 ^ ((i4 >> 3) & 7)`).
    if WAIT_LO_CTR {
        if w_id == 0 {
            if lane == 0 {
                let target = *(cx.sh_f32(S7_SH_TARGET_WORD) as *const u64);
                while super::ld_relaxed_gpu_u64(hc_lo_ctr) < target {}
            }
            ptx_asm!(
                "bar.warp.sync 0xffffffff;\n\tfence.acquire.gpu;",
                clobber("memory"),
            );
            let lo = arg_u64(args_u, A_LO) as *const f32;
            let mut idx = lane;
            while idx < 80 {
                let (v0, v1, v2, v3) = lo_ldg_v4(lo.add(idx as usize * 4));
                let swz = idx ^ ((idx >> 3) & 7);
                super::sts_v4_f32_s(sh_lo_s + (swz << 4), v0, v1, v2, v3);
                idx += 32;
            }
        }
        thread::sync_threads();
        ptx_asm!("fence.acquire.gpu;", clobber("memory"));
    } else {
        if tid_u < 80 {
            let lo = arg_u64(args_u, A_LO) as *const f32;
            let (v0, v1, v2, v3) = lo_ldg_v4(lo.add(tid_u as usize * 4));
            let swz = tid_u ^ ((tid_u >> 3) & 7);
            super::sts_v4_f32_s(sh_lo_s + (swz << 4), v0, v1, v2, v3);
        }
        thread::sync_threads();
    }

    let sh_blk = cx.sh_f32(320); // [320..460): 120 or 140 block dot sums

    // Wave 0 (`b0 = 0..120/128`, ALL 8/8 warps active).
    {
        let active0 = sub2 < n_blks;
        let mut sum = if active0 {
            let step0 = sub2 % 5;
            let grp0 = step0 * 2 + sl;
            let x_base0 = sh_lo_s + (grp0 << 7);
            let sx16_0 = (grp0 & 7) << 4;
            dot32_e4m3_sh_u64(x_base0, sx16_0, w0) * f32::from_bits(sc0 << 23)
        } else {
            0.0f32
        };
        sum += warp::shuffle_xor_f32(sum, 1);
        if active0 && sl == 0 {
            *sh_blk.add(sub2 as usize) = sum;
        }
    }

    // Tail Wave 1 (`b1 = 128..140` on 7-item CTAs, warp-uniform `w_id == 0`).
    if n_blks > 128 && w_id == 0 {
        let b1 = 128 + sub2;
        let active1 = b1 < n_blks;
        let mut sum = if active1 {
            let step1 = b1 % 5;
            let grp1 = step1 * 2 + sl;
            let x_base1 = sh_lo_s + (grp1 << 7);
            let sx16_1 = (grp1 & 7) << 4;
            dot32_e4m3_sh_u64(x_base1, sx16_1, w1) * f32::from_bits(sc1 << 23)
        } else {
            0.0f32
        };
        sum += warp::shuffle_xor_f32(sum, 1);
        if active1 && sl == 0 {
            *sh_blk.add(b1 as usize) = sum;
        }
    }

    thread::sync_threads();

    if w_id == 0 {
        let item_l = lane >> 2; // 0..8 (active for 0..n_items)
        let sub = lane & 3; // 0..4 stream index
        let active = item_l < n_items;
        let row_sum = if active {
            let base = ((sub * n_items + item_l) * 5) as usize;
            (((*sh_blk.add(base) + *sh_blk.add(base + 1)) + *sh_blk.add(base + 2))
                + *sh_blk.add(base + 3))
                + *sh_blk.add(base + 4)
        } else {
            0.0f32
        };
        if head {
            if active {
                let gate = arg_u64(args_u, A_GATE) as *mut f32;
                *gate.add((sub * 2560 + i_s + item_l) as usize) = row_sum;
            }
        } else {
            let p = if active {
                let xn = arg_u64(args_u, A_XN) as *const f32;
                *xn.add((sub * 2560 + i_s + item_l) as usize) * hc_sigmoid_tanh_q(row_sum)
            } else {
                0.0f32
            };
            let p1 = warp::shuffle_down_f32(p, 1);
            let p2 = warp::shuffle_down_f32(p, 2);
            let p3 = warp::shuffle_down_f32(p, 3);
            if active && sub == 0 {
                let acc = ((p + p1) + p2) + p3;
                let cur = arg_u64(args_u, A_CUR) as *mut f32;
                *cur.add((i_s + item_l) as usize) = acc;
            }
        }
    } else if WAIT_LO_CTR && !head && bx_u == 0 && w_id == 1 && lane < 4 {
        let inj_part = arg_u64(args_u, A_INJ_PART) as *const f32;
        let (p0, p1, p2, p3) = lo_ldg_v4(inj_part.add((lane as usize) * 4));
        let inject_out = arg_u64(args_u, A_INJ_OUT) as *mut f32;
        *inject_out.add(lane as usize) = (p0 + p1) + (p2 + p3);
    } else if do_inj {
        let r = r_m as usize;
        let sl_inj = p_blk as usize;
        let inject_w = inj_w_chk as *const u8;
        let xn = arg_u64(args_u, A_XN) as *const f32;
        let base_k = sl_inj * 1280;
        let wr = inject_w.add((r * 10240 + base_k) * 2);
        let wi2 = w_ldg_v4(wr.add((2048 + lane * 16) as usize) as *const u32);
        let xk0 = base_k + (lane * 16) as usize;
        let xk1 = base_k + 512 + (lane * 16) as usize;
        let xk2 = base_k + 1024 + (lane * 8) as usize;

        let x0a = lo_ldg_v4(xn.add(xk0));
        let x0b = lo_ldg_v4(xn.add(xk0 + 4));
        let x0c = lo_ldg_v4(xn.add(xk0 + 8));
        let x0d = lo_ldg_v4(xn.add(xk0 + 12));
        let mut sacc = dot8_bf16_u64_f32(w1.0, w1.1, x0a, x0b);

        let x1a = lo_ldg_v4(xn.add(xk1));
        let x1b = lo_ldg_v4(xn.add(xk1 + 4));
        sacc += dot8_bf16_u64_f32(w1.2, w1.3, x0c, x0d);

        let x1c = lo_ldg_v4(xn.add(xk1 + 8));
        let x1d = lo_ldg_v4(xn.add(xk1 + 12));
        let x2a = lo_ldg_v4(xn.add(xk2));
        let x2b = lo_ldg_v4(xn.add(xk2 + 4));
        sacc += dot8_bf16_u64_f32(w2.0, w2.1, x1a, x1b)
            + dot8_bf16_u64_f32(w2.2, w2.3, x1c, x1d);

        sacc += dot8_bf16_f32(wi2, x2a, x2b);

        let v = warp::reduce_sum_f32(sacc);
        if lane == 0 {
            let inj_part = arg_u64(args_u, A_INJ_PART) as *mut f32;
            let inj_ctr = arg_u64(args_u, A_INJ_CTR) as *mut u64;
            let inject_out = arg_u64(args_u, A_INJ_OUT) as *mut f32;
            *inj_part.add(r * 8 + sl_inj) = v;
            let slot = inj_ctr.add(r * 16);
            let o = atom_add_release_u64(slot, 1);
            if o % 8 == 7 {
                ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                let acc = inj_part_fold8(inj_part.add(r * 8));
                *inject_out.add(r) = acc;
                ptx_asm!("st.global.b64 [%0], 0;", in("l") slot, clobber("memory"));
            }
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut tap_u = l;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") tap_u,
        clobber("memory"),
    );
    hc_up_decode_mxfp8_impl::<false>(cx, args_u, bx_u, tid_u, tap_u, core::ptr::null_mut());
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn run_s7_after_down(
    cx: &Ctx,
    args_u: u64,
    bx_u: u32,
    tid_u: u32,
    tap_u: u32,
    hc_lo_ctr: *mut u64,
) {
    if cx.is_barrier_walk() {
        return;
    }
    hc_up_decode_mxfp8_impl::<true>(cx, args_u, bx_u, tid_u, tap_u, hc_lo_ctr);
}

// ===========================================================================
// Wide-W MXFP8 m16n8k32 (`QMMA.SF`) Tensor Core (`W = 17..=2048`)
// ===========================================================================
const HC_UP_TC_BM: usize = 64;
const HC_UP_TC_BN: usize = 64;
const HC_UP_TC_BK: usize = 128; // 4 MXFP8 groups of 32 (K = 320 -> 128 + 128 + 64)
const HC_UP_TC_A_BYTES: usize = HC_UP_TC_BM * HC_UP_TC_BK; // 8,192 B
const HC_UP_TC_B_BYTES: usize = HC_UP_TC_BN * HC_UP_TC_BK; // 8,192 B
const HC_UP_TC_SFA_BYTES: usize = HC_UP_TC_BM * (HC_UP_TC_BK / 32); // 256 B
const HC_UP_TC_SFB_BYTES: usize = HC_UP_TC_BN * (HC_UP_TC_BK / 32); // 256 B
const HC_UP_TC_SMEM_BYTES: usize =
    HC_UP_TC_A_BYTES + HC_UP_TC_B_BYTES + HC_UP_TC_SFA_BYTES + HC_UP_TC_SFB_BYTES; // 16,896 B
const _: () = assert!(
    HC_UP_TC_SMEM_BYTES == 16_896
        && HC_UP_TC_SMEM_BYTES <= super::fused::ARENA_WIRED_MAX * 4
        && HC_UP_TC_BM * HC_UP_TC_BN * 4 == 16_384
        && 16_384 <= super::fused::ARENA_WIRED_MAX * 4
);

/// Native `MXFP8 m16n8k32` (`QMMA.SF`) Tensor Core Wide-`W` (`17..=2048`) `hc_up` + fused
/// `b.cur_e4m3`/`b.cur_sc` epilogue (`b.inject` fused into `hc_down_mxfp8_wide_tc` `tm == 0`):
/// - `n_up_tiles = ceil(m/64) * ceil(W/64)` = `1,280` @ `W=2048` (`swizzle_tile_along_m<3>`):
///   `BM=64, BN=64, BK=128` (`16,896 B <= 24,576 B`), `4x2` warp grid (`16` `g` scalar FP32
///   acc GPRs, `16` `u` parked in Bank-1 `SH_VERIFY_EXT`, `0` spills), loops `c = 0..4` staging
///   FP32 `b.xn` into `0`-conflict XOR-swizzled `sh_xn[64][64]` (`16,384 B`) overlapped with `16x`
///   `tanh.approx.f32` `0.25*sigmoid(g*)`, then emits `b.cur` + quantized `b.cur_e4m3`/`b.cur_sc`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn hc_up_mxfp8_wide_tc(
    sh0: *mut f32,
    u_ext: *mut f32,
    args: u64,
    bx_cta: u32,
    tid: u32,
    tap: u32,
    m: u32,
    kk: u32,
    _kn: u32,
    n_rows: u32,
) {
    let mut sh_u = sh0 as u64;
    let mut u_ext_u = u_ext as u64;
    let mut args_u = args;
    let mut bx_u = bx_cta;
    let mut tid_u = tid;
    let mut tap_u = tap;
    let mut m_u = m;
    let mut kk_u = kk;
    let mut nr_u = n_rows;
    ptx_asm!(
        "",
        inout("+l") sh_u,
        inout("+l") u_ext_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") tap_u,
        inout("+r") m_u,
        inout("+r") kk_u,
        inout("+r") nr_u,
        clobber("memory"),
    );

    let w_chk_wide = *(arg_u64(args_u, P_BASE_UP) as *const u64).add(tap_u as usize);
    let xn_chk_wide = arg_u64(args_u, P_BASE_UP + 2);
    let lo_chk_wide = arg_u64(args_u, P_BASE_UP + 3);
    let ls_chk = arg_u64(args_u, P_BASE_UP + 14) as u32;
    let lo_stride_chk = if ls_chk != 0 { ls_chk } else { kk_u };
    let xs_chk = arg_u64(args_u, P_BASE_UP + 13) as u32;
    let xn_stride_chk = if xs_chk != 0 {
        xs_chk
    } else {
        arg_u64(args_u, P_BASE_UP + 11) as u32
    };
    let cur_e4m3_chk = arg_u64(args_u, P_CUR_E4M3);
    if (kk_u & 31) != 0
        || (m_u & 63) != 0
        || (w_chk_wide & 15) != 0
        || xn_chk_wide == 0
        || (xn_chk_wide & 15) != 0
        || (xn_stride_chk & 3) != 0
        || lo_chk_wide == 0
        || (lo_chk_wide & 15) != 0
        || (lo_stride_chk & 3) != 0
        || (cur_e4m3_chk != 0 && (cur_e4m3_chk & 7) != 0)
    {
        refuse_unfilled_window();
    }

    let sh_s = shared::cvta_generic_to_shared_u32(sh_u as *const u8);
    let u_ext_s = shared::cvta_generic_to_shared_u32(u_ext_u as *const u8);

    // Persistent Wide-W up MXFP8 TC tiles (`vb < n_up_tiles`; `inject` already fused into
    // `hc_down_mxfp8_wide_tc` `mix_inject_proj` on `tm == 0`).
    // Park the 16 collapsed per-thread `u*` accumulators in Bank-1 `SH_VERIFY_EXT`
    // (`[16][256] f32 = 16,384 B <= 24,576 B`, 0 bank conflicts) so they occupy 0 GPRs
    // across the inner `while ki < k_steps` MXFP8 TC loop (`-15` net GPRs -> `0 B` spills
    // across both `fused_prefill` and `fused_mixed`).
    let mut vb = bx_u;
    loop {
        let tm_tot = m_u.div_ceil(HC_UP_TC_BM as u32);
        let tn_tot = nr_u.div_ceil(HC_UP_TC_BN as u32);
        if vb >= tm_tot * tn_tot {
            break;
        }
        let (tm, tn) = super::fused_st_gdn_multi::swizzle_tile_along_m::<3>(vb, tm_tot, tn_tot);
        let m0 = tm * HC_UP_TC_BM as u32;
        let n0 = tn * HC_UP_TC_BN as u32;
        if m0 >= m_u || n0 >= nr_u {
            vb += FUSED_CTAS as u32;
            continue;
        }

        let mut c = 0u32;
        while c < 4 {
            ptx_asm!(
                "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
                inout("+r") c,
            );

            let (mut g0_0, mut g0_1, mut g0_2, mut g0_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut g1_0, mut g1_1, mut g1_2, mut g1_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut g2_0, mut g2_1, mut g2_2, mut g2_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut g3_0, mut g3_1, mut g3_2, mut g3_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

            let mut ki = 0u32;
            while ki < kk_u.div_ceil(HC_UP_TC_BK as u32) {
                ptx_asm!(
                    "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
                    inout("+r") ki,
                );
                let k_base = ki << 7;
                let n_ksteps = if k_base + 128 <= kk_u {
                    4u32
                } else {
                    (kk_u - k_base) >> 5
                };
                {
                    let a_sh_s = sh_s;
                    let b_sh_s = sh_s + HC_UP_TC_A_BYTES as u32;
                    let sfa_sh_s = b_sh_s + HC_UP_TC_B_BYTES as u32;
                    let sfb_sh_s = sfa_sh_s + HC_UP_TC_SFA_BYTES as u32;
                    let w_row0 = c * m_u + m0;
                    let w_lim = (c + 1) * m_u;
                    let n_rem = if nr_u - n0 < 64 { nr_u - n0 } else { 64 };
                    let kk_groups = kk_u >> 5;
                    let w_ptr = *(arg_u64(args_u, P_BASE_UP) as *const u64).add(tap_u as usize);
                    let w_mx = w_ptr as *const u8;
                    let w_sc = *(arg_u64(args_u, P_BASE_UP + 1) as *const u64).add(tap_u as usize)
                        as *const u8;
                    let lo_ptr = arg_u64(args_u, P_BASE_UP + 3);
                    let lo_f32 = lo_ptr as *const f32;
                    let ls_raw = arg_u64(args_u, P_BASE_UP + 14) as u32;
                    let lo_stride = if ls_raw != 0 { ls_raw } else { kk_u };
                    let warp_id = tid_u >> 5;
                    let lane = tid_u & 31;

                    // 1. Async L2-cached stage of A_w [64, <=128] E4M3.
                    let mut vi = 0u32;
                    while vi < 2 {
                        let vec = vi * 256 + tid_u;
                        let r = vec >> 3;
                        let v = vec & 7;
                        let col = k_base + v * 16;
                        if col < kk_u {
                            let swiz = v ^ (r & 7);
                            let dst_s = a_sh_s + r * 128 + swiz * 16;
                            let row = w_row0 + r;
                            if row < w_lim {
                                let src =
                                    w_mx.add((row as usize) * (kk_u as usize) + col as usize);
                                hc_up_cp_async16_s(dst_s, src);
                            } else {
                                super::sts_v4_u32_s(dst_s, 0, 0, 0, 0);
                            }
                        }
                        vi += 1;
                    }
                    ptx_asm!("cp.async.commit_group;", clobber("memory"));

                    // 2. Stage SFA [64, 4] UE8M0 scales (byte-safe for row stride 10).
                    if tid_u < 64 {
                        let row = w_row0 + tid_u;
                        let g0 = k_base >> 5;
                        let sc4 = if row < w_lim {
                            let sp_ptr = w_sc.add((row as usize) * (kk_groups as usize) + g0 as usize);
                            let s0 = hc_up_ld_nc_u8(sp_ptr);
                            let s1 = if g0 + 1 < kk_groups {
                                hc_up_ld_nc_u8(sp_ptr.add(1))
                            } else {
                                0x7Fu32
                            };
                            let s2 = if g0 + 2 < kk_groups {
                                hc_up_ld_nc_u8(sp_ptr.add(2))
                            } else {
                                0x7Fu32
                            };
                            let s3 = if g0 + 3 < kk_groups {
                                hc_up_ld_nc_u8(sp_ptr.add(3))
                            } else {
                                0x7Fu32
                            };
                            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24)
                        } else {
                            0x7F7F_7F7F
                        };
                        super::tc_sts_u32_s(sfa_sh_s + tid_u * 4, sc4);
                    }

                    // 3. On-the-fly FP32 b.lo -> E4M3 + UE8M0 quantization into B_lo / SFB SMEM.
                    // Fold `g < n_ksteps` into `active` rather than branching around `warp::shuffle_xor_f32`
                    // so all 32 lanes execute `shfl.sync` unconditionally (`0xffffffff`) on `kk = 320`
                    // tail `ki = 2` (`n_ksteps = 2`), preventing Blackwell `WARPSYNC.COLLECTIVE` deadlock.
                    let q = lane & 3;
                    let mut it = 0u32;
                    while it < 4 {
                        let grp_idx = it * 64 + warp_id * 8 + (lane >> 2);
                        let tok = grp_idx >> 2;
                        let g = grp_idx & 3;
                        let active = g < n_ksteps && tok < n_rem;
                        let (x0, x1, x2, x3, x4, x5, x6, x7) = if active {
                            let xp = lo_f32.add(
                                ((n0 + tok) as usize) * (lo_stride as usize)
                                    + (k_base + (g << 5) + (q << 2)) as usize,
                            );
                            let (a0, a1, a2, a3) = super::tc_ld_l1el_v4_f32(xp);
                            let (a4, a5, a6, a7) = super::tc_ld_l1el_v4_f32(xp.add(16));
                            (a0, a1, a2, a3, a4, a5, a6, a7)
                        } else {
                            (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32)
                        };
                        let mut amax = 0.0f32;
                        amax = super::finite_abs_max(amax, x0);
                        amax = super::finite_abs_max(amax, x1);
                        amax = super::finite_abs_max(amax, x2);
                        amax = super::finite_abs_max(amax, x3);
                        amax = super::finite_abs_max(amax, x4);
                        amax = super::finite_abs_max(amax, x5);
                        amax = super::finite_abs_max(amax, x6);
                        amax = super::finite_abs_max(amax, x7);
                        let sh1 = warp::shuffle_xor_f32(amax, 1);
                        if sh1 > amax {
                            amax = sh1;
                        }
                        let sh2 = warp::shuffle_xor_f32(amax, 2);
                        if sh2 > amax {
                            amax = sh2;
                        }
                        let (b0, b1, sb) = if active {
                            let sb = super::prompt_mma::pm_ue8m0_for_e4m3(amax);
                            let qsc = super::prompt_mma::pm_ue8m0_inv(sb);
                            let p0 = (super::prompt_mma::pm_cvt_e4m3x2(
                                super::scale_finite(x0, qsc),
                                super::scale_finite(x1, qsc),
                            ) as u32)
                                | ((super::prompt_mma::pm_cvt_e4m3x2(
                                    super::scale_finite(x2, qsc),
                                    super::scale_finite(x3, qsc),
                                ) as u32)
                                    << 16);
                            let p1 = (super::prompt_mma::pm_cvt_e4m3x2(
                                super::scale_finite(x4, qsc),
                                super::scale_finite(x5, qsc),
                            ) as u32)
                                | ((super::prompt_mma::pm_cvt_e4m3x2(
                                    super::scale_finite(x6, qsc),
                                    super::scale_finite(x7, qsc),
                                ) as u32)
                                    << 16);
                            (p0, p1, sb)
                        } else {
                            (0u32, 0u32, 0x7Fu8)
                        };
                        let v0 = (g * 2) ^ (tok & 7);
                        let v1 = (g * 2 + 1) ^ (tok & 7);
                        super::tc_sts_u32_s(b_sh_s + tok * 128 + v0 * 16 + q * 4, b0);
                        super::tc_sts_u32_s(b_sh_s + tok * 128 + v1 * 16 + q * 4, b1);
                        if q == 0 {
                            super::tc_sts_u8_s(sfb_sh_s + tok * 4 + g, sb);
                        }
                        it += 1;
                    }
                    ptx_asm!("cp.async.wait_group 0;", clobber("memory"));
                }
                ptx_asm!("bar.sync 0, 256;", clobber("memory"));

                {
                    let a_sh_s = sh_s;
                    let b_sh_s = sh_s + HC_UP_TC_A_BYTES as u32;
                    let sfa_sh_s = b_sh_s + HC_UP_TC_B_BYTES as u32;
                    let sfb_sh_s = sfa_sh_s + HC_UP_TC_SFA_BYTES as u32;
                    let warp_id = tid_u >> 5;
                    let lane = tid_u & 31;
                    let warp_m = warp_id >> 1; // 0..4
                    let warp_n = warp_id & 1; // 0..2
                    let a_mat = lane >> 3;
                    let a_row = warp_m * 16 + (lane & 7) + ((a_mat & 1) << 3);
                    let a_half = a_mat >> 1;
                    let b_mat = (lane >> 3) & 1;
                    let b_lane_r = lane & 7;
                    let sfa_lo = ((lane & 1) << 3) | (lane >> 2);
                    let sfa_hi = if sfa_lo + 4 < 16 { sfa_lo + 4 } else { sfa_lo };
                    let b_sf_lane = lane >> 2;

                    let sc4_lo = super::tc_lds_u32_s(sfa_sh_s + (warp_m * 16 + sfa_lo) * 4);
                    let sc4_hi = super::tc_lds_u32_s(sfa_sh_s + (warp_m * 16 + sfa_hi) * 4);
                    let sfb4_0 = super::tc_lds_u32_s(sfb_sh_s + (warp_n * 32 + b_sf_lane) * 4);
                    let sfb4_1 = super::tc_lds_u32_s(sfb_sh_s + (warp_n * 32 + 8 + b_sf_lane) * 4);
                    let sfb4_2 = super::tc_lds_u32_s(sfb_sh_s + (warp_n * 32 + 16 + b_sf_lane) * 4);
                    let sfb4_3 = super::tc_lds_u32_s(sfb_sh_s + (warp_n * 32 + 24 + b_sf_lane) * 4);
                    let mut k_step = 0u32;
                    while k_step < n_ksteps {
                        ptx_asm!("", inout("+r") k_step);
                        let av = (k_step * 2 + a_half) ^ (a_row & 7);
                        let a_addr = a_sh_s + a_row * 128 + av * 16;
                        let (a0, a1, a2, a3): (u32, u32, u32, u32);
                        ptx_asm!(
                            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                            out("=r") a0,
                            out("=r") a1,
                            out("=r") a2,
                            out("=r") a3,
                            in("r") a_addr,
                        );
                        let sh = k_step * 8;
                        let sfa = ((sc4_lo >> sh) & 0xFF) | (((sc4_hi >> sh) & 0xFF) << 8);
                        macro_rules! mx_nt_up {
                            ($nt:expr, $sfb4:expr, $d0:expr, $d1:expr, $d2:expr, $d3:expr) => {{
                                let br = warp_n * 32 + ($nt) * 8 + b_lane_r;
                                let bv = (k_step * 2 + b_mat) ^ (br & 7);
                                let b_addr = b_sh_s + br * 128 + bv * 16;
                                let (b0, b1): (u32, u32);
                                ptx_asm!(
                                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                                    out("=r") b0,
                                    out("=r") b1,
                                    in("r") b_addr,
                                );
                                let sfb = ($sfb4 >> sh) & 0xFF;
                                super::mma_m16n8k32_e4m3(
                                    &mut $d0, &mut $d1, &mut $d2, &mut $d3, a0, a1, a2, a3, b0, b1,
                                    sfa, sfb,
                                );
                            }};
                        }
                        mx_nt_up!(0, sfb4_0, g0_0, g0_1, g0_2, g0_3);
                        mx_nt_up!(1, sfb4_1, g1_0, g1_1, g1_2, g1_3);
                        mx_nt_up!(2, sfb4_2, g2_0, g2_1, g2_2, g2_3);
                        mx_nt_up!(3, sfb4_3, g3_0, g3_1, g3_2, g3_3);
                        k_step += 1;
                    }
                }
                ptx_asm!("bar.sync 0, 256;", clobber("memory"));
                ki += 1;
            }

            // Fold stream `c` into collapsed `u*` accumulators: `u += b.xn[tok, c*m + i] * 0.25*sigmoid(g)`.
            // Stage FP32 `b.xn[n0..n0+64, c*m+m0..+64]` (16,384 B) into `sh_xn[0..16,384)` via
            // 4 coalesced 16-B `cp.async.cg.16`/thread (`sw_c16 = c16 ^ (t_loc & 7)` -> 0 bank conflicts)
            // overlapped with all 16 `tanh.approx.f32` `0.25 * sigmoid(g*)` evaluations.
            let mut fold_args = args_u;
            let mut fold_tid = tid_u;
            ptx_asm!(
                "",
                inout("+l") fold_args,
                inout("+r") fold_tid,
                clobber("memory"),
            );
            let xn_f32 = arg_u64(fold_args, P_BASE_UP + 2) as *const f32;
            let xn_stride_raw = arg_u64(fold_args, P_BASE_UP + 13) as u32;
            let xn_stride = if xn_stride_raw != 0 {
                xn_stride_raw
            } else {
                arg_u64(fold_args, P_BASE_UP + 11) as u32
            };
            let wid_f = fold_tid >> 5;
            let lane_f = fold_tid & 31;
            let wm0_f = (wid_f >> 1) * 16;
            let wn0_f = (wid_f & 1) * 32;
            let rr_f = lane_f >> 2;
            let cc_f = (lane_f & 3) * 2;
            let c_off = c * m_u;
            let c16 = fold_tid & 15; // 0..16 -> 16 B chunks across 64 f32 cols = 256 B/row
            let t_lo = fold_tid >> 4; // 0..16
            let mut pass = 0u32;
            while pass < 4 {
                let t_loc = t_lo + pass * 16;
                let sw_c16 = c16 ^ (t_loc & 7);
                let dst_s = sh_s + t_loc * 256 + sw_c16 * 16;
                let tok = n0 + t_loc;
                if tok < nr_u {
                    let src = xn_f32.add((tok * xn_stride + c_off + m0 + c16 * 4) as usize)
                        as *const u8;
                    hc_up_cp_async16_s(dst_s, src);
                } else {
                    super::sts_v4_u32_s(dst_s, 0, 0, 0, 0);
                }
                pass += 1;
            }
            ptx_asm!("cp.async.commit_group;", clobber("memory"));

            let s0_0 = hc_sigmoid_tanh_q(g0_0);
            let s0_1 = hc_sigmoid_tanh_q(g0_1);
            let s0_2 = hc_sigmoid_tanh_q(g0_2);
            let s0_3 = hc_sigmoid_tanh_q(g0_3);
            let s1_0 = hc_sigmoid_tanh_q(g1_0);
            let s1_1 = hc_sigmoid_tanh_q(g1_1);
            let s1_2 = hc_sigmoid_tanh_q(g1_2);
            let s1_3 = hc_sigmoid_tanh_q(g1_3);
            let s2_0 = hc_sigmoid_tanh_q(g2_0);
            let s2_1 = hc_sigmoid_tanh_q(g2_1);
            let s2_2 = hc_sigmoid_tanh_q(g2_2);
            let s2_3 = hc_sigmoid_tanh_q(g2_3);
            let s3_0 = hc_sigmoid_tanh_q(g3_0);
            let s3_1 = hc_sigmoid_tanh_q(g3_1);
            let s3_2 = hc_sigmoid_tanh_q(g3_2);
            let s3_3 = hc_sigmoid_tanh_q(g3_3);

            ptx_asm!("cp.async.wait_group 0;", clobber("memory"));
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));

            macro_rules! load_xn_smem {
                ($tl:expr, $rl:expr) => {{
                    let tl: u32 = $tl;
                    let rl: u32 = $rl;
                    let sw_r = rl ^ ((tl & 7) << 2);
                    super::tc_lds_f32_s(sh_s + ((tl * 64 + sw_r) << 2))
                }};
            }
            macro_rules! fold_c_quad_smem {
                ($n_off:expr, $k_base:expr, $s0:ident, $s1:ident, $s2:ident, $s3:ident) => {{
                    let rl0 = wm0_f + rr_f;
                    let rl1 = rl0 + 8;
                    let tl0 = wn0_f + ($n_off) + cc_f;
                    let tl1 = tl0 + 1;
                    let v0 = load_xn_smem!(tl0, rl0) * $s0;
                    let v1 = load_xn_smem!(tl1, rl0) * $s1;
                    let v2 = load_xn_smem!(tl0, rl1) * $s2;
                    let v3 = load_xn_smem!(tl1, rl1) * $s3;
                    let off0 = u_ext_s + ((($k_base) * 256 + fold_tid) << 2);
                    if c == 0 {
                        super::tc_sts_u32_s(off0, v0.to_bits());
                        super::tc_sts_u32_s(off0 + 1024, v1.to_bits());
                        super::tc_sts_u32_s(off0 + 2048, v2.to_bits());
                        super::tc_sts_u32_s(off0 + 3072, v3.to_bits());
                    } else {
                        super::tc_sts_u32_s(off0, (super::tc_lds_f32_s(off0) + v0).to_bits());
                        super::tc_sts_u32_s(
                            off0 + 1024,
                            (super::tc_lds_f32_s(off0 + 1024) + v1).to_bits(),
                        );
                        super::tc_sts_u32_s(
                            off0 + 2048,
                            (super::tc_lds_f32_s(off0 + 2048) + v2).to_bits(),
                        );
                        super::tc_sts_u32_s(
                            off0 + 3072,
                            (super::tc_lds_f32_s(off0 + 3072) + v3).to_bits(),
                        );
                    }
                }};
            }
            fold_c_quad_smem!(0, 0u32, s0_0, s0_1, s0_2, s0_3);
            fold_c_quad_smem!(8, 4u32, s1_0, s1_1, s1_2, s1_3);
            fold_c_quad_smem!(16, 8u32, s2_0, s2_1, s2_2, s2_3);
            fold_c_quad_smem!(24, 12u32, s3_0, s3_1, s3_2, s3_3);
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));

            c += 1;
        }

        // Stage collapsed `cur` (`0.25` already folded in `hc_sigmoid_tanh_q`) into `sh_cur[64][64]`.
        let sh_cur = sh_u as *mut f32;
        let mut stage_tid = tid_u;
        ptx_asm!("", inout("+r") stage_tid);
        let wid_s = stage_tid >> 5;
        let lane_s = stage_tid & 31;
        let wm0_s = (wid_s >> 1) * 16;
        let wn0_s = (wid_s & 1) * 32;
        let rr_s = lane_s >> 2;
        let cc_s = (lane_s & 3) * 2;
        macro_rules! stage_cur_quad {
            ($n_off:expr, $k_base:expr) => {{
                let mr0 = wm0_s + rr_s;
                let mr1 = mr0 + 8;
                let tr0 = wn0_s + ($n_off) + cc_s;
                let tr1 = tr0 + 1;
                let off0 = u_ext_s + ((($k_base) * 256 + stage_tid) << 2);
                *sh_cur.add((tr0 * 64 + mr0) as usize) = super::tc_lds_f32_s(off0);
                *sh_cur.add((tr1 * 64 + mr0) as usize) = super::tc_lds_f32_s(off0 + 1024);
                *sh_cur.add((tr0 * 64 + mr1) as usize) = super::tc_lds_f32_s(off0 + 2048);
                *sh_cur.add((tr1 * 64 + mr1) as usize) = super::tc_lds_f32_s(off0 + 3072);
            }};
        }
        stage_cur_quad!(0, 0u32);
        stage_cur_quad!(8, 4u32);
        stage_cur_quad!(16, 8u32);
        stage_cur_quad!(24, 12u32);
        ptx_asm!("bar.sync 0, 256;");

        // Fused coalesced store of `b.cur` (FP32) + intra-warp k32 quantize -> `b.cur_e4m3` & `b.cur_sc`.
        let mut post_args = args_u;
        let mut post_tid = tid_u;
        ptx_asm!(
            "",
            inout("+l") post_args,
            inout("+r") post_tid,
            clobber("memory"),
        );
        let cur_f32 = arg_u64(post_args, P_BASE_UP + 4) as *mut f32;
        let cur_stride_raw = arg_u64(post_args, P_BASE_UP + 15) as u32;
        let cur_stride = if cur_stride_raw != 0 {
            cur_stride_raw
        } else {
            m_u
        };
        let cur_e4m3 = arg_u64(post_args, P_CUR_E4M3) as *mut u8;
        let cur_sc = arg_u64(post_args, P_CUR_SC) as *mut u8;
        let emit_e4m3 = !cur_e4m3.is_null() && !cur_sc.is_null() && (m_u & 31) == 0;
        let wid_e = post_tid >> 5;
        let lane_e = post_tid & 31;
        let m_groups = m_u / 32;
        let mut step = 0u32;
        while step < 16 {
            let g_idx = wid_e * 16 + step;
            let t_loc = g_idx >> 1;
            let half = g_idx & 1;
            let i_off = half * 32;
            let tok = n0 + t_loc;
            let i_col = m0 + i_off + lane_e;
            if tok < nr_u {
                let v = *sh_cur.add((t_loc * 64 + i_off + lane_e) as usize);
                if !cur_f32.is_null() && i_col < m_u {
                    *cur_f32.add((tok * cur_stride + i_col) as usize) = v;
                }
                if emit_e4m3 && (m0 + i_off) < m_u {
                    let av = if v.is_finite() { v.abs() } else { 0.0f32 };
                    let amax = warp::reduce_max_f32(av);
                    let sb = super::prompt_mma::pm_ue8m0_for_e4m3(amax);
                    let qsc = super::prompt_mma::pm_ue8m0_inv(sb);
                    let sv = if v.is_finite() { v * qsc } else { 0.0f32 };
                    let nb = warp::shuffle_xor_f32(sv, 1);
                    let p16 = if (lane_e & 1) == 0 {
                        super::prompt_mma::pm_cvt_e4m3x2(sv, nb) as u32
                    } else {
                        0u32
                    };
                    let p16_hi = shfl_xor_u32(p16, 2);
                    let p32 = p16 | (p16_hi << 16);
                    let p32_hi = shfl_xor_u32(p32, 4);
                    if (lane_e & 7) == 0 {
                        let p64 = (p32 as u64) | ((p32_hi as u64) << 32);
                        *(cur_e4m3.add((tok * m_u + i_col) as usize) as *mut u64) = p64;
                    }
                    if lane_e == 0 {
                        *cur_sc.add((tok * m_groups + (m0 + i_off) / 32) as usize) = sb;
                    }
                }
            }
            step += 1;
        }
        ptx_asm!("bar.sync 0, 256;");
        vb += FUSED_CTAS as u32;
    }
}

// ===========================================================================
// Native MXFP8 Pointer Bank + 1-Wave Verify / Batch / Narrow (`M <= 16`) TC
// ===========================================================================
const S7C_V_SH_UP_SCLO_WORD: usize = 3072;
const _: () = assert!(
    2 * (3072 + 6 * 512) <= super::fused_st_hc_down::S7C_V_SH_LO_TGT_WORD * 4
        && S7C_V_SH_UP_SCLO_WORD >= 3072
        && S7C_V_SH_UP_SCLO_WORD + 256 <= super::fused_st_hc_down::S7C_V_SH_SCALE_WORD
);

/// Resolves native MXFP8 HC-up `(weight, scale)` pointers directly from `P_HC_UP+0/+1`
/// (layer taps `0..96`) or `S_HC_UP` `A_W`/`A_SC` (head tap `96` or fallback).
#[inline(always)]
pub(crate) unsafe fn hc_up_mx_ptrs(args: u64, tap: u32) -> (*const u8, *const u8) {
    if tap > HEAD_TAP {
        return (core::ptr::null(), core::ptr::null());
    }
    let (wb_u, sb_u) = if tap < HEAD_TAP {
        let pw = arg_u64(args, P_BASE_UP);
        let ps = arg_u64(args, P_BASE_UP + 1);
        if pw != 0 && ps != 0 {
            (pw, ps)
        } else {
            (arg_u64(args, A_W), arg_u64(args, A_SC))
        }
    } else {
        (arg_u64(args, A_W), arg_u64(args, A_SC))
    };
    if wb_u == 0 || sb_u == 0 {
        return (core::ptr::null(), core::ptr::null());
    }
    let uw = *(wb_u as *const u64).add(tap as usize);
    let us = *(sb_u as *const u64).add(tap as usize);
    if uw == 0 || us == 0 || (uw & 31) != 0 {
        return (core::ptr::null(), core::ptr::null());
    }
    (uw as *const u8, us as *const u8)
}

/// Validates native MXFP8 `hc_up` (+ BF16 `inject_w` for `!HEAD`) operands for fused Verify/Batch.
#[inline(always)]
pub(crate) unsafe fn validate_s7c_verify_up<const HEAD: bool>(
    cx: &Ctx,
    tap: u32,
    live_rows: u32,
) -> bool {
    if FUSED_CTAS != 376 || live_rows == 0 || live_rows > BATCH_MAX_ROWS {
        return false;
    }
    let (mx_uw, mx_us) = hc_up_mx_ptrs(cx.args, tap);
    if mx_uw.is_null() || mx_us.is_null() {
        return false;
    }
    if HEAD {
        if tap != HEAD_TAP {
            return false;
        }
        let lo = cx.a64(V_LO);
        lo != 0
            && (lo & 15) == 0
            && cx.a64(V_XN) != 0
            && cx.a64(V_GATE) != 0
            && cx.a64(A_M) as u32 == 2560
            && cx.a64(A_K) as u32 == 320
            && cx.a64(A_KN) as u32 == 10240
    } else {
        if tap >= HEAD_TAP {
            return false;
        }
        let p_base = P_BASE_UP;
        let bank_inj = cx.a64(p_base + 5) as *const u64;
        if bank_inj.is_null() {
            return false;
        }
        let inj_w = *bank_inj.add(tap as usize);
        let lo = cx.a64(p_base + 3);
        let lo_stride = cx.a64(p_base + 14) as u32;
        let xn = cx.a64(p_base + 2);
        let xn_stride = cx.a64(p_base + 13) as u32;
        let cur = cx.a64(p_base + 4);
        let cur_stride = cx.a64(p_base + 15) as u32;
        let inj_out = cx.a64(p_base + 6);
        let inj_part = cx.a64(p_base + 7);
        let inj_ctr = cx.a64(p_base + 8);
        let ip_stride = cx.a64(p_base + 16) as u32;
        let io_stride = cx.a64(p_base + 17) as u32;
        inj_w != 0
            && (inj_w & 31) == 0
            && lo != 0
            && (lo & 15) == 0
            && lo_stride >= 320
            && (lo_stride & 3) == 0
            && xn != 0
            && (xn & 15) == 0
            && xn_stride >= 10240
            && (xn_stride & 3) == 0
            && cur != 0
            && cur_stride >= 2560
            && inj_out != 0
            && inj_part != 0
            && (inj_part & 15) == 0
            && inj_ctr != 0
            && ip_stride >= 32
            && (ip_stride & 3) == 0
            && io_stride >= 4
            && cx.a64(p_base + 9) as u32 == 2560
            && cx.a64(p_base + 10) as u32 == 320
            && cx.a64(p_base + 11) as u32 == 10240
    }
}

/// Cooperative 256-thread E4M3 + UE8M0 quantization of `lo[0..n_rows][0..320]` (`10` groups).
#[inline(always)]
unsafe fn hc_up_stage_lo_e4m3_10(
    lo_base: *const f32,
    lo_stride_f32: u32,
    n_rows: u32,
    sh_x_s: u32,
    sh_xs_s: u32,
    tid: u32,
) {
    let wy = tid >> 5;
    let lane = tid & 31;
    let q = lane & 3;

    macro_rules! quant_lo_grp {
        ($g:expr, $tok:expr, $lane_dst:expr) => {{
            let active = ($g) < 10 && ($tok) < n_rows;
            let (x0, x1, x2, x3, x4, x5, x6, x7) = if active {
                let xp = lo_base.add(
                    (($tok) as usize) * (lo_stride_f32 as usize) + ((($g) << 5) + (q << 2)) as usize,
                );
                let (a0, a1, a2, a3) = super::tc_ld_l1el_v4_f32(xp);
                let (a4, a5, a6, a7) = super::tc_ld_l1el_v4_f32(xp.add(16));
                (a0, a1, a2, a3, a4, a5, a6, a7)
            } else {
                (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32)
            };
            let mut amax = 0.0f32;
            amax = super::finite_abs_max(amax, x0);
            amax = super::finite_abs_max(amax, x1);
            amax = super::finite_abs_max(amax, x2);
            amax = super::finite_abs_max(amax, x3);
            amax = super::finite_abs_max(amax, x4);
            amax = super::finite_abs_max(amax, x5);
            amax = super::finite_abs_max(amax, x6);
            amax = super::finite_abs_max(amax, x7);
            let sh1 = warp::shuffle_xor_f32(amax, 1);
            if sh1 > amax {
                amax = sh1;
            }
            let sh2 = warp::shuffle_xor_f32(amax, 2);
            if sh2 > amax {
                amax = sh2;
            }
            if active {
                let sb = super::prompt_mma::pm_ue8m0_for_e4m3(amax);
                let qsc = super::prompt_mma::pm_ue8m0_inv(sb);
                let b0 = (super::prompt_mma::pm_cvt_e4m3x2(
                    super::scale_finite(x0, qsc),
                    super::scale_finite(x1, qsc),
                ) as u32)
                    | ((super::prompt_mma::pm_cvt_e4m3x2(
                        super::scale_finite(x2, qsc),
                        super::scale_finite(x3, qsc),
                    ) as u32)
                        << 16);
                let b1 = (super::prompt_mma::pm_cvt_e4m3x2(
                    super::scale_finite(x4, qsc),
                    super::scale_finite(x5, qsc),
                ) as u32)
                    | ((super::prompt_mma::pm_cvt_e4m3x2(
                        super::scale_finite(x6, qsc),
                        super::scale_finite(x7, qsc),
                    ) as u32)
                        << 16);
                let g_off = sh_x_s + (($g) << 8) + (($lane_dst) << 2);
                super::tc_sts_u32_s(g_off, b0);
                super::tc_sts_u32_s(g_off + 128, b1);
                if q == 0 {
                    super::tc_sts_u8_s(sh_xs_s + (($tok) << 4) + ($g), sb);
                }
            }
        }};
    }

    if n_rows <= 4 {
        let half = lane >> 4;
        let tok = (lane >> 2) & 3;
        let lane_dst = (tok << 2) | q;
        let g = (wy << 1) + half;
        if g < 10 {
            quant_lo_grp!(g, tok, lane_dst);
        }
    } else if wy < 6 {
        let tok = lane >> 2;
        quant_lo_grp!(wy, tok, lane);
        if wy < 4 {
            quant_lo_grp!(wy + 6, tok, lane);
        }
    }
}

/// 2-group (`k64` = groups `8, 9`) `m16n8k32` `QMMA.SF` tail step for `K = 320 = 2*128 + 64`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn hc_up_m16n8k32_k64_step(
    mut d0: f32,
    mut d1: f32,
    mut d2: f32,
    mut d3: f32,
    w0: (u64, u64, u64, u64),
    w1: (u64, u64, u64, u64),
    sc2_lo: u32,
    src_lane_hi: u32,
    sh_x_g0_s: u32,
    sfb2: u32,
    tok_live: bool,
    q: u32,
) -> (f32, f32, f32, f32) {
    let sc2_hi = warp::shuffle(sc2_lo, src_lane_hi);
    let (a0_0, a0_1, _, _) = super::quad_transpose_4x4(
        w0.0 as u32,
        (w0.0 >> 32) as u32,
        w0.1 as u32,
        (w0.1 >> 32) as u32,
        q,
    );
    let (a2_0, a2_1, _, _) = super::quad_transpose_4x4(
        w0.2 as u32,
        (w0.2 >> 32) as u32,
        w0.3 as u32,
        (w0.3 >> 32) as u32,
        q,
    );
    let (a1_0, a1_1, _, _) = super::quad_transpose_4x4(
        w1.0 as u32,
        (w1.0 >> 32) as u32,
        w1.1 as u32,
        (w1.1 >> 32) as u32,
        q,
    );
    let (a3_0, a3_1, _, _) = super::quad_transpose_4x4(
        w1.2 as u32,
        (w1.2 >> 32) as u32,
        w1.3 as u32,
        (w1.3 >> 32) as u32,
        q,
    );
    macro_rules! grp_mma2 {
        ($j:literal, $a0:ident, $a1:ident, $a2:ident, $a3:ident) => {{
            let (b0, b1) = if tok_live {
                (
                    super::tc_lds_u32_s(sh_x_g0_s + ($j * 256)),
                    super::tc_lds_u32_s(sh_x_g0_s + ($j * 256 + 128)),
                )
            } else {
                (0u32, 0u32)
            };
            let sfa = ((sc2_lo >> ($j * 8)) & 0xFF) | (((sc2_hi >> ($j * 8)) & 0xFF) << 8);
            let sfb = (sfb2 >> ($j * 8)) & 0xFF;
            super::mma_m16n8k32_e4m3(
                &mut d0, &mut d1, &mut d2, &mut d3, $a0, $a1, $a2, $a3, b0, b1, sfa, sfb,
            );
        }};
    }
    grp_mma2!(0, a0_0, a1_0, a2_0, a3_0);
    grp_mma2!(1, a0_1, a1_1, a2_1, a3_1);
    (d0, d1, d2, d3)
}

/// 1-wave native MXFP8 `m16n8k32` (`QMMA.SF`) narrow/verify/batch `hc_up` (`M in 1..=16`):
/// - `wy < 6` covers `2` `m16` tiles x `3` K-chunks (`0..128, 128..256, 256..320`), ZERO Wave 1.
/// - When `WAIT_LO_CTR == true` (`run_s7c_verify_after_down`), pre-issues 100% of MXFP8 weights
///   and scales BEFORE polling `v_hc_lo_ctr >= sh_lo_tgt` + all-256-thread `fence.acquire.gpu;`.
/// - Dual-bank `[0..6144)` / `[6144..12288)` handles both `M <= 8` and `9..=16`, followed by
///   parallel collapse (`!HEAD` -> `P_CUR`, `HEAD` -> `V_GATE`) and `!HEAD` 8-warp BF16 `inject`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn hc_up_tc_narrow_inject<const FUSED_RES_NORM: bool>(
    cx: &Ctx,
    args_tc: u64,
    tap_tc: u32,
    lr_tc: u32,
    prow0: u32,
    lane: u32,
    r: usize,
    sl_inj: usize,
    inj_off_pre: usize,
    w0_a: (u64, u64, u64, u64),
    w0_b: (u64, u64, u64, u64),
    xn_slot: usize,
    p_base: usize,
) {
    let (src_base, src_stride) = if FUSED_RES_NORM {
        (
            arg_u64(args_tc, super::fused_st_hc_down::HC_NORM_RES_SLOT) as *const f32,
            arg_u64(args_tc, super::fused_st_hc_down::HC_NORM_RES_STRIDE_SLOT) as usize,
        )
    } else {
        (
            arg_u64(args_tc, xn_slot) as *const f32,
            arg_u64(args_tc, p_base + 13) as usize,
        )
    };
    let norm_w = if FUSED_RES_NORM {
        super::fused_st_hc_norm::norm_table_entry(
            arg_u64(args_tc, super::fused_st_hc_down::HC_NORM_W_TAB_SLOT) as *const u64,
            tap_tc,
        ) as *const f32
    } else {
        core::ptr::null()
    };
    let stream = (sl_inj >> 1) as u32;
    let base_k = sl_inj * 1280;
    let off0 = (lane * 16) as usize;
    let off2 = 1024 + (lane * 8) as usize;

    let mut prow_u = prow0;
    while prow_u < lr_tc {
        let prow = prow_u as usize;
        let src_k = src_base.add(prow * src_stride + base_k);
        let norm_k = if FUSED_RES_NORM {
            norm_w.add(base_k)
        } else {
            core::ptr::null()
        };
        macro_rules! ld_x4 {
            ($off:expr) => {{
                if FUSED_RES_NORM {
                    let (r0, r1, r2, r3) = lo_ldg_v4(src_k.add($off));
                    let (w0, w1, w2, w3) = hc_up_ld_nc_v4_f32(norm_k.add($off));
                    (
                        r0 * (w0 + 1.0f32),
                        r1 * (w1 + 1.0f32),
                        r2 * (w2 + 1.0f32),
                        r3 * (w3 + 1.0f32),
                    )
                } else {
                    lo_ldg_v4(src_k.add($off))
                }
            }};
        }
        let mut sacc = {
            let x0a = ld_x4!(off0);
            let x0b = ld_x4!(off0 + 4);
            dot8_bf16_u64_f32(w0_a.0, w0_a.1, x0a, x0b)
        };
        sacc += {
            let x0c = ld_x4!(off0 + 8);
            let x0d = ld_x4!(off0 + 12);
            dot8_bf16_u64_f32(w0_a.2, w0_a.3, x0c, x0d)
        };
        sacc += {
            let x1a = ld_x4!(off0 + 512);
            let x1b = ld_x4!(off0 + 516);
            dot8_bf16_u64_f32(w0_b.0, w0_b.1, x1a, x1b)
        };
        sacc += {
            let x1c = ld_x4!(off0 + 520);
            let x1d = ld_x4!(off0 + 524);
            dot8_bf16_u64_f32(w0_b.2, w0_b.3, x1c, x1d)
        };
        sacc += {
            let inject_w =
                *(arg_u64(args_tc, p_base + 5) as *const u64).add(tap_tc as usize) as *const u8;
            let wr = inject_w.add(inj_off_pre * 2);
            let wi2 = w_ldg_v4(wr.add((2048 + lane * 16) as usize) as *const u32);
            let x2a = ld_x4!(off2);
            let x2b = ld_x4!(off2 + 4);
            dot8_bf16_f32(wi2, x2a, x2b)
        };

        let mut v = warp::reduce_sum_f32(sacc);
        if lane == 0 {
            if FUSED_RES_NORM {
                let inv = *(cx.sh_f32(
                    super::fused_st_hc_down::S7C_V_SH_SCALE_WORD
                        + ((prow_u << 2) | stream) as usize,
                ) as *const f32);
                v *= inv;
            }
            let ip_stride = arg_u64(args_tc, p_base + 16) as usize;
            let io_stride = arg_u64(args_tc, p_base + 17) as usize;
            let inj_part_base = arg_u64(args_tc, p_base + 7) as *mut f32;
            let inj_ctr = arg_u64(args_tc, p_base + 8) as *mut u64;
            let inject_out_base = arg_u64(args_tc, p_base + 6) as *mut f32;
            let inj_part = inj_part_base.add(prow * ip_stride);
            *inj_part.add(r * 8 + sl_inj) = v;
            let slot = inj_ctr.add(prow * 4 + r);
            let o = atom_add_release_u64(slot, 1);
            if o % 8 == 7 {
                ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                let acc = inj_part_fold8(inj_part.add(r * 8));
                *inject_out_base.add(prow * io_stride + r) = acc;
            }
        }
        if FUSED_RES_NORM {
            break;
        }
        prow_u += 8;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn hc_up_mxfp8_tc_narrow<
    const HEAD: bool,
    const WAIT_LO_CTR: bool,
    const ALLOW_FUSED_RES_NORM: bool,
>(
    cx: &Ctx,
    args_u: u64,
    bx_u: u32,
    tid_u: u32,
    tap_u: u32,
    lr_u: u32,
    v_hc_lo_ctr: *mut u64,
) {
    let p_base = P_BASE_UP;
    let lo_slot = if HEAD { V_LO } else { p_base + 3 };
    let xn_slot = if HEAD { V_XN } else { p_base + 2 };
    let f_ctas = FUSED_CTAS as u32;
    let z4 = (0u64, 0u64, 0u64, 0u64);

    let mut args_tc = args_u;
    let mut bx_tc = bx_u;
    let mut tid_tc = tid_u;
    let mut tap_tc = tap_u;
    let mut lr_tc = lr_u;
    let mut lo_ctr_tc = v_hc_lo_ctr as u64;
    ptx_asm!(
        "",
        inout("+l") args_tc,
        inout("+r") bx_tc,
        inout("+r") tid_tc,
        inout("+r") tap_tc,
        inout("+r") lr_tc,
        inout("+l") lo_ctr_tc,
        clobber("memory"),
    );

    let (w0_a, w0_b, lane, is_inj_warp, inj_prow0, inj_r, p_blk_pre, inj_off_pre) = {
        let (mx_uw, mx_us) = hc_up_mx_ptrs(args_tc, tap_tc);
        let i_s_tc = (bx_tc * 2560) / f_ctas;
        let i_e_tc = ((bx_tc + 1) * 2560) / f_ctas;
        let n_items_tc = i_e_tc - i_s_tc;
        let wy = tid_tc >> 5;
        let lane = tid_tc & 31;
        let rr = lane >> 2;
        let q = lane & 3;
        let ok_r = rr < n_items_tc;
        let (sfa_lo, _) = super::tc_sfa_lane_info(lane);
        let tile = if wy < 3 { 0u32 } else { 1u32 };
        let c_k = if wy < 3 { wy } else { wy - 3 };
        let sub0_a = tile << 1;

        let p_blk_pre = bx_tc / 47;
        let q_blk_pre = bx_tc - p_blk_pre * 47;
        let r_m_pre = (q_blk_pre * 38) % 47;
        let inj_r = r_m_pre & 3;
        let inj_prow0 = ((r_m_pre >> 2) << 1) + (wy - 6);
        let is_inj_warp = !HEAD && wy >= 6 && r_m_pre < 16 && inj_prow0 < lr_tc;
        let inj_off_pre = (inj_r as usize) * 10240 + (p_blk_pre as usize) * 1280;

        // Pre-issue 100% of MXFP8 weights (`w0_a, w0_b`) + L2-prefetch scales (`mx_us`), and overlap
        // BF16 `inject_w` preloads into the same `(w0_a, w0_b)` registers on idle warps `6..7`.
        let (w0_a, w0_b) = if wy < 6 && ok_r && (c_k < 2 || q < 2) {
            let p0 = mx_uw.add(
                (((sub0_a * 2560 + i_s_tc + rr) as usize) * 320)
                    + ((c_k as usize) << 7)
                    + ((q as usize) << 5),
            );
            (
                super::w_ldg_v4_u64_l2ef(p0 as *const u32),
                super::w_ldg_v4_u64_l2ef(p0.add(2560 * 320) as *const u32),
            )
        } else if is_inj_warp {
            let inject_w =
                *(arg_u64(args_tc, p_base + 5) as *const u64).add(tap_tc as usize) as *const u8;
            let wr = inject_w.add(inj_off_pre * 2);
            ptx_asm!(
                "prefetch.global.L2 [%0];",
                in("l") wr.add((2048 + lane * 16) as usize),
            );
            (
                super::w_ldg_v4_u64_l2ef(wr.add((lane * 32) as usize) as *const u32),
                super::w_ldg_v4_u64_l2ef(wr.add((1024 + lane * 32) as usize) as *const u32),
            )
        } else {
            (z4, z4)
        };
        let sc_lo_pre = if wy < 6 && (sfa_lo & 7) < n_items_tc {
            let sub_sc = sub0_a + (sfa_lo >> 3);
            let r_sc = sfa_lo & 7;
            let sp = mx_us.add(
                (((sub_sc * 2560 + i_s_tc + r_sc) as usize) * 10) + ((c_k as usize) << 2),
            );
            if c_k < 2 {
                hc_up_ld_nc_u16(sp) | (hc_up_ld_nc_u16(sp.add(2)) << 16)
            } else {
                hc_up_ld_nc_u16(sp) | 0x7F7F_0000
            }
        } else {
            0x7F7F_7F7F
        };

        if wy < 6 {
            *(cx.sh_f32(S7C_V_SH_UP_SCLO_WORD + tid_tc as usize) as *mut u32) = sc_lo_pre;
        }
        (w0_a, w0_b, lane, is_inj_warp, inj_prow0, inj_r, p_blk_pre, inj_off_pre)
    };

    const SH_UP_MX_HI_B: u32 = 6144; // [6144..12288): hi8 lo + scales + red (<= 24,552 B)

    macro_rules! stage_hc_up_lo_smem {
        () => {{
            let sh_lo_st = shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
            let sh_los_st = sh_lo_st + 2560; // [2560..2688): [8][16] u8 UE8M0 scales
            let n_lo_st = if !ALLOW_FUSED_RES_NORM && lr_tc > 8 {
                8u32
            } else {
                lr_tc
            };
            let lo_init = arg_u64(args_tc, lo_slot) as *const f32;
            let lo_stride_init = if HEAD {
                320u32
            } else {
                arg_u64(args_tc, p_base + 14) as u32
            };
            hc_up_stage_lo_e4m3_10(lo_init, lo_stride_init, n_lo_st, sh_lo_st, sh_los_st, tid_tc);
            if !ALLOW_FUSED_RES_NORM && lr_tc > 8 {
                hc_up_stage_lo_e4m3_10(
                    lo_init.add(8usize * (lo_stride_init as usize)),
                    lo_stride_init,
                    lr_tc - 8,
                    sh_lo_st + SH_UP_MX_HI_B,
                    sh_los_st + SH_UP_MX_HI_B,
                    tid_tc,
                );
            }
        }};
    }

    macro_rules! run_hc_up_qmma {
        ($wy_m:expr) => {{
            let wy_m: u32 = $wy_m;
            let lane_m = tid_tc & 31;
            let rr_m = lane_m >> 2;
            let q_m = lane_m & 3;
            let c0_tok_m = q_m << 1;
            let c_k_m = if wy_m < 3 { wy_m } else { wy_m - 3 };
            let (_, src_lane_hi_m) = super::tc_sfa_lane_info(lane_m);
            let sc_lo = *(cx.sh_f32(S7C_V_SH_UP_SCLO_WORD + tid_tc as usize) as *const u32);
            let sh_lo_s = shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
            let sh_los_s = sh_lo_s + 2560;
            let sh_red_s = sh_lo_s + 3072; // [3072..6144): 6 work units x [8 toks][16 rows]
            let n_lo_tc = if !ALLOW_FUSED_RES_NORM && lr_tc > 8 {
                8u32
            } else {
                lr_tc
            };
            let tok_live = rr_m < n_lo_tc;
            let sfb4 = if tok_live {
                super::tc_lds_u32_s(sh_los_s + (rr_m << 4) + (c_k_m << 2))
            } else {
                0x7F7F_7F7F
            };
            let sh_x_c = sh_lo_s + (c_k_m << 10) + (lane_m << 2);
            let (d0, d1, d2, d3) = if c_k_m < 2 {
                super::tc_m16n8k32_k128_step(
                    0.0f32,
                    0.0f32,
                    0.0f32,
                    0.0f32,
                    w0_a,
                    w0_b,
                    sc_lo,
                    src_lane_hi_m,
                    sh_x_c,
                    sfb4,
                    tok_live,
                    q_m,
                )
            } else {
                hc_up_m16n8k32_k64_step(
                    0.0f32,
                    0.0f32,
                    0.0f32,
                    0.0f32,
                    w0_a,
                    w0_b,
                    sc_lo,
                    src_lane_hi_m,
                    sh_x_c,
                    sfb4,
                    tok_live,
                    q_m,
                )
            };
            let red_w = sh_red_s + (wy_m << 9);
            if c0_tok_m < n_lo_tc {
                super::tc_sts_f32_s(red_w + ((c0_tok_m << 4) + rr_m) * 4, d0);
                super::tc_sts_f32_s(red_w + ((c0_tok_m << 4) + rr_m + 8) * 4, d2);
            }
            if c0_tok_m + 1 < n_lo_tc {
                super::tc_sts_f32_s(red_w + (((c0_tok_m + 1) << 4) + rr_m) * 4, d1);
                super::tc_sts_f32_s(red_w + (((c0_tok_m + 1) << 4) + rr_m + 8) * 4, d3);
            }
            if !ALLOW_FUSED_RES_NORM && lr_tc > 8 {
                let n_hi_tc = lr_tc - 8;
                let tok_live_hi = rr_m < n_hi_tc;
                let sfb4_hi = if tok_live_hi {
                    super::tc_lds_u32_s(sh_los_s + SH_UP_MX_HI_B + (rr_m << 4) + (c_k_m << 2))
                } else {
                    0x7F7F_7F7F
                };
                let sh_x_c_hi = sh_lo_s + SH_UP_MX_HI_B + (c_k_m << 10) + (lane_m << 2);
                let (e0, e1, e2, e3) = if c_k_m < 2 {
                    super::tc_m16n8k32_k128_step(
                        0.0f32,
                        0.0f32,
                        0.0f32,
                        0.0f32,
                        w0_a,
                        w0_b,
                        sc_lo,
                        src_lane_hi_m,
                        sh_x_c_hi,
                        sfb4_hi,
                        tok_live_hi,
                        q_m,
                    )
                } else {
                    hc_up_m16n8k32_k64_step(
                        0.0f32,
                        0.0f32,
                        0.0f32,
                        0.0f32,
                        w0_a,
                        w0_b,
                        sc_lo,
                        src_lane_hi_m,
                        sh_x_c_hi,
                        sfb4_hi,
                        tok_live_hi,
                        q_m,
                    )
                };
                let red_w_hi = sh_red_s + SH_UP_MX_HI_B + (wy_m << 9);
                if c0_tok_m < n_hi_tc {
                    super::tc_sts_f32_s(red_w_hi + ((c0_tok_m << 4) + rr_m) * 4, e0);
                    super::tc_sts_f32_s(red_w_hi + ((c0_tok_m << 4) + rr_m + 8) * 4, e2);
                }
                if c0_tok_m + 1 < n_hi_tc {
                    super::tc_sts_f32_s(red_w_hi + (((c0_tok_m + 1) << 4) + rr_m) * 4, e1);
                    super::tc_sts_f32_s(red_w_hi + (((c0_tok_m + 1) << 4) + rr_m + 8) * 4, e3);
                }
            }
        }};
    }

    let (w0_a, w0_b, bx_m) = if WAIT_LO_CTR {
        let bx_out: u32;
        if tid_tc < 192 {
            if tid_tc == 0 {
                let tgt =
                    *(cx.sh_f32(super::fused_st_hc_down::S7C_V_SH_LO_TGT_WORD) as *const u64);
                while super::ld_relaxed_gpu_u64(lo_ctr_tc as *const u64) < tgt {}
            }
            ptx_asm!("bar.sync 1, 192;", clobber("memory"));
            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            stage_hc_up_lo_smem!();
            ptx_asm!("bar.sync 1, 192;", clobber("memory"));
            run_hc_up_qmma!(tid_tc >> 5);
        } else if is_inj_warp {
            // Overlap BF16 `inject` path on warps 6..7 behind `hc_down`'s `v_hc_lo_ctr` finisher wait
            // and warps 0..5 `lo` staging + QMMA, converging once before the 8-warp epilogue.
            if !HEAD
                && ALLOW_FUSED_RES_NORM
                && *(cx.sh_f32(super::fused_st_hc_down::S7C_V_SH_PRE_NORM_WORD) as *const u32)
                    != 0
            {
                hc_up_tc_narrow_inject::<true>(
                    cx,
                    args_tc,
                    tap_tc,
                    lr_tc,
                    inj_prow0,
                    lane,
                    inj_r as usize,
                    p_blk_pre as usize,
                    inj_off_pre,
                    w0_a,
                    w0_b,
                    xn_slot,
                    p_base,
                );
            } else {
                hc_up_tc_narrow_inject::<false>(
                    cx,
                    args_tc,
                    tap_tc,
                    lr_tc,
                    inj_prow0,
                    lane,
                    inj_r as usize,
                    p_blk_pre as usize,
                    inj_off_pre,
                    w0_a,
                    w0_b,
                    xn_slot,
                    p_base,
                );
            }
        }
        thread::sync_threads();
        ptx_asm!(
            "mov.u32 %0, %%ctaid.x;",
            out("=r") bx_out,
            inout("+r") lr_tc,
            inout("+r") tid_tc,
            inout("+l") args_tc,
            inout("+r") tap_tc,
            clobber("memory"),
        );
        (w0_a, w0_b, bx_out)
    } else {
        stage_hc_up_lo_smem!();
        thread::sync_threads();
        let bx_out: u32;
        ptx_asm!(
            "mov.u32 %0, %%ctaid.x;",
            out("=r") bx_out,
            inout("+r") lr_tc,
            inout("+r") tid_tc,
            inout("+l") args_tc,
            inout("+r") tap_tc,
            clobber("memory"),
        );
        let wy_m = tid_tc >> 5;
        if wy_m < 6 {
            run_hc_up_qmma!(wy_m);
        } else {
            let lane_i = tid_tc & 31;
            let p_blk_i = bx_out / 47;
            let q_blk_i = bx_out - p_blk_i * 47;
            let r_m_i = (q_blk_i * 38) % 47;
            let inj_r_i = r_m_i & 3;
            let inj_prow0_i = ((r_m_i >> 2) << 1) + (wy_m - 6);
            if !HEAD && r_m_i < 16 && inj_prow0_i < lr_tc {
                let inj_off_i = (inj_r_i as usize) * 10240 + (p_blk_i as usize) * 1280;
                hc_up_tc_narrow_inject::<false>(
                    cx,
                    args_tc,
                    tap_tc,
                    lr_tc,
                    inj_prow0_i,
                    lane_i,
                    inj_r_i as usize,
                    p_blk_i as usize,
                    inj_off_i,
                    w0_a,
                    w0_b,
                    xn_slot,
                    p_base,
                );
            }
        }
        thread::sync_threads();
        (w0_a, w0_b, bx_out)
    };
    let _ = (&w0_a, &w0_b);

    let mut post_args = args_tc;
    let mut post_bx = bx_m;
    let mut post_tid = tid_tc;
    let mut post_tap = tap_tc;
    let mut post_lr = lr_tc;
    ptx_asm!(
        "",
        inout("+l") post_args,
        inout("+r") post_bx,
        inout("+r") post_tid,
        inout("+r") post_tap,
        inout("+r") post_lr,
        clobber("memory"),
    );

    let post_red_s = shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8) + 3072;
    let pw_id = post_tid >> 5;
    let plane = post_tid & 31;
    let pi_s = (post_bx * 2560) / f_ctas;
    let pn_items = ((post_bx + 1) * 2560) / f_ctas - pi_s;
    let sub = plane >> 3;
    let item_l = plane & 7;
    let active = item_l < pn_items;
    let col_ep = (sub * 2560 + pi_s + item_l) as usize;
    let fused_res_norm = !HEAD
        && ALLOW_FUSED_RES_NORM
        && *(cx.sh_f32(super::fused_st_hc_down::S7C_V_SH_PRE_NORM_WORD) as *const u32) != 0;
    let norm_w_ep = if !HEAD && fused_res_norm {
        super::fused_st_hc_norm::norm_table_entry(
            arg_u64(post_args, super::fused_st_hc_down::HC_NORM_W_TAB_SLOT) as *const u64,
            post_tap,
        ) as *const f32
    } else {
        core::ptr::null()
    };
    let nw_plus1_ep = if !HEAD && fused_res_norm && active {
        hc_up_ld_nc_f32(norm_w_ep.add(col_ep)) + 1.0f32
    } else {
        0.0f32
    };
    let (src_base_ep, src_stride_ep) = if HEAD {
        (core::ptr::null(), 0usize)
    } else if fused_res_norm {
        (
            arg_u64(post_args, super::fused_st_hc_down::HC_NORM_RES_SLOT) as *const f32,
            arg_u64(post_args, super::fused_st_hc_down::HC_NORM_RES_STRIDE_SLOT) as usize,
        )
    } else {
        (
            arg_u64(post_args, xn_slot) as *const f32,
            arg_u64(post_args, p_base + 13) as usize,
        )
    };

    let mut tok_base = 0u32;
    while tok_base < post_lr {
        ptx_asm!("", inout("+r") tok_base);
        let tok = tok_base + pw_id;
        if tok < post_lr {
            let src_val = if !HEAD && active {
                if fused_res_norm {
                    let inv = *(cx.sh_f32(
                        super::fused_st_hc_down::S7C_V_SH_SCALE_WORD + ((tok << 2) | sub) as usize,
                    ) as *const f32);
                    (*src_base_ep.add(tok as usize * src_stride_ep + col_ep) * inv) * nw_plus1_ep
                } else {
                    *src_base_ep.add(tok as usize * src_stride_ep + col_ep)
                }
            } else {
                0.0f32
            };
            let red_base = if ALLOW_FUSED_RES_NORM || tok_base == 0 {
                post_red_s
            } else {
                post_red_s + SH_UP_MX_HI_B
            };
            let row_sum = if active {
                let tile_e = sub >> 1;
                let r_in_t = ((sub & 1) << 3) + item_l;
                let base_r = red_base + (tile_e * 3) * 512 + ((pw_id << 4) + r_in_t) * 4;
                let mut s = super::tc_lds_f32_s(base_r);
                s += super::tc_lds_f32_s(base_r + 512);
                s += super::tc_lds_f32_s(base_r + 1024);
                s
            } else {
                0.0f32
            };
            if HEAD {
                if active {
                    let gate_base = arg_u64(post_args, V_GATE) as *mut f32;
                    let gate_stride = arg_u64(post_args, A_KN) as usize;
                    *gate_base.add(tok as usize * gate_stride + col_ep) = row_sum;
                }
            } else {
                let mut p = if active {
                    src_val * hc_sigmoid_tanh_q(row_sum)
                } else {
                    0.0f32
                };
                p += warp::shuffle_xor_f32(p, 16);
                p += warp::shuffle_xor_f32(p, 8);
                if active && sub == 0 {
                    let cur_base = arg_u64(post_args, p_base + 4) as *mut f32;
                    let cur_stride = arg_u64(post_args, p_base + 15) as usize;
                    *cur_base.add(tok as usize * cur_stride + (pi_s + item_l) as usize) = p;
                }
            }
        }
        if ALLOW_FUSED_RES_NORM {
            break;
        }
        tok_base += 8;
    }
}

#[inline(always)]
unsafe fn run_pre_w_impl<const ALLOW_WIDE: bool>(cx: &Ctx, l: u32, width: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    let base = P_BASE_UP;
    let n_rows_blob = cx.a64(base + 12) as u32;
    let wide = ALLOW_WIDE && (width > PRE_W as u32 || n_rows_blob > PRE_W as u32);
    if cx.bx == 0 && cx.tid == 0 {
        let m = cx.a64(base + 9) as i32;
        let k = cx.a64(base + 10) as i32;
        let kn = cx.a64(base + 11) as i64;
        let bank_w = cx.ap::<u64>(base);
        let bank_sc = cx.ap::<u64>(base + 1);
        let has_cur =
            cx.a64(base + 4) != 0 || (wide && cx.a64(P_CUR_E4M3) != 0 && cx.a64(P_CUR_SC) != 0);
        let narrow_bad = !wide && !validate_s7c_verify_up::<false>(cx, l, n_rows_blob);
        let bad = width == 0
            || width > PRE_W_MAX
            || l >= HEAD_TAP
            || m != GRID.0 as i32 - 32
            || k <= 0
            || k % 32 != 0
            || kn <= 0
            || kn % 4 != 0
            || kn / 4 != m as i64
            || kn % 8 != 0
            || bank_w.is_null()
            || bank_sc.is_null()
            || *bank_w.add(l as usize) == 0
            || *bank_sc.add(l as usize) == 0
            || cx.a64(base + 2) == 0
            || cx.a64(base + 3) == 0
            || !has_cur
            || cx.a64(base + 5) == 0
            || *(cx.a64(base + 5) as *const u64).add(l as usize) == 0
            || cx.a64(base + 6) == 0
            || n_rows_blob == 0
            || n_rows_blob > width
            || narrow_bad;
        if bad {
            refuse_unfilled_window();
        }
    }
    if ALLOW_WIDE && wide {
        let m = cx.a64(base + 9) as u32;
        let kk = cx.a64(base + 10) as u32;
        let kn = cx.a64(base + 11) as u32;
        hc_up_mxfp8_wide_tc(
            cx.sh_f32(0),
            cx.sh_ext_f32(0),
            cx.args,
            cx.bx as u32,
            cx.tid as u32,
            l,
            m,
            kk,
            kn,
            n_rows_blob,
        );
    } else {
        hc_up_mxfp8_tc_narrow::<false, false, false>(
            cx,
            cx.args,
            cx.bx as u32,
            cx.tid as u32,
            l,
            n_rows_blob,
            core::ptr::null_mut(),
        );
    }
}

#[inline(always)]
pub unsafe fn run_pre_w(cx: &Ctx, l: u32, width: u32) {
    run_pre_w_impl::<true>(cx, l, width);
}

#[inline(always)]
pub unsafe fn run_pre_w_narrow(cx: &Ctx, l: u32, width: u32) {
    run_pre_w_impl::<false>(cx, l, width);
}

#[inline(always)]
pub unsafe fn run_pre(cx: &Ctx, l: u32) {
    let w = if cx.is_barrier_walk() {
        PRE_W as u32
    } else {
        let n_rows = cx.a64(P_BASE_UP + 12) as u32;
        if n_rows > PRE_W as u32 {
            n_rows
        } else {
            PRE_W as u32
        }
    };
    run_pre_w(cx, l, w);
}

/// Multi-session batched decode (`M in 1..=16`): native MXFP8 `QMMA.SF` 1-wave TC.
#[inline(always)]
pub(crate) unsafe fn run_batched(cx: &Ctx, tap: u32, m_dec: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    if m_dec == 0 || m_dec > BATCH_MAX_ROWS || tap > HEAD_TAP {
        refuse_unfilled_window();
    }
    if tap < HEAD_TAP {
        run_pre_w_narrow(cx, tap, m_dec);
        return;
    }
    if cx.bx == 0 && cx.tid == 0 && !validate_s7c_verify_up::<true>(cx, HEAD_TAP, m_dec) {
        refuse_unfilled_window();
    }
    hc_up_mxfp8_tc_narrow::<true, false, false>(
        cx,
        cx.args,
        cx.bx as u32,
        cx.tid as u32,
        HEAD_TAP,
        m_dec,
        core::ptr::null_mut(),
    );
}

/// Multi-row speculative verify head up (`HEAD_TAP = 96`, `M <= 8`): native MXFP8 `QMMA.SF` 1-wave TC.
#[inline(always)]
pub(crate) unsafe fn run_verify(cx: &Ctx, l: u32, live_rows: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    if cx.bx == 0
        && cx.tid == 0
        && (l != HEAD_TAP
            || live_rows == 0
            || live_rows > VERIFY_W
            || !validate_s7c_verify_up::<true>(cx, l, live_rows))
    {
        refuse_unfilled_window();
    }
    hc_up_mxfp8_tc_narrow::<true, false, false>(
        cx,
        cx.args,
        cx.bx as u32,
        cx.tid as u32,
        l,
        live_rows,
        core::ptr::null_mut(),
    );
}

/// Stage-7C fused Verify/Batch HC Phase-3 (`hc_up` after `hc_down`, `0` grid barrier via
/// `v_hc_lo_ctr`, native MXFP8 `QMMA.SF` 1-wave TC + post-collapse 8-warp BF16 `inject`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn run_s7c_verify_after_down<const HEAD: bool, const ALLOW_FUSED_RES_NORM: bool>(
    cx: &Ctx,
    args_u: u64,
    bx_u: u32,
    tid_u: u32,
    tap_u: u32,
    lr_u: u32,
    v_hc_lo_ctr: *mut u64,
) {
    hc_up_mxfp8_tc_narrow::<HEAD, true, ALLOW_FUSED_RES_NORM>(
        cx,
        args_u,
        bx_u,
        tid_u,
        tap_u,
        lr_u,
        v_hc_lo_ctr,
    );
}

pub const SH_BASE: usize = 1028;
const _: () = assert!(SH_BASE == 1028 && SH_BASE % 4 == 0);
const _: () = assert!(SH_F32 == SH_BASE + 132 && SH_F32 <= super::fused::SH_F32);
const _: () = assert!(2 * BLOCK == super::fused::FUSED_THREADS);
const _: () = assert!(GRID.0 as usize == 2592 && FUSED_CTAS == 376);
const _: () = assert!(A0 == super::fused::S_HC_UP as usize * super::fused::ARG_STRIDE);
const _: () = {
    let mut bx = 0u32;
    while bx < 376 {
        let n_items = ((bx + 1) * 2560) / 376 - (bx * 2560) / 376;
        assert!(n_items == 6 || n_items == 7);
        bx += 1;
    }
};

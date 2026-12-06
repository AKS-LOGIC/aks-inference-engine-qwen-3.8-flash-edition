// Stage `moe_gu` (id S_MOE_GU = 17, twin P_MOE_GU = 59). Contract: ../fused.rs.
// Phase 3 SM120 GDDR7 saturation build:
//   - S_MOE_GU::run: 256T Dual-WG (BarId<0>/BarId<1>), NS=4 cp_wait(2) (3 groups = 8640 B/CTA outstanding
//     per WG -> 17280 B/CTA = 34560 B/SM peak, 27.6 KB/SM weight/scale MLP;
//     11648 SMEM + 15 pad + 4 FLAG per WG), cross-replay prologue overlap, ar == 0 st.v2.f32
//     partials (-294.9 MB/pass), register SwiGLU + compact a4d/ascd (st.u64/st.u32), 17:1
//     cost-weighted coop_window + zero-barrier coop_warp_batch shdown.
//   - P_MOE_GU::run_pre / run_verify: 256T Gate/Up Split-WG, NS=3 cp_wait(1) + fold_buf (5940 words),
//     ld.global.ca.v4.u32 + st.shared.v4.b32 A-tile load, union-major grouping from
//     P_MOE_ROUTER (mu_gc/mu_gs/mu_ng) with live_cnt prefix across 1..=rows and
//     SPK=8 contiguous ki_of association parity (`run` == `run_verify` bit-exact).
//   - Note on cp.async width: cp.async.cg.shared.global [%0], [%1], 16 has no wider form on sm_120a.

use super::fused::Ctx;
use super::*;

/// Original launch (gx, gy, gz) = (10, split_k, 20); gy is runtime (A_SPK).
pub const GRID: (u32, u32) = (10, 20);
/// Per-WG thread count (two 128-thread WGs per 256-thread CTA).
pub const BLOCK: usize = 128;
/// 16 B-aligned f32 word stride per WG: ceil((11648 B SMEM + 15 pad + 4 FLAG)/16) * 4 = 2920.
pub const WG_STRIDE: usize = 2920;
/// Total Dual-WG arena claim in f32 words: 5840 words = 23,360 B <= 6144 words (24,576 B).
pub const SH_F32: usize = WG_STRIDE * 2;

/// The (8,4) profile's GU split (`model.moe_splits.0` = 8).
pub const SPK: i32 = 8;
/// Arrivals per counter bucket: SPK k-slices x 2 projections (gate, up) = 16.
pub const ARRIVALS: u64 = (2 * SPK) as u64;
const _: [(); 16] = [(); ARRIVALS as usize];
/// u64 words per `d_moe_nctr` key (one 128 B line).
const CTR_KEY_WORDS: usize = 16;

const _: () = assert!(
    WG_STRIDE * 4 >= 15 + SM_BYTES + 4
        && WG_STRIDE % 4 == 0
        && super::fused::FUSED_THREADS == 2 * BLOCK
        && SH_F32 <= super::fused::ARENA_WIRED_MAX
        && SH_F32 <= super::fused::SH_F32,
    "moe_gu dual-WG arena claim exceeds fused SH_F32 / ARENA_WIRED_MAX"
);

#[inline(always)]
fn absf(v: f32) -> f32 {
    if v < 0.0 { -v } else { v }
}

#[inline(always)]
unsafe fn st_v2_f32(p: *mut f32, a: f32, b: f32) {
    unsafe {
        ptx_asm!(
            "st.global.v2.f32 [%0], {%1,%2};",
            in("l") p,
            in("f") a,
            in("f") b,
        );
    }
}

#[inline(always)]
unsafe fn st_u64_global(p: *mut u64, v: u64) {
    unsafe {
        ptx_asm!("st.global.u64 [%0], %1;", in("l") p as u64, in("l") v);
    }
}

#[inline(always)]
unsafe fn st_u32_global(p: *mut u32, v: u32) {
    unsafe {
        ptx_asm!("st.global.u32 [%0], %1;", in("l") p as u64, in("r") v);
    }
}

#[inline(always)]
unsafe fn ld_shared_u32(saddr: u32) -> u32 {
    let v: u32;
    unsafe {
        ptx_asm!("ld.shared.b32 %0, [%1];", out("=r") v, in("r") saddr);
    }
    v
}

#[inline(always)]
unsafe fn st_shared_u32(saddr: u32, v: u32) {
    unsafe {
        ptx_asm!(
            "st.shared.b32 [%0], %1;",
            in("r") saddr,
            in("r") v,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn ld_global_u32(p: *const u32) -> u32 {
    let v: u32;
    unsafe {
        ptx_asm!("ld.global.u32 %0, [%1];", out("=r") v, in("l") p);
    }
    v
}

#[inline(always)]
unsafe fn cp_async16_s(dst_s: u32, src: *const u8) {
    unsafe {
        ptx_asm!(
            "cp.async.cg.shared.global [%0], [%1], 16;",
            in("r") dst_s,
            in("l") src,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn cp_wait_3() {
    unsafe {
        ptx_asm!("cp.async.wait_group 3;", clobber("memory"));
    }
}

#[inline(always)]
unsafe fn atom_release_u64_gu(p: *mut u64, v: u64) -> u64 {
    let old: u64;
    unsafe {
        ptx_asm!(
            "atom.release.gpu.global.add.u64 %0, [%1], %2;",
            out("=l") old,
            in("l") p,
            in("l") v,
            clobber("memory"),
        );
    }
    old
}

#[inline(always)]
unsafe fn ld_cg_v4_f32_gu(p: *const f32) -> (f32, f32, f32, f32) {
    let a: f32;
    let b: f32;
    let c: f32;
    let d: f32;
    unsafe {
        ptx_asm!(
            "ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];",
            out("=f") a,
            out("=f") b,
            out("=f") c,
            out("=f") d,
            in("l") p,
        );
    }
    (a, b, c, d)
}

#[inline(always)]
unsafe fn l2_policy_evict_first_gu() -> u64 {
    let pol: u64;
    unsafe {
        ptx_asm!(
            "createpolicy.fractional.L2::evict_first.b64 %0, %1;",
            out("=l") pol,
            in("f") 1.0f32,
        );
    }
    pol
}

#[inline(always)]
unsafe fn l2_policy_evict_last_gu() -> u64 {
    let pol: u64;
    unsafe {
        ptx_asm!(
            "createpolicy.fractional.L2::evict_last.b64 %0, %1;",
            out("=l") pol,
            in("f") 1.0f32,
        );
    }
    pol
}

#[inline(always)]
unsafe fn w_ldg_v4_u64_l2hint_gu(ptr: *const u32, l2_pol: u64) -> (u64, u64, u64, u64) {
    let (q0, q1, q2, q3): (u64, u64, u64, u64);
    unsafe {
        ptx_asm!(
            "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.b64 {%0,%1,%2,%3}, [%4], %5;",
            out("=l") q0,
            out("=l") q1,
            out("=l") q2,
            out("=l") q3,
            in("l") ptr as u64,
            in("l") l2_pol,
        );
    }
    (q0, q1, q2, q3)
}

#[inline(always)]
unsafe fn w_ldg_b128_l2hint_gu(ptr: *const u32, l2_pol: u64) -> (u64, u64) {
    let (lo, hi): (u64, u64);
    unsafe {
        ptx_asm!(
            "{ .reg .b128 %%v; ld.global.nc.L1::no_allocate.L2::cache_hint.b128 %%v, [%2], %3; mov.b128 {%0, %1}, %%v; }",
            out("=l") lo,
            out("=l") hi,
            in("l") ptr as u64,
            in("l") l2_pol,
        );
    }
    (lo, hi)
}

#[inline(always)]
unsafe fn ld_nc_u32_l2hint_gu(p: *const u32, l2_pol: u64) -> u32 {
    let v: u32;
    unsafe {
        ptx_asm!(
            "ld.global.nc.L1::no_allocate.L2::cache_hint.b32 %0, [%1], %2;",
            out("=r") v,
            in("l") p,
            in("l") l2_pol,
        );
    }
    v
}

#[inline(always)]
unsafe fn cp_async4_ca_gu(dst: *mut u8, src: *const u8) {
    let d = shared::cvta_generic_to_shared_u32(dst as *const u8);
    unsafe {
        ptx_asm!(
            "cp.async.ca.shared.global [%0], [%1], 4;",
            in("r") d,
            in("l") src,
            clobber("memory"),
        );
    }
}

/// Strict bijection on `0..752` spreading heavy WGs (`wg_id < 192`) uniformly across all 188 SMs
/// (`184` SMs get `1` heavy + `3` light WGs, `4` SMs get `2` heavy) under both consecutive-pair
/// and round-robin CTA-to-SM placement.
#[inline(always)]
const fn sm_balanced_wg_id(bx: u32, wg: u32) -> u32 {
    let hi = bx / 188;
    let lo = bx % 188;
    let bit = (lo & 1) ^ hi;
    let slot = (wg << 1) | bit;
    let pos = hi * 94 + (lo >> 1);
    slot * 188 + pos
}

#[inline(always)]
unsafe fn shfl_bfly_f32_16(v: f32, lane_mask: u32) -> f32 {
    let out: u32;
    unsafe {
        ptx_asm!(
            "shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffff;",
            out("=r") out,
            in("r") v.to_bits(),
            in("r") lane_mask,
        );
    }
    f32::from_bits(out)
}

#[inline(always)]
unsafe fn shfl_idx_u32_16(v: u32, src_lane: u32) -> u32 {
    let out: u32;
    unsafe {
        ptx_asm!(
            "shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffff;",
            out("=r") out,
            in("r") v,
            in("r") src_lane,
        );
    }
    out
}

#[inline(always)]
unsafe fn shfl_bfly_f32_32(v: f32, lane_mask: u32) -> f32 {
    let out: u32;
    unsafe {
        ptx_asm!(
            "shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;",
            out("=r") out,
            in("r") v.to_bits(),
            in("r") lane_mask,
        );
    }
    f32::from_bits(out)
}

#[inline(always)]
unsafe fn shfl_idx_u32_32(v: u32, src_lane: u32) -> u32 {
    let out: u32;
    unsafe {
        ptx_asm!(
            "shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;",
            out("=r") out,
            in("r") v,
            in("r") src_lane,
        );
    }
    out
}

#[inline(always)]
unsafe fn sync_wg(cx: &Ctx, wg: usize) {
    if wg == 0 {
        cx.sync_n_id::<0>(128);
    } else {
        cx.sync_n_id::<1>(128);
    }
}

const BASE: usize = super::fused::S_MOE_GU as usize * super::fused::ARG_STRIDE;
const A_CODES: usize = BASE + 0;
const A_SCALES: usize = BASE + 1;
const A_WSC: usize = BASE + 2;
const A_SLOT: usize = BASE + 3;
const A_A4: usize = BASE + 4;
const A_ASC: usize = BASE + 5;
const A_OUTG: usize = BASE + 6;
const A_OUTU: usize = BASE + 7;
const A_MOUT: usize = BASE + 8;
const A_A4D: usize = BASE + 9;
const A_ASCD: usize = BASE + 10;
const A_NCTR: usize = BASE + 11;
const A_K: usize = BASE + 12;
const A_N: usize = BASE + 13;
const A_SPK: usize = BASE + 14;

/// Bytes of the per-WG `SMEM` (u8, align 16) before `FLAG` (u32).
const SM_BYTES: usize = 11648;

#[inline(always)]
fn ld_off_a(lane: i32) -> i32 {
    (lane & 15) * 32 + ((lane >> 4) * 16)
}

/// L3-A5: zero-SMEM `[BM/2, 64 B]` XOR swizzle for 32 B-row A tiles (`ldmatrix.m8n8.x4.b16`).
/// Flips the 16 B half-row chunk on rows `(r & 4) != 0` (`c16 ^ ((r >> 2) & 1)`), mapping each
/// 8-lane `ldmatrix` phase onto all 8 distinct 4-bank groups (`{0,2,4,6,1,3,5,7}` = 32 banks,
/// 0 bank conflicts). Invariant across 16-row `m0` offsets (`((m0 + r) >> 2) & 1 == (r >> 2) & 1`).
#[inline(always)]
fn ld_off_a_swz(lane: i32) -> i32 {
    let r = lane & 15;
    let c16 = (lane >> 4) ^ ((r >> 2) & 1);
    (r << 5) | (c16 << 4)
}

#[inline(always)]
fn ld_off_b(lane: i32) -> i32 {
    (lane & 7) * 32 + ((lane & 8) << 1)
}

#[inline(always)]
fn sfa_off(lane: i32) -> i32 {
    let sfa_row = ((lane & 1) << 3) | (lane >> 2);
    sfa_row * 4
}

#[inline(always)]
fn sfb_off(lane: i32) -> i32 {
    let sfb_row = lane >> 2;
    sfb_row * 4
}

#[inline(always)]
unsafe fn ap_at<T>(args: u64, slot: usize) -> *mut T {
    super::arg_u64(args, slot) as *mut T
}

#[inline(always)]
unsafe fn ap_row_at<T>(args: u64, slot: usize, row: u32, stride_bytes: u64) -> *mut T {
    (super::arg_u64(args, slot) + row as u64 * stride_bytes) as *mut T
}

/// Fast `u32` (oy, oz) decomposition avoiding 64-bit `div.u64` / `rem.u64` on `SPK = 8`.
#[inline(always)]
fn split_r1(r1: u32, gy: u32) -> (u32, u32) {
    if gy == 8 {
        (r1 & 7, r1 >> 3)
    } else {
        (r1 % gy, r1 / gy)
    }
}

#[inline(always)]
unsafe fn load_stage_gu_dec(
    k_iters: usize,
    expert_w_stride: usize,
    expert_s_stride: usize,
    w4_p: *const u8,
    ws_p: *const u8,
    a4: *const u8,
    a_scale: *const u8,
    ltid: u32,
    ox_i: usize,
    m_blk: u32,
    exp_i: u32,
    base_s: u32,
    ki: u32,
) {
    let d_a_s = base_s;
    let d_b_s = base_s + 512;
    let d_fa_s = d_b_s + 2048;
    let d_fb_s = d_fa_s + 64;
    let w_off = exp_i as usize * expert_w_stride + (ox_i * k_iters + ki as usize) * 2048;
    cp_async16_s(d_b_s + (ltid << 4), w4_p.add(w_off + ltid as usize * 16));
    if ltid < 32 {
        cp_async16_s(
            d_a_s + (ltid << 4),
            a4.add((m_blk as usize * k_iters + ki as usize) * 512 + ltid as usize * 16),
        );
    }
    if ltid < 4 {
        cp_async16_s(
            d_fa_s + (ltid << 4),
            a_scale.add((m_blk as usize * k_iters + ki as usize) * 64 + ltid as usize * 16),
        );
    }
    if ltid < 16 {
        let s_off = exp_i as usize * expert_s_stride + (ox_i * k_iters + ki as usize) * 256;
        cp_async16_s(d_fb_s + (ltid << 4), ws_p.add(s_off + ltid as usize * 16));
    }
}

/// Fused Gate+Up Dual-WG (`16`-col, 4/4 active warps: warps 0..2 = Gate, warps 2..4 = Up)
/// decode path for `n % 64 == 0 && k_iters <= 40 && split_k <= k_iters`:
/// - Pre-stages row-0 `A[k_iters][32 B]` + `SFA[k_iters][4 B]` + `exp_id[10]` ONCE per CTA
///   (`1,480 B`, eliminating `576 B/ki` redundant 16x-replicated `A`/`SFA` `cp.async` traffic).
/// - All 4 warps issue coalesced private-ring `cp.async16` (`256 B` `B` + `32 B` `SFB`,
///   `NS = 8`, `PF_DEPTH = 6`, `27,648 B/SM` pure weight+scale in flight across `vb` replays)
///   and execute `OMMA.SF` (`100%` compute warps, `0` WG `bar.sync` in the `ki` loop, `0`
///   `LD.E.64` arg reloads, `0` generic `LD.E`/`LD.E.U8` SMEM loads).
/// - Halves virtual WGs (`6,400 -> 3,200`) and global `nctr` atomics (`64 -> 32`/bucket),
///   preserving exact `SPK = 8` K-slice summation order (`0`-ULP parity with `P_MOE_GU`).
/// Stage-4 Slot-Invariant Fixed `SPK = 8` Contiguous-Slice Fused Gate+Up Dual-WG
/// (`n0 == 640, k_iters == 40, split_k == 8`, `3,200` slices = `10` experts × `40` `ox` × `8`
/// contiguous `5`-`ki` slices across `752` WGs):
/// - Pre-stages `A[40][32 B]` + `SFA[40][4 B]` + `exp[10]` + XOR-swizzled `moe_shdown` `x[640]`
///   (`2,560 B` at `GU_OFF_XSH = 1536`) ONCE per CTA before `bar.sync 0, 256` (`0` per-WG `x` re-read,
///   `0` `sync_wg` barrier inside `moe_shdown`, `22,543 B <= 24,576 B` arena).
/// - Coop-aligned monotonic partition gives each WG `4` or `5` whole `5`-`ki` slices (`20` or `25`
///   contiguous `ki`), placing all `192` 5-slice WGs strictly inside `coop_window_sk16k`'s `208`
///   `<= 2`-row shdown WGs (`0` heavy-on-heavy collisions; Warp `0` never runs shdown on 5-slice WGs).
/// - Full `4`-pair (`8`-atom = `2,304 B/warp` = `36,864 B/SM` peak, `27,648 B/SM` floor at
///   `cp_wait_3()`) ring with exact `u32` magic-multiply address math (`(my_a * 13_108) >> 19`,
///   `0` runtime `/40` divs). Each slice computes a fresh `mma(0)` over `ki = sl * 5 .. sl * 5 + 5`
///   and flushes to `sl_t = sl_idx & 7`, `t = sl_idx >> 3` (`0` div40 in slice decode).
/// - Single `sync_wg` before epilogue: Warps `1..3` immediately exit to execute zero-barrier
///   `coop_warp_batch_xsh` (`moe_shdown`) concurrently while Warp `0` adds its slice counts to
///   word-1 self-resetting `A_NCTR` (target `32` slices/bucket, `0` counter divisions) +
///   single-pass dual-bucket `dec_swiglu_epilogue_dual` summing `sp = 0..8` in exact ascending order
///   (`0`-ULP bit-identical pre-quant SwiGLU & E2M1 codes vs `run_verify_v16_parity`).
/// - Returns CTA-pre-staged `sm_s + GU_OFF_XSH` for zero-barrier `coop_warp_batch_xsh`.
#[inline(always)]
unsafe fn run_dec_fused_gu(
    cx: &Ctx,
    mut args_u: u64,
    mut l_u: u32,
    mut tid_u: u32,
    mut bx_u: u32,
) -> u32 {
    const GU_OFF_A: u32 = 0; // 40 * 32 B = 1,280 B
    const GU_OFF_SFA: u32 = 1280; // 40 * 4 B = 160 B
    const GU_OFF_EXP: u32 = 1440; // 10 * 4 B = 40 B
    const GU_OFF_XSH: u32 = 1536; // 640 * 4 B = 2,560 B XOR-swizzled `moe_shdown` x
    const GU_OFF_RING: u32 = 4096; // 8 warps * 8 stages * 288 B = 18,432 B
    const GU_NS_RING: u32 = 8;
    const GU_STAGE_WARP: u32 = 288;
    const GU_WARP_RING_BYTES: u32 = GU_NS_RING * GU_STAGE_WARP; // 2,304 B
    const SD_A_X: usize = super::fused::S_MOE_SHDOWN as usize * super::fused::ARG_STRIDE + 2;
    const _: () = assert!(
        GU_OFF_EXP + 40 <= GU_OFF_XSH
            && GU_OFF_XSH % 16 == 0
            && GU_OFF_XSH + 2560 <= GU_OFF_RING
            && GU_OFF_RING % 16 == 0
            && GU_STAGE_WARP % 16 == 0
            && 15 + (GU_OFF_RING as usize) + 8 * (GU_WARP_RING_BYTES as usize)
                <= super::fused::ARENA_W_MOE_GU.1 * 4,
        "moe_gu fused Gate+Up ring exceeded ARENA_W_MOE_GU"
    );

    unsafe {
        ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+r") l_u,
            inout("+r") tid_u,
            inout("+r") bx_u,
            clobber("memory"),
        );
    }

    let sm0_s = shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
    let sm_s = (sm0_s + 15) & !15;
    {
        let a4 = ap_at::<u8>(args_u, A_A4);
        let asc = ap_at::<u8>(args_u, A_ASC);
        let slot = ap_at::<i32>(args_u, A_SLOT);
        if tid_u < 80 {
            let ki_s = tid_u >> 1;
            let half_s = tid_u & 1;
            cp_async16_s(
                sm_s + GU_OFF_A + (tid_u << 4),
                a4.add((ki_s as usize) * 512 + (half_s as usize) * 16),
            );
            if tid_u < 40 {
                let w = ld_global_u32(asc.add((tid_u as usize) * 64) as *const u32);
                st_shared_u32(sm_s + GU_OFF_SFA + (tid_u << 2), w);
            }
            if tid_u < 10 {
                let exp = ((*slot.add(tid_u as usize)) % 512) as u32;
                st_shared_u32(sm_s + GU_OFF_EXP + (tid_u << 2), exp);
            }
        } else if tid_u < 240 && super::fused_st_moe_shdown::COOP_COOPERATE {
            let x_shd = ap_at::<f32>(args_u, SD_A_X);
            if !x_shd.is_null() {
                let i4 = tid_u - 80;
                let base = (i4 << 2) as usize;
                let (a0, a1, a2, a3) = if ((x_shd as usize) & 15) == 0 {
                    super::ld_v4_f32(x_shd.add(base))
                } else {
                    (
                        *x_shd.add(base),
                        *x_shd.add(base + 1),
                        *x_shd.add(base + 2),
                        *x_shd.add(base + 3),
                    )
                };
                let swz = i4 ^ ((i4 >> 3) & 7);
                super::sts_v4_f32_s(sm_s + GU_OFF_XSH + (swz << 4), a0, a1, a2, a3);
            }
        }
        cp_commit();
        cp_wait(0);
        unsafe {
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }
    }

    let wg = (tid_u >> 7) as usize;
    let ltid = tid_u & 127;
    let warp = ltid >> 5; // 0,1 = Gate; 2,3 = Up
    let lane = ltid & 31;
    let lane_i = lane as i32;
    let proj = (warp >> 1) as usize;
    let sub8_in_16 = (warp & 1) as usize;
    let w_ring_s = sm_s + GU_OFF_RING + (tid_u >> 5) * GU_WARP_RING_BYTES;

    let bal_wg_id = sm_balanced_wg_id(bx_u, wg as u32);
    let s_sl = if bal_wg_id < 192 {
        bal_wg_id * 5
    } else {
        960 + (bal_wg_id - 192) * 4
    };
    let e_sl = s_sl + if bal_wg_id < 192 { 5 } else { 4 };
    let s_wg = s_sl * 5;
    let e_wg = e_sl * 5;
    let len_wg = e_wg - s_wg; // 20 or 25
    let n_pairs = (len_wg + 1) >> 1; // 10 or 13

    let my_half = lane >> 4; // 0: atom0, 1: atom1
    let my_l = lane & 15; // 0..15
    let w4_base: *const u8 = (*ap_at::<u64>(args_u, A_CODES).add(l_u as usize * 3 + proj)
        as *const u8)
        .add(sub8_in_16 * 256 + (my_l as usize) * 16);
    let ws_base: *const u8 = if my_l < 2 {
        (*ap_at::<u64>(args_u, A_SCALES).add(l_u as usize * 3 + proj) as *const u8)
            .add(sub8_in_16 * 32 + (my_l as usize) * 16)
    } else {
        core::ptr::null()
    };

    macro_rules! issue_pair_pf {
        ($pslot:expr, $pfa:expr) => {{
            let my_a: u32 = ($pfa) + my_half;
            if my_a < e_wg {
                let my_t = (my_a * 13_108) >> 19;
                let my_ki = my_a - my_t * 40;
                let my_m = (my_t * 1_639) >> 16;
                let my_ox = my_t - my_m * 40;
                let my_exp = ld_shared_u32(sm_s + GU_OFF_EXP + (my_m << 2));
                let my_tile = (my_ox >> 2) * 40 + my_ki;
                let my_sub4 = my_ox & 3;
                let my_st = (($pslot) << 1) | my_half;
                let st_base = w_ring_s + my_st * GU_STAGE_WARP;
                cp_async16_s(
                    st_base + (my_l << 4),
                    w4_base.add((my_exp * 819_200 + my_tile * 2048 + my_sub4 * 512) as usize),
                );
                if my_l < 2 {
                    cp_async16_s(
                        st_base + 256 + (my_l << 4),
                        ws_base.add((my_exp * 102_400 + my_tile * 256 + my_sub4 * 64) as usize),
                    );
                }
            }
            cp_commit();
        }};
    }

    let mut pf_a = s_wg;
    let mut p_init = 0u32;
    while p_init < 4 {
        issue_pair_pf!(p_init, pf_a);
        pf_a += 2;
        p_init += 1;
    }

    let ar = lane_i >> 2;
    let ac = (lane_i & 3) * 2;
    let mut cur_a = s_wg;
    let mut cur_sl_idx = s_sl;
    let mut cur_ki = (s_sl & 7) * 5;
    let mut sub_i = 0u32;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    macro_rules! flush_slice {
        ($sl_idx:expr) => {{
            if ar == 0 {
                let sl_u: u32 = $sl_idx;
                let t_u = sl_u >> 3;
                let sl_t = sl_u & 7;
                let m_b = (t_u * 1_639) >> 16;
                let ox_u = t_u - m_b * 40;
                let out = ap_at::<f32>(args_u, A_OUTG + proj);
                let n_tile0 = (ox_u * 16 + (sub8_in_16 as u32) * 8) as usize;
                let base0 = (m_b as usize) * (16 * 640 * 8) + (sl_t as usize) * 640;
                st_v2_f32(out.add(base0 + n_tile0 + ac as usize), acc0, acc1);
            }
        }};
    }

    macro_rules! consume_atom {
        ($st_slot:expr) => {{
            let st_s = w_ring_s + ($st_slot) * GU_STAGE_WARP;
            let a_s = sm_s + GU_OFF_A + (cur_ki << 5) + ((lane & 3) << 2);
            let a0 = ld_shared_u32(a_s);
            let a2 = ld_shared_u32(a_s + 16);
            let a1 = a0;
            let a3 = a2;
            let sfa = ld_shared_u32(sm_s + GU_OFF_SFA + (cur_ki << 2));

            let b_addr = st_s + (ld_off_b(lane_i) as u32);
            let b0: u32;
            let b1: u32;
            unsafe {
                ptx_asm!(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                    out("=r") b0,
                    out("=r") b1,
                    in("r") b_addr,
                );
            }
            let sfb = ld_shared_u32(st_s + 256 + (sfb_off(lane_i) as u32));
            unsafe {
                ptx_asm!(
                    "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
                    inout("+f") acc0,
                    inout("+f") acc1,
                    inout("+f") acc2,
                    inout("+f") acc3,
                    in("r") a0,
                    in("r") a1,
                    in("r") a2,
                    in("r") a3,
                    in("r") b0,
                    in("r") b1,
                    in("r") sfa,
                    in("h") 0u16,
                    in("h") 0u16,
                    in("r") sfb,
                    in("h") 0u16,
                    in("h") 0u16,
                );
            }
            cur_ki += 1;
            sub_i += 1;
            if sub_i == 5 {
                flush_slice!(cur_sl_idx);
                acc0 = 0.0f32;
                acc1 = 0.0f32;
                acc2 = 0.0f32;
                acc3 = 0.0f32;
                sub_i = 0;
                cur_sl_idx += 1;
                if cur_ki == 40 {
                    cur_ki = 0;
                }
            }
        }};
    }

    let mut p = 0u32;
    while p < n_pairs {
        cp_wait_3();
        unsafe {
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        }

        let st0 = (p & 3) << 1;
        consume_atom!(st0);
        cur_a += 1;
        if cur_a < e_wg {
            consume_atom!(st0 | 1);
            cur_a += 1;
        }
        unsafe {
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        }
        issue_pair_pf!(p & 3, pf_a);
        pf_a += 2;
        p += 1;
    }

    cp_wait(0);
    sync_wg(cx, wg);

    if ltid < 32 {
        let mut ep_args = args_u;
        let mut ep_l = l_u;
        let mut ep_s_sl = s_sl;
        let mut ep_e_sl = cur_sl_idx;
        let mut ep_ltid = ltid;
        unsafe {
            ptx_asm!(
                "",
                inout("+l") ep_args,
                inout("+r") ep_l,
                inout("+r") ep_s_sl,
                inout("+r") ep_e_sl,
                inout("+r") ep_ltid,
                clobber("memory"),
            );
        }
        let cb_lo = ep_s_sl >> 5;
        let cb_hi = (ep_e_sl - 1) >> 5;
        let mut flags_u = 0u32;
        if ep_ltid == 0 {
            let nctr = ap_at::<u64>(ep_args, A_NCTR);
            let cnt0 = if cb_hi == cb_lo {
                (ep_e_sl - ep_s_sl) as u64
            } else {
                ((cb_hi << 5) - ep_s_sl) as u64
            };
            let slot0 = nctr.add(cb_lo as usize * CTR_KEY_WORDS + 1);
            let o0 = atom_release_u64_gu(slot0, cnt0);
            if o0 + cnt0 == 32 {
                unsafe {
                    ptx_asm!(
                        "st.global.u64 [%0], %1;",
                        in("l") slot0,
                        in("l") 0u64,
                        clobber("memory"),
                    );
                }
                flags_u |= 1;
            }
            if cb_hi != cb_lo {
                let cnt1 = (ep_e_sl - (cb_hi << 5)) as u64;
                let slot1 = nctr.add(cb_hi as usize * CTR_KEY_WORDS + 1);
                let o1 = atom_release_u64_gu(slot1, cnt1);
                if o1 + cnt1 == 32 {
                    unsafe {
                        ptx_asm!(
                            "st.global.u64 [%0], %1;",
                            in("l") slot1,
                            in("l") 0u64,
                            clobber("memory"),
                        );
                    }
                    flags_u |= 2;
                }
            }
        }
        let flags = shfl_idx_u32_32(flags_u, 0);
        if flags != 0 {
            unsafe {
                ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            }
            dec_swiglu_epilogue_dual(ep_args, ep_l, cb_lo, cb_hi, flags, ep_ltid);
        }
    }

    sm_s + GU_OFF_XSH
}

const S7_F5_KEY_ROUTER_GEN_GU: usize = 513;
const S7_F5_KEY_EXP_ARR_GU: usize = 516;
const S7_F5_KEY_EXP_GEN_GU: usize = 526;

#[inline(always)]
unsafe fn ld_cg_u32_gu(p: *const u32) -> u32 {
    let v: u32;
    unsafe {
        ptx_asm!("ld.global.cg.u32 %0, [%1];", out("=r") v, in("l") p);
    }
    v
}

#[inline(always)]
unsafe fn ld_cg_i32_gu(p: *const i32) -> i32 {
    let v: i32;
    unsafe {
        ptx_asm!("ld.global.cg.s32 %0, [%1];", out("=r") v, in("l") p);
    }
    v
}

#[inline(always)]
unsafe fn st_relaxed_gpu_u64_gu(p: *mut u64, v: u64) {
    unsafe {
        ptx_asm!(
            "st.relaxed.gpu.global.u64 [%0], %1;",
            in("l") p,
            in("l") v,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn st_release_gpu_u64_gu(p: *mut u64, v: u64) {
    unsafe {
        ptx_asm!(
            "st.release.gpu.global.u64 [%0], %1;",
            in("l") p,
            in("l") v,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn sts_v2_u64_s_gu(saddr: u32, a: u64, b: u64) {
    unsafe {
        ptx_asm!(
            "st.shared.v2.b64 [%0], {%1,%2};",
            in("r") saddr,
            in("l") a,
            in("l") b,
            clobber("memory"),
        );
    }
}

/// Dump 4 consecutive GU B-tiles (`32 lanes x 32 B = 1,024 B`, 1-bit XOR-swizzled on `ri in 4..8`)
/// from `w_ldg_v4_u64` registers into per-warp scratch `warp_b_s`.
#[inline(always)]
unsafe fn store_gu_wave4_b(warp_b_s: u32, lane: u32, cw: (u64, u64, u64, u64)) {
    let swz = (lane & 4) << 2;
    let dst_b = warp_b_s + (lane << 5);
    sts_v2_u64_s_gu(dst_b + swz, cw.0, cw.1);
    sts_v2_u64_s_gu(dst_b + (swz ^ 16), cw.2, cw.3);
    unsafe {
        ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
    }
}

/// Stage-7 `S7-F5` per-expert `moe_gu` worker (`36` CTAs = `72` WGs per expert `e in 0..10`):
/// - Waits on `KEY_ROUTER_GEN = 513` (`0` grid barrier `B8`), then stages `A[40][32 B]` +
///   `SFA[40][4 B]` (`1,440 B`, L2-coherent `cp.async.cg` / `ld.global.cg`) overlapped with
///   opening `w_ldg_v4_u64` (`LDG.256`) Waves 0 & 1 (`49.15 KB/SM` Depth=3 MLP).
/// - Paired Heavy+Light WG bijection (`32` CTAs = `5+4 = 45` atoms; `4` CTAs = `4+4 = 40` atoms,
///   `98.77%` balance), preserving exact `SPK = 8` 5-`ki` slice flush order (`0`-ULP verify parity)
///   in `9,632 B <= 10,240 B` SMEM.
/// - Reuses `dec_swiglu_epilogue_dual` verbatim on `nctr[(e*10 + cb)*16 + 1]` (target `32`), then
///   `bar.sync 0, 256` + bumps `KEY_EXP_ARR + e` (target `10`, self-resetting) -> publishes
///   `KEY_EXP_GEN + e = my_gen` so expert `e`'s `36` `moe_down` CTAs wake without grid barrier `B9`.
#[inline(always)]
unsafe fn prefetch_l2_gu(p: *const u8) {
    unsafe {
        ptx_asm!("prefetch.global.L2 [%0];", in("l") p);
    }
}

#[inline(always)]
unsafe fn prefetch_l2_evict_last_gu(p: *const u8) {
    unsafe {
        ptx_asm!("prefetch.global.L2::evict_last [%0];", in("l") p);
    }
}

#[inline(always)]
pub(crate) unsafe fn run_s7_f5_gu_expert(cx: &Ctx, l: u32, e: u32, lcta: u32, my_gen: u64) {
    const OFF_A: u32 = 0; // 40 * 32 B = 1,280 B
    const OFF_SFA: u32 = 1280; // 40 * 4 B = 160 B
    const OFF_B: u32 = 1440; // 8 warps * 1,024 B = 8,192 B (16 B aligned)
    const _: () = assert!(
        OFF_B >= OFF_SFA + 160
            && OFF_B % 16 == 0
            && 15 + (OFF_B as usize) + 8 * 1024 <= 10_240
            && 15 + (OFF_B as usize) + 8 * 1024 <= super::fused::ARENA_W_MOE_GU.1 * 4,
        "S7-F5 moe_gu SMEM exceeded 10,240 B budget"
    );

    let sm0_s = shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
    let mut sm_s = (sm0_s + 15) & !15;
    let mut args_u = cx.args;
    let mut l_u = l;
    let mut e_u = e;
    let mut lcta_u = lcta;
    let mut tid_u = cx.tid as u32;
    let mut gen_u = my_gen;
    unsafe {
        ptx_asm!(
            "",
            inout("+r") sm_s,
            inout("+l") args_u,
            inout("+r") l_u,
            inout("+r") e_u,
            inout("+r") lcta_u,
            inout("+r") tid_u,
            inout("+l") gen_u,
            clobber("memory"),
        );
    }

    // 1. Wait for Track A router winner (`topk10_from_logits_1warp` + `quant_shared` tiles 0..40).
    if tid_u == 0 {
        let nctr = ap_at::<u64>(args_u, A_NCTR);
        let rgen_p = nctr.add(S7_F5_KEY_ROUTER_GEN_GU * CTR_KEY_WORDS);
        while super::ld_relaxed_gpu_u64(rgen_p as *const u64) != gen_u {}
    }
    unsafe {
        ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
    }

    // 2. Kick off L2-coherent `A[40][32 B]` + `SFA[40][4 B]` SMEM staging (overlapped with Waves 0..1).
    let a4 = ap_at::<u8>(args_u, A_A4);
    let asc = ap_at::<u8>(args_u, A_ASC);
    if tid_u < 80 {
        let ki_s = tid_u >> 1;
        let half_s = tid_u & 1;
        cp_async16_s(
            sm_s + OFF_A + (tid_u << 4),
            a4.add((ki_s as usize) * 512 + (half_s as usize) * 16),
        );
    }
    if tid_u < 40 {
        let w = ld_cg_u32_gu(asc.add((tid_u as usize) * 64) as *const u32);
        st_shared_u32(sm_s + OFF_SFA + (tid_u << 2), w);
    }
    cp_commit();

    // 3. Stage-7E paired `35`-CTA (`70`-WG) slice ownership (`40` WGs x `5` + `30` WGs x `4` = `320`
    //    slices = `1,600` atoms for expert `e`): `lcta in 0..5` get `(5+5)=10` slices (paired with
    //    `8` `n8` in `moe_down`), `lcta in 5..35` get `(5+4)=9` slices (`9..10` `n8` in `moe_down`).
    let exp_id = ld_cg_i32_gu(ap_at::<i32>(args_u, A_SLOT).add(e_u as usize)).clamp(0, 511) as u32;
    let wg = (tid_u >> 7) as usize;
    let ltid = tid_u & 127;
    let warp = ltid >> 5; // 0,1 = Gate; 2,3 = Up
    let lane = ltid & 31;
    let sub_t = lane >> 3;
    let ri = lane & 7;
    let proj = (warp >> 1) as usize;
    let sub8_in_16 = (warp & 1) as usize;

    let wg_loc = if lcta_u < 5 {
        (lcta_u << 1) + (wg as u32)
    } else if wg == 0 {
        10 + (lcta_u - 5)
    } else {
        40 + (lcta_u - 5)
    };
    let s_sl = if wg_loc < 40 {
        wg_loc * 5
    } else {
        200 + (wg_loc - 40) * 4
    };
    let e_sl = s_sl + if wg_loc < 40 { 5 } else { 4 };
    let s_wg = s_sl * 5;
    let e_wg = e_sl * 5;

    let w4_raw = *ap_at::<u64>(args_u, A_CODES).add(l_u as usize * 3 + proj) as *const u8;
    let ws_raw = *ap_at::<u64>(args_u, A_SCALES).add(l_u as usize * 3 + proj) as *const u8;
    let w4_exp = w4_raw.add((exp_id as usize) * 819_200 + sub8_in_16 * 256 + (ri as usize) * 32);
    let ws_exp = ws_raw.add((exp_id as usize) * 102_400 + sub8_in_16 * 32 + (ri as usize) * 4);
    let w32_ok = ((w4_exp as usize) & 31) == 0;

    macro_rules! load_gu_wave4 {
        ($wave_a:expr) => {{
            let my_a: u32 = ($wave_a) + sub_t;
            if my_a < e_wg {
                let my_ox = (my_a * 13_108) >> 19; // my_a / 40, exact for 0..1600
                let my_ki = my_a - my_ox * 40;
                let my_tile = (my_ox >> 2) * 40 + my_ki;
                let my_sub4 = my_ox & 3;
                let wp = w4_exp.add((my_tile * 2048 + my_sub4 * 512) as usize);
                let l2_ef = l2_policy_evict_first_gu();
                let cw = if w32_ok {
                    w_ldg_v4_u64_l2hint_gu(wp as *const u32, l2_ef)
                } else {
                    let (q0, q1) = w_ldg_b128_l2hint_gu(wp as *const u32, l2_ef);
                    let (q2, q3) = w_ldg_b128_l2hint_gu(wp.add(16) as *const u32, l2_ef);
                    (q0, q1, q2, q3)
                };
                let sfb = ld_nc_u32_l2hint_gu(
                    ws_exp.add((my_tile * 256 + my_sub4 * 64) as usize) as *const u32,
                    l2_ef,
                );
                (cw, sfb)
            } else {
                ((0u64, 0u64, 0u64, 0u64), 0u32)
            }
        }};
    }

    macro_rules! prefetch_gu_wave4_l2 {
        ($wave_a:expr) => {{
            let my_a: u32 = ($wave_a) + sub_t;
            if my_a < e_wg && (ri & 3) == 0 {
                let my_ox = (my_a * 13_108) >> 19;
                let my_ki = my_a - my_ox * 40;
                let my_tile = (my_ox >> 2) * 40 + my_ki;
                let my_sub4 = my_ox & 3;
                prefetch_l2_gu(w4_exp.add((my_tile * 2048 + my_sub4 * 512) as usize));
                if ri == 0 {
                    prefetch_l2_gu(ws_exp.add((my_tile * 256 + my_sub4 * 64) as usize));
                }
            }
        }};
    }

    // Pre-issue Waves 0..1 (`LDG.256`) + zero-GPR L2 prefetches for Waves 2..3 (`36.86 KB/CTA` =
    // `73.7 KB/SM` flight depth, `+0` GPRs) BEFORE waiting for `A`/`SFA` SMEM staging.
    let (mut cw0, mut sfb0) = load_gu_wave4!(s_wg);
    let (mut cw1, mut sfb1) = load_gu_wave4!(s_wg + 4);
    prefetch_gu_wave4_l2!(s_wg + 8);
    prefetch_gu_wave4_l2!(s_wg + 12);
    cp_wait(0);
    unsafe {
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    }

    // 4. Depth=3 `LDG.256` + XOR-swizzled `ldmatrix.m8n8.x2` + `mma.m16n8k64` wave loop.
    let warp_b_s = sm_s + OFF_B + ((tid_u >> 5) << 10);
    let c16 = ((lane >> 3) & 1) ^ ((ri >> 2) & 1);
    let b_ld_off = (ri << 5) | (c16 << 4);
    let a_c_off = (lane & 3) << 2;
    let sfb_row = lane >> 2;
    let ar = lane >> 2;
    let ac = ((lane & 3) << 1) as usize;

    let mut cur_a = s_wg;
    let mut cur_sl_idx = s_sl;
    let mut cur_ki = (s_sl & 7) * 5;
    let mut sub_i = 0u32;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    let mut w_base = s_wg;
    while w_base < e_wg {
        store_gu_wave4_b(warp_b_s, lane, cw0);
        let (cw2, sfb2) = load_gu_wave4!(w_base + 8);
        prefetch_gu_wave4_l2!(w_base + 16);
        let mut t = 0u32;
        while t < 4 && cur_a < e_wg {
            let a_s = sm_s + OFF_A + (cur_ki << 5) + a_c_off;
            let a0 = ld_shared_u32(a_s);
            let a2 = ld_shared_u32(a_s + 16);
            let a1 = a0;
            let a3 = a2;
            let sfa = ld_shared_u32(sm_s + OFF_SFA + (cur_ki << 2));
            let b_addr = warp_b_s + (t << 8) + b_ld_off;
            let b0: u32;
            let b1: u32;
            unsafe {
                ptx_asm!(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                    out("=r") b0,
                    out("=r") b1,
                    in("r") b_addr,
                );
            }
            let sfb = shfl_idx_u32_32(sfb0, (t << 3) | sfb_row);
            unsafe {
                ptx_asm!(
                    "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
                    inout("+f") acc0,
                    inout("+f") acc1,
                    inout("+f") acc2,
                    inout("+f") acc3,
                    in("r") a0,
                    in("r") a1,
                    in("r") a2,
                    in("r") a3,
                    in("r") b0,
                    in("r") b1,
                    in("r") sfa,
                    in("h") 0u16,
                    in("h") 0u16,
                    in("r") sfb,
                    in("h") 0u16,
                    in("h") 0u16,
                );
            }
            cur_ki += 1;
            sub_i += 1;
            if sub_i == 5 {
                if ar == 0 {
                    let ox_u = cur_sl_idx >> 3;
                    let sl_t = cur_sl_idx & 7;
                    let out = ap_at::<f32>(args_u, A_OUTG + proj);
                    let n_tile0 = (ox_u * 16 + (sub8_in_16 as u32) * 8) as usize;
                    let base0 = (e_u as usize) * (16 * 640 * 8) + (sl_t as usize) * 640;
                    st_v2_f32(out.add(base0 + n_tile0 + ac), acc0, acc1);
                }
                acc0 = 0.0f32;
                acc1 = 0.0f32;
                acc2 = 0.0f32;
                acc3 = 0.0f32;
                sub_i = 0;
                cur_sl_idx += 1;
                if cur_ki == 40 {
                    cur_ki = 0;
                }
            }
            cur_a += 1;
            t += 1;
        }
        unsafe {
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        }
        cw0 = cw1;
        sfb0 = sfb1;
        cw1 = cw2;
        sfb1 = sfb2;
        w_base += 4;
    }

    unsafe {
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    }

    // 5. Dual-bucket SwiGLU + NVFP4 requant epilogue -> per-expert `KEY_EXP_GEN + e` publication.
    let mut flags_wg = 0u32;
    if ltid < 32 {
        let mut ep_args = args_u;
        let mut ep_l = l_u;
        let mut ep_e = e_u;
        let mut ep_s_sl = s_sl;
        let mut ep_e_sl = cur_sl_idx;
        let mut ep_ltid = ltid;
        unsafe {
            ptx_asm!(
                "",
                inout("+l") ep_args,
                inout("+r") ep_l,
                inout("+r") ep_e,
                inout("+r") ep_s_sl,
                inout("+r") ep_e_sl,
                inout("+r") ep_ltid,
                clobber("memory"),
            );
        }
        let cb_lo = ep_s_sl >> 5;
        let cb_hi = (ep_e_sl - 1) >> 5;
        let g_cb_lo = ep_e * 10 + cb_lo;
        let g_cb_hi = ep_e * 10 + cb_hi;
        let mut flags_u = 0u32;
        if ep_ltid == 0 {
            let nctr = ap_at::<u64>(ep_args, A_NCTR);
            let cnt0 = if cb_hi == cb_lo {
                (ep_e_sl - ep_s_sl) as u64
            } else {
                ((cb_hi << 5) - ep_s_sl) as u64
            };
            let slot0 = nctr.add(g_cb_lo as usize * CTR_KEY_WORDS + 1);
            let o0 = atom_release_u64_gu(slot0, cnt0);
            if o0 + cnt0 == 32 {
                st_relaxed_gpu_u64_gu(slot0, 0);
                flags_u |= 1;
            }
            if cb_hi != cb_lo {
                let cnt1 = (ep_e_sl - (cb_hi << 5)) as u64;
                let slot1 = nctr.add(g_cb_hi as usize * CTR_KEY_WORDS + 1);
                let o1 = atom_release_u64_gu(slot1, cnt1);
                if o1 + cnt1 == 32 {
                    st_relaxed_gpu_u64_gu(slot1, 0);
                    flags_u |= 2;
                }
            }
        }
        let flags = shfl_idx_u32_32(flags_u, 0);
        if flags != 0 {
            unsafe {
                ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            }
            dec_swiglu_epilogue_dual(ep_args, ep_l, g_cb_lo, g_cb_hi, flags, ep_ltid);
        }
        flags_wg = flags;
    }

    // Full-CTA `bar.sync 0, 256` (avoiding `bar 0` 128->256 count conflict on SM120 before
    // `fused_st_moe_gateup.rs:2088`) ensures all lanes' `d_a4d`/`d_ascd` stores from
    // `dec_swiglu_epilogue_dual` happen-before `ltid == 0` signals `KEY_EXP_ARR + e` / publishes `KEY_EXP_GEN + e`.
    unsafe {
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    }
    if ltid == 0 && flags_wg != 0 {
        let delta = ((flags_wg & 1) + ((flags_wg >> 1) & 1)) as u64;
        let nctr = ap_at::<u64>(args_u, A_NCTR);
        let arr_p = nctr.add((S7_F5_KEY_EXP_ARR_GU + e_u as usize) * CTR_KEY_WORDS);
        let old = atom_release_u64_gu(arr_p, delta);
        if old + delta == 10 {
            unsafe {
                ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            }
            st_relaxed_gpu_u64_gu(arr_p, 0);
            st_release_gpu_u64_gu(
                nctr.add((S7_F5_KEY_EXP_GEN_GU + e_u as usize) * CTR_KEY_WORDS),
                gen_u,
            );
        }
    }
}

/// Single-pass 32-lane dual-bucket SwiGLU + NVFP4 requant epilogue for fixed `SPK = 8`
/// contiguous slices: lanes `0..15` (`half = 0`) reduce `cb_lo` (`(flags & 1) != 0`) while
/// lanes `16..31` (`half = 1`) reduce `cb_hi` (`(flags & 2) != 0`) concurrently with converged
/// `0xffffffff` shuffles, summing `sp = 0..8` in exact ascending order (`0`-ULP bit-exact vs
/// `run_verify_v16_parity`).
#[inline(always)]
unsafe fn dec_swiglu_epilogue_dual(
    mut args_u: u64,
    mut l_u: u32,
    mut cb_lo: u32,
    mut cb_hi: u32,
    mut flags: u32,
    mut ltid: u32,
) {
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") l_u,
        inout("+r") cb_lo,
        inout("+r") cb_hi,
        inout("+r") flags,
        inout("+r") ltid,
        clobber("memory"),
    );
    let half = ltid >> 4;
    let q = ltid & 15;
    let active = ((flags >> half) & 1) != 0;
    let cb_cur = if half == 0 { cb_lo } else { cb_hi };
    let m_block = (cb_cur * 6_554) >> 16;
    let colblk = cb_cur - m_block * 10;

    let mut m0 = 0.0f32;
    let mut m1 = 0.0f32;
    let mut m2 = 0.0f32;
    let mut m3 = 0.0f32;
    let mut amax = 0.0f32;
    if active {
        let out_g = ap_at::<f32>(args_u, A_OUTG);
        let out_u = ap_at::<f32>(args_u, A_OUTU);
        let nn = super::arg_u64(args_u, A_N) as u32;
        let split_k = super::arg_u64(args_u, A_SPK) as u32;

        let mut gg0 = 0.0f32;
        let mut gg1 = 0.0f32;
        let mut gg2 = 0.0f32;
        let mut gg3 = 0.0f32;
        let mut uu0 = 0.0f32;
        let mut uu1 = 0.0f32;
        let mut uu2 = 0.0f32;
        let mut uu3 = 0.0f32;
        let mut off = m_block * 16 * nn * split_k + colblk * 64 + q * 4;
        let mut sp = 0u32;
        while sp < split_k {
            let (g0, g1, g2, g3) = ld_cg_v4_f32_gu(out_g.add(off as usize));
            let (u0, u1, u2, u3) = ld_cg_v4_f32_gu(out_u.add(off as usize));
            gg0 += g0;
            gg1 += g1;
            gg2 += g2;
            gg3 += g3;
            uu0 += u0;
            uu1 += u1;
            uu2 += u2;
            uu3 += u3;
            off += nn;
            sp += 1;
        }
        let wsc = ap_at::<u64>(args_u, A_WSC).add(l_u as usize * 3);
        let wsg = *wsc as *const f32;
        let wsu = *wsc.add(1) as *const f32;
        let exp = ld_cg_i32_gu(ap_at::<i32>(args_u, A_SLOT).add(m_block as usize)).clamp(0, 511)
            as usize;
        let wg_s = *wsg.add(exp);
        let wu_s = *wsu.add(exp);

        let gv0 = gg0 * wg_s;
        m0 = gv0 * sigmoid(gv0) * (uu0 * wu_s);
        let gv1 = gg1 * wg_s;
        m1 = gv1 * sigmoid(gv1) * (uu1 * wu_s);
        let gv2 = gg2 * wg_s;
        m2 = gv2 * sigmoid(gv2) * (uu2 * wu_s);
        let gv3 = gg3 * wg_s;
        m3 = gv3 * sigmoid(gv3) * (uu3 * wu_s);

        let a0 = absf(m0);
        if a0 > amax {
            amax = a0;
        }
        let a1 = absf(m1);
        if a1 > amax {
            amax = a1;
        }
        let a2 = absf(m2);
        if a2 > amax {
            amax = a2;
        }
        let a3 = absf(m3);
        if a3 > amax {
            amax = a3;
        }
    }

    let p1 = shfl_bfly_f32_32(amax, 1);
    if p1 > amax {
        amax = p1;
    }
    let p2 = shfl_bfly_f32_32(amax, 2);
    if p2 > amax {
        amax = p2;
    }
    let (pair, sb32) = if active {
        let sd = if amax == 0.0 { 0.5 } else { amax / 6.0 };
        let sb = enc_e4m3(sd);
        let sf = e4m3_to_f32(sb);
        let pair = super::fused_st_quant_shared::quant_pair4_inv_hw(m0, m1, m2, m3, sf);
        (pair, sb as u32)
    } else {
        (0u32, 0u32)
    };

    let half_base = half << 4;
    let g = (q >> 2) as usize;
    let sub = q & 3;
    let base_lane = half_base + (g as u32) * 4;
    let w0 = shfl_idx_u32_32(pair, base_lane);
    let w1 = shfl_idx_u32_32(pair, base_lane + 1);
    let w2 = shfl_idx_u32_32(pair, base_lane + 2);
    let w3 = shfl_idx_u32_32(pair, base_lane + 3);

    let s0 = shfl_idx_u32_32(sb32, half_base);
    let s1 = shfl_idx_u32_32(sb32, half_base + 4);
    let s2 = shfl_idx_u32_32(sb32, half_base + 8);
    let s3 = shfl_idx_u32_32(sb32, half_base + 12);

    if active {
        let ki_dn = (super::arg_u64(args_u, A_N) as usize) / 64;
        let tile_idx = m_block as usize * ki_dn + colblk as usize;
        if sub == 0 {
            let a4d = ap_at::<u8>(args_u, A_A4D);
            let packed64 =
                (w0 as u64) | ((w1 as u64) << 16) | ((w2 as u64) << 32) | ((w3 as u64) << 48);
            st_u64_global(a4d.add(tile_idx * 32 + g * 8) as *mut u64, packed64);
        }
        if q == 0 {
            let ascd = ap_at::<u8>(args_u, A_ASCD);
            let quad32 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
            st_u32_global(ascd.add(tile_idx * 4) as *mut u32, quad32);
        }
    }
}

#[inline(always)]
unsafe fn dec_swiglu_epilogue<const SK16K: bool>(
    mut args_u: u64,
    mut l_u: u32,
    mut m_block: u32,
    mut colblk: u32,
    mut ltid: u32,
) {
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") l_u,
        inout("+r") m_block,
        inout("+r") colblk,
        inout("+r") ltid,
        clobber("memory"),
    );
    // G5: register-only SwiGLU + quad butterfly amax + branchless q_e2m1_fast + shfl pack.
    // Zero `d_moe_m` traffic, zero SMEM scratch, zero extra WG sync, zero stack arrays.
    if ltid < 16 {
        let out_g = ap_at::<f32>(args_u, A_OUTG);
        let out_u = ap_at::<f32>(args_u, A_OUTU);
        let nn = super::arg_u64(args_u, A_N) as u32;
        let split_k = super::arg_u64(args_u, A_SPK) as u32;
        let q = ltid;
        let n_sp = if SK16K {
            let t_ox = m_block * 40 + colblk * 4 + (q >> 2);
            let wf_t = ((t_ox * 40 + 1) * 752 - 1) / 16_000;
            let wl_t = (((t_ox + 1) * 40) * 752 - 1) / 16_000;
            wl_t - wf_t + 1
        } else {
            split_k
        };

        let mut gg0 = 0.0f32;
        let mut gg1 = 0.0f32;
        let mut gg2 = 0.0f32;
        let mut gg3 = 0.0f32;
        let mut uu0 = 0.0f32;
        let mut uu1 = 0.0f32;
        let mut uu2 = 0.0f32;
        let mut uu3 = 0.0f32;
        let mut off = m_block * 16 * nn * split_k + colblk * 64 + q * 4;
        let mut sp = 0u32;
        while sp < n_sp {
            let (g0, g1, g2, g3) = super::ld_v4_f32(out_g.add(off as usize));
            let (u0, u1, u2, u3) = super::ld_v4_f32(out_u.add(off as usize));
            gg0 += g0;
            gg1 += g1;
            gg2 += g2;
            gg3 += g3;
            uu0 += u0;
            uu1 += u1;
            uu2 += u2;
            uu3 += u3;
            off += nn;
            sp += 1;
        }
        unsafe {
            ptx_asm!(
                "",
                inout("+l") args_u,
                inout("+r") l_u,
                inout("+f") gg0,
                inout("+f") gg1,
                inout("+f") gg2,
                inout("+f") gg3,
                inout("+f") uu0,
                inout("+f") uu1,
                inout("+f") uu2,
                inout("+f") uu3,
                clobber("memory"),
            );
        }
        let wsc = ap_at::<u64>(args_u, A_WSC).add(l_u as usize * 3);
        let wsg = *wsc as *const f32;
        let wsu = *wsc.add(1) as *const f32;
        let exp = ld_cg_i32_gu(ap_at::<i32>(args_u, A_SLOT).add(m_block as usize)).clamp(0, 511)
            as usize;
        let wg_s = *wsg.add(exp);
        let wu_s = *wsu.add(exp);

        let gv0 = gg0 * wg_s;
        let m0 = gv0 * sigmoid(gv0) * (uu0 * wu_s);
        let gv1 = gg1 * wg_s;
        let m1 = gv1 * sigmoid(gv1) * (uu1 * wu_s);
        let gv2 = gg2 * wg_s;
        let m2 = gv2 * sigmoid(gv2) * (uu2 * wu_s);
        let gv3 = gg3 * wg_s;
        let m3 = gv3 * sigmoid(gv3) * (uu3 * wu_s);

        let mut amax = 0.0f32;
        let a0 = absf(m0);
        if a0 > amax {
            amax = a0;
        }
        let a1 = absf(m1);
        if a1 > amax {
            amax = a1;
        }
        let a2 = absf(m2);
        if a2 > amax {
            amax = a2;
        }
        let a3 = absf(m3);
        if a3 > amax {
            amax = a3;
        }

        let p1 = shfl_bfly_f32_16(amax, 1);
        if p1 > amax {
            amax = p1;
        }
        let p2 = shfl_bfly_f32_16(amax, 2);
        if p2 > amax {
            amax = p2;
        }
        let sd = if amax == 0.0 { 0.5 } else { amax / 6.0 };
        let sb = enc_e4m3(sd);
        let sf = e4m3_to_f32(sb);
        let pair = super::fused_st_quant_shared::quant_pair4_inv_hw(m0, m1, m2, m3, sf);

        let g = (q >> 2) as usize;
        let sub = q & 3;
        let base_lane = (g * 4) as u32;
        let w0 = shfl_idx_u32_16(pair, base_lane);
        let w1 = shfl_idx_u32_16(pair, base_lane + 1);
        let w2 = shfl_idx_u32_16(pair, base_lane + 2);
        let w3 = shfl_idx_u32_16(pair, base_lane + 3);

        let sb32 = sb as u32;
        let s0 = shfl_idx_u32_16(sb32, 0);
        let s1 = shfl_idx_u32_16(sb32, 4);
        let s2 = shfl_idx_u32_16(sb32, 8);
        let s3 = shfl_idx_u32_16(sb32, 12);

        let ki_dn = (super::arg_u64(args_u, A_N) as usize) / 64;
        let tile_idx = m_block as usize * ki_dn + colblk as usize;
        if sub == 0 {
            let a4d = ap_at::<u8>(args_u, A_A4D);
            let packed64 =
                (w0 as u64) | ((w1 as u64) << 16) | ((w2 as u64) << 32) | ((w3 as u64) << 48);
            st_u64_global(a4d.add(tile_idx * 32 + g * 8) as *mut u64, packed64);
        }
        if q == 0 {
            let ascd = ap_at::<u8>(args_u, A_ASCD);
            let quad32 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
            st_u32_global(ascd.add(tile_idx * 4) as *mut u32, quad32);
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    const _: () = assert!(
        A_OUTU == A_OUTG + 1 && GRID.1 == 2 * GRID.0 && BLOCK == 128,
        "moe_gu: out-bank adjacency / projection grid / barrier width moved"
    );

    if cx.is_barrier_walk() {
        return;
    }

    {
        let k = cx.a64(A_K) as i32;
        let n = cx.a64(A_N) as i32;
        let split_k = cx.a64(A_SPK) as i32;
        if split_k <= 0
            || k < 64
            || n <= 0
            || (n as usize) > GRID.0 as usize * 64
            || cx.a64(A_CODES) == 0
            || cx.a64(A_SCALES) == 0
            || cx.a64(A_WSC) == 0
            || cx.a64(A_SLOT) == 0
            || cx.a64(A_A4) == 0
            || cx.a64(A_ASC) == 0
            || cx.a64(A_OUTG) == 0
            || cx.a64(A_OUTU) == 0
            || cx.a64(A_MOUT) == 0
            || cx.a64(A_A4D) == 0
            || cx.a64(A_ASCD) == 0
            || cx.a64(A_NCTR) == 0
        {
            unsafe {
                ptx_asm!("trap;");
            }
        }
    }

    let mut dt_u = cx.dt;
    let mut wt_u = cx.wt;
    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut l_u = l;
    unsafe {
        ptx_asm!(
            "",
            inout("+l") dt_u,
            inout("+l") wt_u,
            inout("+l") args_u,
            inout("+r") bx_u,
            inout("+r") tid_u,
            inout("+r") l_u,
            clobber("memory"),
        );
    }
    let _ = (dt_u, wt_u);

    let n0 = super::arg_u64(args_u, A_N) as i32;
    let k_raw = super::arg_u64(args_u, A_K) as u32;
    let k_iters = k_raw / 64;
    let split_k = super::arg_u64(args_u, A_SPK) as u32;
    let fast_gu = n0 == 640
        && k_raw == 2560
        && split_k == SPK as u32
        && super::fused::FUSED_CTAS == 376
        && bx_u < 376;
    let n_wgs = (super::fused::FUSED_CTAS * 2) as u32;
    let wg_u = tid_u >> 7;
    let wg_id = bx_u * 2 + wg_u;
    let gx_fb = (n0 as u32).div_ceil(64);
    let nv = gx_fb * split_k * GRID.1;

    if fast_gu {
        let x_sh_s = run_dec_fused_gu(cx, args_u, l_u, tid_u, bx_u);
        if super::fused_st_moe_shdown::COOP_COOPERATE {
            let bal_wg_id = sm_balanced_wg_id(bx_u, wg_u);
            let (sh0, shn) = super::fused_st_moe_shdown::coop_window_spk8(bal_wg_id as usize);
            if shn > 0 {
                super::fused_st_moe_shdown::coop_warp_batch_xsh(
                    cx,
                    l_u,
                    tid_u & 127,
                    x_sh_s,
                    sh0,
                    shn,
                );
            }
        }
    } else {
        let gx = gx_fb;
        let k_usize = k_raw as usize;
        let expert_w_stride = (n0 as usize) * (k_usize / 2);
        let expert_s_stride = (n0 as usize) * (k_usize / 16);
        let a4 = ap_at::<u8>(args_u, A_A4) as *const u8;
        let a_scale = ap_at::<u8>(args_u, A_ASC) as *const u8;
        let mut vb = wg_id;

        while vb < nv {
            let wg = (tid_u >> 7) as usize;
            let ltid = tid_u & 127;
            let warp = (ltid >> 5) as i32;
            let lane = (ltid & 31) as i32;
            let sm0_s = shared::cvta_generic_to_shared_u32(cx.sh_f32(wg * WG_STRIDE) as *const u8);
            let sm_s = (sm0_s + 15) & !15;
            let stage_bytes = 2880usize;
            const NS: i32 = 4;

            let ox = (vb % gx) as usize;
            let r1 = vb / gx;
            let (k_tile, oz) = split_r1(r1, split_k);
            let m_block = oz % 10;
            let proj = (oz / 10) as usize;
            let expert = ((*ap_at::<i32>(args_u, A_SLOT).add(m_block as usize)) % 512) as u32;
            let w4_p = *ap_at::<u64>(args_u, A_CODES).add(l_u as usize * 3 + proj) as *const u8;
            let ws_p = *ap_at::<u64>(args_u, A_SCALES).add(l_u as usize * 3 + proj) as *const u8;

            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            let mut acc2 = 0.0f32;
            let mut acc3 = 0.0f32;
            let mut acc4 = 0.0f32;
            let mut acc5 = 0.0f32;
            let mut acc6 = 0.0f32;
            let mut acc7 = 0.0f32;

            cp_wait(0);
            sync_wg(cx, wg);
            let mut pf = 0i32;
            while pf < NS - 1 {
                let ki0 = k_tile + (pf as u32) * split_k;
                if ki0 < k_iters {
                    let o = (pf as u32) * (stage_bytes as u32);
                    load_stage_gu_dec(
                        k_iters as usize,
                        expert_w_stride,
                        expert_s_stride,
                        w4_p,
                        ws_p,
                        a4,
                        a_scale,
                        ltid,
                        ox,
                        m_block,
                        expert,
                        sm_s + o,
                        ki0,
                    );
                }
                cp_commit();
                pf += 1;
            }

            let mut idx = 0i32;
            let mut ki = k_tile;
            while ki < k_iters {
                cp_wait((NS - 2) as u32);
                sync_wg(cx, wg);

                let nk = ki + ((NS - 1) as u32) * split_k;
                if nk < k_iters {
                    let nxt = (((idx + NS - 1) % NS) as u32) * (stage_bytes as u32);
                    load_stage_gu_dec(
                        k_iters as usize,
                        expert_w_stride,
                        expert_s_stride,
                        w4_p,
                        ws_p,
                        a4,
                        a_scale,
                        ltid,
                        ox,
                        m_block,
                        expert,
                        sm_s + nxt,
                        nk,
                    );
                }
                cp_commit();

                let cur = (idx as u32) * (stage_bytes as u32);
                let c_a_s = sm_s + cur;
                let c_b_s = c_a_s + 512;
                let c_fa_s = c_b_s + 2048;
                let c_fb_s = c_fa_s + 64;
                let a0: u32;
                let a1: u32;
                let a2: u32;
                let a3: u32;
                let a_addr = c_a_s + (ld_off_a(lane) as u32);
                unsafe {
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                        out("=r") a0,
                        out("=r") a1,
                        out("=r") a2,
                        out("=r") a3,
                        in("r") a_addr,
                    );
                }
                let sfa = ld_shared_u32(c_fa_s + (sfa_off(lane) as u32));

                {
                    let b_addr0 = c_b_s + ((warp * 2 * 256 + ld_off_b(lane)) as u32);
                    let b0: u32;
                    let b1: u32;
                    unsafe {
                        ptx_asm!(
                            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                            out("=r") b0,
                            out("=r") b1,
                            in("r") b_addr0,
                        );
                    }
                    let sfb = ld_shared_u32(c_fb_s + ((warp * 2 * 32 + sfb_off(lane)) as u32));
                    unsafe {
                        ptx_asm!(
                            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
                            inout("+f") acc0,
                            inout("+f") acc1,
                            inout("+f") acc2,
                            inout("+f") acc3,
                            in("r") a0,
                            in("r") a1,
                            in("r") a2,
                            in("r") a3,
                            in("r") b0,
                            in("r") b1,
                            in("r") sfa,
                            in("h") 0u16,
                            in("h") 0u16,
                            in("r") sfb,
                            in("h") 0u16,
                            in("h") 0u16,
                        );
                    }
                }
                {
                    let b_addr1 = c_b_s + (((warp * 2 + 1) * 256 + ld_off_b(lane)) as u32);
                    let b2: u32;
                    let b3: u32;
                    unsafe {
                        ptx_asm!(
                            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                            out("=r") b2,
                            out("=r") b3,
                            in("r") b_addr1,
                        );
                    }
                    let sfb =
                        ld_shared_u32(c_fb_s + (((warp * 2 + 1) * 32 + sfb_off(lane)) as u32));
                    unsafe {
                        ptx_asm!(
                            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
                            inout("+f") acc4,
                            inout("+f") acc5,
                            inout("+f") acc6,
                            inout("+f") acc7,
                            in("r") a0,
                            in("r") a1,
                            in("r") a2,
                            in("r") a3,
                            in("r") b2,
                            in("r") b3,
                            in("r") sfa,
                            in("h") 0u16,
                            in("h") 0u16,
                            in("r") sfb,
                            in("h") 0u16,
                            in("h") 0u16,
                        );
                    }
                }

                idx = (idx + 1) % NS;
                ki += split_k;
            }

            unsafe {
                ptx_asm!(
                    "",
                    inout("+l") args_u,
                    inout("+r") l_u,
                    inout("+r") vb,
                    inout("+r") tid_u,
                    clobber("memory"),
                );
            }
            let n = super::arg_u64(args_u, A_N) as i32;
            let split_k = super::arg_u64(args_u, A_SPK) as u32;
            let gx_e = (n as u32).div_ceil(64);
            let ox = (vb % gx_e) as usize;
            let r1 = vb / gx_e;
            let (k_tile, oz) = split_r1(r1, split_k);
            let colblk = ox;
            let cta_col = (ox * 64) as i32;
            let m_block = oz % 10;
            let proj = (oz / 10) as usize;
            let wg = (tid_u >> 7) as usize;
            let ltid = tid_u & 127;
            let warp = (ltid >> 5) as i32;
            let lane = (ltid & 31) as i32;
            let n_tile0 = cta_col + warp * 16;
            let n_tile1 = n_tile0 + 8;

            // G4: row 0 only (ar == 0) + st.global.v2.f32 (-294.91 MB/pass dead partial writes).
            let ar = lane >> 2;
            if ar == 0 {
                let out = ap_at::<f32>(args_u, A_OUTG + proj);
                let ac = (lane & 3) * 2;
                let row_idx0 = m_block as usize * 16;
                let base0 = row_idx0 * n as usize * split_k as usize + k_tile as usize * n as usize;

                if n_tile0 + ac + 1 < n {
                    st_v2_f32(out.add(base0 + (n_tile0 + ac) as usize), acc0, acc1);
                } else if n_tile0 + ac < n {
                    *out.add(base0 + (n_tile0 + ac) as usize) = acc0;
                }
                if n_tile1 + ac + 1 < n {
                    st_v2_f32(out.add(base0 + (n_tile1 + ac) as usize), acc4, acc5);
                } else if n_tile1 + ac < n {
                    *out.add(base0 + (n_tile1 + ac) as usize) = acc4;
                }
            }

            let sm0_s = shared::cvta_generic_to_shared_u32(cx.sh_f32(wg * WG_STRIDE) as *const u8);
            let flag_s = ((sm0_s + 15) & !15) + SM_BYTES as u32;
            sync_wg(cx, wg);
            if ltid == 0 {
                let nctr = ap_at::<u64>(args_u, A_NCTR);
                let o = cx.blob_add_acq_rel(
                    nctr.add(((m_block as usize) * 10 + colblk) * CTR_KEY_WORDS),
                    1,
                );
                let arrivals_bucket = (2 * split_k) as u64;
                st_shared_u32(
                    flag_s,
                    if o % arrivals_bucket == arrivals_bucket - 1 {
                        1
                    } else {
                        0
                    },
                );
            }
            sync_wg(cx, wg);
            if ld_shared_u32(flag_s) != 0 {
                dec_swiglu_epilogue::<false>(args_u, l_u, m_block, colblk as u32, ltid);
            }

            vb += n_wgs;
        }

        // Drain any remaining cp.async in this WG before co-scheduled shdown / exit.
        cp_wait(0);
        let nv_sh = if super::fused_st_moe_shdown::COOP_COOPERATE {
            super::fused_st_moe_shdown::GRID.0
        } else {
            0
        };
        if nv_sh > 0 {
            let ltid = tid_u & 127;
            if super::fused_st_moe_shdown::COOP_COOPERATE {
                let (sh0, shn) = super::fused_st_moe_shdown::coop_window(
                    wg_id as usize,
                    n_wgs as usize,
                    nv as usize,
                    nv_sh as usize,
                );
                if shn > 0 {
                    super::fused_st_moe_shdown::coop_warp_batch(cx, l_u, ltid, sh0, shn);
                }
            } else {
                let mut vb = wg_id + nv.div_ceil(n_wgs) * n_wgs;
                if vb >= nv + n_wgs {
                    vb -= n_wgs;
                }
                let nv_end = nv + nv_sh;
                while vb < nv_end {
                    super::fused_st_moe_shdown::coop_warp_batch(
                        cx,
                        l_u,
                        ltid,
                        (vb - nv) as usize,
                        1,
                    );
                    vb += n_wgs;
                }
            }
        }
    }

    // PH3-N04 producer stamp (unchanged).
    {
        const AKS_PH3_TIMER_MAGIC: u64 = 0x0000_0000_5048_3301;
        const A_AKS_PH3_ARM: usize = BASE + 40;
        const A_AKS_PH3_TIMER_LINE: usize = BASE + 42;
        if super::arg_u64(args_u, A_AKS_PH3_ARM) == AKS_PH3_TIMER_MAGIC {
            let line = super::arg_u64(args_u, A_AKS_PH3_TIMER_LINE) as *mut u8;
            if !line.is_null() && bx_u == 0 && tid_u == 0 {
                let slot = line.add(((l_u as usize) & 63) * 64);
                let t: u64;
                ptx_asm!("mov.u64 %0, %%globaltimer;", out("=l") t);
                core::ptr::write_volatile(slot.add(56) as *mut u64, t);
            }
        }
    }
}

// ===========================================================================
// PF18 / P_MOE_GU (id = 59) + M=8 Verify (`run_verify`) + Union-Major Prefill
// ===========================================================================

const PB: usize = super::fused::P_MOE_GU as usize * super::fused::ARG_STRIDE;
const Q_CODES: usize = PB + 0;
const Q_SCALES: usize = PB + 1;
const Q_WSC: usize = PB + 2;
const Q_SLOT: usize = PB + 3;
const Q_A4: usize = PB + 4;
const Q_ASC: usize = PB + 5;
const Q_A4D: usize = PB + 6;
const Q_ASCD: usize = PB + 7;
const Q_K: usize = PB + 8;
const Q_N: usize = PB + 9;
const Q_ROWS: usize = PB + 10;
/// Optional live row count for verify gating (`1..=rows`; `0` defaults to `rows`).
const Q_LIVE_ROWS: usize = PB + 13;
/// Wide-`W` (`WIDE_W_ABI_CONTRACT.md` §2.2, SID 59 `+14`):
/// bit 0 = `wide_bm64`, bit 1 = `wide_bm128`, bit 2 = `tok1x_a4`,
/// bit 3 = `grouped_a4d_transposed`, bit 4 = `tma_1d_enable`.
const Q_WIDE_FLAGS: usize = PB + 14;

/// P_MOE_ROUTER's `[B]/[C]` union index slots (`fused_st_moe_router.rs`),
/// populated on every prefill / verify layer prior to `P_MOE_GU`.
const R_BASE: usize = super::fused::P_MOE_ROUTER as usize * super::fused::ARG_STRIDE;
const R_MS: usize = R_BASE + 17;
const R_GC: usize = R_BASE + 20;
const R_GS: usize = R_BASE + 21;
const R_NG: usize = R_BASE + 22;
const R_TILE_BM: usize = R_BASE + 23;
const R_MODE_FLAGS: usize = R_BASE + 24;
const QS_BASE: usize = super::fused::P_QUANT_SHARED as usize * super::fused::ARG_STRIDE;
const QS_A4_1X: usize = QS_BASE + 8;
const QS_ASC_1X: usize = QS_BASE + 9;
/// Team 2 Window `93` `B_ROW_META_PTR` (`5952`) & `B_NUM_ROWS` (`5953`; valid ONLY while `5952 != 0`).
const B_ROW_META_PTR_WORD: usize = 93 * super::fused::ARG_STRIDE;
const B_NUM_ROWS_WORD: usize = 93 * super::fused::ARG_STRIDE + 1;
const _: () = assert!(B_ROW_META_PTR_WORD == 5952 && B_NUM_ROWS_WORD == 5953);
const WIDE_W_MAX: usize = 2048;

const NSEL: usize = 10;
const DN_KTILES: usize = 10;
const STAGE_BYTES_PRE: usize = 512 + 64 + 2048 + 256 + 2048 + 256;
const NS_PRE: usize = 3;
/// `[16][64]` Gate (`0..1024`) + `[16][64]` Up (`1024..2048`) f32 fold/scratch = `8192 B`.
const FOLD_BYTES_PRE: usize = 2048 * 4;
/// `3 * 5184 B + 15 pad + 8192 B = 23,759 B` -> `5940` words (`<= 6144 = ARENA_WIRED_MAX`).
pub const SH_F32_PRE: usize = (NS_PRE * STAGE_BYTES_PRE + 15 + FOLD_BYTES_PRE + 3) / 4;

/// `16`-col (`GX_U16 = 40`, `k_steps = k_iters / 2`) prefill stage geometry (`PRE_W = 16`):
/// `2 * (512 + 64 + 512 + 64 + 512 + 64) = 3,456 B/stage`; `4 * 3,456 + 4,096 scratch = 17,920 B <= 23,760 B`.
const STAGE_BYTES_U16: usize = 2 * (512 + 64 + 512 + 64 + 512 + 64); // 3456
const SCRATCH_OFF_U16: usize = 4 * STAGE_BYTES_U16; // 13824
const SCRATCH_BYTES_U16: usize = 1024 * 4; // 4096
const GX_U16: usize = 40;

/// `16`-col (`GX_V16 = 40`, 1-way contiguous `SPK = 8`) verify stage geometry (`VERIFY_W = 8`):
/// `512 + 64 + 512 + 64 + 512 + 64 = 1,728 B/stage`; `4 * 1,728 + 2,048 fold = 8,960 B <= 23,760 B`.
const STAGE_BYTES_V16: usize = 512 + 64 + 512 + 64 + 512 + 64; // 1728
const NS_V16: usize = 4;
const FOLD_OFF_V16: usize = NS_V16 * STAGE_BYTES_V16; // 6912
const FOLD_BYTES_V16: usize = 2 * 16 * 16 * 4; // 2048
const GX_V16: usize = 40;

const _: () = assert!(
    STAGE_BYTES_PRE == 5184
        && SH_F32_PRE == 5940
        && SH_F32_PRE <= super::fused::ARENA_WIRED_MAX
        && SH_F32_PRE <= super::fused::ARENA_W_MOE_GU.1
        && SCRATCH_OFF_U16 + SCRATCH_BYTES_U16 <= SH_F32_PRE * 4
        && FOLD_OFF_V16 + FOLD_BYTES_V16 <= SH_F32_PRE * 4
        && NSEL * DN_KTILES == 100,
    "moe_gu prefill arm: arena claim exceeds ARENA_WIRED_MAX / ARENA_W_MOE_GU, or stage constant moved"
);

/// Maps linear step `t_idx` (`0..40`) to contiguous `SPK = 8` slice K-tile order
/// `(0..5), (5..10), ..., (35..40)` (`ki = s * 5 + i`) so `run_verify_v16_parity`
/// matches `run_dec_fused_gu`'s fixed `SPK = 8` contiguous slices & ascending `s = 0..8`
/// FP32 reduction order bit-for-bit (`0`-ULP pre-quant SwiGLU & zero E2M1 flips).
#[inline(always)]
fn ki_of(t_idx: usize, _k_iters: usize) -> usize {
    t_idx
}

#[inline(always)]
unsafe fn ld_v4_scratch(p: *const f32) -> (f32, f32, f32, f32) {
    unsafe { (*p, *p.add(1), *p.add(2), *p.add(3)) }
}

#[inline(always)]
unsafe fn mma_pre_1tile(
    c_a: *const u8,
    c_b: *const u8,
    c_fa: *const u8,
    c_fb: *const u8,
    lane: i32,
    acc0: &mut f32,
    acc1: &mut f32,
    acc2: &mut f32,
    acc3: &mut f32,
) {
    let a0: u32;
    let a1: u32;
    let a2: u32;
    let a3: u32;
    let a_addr = shared::cvta_generic_to_shared_u32(c_a.add(ld_off_a(lane) as usize) as *const u8);
    unsafe {
        ptx_asm!(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
            out("=r") a0,
            out("=r") a1,
            out("=r") a2,
            out("=r") a3,
            in("r") a_addr,
        );
    }
    let sfa = core::ptr::read_unaligned(c_fa.add(sfa_off(lane) as usize) as *const u32);
    let b_addr = shared::cvta_generic_to_shared_u32(c_b.add(ld_off_b(lane) as usize) as *const u8);
    let b0: u32;
    let b1: u32;
    unsafe {
        ptx_asm!(
            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
            out("=r") b0,
            out("=r") b1,
            in("r") b_addr,
        );
    }
    let sfb = core::ptr::read_unaligned(c_fb.add(sfb_off(lane) as usize) as *const u32);
    unsafe {
        ptx_asm!(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
            inout("+f") *acc0,
            inout("+f") *acc1,
            inout("+f") *acc2,
            inout("+f") *acc3,
            in("r") a0,
            in("r") a1,
            in("r") a2,
            in("r") a3,
            in("r") b0,
            in("r") b1,
            in("r") sfa,
            in("h") 0u16,
            in("h") 0u16,
            in("r") sfb,
            in("h") 0u16,
            in("h") 0u16,
        );
    }
}

#[inline(always)]
unsafe fn count_live_cnt_gu(
    grp_slot: *const i32,
    g_idx: usize,
    cnt: usize,
    live_planes: usize,
) -> usize {
    let mut lc = 0usize;
    while lc < cnt {
        if (*grp_slot.add(g_idx * 16 + lc) as usize) >= live_planes {
            break;
        }
        lc += 1;
    }
    lc
}

#[inline(always)]
unsafe fn find_next_active_vb_gu(
    start_vb: usize,
    nv: usize,
    gx: usize,
    grp_slot: *const i32,
    live_planes: usize,
) -> usize {
    let mut v = start_vb;
    while v < nv {
        let g_idx = v / gx;
        if (*grp_slot.add(g_idx * 16) as usize) < live_planes {
            return v;
        }
        v += super::fused::FUSED_CTAS;
    }
    nv
}

#[inline(always)]
unsafe fn stage_u16_gu(
    mut args_u: u64,
    mut l_u: u32,
    is_up: bool,
    w_tid: usize,
    base: *mut u8,
    vb_p: u32,
    step_p: u32,
) {
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    let grp_cnt = ap_at::<i32>(args_u, R_GC);
    let grp_slot = ap_at::<i32>(args_u, R_GS);
    let k_iters = (super::arg_u64(args_u, Q_K) as usize) / 64;
    let slot_row_bytes = (NSEL * 4) as u64;

    let g_idx_p = (vb_p as usize) / GX_U16;
    let ox_p = (vb_p as usize) % GX_U16;
    let colblk_p = ox_p >> 2;
    let sub_p = ox_p & 3;
    let cnt_p = *grp_cnt.add(g_idx_p) as usize;
    let slot0_p = *grp_slot.add(g_idx_p * 16) as usize;
    let expert_p = (*ap_row_at::<i32>(args_u, Q_SLOT, (slot0_p / NSEL) as u32, slot_row_bytes)
        .add(slot0_p % NSEL))
        % 512;
    let ki0 = (step_p as usize) * 2;
    let ki1 = ki0 + 1;

    let d_a = base;
    let d_fa = base.add(1024);
    let d_bg = base.add(1152);
    let d_sbg = base.add(2176);
    let d_bu = base.add(2304);
    let d_sbu = base.add(3328);

    if !is_up {
        if w_tid < 64 {
            let w4g = *ap_at::<u64>(args_u, Q_CODES).add(l_u as usize * 3) as *const u8;
            let expert_w_stride = (GRID.0 as usize * 64) * (k_iters * 32);
            let w_off0 = expert_p as usize * expert_w_stride
                + (colblk_p * k_iters + ki0) * 2048
                + sub_p * 512;
            if w_tid < 32 {
                cp_async16(d_bg.add(w_tid * 16), w4g.add(w_off0 + w_tid * 16));
            } else {
                let lb = w_tid - 32;
                cp_async16(d_bg.add(512 + lb * 16), w4g.add(w_off0 + 2048 + lb * 16));
            }
        } else if w_tid < 72 {
            let sg = *ap_at::<u64>(args_u, Q_SCALES).add(l_u as usize * 3) as *const u8;
            let expert_s_stride = (GRID.0 as usize * 64) * (k_iters * 4);
            let s_off0 =
                expert_p as usize * expert_s_stride + (colblk_p * k_iters + ki0) * 256 + sub_p * 64;
            if w_tid < 68 {
                let ls = w_tid - 64;
                cp_async16(d_sbg.add(ls * 16), sg.add(s_off0 + ls * 16));
            } else {
                let ls = w_tid - 68;
                cp_async16(d_sbg.add(64 + ls * 16), sg.add(s_off0 + 256 + ls * 16));
            }
        } else if w_tid < 104 {
            let a4_row_bytes = (NSEL * k_iters * 32) as u64;
            let la = w_tid - 72;
            let row_m = la >> 1;
            let half = la & 1;
            let idx_m = if row_m < cnt_p { row_m } else { 0 };
            let ms = *grp_slot.add(g_idx_p * 16 + idx_m) as usize;
            let a_ptr = ap_row_at::<u8>(args_u, Q_A4, (ms / NSEL) as u32, a4_row_bytes);
            cp_async16(
                d_a.add(la * 16),
                a_ptr.add(((ms % NSEL) * k_iters + ki0) * 32 + half * 16),
            );
        }
    } else if w_tid < 64 {
        let w4u = *ap_at::<u64>(args_u, Q_CODES).add(l_u as usize * 3 + 1) as *const u8;
        let expert_w_stride = (GRID.0 as usize * 64) * (k_iters * 32);
        let w_off0 =
            expert_p as usize * expert_w_stride + (colblk_p * k_iters + ki0) * 2048 + sub_p * 512;
        if w_tid < 32 {
            cp_async16(d_bu.add(w_tid * 16), w4u.add(w_off0 + w_tid * 16));
        } else {
            let lb = w_tid - 32;
            cp_async16(d_bu.add(512 + lb * 16), w4u.add(w_off0 + 2048 + lb * 16));
        }
    } else if w_tid < 72 {
        let su = *ap_at::<u64>(args_u, Q_SCALES).add(l_u as usize * 3 + 1) as *const u8;
        let expert_s_stride = (GRID.0 as usize * 64) * (k_iters * 4);
        let s_off0 =
            expert_p as usize * expert_s_stride + (colblk_p * k_iters + ki0) * 256 + sub_p * 64;
        if w_tid < 68 {
            let ls = w_tid - 64;
            cp_async16(d_sbu.add(ls * 16), su.add(s_off0 + ls * 16));
        } else {
            let ls = w_tid - 68;
            cp_async16(d_sbu.add(64 + ls * 16), su.add(s_off0 + 256 + ls * 16));
        }
    } else if w_tid < 104 {
        let a4_row_bytes = (NSEL * k_iters * 32) as u64;
        let la = w_tid - 72;
        let row_m = la >> 1;
        let half = la & 1;
        let idx_m = if row_m < cnt_p { row_m } else { 0 };
        let ms = *grp_slot.add(g_idx_p * 16 + idx_m) as usize;
        let a_ptr = ap_row_at::<u8>(args_u, Q_A4, (ms / NSEL) as u32, a4_row_bytes);
        cp_async16(
            d_a.add(512 + la * 16),
            a_ptr.add(((ms % NSEL) * k_iters + ki1) * 32 + half * 16),
        );
    } else if w_tid >= 112 {
        let asc_row_bytes = (NSEL * k_iters * 4) as u64;
        let lfa = w_tid - 112;
        let idx_m = if lfa < cnt_p { lfa } else { 0 };
        let ms = *grp_slot.add(g_idx_p * 16 + idx_m) as usize;
        let asc_ptr = ap_row_at::<u8>(args_u, Q_ASC, (ms / NSEL) as u32, asc_row_bytes);
        let f0 =
            core::ptr::read_unaligned(asc_ptr.add(((ms % NSEL) * k_iters + ki0) * 4) as *const u32);
        let f1 =
            core::ptr::read_unaligned(asc_ptr.add(((ms % NSEL) * k_iters + ki1) * 4) as *const u32);
        *(d_fa as *mut u32).add(lfa) = f0;
        *(d_fa as *mut u32).add(16 + lfa) = f1;
    }
}

/// `PRE_W = 16` (`live_rows_override == 0 && raw_live == 0 && rows > VERIFY_W`) fast `GX_U16 = 40`
/// (`split_k = 2` in-CTA, cross-replay `NS = 4` ring) union-major path.
#[inline(always)]
unsafe fn run_pre_u16_fast(
    cx: &Ctx,
    args_u: u64,
    bx_u: u32,
    tid_u: u32,
    l_u: u32,
    rows_u: u32,
    live_u: u32,
) {
    let mut args_u = args_u;
    let mut bx_u = bx_u;
    let mut tid_u = tid_u;
    let mut l_u = l_u;
    let mut rows_u = rows_u;
    let mut live_u = live_u;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") rows_u,
        inout("+r") live_u,
        clobber("memory"),
    );
    let _ = (rows_u, live_u);

    let sm0 = cx.sh_f32(0) as usize;
    let sm = ((sm0 + 15) & !15) as *mut u8;
    let ng = *ap_at::<i32>(args_u, R_NG) as u32;
    let k_iters = (super::arg_u64(args_u, Q_K) as usize) / 64;

    const NS_U16: u32 = 4;
    let wid = (tid_u >> 5) as i32;
    let lane = (tid_u & 31) as i32;
    let is_up = wid >= 4;
    let k_steps = (k_iters >> 1) as u32;
    let nv_u = ng * (GX_U16 as u32);
    let k_half = (wid >> 1) & 1;
    let col8 = wid & 1;
    let w_tid = (tid_u & 127) as usize;
    let fused_ctas = super::fused::FUSED_CTAS as u32;

    let mut vb = bx_u;
    let mut step = 0u32;
    let mut pf_vb = vb;
    let mut pf_step = 0u32;
    let mut pf = 0u32;
    while pf < NS_U16 - 1 {
        if pf_vb < nv_u {
            stage_u16_gu(
                args_u,
                l_u,
                is_up,
                w_tid,
                sm.add((pf as usize) * STAGE_BYTES_U16),
                pf_vb,
                pf_step,
            );
            pf_step += 1;
            if pf_step >= k_steps {
                pf_step = 0;
                pf_vb += fused_ctas;
            }
        }
        cp_commit();
        pf += 1;
    }

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let mut idx = 0u32;

    while vb < nv_u {
        let last_step = step + 1 >= k_steps;
        cp_wait(NS_U16 - 2);
        thread::sync_threads();
        if pf_vb < nv_u {
            let nxt = (idx + NS_U16 - 1) & 3;
            stage_u16_gu(
                args_u,
                l_u,
                is_up,
                w_tid,
                sm.add((nxt as usize) * STAGE_BYTES_U16),
                pf_vb,
                pf_step,
            );
            pf_step += 1;
            if pf_step >= k_steps {
                pf_step = 0;
                pf_vb += fused_ctas;
            }
        }
        cp_commit();

        let cur = (idx as usize) * STAGE_BYTES_U16;
        let c_a = sm.add(cur + (k_half as usize) * 512);
        let c_fa = sm.add(cur + 1024 + (k_half as usize) * 64);
        let c_b_base = if is_up {
            sm.add(cur + 2304 + (k_half as usize) * 512)
        } else {
            sm.add(cur + 1152 + (k_half as usize) * 512)
        };
        let c_fb_base = if is_up {
            sm.add(cur + 3328 + (k_half as usize) * 64)
        } else {
            sm.add(cur + 2176 + (k_half as usize) * 64)
        };
        mma_pre_1tile(
            c_a,
            c_b_base.add((col8 * 256) as usize),
            c_fa,
            c_fb_base.add((col8 * 32) as usize),
            lane,
            &mut acc0,
            &mut acc1,
            &mut acc2,
            &mut acc3,
        );

        if last_step {
            let grp_cnt = ap_at::<i32>(args_u, R_GC);
            let scratch = sm.add(SCRATCH_OFF_U16) as *mut f32;
            let g_idx = (vb as usize) / GX_U16;
            let cnt = *grp_cnt.add(g_idx) as usize;
            if cnt == 0 || cnt > 16 {
                unsafe {
                    ptx_asm!("trap;");
                }
            }
            let plane_off = ((if is_up { 2 } else { 0 }) + k_half as usize) * 256;
            let ar = (lane >> 2) as usize;
            let ac = (col8 as usize) * 8 + ((lane & 3) as usize) * 2;
            if ar < cnt {
                let p0 = scratch.add(plane_off + ar * 16 + ac);
                *p0 = acc0;
                *p0.add(1) = acc1;
            }
            if ar + 8 < cnt {
                let p1 = scratch.add(plane_off + (ar + 8) * 16 + ac);
                *p1 = acc2;
                *p1.add(1) = acc3;
            }
            thread::sync_threads();
            ptx_asm!(
                "",
                inout("+l") args_u,
                inout("+r") l_u,
                inout("+r") vb,
                inout("+r") tid_u,
                clobber("memory"),
            );

            if tid_u < 64 {
                let grp_cnt = ap_at::<i32>(args_u, R_GC);
                let grp_slot = ap_at::<i32>(args_u, R_GS);
                let g_idx = (vb as usize) / GX_U16;
                let ox = (vb as usize) % GX_U16;
                let cnt = *grp_cnt.add(g_idx) as usize;
                let lane = (tid_u & 31) as i32;
                let scratch = sm.add(SCRATCH_OFF_U16) as *mut f32;
                let slot_row_bytes = (NSEL * 4) as u64;
                let a4d_row_bytes = (NSEL * DN_KTILES * 32) as u64;
                let ascd_row_bytes = (NSEL * DN_KTILES * 4) as u64;
                let m = (tid_u >> 2) as usize;
                let q = (tid_u & 3) as usize;
                let idx_m = if m < cnt { m } else { 0 };
                let ms = *grp_slot.add(g_idx * 16 + idx_m) as usize;
                let m_row = (ms / NSEL) as u32;
                let m_sel = ms % NSEL;
                let (ge0, ge1, ge2, ge3) = ld_v4_scratch(scratch.add(m * 16 + q * 4));
                let (go0, go1, go2, go3) = ld_v4_scratch(scratch.add(256 + m * 16 + q * 4));
                let (ue0, ue1, ue2, ue3) = ld_v4_scratch(scratch.add(512 + m * 16 + q * 4));
                let (uo0, uo1, uo2, uo3) = ld_v4_scratch(scratch.add(768 + m * 16 + q * 4));

                let xg0 = ge0 + go0;
                let xg1 = ge1 + go1;
                let xg2 = ge2 + go2;
                let xg3 = ge3 + go3;
                let xu0 = ue0 + uo0;
                let xu1 = ue1 + uo1;
                let xu2 = ue2 + uo2;
                let xu3 = ue3 + uo3;

                let wsc = ap_at::<u64>(args_u, Q_WSC).add(l_u as usize * 3);
                let exp =
                    *ap_row_at::<i32>(args_u, Q_SLOT, m_row, slot_row_bytes).add(m_sel) as usize;
                let wg_s = *(*wsc as *const f32).add(exp);
                let wu_s = *(*wsc.add(1) as *const f32).add(exp);

                let gv0 = xg0 * wg_s;
                let m0 = gv0 * sigmoid(gv0) * (xu0 * wu_s);
                let gv1 = xg1 * wg_s;
                let m1 = gv1 * sigmoid(gv1) * (xu1 * wu_s);
                let gv2 = xg2 * wg_s;
                let m2 = gv2 * sigmoid(gv2) * (xu2 * wu_s);
                let gv3 = xg3 * wg_s;
                let m3 = gv3 * sigmoid(gv3) * (xu3 * wu_s);

                let mut amax = 0.0f32;
                let a0 = absf(m0);
                if a0 > amax {
                    amax = a0;
                }
                let a1 = absf(m1);
                if a1 > amax {
                    amax = a1;
                }
                let a2 = absf(m2);
                if a2 > amax {
                    amax = a2;
                }
                let a3 = absf(m3);
                if a3 > amax {
                    amax = a3;
                }

                let p1 = shfl_bfly_f32_32(amax, 1);
                if p1 > amax {
                    amax = p1;
                }
                let p2 = shfl_bfly_f32_32(amax, 2);
                if p2 > amax {
                    amax = p2;
                }
                let sd = if amax == 0.0 { 0.5 } else { amax / 6.0 };
                let sb = enc_e4m3(sd);
                let sf = e4m3_to_f32(sb);
                let pair = super::fused_st_quant_shared::quant_pair4_inv_hw(m0, m1, m2, m3, sf);

                let row_lane_base = (lane & !3) as u32;
                let w0 = shfl_idx_u32_32(pair, row_lane_base);
                let w1 = shfl_idx_u32_32(pair, row_lane_base + 1);
                let w2 = shfl_idx_u32_32(pair, row_lane_base + 2);
                let w3 = shfl_idx_u32_32(pair, row_lane_base + 3);

                if m < cnt && q == 0 {
                    let a4d_ptr = ap_row_at::<u8>(args_u, Q_A4D, m_row, a4d_row_bytes);
                    let packed64 = (w0 as u64)
                        | ((w1 as u64) << 16)
                        | ((w2 as u64) << 32)
                        | ((w3 as u64) << 48);
                    st_u64_global(
                        a4d_ptr.add((m_sel * DN_KTILES + (ox >> 2)) * 32 + (ox & 3) * 8)
                            as *mut u64,
                        packed64,
                    );
                    let ascd_ptr = ap_row_at::<u8>(args_u, Q_ASCD, m_row, ascd_row_bytes);
                    *ascd_ptr.add((m_sel * DN_KTILES + (ox >> 2)) * 4 + (ox & 3)) = sb;
                }
            }

            acc0 = 0.0f32;
            acc1 = 0.0f32;
            acc2 = 0.0f32;
            acc3 = 0.0f32;
            step = 0;
            vb += fused_ctas;
        } else {
            step += 1;
        }
        idx = (idx + 1) & 3;
    }
    cp_wait(0);
    thread::sync_threads();
}

#[inline(always)]
unsafe fn load_stage_v16_gu(
    mut args_u: u64,
    mut l_u: u32,
    all_live: bool,
    total_planes: usize,
    tid: usize,
    base: *mut u8,
    vb_p: u32,
    t_idx_p: u32,
) {
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    let grp_cnt = ap_at::<i32>(args_u, R_GC);
    let grp_slot = ap_at::<i32>(args_u, R_GS);
    let k_iters = (super::arg_u64(args_u, Q_K) as usize) / 64;
    let slot_row_bytes = (NSEL * 4) as u64;

    let g_idx_p = (vb_p as usize) / GX_V16;
    let ox_p = (vb_p as usize) % GX_V16;
    let colblk_p = ox_p >> 2;
    let sub_p = ox_p & 3;
    let cnt_p = *grp_cnt.add(g_idx_p) as usize;
    let lc_p = if all_live {
        cnt_p
    } else {
        count_live_cnt_gu(grp_slot, g_idx_p, cnt_p, total_planes)
    };
    let slot0_p = *grp_slot.add(g_idx_p * 16) as usize;
    let expert_p = (*ap_row_at::<i32>(args_u, Q_SLOT, (slot0_p / NSEL) as u32, slot_row_bytes)
        .add(slot0_p % NSEL))
        % 512;
    let ki_p = ki_of(t_idx_p as usize, k_iters);

    let d_a = base;
    let d_fa = base.add(512);
    let d_bg = base.add(576);
    let d_sbg = base.add(1088);
    let d_bu = base.add(1152);
    let d_sbu = base.add(1664);

    if tid < 32 {
        let w4g = *ap_at::<u64>(args_u, Q_CODES).add(l_u as usize * 3) as *const u8;
        let expert_w_stride = (GRID.0 as usize * 64) * (k_iters * 32);
        let w_off =
            expert_p as usize * expert_w_stride + (colblk_p * k_iters + ki_p) * 2048 + sub_p * 512;
        cp_async16(d_bg.add(tid * 16), w4g.add(w_off + tid * 16));
    } else if tid < 64 {
        let w4u = *ap_at::<u64>(args_u, Q_CODES).add(l_u as usize * 3 + 1) as *const u8;
        let expert_w_stride = (GRID.0 as usize * 64) * (k_iters * 32);
        let w_off =
            expert_p as usize * expert_w_stride + (colblk_p * k_iters + ki_p) * 2048 + sub_p * 512;
        let lt = tid - 32;
        cp_async16(d_bu.add(lt * 16), w4u.add(w_off + lt * 16));
    } else if tid < 96 {
        let a4_row_bytes = (NSEL * k_iters * 32) as u64;
        let la = tid - 64;
        let row_m = la >> 1;
        let half = la & 1;
        let idx_m = if row_m < lc_p { row_m } else { 0 };
        let ms = *grp_slot.add(g_idx_p * 16 + idx_m) as usize;
        let a_ptr = ap_row_at::<u8>(args_u, Q_A4, (ms / NSEL) as u32, a4_row_bytes);
        cp_async16(
            d_a.add(la * 16),
            a_ptr.add(((ms % NSEL) * k_iters + ki_p) * 32 + half * 16),
        );
    } else if tid < 100 {
        let sg = *ap_at::<u64>(args_u, Q_SCALES).add(l_u as usize * 3) as *const u8;
        let expert_s_stride = (GRID.0 as usize * 64) * (k_iters * 4);
        let s_off =
            expert_p as usize * expert_s_stride + (colblk_p * k_iters + ki_p) * 256 + sub_p * 64;
        let ls = tid - 96;
        cp_async16(d_sbg.add(ls * 16), sg.add(s_off + ls * 16));
    } else if tid < 104 {
        let su = *ap_at::<u64>(args_u, Q_SCALES).add(l_u as usize * 3 + 1) as *const u8;
        let expert_s_stride = (GRID.0 as usize * 64) * (k_iters * 4);
        let s_off =
            expert_p as usize * expert_s_stride + (colblk_p * k_iters + ki_p) * 256 + sub_p * 64;
        let ls = tid - 100;
        cp_async16(d_sbu.add(ls * 16), su.add(s_off + ls * 16));
    } else if tid >= 128 && tid < 144 {
        let asc_row_bytes = (NSEL * k_iters * 4) as u64;
        let lfa = tid - 128;
        let idx_m = if lfa < lc_p { lfa } else { 0 };
        let ms = *grp_slot.add(g_idx_p * 16 + idx_m) as usize;
        let asc_ptr = ap_row_at::<u8>(args_u, Q_ASC, (ms / NSEL) as u32, asc_row_bytes);
        let w = core::ptr::read_unaligned(
            asc_ptr.add(((ms % NSEL) * k_iters + ki_p) * 4) as *const u32
        );
        *(d_fa as *mut u32).add(lfa) = w;
    }
}

/// Stage-7E narrow `M <= 8` (`batch_decode_round` `M = 2..8` + `verify_round` fallback)
/// `8/8`-warp 2-Way-Warp-Split-K `16`-col `moe_gu` (`k_iters == 40`, `live_u <= 8`):
/// replaces `4/8`-warp `3 KB/CTA` `cp.async` + `42` CTA bars/vb in `run_verify_v16_parity` with
/// Depth=3 `LDG.256` (`w_ldg_v4_u64`) + zero-GPR L2 prefetch (`73.7 KB/SM`, `12.3x` deeper),
/// `0` CTA bars inside `ki = 0..40` (`-14x` CTA bars), `OFF_MS` warp-cached `grp_slot`, and
/// exact `0`-ULP `((((fold_lo + s4) + s5) + s6) + s7)` order (`20,783 B <= 24,576 B` SMEM).
/// Native Blackwell TC twin of `run_verify_v16_fast8` (default ON when
/// `P_GU_FLAGS & P_GU_FLAG_VERIFY_SIMT_0ULP == 0`, multi-row verify/batch ONLY):
/// - Drops `SPK=8` slice resets & 5-slot `OFF_FOLD` writebacks; accumulates continuously across
///   `k_half in {0 (ki=0..20), 1 (ki=20..40)}` directly in `mma.m16n8k64`.
/// - Uses Bank 1 (`cx.sh_ext_u8(0)`, `16,384 B` ping-pong) for full 4-tile `store_gu_wave4_b`
///   (`32/32` lanes active, halving `bar.warp.sync`s from `10 -> 5`), `2`-slot `OFF_FOLD_TC`
///   (`2,048 B`), and division-free `q_e2m1_scaled` 8-warp parallel epilogue.
#[inline(always)]
unsafe fn run_verify_v16_fast8_tc(
    cx: &Ctx,
    args_u: u64,
    bx_u: u32,
    tid_u: u32,
    l_u: u32,
    rows_u: u32,
    live_u: u32,
    sm_s: u32,
) {
    const OFF_MS: u32 = 0; // 8 * 4 B = 32 B
    const OFF_A: u32 = 32; // 40 * 8 * 32 B = 10,240 B
    const OFF_SFA: u32 = 10_272; // 40 * 8 * 4 B = 1,280 B
    const OFF_FOLD_TC: u32 = 11_552; // 2 k_half * 2 proj * 8 m * 16 col * 4 B = 2,048 B
    const _: () = assert!(
        OFF_A == 32
            && OFF_SFA == 10_272
            && OFF_FOLD_TC == 11_552
            && OFF_FOLD_TC % 16 == 0
            && 15 + (OFF_FOLD_TC as usize) + 2_048 <= 24_576
            && 2 * 8 * 1_024 <= 24_576,
        "Verify TC fast8 moe_gu SMEM exceeded 24,576 B per-bank budget"
    );

    let ext_s = shared::cvta_generic_to_shared_u32(cx.sh_ext_u8(0) as *const u8);
    let ng = *ap_at::<i32>(args_u, R_NG) as u32;
    let nv_u = ng * (GX_V16 as u32);
    let fused_ctas = super::fused::FUSED_CTAS as u32;
    let all_live = live_u == rows_u;
    let total_planes = (live_u as usize) * NSEL;

    let wid = tid_u >> 5;
    let lane = tid_u & 31;
    let k_half = wid >> 2;
    let k0 = k_half * 20;
    let k_end = k0 + 20;
    let proj = (wid >> 1) & 1;
    let sub8 = wid & 1;
    let sub_t = lane >> 3;
    let ri = lane & 7;
    let warp_b_s0 = ext_s + (wid << 10);
    let warp_b_s1 = ext_s + 8_192 + (wid << 10);
    let c16 = ((lane >> 3) & 1) ^ ((ri >> 2) & 1);
    let b_ld_off = (ri << 5) | (c16 << 4);
    let a_ld_off = ((lane & 7) << 5) | ((lane >> 4) << 4);
    let sfa_off_u = (lane >> 2) << 2;
    let sfb_row = lane >> 2;
    let ar = lane >> 2;
    let ac = (lane & 3) << 1;

    let mut vb = if all_live {
        bx_u
    } else {
        find_next_active_vb_gu(
            bx_u as usize,
            nv_u as usize,
            GX_V16,
            ap_at::<i32>(args_u, R_GS),
            total_planes,
        ) as u32
    };

    while vb < nv_u {
        let g_idx = (vb * 13_108) >> 19; // vb / 40, exact for 0..3200
        let ox = vb - g_idx * 40;
        let colblk = ox >> 2;
        let sub4 = ox & 3;

        let grp_cnt = ap_at::<i32>(args_u, R_GC);
        let grp_slot = ap_at::<i32>(args_u, R_GS);
        let cnt = *grp_cnt.add(g_idx as usize) as u32;
        let lc = if all_live {
            cnt
        } else {
            count_live_cnt_gu(grp_slot, g_idx as usize, cnt as usize, total_planes) as u32
        };
        if lc == 0 || lc > 8 {
            unsafe {
                ptx_asm!("trap;");
            }
        }

        let ms_lane = if lane < lc {
            *grp_slot.add((g_idx as usize) * 16 + lane as usize) as u32
        } else {
            0u32
        };
        let tok_lane = (ms_lane * 6_554) >> 16;
        let sel_lane = ms_lane - tok_lane * 10;
        if tid_u < lc {
            st_shared_u32(sm_s + OFF_MS + (tid_u << 2), ms_lane);
        }
        let ms0 = shfl_idx_u32_32(ms_lane, 0);
        let tok0 = (ms0 * 6_554) >> 16;
        let sel0 = (ms0 - tok0 * 10) as usize;
        let exp_id =
            (*ap_row_at::<i32>(args_u, Q_SLOT, tok0, (NSEL * 4) as u64).add(sel0) as u32) & 511;

        let n_a = lc * 80;
        let mut ia_base = tid_u & !31;
        while ia_base < n_a {
            let ia = ia_base + lane;
            let active = ia < n_a;
            let m = if active { (ia * 820) >> 16 } else { 0 };
            let tok_m = shfl_idx_u32_32(tok_lane, m);
            let sel_m = shfl_idx_u32_32(sel_lane, m) as usize;
            if active {
                let rem = ia - m * 80;
                let ki_s = rem >> 1;
                let half_s = rem & 1;
                let a_ptr = ap_row_at::<u8>(args_u, Q_A4, tok_m, (NSEL * 40 * 32) as u64);
                cp_async16_s(
                    sm_s + OFF_A + (ki_s << 8) + (m << 5) + (half_s << 4),
                    a_ptr.add((sel_m * 40 + ki_s as usize) * 32 + (half_s as usize) * 16),
                );
            }
            ia_base += 256;
        }
        let n_sf = lc * 40;
        let mut isf_base = tid_u & !31;
        while isf_base < n_sf {
            let isf = isf_base + lane;
            let active = isf < n_sf;
            let m = if active { (isf * 1_639) >> 16 } else { 0 };
            let tok_m = shfl_idx_u32_32(tok_lane, m);
            let sel_m = shfl_idx_u32_32(sel_lane, m) as usize;
            if active {
                let ki_s = isf - m * 40;
                let asc_ptr = ap_row_at::<u8>(args_u, Q_ASC, tok_m, (NSEL * 40 * 4) as u64);
                let w = core::ptr::read_unaligned(
                    asc_ptr.add((sel_m * 40 + ki_s as usize) * 4) as *const u32,
                );
                st_shared_u32(sm_s + OFF_SFA + (ki_s << 5) + (m << 2), w);
            }
            isf_base += 256;
        }
        cp_commit();

        let w4_raw = *ap_at::<u64>(args_u, Q_CODES).add(l_u as usize * 3 + proj as usize) as *const u8;
        let ws_raw = *ap_at::<u64>(args_u, Q_SCALES).add(l_u as usize * 3 + proj as usize) as *const u8;
        let w4_tile = w4_raw.add(
            (exp_id as usize) * 819_200
                + (colblk as usize) * (40 * 2048)
                + (sub4 as usize) * 512
                + (sub8 as usize) * 256
                + (ri as usize) * 32,
        );
        let ws_tile = ws_raw.add(
            (exp_id as usize) * 102_400
                + (colblk as usize) * (40 * 256)
                + (sub4 as usize) * 64
                + (sub8 as usize) * 32
                + (ri as usize) * 4,
        );
        let w32_ok = ((w4_tile as usize) & 31) == 0;

        macro_rules! load_bdgu_tc_wave4 {
            ($wave_ki:expr) => {{
                let my_ki: u32 = ($wave_ki) + sub_t;
                if my_ki < k_end {
                    let wp = w4_tile.add((my_ki as usize) << 11);
                    let l2_pol = if lc >= 2 {
                        l2_policy_evict_last_gu()
                    } else {
                        l2_policy_evict_first_gu()
                    };
                    let cw = if w32_ok {
                        w_ldg_v4_u64_l2hint_gu(wp as *const u32, l2_pol)
                    } else {
                        let (q0, q1) = w_ldg_b128_l2hint_gu(wp as *const u32, l2_pol);
                        let (q2, q3) = w_ldg_b128_l2hint_gu(wp.add(16) as *const u32, l2_pol);
                        (q0, q1, q2, q3)
                    };
                    let sfb = ld_nc_u32_l2hint_gu(
                        ws_tile.add((my_ki as usize) << 8) as *const u32,
                        l2_pol,
                    );
                    (cw, sfb)
                } else {
                    ((0u64, 0u64, 0u64, 0u64), 0u32)
                }
            }};
        }
        macro_rules! prefetch_bdgu_tc_wave4_l2 {
            ($wave_ki:expr) => {{
                let my_ki: u32 = ($wave_ki) + sub_t;
                if my_ki < k_end && (ri & 3) == 0 {
                    let pw = w4_tile.add((my_ki as usize) << 11);
                    if lc >= 2 {
                        prefetch_l2_evict_last_gu(pw);
                        if ri == 0 {
                            prefetch_l2_evict_last_gu(ws_tile.add((my_ki as usize) << 8));
                        }
                    } else {
                        prefetch_l2_gu(pw);
                        if ri == 0 {
                            prefetch_l2_gu(ws_tile.add((my_ki as usize) << 8));
                        }
                    }
                }
            }};
        }

        let (mut cw0, mut sfb0) = load_bdgu_tc_wave4!(k0);
        let (mut cw1, mut sfb1) = load_bdgu_tc_wave4!(k0 + 4);
        prefetch_bdgu_tc_wave4_l2!(k0 + 8);
        prefetch_bdgu_tc_wave4_l2!(k0 + 12);
        prefetch_bdgu_tc_wave4_l2!(k0 + 16);
        cp_wait(0);
        unsafe {
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }

        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;

        macro_rules! eval_bdgu_tc_wave4 {
            ($wave_ki:expr, $wb_s:expr, $sfb_raw:expr) => {{
                let mut t = 0u32;
                while t < 4 {
                    let cur_ki = ($wave_ki) + t;
                    let a_addr = sm_s + OFF_A + (cur_ki << 8) + a_ld_off;
                    let (a0, a1, a2, a3): (u32, u32, u32, u32);
                    unsafe {
                        ptx_asm!(
                            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                            out("=r") a0, out("=r") a1, out("=r") a2, out("=r") a3,
                            in("r") a_addr,
                        );
                    }
                    let sfa = ld_shared_u32(sm_s + OFF_SFA + (cur_ki << 5) + sfa_off_u);
                    let b_addr = ($wb_s) + (t << 8) + b_ld_off;
                    let (b0, b1): (u32, u32);
                    unsafe {
                        ptx_asm!(
                            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                            out("=r") b0, out("=r") b1, in("r") b_addr,
                        );
                    }
                    let sfb = shfl_idx_u32_32($sfb_raw, (t << 3) | sfb_row);
                    unsafe {
                        ptx_asm!(
                            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
                            inout("+f") acc0, inout("+f") acc1, inout("+f") acc2, inout("+f") acc3,
                            in("r") a0, in("r") a1, in("r") a2, in("r") a3,
                            in("r") b0, in("r") b1,
                            in("r") sfa, in("h") 0u16, in("h") 0u16,
                            in("r") sfb, in("h") 0u16, in("h") 0u16,
                        );
                    }
                    t += 1;
                }
            }};
        }

        // Wave 0..4 continuous TC accumulation (`5` `bar.warp.sync`, `0` SPK=8 resets).
        store_gu_wave4_b(warp_b_s0, lane, cw0);
        let (cw_n2, sfb_n2) = load_bdgu_tc_wave4!(k0 + 8);
        eval_bdgu_tc_wave4!(k0, warp_b_s0, sfb0);
        cw0 = cw1;
        sfb0 = sfb1;
        cw1 = cw_n2;
        sfb1 = sfb_n2;

        store_gu_wave4_b(warp_b_s1, lane, cw0);
        let (cw_n3, sfb_n3) = load_bdgu_tc_wave4!(k0 + 12);
        eval_bdgu_tc_wave4!(k0 + 4, warp_b_s1, sfb0);
        cw0 = cw1;
        sfb0 = sfb1;
        cw1 = cw_n3;
        sfb1 = sfb_n3;

        store_gu_wave4_b(warp_b_s0, lane, cw0);
        let (cw_n4, sfb_n4) = load_bdgu_tc_wave4!(k0 + 16);
        eval_bdgu_tc_wave4!(k0 + 8, warp_b_s0, sfb0);
        cw0 = cw1;
        sfb0 = sfb1;
        cw1 = cw_n4;
        sfb1 = sfb_n4;

        store_gu_wave4_b(warp_b_s1, lane, cw0);
        eval_bdgu_tc_wave4!(k0 + 12, warp_b_s1, sfb0);
        cw0 = cw1;
        sfb0 = sfb1;

        store_gu_wave4_b(warp_b_s0, lane, cw0);
        eval_bdgu_tc_wave4!(k0 + 16, warp_b_s0, sfb0);

        if ar < lc {
            let f_off = sm_s
                + OFF_FOLD_TC
                + (((((k_half << 1) | proj) << 7) + (ar << 4) + (sub8 << 3) + ac) << 2);
            st_shared_f32_gu(f_off, acc0);
            st_shared_f32_gu(f_off + 4, acc1);
        }
        unsafe {
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }

        let mut ep_args = args_u;
        let mut ep_l = l_u;
        let mut ep_ox = ox;
        let mut ep_lc = lc;
        let mut ep_exp = exp_id;
        let mut ep_sm = sm_s;
        let mut ep_tid = tid_u;
        unsafe {
            ptx_asm!(
                "",
                inout("+l") ep_args,
                inout("+r") ep_l,
                inout("+r") ep_ox,
                inout("+r") ep_lc,
                inout("+r") ep_exp,
                inout("+r") ep_sm,
                inout("+r") ep_tid,
                clobber("memory"),
            );
        }
        let m = ep_tid >> 5;
        let col = ep_tid & 31;
        if m < ep_lc {
            let ms = ld_shared_u32(ep_sm + OFF_MS + (m << 2));
            let m_row = (ms * 6_554) >> 16;
            let m_sel = (ms - m_row * 10) as usize;
            let bg = ep_sm + OFF_FOLD_TC + (((m << 4) + (col & 15)) << 2);
            let bu = bg + 512;
            let xg = ld_shared_f32_gu(bg) + ld_shared_f32_gu(bg + 1_024);
            let xu = ld_shared_f32_gu(bu) + ld_shared_f32_gu(bu + 1_024);

            let wsc = ap_at::<u64>(ep_args, Q_WSC).add(ep_l as usize * 3);
            let wg_s = *(*wsc as *const f32).add(ep_exp as usize);
            let wu_s = *(*wsc.add(1) as *const f32).add(ep_exp as usize);

            let gv = xg * wg_s;
            let mv = gv * sigmoid(gv) * (xu * wu_s);
            let a = absf(mv);
            let mut amax = if a > 0.0f32 { a } else { 0.0f32 };
            let p1 = shfl_bfly_f32_32(amax, 1);
            if p1 > amax { amax = p1; }
            let p2 = shfl_bfly_f32_32(amax, 2);
            if p2 > amax { amax = p2; }
            let p4 = shfl_bfly_f32_32(amax, 4);
            if p4 > amax { amax = p4; }
            let p8 = shfl_bfly_f32_32(amax, 8);
            if p8 > amax { amax = p8; }
            let sd = if amax == 0.0 { 0.5 } else { amax / 6.0 };
            let sb = enc_e4m3(sd);
            let sf = e4m3_to_f32(sb);
            let nib = super::fused_st_quant_shared::quant_nib_inv_hw(mv, sf);

            let nib_hi = shfl_idx_u32_32(nib, col ^ 1);
            let byte = (nib & 0xFu32) | ((nib_hi & 0xFu32) << 4);
            let byte_hi = shfl_idx_u32_32(byte, col ^ 2);
            let pair = byte | (byte_hi << 8);
            let pair_hi = shfl_idx_u32_32(pair, col ^ 4);
            let word32 = pair | (pair_hi << 16);
            let hi32 = shfl_idx_u32_32(word32, 8);

            if col == 0 {
                let a4d_ptr = ap_row_at::<u8>(ep_args, Q_A4D, m_row, (NSEL * DN_KTILES * 32) as u64);
                let packed64 = (word32 as u64) | ((hi32 as u64) << 32);
                st_u64_global(
                    a4d_ptr.add((m_sel * 40 + ep_ox as usize) * 8) as *mut u64,
                    packed64,
                );
                let ascd_ptr =
                    ap_row_at::<u8>(ep_args, Q_ASCD, m_row, (NSEL * DN_KTILES * 4) as u64);
                *ascd_ptr.add(m_sel * 40 + ep_ox as usize) = sb;
            }
        }
        unsafe {
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }

        vb = if all_live {
            vb + fused_ctas
        } else {
            find_next_active_vb_gu(
                (vb + fused_ctas) as usize,
                nv_u as usize,
                GX_V16,
                ap_at::<i32>(args_u, R_GS),
                total_planes,
            ) as u32
        };
    }
}

#[inline(always)]
unsafe fn run_verify_v16_fast8(
    cx: &Ctx,
    mut args_u: u64,
    mut bx_u: u32,
    mut tid_u: u32,
    mut l_u: u32,
    mut rows_u: u32,
    mut live_u: u32,
) {
    const OFF_MS: u32 = 0; // 8 * 4 B = 32 B
    const OFF_A: u32 = 32; // 40 * 8 * 32 B = 10,240 B
    const OFF_SFA: u32 = 10_272; // 40 * 8 * 4 B = 1,280 B
    const OFF_B: u32 = 11_552; // 8 warps * 512 B = 4,096 B
    const OFF_FOLD: u32 = 15_648; // 5 slots * 2 proj * 8 m * 16 col * 4 B = 5,120 B
    const _: () = assert!(
        OFF_A == 32
            && OFF_SFA == 10_272
            && OFF_B == 11_552
            && OFF_B % 16 == 0
            && OFF_FOLD == 15_648
            && OFF_FOLD % 16 == 0
            && 15 + (OFF_FOLD as usize) + 5_120 <= 24_576
            && 15 + (OFF_FOLD as usize) + 5_120 <= super::fused::ARENA_W_MOE_GU.1 * 4,
        "S7E batch_decode fast8 moe_gu SMEM exceeded 24,576 B budget"
    );

    let sm0_s = shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
    let mut sm_s = (sm0_s + 15) & !15;
    ptx_asm!(
        "",
        inout("+r") sm_s,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") rows_u,
        inout("+r") live_u,
        clobber("memory"),
    );

    let simt_0ulp = (super::arg_u64(args_u, super::fused_st_moe_gateup::P_GU_FLAGS)
        & super::fused_st_moe_gateup::P_GU_FLAG_VERIFY_SIMT_0ULP)
        != 0;
    if !simt_0ulp {
        run_verify_v16_fast8_tc(cx, args_u, bx_u, tid_u, l_u, rows_u, live_u, sm_s);
        return;
    }

    let ng = *ap_at::<i32>(args_u, R_NG) as u32;
    let nv_u = ng * (GX_V16 as u32);
    let fused_ctas = super::fused::FUSED_CTAS as u32;
    let all_live = live_u == rows_u;
    let total_planes = (live_u as usize) * NSEL;

    let wid = tid_u >> 5;
    let lane = tid_u & 31;
    let k_half = wid >> 2;
    let k0 = k_half * 20;
    let k_end = k0 + 20;
    let proj = (wid >> 1) & 1;
    let sub8 = wid & 1;
    let sub_t = lane >> 3;
    let ri = lane & 7;
    let warp_b_s = sm_s + OFF_B + (wid << 9);
    let c16 = ((lane >> 3) & 1) ^ ((ri >> 2) & 1);
    let b_ld_off = (ri << 5) | (c16 << 4);
    let a_ld_off = ((lane & 7) << 5) | ((lane >> 4) << 4);
    let sfa_off_u = (lane >> 2) << 2;
    let sfb_row = lane >> 2;
    let ar = lane >> 2;
    let ac = (lane & 3) << 1;

    let mut vb = if all_live {
        bx_u
    } else {
        find_next_active_vb_gu(
            bx_u as usize,
            nv_u as usize,
            GX_V16,
            ap_at::<i32>(args_u, R_GS),
            total_planes,
        ) as u32
    };

    while vb < nv_u {
        let g_idx = (vb * 13_108) >> 19; // vb / 40, exact for 0..3200
        let ox = vb - g_idx * 40;
        let colblk = ox >> 2;
        let sub4 = ox & 3;

        let grp_cnt = ap_at::<i32>(args_u, R_GC);
        let grp_slot = ap_at::<i32>(args_u, R_GS);
        let cnt = *grp_cnt.add(g_idx as usize) as u32;
        let lc = if all_live {
            cnt
        } else {
            count_live_cnt_gu(grp_slot, g_idx as usize, cnt as usize, total_planes) as u32
        };
        if lc == 0 || lc > 8 {
            unsafe {
                ptx_asm!("trap;");
            }
        }

        let ms_lane = if lane < lc {
            *grp_slot.add((g_idx as usize) * 16 + lane as usize) as u32
        } else {
            0u32
        };
        let tok_lane = (ms_lane * 6_554) >> 16;
        let sel_lane = ms_lane - tok_lane * 10;
        if tid_u < lc {
            st_shared_u32(sm_s + OFF_MS + (tid_u << 2), ms_lane);
        }
        let ms0 = shfl_idx_u32_32(ms_lane, 0);
        let tok0 = (ms0 * 6_554) >> 16;
        let sel0 = (ms0 - tok0 * 10) as usize;
        let exp_id =
            (*ap_row_at::<i32>(args_u, Q_SLOT, tok0, (NSEL * 4) as u64).add(sel0) as u32) & 511;

        let n_a = lc * 80;
        let mut ia_base = tid_u & !31;
        while ia_base < n_a {
            let ia = ia_base + lane;
            let active = ia < n_a;
            let m = if active { (ia * 820) >> 16 } else { 0 };
            let tok_m = shfl_idx_u32_32(tok_lane, m);
            let sel_m = shfl_idx_u32_32(sel_lane, m) as usize;
            if active {
                let rem = ia - m * 80;
                let ki_s = rem >> 1;
                let half_s = rem & 1;
                let a_ptr = ap_row_at::<u8>(args_u, Q_A4, tok_m, (NSEL * 40 * 32) as u64);
                cp_async16_s(
                    sm_s + OFF_A + (ki_s << 8) + (m << 5) + (half_s << 4),
                    a_ptr.add((sel_m * 40 + ki_s as usize) * 32 + (half_s as usize) * 16),
                );
            }
            ia_base += 256;
        }
        let n_sf = lc * 40;
        let mut isf_base = tid_u & !31;
        while isf_base < n_sf {
            let isf = isf_base + lane;
            let active = isf < n_sf;
            let m = if active { (isf * 1_639) >> 16 } else { 0 };
            let tok_m = shfl_idx_u32_32(tok_lane, m);
            let sel_m = shfl_idx_u32_32(sel_lane, m) as usize;
            if active {
                let ki_s = isf - m * 40;
                let asc_ptr = ap_row_at::<u8>(args_u, Q_ASC, tok_m, (NSEL * 40 * 4) as u64);
                let w = core::ptr::read_unaligned(
                    asc_ptr.add((sel_m * 40 + ki_s as usize) * 4) as *const u32,
                );
                st_shared_u32(sm_s + OFF_SFA + (ki_s << 5) + (m << 2), w);
            }
            isf_base += 256;
        }
        cp_commit();

        let w4_raw = *ap_at::<u64>(args_u, Q_CODES).add(l_u as usize * 3 + proj as usize) as *const u8;
        let ws_raw = *ap_at::<u64>(args_u, Q_SCALES).add(l_u as usize * 3 + proj as usize) as *const u8;
        let w4_tile = w4_raw.add(
            (exp_id as usize) * 819_200
                + (colblk as usize) * (40 * 2048)
                + (sub4 as usize) * 512
                + (sub8 as usize) * 256
                + (ri as usize) * 32,
        );
        let ws_tile = ws_raw.add(
            (exp_id as usize) * 102_400
                + (colblk as usize) * (40 * 256)
                + (sub4 as usize) * 64
                + (sub8 as usize) * 32
                + (ri as usize) * 4,
        );
        let w32_ok = ((w4_tile as usize) & 31) == 0;

        macro_rules! load_bdgu_wave4 {
            ($wave_ki:expr) => {{
                let my_ki: u32 = ($wave_ki) + sub_t;
                if my_ki < k_end {
                    let wp = w4_tile.add((my_ki as usize) << 11);
                    let l2_pol = if lc >= 2 {
                        l2_policy_evict_last_gu()
                    } else {
                        l2_policy_evict_first_gu()
                    };
                    let cw = if w32_ok {
                        w_ldg_v4_u64_l2hint_gu(wp as *const u32, l2_pol)
                    } else {
                        let (q0, q1) = w_ldg_b128_l2hint_gu(wp as *const u32, l2_pol);
                        let (q2, q3) = w_ldg_b128_l2hint_gu(wp.add(16) as *const u32, l2_pol);
                        (q0, q1, q2, q3)
                    };
                    let sfb = ld_nc_u32_l2hint_gu(
                        ws_tile.add((my_ki as usize) << 8) as *const u32,
                        l2_pol,
                    );
                    (cw, sfb)
                } else {
                    ((0u64, 0u64, 0u64, 0u64), 0u32)
                }
            }};
        }
        macro_rules! prefetch_bdgu_wave4_l2 {
            ($wave_ki:expr) => {{
                let my_ki: u32 = ($wave_ki) + sub_t;
                if my_ki < k_end && (ri & 3) == 0 {
                    let pw = w4_tile.add((my_ki as usize) << 11);
                    if lc >= 2 {
                        prefetch_l2_evict_last_gu(pw);
                        if ri == 0 {
                            prefetch_l2_evict_last_gu(ws_tile.add((my_ki as usize) << 8));
                        }
                    } else {
                        prefetch_l2_gu(pw);
                        if ri == 0 {
                            prefetch_l2_gu(ws_tile.add((my_ki as usize) << 8));
                        }
                    }
                }
            }};
        }

        let (mut cw0, mut sfb0) = load_bdgu_wave4!(k0);
        let (mut cw1, mut sfb1) = load_bdgu_wave4!(k0 + 4);
        prefetch_bdgu_wave4_l2!(k0 + 8);
        prefetch_bdgu_wave4_l2!(k0 + 12);
        cp_wait(0);
        unsafe {
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }

        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let mut fold0 = 0.0f32;
        let mut fold1 = 0.0f32;
        let mut sub_i = 0u32;
        let mut slice_i = 0u32;
        let mut wave_off = 0u32;

        macro_rules! eval_bdgu_half {
            ($cur_ki:expr, $b_slot:expr, $sfb_lane_t:expr) => {{
                let a_addr = sm_s + OFF_A + (($cur_ki) << 8) + a_ld_off;
                let a0: u32;
                let a1: u32;
                let a2: u32;
                let a3: u32;
                unsafe {
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                        out("=r") a0,
                        out("=r") a1,
                        out("=r") a2,
                        out("=r") a3,
                        in("r") a_addr,
                    );
                }
                let sfa = ld_shared_u32(sm_s + OFF_SFA + (($cur_ki) << 5) + sfa_off_u);
                let b_addr = warp_b_s + (($b_slot) << 8) + b_ld_off;
                let b0: u32;
                let b1: u32;
                unsafe {
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                        out("=r") b0,
                        out("=r") b1,
                        in("r") b_addr,
                    );
                }
                let sfb = shfl_idx_u32_32(sfb0, (($sfb_lane_t) << 3) | sfb_row);
                unsafe {
                    ptx_asm!(
                        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
                        inout("+f") acc0,
                        inout("+f") acc1,
                        inout("+f") acc2,
                        inout("+f") acc3,
                        in("r") a0,
                        in("r") a1,
                        in("r") a2,
                        in("r") a3,
                        in("r") b0,
                        in("r") b1,
                        in("r") sfa,
                        in("h") 0u16,
                        in("h") 0u16,
                        in("r") sfb,
                        in("h") 0u16,
                        in("h") 0u16,
                    );
                }
                sub_i += 1;
                if sub_i == 5 {
                    if k_half == 0 {
                        fold0 += acc0;
                        fold1 += acc1;
                    } else if ar < lc {
                        let f_off = sm_s
                            + OFF_FOLD
                            + ((((((1 + slice_i) << 1) | proj) << 7)
                                + (ar << 4)
                                + (sub8 << 3)
                                + ac)
                                << 2);
                        st_shared_f32_gu(f_off, acc0);
                        st_shared_f32_gu(f_off + 4, acc1);
                    }
                    acc0 = 0.0f32;
                    acc1 = 0.0f32;
                    acc2 = 0.0f32;
                    acc3 = 0.0f32;
                    sub_i = 0;
                    slice_i += 1;
                }
            }};
        }

        while wave_off < 20 {
            prefetch_bdgu_wave4_l2!(k0 + wave_off + 16);
            store_gu_wave2_b(warp_b_s, lane, cw0, false);
            eval_bdgu_half!(k0 + wave_off, 0u32, 0u32);
            eval_bdgu_half!(k0 + wave_off + 1, 1u32, 1u32);
            unsafe {
                ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
            }
            store_gu_wave2_b(warp_b_s, lane, cw0, true);
            // `cw0` (`8` GPRs) is dead after the 2nd half dump -> `cw2` reuses `cw0` regs (-8 peak GPRs).
            let (cw2, sfb2) = load_bdgu_wave4!(k0 + wave_off + 8);
            eval_bdgu_half!(k0 + wave_off + 2, 0u32, 2u32);
            eval_bdgu_half!(k0 + wave_off + 3, 1u32, 3u32);
            unsafe {
                ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
            }
            cw0 = cw1;
            sfb0 = sfb1;
            cw1 = cw2;
            sfb1 = sfb2;
            wave_off += 4;
        }

        if k_half == 0 && ar < lc {
            let f_off = sm_s
                + OFF_FOLD
                + (((proj << 7) + (ar << 4) + (sub8 << 3) + ac) << 2);
            st_shared_f32_gu(f_off, fold0);
            st_shared_f32_gu(f_off + 4, fold1);
        }
        unsafe {
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }

        let mut ep_args = args_u;
        let mut ep_l = l_u;
        let mut ep_ox = ox;
        let mut ep_lc = lc;
        let mut ep_exp = exp_id;
        let mut ep_sm = sm_s;
        let mut ep_tid = tid_u;
        unsafe {
            ptx_asm!(
                "",
                inout("+l") ep_args,
                inout("+r") ep_l,
                inout("+r") ep_ox,
                inout("+r") ep_lc,
                inout("+r") ep_exp,
                inout("+r") ep_sm,
                inout("+r") ep_tid,
                clobber("memory"),
            );
        }
        if ep_tid < 32 {
            let m = ep_tid >> 2;
            let q = ep_tid & 3;
            let row_off = ((m << 4) + (q << 2)) << 2;
            let bg = ep_sm + OFF_FOLD + row_off;
            let bu = bg + 512;

            let (mut xg0, mut xg1, mut xg2, mut xg3) = super::lds_v4_f32_s(bg);
            let (g4_0, g4_1, g4_2, g4_3) = super::lds_v4_f32_s(bg + 1024);
            xg0 += g4_0;
            xg1 += g4_1;
            xg2 += g4_2;
            xg3 += g4_3;
            let (g5_0, g5_1, g5_2, g5_3) = super::lds_v4_f32_s(bg + 2048);
            xg0 += g5_0;
            xg1 += g5_1;
            xg2 += g5_2;
            xg3 += g5_3;
            let (g6_0, g6_1, g6_2, g6_3) = super::lds_v4_f32_s(bg + 3072);
            xg0 += g6_0;
            xg1 += g6_1;
            xg2 += g6_2;
            xg3 += g6_3;
            let (g7_0, g7_1, g7_2, g7_3) = super::lds_v4_f32_s(bg + 4096);
            xg0 += g7_0;
            xg1 += g7_1;
            xg2 += g7_2;
            xg3 += g7_3;

            let (mut xu0, mut xu1, mut xu2, mut xu3) = super::lds_v4_f32_s(bu);
            let (u4_0, u4_1, u4_2, u4_3) = super::lds_v4_f32_s(bu + 1024);
            xu0 += u4_0;
            xu1 += u4_1;
            xu2 += u4_2;
            xu3 += u4_3;
            let (u5_0, u5_1, u5_2, u5_3) = super::lds_v4_f32_s(bu + 2048);
            xu0 += u5_0;
            xu1 += u5_1;
            xu2 += u5_2;
            xu3 += u5_3;
            let (u6_0, u6_1, u6_2, u6_3) = super::lds_v4_f32_s(bu + 3072);
            xu0 += u6_0;
            xu1 += u6_1;
            xu2 += u6_2;
            xu3 += u6_3;
            let (u7_0, u7_1, u7_2, u7_3) = super::lds_v4_f32_s(bu + 4096);
            xu0 += u7_0;
            xu1 += u7_1;
            xu2 += u7_2;
            xu3 += u7_3;

            let wsc = ap_at::<u64>(ep_args, Q_WSC).add(ep_l as usize * 3);
            let wg_s = *(*wsc as *const f32).add(ep_exp as usize);
            let wu_s = *(*wsc.add(1) as *const f32).add(ep_exp as usize);

            let gv0 = xg0 * wg_s;
            let m0 = gv0 * sigmoid(gv0) * (xu0 * wu_s);
            let gv1 = xg1 * wg_s;
            let m1 = gv1 * sigmoid(gv1) * (xu1 * wu_s);
            let gv2 = xg2 * wg_s;
            let m2 = gv2 * sigmoid(gv2) * (xu2 * wu_s);
            let gv3 = xg3 * wg_s;
            let m3 = gv3 * sigmoid(gv3) * (xu3 * wu_s);

            let mut amax = 0.0f32;
            let a0 = absf(m0);
            if a0 > amax {
                amax = a0;
            }
            let a1 = absf(m1);
            if a1 > amax {
                amax = a1;
            }
            let a2 = absf(m2);
            if a2 > amax {
                amax = a2;
            }
            let a3 = absf(m3);
            if a3 > amax {
                amax = a3;
            }
            let p1 = shfl_bfly_f32_32(amax, 1);
            if p1 > amax {
                amax = p1;
            }
            let p2 = shfl_bfly_f32_32(amax, 2);
            if p2 > amax {
                amax = p2;
            }
            let sd = if amax == 0.0 { 0.5 } else { amax / 6.0 };
            let sb = enc_e4m3(sd);
            let sf = e4m3_to_f32(sb);
            let pair = super::fused_st_quant_shared::quant_pair4_inv_hw(m0, m1, m2, m3, sf);

            let row_lane_base = ep_tid & !3;
            let w0 = shfl_idx_u32_32(pair, row_lane_base);
            let w1 = shfl_idx_u32_32(pair, row_lane_base + 1);
            let w2 = shfl_idx_u32_32(pair, row_lane_base + 2);
            let w3 = shfl_idx_u32_32(pair, row_lane_base + 3);

            if q == 0 && m < ep_lc {
                let ms = ld_shared_u32(ep_sm + OFF_MS + (m << 2));
                let m_row = (ms * 6_554) >> 16;
                let m_sel = (ms - m_row * 10) as usize;
                let a4d_ptr = ap_row_at::<u8>(ep_args, Q_A4D, m_row, (NSEL * DN_KTILES * 32) as u64);
                let packed64 = (w0 as u64)
                    | ((w1 as u64) << 16)
                    | ((w2 as u64) << 32)
                    | ((w3 as u64) << 48);
                st_u64_global(
                    a4d_ptr.add((m_sel * 40 + ep_ox as usize) * 8) as *mut u64,
                    packed64,
                );
                let ascd_ptr =
                    ap_row_at::<u8>(ep_args, Q_ASCD, m_row, (NSEL * DN_KTILES * 4) as u64);
                *ascd_ptr.add(m_sel * 40 + ep_ox as usize) = sb;
            }
        }
        unsafe {
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }

        vb = if all_live {
            vb + fused_ctas
        } else {
            find_next_active_vb_gu(
                (vb + fused_ctas) as usize,
                nv_u as usize,
                GX_V16,
                ap_at::<i32>(args_u, R_GS),
                total_planes,
            ) as u32
        };
    }
}

/// `VERIFY_W = 8` (`1 <= active_rows <= rows`) `16`-col (`GX_V16 = 40`, `nv = ng * 40`)
/// union-major path preserving the exact 1-way contiguous `SPK = 8` (`ki = s * 5 + i`) +
/// `t_idx % 5 == 4` `fold_buf` K-reduction order (`0`-ULP identical to `M = 1` `moe_gu::run`)
/// with `NS_V16 = 4` cross-replay `cp.async` staging.
#[inline(always)]
unsafe fn run_verify_v16_parity(
    cx: &Ctx,
    args_u: u64,
    bx_u: u32,
    tid_u: u32,
    l_u: u32,
    rows_u: u32,
    live_u: u32,
) {
    let k_iters_fast = (super::arg_u64(args_u, Q_K) as u32) / 64;
    if k_iters_fast == 40 && live_u <= 8 {
        run_verify_v16_fast8(cx, args_u, bx_u, tid_u, l_u, rows_u, live_u);
        return;
    }
    let mut args_u = args_u;
    let mut bx_u = bx_u;
    let mut tid_u = tid_u;
    let mut l_u = l_u;
    let mut rows_u = rows_u;
    let mut live_u = live_u;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") rows_u,
        inout("+r") live_u,
        clobber("memory"),
    );

    let sm0 = cx.sh_f32(0) as usize;
    let sm = ((sm0 + 15) & !15) as *mut u8;
    let ng = *ap_at::<i32>(args_u, R_NG) as u32;
    let k_iters_u = (super::arg_u64(args_u, Q_K) as u32) / 64;

    let tid = tid_u as usize;
    let wid = (tid >> 5) as i32;
    let lane = (tid & 31) as i32;
    let is_up = (wid & 2) != 0;
    let col8 = (wid & 1) as usize;
    let total_planes = (live_u as usize) * NSEL;
    let all_live = live_u == rows_u;
    let nv_u = ng * (GX_V16 as u32);
    let fused_ctas = super::fused::FUSED_CTAS as u32;

    let mut vb = if all_live {
        bx_u
    } else {
        find_next_active_vb_gu(
            bx_u as usize,
            nv_u as usize,
            GX_V16,
            ap_at::<i32>(args_u, R_GS),
            total_planes,
        ) as u32
    };
    let mut t_idx = 0u32;
    let mut pf_vb = vb;
    let mut pf_t = 0u32;
    let mut pf = 0u32;
    while pf < (NS_V16 as u32) - 1 {
        if pf_vb < nv_u {
            load_stage_v16_gu(
                args_u,
                l_u,
                all_live,
                total_planes,
                tid,
                sm.add((pf as usize) * STAGE_BYTES_V16),
                pf_vb,
                pf_t,
            );
            pf_t += 1;
            if pf_t >= k_iters_u {
                pf_t = 0;
                pf_vb = if all_live {
                    pf_vb + fused_ctas
                } else {
                    find_next_active_vb_gu(
                        (pf_vb + fused_ctas) as usize,
                        nv_u as usize,
                        GX_V16,
                        ap_at::<i32>(args_u, R_GS),
                        total_planes,
                    ) as u32
                };
            }
        }
        cp_commit();
        pf += 1;
    }

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let mut idx = 0u32;

    while vb < nv_u {
        cp_wait((NS_V16 - 2) as u32);
        thread::sync_threads();
        if pf_vb < nv_u {
            let nxt = (idx + (NS_V16 as u32) - 1) & 3;
            load_stage_v16_gu(
                args_u,
                l_u,
                all_live,
                total_planes,
                tid,
                sm.add((nxt as usize) * STAGE_BYTES_V16),
                pf_vb,
                pf_t,
            );
            pf_t += 1;
            if pf_t >= k_iters_u {
                pf_t = 0;
                pf_vb = if all_live {
                    pf_vb + fused_ctas
                } else {
                    find_next_active_vb_gu(
                        (pf_vb + fused_ctas) as usize,
                        nv_u as usize,
                        GX_V16,
                        ap_at::<i32>(args_u, R_GS),
                        total_planes,
                    ) as u32
                };
            }
        }
        cp_commit();

        let cur = (idx as usize) * STAGE_BYTES_V16;
        let c_a = sm.add(cur);
        let c_fa = c_a.add(512);
        let c_b = (if is_up { c_a.add(1152) } else { c_a.add(576) }).add(col8 * 256);
        let c_fb = (if is_up { c_a.add(1664) } else { c_a.add(1088) }).add(col8 * 32);
        if wid < 4 {
            mma_pre_1tile(
                c_a, c_b, c_fa, c_fb, lane, &mut acc0, &mut acc1, &mut acc2, &mut acc3,
            );
        }

        if (k_iters_u == 40 && t_idx % 5 == 4) || (t_idx + 1 == k_iters_u) {
            let g_idx = (vb as usize) / GX_V16;
            let grp_cnt = ap_at::<i32>(args_u, R_GC);
            let cnt = *grp_cnt.add(g_idx) as usize;
            if cnt == 0 || cnt > 16 {
                unsafe {
                    ptx_asm!("trap;");
                }
            }
            if wid < 4 {
                let grp_slot = ap_at::<i32>(args_u, R_GS);
                let live_cnt = if all_live {
                    cnt
                } else {
                    count_live_cnt_gu(grp_slot, g_idx, cnt, total_planes)
                };
                let fold_buf = sm.add(FOLD_OFF_V16) as *mut f32;
                let ar = (lane >> 2) as usize;
                let ac = ((lane & 3) * 2) as usize;
                let proj_off = if is_up { 256usize } else { 0usize };
                let r0 = ar;
                let r1 = ar + 8;
                let c0 = col8 * 8 + ac;

                if k_iters_u == 40 {
                    if r0 < live_cnt {
                        let p = fold_buf.add(proj_off + r0 * 16);
                        if t_idx == 4 {
                            *p.add(c0) = 0.0f32 + acc0;
                            *p.add(c0 + 1) = 0.0f32 + acc1;
                        } else {
                            *p.add(c0) += acc0;
                            *p.add(c0 + 1) += acc1;
                        }
                    }
                    if r1 < live_cnt {
                        let p = fold_buf.add(proj_off + r1 * 16);
                        if t_idx == 4 {
                            *p.add(c0) = 0.0f32 + acc2;
                            *p.add(c0 + 1) = 0.0f32 + acc3;
                        } else {
                            *p.add(c0) += acc2;
                            *p.add(c0 + 1) += acc3;
                        }
                    }
                } else {
                    if r0 < live_cnt {
                        let p = fold_buf.add(proj_off + r0 * 16);
                        *p.add(c0) = 0.0f32 + acc0;
                        *p.add(c0 + 1) = 0.0f32 + acc1;
                    }
                    if r1 < live_cnt {
                        let p = fold_buf.add(proj_off + r1 * 16);
                        *p.add(c0) = 0.0f32 + acc2;
                        *p.add(c0 + 1) = 0.0f32 + acc3;
                    }
                }
                acc0 = 0.0f32;
                acc1 = 0.0f32;
                acc2 = 0.0f32;
                acc3 = 0.0f32;
            }
        }

        if t_idx + 1 == k_iters_u {
            thread::sync_threads();
            ptx_asm!(
                "",
                inout("+l") args_u,
                inout("+r") l_u,
                inout("+r") vb,
                inout("+r") tid_u,
                inout("+r") live_u,
                clobber("memory"),
            );
            let tid_ep = tid_u as usize;
            if tid_ep < 64 {
                let g_idx = (vb as usize) / GX_V16;
                let ox = (vb as usize) % GX_V16;
                let grp_cnt = ap_at::<i32>(args_u, R_GC);
                let grp_slot = ap_at::<i32>(args_u, R_GS);
                let cnt = *grp_cnt.add(g_idx) as usize;
                let live_cnt = if all_live {
                    cnt
                } else {
                    count_live_cnt_gu(grp_slot, g_idx, cnt, (live_u as usize) * NSEL)
                };
                let fold_buf = sm.add(FOLD_OFF_V16) as *mut f32;
                let lane = (tid_ep & 31) as i32;
                let slot_row_bytes = (NSEL * 4) as u64;
                let a4d_row_bytes = (NSEL * DN_KTILES * 32) as u64;
                let ascd_row_bytes = (NSEL * DN_KTILES * 4) as u64;
                let m = tid_ep >> 2;
                let q = tid_ep & 3;
                let idx_m = if m < live_cnt { m } else { 0 };
                let ms = *grp_slot.add(g_idx * 16 + idx_m) as usize;
                let m_row = (ms / NSEL) as u32;
                let m_sel = ms % NSEL;
                let (xg0, xg1, xg2, xg3) = ld_v4_scratch(fold_buf.add(m * 16 + q * 4));
                let (xu0, xu1, xu2, xu3) = ld_v4_scratch(fold_buf.add(256 + m * 16 + q * 4));
                let wsc = ap_at::<u64>(args_u, Q_WSC).add(l_u as usize * 3);
                let exp =
                    *ap_row_at::<i32>(args_u, Q_SLOT, m_row, slot_row_bytes).add(m_sel) as usize;
                let wg_s = *(*wsc as *const f32).add(exp);
                let wu_s = *(*wsc.add(1) as *const f32).add(exp);

                let gv0 = xg0 * wg_s;
                let m0 = gv0 * sigmoid(gv0) * (xu0 * wu_s);
                let gv1 = xg1 * wg_s;
                let m1 = gv1 * sigmoid(gv1) * (xu1 * wu_s);
                let gv2 = xg2 * wg_s;
                let m2 = gv2 * sigmoid(gv2) * (xu2 * wu_s);
                let gv3 = xg3 * wg_s;
                let m3 = gv3 * sigmoid(gv3) * (xu3 * wu_s);

                let mut amax = 0.0f32;
                let a0 = absf(m0);
                if a0 > amax {
                    amax = a0;
                }
                let a1 = absf(m1);
                if a1 > amax {
                    amax = a1;
                }
                let a2 = absf(m2);
                if a2 > amax {
                    amax = a2;
                }
                let a3 = absf(m3);
                if a3 > amax {
                    amax = a3;
                }

                let p1 = shfl_bfly_f32_32(amax, 1);
                if p1 > amax {
                    amax = p1;
                }
                let p2 = shfl_bfly_f32_32(amax, 2);
                if p2 > amax {
                    amax = p2;
                }
                let sd = if amax == 0.0 { 0.5 } else { amax / 6.0 };
                let sb = enc_e4m3(sd);
                let sf = e4m3_to_f32(sb);
                let pair = super::fused_st_quant_shared::quant_pair4_inv_hw(m0, m1, m2, m3, sf);

                let row_lane_base = (lane & !3) as u32;
                let w0 = shfl_idx_u32_32(pair, row_lane_base);
                let w1 = shfl_idx_u32_32(pair, row_lane_base + 1);
                let w2 = shfl_idx_u32_32(pair, row_lane_base + 2);
                let w3 = shfl_idx_u32_32(pair, row_lane_base + 3);

                if q == 0 && m < live_cnt {
                    let a4d_ptr = ap_row_at::<u8>(args_u, Q_A4D, m_row, a4d_row_bytes);
                    let packed64 = (w0 as u64)
                        | ((w1 as u64) << 16)
                        | ((w2 as u64) << 32)
                        | ((w3 as u64) << 48);
                    st_u64_global(a4d_ptr.add((m_sel * 40 + ox) * 8) as *mut u64, packed64);
                    let ascd_ptr = ap_row_at::<u8>(args_u, Q_ASCD, m_row, ascd_row_bytes);
                    *ascd_ptr.add(m_sel * 40 + ox) = sb;
                }
            }
            thread::sync_threads();
            t_idx = 0;
            vb = if all_live {
                vb + fused_ctas
            } else {
                find_next_active_vb_gu(
                    (vb + fused_ctas) as usize,
                    nv_u as usize,
                    GX_V16,
                    ap_at::<i32>(args_u, R_GS),
                    (live_u as usize) * NSEL,
                ) as u32
            };
        } else {
            t_idx += 1;
        }
        idx = (idx + 1) & 3;
    }

    cp_wait(0);
    thread::sync_threads();
}

/// Stage-7C Verify MoE `d_moe_nctr` key layout (disjoint from Decode `S7-F5` `512..605`,
/// fallback barriers `750..755`, and `S7C_V_KEY_TC_GU_PAIR_BASE` `840..1240`):
/// - `640` word `+1`: `V_KEY_ROUTER_GEN` (monotonic `v_gen`)
/// - `643` words `+0/+1`: `V_KEY_GU_ALL` (`arr` of `ng` finished experts, `gen = v_gen` when all GU done)
/// - `1240..1320`: `160` per-expert `(exp_arr, exp_gen)` pairs (2 per 128 B cache line, 64 B sectors)
const S7C_V_NCTR_SLOT_GU: usize = super::fused::P_MOE_DOWN as usize * super::fused::ARG_STRIDE + 9;
const S7C_V_KEY_ROUTER_GEN_GU: usize = 640;
const S7C_V_KEY_GU_ALL_GU: usize = 643;
const S7C_V_KEY_EXP_BASE_GU: usize = super::fused_st_moe_gateup::S7C_V_KEY_EXP_BASE;

const _: () = assert!(
    S7C_V_NCTR_SLOT_GU == 3849
        && S7C_V_KEY_ROUTER_GEN_GU == 640
        && S7C_V_KEY_GU_ALL_GU == 643
        && S7C_V_KEY_EXP_BASE_GU == 1_240
        && (S7C_V_KEY_EXP_BASE_GU + 80) * CTR_KEY_WORDS <= 286_720,
    "S7C Verify moe_gu counter key map mismatch"
);

#[inline(always)]
unsafe fn st_shared_f32_gu(saddr: u32, v: f32) {
    unsafe {
        ptx_asm!(
            "st.shared.f32 [%0], %1;",
            in("r") saddr,
            in("f") v,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn ld_shared_f32_gu(saddr: u32) -> f32 {
    let v: f32;
    unsafe {
        ptx_asm!("ld.shared.f32 %0, [%1];", out("=f") v, in("r") saddr);
    }
    v
}

#[inline(always)]
unsafe fn cp_async16_ca_s_gu(dst_s: u32, src: *const u8) {
    unsafe {
        ptx_asm!(
            "cp.async.ca.shared.global [%0], [%1], 16;",
            in("r") dst_s,
            in("l") src,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn cp_async4_ca_s_gu(dst_s: u32, src: *const u8) {
    unsafe {
        ptx_asm!(
            "cp.async.ca.shared.global [%0], [%1], 4;",
            in("r") dst_s,
            in("l") src,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn st_cg_u64_gu(p: *mut u64, v: u64) {
    unsafe {
        ptx_asm!(
            "st.global.cg.u64 [%0], %1;",
            in("l") p as u64,
            in("l") v,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn st_cg_u8_gu(p: *mut u8, v: u8) {
    unsafe {
        ptx_asm!(
            "st.global.cg.u8 [%0], %1;",
            in("l") p as u64,
            in("r") v as u32,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn st_cg_v2_f32_gu(p: *mut f32, a: f32, b: f32) {
    unsafe {
        ptx_asm!(
            "st.global.cg.v2.f32 [%0], {%1,%2};",
            in("l") p as u64,
            in("f") a,
            in("f") b,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn ld_cg_v2_f32_gu(p: *const f32) -> (f32, f32) {
    let a: f32;
    let b: f32;
    unsafe {
        ptx_asm!(
            "ld.global.cg.v2.f32 {%0,%1}, [%2];",
            out("=f") a,
            out("=f") b,
            in("l") p as u64,
        );
    }
    (a, b)
}

#[inline(always)]
unsafe fn atom_relaxed_u64_gu(p: *mut u64, v: u64) -> u64 {
    let old: u64;
    unsafe {
        ptx_asm!(
            "atom.relaxed.gpu.global.add.u64 %0, [%1], %2;",
            out("=l") old,
            in("l") p as u64,
            in("l") v,
            clobber("memory"),
        );
    }
    old
}

#[inline(always)]
unsafe fn mbar_init_s_gu(bar_s: u32, count: u32) {
    unsafe {
        ptx_asm!(
            "mbarrier.init.shared::cta.b64 [%0], %1;",
            in("r") bar_s,
            in("r") count,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn mbar_inval_s_gu(bar_s: u32) {
    unsafe {
        ptx_asm!(
            "mbarrier.inval.shared::cta.b64 [%0];",
            in("r") bar_s,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn mbar_expect_tx_s_gu(bar_s: u32, tx: u32) {
    let _state: u64;
    unsafe {
        ptx_asm!(
            "mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;",
            out("=l") _state,
            in("r") bar_s,
            in("r") tx,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn mbar_arrive_s_gu(bar_s: u32) {
    let _state: u64;
    unsafe {
        ptx_asm!(
            "mbarrier.arrive.shared::cta.b64 %0, [%1];",
            out("=l") _state,
            in("r") bar_s,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn mbar_wait_parity_s_gu(bar_s: u32, parity: u32) {
    loop {
        let done: u32;
        unsafe {
            ptx_asm!(
                "{ .reg .pred %%p0; mbarrier.try_wait.parity.shared::cta.b64 %%p0, [%1], %2, %3; selp.b32 %0, 1, 0, %%p0; }",
                out("=r") done,
                in("r") bar_s,
                in("r") parity,
                in("r") 10_000_000u32,
                clobber("memory"),
            );
        }
        if done != 0 {
            break;
        }
    }
}

#[inline(always)]
unsafe fn bulk_copy_1d_s_gu(dst_s: u32, src: *const u8, bar_s: u32, bytes: u32, l2_pol: u64) {
    unsafe {
        ptx_asm!(
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;",
            in("r") dst_s,
            in("l") src as u64,
            in("r") bytes,
            in("r") bar_s,
            in("l") l2_pol,
            clobber("memory"),
        );
    }
}

/// Dump 2 consecutive GU B-tiles (`16` lanes x `32 B` = `512 B`, either `sub_t in 0..2` or
/// `sub_t in 2..4`) from `w_ldg_v4_u64` registers into `512 B` per-warp XOR-swizzled `warp_b_s`.
#[inline(always)]
unsafe fn store_gu_wave2_b(
    warp_b_s: u32,
    lane: u32,
    cw: (u64, u64, u64, u64),
    hi_half: bool,
) {
    if !hi_half {
        if lane < 16 {
            let swz = (lane & 4) << 2;
            let dst_b = warp_b_s + (lane << 5);
            sts_v2_u64_s_gu(dst_b + swz, cw.0, cw.1);
            sts_v2_u64_s_gu(dst_b + (swz ^ 16), cw.2, cw.3);
        }
    } else if lane >= 16 {
        let ll = lane & 15;
        let swz = (ll & 4) << 2;
        let dst_b = warp_b_s + (ll << 5);
        sts_v2_u64_s_gu(dst_b + swz, cw.0, cw.1);
        sts_v2_u64_s_gu(dst_b + (swz ^ 16), cw.2, cw.3);
    }
    unsafe {
        ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
    }
}

/// Opt-Round-3 3-stage Bank-0+1 1D TMA adaptive `spk=1`/`spk=2` (`gx = 10` or `20`) unified Verify `moe_gu`
/// (default ON when `P_GU_FLAGS & P_GU_FLAG_VERIFY_SIMT_0ULP == 0` and `d_dense_part != 0` and
/// 16-B aligned `Q_SCALES`, multi-row verify/batch ONLY):
/// - Bank 0 (`22,927 B <= 24,576 B`): `Q_A4`/`Q_ASC` staged ONCE per layer for `0..live_u`,
///   `OFF_EP` (`2,048 B`), `3` mbarriers (`24 B`), `OFF_NEXT_VB`, `OFF_PAIR_WIN`, and 128-B-aligned
///   TMA **Slot 2** (`9,216 B` = `4`-`ki` codes + scales).
/// - Bank 1 (`cx.sh_ext_u8(0)`, `18,432 B <= 24,576 B`): TMA **Slots 0 & 1** (`2 x 9,216 B`) with
///   `L2::evict_first`, keeping `2` full stages (`18,432 B/CTA` = `36.86 KB/SM`) permanently in flight
///   and `3` stages (`27,648 B/CTA` = `55.30 KB/SM`) overlapping epilogues & `vb` boundaries, with
///   hardware-sleep `mbarrier.try_wait.parity(..., 10ms)`.
/// - Adaptive `spk`: `spk=1` (`gx=10`, zero `d_dense_part`, zero `pair_arr`, zero `CCTL.IVALL`) when
///   `ng >= 30`; `spk=2` (`gx=20`) for `ng < 30` (small `M = 1..2` without `spk=1` straggler
///   cliffs while keeping `DENSE_TC_GU_OFF <= 1_300_800 << 1_638_400`, `1.35 MB` below `shdown_mma_tile_slice`
///   persistent counters).
/// - Overlaps `Q_A4`/`Q_ASC` Bank-0 staging BEFORE `V_KEY_ROUTER_GEN` (gated by `S7C_V_KEY_QUANT`) and
///   replaces the per-stage inner `bar.sync 0, 256` with 3 empty-slot `mbarrier`s (`OFF_EMPTY_MBAR`) so
///   warps `1..7` run continuously across TMA stages without stalling on `tid_u == 0`.
#[inline(always)]
fn silu_tanh_gu(x: f32) -> f32 {
    let hv = x * 0.5f32;
    let t: f32;
    unsafe {
        ptx_asm!("tanh.approx.f32 %0, %1;", out("=f") t, in("f") hv);
    }
    hv.mul_add(t, hv)
}

#[inline(always)]
unsafe fn run_s7c_verify_gu_unified_tma(
    cx: &Ctx,
    args_u: u64,
    dt_u: u64,
    l_u: u32,
    tid_u: u32,
    live_u: u32,
    gen_u: u64,
    sm_s: u32,
) -> u32 {
    const OFF_A: u32 = 32; // 40 * 8 * 32 B = 10,240 B
    const OFF_SFA: u32 = 10_272; // 40 * 8 * 4 B = 1,280 B
    const OFF_EP: u32 = 11_552; // 8 tok * 64 col * 4 B = 2,048 B
    const OFF_MBAR: u32 = 13_600; // 3 * 8 B = 24 B (16 B aligned, TMA full mbarriers)
    const OFF_NEXT_VB: u32 = 13_632; // 4 B
    const OFF_PAIR_WIN: u32 = 13_636; // 4 B
    const OFF_EMPTY_MBAR: u32 = 13_640; // 3 * 8 B = 24 B (8 B aligned, 8-warp empty-slot mbarriers)
    const OFF_SLOT2: u32 = 13_696; // 128 B aligned; 4 * 2,048 B codes + 4 * 256 B scales = 9,216 B
    const STAGE_BYTES: u32 = 9_216;
    const _: () = assert!(
        OFF_A == 32
            && OFF_SFA == 10_272
            && OFF_EP == 11_552
            && OFF_MBAR == 13_600
            && OFF_MBAR % 16 == 0
            && OFF_EMPTY_MBAR == 13_640
            && OFF_EMPTY_MBAR % 8 == 0
            && OFF_SLOT2 % 128 == 0
            && OFF_SLOT2 >= OFF_EMPTY_MBAR + 24
            && 15 + (OFF_SLOT2 as usize) + (STAGE_BYTES as usize) <= 24_576
            && (2 * STAGE_BYTES as usize) <= 24_576,
        "S7C Verify TMA moe_gu 3-stage SMEM exceeded 24,576 B per-bank budget"
    );

    if live_u == 0 || live_u > 8 {
        unsafe {
            ptx_asm!("trap;");
        }
    }

    let ext_s = shared::cvta_generic_to_shared_u32(cx.sh_ext_u8(0) as *const u8);

    // 1. Wait ONLY for 16-CTA compact `1x` `quant_shared` (`S7C_V_KEY_QUANT == gen_u`, tight poll),
    //    then immediately stage `Q_A4`/`Q_ASC` (`11.5 KB`) into Bank 0 + init all 6 mbarriers
    //    OVERLAPPED with Track-A router partials + 1-CTA router!
    if tid_u == 0 {
        let nctr = ap_at::<u64>(args_u, S7C_V_NCTR_SLOT_GU);
        let qgen_p = nctr.add(super::fused_st_moe_gateup::S7C_V_KEY_QUANT * CTR_KEY_WORDS + 1);
        while super::ld_relaxed_gpu_u64(qgen_p as *const u64) != gen_u {}
    }
    unsafe {
        ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
    }

    let wid = tid_u >> 5;
    let lane = tid_u & 31;
    let a_ld_off = ((lane & 7) << 5) | ((lane >> 4) << 4);
    let b_ld_off_raw = ((lane & 7) << 5) | (((lane >> 3) & 1) << 4);
    let sfa_off_u = (lane >> 2) << 2;
    let sfb_off_u = (lane >> 2) << 2;
    let ar = lane >> 2;
    let ac = (lane & 3) << 1;

    macro_rules! slot_addr_gu {
        ($sl:expr) => {{
            let sl_a: u32 = $sl;
            if sl_a == 0 {
                ext_s
            } else if sl_a == 1 {
                ext_s + STAGE_BYTES
            } else {
                sm_s + OFF_SLOT2
            }
        }};
    }

    macro_rules! pull_q_gu {
        ($nv_lim:expr) => {{
            let nctr = ap_at::<u64>(args_u, S7C_V_NCTR_SLOT_GU);
            let q_p = nctr.add(super::fused_st_moe_gateup::S7C_V_KEY_Q_GU * CTR_KEY_WORDS);
            let v = atom_relaxed_u64_gu(q_p, 1) as u32;
            if (v as u64) + 1 == ($nv_lim as u64) + (super::fused::FUSED_CTAS as u64) {
                st_relaxed_gpu_u64_gu(q_p, 0);
            }
            v
        }};
    }

    macro_rules! launch_gu_stage4 {
        ($slot:expr, $vb_t:expr, $stage_idx:expr, $spk1_v:expr, $half_st_v:expr, $ng_v:expr) => {{
            let vb_v: u32 = $vb_t;
            let st_i: u32 = $stage_idx;
            let sl_v: u32 = $slot;
            let (g_t, cb_t, kh_t) = if $spk1_v {
                let g0 = (vb_v * 52_429) >> 19; // vb_v / 10, exact for 0..3200
                (g0, vb_v - g0 * 10, 0u32)
            } else {
                let g0 = (vb_v * 26_215) >> 19; // vb_v / 20, exact for 0..3200
                let ox_t = vb_v - g0 * 20;
                (g0, ox_t >> 1, ox_t & 1)
            };
            let is_up_t = st_i >= ($half_st_v);
            let proj_t = if is_up_t { 1u32 } else { 0u32 };
            let loc_st = if is_up_t { st_i - ($half_st_v) } else { st_i };
            let ki_start = kh_t * 20 + (loc_st << 2);
            let m_cnt_t = *ap_at::<i32>(args_u, R_GC).add(g_t as usize) as u32;
            let ms0_t = *ap_at::<i32>(args_u, R_GS).add((g_t as usize) * 16) as u32;
            let exp_t = (*ap_at::<i32>(args_u, Q_SLOT).add(ms0_t as usize)).clamp(0, 511) as u32;
            let w4_p = (*ap_at::<u64>(args_u, Q_CODES).add(l_u as usize * 3 + proj_t as usize)
                as *const u8)
                .add(
                    (exp_t as usize) * 819_200
                        + (cb_t as usize) * (40 * 2_048)
                        + (ki_start as usize) * 2_048,
                );
            let ws_p = (*ap_at::<u64>(args_u, Q_SCALES).add(l_u as usize * 3 + proj_t as usize)
                as *const u8)
                .add(
                    (exp_t as usize) * 102_400
                        + (cb_t as usize) * (40 * 256)
                        + (ki_start as usize) * 256,
                );
            let dst_s = slot_addr_gu!(sl_v);
            let bar_s = sm_s + OFF_MBAR + (sl_v << 3);
            // Wave-8 P0: Verify MoE weights are read once per CTA across all `m_cnt_t` rows;
            // pinning them `evict_last` thrashes L2 and evicts reused `Q_A4`/`R_PART`/KV buffers.
            let l2_pol = l2_policy_evict_first_gu();
            mbar_expect_tx_s_gu(bar_s, STAGE_BYTES);
            bulk_copy_1d_s_gu(dst_s, w4_p, bar_s, 8_192, l2_pol);
            bulk_copy_1d_s_gu(dst_s + 8_192, ws_p, bar_s, 1_024, l2_pol);
            if st_i == 0 {
                let wsc_t = ap_at::<u64>(args_u, Q_WSC).add(l_u as usize * 3);
                prefetch_l2_evict_last_gu((*wsc_t as *const u8).add((exp_t as usize) * 4));
                prefetch_l2_evict_last_gu((*wsc_t.add(1) as *const u8).add((exp_t as usize) * 4));
                if g_t + 1 < ($ng_v) {
                    prefetch_l2_gu(ap_at::<i32>(args_u, R_GC).add((g_t + 1) as usize) as *const u8);
                    prefetch_l2_gu(
                        ap_at::<i32>(args_u, R_GS).add(((g_t + 1) as usize) * 16) as *const u8,
                    );
                }
                if m_cnt_t >= 2 {
                    let ws_up_p = (*ap_at::<u64>(args_u, Q_SCALES).add(l_u as usize * 3 + 1)
                        as *const u8)
                        .add(
                            (exp_t as usize) * 102_400
                                + (cb_t as usize) * (40 * 256)
                                + (ki_start as usize) * 256,
                        );
                    prefetch_l2_gu(ws_up_p);
                    prefetch_l2_gu(ws_up_p.add(256));
                    prefetch_l2_gu(ws_up_p.add(512));
                    prefetch_l2_gu(ws_up_p.add(768));
                    if cb_t + 1 < 10 {
                        prefetch_l2_gu(ws_p.add(40 * 256));
                        prefetch_l2_gu(ws_up_p.add(40 * 256));
                    }
                }
            }
        }};
    }

    // 2. Stage `Q_A4`/`Q_ASC` ONCE into Bank 0 BEFORE `V_KEY_ROUTER_GEN`, then tight-poll router
    //    and immediately launch opening 3-stage (`27,648 B`) 1D TMA on `tid_u == 0`.
    {
        let a4_1x = ap_at::<u8>(args_u, Q_A4);
        let asc_1x = ap_at::<u8>(args_u, Q_ASC);
        let n_a = live_u * 80;
        let mut ia = tid_u;
        while ia < n_a {
            let tok = (ia * 820) >> 16;
            let rem = ia - tok * 80;
            let ki_s = rem >> 1;
            let half_s = rem & 1;
            cp_async16_ca_s_gu(
                sm_s + OFF_A + (ki_s << 8) + (tok << 5) + (half_s << 4),
                a4_1x.add(((tok * 40 + ki_s) as usize) * 32 + (half_s as usize) * 16),
            );
            ia += 256;
        }
        let n_sf = live_u * 40;
        let mut isf = tid_u;
        while isf < n_sf {
            let tok = (isf * 1_639) >> 16;
            let ki_s = isf - tok * 40;
            cp_async4_ca_s_gu(
                sm_s + OFF_SFA + (ki_s << 5) + (tok << 2),
                asc_1x.add(((tok * 40 + ki_s) as usize) * 4),
            );
            isf += 256;
        }
        cp_commit();
        if tid_u == 0 {
            mbar_init_s_gu(sm_s + OFF_MBAR, 1);
            mbar_init_s_gu(sm_s + OFF_MBAR + 8, 1);
            mbar_init_s_gu(sm_s + OFF_MBAR + 16, 1);
            mbar_init_s_gu(sm_s + OFF_EMPTY_MBAR, 8);
            mbar_init_s_gu(sm_s + OFF_EMPTY_MBAR + 8, 8);
            mbar_init_s_gu(sm_s + OFF_EMPTY_MBAR + 16, 8);
            fence_proxy_async_gu();
            let nctr = ap_at::<u64>(args_u, S7C_V_NCTR_SLOT_GU);
            let rgen_p = nctr.add(S7C_V_KEY_ROUTER_GEN_GU * CTR_KEY_WORDS + 1);
            while super::ld_relaxed_gpu_u64(rgen_p as *const u64) != gen_u {}
            unsafe {
                ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            }
            let ng0 = *ap_at::<i32>(args_u, R_NG) as u32;
            let spk1_0 = ng0 >= 30;
            let nv_gu_0 = ng0 * if spk1_0 { 10u32 } else { 20u32 };
            let half_st_0 = if spk1_0 { 10u32 } else { 5u32 };
            let vb0 = pull_q_gu!(nv_gu_0);
            st_shared_u32(sm_s + OFF_NEXT_VB, vb0);
            if vb0 < nv_gu_0 {
                launch_gu_stage4!(0u32, vb0, 0u32, spk1_0, half_st_0, ng0);
                launch_gu_stage4!(1u32, vb0, 1u32, spk1_0, half_st_0, ng0);
                launch_gu_stage4!(2u32, vb0, 2u32, spk1_0, half_st_0, ng0);
            }
        }
        cp_wait(0);
        unsafe {
            ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
        }
    }

    let ng = *ap_at::<i32>(args_u, R_NG) as u32;
    let spk1 = ng >= 30;
    let gx_u = if spk1 { 10u32 } else { 20u32 };
    let nv_gu = ng * gx_u;
    let n_stages = if spk1 { 20u32 } else { 10u32 };
    let half_st = n_stages >> 1;

    let mut vb = ld_shared_u32(sm_s + OFF_NEXT_VB);
    let mut ring_slot = 0u32;
    let mut phase_mask = 0u32;
    while vb < nv_gu {
        let (g_idx, colblk, k_half) = if spk1 {
            let g0 = (vb * 52_429) >> 19; // vb / 10
            (g0, vb - g0 * 10, 0u32)
        } else {
            let g0 = (vb * 26_215) >> 19; // vb / 20
            let ox_pair = vb - g0 * 20;
            (g0, ox_pair >> 1, ox_pair & 1)
        };
        let k0 = k_half * 20;
        let pair_id = g_idx * 10 + colblk;

        let mut g0 = 0.0f32;
        let mut g1 = 0.0f32;
        let mut g2 = 0.0f32;
        let mut g3 = 0.0f32;
        let mut u0 = 0.0f32;
        let mut u1 = 0.0f32;
        let mut u2 = 0.0f32;
        let mut u3 = 0.0f32;

        // 3. 3-slot cross-`vb` 1D TMA ring (`20` stages for `spk=1`, `10` for `spk=2`; `55.3 KB/SM` flight)
        //    with async empty-slot `mbarrier`s (zero per-stage `bar.sync 0, 256`).
        let mut st = 0u32;
        while st < n_stages {
            unsafe {
                ptx_asm!("", inout("+r") st);
            }
            let slot = ring_slot;
            let phase = (phase_mask >> slot) & 1;
            mbar_wait_parity_s_gu(sm_s + OFF_MBAR + (slot << 3), phase);

            let st_s = slot_addr_gu!(slot);
            let is_up = st >= half_st;
            let loc_st = if is_up { st - half_st } else { st };
            let ki_base = k0 + (loc_st << 2);
            let mut t = 0u32;
            while t < 4 {
                let cur_ki = ki_base + t;
                let a_addr = sm_s + OFF_A + (cur_ki << 8) + a_ld_off;
                let (a0, a1, a2, a3): (u32, u32, u32, u32);
                unsafe {
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                        out("=r") a0, out("=r") a1, out("=r") a2, out("=r") a3,
                        in("r") a_addr,
                    );
                }
                let sfa = ld_shared_u32(sm_s + OFF_SFA + (cur_ki << 5) + sfa_off_u);
                let b_addr = st_s + (t << 11) + (wid << 8) + b_ld_off_raw;
                let (b0, b1): (u32, u32);
                unsafe {
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                        out("=r") b0, out("=r") b1, in("r") b_addr,
                    );
                }
                let sfb = ld_shared_u32(st_s + 8_192 + (t << 8) + (wid << 5) + sfb_off_u);
                if !is_up {
                    unsafe {
                        ptx_asm!(
                            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
                            inout("+f") g0, inout("+f") g1, inout("+f") g2, inout("+f") g3,
                            in("r") a0, in("r") a1, in("r") a2, in("r") a3,
                            in("r") b0, in("r") b1,
                            in("r") sfa, in("h") 0u16, in("h") 0u16,
                            in("r") sfb, in("h") 0u16, in("h") 0u16,
                        );
                    }
                } else {
                    unsafe {
                        ptx_asm!(
                            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
                            inout("+f") u0, inout("+f") u1, inout("+f") u2, inout("+f") u3,
                            in("r") a0, in("r") a1, in("r") a2, in("r") a3,
                            in("r") b0, in("r") b1,
                            in("r") sfa, in("h") 0u16, in("h") 0u16,
                            in("r") sfb, in("h") 0u16, in("h") 0u16,
                        );
                    }
                }
                t += 1;
            }
            unsafe {
                ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
            }
            let empty_bar_s = sm_s + OFF_EMPTY_MBAR + (slot << 3);
            if lane == 0 {
                mbar_arrive_s_gu(empty_bar_s);
            }
            if tid_u == 0 {
                let nxt = st + 3;
                if nxt < n_stages {
                    mbar_wait_parity_s_gu(empty_bar_s, phase);
                    launch_gu_stage4!(slot, vb, nxt, spk1, half_st, ng);
                } else if nxt == n_stages {
                    let nvb = pull_q_gu!(nv_gu);
                    st_shared_u32(sm_s + OFF_NEXT_VB, nvb);
                    if nvb < nv_gu {
                        mbar_wait_parity_s_gu(empty_bar_s, phase);
                        launch_gu_stage4!(slot, nvb, 0u32, spk1, half_st, ng);
                    }
                } else {
                    let nvb = ld_shared_u32(sm_s + OFF_NEXT_VB);
                    if nvb < nv_gu {
                        mbar_wait_parity_s_gu(empty_bar_s, phase);
                        launch_gu_stage4!(slot, nvb, nxt - n_stages, spk1, half_st, ng);
                    }
                }
            }
            phase_mask ^= 1u32 << slot;
            ring_slot = if slot == 2 { 0 } else { slot + 1 };
            st += 1;
        }
        unsafe {
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }

        // 4. Epilogue SwiGLU -> `OFF_EP` (overlapped with `next_vb` 3-stage TMA in Bank 1 + Slot 2).
        //    `spk=1`: direct register SwiGLU (0 `d_dense_part`, 0 `pair_arr`, 0 `CCTL.IVALL`).
        //    `spk=2` (`ng <= 60` only): lock-free 2-arrival pair fold strictly `< 1_638_400` f32.
        let next_vb = ld_shared_u32(sm_s + OFF_NEXT_VB);
        let col_w = (wid << 3) + ac;
        let do_quant = if spk1 {
            let ms0 = *ap_at::<i32>(args_u, R_GS).add((g_idx as usize) * 16) as u32;
            let exp_id = (*ap_at::<i32>(args_u, Q_SLOT).add(ms0 as usize)).clamp(0, 511) as u32;
            if ar < live_u {
                let wsc = ap_at::<u64>(args_u, Q_WSC).add(l_u as usize * 3);
                let wg_s = *(*wsc as *const f32).add(exp_id as usize);
                let wu_s = *(*wsc.add(1) as *const f32).add(exp_id as usize);
                let gv0 = g0 * wg_s;
                let mv0 = silu_tanh_gu(gv0) * (u0 * wu_s);
                let gv1 = g1 * wg_s;
                let mv1 = silu_tanh_gu(gv1) * (u1 * wu_s);
                let ep_off = sm_s + OFF_EP + (((ar << 6) + col_w) << 2);
                st_shared_f32_gu(ep_off, mv0);
                st_shared_f32_gu(ep_off + 4, mv1);
            }
            unsafe {
                ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            }
            true
        } else {
            let part_base = *((dt_u as *const u64).add(super::MG_D_DENSE_PART)) as *mut f32;
            if ar < live_u {
                let sl_off = super::fused_st_moe_gateup::DENSE_TC_GU_OFF
                    + ((pair_id * 2 + k_half) as usize) * 1_024
                    + ((ar << 6) + col_w) as usize;
                st_cg_v2_f32_gu(part_base.add(sl_off), g0, g1);
                st_cg_v2_f32_gu(part_base.add(sl_off + 512), u0, u1);
            }
            unsafe {
                ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            }
            if tid_u == 0 {
                let nctr = ap_at::<u64>(args_u, S7C_V_NCTR_SLOT_GU);
                let pair_off = (super::fused_st_moe_gateup::S7C_V_KEY_TC_GU_PAIR_BASE
                    + (pair_id as usize >> 1))
                    * CTR_KEY_WORDS
                    + ((pair_id as usize & 1) << 3);
                let pair_p = nctr.add(pair_off);
                let old = atom_release_u64_gu(pair_p, 1);
                let pwin = if old + 1 == 2 {
                    unsafe {
                        ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                    }
                    st_relaxed_gpu_u64_gu(pair_p, 0);
                    1u32
                } else {
                    0u32
                };
                st_shared_u32(sm_s + OFF_PAIR_WIN, pwin);
            }
            unsafe {
                ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            }
            if ld_shared_u32(sm_s + OFF_PAIR_WIN) != 0 {
                unsafe {
                    ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                }
                let ms0 = *ap_at::<i32>(args_u, R_GS).add((g_idx as usize) * 16) as u32;
                let exp_id = (*ap_at::<i32>(args_u, Q_SLOT).add(ms0 as usize)).clamp(0, 511) as u32;
                if ar < live_u {
                    let p_off = super::fused_st_moe_gateup::DENSE_TC_GU_OFF
                        + ((pair_id * 2 + (k_half ^ 1)) as usize) * 1_024
                        + ((ar << 6) + col_w) as usize;
                    let (pg0, pg1) = ld_cg_v2_f32_gu(part_base.add(p_off) as *const f32);
                    let (pu0, pu1) = ld_cg_v2_f32_gu(part_base.add(p_off + 512) as *const f32);
                    let wsc = ap_at::<u64>(args_u, Q_WSC).add(l_u as usize * 3);
                    let wg_s = *(*wsc as *const f32).add(exp_id as usize);
                    let wu_s = *(*wsc.add(1) as *const f32).add(exp_id as usize);
                    let gv0 = (g0 + pg0) * wg_s;
                    let mv0 = silu_tanh_gu(gv0) * ((u0 + pu0) * wu_s);
                    let gv1 = (g1 + pg1) * wg_s;
                    let mv1 = silu_tanh_gu(gv1) * ((u1 + pu1) * wu_s);
                    let ep_off = sm_s + OFF_EP + (((ar << 6) + col_w) << 2);
                    st_shared_f32_gu(ep_off, mv0);
                    st_shared_f32_gu(ep_off + 4, mv1);
                }
                unsafe {
                    ptx_asm!("bar.sync 0, 256;", clobber("memory"));
                }
                true
            } else {
                false
            }
        };

        // 5. Shared half-warp NVFP4 quant -> `Q_A4D`/`Q_ASCD` + 10-arrival `exp_gen[g_idx]`.
        if do_quant {
            let mut ep_args = args_u;
            let mut ep_g = g_idx;
            let mut ep_cb = colblk;
            let mut ep_sm = sm_s;
            let mut ep_tid = tid_u;
            unsafe {
                ptx_asm!(
                    "",
                    inout("+l") ep_args,
                    inout("+r") ep_g,
                    inout("+r") ep_cb,
                    inout("+r") ep_sm,
                    inout("+r") ep_tid,
                    clobber("memory"),
                );
            }
            let ep_cnt = *ap_at::<i32>(ep_args, R_GC).add(ep_g as usize) as u32;
            if ep_cnt == 0 || ep_cnt > 8 {
                unsafe {
                    ptx_asm!("trap;");
                }
            }
            let n_blks = ep_cnt << 2; // multiple of 4 (warp-uniform across 16-lane half-warps)
            let hw = ep_tid >> 4;
            let sl = ep_tid & 15;
            let ep_lane = ep_tid & 31;
            let mut blk = hw;
            while blk < n_blks {
                let m = blk >> 2;
                let sub4 = blk & 3;
                let ms = *ap_at::<i32>(ep_args, R_GS).add((ep_g as usize) * 16 + m as usize) as u32;
                let m_row = (ms * 6_554) >> 16;
                let m_sel = (ms - m_row * 10) as usize;
                let mv = ld_shared_f32_gu(
                    ep_sm + OFF_EP + (((m_row << 6) + (sub4 << 4) + sl) << 2),
                );
                let a = absf(mv);
                let mut amax = if a > 0.0f32 { a } else { 0.0f32 };
                let p1 = shfl_bfly_f32_32(amax, 1);
                if p1 > amax {
                    amax = p1;
                }
                let p2 = shfl_bfly_f32_32(amax, 2);
                if p2 > amax {
                    amax = p2;
                }
                let p4 = shfl_bfly_f32_32(amax, 4);
                if p4 > amax {
                    amax = p4;
                }
                let p8 = shfl_bfly_f32_32(amax, 8);
                if p8 > amax {
                    amax = p8;
                }
                let sd = if amax == 0.0 {
                    0.5
                } else {
                    amax * (1.0f32 / 6.0f32)
                };
                let sb = enc_e4m3(sd);
                let sf = e4m3_to_f32(sb);
                let nib = super::fused_st_quant_shared::quant_nib_inv_hw(mv, sf);

                let nib_hi = shfl_idx_u32_32(nib, ep_lane ^ 1);
                let byte = (nib & 0xFu32) | ((nib_hi & 0xFu32) << 4);
                let byte_hi = shfl_idx_u32_32(byte, ep_lane ^ 2);
                let pair = byte | (byte_hi << 8);
                let pair_hi = shfl_idx_u32_32(pair, ep_lane ^ 4);
                let word32 = pair | (pair_hi << 16);
                let hi32 = shfl_idx_u32_32(word32, ep_lane ^ 8);

                if sl == 0 {
                    let ox_u = (ep_cb << 2) + sub4;
                    let a4d_ptr =
                        ap_row_at::<u8>(ep_args, Q_A4D, m_row, (NSEL * DN_KTILES * 32) as u64);
                    let packed64 = (word32 as u64) | ((hi32 as u64) << 32);
                    st_cg_u64_gu(
                        a4d_ptr.add((m_sel * 40 + ox_u as usize) * 8) as *mut u64,
                        packed64,
                    );
                    let ascd_ptr =
                        ap_row_at::<u8>(ep_args, Q_ASCD, m_row, (NSEL * DN_KTILES * 4) as u64);
                    st_cg_u8_gu(ascd_ptr.add(m_sel * 40 + ox_u as usize), sb);
                }
                blk += 16;
            }
            unsafe {
                ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            }

            if tid_u == 0 {
                let nctr = ap_at::<u64>(args_u, S7C_V_NCTR_SLOT_GU);
                let exp_off = (S7C_V_KEY_EXP_BASE_GU + (g_idx as usize >> 1)) * CTR_KEY_WORDS
                    + ((g_idx as usize & 1) << 3);
                let arr_p = nctr.add(exp_off);
                let old = atom_release_u64_gu(arr_p, 1);
                if old + 1 == 10 {
                    unsafe {
                        ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                    }
                    st_relaxed_gpu_u64_gu(arr_p, 0);
                    st_release_gpu_u64_gu(nctr.add(exp_off + 1), gen_u);
                    let all_arr_p = nctr.add(S7C_V_KEY_GU_ALL_GU * CTR_KEY_WORDS);
                    let old_e = atom_release_u64_gu(all_arr_p, 1);
                    let ng_u64 = *ap_at::<i32>(args_u, R_NG) as u64;
                    if old_e + 1 == ng_u64 {
                        unsafe {
                            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                        }
                        st_relaxed_gpu_u64_gu(all_arr_p, 0);
                        st_release_gpu_u64_gu(all_arr_p.add(1), gen_u);
                    }
                }
            }
        }

        vb = next_vb;
    }

    unsafe {
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    }
    if tid_u == 0 {
        mbar_inval_s_gu(sm_s + OFF_MBAR);
        mbar_inval_s_gu(sm_s + OFF_MBAR + 8);
        mbar_inval_s_gu(sm_s + OFF_MBAR + 16);
        mbar_inval_s_gu(sm_s + OFF_EMPTY_MBAR);
        mbar_inval_s_gu(sm_s + OFF_EMPTY_MBAR + 8);
        mbar_inval_s_gu(sm_s + OFF_EMPTY_MBAR + 16);
    }
    unsafe {
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    }
    gx_u
}

/// Wave-4 `M = 9..=16` (`4-5` concurrent agents) 2-stage Bank-1 1D TMA adaptive `spk=1`/`spk=2`
/// (`gx = 10` or `20`) unified Verify `moe_gu`:
/// - Bank 0 (`23,095 B <= 23,360 B <= 24,576 B`): ALL `live_u <= 16` tokens' `Q_A4` (`20,480 B`) +
///   `Q_ASC` (`2,560 B`) staged ONCE per layer, plus `2` full + `2` empty mbarriers (`32 B`),
///   `OFF_NEXT_VB`, and `OFF_PAIR_WIN`.
/// - Bank 1 (`22,528 B <= 24,576 B`): 2-stage TMA weight+scale ring Slots 0 & 1 (`2 * 9,216 = 18,432 B`)
///   + disjoint epilogue buffer `OFF_EP_EXT` (`16 * 64 * 4 = 4,096 B` at `[18,432..22,528)`).
/// - Single `m16n8k64` MMA computes ALL `16` rows in ONE instruction (`(g0,g1)`/`(u0,u1)` = rows `0..8`,
///   `(g2,g3)`/`(u2,u3)` = rows `8..16`; `0` extra MMAs, `0` extra weight loads, `0` extra acc GPRs).
/// - Adaptive `spk`: `spk=1` (`gx=10`) when `ng >= 37`, `spk=2` (`gx=20`) when `ng <= 36`
///   (`DENSE_TC_GU_OFF_B16 + 36 * 10 * 4,096 = 1,618,560 < 1,638,400`).
#[inline(always)]
unsafe fn run_s7c_verify_gu_unified_tma_b16(
    cx: &Ctx,
    mut args_u: u64,
    mut dt_u: u64,
    mut l_u: u32,
    mut tid_u: u32,
    mut live_u: u32,
    mut gen_u: u64,
    mut sm_s: u32,
) -> u32 {
    const OFF_A: u32 = 0; // 40 * 16 * 32 B = 20,480 B (`[ki][tok:0..16][32 B]`, stride 512 B)
    const OFF_SFA: u32 = 20_480; // 40 * 16 * 4 B = 2,560 B (`[ki][tok:0..16][4 B]`, stride 64 B)
    const OFF_MBAR: u32 = 23_040; // 2 * 8 B = 16 B (16 B aligned, TMA full mbarriers)
    const OFF_EMPTY_MBAR: u32 = 23_056; // 2 * 8 B = 16 B (16 B aligned, 8-warp empty-slot mbarriers)
    const OFF_NEXT_VB: u32 = 23_072; // 4 B
    const OFF_PAIR_WIN: u32 = 23_076; // 4 B
    const STAGE_BYTES: u32 = 9_216; // Bank 1 Slots 0 & 1 (`2 * 9,216 = 18,432 B`)
    const OFF_EP_EXT: u32 = 18_432; // Bank 1: 16 tok * 64 col * 4 B = 4,096 B (`[18,432..22,528)`)
    const _: () = assert!(
        OFF_A == 0
            && OFF_SFA == 20_480
            && OFF_MBAR == 23_040
            && OFF_MBAR % 16 == 0
            && OFF_EMPTY_MBAR == 23_056
            && OFF_EMPTY_MBAR % 8 == 0
            && 15 + (OFF_PAIR_WIN as usize) + 4 <= 24_576
            && 15 + (OFF_PAIR_WIN as usize) + 4 <= super::fused::ARENA_W_MOE_GU.1 * 4
            && (OFF_EP_EXT as usize) == 2 * (STAGE_BYTES as usize)
            && (OFF_EP_EXT as usize) + 4_096 <= 24_576
            && super::fused_st_moe_gateup::DENSE_TC_GU_OFF_B16 + 36 * 10 * 2 * 2_048 < 1_638_400,
        "S7C Verify TMA B16 moe_gu 2-stage SMEM or d_dense_part exceeded budget"
    );

    unsafe {
        ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+l") dt_u,
            inout("+r") l_u,
            inout("+r") tid_u,
            inout("+r") live_u,
            inout("+l") gen_u,
            inout("+r") sm_s,
            clobber("memory"),
        );
    }

    if live_u <= 8 || live_u > 16 {
        unsafe {
            ptx_asm!("trap;");
        }
    }

    let ext_s = shared::cvta_generic_to_shared_u32(cx.sh_ext_u8(0) as *const u8);

    // 1. Wait ONLY for 16-CTA compact `1x` `quant_shared` (`S7C_V_KEY_QUANT == gen_u`), then
    //    immediately stage `Q_A4`/`Q_ASC` (`<= 23.04 KB`) into Bank 0 overlapped with Track-A router.
    if tid_u == 0 {
        let nctr = ap_at::<u64>(args_u, S7C_V_NCTR_SLOT_GU);
        let qgen_p = nctr.add(super::fused_st_moe_gateup::S7C_V_KEY_QUANT * CTR_KEY_WORDS + 1);
        while super::ld_relaxed_gpu_u64(qgen_p as *const u64) != gen_u {}
    }
    unsafe {
        ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
    }

    let wid = tid_u >> 5;
    let lane = tid_u & 31;
    let a_ld_off = ((lane & 15) << 5) | ((lane >> 4) << 4);
    let b_ld_off_raw = ((lane & 7) << 5) | (((lane >> 3) & 1) << 4);
    let sfa_off_u = (((lane & 1) << 3) | (lane >> 2)) << 2;
    let sfb_off_u = (lane >> 2) << 2;
    let ar = lane >> 2;
    let ac = (lane & 3) << 1;

    macro_rules! slot_addr_gu16 {
        ($sl:expr) => {{
            let sl_a: u32 = $sl;
            if sl_a == 0 {
                ext_s
            } else {
                ext_s + STAGE_BYTES
            }
        }};
    }

    macro_rules! pull_q_gu16 {
        ($nv_lim:expr) => {{
            let nctr = ap_at::<u64>(args_u, S7C_V_NCTR_SLOT_GU);
            let q_p = nctr.add(super::fused_st_moe_gateup::S7C_V_KEY_Q_GU * CTR_KEY_WORDS);
            let v = atom_relaxed_u64_gu(q_p, 1) as u32;
            if (v as u64) + 1 == ($nv_lim as u64) + (super::fused::FUSED_CTAS as u64) {
                st_relaxed_gpu_u64_gu(q_p, 0);
            }
            v
        }};
    }

    macro_rules! launch_gu16_stage4 {
        ($slot:expr, $vb_t:expr, $stage_idx:expr, $spk1_v:expr, $half_st_v:expr, $ng_v:expr) => {{
            let vb_v: u32 = $vb_t;
            let st_i: u32 = $stage_idx;
            let sl_v: u32 = $slot;
            let (g_t, cb_t, kh_t) = if $spk1_v {
                let g0 = (vb_v * 52_429) >> 19; // vb_v / 10, exact for 0..81920
                (g0, vb_v - g0 * 10, 0u32)
            } else {
                let g0 = (vb_v * 26_215) >> 19; // vb_v / 20, exact for 0..43691
                let ox_t = vb_v - g0 * 20;
                (g0, ox_t >> 1, ox_t & 1)
            };
            let is_up_t = st_i >= ($half_st_v);
            let proj_t = if is_up_t { 1u32 } else { 0u32 };
            let loc_st = if is_up_t { st_i - ($half_st_v) } else { st_i };
            let ki_start = kh_t * 20 + (loc_st << 2);
            let m_cnt_t = *ap_at::<i32>(args_u, R_GC).add(g_t as usize) as u32;
            let ms0_t = *ap_at::<i32>(args_u, R_GS).add((g_t as usize) * 16) as u32;
            let exp_t = (*ap_at::<i32>(args_u, Q_SLOT).add(ms0_t as usize)).clamp(0, 511) as u32;
            let w4_p = (*ap_at::<u64>(args_u, Q_CODES).add(l_u as usize * 3 + proj_t as usize)
                as *const u8)
                .add(
                    (exp_t as usize) * 819_200
                        + (cb_t as usize) * (40 * 2_048)
                        + (ki_start as usize) * 2_048,
                );
            let ws_p = (*ap_at::<u64>(args_u, Q_SCALES).add(l_u as usize * 3 + proj_t as usize)
                as *const u8)
                .add(
                    (exp_t as usize) * 102_400
                        + (cb_t as usize) * (40 * 256)
                        + (ki_start as usize) * 256,
                );
            let dst_s = slot_addr_gu16!(sl_v);
            let bar_s = sm_s + OFF_MBAR + (sl_v << 3);
            let l2_pol = if m_cnt_t >= 2 {
                l2_policy_evict_last_gu()
            } else {
                l2_policy_evict_first_gu()
            };
            mbar_expect_tx_s_gu(bar_s, STAGE_BYTES);
            bulk_copy_1d_s_gu(dst_s, w4_p, bar_s, 8_192, l2_pol);
            bulk_copy_1d_s_gu(dst_s + 8_192, ws_p, bar_s, 1_024, l2_pol);
            if st_i == 0 {
                let wsc_t = ap_at::<u64>(args_u, Q_WSC).add(l_u as usize * 3);
                prefetch_l2_evict_last_gu((*wsc_t as *const u8).add((exp_t as usize) * 4));
                prefetch_l2_evict_last_gu((*wsc_t.add(1) as *const u8).add((exp_t as usize) * 4));
                if g_t + 1 < ($ng_v) {
                    prefetch_l2_gu(ap_at::<i32>(args_u, R_GC).add((g_t + 1) as usize) as *const u8);
                    prefetch_l2_gu(
                        ap_at::<i32>(args_u, R_GS).add(((g_t + 1) as usize) * 16) as *const u8,
                    );
                }
                if m_cnt_t >= 2 {
                    let ws_up_p = (*ap_at::<u64>(args_u, Q_SCALES).add(l_u as usize * 3 + 1)
                        as *const u8)
                        .add(
                            (exp_t as usize) * 102_400
                                + (cb_t as usize) * (40 * 256)
                                + (ki_start as usize) * 256,
                        );
                    prefetch_l2_evict_last_gu(ws_up_p);
                    prefetch_l2_evict_last_gu(ws_up_p.add(256));
                    prefetch_l2_evict_last_gu(ws_up_p.add(512));
                    prefetch_l2_evict_last_gu(ws_up_p.add(768));
                    if cb_t + 1 < 10 {
                        prefetch_l2_evict_last_gu(ws_p.add(40 * 256));
                        prefetch_l2_evict_last_gu(ws_up_p.add(40 * 256));
                    }
                }
            }
        }};
    }

    // 2. Stage `Q_A4`/`Q_ASC` (`live_u <= 16`) ONCE into Bank 0 BEFORE `V_KEY_ROUTER_GEN`, then
    //    tight-poll router and launch opening 2-stage (`18,432 B`) 1D TMA on `tid_u == 0`.
    {
        let a4_1x = ap_at::<u8>(args_u, Q_A4);
        let asc_1x = ap_at::<u8>(args_u, Q_ASC);
        let n_a = live_u * 80;
        let mut ia = tid_u;
        while ia < n_a {
            let tok = (ia * 6_554) >> 19; // ia / 80, exact for 0..16319
            let rem = ia - tok * 80;
            let ki_s = rem >> 1;
            let half_s = rem & 1;
            cp_async16_ca_s_gu(
                sm_s + OFF_A + (ki_s << 9) + (tok << 5) + (half_s << 4),
                a4_1x.add(((tok * 40 + ki_s) as usize) * 32 + (half_s as usize) * 16),
            );
            ia += 256;
        }
        let n_sf = live_u * 40;
        let mut isf = tid_u;
        while isf < n_sf {
            let tok = (isf * 1_639) >> 16; // isf / 40, exact for 0..2759
            let ki_s = isf - tok * 40;
            cp_async4_ca_s_gu(
                sm_s + OFF_SFA + (ki_s << 6) + (tok << 2),
                asc_1x.add(((tok * 40 + ki_s) as usize) * 4),
            );
            isf += 256;
        }
        cp_commit();
        if tid_u == 0 {
            mbar_init_s_gu(sm_s + OFF_MBAR, 1);
            mbar_init_s_gu(sm_s + OFF_MBAR + 8, 1);
            mbar_init_s_gu(sm_s + OFF_EMPTY_MBAR, 8);
            mbar_init_s_gu(sm_s + OFF_EMPTY_MBAR + 8, 8);
            fence_proxy_async_gu();
            let nctr = ap_at::<u64>(args_u, S7C_V_NCTR_SLOT_GU);
            let rgen_p = nctr.add(S7C_V_KEY_ROUTER_GEN_GU * CTR_KEY_WORDS + 1);
            while super::ld_relaxed_gpu_u64(rgen_p as *const u64) != gen_u {}
            unsafe {
                ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            }
            let ng0 = *ap_at::<i32>(args_u, R_NG) as u32;
            let spk1_0 = ng0 >= 37;
            let nv_gu_0 = ng0 * if spk1_0 { 10u32 } else { 20u32 };
            let half_st_0 = if spk1_0 { 10u32 } else { 5u32 };
            let vb0 = pull_q_gu16!(nv_gu_0);
            st_shared_u32(sm_s + OFF_NEXT_VB, vb0);
            if vb0 < nv_gu_0 {
                launch_gu16_stage4!(0u32, vb0, 0u32, spk1_0, half_st_0, ng0);
                launch_gu16_stage4!(1u32, vb0, 1u32, spk1_0, half_st_0, ng0);
            }
        }
        cp_wait(0);
        unsafe {
            ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
        }
    }

    let ng = *ap_at::<i32>(args_u, R_NG) as u32;
    let spk1 = ng >= 37;
    let gx_u = if spk1 { 10u32 } else { 20u32 };
    let nv_gu = ng * gx_u;
    let n_stages = if spk1 { 20u32 } else { 10u32 };
    let half_st = n_stages >> 1;

    let mut vb = ld_shared_u32(sm_s + OFF_NEXT_VB);
    let mut ring_slot = 0u32;
    let mut phase_mask = 0u32;
    while vb < nv_gu {
        let (g_idx, colblk, k_half) = if spk1 {
            let g0 = (vb * 52_429) >> 19;
            (g0, vb - g0 * 10, 0u32)
        } else {
            let g0 = (vb * 26_215) >> 19;
            let ox_pair = vb - g0 * 20;
            (g0, ox_pair >> 1, ox_pair & 1)
        };
        let k0 = k_half * 20;
        let pair_id = g_idx * 10 + colblk;

        let mut g0 = 0.0f32;
        let mut g1 = 0.0f32;
        let mut g2 = 0.0f32;
        let mut g3 = 0.0f32;
        let mut u0 = 0.0f32;
        let mut u1 = 0.0f32;
        let mut u2 = 0.0f32;
        let mut u3 = 0.0f32;

        // 3. 2-slot cross-`vb` 1D TMA ring (`20` stages for `spk=1`, `10` for `spk=2`), computing
        //    ALL `live_u <= 16` rows per `m16n8k64` instruction (weights loaded ONCE).
        let mut st = 0u32;
        while st < n_stages {
            unsafe {
                ptx_asm!("", inout("+r") st);
            }
            let slot = ring_slot;
            let phase = (phase_mask >> slot) & 1;
            mbar_wait_parity_s_gu(sm_s + OFF_MBAR + (slot << 3), phase);

            let st_s = slot_addr_gu16!(slot);
            let is_up = st >= half_st;
            let loc_st = if is_up { st - half_st } else { st };
            let ki_base = k0 + (loc_st << 2);
            let mut t = 0u32;
            while t < 4 {
                let cur_ki = ki_base + t;
                let a_addr = sm_s + OFF_A + (cur_ki << 9) + a_ld_off;
                let (a0, a1, a2, a3): (u32, u32, u32, u32);
                unsafe {
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                        out("=r") a0, out("=r") a1, out("=r") a2, out("=r") a3,
                        in("r") a_addr,
                    );
                }
                let sfa = ld_shared_u32(sm_s + OFF_SFA + (cur_ki << 6) + sfa_off_u);
                let b_addr = st_s + (t << 11) + (wid << 8) + b_ld_off_raw;
                let (b0, b1): (u32, u32);
                unsafe {
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                        out("=r") b0, out("=r") b1, in("r") b_addr,
                    );
                }
                let sfb = ld_shared_u32(st_s + 8_192 + (t << 8) + (wid << 5) + sfb_off_u);
                if !is_up {
                    unsafe {
                        ptx_asm!(
                            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
                            inout("+f") g0, inout("+f") g1, inout("+f") g2, inout("+f") g3,
                            in("r") a0, in("r") a1, in("r") a2, in("r") a3,
                            in("r") b0, in("r") b1,
                            in("r") sfa, in("h") 0u16, in("h") 0u16,
                            in("r") sfb, in("h") 0u16, in("h") 0u16,
                        );
                    }
                } else {
                    unsafe {
                        ptx_asm!(
                            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
                            inout("+f") u0, inout("+f") u1, inout("+f") u2, inout("+f") u3,
                            in("r") a0, in("r") a1, in("r") a2, in("r") a3,
                            in("r") b0, in("r") b1,
                            in("r") sfa, in("h") 0u16, in("h") 0u16,
                            in("r") sfb, in("h") 0u16, in("h") 0u16,
                        );
                    }
                }
                t += 1;
            }
            unsafe {
                ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
            }
            let empty_bar_s = sm_s + OFF_EMPTY_MBAR + (slot << 3);
            if lane == 0 {
                mbar_arrive_s_gu(empty_bar_s);
            }
            if tid_u == 0 {
                let nxt = st + 2;
                if nxt < n_stages {
                    mbar_wait_parity_s_gu(empty_bar_s, phase);
                    launch_gu16_stage4!(slot, vb, nxt, spk1, half_st, ng);
                } else if nxt == n_stages {
                    let nvb = pull_q_gu16!(nv_gu);
                    st_shared_u32(sm_s + OFF_NEXT_VB, nvb);
                    if nvb < nv_gu {
                        mbar_wait_parity_s_gu(empty_bar_s, phase);
                        launch_gu16_stage4!(slot, nvb, 0u32, spk1, half_st, ng);
                    }
                } else {
                    let nvb = ld_shared_u32(sm_s + OFF_NEXT_VB);
                    if nvb < nv_gu {
                        mbar_wait_parity_s_gu(empty_bar_s, phase);
                        launch_gu16_stage4!(slot, nvb, 1u32, spk1, half_st, ng);
                    }
                }
            }
            phase_mask ^= 1u32 << slot;
            ring_slot ^= 1u32;
            st += 1;
        }
        unsafe {
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }

        // 4. Epilogue SwiGLU -> Bank 1 `OFF_EP_EXT` (`[18,432..22,528)`, disjoint from TMA Slots 0..1).
        let next_vb = ld_shared_u32(sm_s + OFF_NEXT_VB);
        let col_w = (wid << 3) + ac;
        let do_quant = if spk1 {
            let ms0 = *ap_at::<i32>(args_u, R_GS).add((g_idx as usize) * 16) as u32;
            let exp_id = (*ap_at::<i32>(args_u, Q_SLOT).add(ms0 as usize)).clamp(0, 511) as u32;
            let wsc = ap_at::<u64>(args_u, Q_WSC).add(l_u as usize * 3);
            let wg_s = *(*wsc as *const f32).add(exp_id as usize);
            let wu_s = *(*wsc.add(1) as *const f32).add(exp_id as usize);
            if ar < live_u {
                let gv0 = g0 * wg_s;
                let mv0 = silu_tanh_gu(gv0) * (u0 * wu_s);
                let gv1 = g1 * wg_s;
                let mv1 = silu_tanh_gu(gv1) * (u1 * wu_s);
                let ep_off = ext_s + OFF_EP_EXT + (((ar << 6) + col_w) << 2);
                st_shared_f32_gu(ep_off, mv0);
                st_shared_f32_gu(ep_off + 4, mv1);
            }
            if ar + 8 < live_u {
                let gv2 = g2 * wg_s;
                let mv2 = gv2 * sigmoid(gv2) * (u2 * wu_s);
                let gv3 = g3 * wg_s;
                let mv3 = gv3 * sigmoid(gv3) * (u3 * wu_s);
                let ep_off = ext_s + OFF_EP_EXT + ((((ar + 8) << 6) + col_w) << 2);
                st_shared_f32_gu(ep_off, mv2);
                st_shared_f32_gu(ep_off + 4, mv3);
            }
            unsafe {
                ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            }
            true
        } else {
            let part_base = *((dt_u as *const u64).add(super::MG_D_DENSE_PART)) as *mut f32;
            let sl_base = super::fused_st_moe_gateup::DENSE_TC_GU_OFF_B16
                + ((pair_id * 2 + k_half) as usize) * 2_048;
            if ar < live_u {
                let sl_off = sl_base + ((ar << 6) + col_w) as usize;
                st_cg_v2_f32_gu(part_base.add(sl_off), g0, g1);
                st_cg_v2_f32_gu(part_base.add(sl_off + 1_024), u0, u1);
            }
            if ar + 8 < live_u {
                let sl_off = sl_base + (((ar + 8) << 6) + col_w) as usize;
                st_cg_v2_f32_gu(part_base.add(sl_off), g2, g3);
                st_cg_v2_f32_gu(part_base.add(sl_off + 1_024), u2, u3);
            }
            unsafe {
                ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            }
            if tid_u == 0 {
                let nctr = ap_at::<u64>(args_u, S7C_V_NCTR_SLOT_GU);
                let pair_off = (super::fused_st_moe_gateup::S7C_V_KEY_TC_GU_PAIR_BASE
                    + (pair_id as usize >> 1))
                    * CTR_KEY_WORDS
                    + ((pair_id as usize & 1) << 3);
                let pair_p = nctr.add(pair_off);
                let old = atom_release_u64_gu(pair_p, 1);
                let pwin = if old + 1 == 2 {
                    unsafe {
                        ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                    }
                    st_relaxed_gpu_u64_gu(pair_p, 0);
                    1u32
                } else {
                    0u32
                };
                st_shared_u32(sm_s + OFF_PAIR_WIN, pwin);
            }
            unsafe {
                ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            }
            if ld_shared_u32(sm_s + OFF_PAIR_WIN) != 0 {
                unsafe {
                    ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                }
                let ms0 = *ap_at::<i32>(args_u, R_GS).add((g_idx as usize) * 16) as u32;
                let exp_id = (*ap_at::<i32>(args_u, Q_SLOT).add(ms0 as usize)).clamp(0, 511) as u32;
                let wsc = ap_at::<u64>(args_u, Q_WSC).add(l_u as usize * 3);
                let wg_s = *(*wsc as *const f32).add(exp_id as usize);
                let wu_s = *(*wsc.add(1) as *const f32).add(exp_id as usize);
                let p_base = super::fused_st_moe_gateup::DENSE_TC_GU_OFF_B16
                    + ((pair_id * 2 + (k_half ^ 1)) as usize) * 2_048;
                if ar < live_u {
                    let p_off = p_base + ((ar << 6) + col_w) as usize;
                    let (pg0, pg1) = ld_cg_v2_f32_gu(part_base.add(p_off) as *const f32);
                    let (pu0, pu1) = ld_cg_v2_f32_gu(part_base.add(p_off + 1_024) as *const f32);
                    let gv0 = (g0 + pg0) * wg_s;
                    let mv0 = silu_tanh_gu(gv0) * ((u0 + pu0) * wu_s);
                    let gv1 = (g1 + pg1) * wg_s;
                    let mv1 = silu_tanh_gu(gv1) * ((u1 + pu1) * wu_s);
                    let ep_off = ext_s + OFF_EP_EXT + (((ar << 6) + col_w) << 2);
                    st_shared_f32_gu(ep_off, mv0);
                    st_shared_f32_gu(ep_off + 4, mv1);
                }
                if ar + 8 < live_u {
                    let p_off = p_base + (((ar + 8) << 6) + col_w) as usize;
                    let (pg2, pg3) = ld_cg_v2_f32_gu(part_base.add(p_off) as *const f32);
                    let (pu2, pu3) = ld_cg_v2_f32_gu(part_base.add(p_off + 1_024) as *const f32);
                    let gv2 = (g2 + pg2) * wg_s;
                    let mv2 = gv2 * sigmoid(gv2) * ((u2 + pu2) * wu_s);
                    let gv3 = (g3 + pg3) * wg_s;
                    let mv3 = gv3 * sigmoid(gv3) * ((u3 + pu3) * wu_s);
                    let ep_off = ext_s + OFF_EP_EXT + ((((ar + 8) << 6) + col_w) << 2);
                    st_shared_f32_gu(ep_off, mv2);
                    st_shared_f32_gu(ep_off + 4, mv3);
                }
                unsafe {
                    ptx_asm!("bar.sync 0, 256;", clobber("memory"));
                }
                true
            } else {
                false
            }
        };

        // 5. Shared half-warp NVFP4 quant -> `Q_A4D`/`Q_ASCD` + 10-arrival `exp_gen[g_idx]`.
        if do_quant {
            let mut ep_args = args_u;
            let mut ep_g = g_idx;
            let mut ep_cb = colblk;
            let mut ep_ext = ext_s;
            let mut ep_tid = tid_u;
            unsafe {
                ptx_asm!(
                    "",
                    inout("+l") ep_args,
                    inout("+r") ep_g,
                    inout("+r") ep_cb,
                    inout("+r") ep_ext,
                    inout("+r") ep_tid,
                    clobber("memory"),
                );
            }
            let ep_cnt = *ap_at::<i32>(ep_args, R_GC).add(ep_g as usize) as u32;
            if ep_cnt == 0 || ep_cnt > 16 {
                unsafe {
                    ptx_asm!("trap;");
                }
            }
            let n_blks = ep_cnt << 2;
            let hw = ep_tid >> 4;
            let sl = ep_tid & 15;
            let ep_lane = ep_tid & 31;
            let mut blk = hw;
            while blk < n_blks {
                let m = blk >> 2;
                let sub4 = blk & 3;
                let ms = *ap_at::<i32>(ep_args, R_GS).add((ep_g as usize) * 16 + m as usize) as u32;
                let m_row = (ms * 6_554) >> 16;
                let m_sel = (ms - m_row * 10) as usize;
                let mv = ld_shared_f32_gu(
                    ep_ext + OFF_EP_EXT + (((m_row << 6) + (sub4 << 4) + sl) << 2),
                );
                let a = absf(mv);
                let mut amax = if a > 0.0f32 { a } else { 0.0f32 };
                let p1 = shfl_bfly_f32_32(amax, 1);
                if p1 > amax {
                    amax = p1;
                }
                let p2 = shfl_bfly_f32_32(amax, 2);
                if p2 > amax {
                    amax = p2;
                }
                let p4 = shfl_bfly_f32_32(amax, 4);
                if p4 > amax {
                    amax = p4;
                }
                let p8 = shfl_bfly_f32_32(amax, 8);
                if p8 > amax {
                    amax = p8;
                }
                let sd = if amax == 0.0 {
                    0.5
                } else {
                    amax * (1.0f32 / 6.0f32)
                };
                let sb = enc_e4m3(sd);
                let sf = e4m3_to_f32(sb);
                let nib = super::fused_st_quant_shared::quant_nib_inv_hw(mv, sf);

                let nib_hi = shfl_idx_u32_32(nib, ep_lane ^ 1);
                let byte = (nib & 0xFu32) | ((nib_hi & 0xFu32) << 4);
                let byte_hi = shfl_idx_u32_32(byte, ep_lane ^ 2);
                let pair = byte | (byte_hi << 8);
                let pair_hi = shfl_idx_u32_32(pair, ep_lane ^ 4);
                let word32 = pair | (pair_hi << 16);
                let hi32 = shfl_idx_u32_32(word32, ep_lane ^ 8);

                if sl == 0 {
                    let ox_u = (ep_cb << 2) + sub4;
                    let a4d_ptr =
                        ap_row_at::<u8>(ep_args, Q_A4D, m_row, (NSEL * DN_KTILES * 32) as u64);
                    let packed64 = (word32 as u64) | ((hi32 as u64) << 32);
                    st_cg_u64_gu(
                        a4d_ptr.add((m_sel * 40 + ox_u as usize) * 8) as *mut u64,
                        packed64,
                    );
                    let ascd_ptr =
                        ap_row_at::<u8>(ep_args, Q_ASCD, m_row, (NSEL * DN_KTILES * 4) as u64);
                    st_cg_u8_gu(ascd_ptr.add(m_sel * 40 + ox_u as usize), sb);
                }
                blk += 16;
            }
            unsafe {
                ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            }

            if tid_u == 0 {
                let nctr = ap_at::<u64>(args_u, S7C_V_NCTR_SLOT_GU);
                let exp_off = (S7C_V_KEY_EXP_BASE_GU + (g_idx as usize >> 1)) * CTR_KEY_WORDS
                    + ((g_idx as usize & 1) << 3);
                let arr_p = nctr.add(exp_off);
                let old = atom_release_u64_gu(arr_p, 1);
                if old + 1 == 10 {
                    unsafe {
                        ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                    }
                    st_relaxed_gpu_u64_gu(arr_p, 0);
                    st_release_gpu_u64_gu(nctr.add(exp_off + 1), gen_u);
                    let all_arr_p = nctr.add(S7C_V_KEY_GU_ALL_GU * CTR_KEY_WORDS);
                    let old_e = atom_release_u64_gu(all_arr_p, 1);
                    let ng_u64 = *ap_at::<i32>(args_u, R_NG) as u64;
                    if old_e + 1 == ng_u64 {
                        unsafe {
                            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                        }
                        st_relaxed_gpu_u64_gu(all_arr_p, 0);
                        st_release_gpu_u64_gu(all_arr_p.add(1), gen_u);
                    }
                }
            }
        }

        vb = next_vb;
    }

    unsafe {
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    }
    if tid_u == 0 {
        mbar_inval_s_gu(sm_s + OFF_MBAR);
        mbar_inval_s_gu(sm_s + OFF_MBAR + 8);
        mbar_inval_s_gu(sm_s + OFF_EMPTY_MBAR);
        mbar_inval_s_gu(sm_s + OFF_EMPTY_MBAR + 8);
    }
    unsafe {
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    }
    gx_u
}

/// Wave-4 `M = 9..=16` `AKS_VERIFY_SIMT_0ULP=1` exact `SPK=8` `0-ULP` unified Verify `moe_gu`
/// (`gx = 40`): Bank 0 holds `Q_A4`/`Q_ASC` (`23,040 B`), Bank 1 holds `OFF_B_EXT` (`4,096 B`) +
/// `OFF_FOLD_EXT` (`10,240 B`, total `14,336 B <= 24,576 B`). Single `m16n8k64` computes all `16`
/// rows per loaded weight tile.
#[inline(always)]
unsafe fn run_s7c_verify_gu_unified_simt_b16(
    cx: &Ctx,
    mut args_u: u64,
    mut l_u: u32,
    mut r_cta_u: u32,
    mut tid_u: u32,
    mut live_u: u32,
    mut gen_u: u64,
    mut sm_s: u32,
) -> u32 {
    const OFF_A: u32 = 0; // 40 * 16 * 32 B = 20,480 B
    const OFF_SFA: u32 = 20_480; // 40 * 16 * 4 B = 2,560 B
    const OFF_B_EXT: u32 = 0; // Bank 1: 8 warps * 512 B = 4,096 B
    const OFF_FOLD_EXT: u32 = 4_096; // Bank 1: 5 slots * 2 proj * 16 tok * 16 col * 4 B = 10,240 B
    const _: () = assert!(
        OFF_A == 0
            && OFF_SFA == 20_480
            && 15 + (OFF_SFA as usize) + 2_560 <= 24_576
            && 15 + (OFF_SFA as usize) + 2_560 <= super::fused::ARENA_W_MOE_GU.1 * 4
            && OFF_B_EXT == 0
            && OFF_FOLD_EXT == 4_096
            && (OFF_FOLD_EXT as usize) + 10_240 <= 24_576,
        "S7E Verify SIMT B16 moe_gu SMEM exceeded 24,576 B per-bank budget"
    );

    unsafe {
        ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+r") l_u,
            inout("+r") r_cta_u,
            inout("+r") tid_u,
            inout("+r") live_u,
            inout("+l") gen_u,
            inout("+r") sm_s,
            clobber("memory"),
        );
    }

    if tid_u == 0 {
        let nctr = ap_at::<u64>(args_u, S7C_V_NCTR_SLOT_GU);
        let rgen_p = nctr.add(S7C_V_KEY_ROUTER_GEN_GU * CTR_KEY_WORDS + 1);
        while super::ld_relaxed_gpu_u64(rgen_p as *const u64) != gen_u {}
    }
    unsafe {
        ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
    }

    if live_u <= 8 || live_u > 16 {
        unsafe {
            ptx_asm!("trap;");
        }
    }

    let ext_s = shared::cvta_generic_to_shared_u32(cx.sh_ext_u8(0) as *const u8);
    let ng = *ap_at::<i32>(args_u, R_NG) as u32;
    let nv_gu = ng * 40;
    let wid = tid_u >> 5;
    let lane = tid_u & 31;
    let k_half = wid >> 2;
    let k0 = k_half * 20;
    let proj = (wid >> 1) & 1;
    let sub8 = wid & 1;
    let sub_t = lane >> 3;
    let ri = lane & 7;
    let warp_b_s = ext_s + OFF_B_EXT + (wid << 9);
    let c16 = ((lane >> 3) & 1) ^ ((ri >> 2) & 1);
    let b_ld_off = (ri << 5) | (c16 << 4);
    let a_ld_off = ((lane & 15) << 5) | ((lane >> 4) << 4);
    let sfa_off_u = (((lane & 1) << 3) | (lane >> 2)) << 2;
    let sfb_row = lane >> 2;
    let ar = lane >> 2;
    let ac = (lane & 3) << 1;

    // 2. Stage ALL `live_u <= 16` tokens' `Q_A4` + `Q_ASC` ONCE into Bank 0.
    {
        let a4_1x = ap_at::<u8>(args_u, Q_A4);
        let asc_1x = ap_at::<u8>(args_u, Q_ASC);
        let n_a = live_u * 80;
        let mut ia = tid_u;
        while ia < n_a {
            let tok = (ia * 6_554) >> 19; // ia / 80, exact for 0..16319
            let rem = ia - tok * 80;
            let ki_s = rem >> 1;
            let half_s = rem & 1;
            cp_async16_ca_s_gu(
                sm_s + OFF_A + (ki_s << 9) + (tok << 5) + (half_s << 4),
                a4_1x.add(((tok * 40 + ki_s) as usize) * 32 + (half_s as usize) * 16),
            );
            ia += 256;
        }
        let n_sf = live_u * 40;
        let mut isf = tid_u;
        while isf < n_sf {
            let tok = (isf * 1_639) >> 16; // isf / 40, exact for 0..2759
            let ki_s = isf - tok * 40;
            cp_async4_ca_s_gu(
                sm_s + OFF_SFA + (ki_s << 6) + (tok << 2),
                asc_1x.add(((tok * 40 + ki_s) as usize) * 4),
            );
            isf += 256;
        }
        cp_commit();
        if r_cta_u < nv_gu && (ri & 3) == 0 {
            let g0 = (r_cta_u * 13_108) >> 19;
            let ox0 = r_cta_u - g0 * 40;
            let cb0 = ox0 >> 2;
            let s4_0 = ox0 & 3;
            let m_cnt0 = *ap_at::<i32>(args_u, R_GC).add(g0 as usize) as u32;
            let ms0_0 = *ap_at::<i32>(args_u, R_GS).add((g0 as usize) * 16) as u32;
            let exp0 = (*ap_at::<i32>(args_u, Q_SLOT).add(ms0_0 as usize)).clamp(0, 511) as u32;
            let w4_0 = (*ap_at::<u64>(args_u, Q_CODES).add(l_u as usize * 3 + proj as usize)
                as *const u8)
                .add(
                    (exp0 as usize) * 819_200
                        + (cb0 as usize) * (40 * 2048)
                        + (s4_0 as usize) * 512
                        + (sub8 as usize) * 256
                        + (ri as usize) * 32
                        + ((k0 + sub_t) as usize) * 2048,
                );
            prefetch_l2_gu(w4_0);
            prefetch_l2_gu(w4_0.add(4 << 11));
            prefetch_l2_gu(w4_0.add(8 << 11));
            if ri == 0 {
                let ws_0 = (*ap_at::<u64>(args_u, Q_SCALES).add(l_u as usize * 3 + proj as usize)
                    as *const u8)
                    .add(
                        (exp0 as usize) * 102_400
                            + (cb0 as usize) * (40 * 256)
                            + (s4_0 as usize) * 64
                            + (sub8 as usize) * 32
                            + ((k0 + sub_t) as usize) * 256,
                    );
                if m_cnt0 >= 2 {
                    prefetch_l2_evict_last_gu(ws_0);
                    prefetch_l2_evict_last_gu(ws_0.add(4 << 8));
                    prefetch_l2_evict_last_gu(ws_0.add(8 << 8));
                } else {
                    prefetch_l2_gu(ws_0);
                    prefetch_l2_gu(ws_0.add(4 << 8));
                    prefetch_l2_gu(ws_0.add(8 << 8));
                }
            }
        }
        cp_wait(0);
        unsafe {
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }
    }

    let mut vb = r_cta_u;
    while vb < nv_gu {
        let g_idx = (vb * 13_108) >> 19; // vb / 40, exact for 0..16359
        let ox = vb - g_idx * 40;
        let colblk = ox >> 2;
        let sub4 = ox & 3;

        let m_cnt = *ap_at::<i32>(args_u, R_GC).add(g_idx as usize) as u32;
        let ms0 = *ap_at::<i32>(args_u, R_GS).add((g_idx as usize) * 16) as u32;
        let exp_id = (*ap_at::<i32>(args_u, Q_SLOT).add(ms0 as usize)).clamp(0, 511) as u32;

        let w4_raw = *ap_at::<u64>(args_u, Q_CODES).add(l_u as usize * 3 + proj as usize) as *const u8;
        let ws_raw = *ap_at::<u64>(args_u, Q_SCALES).add(l_u as usize * 3 + proj as usize) as *const u8;
        let w4_tile = w4_raw.add(
            (exp_id as usize) * 819_200
                + (colblk as usize) * (40 * 2048)
                + (sub4 as usize) * 512
                + (sub8 as usize) * 256
                + (ri as usize) * 32,
        );
        let ws_tile = ws_raw.add(
            (exp_id as usize) * 102_400
                + (colblk as usize) * (40 * 256)
                + (sub4 as usize) * 64
                + (sub8 as usize) * 32
                + (ri as usize) * 4,
        );

        macro_rules! load_vgu16_wave4 {
            ($wave_ki:expr) => {{
                let my_ki: u32 = ($wave_ki) + sub_t;
                let wp = w4_tile.add((my_ki as usize) << 11);
                let l2_pol = if m_cnt >= 2 {
                    l2_policy_evict_last_gu()
                } else {
                    l2_policy_evict_first_gu()
                };
                let cw = w_ldg_v4_u64_l2hint_gu(wp as *const u32, l2_pol);
                let sfb = ld_nc_u32_l2hint_gu(
                    ws_tile.add((my_ki as usize) << 8) as *const u32,
                    l2_pol,
                );
                (cw, sfb)
            }};
        }

        macro_rules! prefetch_vgu16_wave4_l2 {
            ($wave_ki:expr) => {{
                if (ri & 3) == 0 {
                    let my_ki: u32 = ($wave_ki) + sub_t;
                    let pw = w4_tile.add((my_ki as usize) << 11);
                    if m_cnt >= 2 {
                        prefetch_l2_evict_last_gu(pw);
                        if ri == 0 {
                            prefetch_l2_evict_last_gu(ws_tile.add((my_ki as usize) << 8));
                        }
                    } else {
                        prefetch_l2_gu(pw);
                        if ri == 0 {
                            prefetch_l2_gu(ws_tile.add((my_ki as usize) << 8));
                        }
                    }
                }
            }};
        }

        let (mut cw0, mut sfb0) = load_vgu16_wave4!(k0);
        let (mut cw1, mut sfb1) = load_vgu16_wave4!(k0 + 4);
        prefetch_vgu16_wave4_l2!(k0 + 8);
        prefetch_vgu16_wave4_l2!(k0 + 12);
        prefetch_vgu16_wave4_l2!(k0 + 16);

        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let mut fold0 = 0.0f32;
        let mut fold1 = 0.0f32;
        let mut fold2 = 0.0f32;
        let mut fold3 = 0.0f32;

        macro_rules! eval_vgu16_half {
            ($cur_ki:expr, $b_slot:expr, $sfb_lane_t:expr, $do_flush:expr, $slice_idx:expr, $reset_acc:tt) => {{
                let a_addr = sm_s + OFF_A + (($cur_ki) << 9) + a_ld_off;
                let a0: u32;
                let a1: u32;
                let a2: u32;
                let a3: u32;
                unsafe {
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                        out("=r") a0,
                        out("=r") a1,
                        out("=r") a2,
                        out("=r") a3,
                        in("r") a_addr,
                    );
                }
                let sfa = ld_shared_u32(sm_s + OFF_SFA + (($cur_ki) << 6) + sfa_off_u);
                let b_addr = warp_b_s + (($b_slot) << 8) + b_ld_off;
                let b0: u32;
                let b1: u32;
                unsafe {
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                        out("=r") b0,
                        out("=r") b1,
                        in("r") b_addr,
                    );
                }
                let sfb = shfl_idx_u32_32(sfb0, (($sfb_lane_t) << 3) | sfb_row);
                unsafe {
                    ptx_asm!(
                        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
                        inout("+f") acc0,
                        inout("+f") acc1,
                        inout("+f") acc2,
                        inout("+f") acc3,
                        in("r") a0,
                        in("r") a1,
                        in("r") a2,
                        in("r") a3,
                        in("r") b0,
                        in("r") b1,
                        in("r") sfa,
                        in("h") 0u16,
                        in("h") 0u16,
                        in("r") sfb,
                        in("h") 0u16,
                        in("h") 0u16,
                    );
                }
                if $do_flush {
                    if k_half == 0 {
                        fold0 += acc0;
                        fold1 += acc1;
                        fold2 += acc2;
                        fold3 += acc3;
                    } else {
                        let base_el = (((1u32 + ($slice_idx)) << 1) | proj) << 8;
                        if ar < live_u {
                            let f_off0 = ext_s
                                + OFF_FOLD_EXT
                                + ((base_el + (ar << 4) + (sub8 << 3) + ac) << 2);
                            st_shared_f32_gu(f_off0, acc0);
                            st_shared_f32_gu(f_off0 + 4, acc1);
                        }
                        if ar + 8 < live_u {
                            let f_off1 = ext_s
                                + OFF_FOLD_EXT
                                + ((base_el + ((ar + 8) << 4) + (sub8 << 3) + ac) << 2);
                            st_shared_f32_gu(f_off1, acc2);
                            st_shared_f32_gu(f_off1 + 4, acc3);
                        }
                    }
                    eval_vgu16_half!(@reset $reset_acc);
                }
            }};
            (@reset true) => {
                acc0 = 0.0f32;
                acc1 = 0.0f32;
                acc2 = 0.0f32;
                acc3 = 0.0f32;
            };
            (@reset false) => {};
        }

        // Wave 0: ki = k0 + 0..4
        store_gu_wave2_b(warp_b_s, lane, cw0, false);
        eval_vgu16_half!(k0, 0u32, 0u32, false, 0u32, false);
        eval_vgu16_half!(k0 + 1, 1u32, 1u32, false, 0u32, false);
        unsafe {
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        }
        store_gu_wave2_b(warp_b_s, lane, cw0, true);
        let (cw_n2, sfb_n2) = load_vgu16_wave4!(k0 + 8);
        eval_vgu16_half!(k0 + 2, 0u32, 2u32, false, 0u32, false);
        eval_vgu16_half!(k0 + 3, 1u32, 3u32, false, 0u32, false);
        unsafe {
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        }
        cw0 = cw1;
        sfb0 = sfb1;
        cw1 = cw_n2;
        sfb1 = sfb_n2;

        // Wave 1: ki = k0 + 4..8 (flush slice 0 at k0 + 4)
        store_gu_wave2_b(warp_b_s, lane, cw0, false);
        eval_vgu16_half!(k0 + 4, 0u32, 0u32, true, 0u32, true);
        eval_vgu16_half!(k0 + 5, 1u32, 1u32, false, 0u32, false);
        unsafe {
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        }
        store_gu_wave2_b(warp_b_s, lane, cw0, true);
        let (cw_n3, sfb_n3) = load_vgu16_wave4!(k0 + 12);
        eval_vgu16_half!(k0 + 6, 0u32, 2u32, false, 0u32, false);
        eval_vgu16_half!(k0 + 7, 1u32, 3u32, false, 0u32, false);
        unsafe {
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        }
        cw0 = cw1;
        sfb0 = sfb1;
        cw1 = cw_n3;
        sfb1 = sfb_n3;

        // Wave 2: ki = k0 + 8..12 (flush slice 1 at k0 + 9)
        store_gu_wave2_b(warp_b_s, lane, cw0, false);
        eval_vgu16_half!(k0 + 8, 0u32, 0u32, false, 0u32, false);
        eval_vgu16_half!(k0 + 9, 1u32, 1u32, true, 1u32, true);
        unsafe {
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        }
        store_gu_wave2_b(warp_b_s, lane, cw0, true);
        let (cw_n4, sfb_n4) = load_vgu16_wave4!(k0 + 16);
        eval_vgu16_half!(k0 + 10, 0u32, 2u32, false, 0u32, false);
        eval_vgu16_half!(k0 + 11, 1u32, 3u32, false, 0u32, false);
        unsafe {
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        }
        cw0 = cw1;
        sfb0 = sfb1;
        cw1 = cw_n4;
        sfb1 = sfb_n4;

        // Wave 3: ki = k0 + 12..16 (flush slice 2 at k0 + 14)
        store_gu_wave2_b(warp_b_s, lane, cw0, false);
        eval_vgu16_half!(k0 + 12, 0u32, 0u32, false, 0u32, false);
        eval_vgu16_half!(k0 + 13, 1u32, 1u32, false, 0u32, false);
        unsafe {
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        }
        store_gu_wave2_b(warp_b_s, lane, cw0, true);
        eval_vgu16_half!(k0 + 14, 0u32, 2u32, true, 2u32, true);
        eval_vgu16_half!(k0 + 15, 1u32, 3u32, false, 0u32, false);
        unsafe {
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        }
        cw0 = cw1;
        sfb0 = sfb1;

        // Wave 4: ki = k0 + 16..20 (flush slice 3 at k0 + 19)
        store_gu_wave2_b(warp_b_s, lane, cw0, false);
        eval_vgu16_half!(k0 + 16, 0u32, 0u32, false, 0u32, false);
        eval_vgu16_half!(k0 + 17, 1u32, 1u32, false, 0u32, false);
        unsafe {
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        }
        store_gu_wave2_b(warp_b_s, lane, cw0, true);
        eval_vgu16_half!(k0 + 18, 0u32, 2u32, false, 0u32, false);
        eval_vgu16_half!(k0 + 19, 1u32, 3u32, true, 3u32, false);
        unsafe {
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        }

        if k_half == 0 {
            let base_el = proj << 8;
            if ar < live_u {
                let f_off0 =
                    ext_s + OFF_FOLD_EXT + ((base_el + (ar << 4) + (sub8 << 3) + ac) << 2);
                st_shared_f32_gu(f_off0, fold0);
                st_shared_f32_gu(f_off0 + 4, fold1);
            }
            if ar + 8 < live_u {
                let f_off1 =
                    ext_s + OFF_FOLD_EXT + ((base_el + ((ar + 8) << 4) + (sub8 << 3) + ac) << 2);
                st_shared_f32_gu(f_off1, fold2);
                st_shared_f32_gu(f_off1 + 4, fold3);
            }
        }

        let next_vb = vb + 376;
        if next_vb < nv_gu && (ri & 3) == 0 {
            let ng_idx = (next_vb * 13_108) >> 19;
            let nox = next_vb - ng_idx * 40;
            let ncb = nox >> 2;
            let ns4 = nox & 3;
            let nm_cnt = *ap_at::<i32>(args_u, R_GC).add(ng_idx as usize) as u32;
            let nms0 = *ap_at::<i32>(args_u, R_GS).add((ng_idx as usize) * 16) as u32;
            let nexp = (*ap_at::<i32>(args_u, Q_SLOT).add(nms0 as usize)).clamp(0, 511) as u32;
            let nw4 = (*ap_at::<u64>(args_u, Q_CODES).add(l_u as usize * 3 + proj as usize)
                as *const u8)
                .add(
                    (nexp as usize) * 819_200
                        + (ncb as usize) * (40 * 2048)
                        + (ns4 as usize) * 512
                        + (sub8 as usize) * 256
                        + (ri as usize) * 32
                        + ((k0 + sub_t) as usize) * 2048,
                );
            if nm_cnt >= 2 {
                prefetch_l2_evict_last_gu(nw4);
                prefetch_l2_evict_last_gu(nw4.add(4 << 11));
                prefetch_l2_evict_last_gu(nw4.add(8 << 11));
            } else {
                prefetch_l2_gu(nw4);
                prefetch_l2_gu(nw4.add(4 << 11));
                prefetch_l2_gu(nw4.add(8 << 11));
            }
            if ri == 0 {
                let nws = (*ap_at::<u64>(args_u, Q_SCALES).add(l_u as usize * 3 + proj as usize)
                    as *const u8)
                    .add(
                        (nexp as usize) * 102_400
                            + (ncb as usize) * (40 * 256)
                            + (ns4 as usize) * 64
                            + (sub8 as usize) * 32
                            + ((k0 + sub_t) as usize) * 256,
                    );
                if nm_cnt >= 2 {
                    prefetch_l2_evict_last_gu(nws);
                    prefetch_l2_evict_last_gu(nws.add(4 << 8));
                    prefetch_l2_evict_last_gu(nws.add(8 << 8));
                } else {
                    prefetch_l2_gu(nws);
                    prefetch_l2_gu(nws.add(4 << 8));
                    prefetch_l2_gu(nws.add(8 << 8));
                }
            }
        }

        unsafe {
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }

        // 5. Opaque lifetime fence + 8-warp parallel exact ascending `((((fold_lo+s4)+s5)+s6)+s7)`
        //    SwiGLU + NVFP4 epilogue (`m += 8` covers all `ep_cnt <= 16`).
        let mut ep_args = args_u;
        let mut ep_l = l_u;
        let mut ep_g = g_idx;
        let mut ep_ox = ox;
        let mut ep_exp = exp_id;
        let mut ep_ext = ext_s;
        let mut ep_tid = tid_u;
        unsafe {
            ptx_asm!(
                "",
                inout("+l") ep_args,
                inout("+r") ep_l,
                inout("+r") ep_g,
                inout("+r") ep_ox,
                inout("+r") ep_exp,
                inout("+r") ep_ext,
                inout("+r") ep_tid,
                clobber("memory"),
            );
        }
        let ep_cnt = *ap_at::<i32>(ep_args, R_GC).add(ep_g as usize) as u32;
        if ep_cnt == 0 || ep_cnt > 16 {
            unsafe {
                ptx_asm!("trap;");
            }
        }
        let col = ep_tid & 31;
        let mut m = ep_tid >> 5;
        while m < ep_cnt {
            let ms = *ap_at::<i32>(ep_args, R_GS).add((ep_g as usize) * 16 + m as usize) as u32;
            let m_row = (ms * 6_554) >> 16;
            let m_sel = (ms - m_row * 10) as usize;
            let bg = ep_ext + OFF_FOLD_EXT + (((m_row << 4) + (col & 15)) << 2);
            let bu = bg + 1_024;

            let mut xg = ld_shared_f32_gu(bg);
            xg += ld_shared_f32_gu(bg + 2_048);
            xg += ld_shared_f32_gu(bg + 4_096);
            xg += ld_shared_f32_gu(bg + 6_144);
            xg += ld_shared_f32_gu(bg + 8_192);

            let mut xu = ld_shared_f32_gu(bu);
            xu += ld_shared_f32_gu(bu + 2_048);
            xu += ld_shared_f32_gu(bu + 4_096);
            xu += ld_shared_f32_gu(bu + 6_144);
            xu += ld_shared_f32_gu(bu + 8_192);

            let wsc = ap_at::<u64>(ep_args, Q_WSC).add(ep_l as usize * 3);
            let wg_s = *(*wsc as *const f32).add(ep_exp as usize);
            let wu_s = *(*wsc.add(1) as *const f32).add(ep_exp as usize);

            let gv = xg * wg_s;
            let mv = gv * sigmoid(gv) * (xu * wu_s);
            let a = absf(mv);
            let mut amax = if a > 0.0f32 { a } else { 0.0f32 };
            let p1 = shfl_bfly_f32_32(amax, 1);
            if p1 > amax {
                amax = p1;
            }
            let p2 = shfl_bfly_f32_32(amax, 2);
            if p2 > amax {
                amax = p2;
            }
            let p4 = shfl_bfly_f32_32(amax, 4);
            if p4 > amax {
                amax = p4;
            }
            let p8 = shfl_bfly_f32_32(amax, 8);
            if p8 > amax {
                amax = p8;
            }
            let sd = if amax == 0.0 { 0.5 } else { amax / 6.0 };
            let sb = enc_e4m3(sd);
            let sf = e4m3_to_f32(sb);
            let nib = super::fused_st_quant_shared::quant_nib_inv_hw(mv, sf);

            let nib_hi = shfl_idx_u32_32(nib, col ^ 1);
            let byte = (nib & 0xFu32) | ((nib_hi & 0xFu32) << 4);
            let byte_hi = shfl_idx_u32_32(byte, col ^ 2);
            let pair = byte | (byte_hi << 8);
            let pair_hi = shfl_idx_u32_32(pair, col ^ 4);
            let word32 = pair | (pair_hi << 16);
            let hi32 = shfl_idx_u32_32(word32, 8);

            if col == 0 {
                let a4d_ptr = ap_row_at::<u8>(ep_args, Q_A4D, m_row, (NSEL * DN_KTILES * 32) as u64);
                let packed64 = (word32 as u64) | ((hi32 as u64) << 32);
                st_cg_u64_gu(
                    a4d_ptr.add((m_sel * 40 + ep_ox as usize) * 8) as *mut u64,
                    packed64,
                );
                let ascd_ptr =
                    ap_row_at::<u8>(ep_args, Q_ASCD, m_row, (NSEL * DN_KTILES * 4) as u64);
                st_cg_u8_gu(ascd_ptr.add(m_sel * 40 + ep_ox as usize), sb);
            }
            m += 8;
        }
        unsafe {
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }

        if tid_u == 0 {
            let nctr = ap_at::<u64>(args_u, S7C_V_NCTR_SLOT_GU);
            let exp_off = (S7C_V_KEY_EXP_BASE_GU + (g_idx as usize >> 1)) * CTR_KEY_WORDS
                + ((g_idx as usize & 1) << 3);
            let arr_p = nctr.add(exp_off);
            let old = atom_release_u64_gu(arr_p, 1);
            if old + 1 == 40 {
                unsafe {
                    ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                }
                st_relaxed_gpu_u64_gu(arr_p, 0);
                st_release_gpu_u64_gu(nctr.add(exp_off + 1), gen_u);
                let all_arr_p = nctr.add(S7C_V_KEY_GU_ALL_GU * CTR_KEY_WORDS);
                let old_e = atom_release_u64_gu(all_arr_p, 1);
                let ng_u64 = *ap_at::<i32>(args_u, R_NG) as u64;
                if old_e + 1 == ng_u64 {
                    unsafe {
                        ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                    }
                    st_relaxed_gpu_u64_gu(all_arr_p, 0);
                    st_release_gpu_u64_gu(all_arr_p.add(1), gen_u);
                }
            }
        }

        vb += 376;
    }
    40u32
}

#[inline(always)]
pub(crate) unsafe fn run_s7c_verify_gu_unified_cap<const MAX_M: u32>(
    cx: &Ctx,
    l: u32,
    r_cta: u32,
    live_rows: u32,
    v_gen: u64,
) -> u32 {
    const OFF_A: u32 = 32; // 40 * 8 * 32 B = 10,240 B (`[ki][tok][32 B]`, staged ONCE per layer)
    const OFF_SFA: u32 = 10_272; // 40 * 8 * 4 B = 1,280 B (`[ki][tok][4 B]`, staged ONCE per layer)
    const OFF_B: u32 = 11_552; // 8 warps * 512 B = 4,096 B (16 B aligned)
    const OFF_FOLD: u32 = 15_648; // 5 slots * 2 proj * 8 tok * 16 col * 4 B = 5,120 B
    const _: () = assert!(
        OFF_A == 32
            && OFF_SFA == 10_272
            && OFF_B == 11_552
            && OFF_B % 16 == 0
            && OFF_FOLD == 15_648
            && OFF_FOLD % 16 == 0
            && 15 + (OFF_FOLD as usize) + 5_120 <= 24_576
            && 15 + (OFF_FOLD as usize) + 5_120 <= super::fused::ARENA_W_MOE_GU.1 * 4,
        "S7E Verify moe_gu SMEM exceeded 24,576 B budget"
    );

    let sm0_s = shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
    let mut sm_s = (sm0_s + 15) & !15;
    let mut args_u = cx.args;
    let mut dt_u = cx.dt;
    let mut l_u = l;
    let mut r_cta_u = r_cta;
    let mut tid_u = cx.tid as u32;
    let mut live_u = live_rows;
    let mut gen_u = v_gen;
    unsafe {
        ptx_asm!(
            "",
            inout("+r") sm_s,
            inout("+l") args_u,
            inout("+l") dt_u,
            inout("+r") l_u,
            inout("+r") r_cta_u,
            inout("+r") tid_u,
            inout("+r") live_u,
            inout("+l") gen_u,
            clobber("memory"),
        );
    }

    let simt_0ulp = (super::arg_u64(args_u, super::fused_st_moe_gateup::P_GU_FLAGS)
        & super::fused_st_moe_gateup::P_GU_FLAG_VERIFY_SIMT_0ULP)
        != 0;
    let has_dense = dt_u != 0 && *((dt_u as *const u64).add(super::MG_D_DENSE_PART)) != 0;
    let sc_ptr = ap_at::<u64>(args_u, Q_SCALES);
    let sc16_ok = (((*sc_ptr.add(l_u as usize * 3)) | (*sc_ptr.add(l_u as usize * 3 + 1))) & 15) == 0;
    if !simt_0ulp && has_dense && sc16_ok {
        if MAX_M <= 8 || live_u <= 8 {
            return run_s7c_verify_gu_unified_tma(cx, args_u, dt_u, l_u, tid_u, live_u, gen_u, sm_s);
        }
        return run_s7c_verify_gu_unified_tma_b16(cx, args_u, dt_u, l_u, tid_u, live_u, gen_u, sm_s);
    }
    if MAX_M > 8 && live_u > 8 {
        return run_s7c_verify_gu_unified_simt_b16(
            cx, args_u, l_u, r_cta_u, tid_u, live_u, gen_u, sm_s,
        );
    }

    // 1. Wait for Track-A 1-CTA router + compact `1x` `quant_shared` (`V_KEY_ROUTER_GEN == v_gen`).
    if tid_u == 0 {
        let nctr = ap_at::<u64>(args_u, S7C_V_NCTR_SLOT_GU);
        let rgen_p = nctr.add(S7C_V_KEY_ROUTER_GEN_GU * CTR_KEY_WORDS + 1);
        while super::ld_relaxed_gpu_u64(rgen_p as *const u64) != gen_u {}
    }
    unsafe {
        ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
    }

    if live_u == 0 || live_u > 8 {
        unsafe {
            ptx_asm!("trap;");
        }
    }

    let ng = *ap_at::<i32>(args_u, R_NG) as u32;
    let nv_gu = ng * 40;
    let wid = tid_u >> 5;
    let lane = tid_u & 31;
    let k_half = wid >> 2; // 0: ki 0..20 (slices 0..4), 1: ki 20..40 (slices 4..8)
    let k0 = k_half * 20;
    let proj = (wid >> 1) & 1; // 0: Gate, 1: Up
    let sub8 = wid & 1; // 0: cols 0..8, 1: cols 8..16
    let sub_t = lane >> 3; // 0..4 (4 consecutive ki tiles per wave)
    let ri = lane & 7; // 0..8
    let warp_b_s = sm_s + OFF_B + (wid << 9);
    let c16 = ((lane >> 3) & 1) ^ ((ri >> 2) & 1);
    let b_ld_off = (ri << 5) | (c16 << 4);
    let a_ld_off = ((lane & 7) << 5) | ((lane >> 4) << 4);
    let sfa_off_u = (lane >> 2) << 2;
    let sfb_row = lane >> 2;
    let ar = lane >> 2;
    let ac = (lane & 3) << 1;

    // 2. Stage ALL `live_u <= 8` tokens' `Q_A4` (`<= 10,240 B`) + `Q_ASC` (`<= 1,280 B`) ONCE into
    //    `OFF_A`/`OFF_SFA` (immutable across every `vb`!), overlapped with opening `vb = r_cta_u` L2
    //    weight prefetch (`Waves 0..2 = 55.3 KB/SM`).
    {
        let a4_1x = ap_at::<u8>(args_u, Q_A4);
        let asc_1x = ap_at::<u8>(args_u, Q_ASC);
        let n_a = live_u * 80;
        let mut ia = tid_u;
        while ia < n_a {
            let tok = (ia * 820) >> 16; // ia / 80, exact for 0..640
            let rem = ia - tok * 80;
            let ki_s = rem >> 1;
            let half_s = rem & 1;
            cp_async16_ca_s_gu(
                sm_s + OFF_A + (ki_s << 8) + (tok << 5) + (half_s << 4),
                a4_1x.add(((tok * 40 + ki_s) as usize) * 32 + (half_s as usize) * 16),
            );
            ia += 256;
        }
        let n_sf = live_u * 40;
        let mut isf = tid_u;
        while isf < n_sf {
            let tok = (isf * 1_639) >> 16; // isf / 40, exact for 0..320
            let ki_s = isf - tok * 40;
            cp_async4_ca_s_gu(
                sm_s + OFF_SFA + (ki_s << 5) + (tok << 2),
                asc_1x.add(((tok * 40 + ki_s) as usize) * 4),
            );
            isf += 256;
        }
        cp_commit();
        if r_cta_u < nv_gu && (ri & 3) == 0 {
            let g0 = (r_cta_u * 13_108) >> 19;
            let ox0 = r_cta_u - g0 * 40;
            let cb0 = ox0 >> 2;
            let s4_0 = ox0 & 3;
            let m_cnt0 = *ap_at::<i32>(args_u, R_GC).add(g0 as usize) as u32;
            let ms0_0 = *ap_at::<i32>(args_u, R_GS).add((g0 as usize) * 16) as u32;
            let exp0 = (*ap_at::<i32>(args_u, Q_SLOT).add(ms0_0 as usize)).clamp(0, 511) as u32;
            let w4_0 = (*ap_at::<u64>(args_u, Q_CODES).add(l_u as usize * 3 + proj as usize)
                as *const u8)
                .add(
                    (exp0 as usize) * 819_200
                        + (cb0 as usize) * (40 * 2048)
                        + (s4_0 as usize) * 512
                        + (sub8 as usize) * 256
                        + (ri as usize) * 32
                        + ((k0 + sub_t) as usize) * 2048,
                );
            prefetch_l2_gu(w4_0);
            prefetch_l2_gu(w4_0.add(4 << 11));
            prefetch_l2_gu(w4_0.add(8 << 11));
            if ri == 0 {
                let ws_0 = (*ap_at::<u64>(args_u, Q_SCALES).add(l_u as usize * 3 + proj as usize)
                    as *const u8)
                    .add(
                        (exp0 as usize) * 102_400
                            + (cb0 as usize) * (40 * 256)
                            + (s4_0 as usize) * 64
                            + (sub8 as usize) * 32
                            + ((k0 + sub_t) as usize) * 256,
                    );
                if m_cnt0 >= 2 {
                    prefetch_l2_evict_last_gu(ws_0);
                    prefetch_l2_evict_last_gu(ws_0.add(4 << 8));
                    prefetch_l2_evict_last_gu(ws_0.add(8 << 8));
                } else {
                    prefetch_l2_gu(ws_0);
                    prefetch_l2_gu(ws_0.add(4 << 8));
                    prefetch_l2_gu(ws_0.add(8 << 8));
                }
            }
        }
        cp_wait(0);
        unsafe {
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }
    }

    let mut vb = r_cta_u;
    while vb < nv_gu {
        let g_idx = (vb * 13_108) >> 19; // vb / 40, exact for 0..3200
        let ox = vb - g_idx * 40;
        let colblk = ox >> 2;
        let sub4 = ox & 3;

        // 3. L1-cached Phase-1 metadata + immediate full-tile weight flight (`0` pre-MMA `bar.sync`).
        let m_cnt = *ap_at::<i32>(args_u, R_GC).add(g_idx as usize) as u32;
        let ms0 = *ap_at::<i32>(args_u, R_GS).add((g_idx as usize) * 16) as u32;
        let exp_id = (*ap_at::<i32>(args_u, Q_SLOT).add(ms0 as usize)).clamp(0, 511) as u32;

        let w4_raw = *ap_at::<u64>(args_u, Q_CODES).add(l_u as usize * 3 + proj as usize) as *const u8;
        let ws_raw = *ap_at::<u64>(args_u, Q_SCALES).add(l_u as usize * 3 + proj as usize) as *const u8;
        let w4_tile = w4_raw.add(
            (exp_id as usize) * 819_200
                + (colblk as usize) * (40 * 2048)
                + (sub4 as usize) * 512
                + (sub8 as usize) * 256
                + (ri as usize) * 32,
        );
        let ws_tile = ws_raw.add(
            (exp_id as usize) * 102_400
                + (colblk as usize) * (40 * 256)
                + (sub4 as usize) * 64
                + (sub8 as usize) * 32
                + (ri as usize) * 4,
        );

        macro_rules! load_vgu_wave4 {
            ($wave_ki:expr) => {{
                let my_ki: u32 = ($wave_ki) + sub_t;
                let wp = w4_tile.add((my_ki as usize) << 11);
                let l2_pol = if m_cnt >= 2 {
                    l2_policy_evict_last_gu()
                } else {
                    l2_policy_evict_first_gu()
                };
                let cw = w_ldg_v4_u64_l2hint_gu(wp as *const u32, l2_pol);
                let sfb = ld_nc_u32_l2hint_gu(
                    ws_tile.add((my_ki as usize) << 8) as *const u32,
                    l2_pol,
                );
                (cw, sfb)
            }};
        }

        macro_rules! prefetch_vgu_wave4_l2 {
            ($wave_ki:expr) => {{
                if (ri & 3) == 0 {
                    let my_ki: u32 = ($wave_ki) + sub_t;
                    let pw = w4_tile.add((my_ki as usize) << 11);
                    if m_cnt >= 2 {
                        prefetch_l2_evict_last_gu(pw);
                        if ri == 0 {
                            prefetch_l2_evict_last_gu(ws_tile.add((my_ki as usize) << 8));
                        }
                    } else {
                        prefetch_l2_gu(pw);
                        if ri == 0 {
                            prefetch_l2_gu(ws_tile.add((my_ki as usize) << 8));
                        }
                    }
                }
            }};
        }

        let (mut cw0, mut sfb0) = load_vgu_wave4!(k0);
        let (mut cw1, mut sfb1) = load_vgu_wave4!(k0 + 4);
        prefetch_vgu_wave4_l2!(k0 + 8);
        prefetch_vgu_wave4_l2!(k0 + 12);
        prefetch_vgu_wave4_l2!(k0 + 16);

        // 4. Explicit 5-wave Depth=3 `ki = k0..k0+20` (`0` CTA `bar.sync`s, `0` dead `sub_i` branches):
        //    `k_half == 0` folds `(((0+s0)+s1)+s2)+s3` into slot 0; `k_half == 1` flushes
        //    individual `s4..s7` into disjoint `OFF_FOLD` slots `1..5` (`tok = ar < live_u`).
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let mut fold0 = 0.0f32;
        let mut fold1 = 0.0f32;

        macro_rules! eval_vgu_half {
            ($cur_ki:expr, $b_slot:expr, $sfb_lane_t:expr, $do_flush:expr, $slice_idx:expr, $reset_acc:tt) => {{
                let a_addr = sm_s + OFF_A + (($cur_ki) << 8) + a_ld_off;
                let a0: u32;
                let a1: u32;
                let a2: u32;
                let a3: u32;
                unsafe {
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                        out("=r") a0,
                        out("=r") a1,
                        out("=r") a2,
                        out("=r") a3,
                        in("r") a_addr,
                    );
                }
                let sfa = ld_shared_u32(sm_s + OFF_SFA + (($cur_ki) << 5) + sfa_off_u);
                let b_addr = warp_b_s + (($b_slot) << 8) + b_ld_off;
                let b0: u32;
                let b1: u32;
                unsafe {
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                        out("=r") b0,
                        out("=r") b1,
                        in("r") b_addr,
                    );
                }
                let sfb = shfl_idx_u32_32(sfb0, (($sfb_lane_t) << 3) | sfb_row);
                unsafe {
                    ptx_asm!(
                        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
                        inout("+f") acc0,
                        inout("+f") acc1,
                        inout("+f") acc2,
                        inout("+f") acc3,
                        in("r") a0,
                        in("r") a1,
                        in("r") a2,
                        in("r") a3,
                        in("r") b0,
                        in("r") b1,
                        in("r") sfa,
                        in("h") 0u16,
                        in("h") 0u16,
                        in("r") sfb,
                        in("h") 0u16,
                        in("h") 0u16,
                    );
                }
                if $do_flush {
                    if k_half == 0 {
                        fold0 += acc0;
                        fold1 += acc1;
                    } else if ar < live_u {
                        let f_off = sm_s
                            + OFF_FOLD
                            + ((((((1u32 + ($slice_idx)) << 1) | proj) << 7)
                                + (ar << 4)
                                + (sub8 << 3)
                                + ac)
                                << 2);
                        st_shared_f32_gu(f_off, acc0);
                        st_shared_f32_gu(f_off + 4, acc1);
                    }
                    eval_vgu_half!(@reset $reset_acc);
                }
            }};
            (@reset true) => {
                acc0 = 0.0f32;
                acc1 = 0.0f32;
                acc2 = 0.0f32;
                acc3 = 0.0f32;
            };
            (@reset false) => {};
        }

        // Wave 0: ki = k0 + 0..4
        store_gu_wave2_b(warp_b_s, lane, cw0, false);
        eval_vgu_half!(k0, 0u32, 0u32, false, 0u32, false);
        eval_vgu_half!(k0 + 1, 1u32, 1u32, false, 0u32, false);
        unsafe {
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        }
        store_gu_wave2_b(warp_b_s, lane, cw0, true);
        let (cw_n2, sfb_n2) = load_vgu_wave4!(k0 + 8);
        eval_vgu_half!(k0 + 2, 0u32, 2u32, false, 0u32, false);
        eval_vgu_half!(k0 + 3, 1u32, 3u32, false, 0u32, false);
        unsafe {
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        }
        cw0 = cw1;
        sfb0 = sfb1;
        cw1 = cw_n2;
        sfb1 = sfb_n2;

        // Wave 1: ki = k0 + 4..8 (flush slice 0 at k0 + 4)
        store_gu_wave2_b(warp_b_s, lane, cw0, false);
        eval_vgu_half!(k0 + 4, 0u32, 0u32, true, 0u32, true);
        eval_vgu_half!(k0 + 5, 1u32, 1u32, false, 0u32, false);
        unsafe {
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        }
        store_gu_wave2_b(warp_b_s, lane, cw0, true);
        let (cw_n3, sfb_n3) = load_vgu_wave4!(k0 + 12);
        eval_vgu_half!(k0 + 6, 0u32, 2u32, false, 0u32, false);
        eval_vgu_half!(k0 + 7, 1u32, 3u32, false, 0u32, false);
        unsafe {
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        }
        cw0 = cw1;
        sfb0 = sfb1;
        cw1 = cw_n3;
        sfb1 = sfb_n3;

        // Wave 2: ki = k0 + 8..12 (flush slice 1 at k0 + 9)
        store_gu_wave2_b(warp_b_s, lane, cw0, false);
        eval_vgu_half!(k0 + 8, 0u32, 0u32, false, 0u32, false);
        eval_vgu_half!(k0 + 9, 1u32, 1u32, true, 1u32, true);
        unsafe {
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        }
        store_gu_wave2_b(warp_b_s, lane, cw0, true);
        let (cw_n4, sfb_n4) = load_vgu_wave4!(k0 + 16);
        eval_vgu_half!(k0 + 10, 0u32, 2u32, false, 0u32, false);
        eval_vgu_half!(k0 + 11, 1u32, 3u32, false, 0u32, false);
        unsafe {
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        }
        cw0 = cw1;
        sfb0 = sfb1;
        cw1 = cw_n4;
        sfb1 = sfb_n4;

        // Wave 3: ki = k0 + 12..16 (flush slice 2 at k0 + 14)
        store_gu_wave2_b(warp_b_s, lane, cw0, false);
        eval_vgu_half!(k0 + 12, 0u32, 0u32, false, 0u32, false);
        eval_vgu_half!(k0 + 13, 1u32, 1u32, false, 0u32, false);
        unsafe {
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        }
        store_gu_wave2_b(warp_b_s, lane, cw0, true);
        eval_vgu_half!(k0 + 14, 0u32, 2u32, true, 2u32, true);
        eval_vgu_half!(k0 + 15, 1u32, 3u32, false, 0u32, false);
        unsafe {
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        }
        cw0 = cw1;
        sfb0 = sfb1;

        // Wave 4: ki = k0 + 16..20 (flush slice 3 at k0 + 19)
        store_gu_wave2_b(warp_b_s, lane, cw0, false);
        eval_vgu_half!(k0 + 16, 0u32, 0u32, false, 0u32, false);
        eval_vgu_half!(k0 + 17, 1u32, 1u32, false, 0u32, false);
        unsafe {
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        }
        store_gu_wave2_b(warp_b_s, lane, cw0, true);
        eval_vgu_half!(k0 + 18, 0u32, 2u32, false, 0u32, false);
        eval_vgu_half!(k0 + 19, 1u32, 3u32, true, 3u32, false);
        unsafe {
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        }

        if k_half == 0 && ar < live_u {
            let f_off = sm_s
                + OFF_FOLD
                + (((proj << 7) + (ar << 4) + (sub8 << 3) + ac) << 2);
            st_shared_f32_gu(f_off, fold0);
            st_shared_f32_gu(f_off + 4, fold1);
        }

        // Zero-GPR cross-`vb` (`vb + 376`) Waves `0..2` (`55.3 KB/SM`) L2 prefetch BEFORE epilogue
        // (`cw0/cw1/acc/fold` all dead -> overlaps next tile's GDDR7 RTT behind epilogue + `exp_arr`).
        let next_vb = vb + 376;
        if next_vb < nv_gu && (ri & 3) == 0 {
            let ng_idx = (next_vb * 13_108) >> 19;
            let nox = next_vb - ng_idx * 40;
            let ncb = nox >> 2;
            let ns4 = nox & 3;
            let nm_cnt = *ap_at::<i32>(args_u, R_GC).add(ng_idx as usize) as u32;
            let nms0 = *ap_at::<i32>(args_u, R_GS).add((ng_idx as usize) * 16) as u32;
            let nexp = (*ap_at::<i32>(args_u, Q_SLOT).add(nms0 as usize)).clamp(0, 511) as u32;
            let nw4 = (*ap_at::<u64>(args_u, Q_CODES).add(l_u as usize * 3 + proj as usize)
                as *const u8)
                .add(
                    (nexp as usize) * 819_200
                        + (ncb as usize) * (40 * 2048)
                        + (ns4 as usize) * 512
                        + (sub8 as usize) * 256
                        + (ri as usize) * 32
                        + ((k0 + sub_t) as usize) * 2048,
                );
            if nm_cnt >= 2 {
                prefetch_l2_evict_last_gu(nw4);
                prefetch_l2_evict_last_gu(nw4.add(4 << 11));
                prefetch_l2_evict_last_gu(nw4.add(8 << 11));
            } else {
                prefetch_l2_gu(nw4);
                prefetch_l2_gu(nw4.add(4 << 11));
                prefetch_l2_gu(nw4.add(8 << 11));
            }
            if ri == 0 {
                let nws = (*ap_at::<u64>(args_u, Q_SCALES).add(l_u as usize * 3 + proj as usize)
                    as *const u8)
                    .add(
                        (nexp as usize) * 102_400
                            + (ncb as usize) * (40 * 256)
                            + (ns4 as usize) * 64
                            + (sub8 as usize) * 32
                            + ((k0 + sub_t) as usize) * 256,
                    );
                if nm_cnt >= 2 {
                    prefetch_l2_evict_last_gu(nws);
                    prefetch_l2_evict_last_gu(nws.add(4 << 8));
                    prefetch_l2_evict_last_gu(nws.add(8 << 8));
                } else {
                    prefetch_l2_gu(nws);
                    prefetch_l2_gu(nws.add(4 << 8));
                    prefetch_l2_gu(nws.add(8 << 8));
                }
            }
        }

        unsafe {
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }

        // 5. Opaque lifetime fence + 8-warp parallel exact ascending `((((fold_lo+s4)+s5)+s6)+s7)`
        //    SwiGLU + NVFP4 epilogue (`1` warp per active row `m < ep_cnt`, `16` lanes per `col`).
        let mut ep_args = args_u;
        let mut ep_l = l_u;
        let mut ep_g = g_idx;
        let mut ep_ox = ox;
        let mut ep_exp = exp_id;
        let mut ep_sm = sm_s;
        let mut ep_tid = tid_u;
        unsafe {
            ptx_asm!(
                "",
                inout("+l") ep_args,
                inout("+r") ep_l,
                inout("+r") ep_g,
                inout("+r") ep_ox,
                inout("+r") ep_exp,
                inout("+r") ep_sm,
                inout("+r") ep_tid,
                clobber("memory"),
            );
        }
        let ep_cnt = *ap_at::<i32>(ep_args, R_GC).add(ep_g as usize) as u32;
        if ep_cnt == 0 || ep_cnt > 8 {
            unsafe {
                ptx_asm!("trap;");
            }
        }
        let m = ep_tid >> 5;
        let col = ep_tid & 31;
        if m < ep_cnt {
            let ms = *ap_at::<i32>(ep_args, R_GS).add((ep_g as usize) * 16 + m as usize) as u32;
            let m_row = (ms * 6_554) >> 16;
            let m_sel = (ms - m_row * 10) as usize;
            let bg = ep_sm + OFF_FOLD + (((m_row << 4) + (col & 15)) << 2);
            let bu = bg + 512;

            let mut xg = ld_shared_f32_gu(bg);
            xg += ld_shared_f32_gu(bg + 1024);
            xg += ld_shared_f32_gu(bg + 2048);
            xg += ld_shared_f32_gu(bg + 3072);
            xg += ld_shared_f32_gu(bg + 4096);

            let mut xu = ld_shared_f32_gu(bu);
            xu += ld_shared_f32_gu(bu + 1024);
            xu += ld_shared_f32_gu(bu + 2048);
            xu += ld_shared_f32_gu(bu + 3072);
            xu += ld_shared_f32_gu(bu + 4096);

            let wsc = ap_at::<u64>(ep_args, Q_WSC).add(ep_l as usize * 3);
            let wg_s = *(*wsc as *const f32).add(ep_exp as usize);
            let wu_s = *(*wsc.add(1) as *const f32).add(ep_exp as usize);

            let gv = xg * wg_s;
            let mv = gv * sigmoid(gv) * (xu * wu_s);
            let a = absf(mv);
            let mut amax = if a > 0.0f32 { a } else { 0.0f32 };
            let p1 = shfl_bfly_f32_32(amax, 1);
            if p1 > amax {
                amax = p1;
            }
            let p2 = shfl_bfly_f32_32(amax, 2);
            if p2 > amax {
                amax = p2;
            }
            let p4 = shfl_bfly_f32_32(amax, 4);
            if p4 > amax {
                amax = p4;
            }
            let p8 = shfl_bfly_f32_32(amax, 8);
            if p8 > amax {
                amax = p8;
            }
            let sd = if amax == 0.0 { 0.5 } else { amax / 6.0 };
            let sb = enc_e4m3(sd);
            let sf = e4m3_to_f32(sb);
            let nib = super::fused_st_quant_shared::quant_nib_inv_hw(mv, sf);

            let nib_hi = shfl_idx_u32_32(nib, col ^ 1);
            let byte = (nib & 0xFu32) | ((nib_hi & 0xFu32) << 4);
            let byte_hi = shfl_idx_u32_32(byte, col ^ 2);
            let pair = byte | (byte_hi << 8);
            let pair_hi = shfl_idx_u32_32(pair, col ^ 4);
            let word32 = pair | (pair_hi << 16);
            let hi32 = shfl_idx_u32_32(word32, 8);

            if col == 0 {
                let a4d_ptr = ap_row_at::<u8>(ep_args, Q_A4D, m_row, (NSEL * DN_KTILES * 32) as u64);
                let packed64 = (word32 as u64) | ((hi32 as u64) << 32);
                st_cg_u64_gu(
                    a4d_ptr.add((m_sel * 40 + ep_ox as usize) * 8) as *mut u64,
                    packed64,
                );
                let ascd_ptr =
                    ap_row_at::<u8>(ep_args, Q_ASCD, m_row, (NSEL * DN_KTILES * 4) as u64);
                st_cg_u8_gu(ascd_ptr.add(m_sel * 40 + ep_ox as usize), sb);
            }
        }
        unsafe {
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }

        // 6. Per-expert arrival (`40` CTAs/expert -> publishes `exp_gen[g_idx] = v_gen`),
        //    plus layer-wide `V_KEY_GU_ALL` (`ng` experts -> `key 643 +1 = v_gen`) so `moe_down`
        //    acquires once and skips per-`vb` `exp_gen` poll + `bar.sync` + `CCTL.IVALL`.
        if tid_u == 0 {
            let nctr = ap_at::<u64>(args_u, S7C_V_NCTR_SLOT_GU);
            let exp_off = (S7C_V_KEY_EXP_BASE_GU + (g_idx as usize >> 1)) * CTR_KEY_WORDS
                + ((g_idx as usize & 1) << 3);
            let arr_p = nctr.add(exp_off);
            let old = atom_release_u64_gu(arr_p, 1);
            if old + 1 == 40 {
                unsafe {
                    ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                }
                st_relaxed_gpu_u64_gu(arr_p, 0);
                st_release_gpu_u64_gu(nctr.add(exp_off + 1), gen_u);
                let all_arr_p = nctr.add(S7C_V_KEY_GU_ALL_GU * CTR_KEY_WORDS);
                let old_e = atom_release_u64_gu(all_arr_p, 1);
                let ng_u64 = *ap_at::<i32>(args_u, R_NG) as u64;
                if old_e + 1 == ng_u64 {
                    unsafe {
                        ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                    }
                    st_relaxed_gpu_u64_gu(all_arr_p, 0);
                    st_release_gpu_u64_gu(all_arr_p.add(1), gen_u);
                }
            }
        }

        vb += 376;
    }
    40u32
}

/// Prefill twin (`rows == PRE_W` or `VERIFY_W` when routed via `run_pre`).
#[inline(always)]
pub unsafe fn run_pre(cx: &Ctx, l: u32) {
    run_multi_row::<true>(cx, l, 0);
}

/// Narrow (`W <= 16`) prefill/batch-decode twin: statically DCEs wide-`W` BM64/BM128 TMA TC paths.
#[inline(always)]
pub unsafe fn run_pre_narrow(cx: &Ctx, l: u32) {
    run_multi_row::<false>(cx, l, 0);
}

/// `M <= 8` speculative verify entry (`VERIFY_W = 8`). Uses union-major grouping when
/// `live_rows == rows && USE_UNION_PRE`, or `live_rows`-masked selection-major when `live_rows < rows`.
/// Statically DCEs wide-`W` BM64/BM128 TMA TC paths (`VERIFY_W = 8 <= 16`).
#[inline(always)]
pub(crate) unsafe fn run_verify(cx: &Ctx, l: u32, live_rows: u32) {
    run_multi_row::<false>(cx, l, live_rows);
}

// ===========================================================================
// Wide-`W` (`W = 1..=1024`) Grouped NVFP4 MoE GU Tensor Core (`T1-GU-64x64` &
// `T1-GU-128x32`): descriptor-free 1D TMA (`UBLKCP.S.G`) + mbarrier ring +
// 0-SMEM in-register fused Gate+Up SwiGLU & NVFP4 requant -> contiguous `a4d_grp`.
// ===========================================================================

#[inline(always)]
unsafe fn mbar_init_gu(bar: *mut u8, count: u32) {
    let a = shared::cvta_generic_to_shared_u32(bar as *const u8);
    ptx_asm!(
        "mbarrier.init.shared::cta.b64 [%0], %1;",
        in("r") a,
        in("r") count,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn mbar_inval_gu(bar: *mut u8) {
    let a = shared::cvta_generic_to_shared_u32(bar as *const u8);
    ptx_asm!("mbarrier.inval.shared::cta.b64 [%0];", in("r") a, clobber("memory"));
}

#[inline(always)]
unsafe fn fence_proxy_async_gu() {
    ptx_asm!("fence.proxy.async.shared::cta;", clobber("memory"));
}

#[inline(always)]
unsafe fn mbar_expect_tx_gu(bar: *mut u8, tx: u32) {
    let a = shared::cvta_generic_to_shared_u32(bar as *const u8);
    let _state: u64;
    ptx_asm!(
        "mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;",
        out("=l") _state,
        in("r") a,
        in("r") tx,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn mbar_wait_parity_gu(bar: *const u8, parity: u32) {
    let a = shared::cvta_generic_to_shared_u32(bar);
    loop {
        let done: u32;
        ptx_asm!(
            "{ .reg .pred %%p0; mbarrier.try_wait.parity.shared::cta.b64 %%p0, [%1], %2; selp.b32 %0, 1, 0, %%p0; }",
            out("=r") done,
            in("r") a,
            in("r") parity,
            clobber("memory"),
        );
        if done != 0 {
            break;
        }
    }
}

#[inline(always)]
unsafe fn bulk_copy_1d_gu(
    dst: *mut u8,
    src: *const u8,
    mbar: *mut u8,
    bytes: u32,
    l2_pol: u64,
) {
    let d = shared::cvta_generic_to_shared_u32(dst as *const u8);
    let b = shared::cvta_generic_to_shared_u32(mbar as *const u8);
    ptx_asm!(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;",
        in("r") d,
        in("l") src,
        in("r") bytes,
        in("r") b,
        in("l") l2_pol,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn st_v2_u64_global(p: *mut u64, lo: u64, hi: u64) {
    ptx_asm!(
        "st.global.v2.u64 [%2], {%0,%1};",
        in("l") lo,
        in("l") hi,
        in("l") p,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn mma_m16n8k64_loaded_a(
    a0: u32,
    a1: u32,
    a2: u32,
    a3: u32,
    sfa: u32,
    c_b: *const u8,
    c_fb: *const u8,
    lane: i32,
    acc0: &mut f32,
    acc1: &mut f32,
    acc2: &mut f32,
    acc3: &mut f32,
) {
    let b_addr = shared::cvta_generic_to_shared_u32(c_b.add(ld_off_b(lane) as usize));
    let b0: u32;
    let b1: u32;
    ptx_asm!(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
        out("=r") b0,
        out("=r") b1,
        in("r") b_addr,
    );
    let sfb = core::ptr::read_unaligned(c_fb.add(sfb_off(lane) as usize) as *const u32);
    ptx_asm!(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
        inout("+f") *acc0,
        inout("+f") *acc1,
        inout("+f") *acc2,
        inout("+f") *acc3,
        in("r") a0,
        in("r") a1,
        in("r") a2,
        in("r") a3,
        in("r") b0,
        in("r") b1,
        in("r") sfa,
        in("h") 0u16,
        in("h") 0u16,
        in("r") sfb,
        in("h") 0u16,
        in("h") 0u16,
    );
}

/// 0-SMEM in-register fused SwiGLU + 16-element NVFP4 micro-block quantizer across 1 quad
/// (`4` lanes sharing `ar = lane >> 2`, holding `n8_0.{c0,c1}` = cols `{2q, 2q+1}` and
/// `n8_1.{c0,c1}` = cols `{8+2q, 9+2q}`). Produces exact byte-ordered `(u64, u8)` for cols `0..15`.
#[inline(always)]
unsafe fn swiglu_quant_n16_row(
    g0: f32,
    g1: f32,
    g2: f32,
    g3: f32,
    u0: f32,
    u1: f32,
    u2: f32,
    u3: f32,
    wg_s: f32,
    wu_s: f32,
    lane: i32,
) -> (u64, u8) {
    let gv0 = g0 * wg_s;
    let m0 = gv0 * sigmoid(gv0) * (u0 * wu_s);
    let gv1 = g1 * wg_s;
    let m1 = gv1 * sigmoid(gv1) * (u1 * wu_s);
    let gv2 = g2 * wg_s;
    let m2 = gv2 * sigmoid(gv2) * (u2 * wu_s);
    let gv3 = g3 * wg_s;
    let m3 = gv3 * sigmoid(gv3) * (u3 * wu_s);

    let mut amax = 0.0f32;
    let a0 = absf(m0);
    if a0 > amax {
        amax = a0;
    }
    let a1 = absf(m1);
    if a1 > amax {
        amax = a1;
    }
    let a2 = absf(m2);
    if a2 > amax {
        amax = a2;
    }
    let a3 = absf(m3);
    if a3 > amax {
        amax = a3;
    }
    let p1 = shfl_bfly_f32_32(amax, 1);
    if p1 > amax {
        amax = p1;
    }
    let p2 = shfl_bfly_f32_32(amax, 2);
    if p2 > amax {
        amax = p2;
    }
    let sd = if amax == 0.0 {
        0.5
    } else {
        amax * (1.0f32 / 6.0f32)
    };
    let sb = enc_e4m3(sd);
    let sf = e4m3_to_f32(sb);
    let pair = super::fused_st_quant_shared::quant_pair4_inv_hw(m0, m1, m2, m3, sf);
    let base_lane = (lane & !3) as u32;
    let w0 = shfl_idx_u32_32(pair, base_lane);
    let w1 = shfl_idx_u32_32(pair, base_lane + 1);
    let w2 = shfl_idx_u32_32(pair, base_lane + 2);
    let w3 = shfl_idx_u32_32(pair, base_lane + 3);
    let lo32 = (w0 & 0xFF) | ((w1 & 0xFF) << 8) | ((w2 & 0xFF) << 16) | ((w3 & 0xFF) << 24);
    let hi32 = ((w0 >> 8) & 0xFF)
        | (((w1 >> 8) & 0xFF) << 8)
        | (((w2 >> 8) & 0xFF) << 16)
        | (((w3 >> 8) & 0xFF) << 24);
    ((lo32 as u64) | ((hi32 as u64) << 32), sb)
}

#[inline(always)]
unsafe fn stage_wide_gu<const BM: usize, const NS_W: usize>(
    args_u: u64,
    k_iters: usize,
    tok1x: bool,
    tma_en: bool,
    tid: usize,
    st_ptr: *mut u8,
    mbar_s: *mut u8,
    meta_ptr: *mut u8,
    vb_p: u32,
    ki_p: usize,
) {
    const GX_64: usize = 10;
    let ptr_cache = meta_ptr.add(32) as *const u64;
    let pf_tma = meta_ptr.add(96) as *mut u64;
    let pf_tok = meta_ptr.add(128) as *mut u32;
    let evict_last_ptr = meta_ptr.add(128 + BM * 4) as *const u64;

    let d_a = st_ptr;
    let d_fa = st_ptr.add(BM * 32);
    let d_bg = st_ptr.add(BM * 36);
    let d_sbg = d_bg.add(2048);
    let d_bu = d_bg.add(2304);
    let d_sbu = d_bg.add(4352);

    let w4g = *ptr_cache.add(0) as *const u8;
    let w4u = *ptr_cache.add(1) as *const u8;
    let sg = *ptr_cache.add(2) as *const u8;
    let su = *ptr_cache.add(3) as *const u8;

    if tma_en {
        if tid == 0 {
            let (w_base, s_base, l2_pol, is_hot) = if ki_p == 0 {
                let tiles = ap_at::<super::fused_st_moe_router::TileDesc>(args_u, R_GS);
                let g_idx = (vb_p as usize) / GX_64;
                let colblk = (vb_p as usize) % GX_64;
                let td = *tiles.add(g_idx);
                let exp = td.expert as usize;
                // Wave-8 P0: only tag `evict_last` when a subsequent M-tile of the SAME expert
                // will reuse these weights (`td.expert == tiles[g_idx + 1].expert`).
                let ng_u = *ap_at::<i32>(args_u, R_NG) as usize;
                let hot = g_idx + 1 < ng_u && (*tiles.add(g_idx + 1)).expert == td.expert;
                let pol = if hot {
                    *evict_last_ptr
                } else {
                    *ptr_cache.add(6)
                };
                let expert_w_stride = (GRID.0 as usize * 64) * (k_iters * 32);
                let expert_s_stride = (GRID.0 as usize * 64) * (k_iters * 4);
                let wb = exp * expert_w_stride + colblk * k_iters * 2048;
                let sb = exp * expert_s_stride + colblk * k_iters * 256;
                *pf_tma.add(0) = wb as u64;
                *pf_tma.add(1) = sb as u64;
                *pf_tma.add(2) = pol;
                *pf_tma.add(3) = if hot { 1u64 } else { 0u64 };
                (wb, sb, pol, hot)
            } else {
                (
                    *pf_tma.add(0) as usize,
                    *pf_tma.add(1) as usize,
                    *pf_tma.add(2),
                    *pf_tma.add(3) != 0,
                )
            };
            let w_off = w_base + ki_p * 2048;
            let s_off = s_base + ki_p * 256;
            mbar_expect_tx_gu(mbar_s, 2048 + 256 + 2048 + 256);
            bulk_copy_1d_gu(d_bg, w4g.add(w_off), mbar_s, 2048, l2_pol);
            bulk_copy_1d_gu(d_sbg, sg.add(s_off), mbar_s, 256, l2_pol);
            bulk_copy_1d_gu(d_bu, w4u.add(w_off), mbar_s, 2048, l2_pol);
            bulk_copy_1d_gu(d_sbu, su.add(s_off), mbar_s, 256, l2_pol);
            if ki_p == 0 && k_iters > 2 {
                let s_pf = s_base + 512;
                if is_hot {
                    prefetch_l2_evict_last_gu(sg.add(s_pf));
                    prefetch_l2_evict_last_gu(sg.add(s_pf + 128));
                    prefetch_l2_evict_last_gu(su.add(s_pf));
                    prefetch_l2_evict_last_gu(su.add(s_pf + 128));
                } else {
                    prefetch_l2_gu(sg.add(s_pf));
                    prefetch_l2_gu(sg.add(s_pf + 128));
                    prefetch_l2_gu(su.add(s_pf));
                    prefetch_l2_gu(su.add(s_pf + 128));
                }
            }
        } else if ki_p >= NS_W - 1 && ki_p + 2 < k_iters && tid >= 128 && tid < 164 {
            let w_pf = *pf_tma.add(0) as usize + (ki_p + 2) * 2048;
            let s_pf = *pf_tma.add(1) as usize + (ki_p + 2) * 256;
            let is_hot = *pf_tma.add(3) != 0;
            let t2 = tid - 128;
            let p = if t2 < 16 {
                w4g.add(w_pf + t2 * 128)
            } else if t2 < 32 {
                w4u.add(w_pf + (t2 - 16) * 128)
            } else if t2 < 34 {
                sg.add(s_pf + (t2 - 32) * 128)
            } else {
                su.add(s_pf + (t2 - 34) * 128)
            };
            if is_hot {
                prefetch_l2_evict_last_gu(p);
            } else {
                prefetch_l2_gu(p);
            }
        }
    } else {
        let tiles = ap_at::<super::fused_st_moe_router::TileDesc>(args_u, R_GS);
        let g_idx = (vb_p as usize) / GX_64;
        let colblk = (vb_p as usize) % GX_64;
        let exp = (*tiles.add(g_idx)).expert as usize;
        let expert_w_stride = (GRID.0 as usize * 64) * (k_iters * 32);
        let expert_s_stride = (GRID.0 as usize * 64) * (k_iters * 4);
        let w_off = exp * expert_w_stride + (colblk * k_iters + ki_p) * 2048;
        let s_off = exp * expert_s_stride + (colblk * k_iters + ki_p) * 256;
        if tid < 128 {
            cp_async16(d_bg.add(tid * 16), w4g.add(w_off + tid * 16));
            if tid < 16 {
                cp_async16(d_sbg.add(tid * 16), sg.add(s_off + tid * 16));
            }
        } else {
            let t2 = tid - 128;
            cp_async16(d_bu.add(t2 * 16), w4u.add(w_off + t2 * 16));
            if t2 < 16 {
                cp_async16(d_sbu.add(t2 * 16), su.add(s_off + t2 * 16));
            }
        }
    }

    if tid < BM {
        let tok_packed = if ki_p == 0 {
            let tiles = ap_at::<super::fused_st_moe_router::TileDesc>(args_u, R_GS);
            let td = *tiles.add((vb_p as usize) / GX_64);
            let v = if tid < td.cnt as usize {
                let mu_ms = *ptr_cache.add(7) as *const i32;
                let ms = *mu_ms.add(td.ms_off as usize + tid) as u32;
                let tok = (ms * 52_429) >> 19;
                if tok1x {
                    tok
                } else {
                    (tok << 4) | (ms - tok * 10)
                }
            } else {
                0xFFFF_FFFFu32
            };
            *pf_tok.add(tid) = v;
            v
        } else {
            *pf_tok.add(tid)
        };
        if tok_packed != 0xFFFF_FFFFu32 {
            let swz = ((tid >> 2) & 1) << 4;
            if tok1x {
                let a4_base = *ptr_cache.add(4) as *const u8;
                let asc_base = *ptr_cache.add(5) as *const u8;
                let dkey = (tok_packed as usize) * k_iters + ki_p;
                cp_async16(d_a.add(tid * 32 + swz), a4_base.add(dkey * 32));
                cp_async16(d_a.add(tid * 32 + (swz ^ 16)), a4_base.add(dkey * 32 + 16));
                cp_async4_ca_gu(d_fa.add(tid * 4), asc_base.add(dkey * 4));
            } else {
                let tok = tok_packed >> 4;
                let sel = (tok_packed & 15) as usize;
                let a4_row_bytes = (NSEL * k_iters * 32) as u64;
                let asc_row_bytes = (NSEL * k_iters * 4) as u64;
                let a_ptr = ap_row_at::<u8>(args_u, Q_A4, tok, a4_row_bytes);
                let asc_ptr = ap_row_at::<u8>(args_u, Q_ASC, tok, asc_row_bytes);
                let off_k = sel * k_iters + ki_p;
                cp_async16(d_a.add(tid * 32 + swz), a_ptr.add(off_k * 32));
                cp_async16(d_a.add(tid * 32 + (swz ^ 16)), a_ptr.add(off_k * 32 + 16));
                cp_async4_ca_gu(d_fa.add(tid * 4), asc_ptr.add(off_k * 4));
            }
        } else {
            *(d_fa as *mut u32).add(tid) = 0;
        }
    }
}

/// `T1-GU-32x64` (`BM = 32, BN = 64, BK = 64, NS = 4`, `23,432 B <= 24,576 B`, `WM = 2, WN = 4`,
/// `16` acc regs, `0` spills): skewed-route medium-prefill (`64 <= rows <= 512`) tile keeping all
/// 8 warps active across `2x4` `(16x16)` sub-tiles with 4-stage TMA overlap.
#[inline(always)]
unsafe fn run_pre_wide_bm32(
    cx: &Ctx,
    mut args_u: u64,
    mut bx_u: u32,
    mut tid_u: u32,
    mut l_u: u32,
    mut rows_u: u32,
) {
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") rows_u,
        clobber("memory"),
    );
    const BM: usize = 32;
    const NS_W: usize = 4;
    const STAGE_W: usize = BM * 36 + 4608; // 5,760 B
    const MBAR_OFF_W: usize = NS_W * STAGE_W; // 23,040 B
    const GX_64: u32 = 10;
    const _: () = assert!(
        MBAR_OFF_W + 128 + BM * 4 + 8 + 128 <= super::fused::ARENA_WIRED_MAX * 4
            && STAGE_W % 128 == 0
            && MBAR_OFF_W % 128 == 0
    );

    let q_wf = super::arg_u64(args_u, Q_WIDE_FLAGS);
    let mut flags_u: u32 = if q_wf != 0 {
        ((q_wf >> 2) & 7) as u32
    } else {
        0b111u32
    };

    let sm0 = cx.sh_f32(0) as usize;
    let sm = ((sm0 + 127) & !127) as *mut u8;
    let meta_ptr = sm.add(MBAR_OFF_W);
    if tid_u == 0 {
        if (flags_u & 4) != 0 {
            let mut s = 0usize;
            while s < NS_W {
                mbar_init_gu(meta_ptr.add(s * 8), 1);
                s += 1;
            }
            fence_proxy_async_gu();
        }
        let ptr_cache = meta_ptr.add(32) as *mut u64;
        let codes = ap_at::<u64>(args_u, Q_CODES);
        let scales = ap_at::<u64>(args_u, Q_SCALES);
        let a4_1x = super::arg_u64(args_u, QS_A4_1X);
        let asc_1x = super::arg_u64(args_u, QS_ASC_1X);
        *ptr_cache.add(0) = *codes.add(l_u as usize * 3);
        *ptr_cache.add(1) = *codes.add(l_u as usize * 3 + 1);
        *ptr_cache.add(2) = *scales.add(l_u as usize * 3);
        *ptr_cache.add(3) = *scales.add(l_u as usize * 3 + 1);
        *ptr_cache.add(4) = if a4_1x != 0 {
            a4_1x
        } else {
            super::arg_u64(args_u, Q_A4)
        };
        *ptr_cache.add(5) = if asc_1x != 0 {
            asc_1x
        } else {
            super::arg_u64(args_u, Q_ASC)
        };
        *ptr_cache.add(6) = l2_policy_evict_first_gu();
        *ptr_cache.add(7) = super::arg_u64(args_u, R_MS);
        *(meta_ptr.add(128 + BM * 4) as *mut u64) = l2_policy_evict_last_gu();
    }
    thread::sync_threads();

    let ng = *ap_at::<i32>(args_u, R_NG) as u32;
    let k_iters = (super::arg_u64(args_u, Q_K) as usize) / 64;
    let k_iters_u = k_iters as u32;
    let nv_u = ng * GX_64;
    let fused_ctas = super::fused::FUSED_CTAS as u32;

    let mut vb = bx_u;
    let mut step = 0u32;
    let mut pf_vb = vb;
    let mut pf_step = 0u32;
    let mut wr_slot = 0usize;
    let mut rd_slot = 0usize;
    let mut rd_phase = 0u32;
    let mut cnt_cur = 0usize;

    let mut pf = 0usize;
    while pf < NS_W - 1 {
        if pf_vb < nv_u {
            stage_wide_gu::<BM, NS_W>(
                args_u,
                k_iters,
                (flags_u & 1) != 0,
                (flags_u & 4) != 0,
                tid_u as usize,
                sm.add(wr_slot * STAGE_W),
                meta_ptr.add(wr_slot * 8),
                meta_ptr,
                pf_vb,
                pf_step as usize,
            );
            pf_step += 1;
            if pf_step >= k_iters_u {
                pf_step = 0;
                pf_vb += fused_ctas;
            }
        }
        cp_commit();
        wr_slot = (wr_slot + 1) & 3;
        pf += 1;
    }

    let mut g00 = 0.0f32;
    let mut g01 = 0.0f32;
    let mut g02 = 0.0f32;
    let mut g03 = 0.0f32;
    let mut g10 = 0.0f32;
    let mut g11 = 0.0f32;
    let mut g12 = 0.0f32;
    let mut g13 = 0.0f32;
    let mut u00 = 0.0f32;
    let mut u01 = 0.0f32;
    let mut u02 = 0.0f32;
    let mut u03 = 0.0f32;
    let mut u10 = 0.0f32;
    let mut u11 = 0.0f32;
    let mut u12 = 0.0f32;
    let mut u13 = 0.0f32;

    while vb < nv_u {
        let last_step = step + 1 >= k_iters_u;
        cp_wait((NS_W - 2) as u32);
        if (flags_u & 4) != 0 {
            mbar_wait_parity_gu(sm.add(MBAR_OFF_W + rd_slot * 8), rd_phase);
        }
        thread::sync_threads();

        if pf_vb < nv_u {
            stage_wide_gu::<BM, NS_W>(
                args_u,
                k_iters,
                (flags_u & 1) != 0,
                (flags_u & 4) != 0,
                tid_u as usize,
                sm.add(wr_slot * STAGE_W),
                meta_ptr.add(wr_slot * 8),
                meta_ptr,
                pf_vb,
                pf_step as usize,
            );
            pf_step += 1;
            if pf_step >= k_iters_u {
                pf_step = 0;
                pf_vb += fused_ctas;
            }
        }
        cp_commit();
        wr_slot = (wr_slot + 1) & 3;

        if step == 0 {
            let td = *ap_at::<super::fused_st_moe_router::TileDesc>(args_u, R_GS)
                .add((vb / GX_64) as usize);
            cnt_cur = td.cnt as usize;
        }
        let mut tid_m = tid_u;
        ptx_asm!("", inout("+r") tid_m);
        let wid = (tid_m >> 5) as usize;
        let lane = (tid_m & 31) as i32;
        let warp_m = wid >> 2;
        let warp_n = wid & 3;
        let m0 = warp_m * 16;
        let n8_base = warp_n * 2;
        if m0 < cnt_cur {
            let st = sm.add(rd_slot * STAGE_W);
            let c_a = st.add(m0 * 32);
            let c_fa = st.add(BM * 32 + m0 * 4);
            let c_bg = st.add(BM * 36);
            let c_sbg = c_bg.add(2048);
            let c_bu = c_bg.add(2304);
            let c_sbu = c_bg.add(4352);

            let a0: u32;
            let a1: u32;
            let a2: u32;
            let a3: u32;
            let a_addr = shared::cvta_generic_to_shared_u32(c_a.add(ld_off_a_swz(lane) as usize));
            ptx_asm!(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                out("=r") a0,
                out("=r") a1,
                out("=r") a2,
                out("=r") a3,
                in("r") a_addr,
            );
            let sfa = core::ptr::read_unaligned(c_fa.add(sfa_off(lane) as usize) as *const u32);

            mma_m16n8k64_loaded_a(
                a0, a1, a2, a3, sfa,
                c_bg.add(n8_base * 256),
                c_sbg.add(n8_base * 32),
                lane,
                &mut g00, &mut g01, &mut g02, &mut g03,
            );
            mma_m16n8k64_loaded_a(
                a0, a1, a2, a3, sfa,
                c_bg.add((n8_base + 1) * 256),
                c_sbg.add((n8_base + 1) * 32),
                lane,
                &mut g10, &mut g11, &mut g12, &mut g13,
            );
            mma_m16n8k64_loaded_a(
                a0, a1, a2, a3, sfa,
                c_bu.add(n8_base * 256),
                c_sbu.add(n8_base * 32),
                lane,
                &mut u00, &mut u01, &mut u02, &mut u03,
            );
            mma_m16n8k64_loaded_a(
                a0, a1, a2, a3, sfa,
                c_bu.add((n8_base + 1) * 256),
                c_sbu.add((n8_base + 1) * 32),
                lane,
                &mut u10, &mut u11, &mut u12, &mut u13,
            );
        }

        if last_step {
            ptx_asm!(
                "",
                inout("+l") args_u,
                inout("+r") l_u,
                inout("+r") vb,
                inout("+r") tid_u,
                inout("+r") rows_u,
                inout("+r") flags_u,
                clobber("memory"),
            );
            let td_e = *ap_at::<super::fused_st_moe_router::TileDesc>(args_u, R_GS)
                .add((vb / GX_64) as usize);
            let cnt_e = td_e.cnt as usize;
            let wid_e = (tid_u >> 5) as usize;
            let lane_e = (tid_u & 31) as i32;
            let warp_n_e = wid_e & 3;
            let m0_e = (wid_e >> 2) * 16;
            if m0_e < cnt_e {
                let colblk = (vb % GX_64) as usize;
                let exp = td_e.expert as usize;
                let ms_off = td_e.ms_off as usize;
                let wsc = ap_at::<u64>(args_u, Q_WSC).add(l_u as usize * 3);
                let wg_s = *(*wsc as *const f32).add(exp);
                let wu_s = *(*wsc.add(1) as *const f32).add(exp);
                let ar = (lane_e >> 2) as usize;
                let q = (lane_e & 3) as usize;
                let nsel_tot = (rows_u as usize) * NSEL;
                let grouped_a4d = (flags_u & 2) != 0;
                macro_rules! store_one {
                    ($r_loc:expr, $p0:expr, $s0:expr) => {{
                        if q == 0 && $r_loc < cnt_e {
                            let sorted_idx = ms_off + $r_loc;
                            if grouped_a4d {
                                let a4d_base = ap_at::<u8>(args_u, Q_A4D);
                                let ascd_base = ap_at::<u8>(args_u, Q_ASCD);
                                let idx = colblk * nsel_tot + sorted_idx;
                                *(a4d_base.add(idx * 32 + warp_n_e * 8) as *mut u64) = $p0;
                                *ascd_base.add(idx * 4 + warp_n_e) = $s0;
                            } else {
                                let mu_ms = ap_at::<i32>(args_u, R_MS);
                                let ms = *mu_ms.add(sorted_idx) as usize;
                                let m_row = (ms / NSEL) as u32;
                                let m_sel = ms % NSEL;
                                let a4d_p = ap_row_at::<u8>(
                                    args_u,
                                    Q_A4D,
                                    m_row,
                                    (NSEL * DN_KTILES * 32) as u64,
                                );
                                *(a4d_p.add((m_sel * DN_KTILES + colblk) * 32 + warp_n_e * 8)
                                    as *mut u64) = $p0;
                                let ascd_p = ap_row_at::<u8>(
                                    args_u,
                                    Q_ASCD,
                                    m_row,
                                    (NSEL * DN_KTILES * 4) as u64,
                                );
                                *ascd_p.add((m_sel * DN_KTILES + colblk) * 4 + warp_n_e) = $s0;
                            }
                        }
                    }};
                }

                let (p_lo, sb_lo) = swiglu_quant_n16_row(
                    g00, g01, g10, g11, u00, u01, u10, u11, wg_s, wu_s, lane_e,
                );
                store_one!(m0_e + ar, p_lo, sb_lo);

                let (p_hi, sb_hi) = swiglu_quant_n16_row(
                    g02, g03, g12, g13, u02, u03, u12, u13, wg_s, wu_s, lane_e,
                );
                store_one!(m0_e + ar + 8, p_hi, sb_hi);
            }
            g00 = 0.0;
            g01 = 0.0;
            g02 = 0.0;
            g03 = 0.0;
            g10 = 0.0;
            g11 = 0.0;
            g12 = 0.0;
            g13 = 0.0;
            u00 = 0.0;
            u01 = 0.0;
            u02 = 0.0;
            u03 = 0.0;
            u10 = 0.0;
            u11 = 0.0;
            u12 = 0.0;
            u13 = 0.0;
            step = 0;
            vb += fused_ctas;
        } else {
            step += 1;
        }
        rd_slot = (rd_slot + 1) & 3;
        if rd_slot == 0 {
            rd_phase ^= 1;
        }
    }

    cp_wait(0);
    thread::sync_threads();
    ptx_asm!(
        "",
        inout("+r") tid_u,
        inout("+r") flags_u,
        clobber("memory"),
    );
    if (flags_u & 4) != 0 {
        if tid_u == 0 {
            let mbar_end = (((cx.sh_f32(0) as usize + 127) & !127) as *mut u8).add(MBAR_OFF_W);
            let mut s = 0usize;
            while s < NS_W {
                mbar_inval_gu(mbar_end.add(s * 8));
                s += 1;
            }
        }
        thread::sync_threads();
    }
}

/// `T1-GU-64x64` (`BM = 64, BN = 64, BK = 64, NS = 3`, `21,256 B <= 24,576 B`, `WM = 4, WN = 2`,
/// `32` acc regs / `~84` GPRs, `0` spills): descriptor-free 1D TMA (`UBLKCP.S.G` + `L2::evict_first`)
/// + hoisted tile/token metadata + async `cp.async.ca` SFA + 0-SMEM fused Gate+Up SwiGLU + NVFP4
/// requant -> contiguous `a4d_grp`/`ascd_grp`.
#[inline(always)]
unsafe fn run_pre_wide_bm64(
    cx: &Ctx,
    mut args_u: u64,
    mut bx_u: u32,
    mut tid_u: u32,
    mut l_u: u32,
    mut rows_u: u32,
) {
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") rows_u,
        clobber("memory"),
    );
    const NS_W: usize = 3;
    const STAGE_W: usize = 6912; // 2048 A + 256 SFA + 2048 Bg + 256 SFBg + 2048 Bu + 256 SFBu
    const MBAR_OFF_W: usize = NS_W * STAGE_W; // 20,736 B (+ 392 B meta + <=128 align <= 24,576 B)
    const GX_64: u32 = 10;
    const _: () = assert!(
        MBAR_OFF_W + 128 + 64 * 4 + 8 + 128 <= super::fused::ARENA_WIRED_MAX * 4
            && STAGE_W % 128 == 0
            && MBAR_OFF_W % 128 == 0
    );

    // Pack (tok1x, grouped_a4d, tma_en) into 1 GPR: bit0=tok1x, bit1=grouped_a4d, bit2=tma_en.
    let q_wf = super::arg_u64(args_u, Q_WIDE_FLAGS);
    let mut flags_u: u32 = if q_wf != 0 {
        ((q_wf >> 2) & 7) as u32
    } else {
        0b111u32
    };

    let sm0 = cx.sh_f32(0) as usize;
    let sm = ((sm0 + 127) & !127) as *mut u8;
    let meta_ptr = sm.add(MBAR_OFF_W);
    if tid_u == 0 {
        if (flags_u & 4) != 0 {
            let mut s = 0usize;
            while s < NS_W {
                mbar_init_gu(meta_ptr.add(s * 8), 1);
                s += 1;
            }
            fence_proxy_async_gu();
        }
        let ptr_cache = meta_ptr.add(32) as *mut u64;
        let codes = ap_at::<u64>(args_u, Q_CODES);
        let scales = ap_at::<u64>(args_u, Q_SCALES);
        let a4_1x = super::arg_u64(args_u, QS_A4_1X);
        let asc_1x = super::arg_u64(args_u, QS_ASC_1X);
        *ptr_cache.add(0) = *codes.add(l_u as usize * 3);
        *ptr_cache.add(1) = *codes.add(l_u as usize * 3 + 1);
        *ptr_cache.add(2) = *scales.add(l_u as usize * 3);
        *ptr_cache.add(3) = *scales.add(l_u as usize * 3 + 1);
        *ptr_cache.add(4) = if a4_1x != 0 {
            a4_1x
        } else {
            super::arg_u64(args_u, Q_A4)
        };
        *ptr_cache.add(5) = if asc_1x != 0 {
            asc_1x
        } else {
            super::arg_u64(args_u, Q_ASC)
        };
        *ptr_cache.add(6) = l2_policy_evict_first_gu();
        *ptr_cache.add(7) = super::arg_u64(args_u, R_MS);
        *(meta_ptr.add(128 + 64 * 4) as *mut u64) = l2_policy_evict_last_gu();
    }
    thread::sync_threads();

    let ng = *ap_at::<i32>(args_u, R_NG) as u32;
    let k_iters = (super::arg_u64(args_u, Q_K) as usize) / 64;
    let k_iters_u = k_iters as u32;
    let nv_u = ng * GX_64;
    let fused_ctas = super::fused::FUSED_CTAS as u32;

    let mut vb = bx_u;
    let mut step = 0u32;
    let mut pf_vb = vb;
    let mut pf_step = 0u32;
    let mut wr_slot = 0usize;
    let mut rd_slot = 0usize;
    let mut rd_phase = 0u32;
    let mut cnt_cur = 0usize;

    let mut pf = 0usize;
    while pf < NS_W - 1 {
        if pf_vb < nv_u {
            stage_wide_gu::<64, NS_W>(
                args_u,
                k_iters,
                (flags_u & 1) != 0,
                (flags_u & 4) != 0,
                tid_u as usize,
                sm.add(wr_slot * STAGE_W),
                meta_ptr.add(wr_slot * 8),
                meta_ptr,
                pf_vb,
                pf_step as usize,
            );
            pf_step += 1;
            if pf_step >= k_iters_u {
                pf_step = 0;
                pf_vb += fused_ctas;
            }
        }
        cp_commit();
        wr_slot += 1;
        if wr_slot == NS_W {
            wr_slot = 0;
        }
        pf += 1;
    }

    let mut g00 = 0.0f32;
    let mut g01 = 0.0f32;
    let mut g02 = 0.0f32;
    let mut g03 = 0.0f32;
    let mut g10 = 0.0f32;
    let mut g11 = 0.0f32;
    let mut g12 = 0.0f32;
    let mut g13 = 0.0f32;
    let mut g20 = 0.0f32;
    let mut g21 = 0.0f32;
    let mut g22 = 0.0f32;
    let mut g23 = 0.0f32;
    let mut g30 = 0.0f32;
    let mut g31 = 0.0f32;
    let mut g32 = 0.0f32;
    let mut g33 = 0.0f32;
    let mut u00 = 0.0f32;
    let mut u01 = 0.0f32;
    let mut u02 = 0.0f32;
    let mut u03 = 0.0f32;
    let mut u10 = 0.0f32;
    let mut u11 = 0.0f32;
    let mut u12 = 0.0f32;
    let mut u13 = 0.0f32;
    let mut u20 = 0.0f32;
    let mut u21 = 0.0f32;
    let mut u22 = 0.0f32;
    let mut u23 = 0.0f32;
    let mut u30 = 0.0f32;
    let mut u31 = 0.0f32;
    let mut u32 = 0.0f32;
    let mut u33 = 0.0f32;

    while vb < nv_u {
        let last_step = step + 1 >= k_iters_u;
        cp_wait((NS_W - 2) as u32);
        if (flags_u & 4) != 0 {
            mbar_wait_parity_gu(sm.add(MBAR_OFF_W + rd_slot * 8), rd_phase);
        }
        thread::sync_threads();

        if pf_vb < nv_u {
            stage_wide_gu::<64, NS_W>(
                args_u,
                k_iters,
                (flags_u & 1) != 0,
                (flags_u & 4) != 0,
                tid_u as usize,
                sm.add(wr_slot * STAGE_W),
                meta_ptr.add(wr_slot * 8),
                meta_ptr,
                pf_vb,
                pf_step as usize,
            );
            pf_step += 1;
            if pf_step >= k_iters_u {
                pf_step = 0;
                pf_vb += fused_ctas;
            }
        }
        cp_commit();
        wr_slot += 1;
        if wr_slot == NS_W {
            wr_slot = 0;
        }

        if step == 0 {
            let td = *ap_at::<super::fused_st_moe_router::TileDesc>(args_u, R_GS)
                .add((vb / GX_64) as usize);
            cnt_cur = td.cnt as usize;
        }
        let mut tid_m = tid_u;
        ptx_asm!("", inout("+r") tid_m);
        let wid = (tid_m >> 5) as usize;
        let lane = (tid_m & 31) as i32;
        let warp_m = wid >> 1;
        let warp_n = wid & 1;
        let m0 = warp_m * 16;
        let n8_base = warp_n * 4;
        if m0 < cnt_cur {
            let st = sm.add(rd_slot * STAGE_W);
            let c_a = st.add(m0 * 32);
            let c_fa = st.add(2048 + m0 * 4);
            let c_bg = st.add(2304);
            let c_sbg = st.add(4352);
            let c_bu = st.add(4608);
            let c_sbu = st.add(6656);

            let a0: u32;
            let a1: u32;
            let a2: u32;
            let a3: u32;
            let a_addr = shared::cvta_generic_to_shared_u32(c_a.add(ld_off_a_swz(lane) as usize));
            ptx_asm!(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                out("=r") a0,
                out("=r") a1,
                out("=r") a2,
                out("=r") a3,
                in("r") a_addr,
            );
            let sfa = core::ptr::read_unaligned(c_fa.add(sfa_off(lane) as usize) as *const u32);

            mma_m16n8k64_loaded_a(
                a0,
                a1,
                a2,
                a3,
                sfa,
                c_bg.add(n8_base * 256),
                c_sbg.add(n8_base * 32),
                lane,
                &mut g00,
                &mut g01,
                &mut g02,
                &mut g03,
            );
            mma_m16n8k64_loaded_a(
                a0,
                a1,
                a2,
                a3,
                sfa,
                c_bg.add((n8_base + 1) * 256),
                c_sbg.add((n8_base + 1) * 32),
                lane,
                &mut g10,
                &mut g11,
                &mut g12,
                &mut g13,
            );
            mma_m16n8k64_loaded_a(
                a0,
                a1,
                a2,
                a3,
                sfa,
                c_bg.add((n8_base + 2) * 256),
                c_sbg.add((n8_base + 2) * 32),
                lane,
                &mut g20,
                &mut g21,
                &mut g22,
                &mut g23,
            );
            mma_m16n8k64_loaded_a(
                a0,
                a1,
                a2,
                a3,
                sfa,
                c_bg.add((n8_base + 3) * 256),
                c_sbg.add((n8_base + 3) * 32),
                lane,
                &mut g30,
                &mut g31,
                &mut g32,
                &mut g33,
            );
            mma_m16n8k64_loaded_a(
                a0,
                a1,
                a2,
                a3,
                sfa,
                c_bu.add(n8_base * 256),
                c_sbu.add(n8_base * 32),
                lane,
                &mut u00,
                &mut u01,
                &mut u02,
                &mut u03,
            );
            mma_m16n8k64_loaded_a(
                a0,
                a1,
                a2,
                a3,
                sfa,
                c_bu.add((n8_base + 1) * 256),
                c_sbu.add((n8_base + 1) * 32),
                lane,
                &mut u10,
                &mut u11,
                &mut u12,
                &mut u13,
            );
            mma_m16n8k64_loaded_a(
                a0,
                a1,
                a2,
                a3,
                sfa,
                c_bu.add((n8_base + 2) * 256),
                c_sbu.add((n8_base + 2) * 32),
                lane,
                &mut u20,
                &mut u21,
                &mut u22,
                &mut u23,
            );
            mma_m16n8k64_loaded_a(
                a0,
                a1,
                a2,
                a3,
                sfa,
                c_bu.add((n8_base + 3) * 256),
                c_sbu.add((n8_base + 3) * 32),
                lane,
                &mut u30,
                &mut u31,
                &mut u32,
                &mut u33,
            );
        }

        if last_step {
            ptx_asm!(
                "",
                inout("+l") args_u,
                inout("+r") l_u,
                inout("+r") vb,
                inout("+r") tid_u,
                inout("+r") rows_u,
                inout("+r") flags_u,
                clobber("memory"),
            );
            let td_e = *ap_at::<super::fused_st_moe_router::TileDesc>(args_u, R_GS)
                .add((vb / GX_64) as usize);
            let cnt_e = td_e.cnt as usize;
            let wid_e = (tid_u >> 5) as usize;
            let lane_e = (tid_u & 31) as i32;
            let warp_n_e = wid_e & 1;
            let m0_e = (wid_e >> 1) * 16;
            if m0_e < cnt_e {
                let colblk = (vb % GX_64) as usize;
                let exp = td_e.expert as usize;
                let ms_off = td_e.ms_off as usize;
                let wsc = ap_at::<u64>(args_u, Q_WSC).add(l_u as usize * 3);
                let wg_s = *(*wsc as *const f32).add(exp);
                let wu_s = *(*wsc.add(1) as *const f32).add(exp);
                let ar = (lane_e >> 2) as usize;
                let q = (lane_e & 3) as usize;
                let nsel_tot = (rows_u as usize) * NSEL;
                let grouped_a4d = (flags_u & 2) != 0;
                macro_rules! store_pair {
                    ($r_loc:expr, $p0:expr, $p1:expr, $s0:expr, $s1:expr) => {{
                        if q == 0 && $r_loc < cnt_e {
                            let sorted_idx = ms_off + $r_loc;
                            if grouped_a4d {
                                let a4d_base = ap_at::<u8>(args_u, Q_A4D);
                                let ascd_base = ap_at::<u8>(args_u, Q_ASCD);
                                let idx = colblk * nsel_tot + sorted_idx;
                                st_v2_u64_global(
                                    a4d_base.add(idx * 32 + warp_n_e * 16) as *mut u64,
                                    $p0,
                                    $p1,
                                );
                                let sc_p = ascd_base.add(idx * 4 + warp_n_e * 2);
                                *sc_p = $s0;
                                *sc_p.add(1) = $s1;
                            } else {
                                let mu_ms = ap_at::<i32>(args_u, R_MS);
                                let ms = *mu_ms.add(sorted_idx) as usize;
                                let m_row = (ms / NSEL) as u32;
                                let m_sel = ms % NSEL;
                                let a4d_p = ap_row_at::<u8>(
                                    args_u,
                                    Q_A4D,
                                    m_row,
                                    (NSEL * DN_KTILES * 32) as u64,
                                );
                                st_v2_u64_global(
                                    a4d_p.add((m_sel * DN_KTILES + colblk) * 32 + warp_n_e * 16)
                                        as *mut u64,
                                    $p0,
                                    $p1,
                                );
                                let ascd_p = ap_row_at::<u8>(
                                    args_u,
                                    Q_ASCD,
                                    m_row,
                                    (NSEL * DN_KTILES * 4) as u64,
                                );
                                let sc_p =
                                    ascd_p.add((m_sel * DN_KTILES + colblk) * 4 + warp_n_e * 2);
                                *sc_p = $s0;
                                *sc_p.add(1) = $s1;
                            }
                        }
                    }};
                }

                let (p_lo0, sb_lo0) = swiglu_quant_n16_row(
                    g00, g01, g10, g11, u00, u01, u10, u11, wg_s, wu_s, lane_e,
                );
                let (p_lo1, sb_lo1) = swiglu_quant_n16_row(
                    g20, g21, g30, g31, u20, u21, u30, u31, wg_s, wu_s, lane_e,
                );
                store_pair!(m0_e + ar, p_lo0, p_lo1, sb_lo0, sb_lo1);

                let (p_hi0, sb_hi0) = swiglu_quant_n16_row(
                    g02, g03, g12, g13, u02, u03, u12, u13, wg_s, wu_s, lane_e,
                );
                let (p_hi1, sb_hi1) = swiglu_quant_n16_row(
                    g22, g23, g32, g33, u22, u23, u32, u33, wg_s, wu_s, lane_e,
                );
                store_pair!(m0_e + ar + 8, p_hi0, p_hi1, sb_hi0, sb_hi1);
            }
            g00 = 0.0;
            g01 = 0.0;
            g02 = 0.0;
            g03 = 0.0;
            g10 = 0.0;
            g11 = 0.0;
            g12 = 0.0;
            g13 = 0.0;
            g20 = 0.0;
            g21 = 0.0;
            g22 = 0.0;
            g23 = 0.0;
            g30 = 0.0;
            g31 = 0.0;
            g32 = 0.0;
            g33 = 0.0;
            u00 = 0.0;
            u01 = 0.0;
            u02 = 0.0;
            u03 = 0.0;
            u10 = 0.0;
            u11 = 0.0;
            u12 = 0.0;
            u13 = 0.0;
            u20 = 0.0;
            u21 = 0.0;
            u22 = 0.0;
            u23 = 0.0;
            u30 = 0.0;
            u31 = 0.0;
            u32 = 0.0;
            u33 = 0.0;
            step = 0;
            vb += fused_ctas;
        } else {
            step += 1;
        }
        rd_slot += 1;
        if rd_slot == NS_W {
            rd_slot = 0;
            rd_phase ^= 1;
        }
    }

    cp_wait(0);
    thread::sync_threads();
    ptx_asm!(
        "",
        inout("+r") tid_u,
        inout("+r") flags_u,
        clobber("memory"),
    );
    if (flags_u & 4) != 0 {
        if tid_u == 0 {
            let mbar_end = (((cx.sh_f32(0) as usize + 127) & !127) as *mut u8).add(MBAR_OFF_W);
            let mut s = 0usize;
            while s < NS_W {
                mbar_inval_gu(mbar_end.add(s * 8));
                s += 1;
            }
        }
        thread::sync_threads();
    }
}

#[inline(always)]
unsafe fn stage_wide_gu_bm128(
    args_u: u64,
    k_iters: usize,
    tok1x: bool,
    tma_en: bool,
    tid: usize,
    st_ptr: *mut u8,
    mbar_s: *mut u8,
    meta_ptr: *mut u8,
    vb_p: u32,
    ki_p: usize,
) {
    const GX_32: usize = 20;
    let ptr_cache = meta_ptr.add(32) as *const u64;
    let pf_tma = meta_ptr.add(96) as *mut u64;
    let pf_tok = meta_ptr.add(128) as *mut u32;

    let d_a = st_ptr;
    let d_fa = st_ptr.add(4096);
    let d_bg = st_ptr.add(4608);
    let d_sbg = st_ptr.add(5632);
    let d_bu = st_ptr.add(5760);
    let d_sbu = st_ptr.add(6784);

    let w4g = *ptr_cache.add(0) as *const u8;
    let w4u = *ptr_cache.add(1) as *const u8;
    let sg = *ptr_cache.add(2) as *const u8;
    let su = *ptr_cache.add(3) as *const u8;

    if tma_en {
        if tid == 0 {
            let (w_base, s_base, l2_pol, is_hot) = if ki_p == 0 {
                let tiles = ap_at::<super::fused_st_moe_router::TileDesc>(args_u, R_GS);
                let g_idx = (vb_p as usize) / GX_32;
                let ox = (vb_p as usize) % GX_32;
                let colblk = ox >> 1;
                let half_n = ox & 1;
                let td = *tiles.add(g_idx);
                let exp = td.expert as usize;
                // Wave-8 P0: only tag `evict_last` when a subsequent M-tile of the SAME expert
                // will reuse these weights (`td.expert == tiles[g_idx + 1].expert`).
                let ng_u = *ap_at::<i32>(args_u, R_NG) as usize;
                let hot = g_idx + 1 < ng_u && (*tiles.add(g_idx + 1)).expert == td.expert;
                let pol = if hot {
                    *(meta_ptr.add(24) as *const u64)
                } else {
                    *ptr_cache.add(6)
                };
                let expert_w_stride = (GRID.0 as usize * 64) * (k_iters * 32);
                let expert_s_stride = (GRID.0 as usize * 64) * (k_iters * 4);
                let wb = exp * expert_w_stride + colblk * k_iters * 2048 + half_n * 1024;
                let sb = exp * expert_s_stride + colblk * k_iters * 256 + half_n * 128;
                *pf_tma.add(0) = wb as u64;
                *pf_tma.add(1) = sb as u64;
                *pf_tma.add(2) = pol;
                *pf_tma.add(3) = if hot { 1u64 } else { 0u64 };
                (wb, sb, pol, hot)
            } else {
                (
                    *pf_tma.add(0) as usize,
                    *pf_tma.add(1) as usize,
                    *pf_tma.add(2),
                    *pf_tma.add(3) != 0,
                )
            };
            let w_off = w_base + ki_p * 2048;
            let s_off = s_base + ki_p * 256;
            mbar_expect_tx_gu(mbar_s, 1024 + 128 + 1024 + 128);
            bulk_copy_1d_gu(d_bg, w4g.add(w_off), mbar_s, 1024, l2_pol);
            bulk_copy_1d_gu(d_sbg, sg.add(s_off), mbar_s, 128, l2_pol);
            bulk_copy_1d_gu(d_bu, w4u.add(w_off), mbar_s, 1024, l2_pol);
            bulk_copy_1d_gu(d_sbu, su.add(s_off), mbar_s, 128, l2_pol);
            if ki_p == 0 && k_iters > 2 {
                let s_pf = s_base + 512;
                if is_hot {
                    prefetch_l2_evict_last_gu(sg.add(s_pf));
                    prefetch_l2_evict_last_gu(su.add(s_pf));
                } else {
                    prefetch_l2_gu(sg.add(s_pf));
                    prefetch_l2_gu(su.add(s_pf));
                }
            }
        } else if ki_p >= 2 && ki_p + 2 < k_iters && tid >= 128 && tid < 146 {
            let w_pf = *pf_tma.add(0) as usize + (ki_p + 2) * 2048;
            let s_pf = *pf_tma.add(1) as usize + (ki_p + 2) * 256;
            let is_hot = *pf_tma.add(3) != 0;
            let t2 = tid - 128;
            let p = if t2 < 8 {
                w4g.add(w_pf + t2 * 128)
            } else if t2 < 16 {
                w4u.add(w_pf + (t2 - 8) * 128)
            } else if t2 == 16 {
                sg.add(s_pf)
            } else {
                su.add(s_pf)
            };
            if is_hot {
                prefetch_l2_evict_last_gu(p);
            } else {
                prefetch_l2_gu(p);
            }
        }
    } else if tid >= 128 {
        let tiles = ap_at::<super::fused_st_moe_router::TileDesc>(args_u, R_GS);
        let g_idx = (vb_p as usize) / GX_32;
        let ox = (vb_p as usize) % GX_32;
        let colblk = ox >> 1;
        let half_n = ox & 1;
        let exp = (*tiles.add(g_idx)).expert as usize;
        let expert_w_stride = (GRID.0 as usize * 64) * (k_iters * 32);
        let expert_s_stride = (GRID.0 as usize * 64) * (k_iters * 4);
        let w_off = exp * expert_w_stride + (colblk * k_iters + ki_p) * 2048 + half_n * 1024;
        let s_off = exp * expert_s_stride + (colblk * k_iters + ki_p) * 256 + half_n * 128;
        let t2 = tid - 128;
        if t2 < 64 {
            cp_async16(d_bg.add(t2 * 16), w4g.add(w_off + t2 * 16));
            if t2 < 8 {
                cp_async16(d_sbg.add(t2 * 16), sg.add(s_off + t2 * 16));
            }
        } else {
            let t3 = t2 - 64;
            cp_async16(d_bu.add(t3 * 16), w4u.add(w_off + t3 * 16));
            if t3 < 8 {
                cp_async16(d_sbu.add(t3 * 16), su.add(s_off + t3 * 16));
            }
        }
    }

    if tid < 128 {
        let tok_packed = if ki_p == 0 {
            let tiles = ap_at::<super::fused_st_moe_router::TileDesc>(args_u, R_GS);
            let td = *tiles.add((vb_p as usize) / GX_32);
            let v = if tid < td.cnt as usize {
                let mu_ms = *ptr_cache.add(7) as *const i32;
                let ms = *mu_ms.add(td.ms_off as usize + tid) as u32;
                let tok = (ms * 52_429) >> 19;
                if tok1x {
                    tok
                } else {
                    (tok << 4) | (ms - tok * 10)
                }
            } else {
                0xFFFF_FFFFu32
            };
            *pf_tok.add(tid) = v;
            v
        } else {
            *pf_tok.add(tid)
        };
        if tok_packed != 0xFFFF_FFFFu32 {
            let swz = ((tid >> 2) & 1) << 4;
            if tok1x {
                let a4_base = *ptr_cache.add(4) as *const u8;
                let asc_base = *ptr_cache.add(5) as *const u8;
                let dkey = (tok_packed as usize) * k_iters + ki_p;
                cp_async16(d_a.add(tid * 32 + swz), a4_base.add(dkey * 32));
                cp_async16(d_a.add(tid * 32 + (swz ^ 16)), a4_base.add(dkey * 32 + 16));
                cp_async4_ca_gu(d_fa.add(tid * 4), asc_base.add(dkey * 4));
            } else {
                let tok = tok_packed >> 4;
                let sel = (tok_packed & 15) as usize;
                let a4_row_bytes = (NSEL * k_iters * 32) as u64;
                let asc_row_bytes = (NSEL * k_iters * 4) as u64;
                let a_ptr = ap_row_at::<u8>(args_u, Q_A4, tok, a4_row_bytes);
                let asc_ptr = ap_row_at::<u8>(args_u, Q_ASC, tok, asc_row_bytes);
                let off_k = sel * k_iters + ki_p;
                cp_async16(d_a.add(tid * 32 + swz), a_ptr.add(off_k * 32));
                cp_async16(d_a.add(tid * 32 + (swz ^ 16)), a_ptr.add(off_k * 32 + 16));
                cp_async4_ca_gu(d_fa.add(tid * 4), asc_ptr.add(off_k * 4));
            }
        } else {
            *(d_fa as *mut u32).add(tid) = 0;
        }
    }
}

/// `T1-GU-128x32` (`BM = 128, BN = 32, BK = 64, NS = 3`, `21,504 B <= 24,576 B`, `WM = 4, WN = 2`,
/// `32` acc regs / `~90` GPRs, `0` spills): recommended for `W > 512` (`W = 1024`).
#[inline(always)]
unsafe fn run_pre_wide_bm128(
    cx: &Ctx,
    mut args_u: u64,
    mut bx_u: u32,
    mut tid_u: u32,
    mut l_u: u32,
    mut rows_u: u32,
) {
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") rows_u,
        clobber("memory"),
    );
    const NS_W: usize = 3;
    const STAGE_W: usize = 6912; // 4096 A + 512 SFA + 1024 Bg + 128 SFBg + 1024 Bu + 128 SFBu
    const MBAR_OFF_W: usize = NS_W * STAGE_W; // 20,736 B (+ 640 B meta + <=128 align <= 24,576 B)
    const GX_32: u32 = 20;
    const _: () = assert!(
        MBAR_OFF_W + 128 + 128 * 4 + 128 <= super::fused::ARENA_WIRED_MAX * 4
            && STAGE_W % 128 == 0
            && MBAR_OFF_W % 128 == 0
    );

    // Pack (tok1x, grouped_a4d, tma_en) into 1 GPR: bit0=tok1x, bit1=grouped_a4d, bit2=tma_en.
    let q_wf = super::arg_u64(args_u, Q_WIDE_FLAGS);
    let mut flags_u: u32 = if q_wf != 0 {
        ((q_wf >> 2) & 7) as u32
    } else {
        0b111u32
    };

    let sm0 = cx.sh_f32(0) as usize;
    let sm = ((sm0 + 127) & !127) as *mut u8;
    let meta_ptr = sm.add(MBAR_OFF_W);
    if tid_u == 0 {
        if (flags_u & 4) != 0 {
            let mut s = 0usize;
            while s < NS_W {
                mbar_init_gu(meta_ptr.add(s * 8), 1);
                s += 1;
            }
            fence_proxy_async_gu();
        }
        let ptr_cache = meta_ptr.add(32) as *mut u64;
        let codes = ap_at::<u64>(args_u, Q_CODES);
        let scales = ap_at::<u64>(args_u, Q_SCALES);
        let a4_1x = super::arg_u64(args_u, QS_A4_1X);
        let asc_1x = super::arg_u64(args_u, QS_ASC_1X);
        *ptr_cache.add(0) = *codes.add(l_u as usize * 3);
        *ptr_cache.add(1) = *codes.add(l_u as usize * 3 + 1);
        *ptr_cache.add(2) = *scales.add(l_u as usize * 3);
        *ptr_cache.add(3) = *scales.add(l_u as usize * 3 + 1);
        *ptr_cache.add(4) = if a4_1x != 0 {
            a4_1x
        } else {
            super::arg_u64(args_u, Q_A4)
        };
        *ptr_cache.add(5) = if asc_1x != 0 {
            asc_1x
        } else {
            super::arg_u64(args_u, Q_ASC)
        };
        *ptr_cache.add(6) = l2_policy_evict_first_gu();
        *ptr_cache.add(7) = super::arg_u64(args_u, R_MS);
        *(meta_ptr.add(24) as *mut u64) = l2_policy_evict_last_gu();
    }
    thread::sync_threads();

    let ng = *ap_at::<i32>(args_u, R_NG) as u32;
    let k_iters = (super::arg_u64(args_u, Q_K) as usize) / 64;
    let k_iters_u = k_iters as u32;
    let nv_u = ng * GX_32;
    let fused_ctas = super::fused::FUSED_CTAS as u32;

    let mut vb = bx_u;
    let mut step = 0u32;
    let mut pf_vb = vb;
    let mut pf_step = 0u32;
    let mut wr_slot = 0usize;
    let mut rd_slot = 0usize;
    let mut rd_phase = 0u32;
    let mut cnt_cur = 0usize;

    let mut pf = 0usize;
    while pf < NS_W - 1 {
        if pf_vb < nv_u {
            stage_wide_gu_bm128(
                args_u,
                k_iters,
                (flags_u & 1) != 0,
                (flags_u & 4) != 0,
                tid_u as usize,
                sm.add(wr_slot * STAGE_W),
                meta_ptr.add(wr_slot * 8),
                meta_ptr,
                pf_vb,
                pf_step as usize,
            );
            pf_step += 1;
            if pf_step >= k_iters_u {
                pf_step = 0;
                pf_vb += fused_ctas;
            }
        }
        cp_commit();
        wr_slot += 1;
        if wr_slot == NS_W {
            wr_slot = 0;
        }
        pf += 1;
    }

    let mut ga00 = 0.0f32;
    let mut ga01 = 0.0f32;
    let mut ga02 = 0.0f32;
    let mut ga03 = 0.0f32;
    let mut ga10 = 0.0f32;
    let mut ga11 = 0.0f32;
    let mut ga12 = 0.0f32;
    let mut ga13 = 0.0f32;
    let mut ua00 = 0.0f32;
    let mut ua01 = 0.0f32;
    let mut ua02 = 0.0f32;
    let mut ua03 = 0.0f32;
    let mut ua10 = 0.0f32;
    let mut ua11 = 0.0f32;
    let mut ua12 = 0.0f32;
    let mut ua13 = 0.0f32;
    let mut gb00 = 0.0f32;
    let mut gb01 = 0.0f32;
    let mut gb02 = 0.0f32;
    let mut gb03 = 0.0f32;
    let mut gb10 = 0.0f32;
    let mut gb11 = 0.0f32;
    let mut gb12 = 0.0f32;
    let mut gb13 = 0.0f32;
    let mut ub00 = 0.0f32;
    let mut ub01 = 0.0f32;
    let mut ub02 = 0.0f32;
    let mut ub03 = 0.0f32;
    let mut ub10 = 0.0f32;
    let mut ub11 = 0.0f32;
    let mut ub12 = 0.0f32;
    let mut ub13 = 0.0f32;

    while vb < nv_u {
        let last_step = step + 1 >= k_iters_u;
        cp_wait((NS_W - 2) as u32);
        if (flags_u & 4) != 0 {
            mbar_wait_parity_gu(sm.add(MBAR_OFF_W + rd_slot * 8), rd_phase);
        }
        thread::sync_threads();

        if pf_vb < nv_u {
            stage_wide_gu_bm128(
                args_u,
                k_iters,
                (flags_u & 1) != 0,
                (flags_u & 4) != 0,
                tid_u as usize,
                sm.add(wr_slot * STAGE_W),
                meta_ptr.add(wr_slot * 8),
                meta_ptr,
                pf_vb,
                pf_step as usize,
            );
            pf_step += 1;
            if pf_step >= k_iters_u {
                pf_step = 0;
                pf_vb += fused_ctas;
            }
        }
        cp_commit();
        wr_slot += 1;
        if wr_slot == NS_W {
            wr_slot = 0;
        }

        if step == 0 {
            let td = *ap_at::<super::fused_st_moe_router::TileDesc>(args_u, R_GS)
                .add((vb / GX_32) as usize);
            cnt_cur = td.cnt as usize;
        }
        let st = sm.add(rd_slot * STAGE_W);
        let c_bg = st.add(4608);
        let c_sbg = st.add(5632);
        let c_bu = st.add(5760);
        let c_sbu = st.add(6784);
        let mut tid_m = tid_u;
        ptx_asm!("", inout("+r") tid_m);
        let wid = (tid_m >> 5) as usize;
        let lane = (tid_m & 31) as i32;
        let warp_m = wid >> 1;
        let warp_n = wid & 1;
        let m0_a = warp_m * 32;
        let m0_b = m0_a + 16;
        let n8_base = warp_n * 2;

        if m0_a < cnt_cur {
            let c_a = st.add(m0_a * 32);
            let c_fa = st.add(4096 + m0_a * 4);
            let a0: u32;
            let a1: u32;
            let a2: u32;
            let a3: u32;
            let a_addr = shared::cvta_generic_to_shared_u32(c_a.add(ld_off_a_swz(lane) as usize));
            ptx_asm!(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                out("=r") a0, out("=r") a1, out("=r") a2, out("=r") a3, in("r") a_addr,
            );
            let sfa = core::ptr::read_unaligned(c_fa.add(sfa_off(lane) as usize) as *const u32);
            mma_m16n8k64_loaded_a(
                a0,
                a1,
                a2,
                a3,
                sfa,
                c_bg.add(n8_base * 256),
                c_sbg.add(n8_base * 32),
                lane,
                &mut ga00,
                &mut ga01,
                &mut ga02,
                &mut ga03,
            );
            mma_m16n8k64_loaded_a(
                a0,
                a1,
                a2,
                a3,
                sfa,
                c_bg.add((n8_base + 1) * 256),
                c_sbg.add((n8_base + 1) * 32),
                lane,
                &mut ga10,
                &mut ga11,
                &mut ga12,
                &mut ga13,
            );
            mma_m16n8k64_loaded_a(
                a0,
                a1,
                a2,
                a3,
                sfa,
                c_bu.add(n8_base * 256),
                c_sbu.add(n8_base * 32),
                lane,
                &mut ua00,
                &mut ua01,
                &mut ua02,
                &mut ua03,
            );
            mma_m16n8k64_loaded_a(
                a0,
                a1,
                a2,
                a3,
                sfa,
                c_bu.add((n8_base + 1) * 256),
                c_sbu.add((n8_base + 1) * 32),
                lane,
                &mut ua10,
                &mut ua11,
                &mut ua12,
                &mut ua13,
            );
        }
        if m0_b < cnt_cur {
            let c_a = st.add(m0_b * 32);
            let c_fa = st.add(4096 + m0_b * 4);
            let a0: u32;
            let a1: u32;
            let a2: u32;
            let a3: u32;
            let a_addr = shared::cvta_generic_to_shared_u32(c_a.add(ld_off_a_swz(lane) as usize));
            ptx_asm!(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                out("=r") a0, out("=r") a1, out("=r") a2, out("=r") a3, in("r") a_addr,
            );
            let sfa = core::ptr::read_unaligned(c_fa.add(sfa_off(lane) as usize) as *const u32);
            mma_m16n8k64_loaded_a(
                a0,
                a1,
                a2,
                a3,
                sfa,
                c_bg.add(n8_base * 256),
                c_sbg.add(n8_base * 32),
                lane,
                &mut gb00,
                &mut gb01,
                &mut gb02,
                &mut gb03,
            );
            mma_m16n8k64_loaded_a(
                a0,
                a1,
                a2,
                a3,
                sfa,
                c_bg.add((n8_base + 1) * 256),
                c_sbg.add((n8_base + 1) * 32),
                lane,
                &mut gb10,
                &mut gb11,
                &mut gb12,
                &mut gb13,
            );
            mma_m16n8k64_loaded_a(
                a0,
                a1,
                a2,
                a3,
                sfa,
                c_bu.add(n8_base * 256),
                c_sbu.add(n8_base * 32),
                lane,
                &mut ub00,
                &mut ub01,
                &mut ub02,
                &mut ub03,
            );
            mma_m16n8k64_loaded_a(
                a0,
                a1,
                a2,
                a3,
                sfa,
                c_bu.add((n8_base + 1) * 256),
                c_sbu.add((n8_base + 1) * 32),
                lane,
                &mut ub10,
                &mut ub11,
                &mut ub12,
                &mut ub13,
            );
        }

        if last_step {
            ptx_asm!(
                "",
                inout("+l") args_u,
                inout("+r") l_u,
                inout("+r") vb,
                inout("+r") tid_u,
                inout("+r") rows_u,
                inout("+r") flags_u,
                clobber("memory"),
            );
            let td_e = *ap_at::<super::fused_st_moe_router::TileDesc>(args_u, R_GS)
                .add((vb / GX_32) as usize);
            let cnt_e = td_e.cnt as usize;
            let wid_e = (tid_u >> 5) as usize;
            let lane_e = (tid_u & 31) as i32;
            let warp_n_e = wid_e & 1;
            let m0_ae = (wid_e >> 1) * 32;
            let m0_be = m0_ae + 16;
            let ox = (vb % GX_32) as usize;
            let colblk = ox >> 1;
            let sub16 = (ox & 1) * 2 + warp_n_e;
            let exp = td_e.expert as usize;
            let ms_off = td_e.ms_off as usize;
            let wsc = ap_at::<u64>(args_u, Q_WSC).add(l_u as usize * 3);
            let wg_s = *(*wsc as *const f32).add(exp);
            let wu_s = *(*wsc.add(1) as *const f32).add(exp);
            let ar = (lane_e >> 2) as usize;
            let q = (lane_e & 3) as usize;
            let nsel_tot = (rows_u as usize) * NSEL;
            let grouped_a4d = (flags_u & 2) != 0;

            macro_rules! store_one {
                ($r_loc:expr, $p64:expr, $sb:expr) => {{
                    if q == 0 && $r_loc < cnt_e {
                        let sorted_idx = ms_off + $r_loc;
                        if grouped_a4d {
                            let a4d_base = ap_at::<u8>(args_u, Q_A4D);
                            let ascd_base = ap_at::<u8>(args_u, Q_ASCD);
                            let idx = colblk * nsel_tot + sorted_idx;
                            st_u64_global(a4d_base.add(idx * 32 + sub16 * 8) as *mut u64, $p64);
                            *ascd_base.add(idx * 4 + sub16) = $sb;
                        } else {
                            let mu_ms = ap_at::<i32>(args_u, R_MS);
                            let ms = *mu_ms.add(sorted_idx) as usize;
                            let m_row = (ms / NSEL) as u32;
                            let m_sel = ms % NSEL;
                            let a4d_p = ap_row_at::<u8>(
                                args_u,
                                Q_A4D,
                                m_row,
                                (NSEL * DN_KTILES * 32) as u64,
                            );
                            st_u64_global(
                                a4d_p.add((m_sel * DN_KTILES + colblk) * 32 + sub16 * 8)
                                    as *mut u64,
                                $p64,
                            );
                            let ascd_p = ap_row_at::<u8>(
                                args_u,
                                Q_ASCD,
                                m_row,
                                (NSEL * DN_KTILES * 4) as u64,
                            );
                            *ascd_p.add((m_sel * DN_KTILES + colblk) * 4 + sub16) = $sb;
                        }
                    }
                }};
            }

            if m0_ae < cnt_e {
                let (p_lo, sb_lo) = swiglu_quant_n16_row(
                    ga00, ga01, ga10, ga11, ua00, ua01, ua10, ua11, wg_s, wu_s, lane_e,
                );
                store_one!(m0_ae + ar, p_lo, sb_lo);
                let (p_hi, sb_hi) = swiglu_quant_n16_row(
                    ga02, ga03, ga12, ga13, ua02, ua03, ua12, ua13, wg_s, wu_s, lane_e,
                );
                store_one!(m0_ae + ar + 8, p_hi, sb_hi);
            }
            if m0_be < cnt_e {
                let (p_lo, sb_lo) = swiglu_quant_n16_row(
                    gb00, gb01, gb10, gb11, ub00, ub01, ub10, ub11, wg_s, wu_s, lane_e,
                );
                store_one!(m0_be + ar, p_lo, sb_lo);
                let (p_hi, sb_hi) = swiglu_quant_n16_row(
                    gb02, gb03, gb12, gb13, ub02, ub03, ub12, ub13, wg_s, wu_s, lane_e,
                );
                store_one!(m0_be + ar + 8, p_hi, sb_hi);
            }

            ga00 = 0.0;
            ga01 = 0.0;
            ga02 = 0.0;
            ga03 = 0.0;
            ga10 = 0.0;
            ga11 = 0.0;
            ga12 = 0.0;
            ga13 = 0.0;
            ua00 = 0.0;
            ua01 = 0.0;
            ua02 = 0.0;
            ua03 = 0.0;
            ua10 = 0.0;
            ua11 = 0.0;
            ua12 = 0.0;
            ua13 = 0.0;
            gb00 = 0.0;
            gb01 = 0.0;
            gb02 = 0.0;
            gb03 = 0.0;
            gb10 = 0.0;
            gb11 = 0.0;
            gb12 = 0.0;
            gb13 = 0.0;
            ub00 = 0.0;
            ub01 = 0.0;
            ub02 = 0.0;
            ub03 = 0.0;
            ub10 = 0.0;
            ub11 = 0.0;
            ub12 = 0.0;
            ub13 = 0.0;
            step = 0;
            vb += fused_ctas;
        } else {
            step += 1;
        }
        rd_slot += 1;
        if rd_slot == NS_W {
            rd_slot = 0;
            rd_phase ^= 1;
        }
    }

    cp_wait(0);
    thread::sync_threads();
    ptx_asm!(
        "",
        inout("+r") tid_u,
        inout("+r") flags_u,
        clobber("memory"),
    );
    if (flags_u & 4) != 0 {
        if tid_u == 0 {
            let mbar_end = (((cx.sh_f32(0) as usize + 127) & !127) as *mut u8).add(MBAR_OFF_W);
            let mut s = 0usize;
            while s < NS_W {
                mbar_inval_gu(mbar_end.add(s * 8));
                s += 1;
            }
        }
        thread::sync_threads();
    }
}

#[inline(always)]
unsafe fn run_multi_row<const ALLOW_WIDE: bool>(cx: &Ctx, l: u32, live_rows_override: u32) {
    if cx.is_barrier_walk() {
        return;
    }

    const _: () = assert!(
        super::fused::P_MOE_GU == 59
            && PB == 3776
            && Q_CODES == PB
            && Q_ROWS == PB + 10
            && Q_WIDE_FLAGS == PB + 14
            && DN_KTILES == GRID.0 as usize
            && (GRID.0 as usize) * 64 == 640,
        "moe_gu prefill arm: P_MOE_GU window base or N/tile-count identity moved"
    );

    // Phase 1: validate descriptors, active selection slots, and union metadata in a scoped block
    // returning ONLY `raw_live_u: u32` (never holding `live_rows_override`, `rows`, `k`, `n`,
    // `k_iters`, `ng`, `bx`, or `tid` live across validation into dispatch -> kills `:8377` spill).
    let mut raw_live_u: u32 = {
        let k = cx.a64(Q_K) as i32;
        let n = cx.a64(Q_N) as i32;
        let rows = cx.a64(Q_ROWS) as usize;
        let raw_live = if live_rows_override != 0 {
            live_rows_override as usize
        } else {
            let q_live = cx.a64(Q_LIVE_ROWS) as usize;
            if q_live != 0 {
                q_live
            } else if cx.a64(B_ROW_META_PTR_WORD) != 0 {
                let b_rows = cx.a64(B_NUM_ROWS_WORD) as usize;
                if b_rows > 0 && b_rows <= rows {
                    b_rows
                } else {
                    0
                }
            } else {
                0
            }
        };
        let active_rows = if raw_live == 0 { rows } else { raw_live };

        let valid_width = rows > 0 && rows <= WIDE_W_MAX;
        if !valid_width
            || raw_live > rows
            || k < 64
            || (k as usize) % 64 != 0
            || n != (GRID.0 as i32) * 64
            || cx.a64(Q_CODES) == 0
            || cx.a64(Q_SCALES) == 0
            || cx.a64(Q_WSC) == 0
            || cx.a64(Q_SLOT) == 0
            || cx.a64(Q_A4) == 0
            || cx.a64(Q_ASC) == 0
            || cx.a64(Q_A4D) == 0
            || cx.a64(Q_ASCD) == 0
            || cx.a64(PB + 11) != 0
            || cx.a64(PB + 12) != 0
        {
            unsafe {
                ptx_asm!("trap;");
            }
        }

        if active_rows == 0 || active_rows > rows {
            unsafe {
                ptx_asm!("trap;");
            }
        }

        // PFW1: uniform check on all active selection slots before entering cp.async.
        let slot_row_bytes = (NSEL * 4) as u64;
        let total_planes_chk = active_rows * NSEL;
        let mut pchk = cx.bx;
        while pchk < total_planes_chk {
            let r_chk = (pchk / NSEL) as u32;
            let s_chk = pchk % NSEL;
            let sp = cx.ap_row::<i32>(Q_SLOT, r_chk, slot_row_bytes);
            let v = *sp.add(s_chk);
            if v < 0 || v >= 512 {
                unsafe {
                    ptx_asm!("trap;");
                }
            }
            pchk += super::fused::FUSED_CTAS;
        }

        let has_union = super::ld_relaxed_gpu_u64((cx.args + (R_GC as u64) * 8) as *const u64) != 0
            && super::ld_relaxed_gpu_u64((cx.args + (R_GS as u64) * 8) as *const u64) != 0
            && super::ld_relaxed_gpu_u64((cx.args + (R_NG as u64) * 8) as *const u64) != 0;
        if !has_union {
            if !cx.is_barrier_walk() {
                super::refuse_trap();
            }
            return;
        }

        let ng = *(super::ld_relaxed_gpu_u64((cx.args + (R_NG as u64) * 8) as *const u64)
            as *const i32) as usize;
        if ng == 0 || ng > rows * NSEL {
            if !cx.is_barrier_walk() {
                super::refuse_trap();
            }
            return;
        }
        raw_live as u32
    };

    // Opaque Phase 1 -> Phase 2 scalar fence: kills all validation descriptors/counters and
    // re-reads `(bx, tid)` freshly from special registers before arm dispatch.
    let mut args_u = cx.args;
    let mut l_u = l;
    let bx_u: u32;
    let tid_u: u32;
    ptx_asm!(
        "{ .reg .u32 %%tx, %%ty; mov.u32 %3, %%ctaid.x; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %4, %%ty, 32, %%tx; }",
        inout("+l") args_u,
        inout("+r") l_u,
        inout("+r") raw_live_u,
        out("=r") bx_u,
        out("=r") tid_u,
        clobber("memory"),
    );

    let rows_u = super::arg_u64(args_u, Q_ROWS) as u32;
    let active_rows_u = if raw_live_u == 0 { rows_u } else { raw_live_u };
    if ALLOW_WIDE && raw_live_u == 0 {
        let q_wide_flags = super::arg_u64(args_u, Q_WIDE_FLAGS);
        let r_mode = super::arg_u64(args_u, R_MODE_FLAGS);
        if (q_wide_flags & 3) != 0 || (r_mode & 1) != 0 || rows_u > 16 {
            let n_u = super::arg_u64(args_u, Q_N) as i32;
            if n_u != 640 || super::arg_u64(args_u, R_MS) == 0 {
                if !cx.is_barrier_walk() {
                    super::refuse_trap();
                }
                return;
            }
            let r_tile_bm = super::arg_u64(args_u, R_TILE_BM);
            let bm_sel: u32 = if r_tile_bm == 128 {
                128
            } else if r_tile_bm == 32 && rows_u <= 512 {
                32
            } else if (q_wide_flags & 2) != 0 {
                128
            } else if rows_u > 512 {
                if r_tile_bm == 64 || (q_wide_flags & 1) != 0 {
                    64
                } else {
                    128
                }
            } else if rows_u >= 64 {
                32
            } else {
                64
            };
            if bm_sel == 128 {
                run_pre_wide_bm128(cx, args_u, bx_u, tid_u, l_u, rows_u);
            } else if bm_sel == 32 {
                run_pre_wide_bm32(cx, args_u, bx_u, tid_u, l_u, rows_u);
            } else {
                run_pre_wide_bm64(cx, args_u, bx_u, tid_u, l_u, rows_u);
            }
            return;
        }
    }

    if raw_live_u == 0 && rows_u > super::fused::VERIFY_W {
        let k_iters = ((super::arg_u64(args_u, Q_K) as i32) / 64) as u32;
        let n_u = super::arg_u64(args_u, Q_N) as i32;
        if (k_iters & 1) == 0 && n_u == 640 {
            run_pre_u16_fast(cx, args_u, bx_u, tid_u, l_u, rows_u, active_rows_u);
            return;
        }
    }

    if raw_live_u != 0 || rows_u <= super::fused::VERIFY_W {
        run_verify_v16_parity(cx, args_u, bx_u, tid_u, l_u, rows_u, active_rows_u);
        return;
    }

    if !cx.is_barrier_walk() {
        super::refuse_trap();
    }
}

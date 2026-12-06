// Stage `attn_part` (id S_ATTN_PART = 13). Contract: ../fused.rs.
// Phase 3 (`p3_02`):
//   - Eliminates `144 B` `[T; PRE_PW]` stack arrays in `run_pre` via scalarized
//     two-head-per-warp `pre_sweep_h2` (`0 B` `__local_depot`, `0` `.local` ops).
//   - Rewrites `pre_stage` with `PRE_TILE_BYTES = 416` (`PRE_TP = 29`) warp-per-pos
//     coalesced `ld.global.v4.u32` (`K`/`V`/`VS`) + `ld.global.u16` (`KS`) (`0` div/102).
//   - Scales prefill partial bank `PART_SLOTS = 24 * 256` (`chunks = 15` -> `360` CTAs
//     = `95.7%` 1-wave SM120 fill) and preserves Phase 2 (`p2_10` / `#579`) `VERIFY_W = 8` +
//     `prefix + width <= maxp` + `cx.ap_row` (`ROW_ACCESS`).
//   - Snaps decode `chunks <= 125` (`1500` CTAs = `99.7%` 4-wave fill, `0` Wave 5),
//     hoists descriptor null guards to prologue, drops dead `% ring_cap` (`slot = p`),
//     and adds `D=2` (`p + 8`) explicit `ld.global.*` `K8V4` prefetch.
use super::fused::{Ctx, FUSED_CTAS, FUSED_INC};
use super::*;

pub const BLOCK: usize = 256;
pub const SH_F32: usize = 3104;

const A_MAXP: usize = 13 * 64;
const A_CSLOT: usize = 13 * 64 + 2;
const A_PAGETBL: usize = 13 * 64 + 3;
const A_MAX_PAGES: usize = 13 * 64 + 4;
const A_AGENTS: usize = 13 * 64 + 5;

/// Stage-3 F3/F4 cross-window slots (`S_QSA_Q` zero-allocated `d_qsa_ctr` word `+1`,
/// `S_QSA_PREP` norm/KV/Q inputs) and SMEM offsets inside `SH_F32 = 3104` (`0` new SMEM).
const A_QSA_CTR: usize = super::fused::S_QSA_Q as usize * super::fused::ARG_STRIDE + 7;
const A_PREP_BASE: usize = super::fused::S_QSA_PREP as usize * super::fused::ARG_STRIDE;
const A_PREP_QN: usize = A_PREP_BASE + 0;
const A_PREP_KN: usize = A_PREP_BASE + 1;
const A_PREP_KV: usize = A_PREP_BASE + 2;
const A_PREP_VV: usize = A_PREP_BASE + 4;
const A_PREP_QF: usize = A_PREP_BASE + 5;
const A_PREP_DPOS: usize = A_PREP_BASE + 7;
const A_CUR_SLOT: usize = super::fused::S_QSA_Q as usize * super::fused::ARG_STRIDE + 2; // 642: d_cur [2560]
const PQ_X_SLOT: usize = super::fused::P_QSA_Q as usize * super::fused::ARG_STRIDE + 0;  // 3072: b.cur [W, 2560]
const SPARSE_DECODE_MIN_NPOS: usize = 2052; // n_pos > 2051 -> sparse; n_pos <= 2051 -> exact dense
const SH_KCODE_OFF: usize = 512;
const SH_VCODE_OFF: usize = 576;
const SH_VSCALE_OFF: usize = 608;
const SH_KSCALE_OFF: usize = 624;
const SH_FLAG_OFF: usize = 3096;

const _: () = assert!(
    A_QSA_CTR == 647
        && A_CUR_SLOT == 642
        && PQ_X_SLOT == 3072
        && A_PREP_QN == 768
        && A_PREP_KN == 769
        && A_PREP_KV == 770
        && A_PREP_VV == 772
        && A_PREP_QF == 773
        && A_PREP_DPOS == 775
        && SH_KSCALE_OFF + 2 <= 1024
        && SH_FLAG_OFF < SH_F32
        && 24 <= FUSED_CTAS
);

#[inline(always)]
unsafe fn kv_phys_slot(p: usize, pagetbl_si: *const u32) -> usize {
    if pagetbl_si.is_null() {
        p
    } else {
        let pp = *pagetbl_si.add(p >> 9);
        if pp == u32::MAX {
            ptx_asm!("trap;");
        }
        (pp as usize) * 512 + (p & 511)
    }
}

const BANK: usize = super::fused::S_MOE_ROUTER as usize * super::fused::ARG_STRIDE;
const A_DONE: usize = BANK + 0;
const A_NBOUND: usize = BANK + 3;

/// Zero-triggered wiring tripwire: call this INSTEAD of returning quietly when
/// this port cannot execute. One thread of one CTA writes, so the poison is
/// exactly FUSED_INC per triggering port call, never per CTA.
#[inline(always)]
unsafe fn zero_triggered(cx: &Ctx) {
    let done = cx.a64(A_DONE) as *mut u64;
    let n_bound = cx.a64(A_NBOUND);
    if done.is_null() || n_bound == 0 {
        if !cx.is_barrier_walk() {
            super::refuse_trap();
        }
        return;
    }
    if cx.bx == 0 && cx.tid == 0 {
        let d = done as *mut u64;
        ptx_asm!("red.release.gpu.add.u64 [%0], %1;", in("l") d, in("l") FUSED_INC);
    }
}

/// L1-A5: Hardware PTX 9.1 `cvt.rn.bf16x2.e2m1x2` + S01 `0x8 -> +0.0` mask via
/// `super::cvt_e2m1x2_bf16x2_s01` (`0`-ULP bit-exact vs `e2m1_val`, 1 hw op per pair).
#[inline(always)]
unsafe fn cvt_e2m1x2_f32_s01(byte_u32: u32) -> (f32, f32) {
    let p = super::cvt_e2m1x2_bf16x2_s01(byte_u32);
    (f32::from_bits(p << 16), f32::from_bits(p & 0xFFFF_0000))
}

/// Stage-6 L2 `evict_normal` cache policy (`PTX ISA 7.4+`, SM_80+), overriding Mode-1
/// `CU_ACCESS_POLICY_WINDOW` `missProp = STREAMING` (`evict_first`) so KV cache lines stay
/// L2-resident across all 12 Q-heads sharing each KV head and across consecutive decode steps.
#[inline(always)]
unsafe fn attn_l2_policy_evict_normal() -> u64 {
    let policy: u64;
    ptx_asm!(
        "createpolicy.fractional.L2::evict_normal.b64 %0, %1;",
        out("=l") policy,
        in("f") 1.0f32,
    );
    policy
}

#[inline(always)]
unsafe fn attn_ld_l2norm_u64(p: *const u8, policy: u64) -> u64 {
    let v: u64;
    ptx_asm!(
        "ld.global.L2::cache_hint.b64 %0, [%1], %2;",
        out("=l") v,
        in("l") p,
        in("l") policy,
    );
    v
}

#[inline(always)]
unsafe fn attn_ld_l2norm_u32(p: *const u8, policy: u64) -> u32 {
    let v: u32;
    ptx_asm!(
        "ld.global.L2::cache_hint.b32 %0, [%1], %2;",
        out("=r") v,
        in("l") p,
        in("l") policy,
    );
    v
}

#[inline(always)]
unsafe fn attn_ld_l2norm_u8(p: *const u8, policy: u64) -> u32 {
    let v: u32;
    ptx_asm!(
        "ld.global.L2::cache_hint.b8 %0, [%1], %2;",
        out("=r") v,
        in("l") p,
        in("l") policy,
    );
    v
}

/// Hardware Blackwell E4M3x4 -> F32x4 unpack (`cvt.rn.f16x2.e4m3x2` + `cvt.f32.f16`)
/// without redundant SWAR NaN clamp (`kv_pack_k_encode` saturates finite K codes to `<= 448.0`,
/// matching `qsa_kv.rs:52` bit-for-bit).
#[inline(always)]
unsafe fn cvt_e4m3x4_f32x4_hw(four: u32) -> (f32, f32, f32, f32) {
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
        in("r") four,
    );
    (fa, fb, fc, fd)
}

/// Hardware Blackwell E4M3x2 -> F32x2 unpack without redundant SWAR NaN clamp.
#[inline(always)]
unsafe fn cvt_e4m3x2_f32_hw(w16: u32) -> (f32, f32) {
    let (fa, fb): (f32, f32);
    ptx_asm!(
        "{ .reg .b16 %%hp, %%h0, %%h1; .reg .b32 %%f2; \
           cvt.u16.u32 %%hp, %2; \
           cvt.rn.f16x2.e4m3x2 %%f2, %%hp; \
           mov.b32 {%%h0, %%h1}, %%f2; \
           cvt.f32.f16 %0, %%h0; \
           cvt.f32.f16 %1, %%h1; }",
        out("=f") fa,
        out("=f") fb,
        in("r") w16,
    );
    (fa, fb)
}

/// Stage-6 hardware `cvt.rn.f16x2.e2m1x2` + `mul.rn.f16x2` V-dequant with S01 `0x8 -> +0.0`
/// mask. Every `(e2m1, e4m3)` product has `<= 6` significand bits and exponent in `[2^-10, 2688]`,
/// strictly exact in FP16 normal range (`0`-ULP bit-identical to `cvt_rn_f16x2(e2m1_val * s)`).
#[inline(always)]
unsafe fn cvt_e2m1x2_f16x2_scaled_s01(byte_u32: u32, sc_f16x2: u32) -> u32 {
    let nz = (byte_u32 | (byte_u32 >> 1) | (byte_u32 >> 2)) & 0x11;
    let clean = ((byte_u32 & 0xFF) & !((!nz & 0x11) << 3)) as u16;
    let out: u32;
    ptx_asm!(
        "{ .reg .b8 %%t0, %%tz; .reg .b32 %%v2; \
           mov.b16 {%%t0, %%tz}, %1; \
           cvt.rn.f16x2.e2m1x2 %%v2, %%t0; \
           mul.rn.f16x2 %0, %%v2, %2; }",
        out("=r") out,
        in("h") clean,
        in("r") sc_f16x2,
    );
    out
}

/// Shared decode split-K chunk count between `fused_st_attn_part::{run, run_fused_prep_attn,
/// run_verify}` and `fused_st_attn_merge::run`.
/// - `n_pos <= 64`: single-pass (`chunks = 1`, `<= 8` iters/warp -> `run_fused_prep_attn`
///   takes the zero-partial, zero-atomic `HB = 1` 24-CTA fast path).
/// - `64 < n_pos < 500`: `((n_pos + 7) / 8).min(62)` (restores full multi-CTA split-K
///   parallelism across `376` CTAs, eliminating the Stage-5 24-CTA serial bottleneck).
/// - `n_pos >= 500`: `((n_pos + 14) / 16).min(125)`, snapped onto 188-SM (`376`-CTA,
///   `12` CTAs/chunk) wave boundaries (`125 / 94 / 62 / 31`).
#[inline(always)]
pub(crate) fn decode_attn_chunks(n_pos: usize) -> usize {
    let c = if n_pos <= 64 {
        1
    } else if n_pos >= 500 {
        ((n_pos + 14) / 16).min(125)
    } else {
        ((n_pos + 7) / 8).min(62)
    };
    if c > 125 {
        125
    } else if c > 94 && c <= 98 {
        94
    } else if c > 62 && c <= 66 {
        62
    } else if c > 31 && c <= 34 {
        31
    } else {
        c
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn part_reduce_8warp(
    red: *mut f32,
    tid: usize,
    warp_id: usize,
    lane: usize,
    mv: f32,
    lv: f32,
    a0: f32,
    a1: f32,
    a2: f32,
    a3: f32,
    a4: f32,
    a5: f32,
    a6: f32,
    a7: f32,
) -> (f32, f32, f32) {
    let base = warp_id * 256;
    *red.add(base + lane) = a0;
    *red.add(base + 32 + (lane ^ 4)) = a1;
    *red.add(base + 64 + (lane ^ 8)) = a2;
    *red.add(base + 96 + (lane ^ 12)) = a3;
    *red.add(base + 128 + (lane ^ 16)) = a4;
    *red.add(base + 160 + (lane ^ 20)) = a5;
    *red.add(base + 192 + (lane ^ 24)) = a6;
    *red.add(base + 224 + (lane ^ 28)) = a7;
    if lane == 0 {
        *red.add(2048 + warp_id) = mv;
        *red.add(2056 + warp_id) = lv;
    }
    thread::sync_threads();

    let mut gm = -1e30f32;
    for w in 0..8 {
        let mw = *red.add(2048 + w);
        if mw > gm {
            gm = mw;
        }
    }
    let tr = tid & 7;
    let tl_lane = tid >> 3;
    let red_off = tr * 32 + (tl_lane ^ (tr * 4));
    let mut gl = 0.0f32;
    let mut gacc = 0.0f32;
    for w in 0..8 {
        let f = (*red.add(2048 + w) - gm).exp();
        gl += *red.add(2056 + w) * f;
        gacc += *red.add(w * 256 + red_off) * f;
    }
    (gm, gl, gacc)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn part_merge_head(
    red: *mut f32,
    part: *mut f32,
    partm: *mut f32,
    partl: *mut f32,
    h: usize,
    c: usize,
    chunks: usize,
    tid: usize,
    warp_id: usize,
    lane: usize,
    mv: f32,
    lv: f32,
    a0: f32,
    a1: f32,
    a2: f32,
    a3: f32,
    a4: f32,
    a5: f32,
    a6: f32,
    a7: f32,
) {
    let (gm, gl, gacc) = part_reduce_8warp(
        red, tid, warp_id, lane, mv, lv, a0, a1, a2, a3, a4, a5, a6, a7,
    );
    let idx = h * chunks + c;
    *part.add(idx * 256 + tid) = gacc;
    if tid == 0 {
        *partm.add(idx) = gm;
        *partl.add(idx) = gl;
    }
    thread::sync_threads();
}

#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    const HB: usize = 2;
    const NG: usize = 12 / HB;
    if (l as usize + 1) % 4 != 0 || cx.is_barrier_walk() {
        return;
    }
    let dtb = cx.dt as *const u64;
    if dtb.is_null() {
        return;
    }
    let maxp = cx.a64(A_MAXP) as usize;
    let cslot = cx.a64(A_CSLOT) as usize;
    let pagetbl = cx.ap::<u32>(A_PAGETBL) as *const u32;
    let max_pages = cx.a64(A_MAX_PAGES) as usize;
    let agents = cx.a64(A_AGENTS) as usize;
    let tk = mg_ptr(dtb, MG_D_TOKPOS as usize) as *const i32;
    if tk.is_null() {
        zero_triggered(cx);
        return;
    }
    let n_pos_i32 = *tk.add(2);
    let si_i32 = *tk.add(3);
    if n_pos_i32 < 0 || si_i32 < 0 || agents == 0 || (si_i32 as usize) >= agents || cslot == 0 {
        zero_triggered(cx);
        return;
    }
    let n_pos = n_pos_i32 as usize;
    let si = si_i32 as usize;
    let paged_ok =
        !pagetbl.is_null() && max_pages > 0 && cslot <= max_pages * 512 && maxp % 512 == 0;
    let seg_ok = pagetbl.is_null() && si * cslot + n_pos <= maxp;
    if n_pos > cslot || (!paged_ok && !seg_ok) {
        zero_triggered(cx);
        return;
    }
    // Hoist GUARD 3 and GUARD 4 descriptor checks to stage prologue (run 1x per CTA
    // instead of 5x inside while vb < nv). Pointers part/partm/partl stay unmaterialized
    // until after the p-loop per C03 live-range cut 2.
    if mg_ptr(dtb, super::qsa_kv::MG_D_KCODE as usize) == 0
        || mg_ptr(dtb, super::qsa_kv::MG_D_KSCALE as usize) == 0
        || mg_ptr(dtb, super::qsa_kv::MG_D_VCODE as usize) == 0
        || mg_ptr(dtb, super::qsa_kv::MG_D_VSCALE as usize) == 0
        || mg_ptr(dtb, MG_D_QNORMED as usize) == 0
        || mg_ptr(dtb, MG_D_ATTN_PART as usize) == 0
        || mg_ptr(dtb, MG_D_ATTN_PARTM as usize) == 0
        || mg_ptr(dtb, MG_D_ATTN_PARTL as usize) == 0
    {
        zero_triggered(cx);
        return;
    }

    let mut dt_u = cx.dt;
    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut l_u = l;
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    let cx = Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt: dt_u,
        wt: 1,
        args: args_u,
        aux: 0,
    };
    let dtb = dt_u as *const u64;
    let n_pos_u = (*(mg_ptr(dtb, MG_D_TOKPOS as usize) as *const i32).add(2)) as u32;
    let chunks_u = decode_attn_chunks(n_pos_u as usize) as u32;
    let qsm = cx.sh_f32(0);
    let nv = (NG as u32) * chunks_u * 2;
    let mut vb = bx_u;
    while vb < nv {
        let g = vb % (NG as u32);
        let cc = vb / (NG as u32);
        let c = cc % chunks_u;
        let kvh = cc / chunks_u;
        let qidx = ((l_u + 1) / 4 - 1) as usize;
        let maxp = cx.a64(A_MAXP) as usize;
        let pagetbl = cx.ap::<u32>(A_PAGETBL) as *const u32;
        let si = (*(mg_ptr(dtb, MG_D_TOKPOS as usize) as *const i32).add(3)) as usize;
        let (pagetbl_si, layer_cbase) = if pagetbl.is_null() {
            let cslot = cx.a64(A_CSLOT) as usize;
            (core::ptr::null(), qidx * maxp + si * cslot)
        } else {
            let max_pages = cx.a64(A_MAX_PAGES) as usize;
            (pagetbl.add(si * max_pages), qidx * maxp)
        };
        let kc = (mg_ptr(dtb, super::qsa_kv::MG_D_KCODE as usize) as *const u8)
            .add(layer_cbase * 512 + (kvh as usize) * 256);
        let ks = (mg_ptr(dtb, super::qsa_kv::MG_D_KSCALE as usize) as *const u8)
            .add(layer_cbase * 4 + (kvh as usize) * 2);
        let vc = (mg_ptr(dtb, super::qsa_kv::MG_D_VCODE as usize) as *const u8)
            .add(layer_cbase * 256 + (kvh as usize) * 128);
        let vs = (mg_ptr(dtb, super::qsa_kv::MG_D_VSCALE as usize) as *const u8)
            .add(layer_cbase * 32 + (kvh as usize) * 16);

        // GUARD 4 proved n_pos <= cslot, so scan_len = n_pos, p_start = 0, slot = p.
        let per = (n_pos_u + chunks_u - 1) / chunks_u;
        let begin = c * per;
        let end = if begin + per < n_pos_u {
            begin + per
        } else {
            n_pos_u
        };
        let tid = tid_u as usize;
        let lane = (tid_u & 31) as usize;
        let warp_id = tid_u >> 5;
        let d0 = lane * 8;
        let kg = lane >> 4;
        let vg = lane >> 1;
        let h0 = (kvh * 12 + g * (HB as u32)) as usize;

        let q_r = tid & 7;
        let q_l = tid >> 3;
        let q_col = q_l ^ (q_r * 4);
        let q = mg_ptr(dtb, MG_D_QNORMED as usize) as *const f32;
        for j in 0..HB {
            *qsm.add(j * 256 + q_r * 32 + q_col) = *q.add((h0 + j) * 256 + tid);
        }
        thread::sync_threads();

        let mut m0 = -1e30f32;
        let mut l0 = 0.0f32;
        let (mut a0_0, mut a0_1, mut a0_2, mut a0_3, mut a0_4, mut a0_5, mut a0_6, mut a0_7) = (
            0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32,
        );
        let mut m1 = -1e30f32;
        let mut l1 = 0.0f32;
        let (mut a1_0, mut a1_1, mut a1_2, mut a1_3, mut a1_4, mut a1_5, mut a1_6, mut a1_7) = (
            0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32,
        );

        let mut p = begin + warp_id;
        if p < end {
            let l2_pol = attn_l2_policy_evict_normal();
            let dp0 = kv_phys_slot(p as usize, pagetbl_si);
            let mut kw = attn_ld_l2norm_u64(kc.add(dp0 * 512 + d0), l2_pol);
            let mut vp = attn_ld_l2norm_u32(vc.add(dp0 * 256 + lane * 4), l2_pol);
            let mut vs_r = attn_ld_l2norm_u8(vs.add(dp0 * 32 + vg), l2_pol);
            let mut ks_r = attn_ld_l2norm_u8(ks.add(dp0 * 4 + kg), l2_pol);

            while p < end {
                let p_next = p + 8;
                let mut nkw = 0u64;
                let mut nvp = 0u32;
                let mut nvs = 0u32;
                let mut nks = 0u32;
                if p_next < end {
                    let dpn = kv_phys_slot(p_next as usize, pagetbl_si);
                    nkw = attn_ld_l2norm_u64(kc.add(dpn * 512 + d0), l2_pol);
                    nvp = attn_ld_l2norm_u32(vc.add(dpn * 256 + lane * 4), l2_pol);
                    nvs = attn_ld_l2norm_u8(vs.add(dpn * 32 + vg), l2_pol);
                    nks = attn_ld_l2norm_u8(ks.add(dpn * 4 + kg), l2_pol);
                }

                let (k0, k1, k2, k3) = cvt_e4m3x4_f32x4_hw(kw as u32);
                let (k4, k5, k6, k7) = cvt_e4m3x4_f32x4_hw((kw >> 32) as u32);
                let kf = e8m0_to_f32(ks_r as u8);

                let mut dot0 = ((*qsm.add(lane) * k0 + *qsm.add(32 + (lane ^ 4)) * k1)
                    + (*qsm.add(64 + (lane ^ 8)) * k2 + *qsm.add(96 + (lane ^ 12)) * k3)
                    + ((*qsm.add(128 + (lane ^ 16)) * k4 + *qsm.add(160 + (lane ^ 20)) * k5)
                        + (*qsm.add(192 + (lane ^ 24)) * k6 + *qsm.add(224 + (lane ^ 28)) * k7)))
                    * kf;
                let mut dot1 = ((*qsm.add(256 + lane) * k0 + *qsm.add(288 + (lane ^ 4)) * k1)
                    + (*qsm.add(320 + (lane ^ 8)) * k2 + *qsm.add(352 + (lane ^ 12)) * k3)
                    + ((*qsm.add(384 + (lane ^ 16)) * k4 + *qsm.add(416 + (lane ^ 20)) * k5)
                        + (*qsm.add(448 + (lane ^ 24)) * k6 + *qsm.add(480 + (lane ^ 28)) * k7)))
                    * kf;

                let mut off = 16u32;
                while off > 0 {
                    dot0 += warp::shuffle_xor_f32(dot0, off);
                    dot1 += warp::shuffle_xor_f32(dot1, off);
                    off >>= 1;
                }

                let sc0 = dot0 * 0.0625;
                let mn0 = if sc0 > m0 { sc0 } else { m0 };
                let c0 = (m0 - mn0).exp();
                let w0 = (sc0 - mn0).exp();
                m0 = mn0;
                l0 = l0 * c0 + w0;

                let sc1 = dot1 * 0.0625;
                let mn1 = if sc1 > m1 { sc1 } else { m1 };
                let c1 = (m1 - mn1).exp();
                let w1 = (sc1 - mn1).exp();
                m1 = mn1;
                l1 = l1 * c1 + w1;

                let vsc = cvt_e4m3_f32_hw(vs_r as u8);
                let (e0, e1) = cvt_e2m1x2_f32_s01(vp);
                let v0 = vsc * e0;
                let v1 = vsc * e1;
                a0_0 = a0_0 * c0 + w0 * v0;
                a0_1 = a0_1 * c0 + w0 * v1;
                a1_0 = a1_0 * c1 + w1 * v0;
                a1_1 = a1_1 * c1 + w1 * v1;
                let (e2, e3) = cvt_e2m1x2_f32_s01(vp >> 8);
                let v2 = vsc * e2;
                let v3 = vsc * e3;
                a0_2 = a0_2 * c0 + w0 * v2;
                a0_3 = a0_3 * c0 + w0 * v3;
                a1_2 = a1_2 * c1 + w1 * v2;
                a1_3 = a1_3 * c1 + w1 * v3;
                let (e4, e5) = cvt_e2m1x2_f32_s01(vp >> 16);
                let v4 = vsc * e4;
                let v5 = vsc * e5;
                a0_4 = a0_4 * c0 + w0 * v4;
                a0_5 = a0_5 * c0 + w0 * v5;
                a1_4 = a1_4 * c1 + w1 * v4;
                a1_5 = a1_5 * c1 + w1 * v5;
                let (e6, e7) = cvt_e2m1x2_f32_s01(vp >> 24);
                let v6 = vsc * e6;
                let v7 = vsc * e7;
                a0_6 = a0_6 * c0 + w0 * v6;
                a0_7 = a0_7 * c0 + w0 * v7;
                a1_6 = a1_6 * c1 + w1 * v6;
                a1_7 = a1_7 * c1 + w1 * v7;

                kw = nkw;
                vp = nvp;
                vs_r = nvs;
                ks_r = nks;
                p = p_next;
            }
        }

        let red = cx.sh_f32(1024);
        let part = mg_ptr(dtb, MG_D_ATTN_PART as usize) as *mut f32;
        let partm = mg_ptr(dtb, MG_D_ATTN_PARTM as usize) as *mut f32;
        let partl = mg_ptr(dtb, MG_D_ATTN_PARTL as usize) as *mut f32;

        part_merge_head(
            red,
            part,
            partm,
            partl,
            h0,
            c as usize,
            chunks_u as usize,
            tid,
            warp_id as usize,
            lane,
            m0,
            l0,
            a0_0,
            a0_1,
            a0_2,
            a0_3,
            a0_4,
            a0_5,
            a0_6,
            a0_7,
        );

        part_merge_head(
            red,
            part,
            partm,
            partl,
            h0 + 1,
            c as usize,
            chunks_u as usize,
            tid,
            warp_id as usize,
            lane,
            m1,
            l1,
            a1_0,
            a1_1,
            a1_2,
            a1_3,
            a1_4,
            a1_5,
            a1_6,
            a1_7,
        );

        vb += FUSED_CTAS as u32;
    }
}

/// Stage-5 `HB = 1` (`chunks_u == 1`, `n_pos <= 512`, `24` CTAs = `1` head/CTA)
/// fast path for `run_fused_prep_attn`:
///   - `vb = bx_u in 0..24`, `kvh = vb / 12` (`0` for `0..12`, `1` for `12..24`), `h = vb`.
///   - `write_kv = (vb % 12) == 0` -> fires ONLY for `vb == 0` (`kvh = 0`) and `vb == 12`
///     (`kvh = 1`), persisting `(k_new, v_new)` to global KV cache exactly ONCE per KV head.
///   - Phase 1: 3 concurrent warps — `warp 0` `q_prep_to_qsm_warp`, `warp 1` `k_stage_pack_warp`,
///     `warp 2` `v_pack_warp` (when `need_kv`).
///   - Phase 2: single-head `D=2` KV sweep (`p = warp_id, stride = 8`, `q0..q7` hoisted in
///     registers, logical page-0 base folded into `kc/ks/vc/vs` since `n_pos <= 512`), `1x`
///     `part_reduce_8warp` + direct normalization into `sh[0..256]`.
///   - Phase 3: direct `finalize_head1_decode` (`hadamard256_sh` + `d_qfull` gate -> `d_qsa_attn`,
///     `0` `d_attn_part`, `0` `d_qsa_ctr` atomics, `0` `merge_pair2_decode`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_fused_prep_attn_single_chunk_h1(
    cx: &Ctx,
    mut dt_u: u64,
    mut args_u: u64,
    mut vb: u32,
    mut tid_u: u32,
    mut l_u: u32,
    mut n_pos_u: u32,
    mut raw_pos_u: u32,
) {
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") vb,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") n_pos_u,
        inout("+r") raw_pos_u,
        clobber("memory"),
    );

    // ---- Phase 1: Concurrent 3-warp inline Q + K + V prep prologue ---------
    {
        let kvh = if vb < 12 { 0u32 } else { 1u32 };
        let h = vb as usize;
        let chunk_has_raw = raw_pos_u < n_pos_u;
        let write_kv = vb == 0 || vb == 12;
        let need_kv = chunk_has_raw || write_kv;
        let warp_id = tid_u >> 5;
        let lane_u = tid_u & 31;

        if warp_id == 0 {
            let qidx = ((l_u + 1) / 4 - 1) as usize;
            let qn_tab = arg_u64(args_u, A_PREP_QN) as *const u64;
            let qn = *qn_tab.add(qidx) as *const f32;
            let qf = arg_u64(args_u, A_PREP_QF) as *const f32;
            super::fused_st_qsa_prep::q_prep_to_qsm_warp(
                qf.add(h * 512),
                qn,
                cx.sh_f32(0),
                raw_pos_u,
                lane_u,
            );
        } else if warp_id == 1 && need_kv {
            let qidx = ((l_u + 1) / 4 - 1) as usize;
            let kn_tab = arg_u64(args_u, A_PREP_KN) as *const u64;
            let kn = *kn_tab.add(qidx) as *const f32;
            let kv = arg_u64(args_u, A_PREP_KV) as *const f32;
            let (kc_w, ks_w) = if write_kv {
                let dtb = dt_u as *const u64;
                let maxp = arg_u64(args_u, A_MAXP) as usize;
                let pagetbl = arg_u64(args_u, A_PAGETBL) as *const u32;
                let si = (*(mg_ptr(dtb, MG_D_TOKPOS as usize) as *const i32).add(3)) as usize;
                let (pagetbl_si, layer_cbase) = if pagetbl.is_null() {
                    let cslot = arg_u64(args_u, A_CSLOT) as usize;
                    (core::ptr::null(), qidx * maxp + si * cslot)
                } else {
                    let max_pages = arg_u64(args_u, A_MAX_PAGES) as usize;
                    (pagetbl.add(si * max_pages), qidx * maxp)
                };
                let dp_w = kv_phys_slot(raw_pos_u as usize, pagetbl_si);
                let off_pos = layer_cbase + dp_w;
                (
                    (mg_ptr(dtb, super::qsa_kv::MG_D_KCODE as usize) as *mut u8)
                        .add(off_pos * 512 + (kvh as usize) * 256),
                    (mg_ptr(dtb, super::qsa_kv::MG_D_KSCALE as usize) as *mut u8)
                        .add(off_pos * 4 + (kvh as usize) * 2),
                )
            } else {
                (core::ptr::null_mut(), core::ptr::null_mut())
            };
            super::fused_st_qsa_prep::k_stage_pack_warp(
                kv.add((kvh as usize) * 256),
                kn,
                cx.sh_f32(1024),
                cx.sh_f32(SH_KCODE_OFF) as *mut u32,
                cx.sh_f32(SH_KSCALE_OFF) as *mut u32,
                kc_w,
                ks_w,
                write_kv,
                raw_pos_u,
                lane_u,
            );
        } else if warp_id == 2 && need_kv {
            let vv = arg_u64(args_u, A_PREP_VV) as *const f32;
            let (vc_w, vs_w) = if write_kv {
                let dtb = dt_u as *const u64;
                let qidx = ((l_u + 1) / 4 - 1) as usize;
                let maxp = arg_u64(args_u, A_MAXP) as usize;
                let pagetbl = arg_u64(args_u, A_PAGETBL) as *const u32;
                let si = (*(mg_ptr(dtb, MG_D_TOKPOS as usize) as *const i32).add(3)) as usize;
                let (pagetbl_si, layer_cbase) = if pagetbl.is_null() {
                    let cslot = arg_u64(args_u, A_CSLOT) as usize;
                    (core::ptr::null(), qidx * maxp + si * cslot)
                } else {
                    let max_pages = arg_u64(args_u, A_MAX_PAGES) as usize;
                    (pagetbl.add(si * max_pages), qidx * maxp)
                };
                let dp_w = kv_phys_slot(raw_pos_u as usize, pagetbl_si);
                let off_pos = layer_cbase + dp_w;
                (
                    (mg_ptr(dtb, super::qsa_kv::MG_D_VCODE as usize) as *mut u8)
                        .add(off_pos * 256 + (kvh as usize) * 128),
                    (mg_ptr(dtb, super::qsa_kv::MG_D_VSCALE as usize) as *mut u8)
                        .add(off_pos * 32 + (kvh as usize) * 16),
                )
            } else {
                (core::ptr::null_mut(), core::ptr::null_mut())
            };
            super::fused_st_qsa_prep::v_pack_warp(
                vv.add((kvh as usize) * 256),
                cx.sh_f32(1280),
                cx.sh_f32(SH_VCODE_OFF) as *mut u32,
                cx.sh_f32(SH_VSCALE_OFF) as *mut u32,
                vc_w,
                vs_w,
                write_kv,
                lane_u,
            );
        }
    }
    thread::sync_threads();
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") vb,
        inout("+r") n_pos_u,
        inout("+r") raw_pos_u,
        clobber("memory"),
    );

    // ---- Phase 2: Single-head K8V4 D=2 sweep + 1x 8-warp reduction ---------
    {
        let dtb = dt_u as *const u64;
        let kvh = if vb < 12 { 0usize } else { 1usize };
        let qidx = ((l_u + 1) / 4 - 1) as usize;
        let maxp = arg_u64(args_u, A_MAXP) as usize;
        let pagetbl = arg_u64(args_u, A_PAGETBL) as *const u32;
        let si = (*(mg_ptr(dtb, MG_D_TOKPOS as usize) as *const i32).add(3)) as usize;
        // `chunks_u == 1` holds iff `n_pos_u <= 64`, so all `p in 0..n_pos_u` reside on
        // logical page 0 (`p >> 9 == 0`, `p & 511 == p`). Fold page-0 base once before loop.
        let base_pos = if pagetbl.is_null() {
            let cslot = arg_u64(args_u, A_CSLOT) as usize;
            qidx * maxp + si * cslot
        } else {
            let max_pages = arg_u64(args_u, A_MAX_PAGES) as usize;
            let pp0 = *pagetbl.add(si * max_pages);
            if pp0 == u32::MAX {
                ptx_asm!("trap;");
            }
            qidx * maxp + (pp0 as usize) * 512
        };
        let kc = (mg_ptr(dtb, super::qsa_kv::MG_D_KCODE as usize) as *const u8)
            .add(base_pos * 512 + kvh * 256);
        let ks = (mg_ptr(dtb, super::qsa_kv::MG_D_KSCALE as usize) as *const u8)
            .add(base_pos * 4 + kvh * 2);
        let vc = (mg_ptr(dtb, super::qsa_kv::MG_D_VCODE as usize) as *const u8)
            .add(base_pos * 256 + kvh * 128);
        let vs = (mg_ptr(dtb, super::qsa_kv::MG_D_VSCALE as usize) as *const u8)
            .add(base_pos * 32 + kvh * 16);

        let raw_target = if raw_pos_u < n_pos_u {
            raw_pos_u
        } else {
            u32::MAX
        };
        let tid = tid_u as usize;
        let lane = (tid_u & 31) as usize;
        let warp_id = tid_u >> 5;
        let d0 = lane * 8;
        let kg = lane >> 4;
        let vg = lane >> 1;

        let mut m0 = -1e30f32;
        let mut l0 = 0.0f32;
        let (mut a0_0, mut a0_1, mut a0_2, mut a0_3, mut a0_4, mut a0_5, mut a0_6, mut a0_7) = (
            0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32,
        );

        let mut p = warp_id;
        if p < n_pos_u {
            let qsm = cx.sh_f32(0);
            let sh_u32 = qsm as *const u32;
            let q0 = *qsm.add(lane);
            let q1 = *qsm.add(32 + (lane ^ 4));
            let q2 = *qsm.add(64 + (lane ^ 8));
            let q3 = *qsm.add(96 + (lane ^ 12));
            let q4 = *qsm.add(128 + (lane ^ 16));
            let q5 = *qsm.add(160 + (lane ^ 20));
            let q6 = *qsm.add(192 + (lane ^ 24));
            let q7 = *qsm.add(224 + (lane ^ 28));

            let l2_pol = attn_l2_policy_evict_normal();
            let mut kw: u64;
            let mut vp: u32;
            let mut vs_r: u32;
            let mut ks_r: u32;
            if p == raw_target {
                let k0w = *sh_u32.add(SH_KCODE_OFF + lane * 2);
                let k1w = *sh_u32.add(SH_KCODE_OFF + lane * 2 + 1);
                kw = (k0w as u64) | ((k1w as u64) << 32);
                vp = *sh_u32.add(SH_VCODE_OFF + lane);
                vs_r = *sh_u32.add(SH_VSCALE_OFF + vg);
                ks_r = *sh_u32.add(SH_KSCALE_OFF + kg);
            } else {
                let dp0 = p as usize;
                kw = attn_ld_l2norm_u64(kc.add(dp0 * 512 + d0), l2_pol);
                vp = attn_ld_l2norm_u32(vc.add(dp0 * 256 + lane * 4), l2_pol);
                vs_r = attn_ld_l2norm_u8(vs.add(dp0 * 32 + vg), l2_pol);
                ks_r = attn_ld_l2norm_u8(ks.add(dp0 * 4 + kg), l2_pol);
            }

            while p < n_pos_u {
                let p_next = p + 8;
                let mut nkw = 0u64;
                let mut nvp = 0u32;
                let mut nvs = 0u32;
                let mut nks = 0u32;
                if p_next < n_pos_u {
                    if p_next == raw_target {
                        let nk0w = *sh_u32.add(SH_KCODE_OFF + lane * 2);
                        let nk1w = *sh_u32.add(SH_KCODE_OFF + lane * 2 + 1);
                        nkw = (nk0w as u64) | ((nk1w as u64) << 32);
                        nvp = *sh_u32.add(SH_VCODE_OFF + lane);
                        nvs = *sh_u32.add(SH_VSCALE_OFF + vg);
                        nks = *sh_u32.add(SH_KSCALE_OFF + kg);
                    } else {
                        let dpn = p_next as usize;
                        nkw = attn_ld_l2norm_u64(kc.add(dpn * 512 + d0), l2_pol);
                        nvp = attn_ld_l2norm_u32(vc.add(dpn * 256 + lane * 4), l2_pol);
                        nvs = attn_ld_l2norm_u8(vs.add(dpn * 32 + vg), l2_pol);
                        nks = attn_ld_l2norm_u8(ks.add(dpn * 4 + kg), l2_pol);
                    }
                }

                let (k0, k1, k2, k3) = cvt_e4m3x4_f32x4_hw(kw as u32);
                let (k4, k5, k6, k7) = cvt_e4m3x4_f32x4_hw((kw >> 32) as u32);
                let kf = e8m0_to_f32(ks_r as u8);

                let mut dot0 = ((q0 * k0 + q1 * k1)
                    + (q2 * k2 + q3 * k3)
                    + ((q4 * k4 + q5 * k5) + (q6 * k6 + q7 * k7)))
                    * kf;

                let mut off = 16u32;
                while off > 0 {
                    dot0 += warp::shuffle_xor_f32(dot0, off);
                    off >>= 1;
                }

                let sc0 = dot0 * 0.0625;
                let mn0 = if sc0 > m0 { sc0 } else { m0 };
                let c0 = (m0 - mn0).exp();
                let w0 = (sc0 - mn0).exp();
                m0 = mn0;
                l0 = l0 * c0 + w0;

                let vsc = cvt_e4m3_f32_hw(vs_r as u8);
                let (e0, e1) = cvt_e2m1x2_f32_s01(vp);
                a0_0 = a0_0 * c0 + w0 * (vsc * e0);
                a0_1 = a0_1 * c0 + w0 * (vsc * e1);
                let (e2, e3) = cvt_e2m1x2_f32_s01(vp >> 8);
                a0_2 = a0_2 * c0 + w0 * (vsc * e2);
                a0_3 = a0_3 * c0 + w0 * (vsc * e3);
                let (e4, e5) = cvt_e2m1x2_f32_s01(vp >> 16);
                a0_4 = a0_4 * c0 + w0 * (vsc * e4);
                a0_5 = a0_5 * c0 + w0 * (vsc * e5);
                let (e6, e7) = cvt_e2m1x2_f32_s01(vp >> 24);
                a0_6 = a0_6 * c0 + w0 * (vsc * e6);
                a0_7 = a0_7 * c0 + w0 * (vsc * e7);

                kw = nkw;
                vp = nvp;
                vs_r = nvs;
                ks_r = nks;
                p = p_next;
            }
        }

        let red = cx.sh_f32(1024);
        let (_, gl0, gacc0) = part_reduce_8warp(
            red,
            tid,
            warp_id as usize,
            lane,
            m0,
            l0,
            a0_0,
            a0_1,
            a0_2,
            a0_3,
            a0_4,
            a0_5,
            a0_6,
            a0_7,
        );
        *cx.sh_f32(0).add(tid) = if gl0 > 0.0f32 {
            (0.0f32 + gacc0) / gl0
        } else {
            0.0f32
        };
        thread::sync_threads();
    }

    // ---- Phase 3: Inline H256 back-rotation + d_qfull gate -> d_qsa_attn ---
    super::fused_st_attn_merge::finalize_head1_decode(cx, dt_u, tid_u, vb);
}

/// Stage-3/Stage-5 F3 + F4: Fused `qsa_prep + attn_part + attn_merge` (`-24` barriers/pass).
///
/// - **Stage-5 `chunks_u == 1` (`n_pos <= 512`, `HB = 1`, `24` CTAs = `1` head/CTA)**:
///   Dispatches `run_fused_prep_attn_single_chunk_h1` for `bx_u < 24` (`kvh = bx_u / 12`,
///   `h = bx_u`, `write_kv = (bx_u % 12) == 0`), keeping `warp 0` `q_prep_to_qsm_warp`,
///   `warp 1` `k_stage_pack_warp`, and `warp 2` `v_pack_warp` concurrent, running a single-head
///   `D=2` KV sweep + `1x` `part_reduce_8warp`, and finalizing directly via
///   `finalize_head1_decode` (`0` `d_attn_part`, `0` `d_qsa_ctr` atomics, `0` `merge_pair2_decode`).
/// - **Multi-chunk `chunks_u > 1` (`n_pos > 512`, up to `262K`/`1M`, `HB = 2`, `12 * chunks_u` CTAs)**:
///   Prologue runs `4` warps in parallel per virtual CTA (`warps 0..1` Q prep, `warps 2..3` K/V
///   pack into CTA-local `sh[512..626]` with unique `g == 0` global KV write), writes
///   `part`/`partm`/`partl`, then `tid == 0` runs `atom.acq_rel.gpu.global.add.u32` on
///   zero-allocated `d_qsa_ctr[pair_id*16 + 1]` (word `+1`, self-reset on `old == chunks_u - 1`).
///   Last-chunk-wins CTA runs `fence.acquire.gpu` + `merge_pair2_decode` (`0`-ULP ascending `0..chunks_u`).
#[inline(always)]
pub(crate) unsafe fn run_fused_prep_attn(cx: &Ctx, l: u32) {
    const HB: usize = 2;
    const NG: usize = 12 / HB;
    if (l as usize + 1) % 4 != 0 || cx.is_barrier_walk() {
        return;
    }
    let dtb = cx.dt as *const u64;
    if dtb.is_null() {
        return;
    }
    let qidx_u = (l + 1) / 4 - 1;
    let maxp = cx.a64(A_MAXP) as usize;
    let cslot = cx.a64(A_CSLOT) as usize;
    let pagetbl = cx.ap::<u32>(A_PAGETBL) as *const u32;
    let max_pages = cx.a64(A_MAX_PAGES) as usize;
    let agents = cx.a64(A_AGENTS) as usize;
    let tk = mg_ptr(dtb, MG_D_TOKPOS as usize) as *const i32;
    let qn_tab = cx.ap::<u64>(A_PREP_QN) as *const u64;
    let kn_tab = cx.ap::<u64>(A_PREP_KN) as *const u64;
    let qsa_ctr = cx.ap::<u32>(A_QSA_CTR);
    if qidx_u >= 12
        || tk.is_null()
        || qn_tab.is_null()
        || kn_tab.is_null()
        || qsa_ctr.is_null()
        || cx.a64(A_PREP_KV) == 0
        || cx.a64(A_PREP_VV) == 0
        || cx.a64(A_PREP_QF) == 0
        || cx.a64(A_PREP_DPOS) == 0
    {
        zero_triggered(cx);
        return;
    }
    let qi = qidx_u as usize;
    if *qn_tab.add(qi) == 0 || *kn_tab.add(qi) == 0 {
        zero_triggered(cx);
        return;
    }
    let raw_pos_i32 = *tk.add(1);
    let n_pos_i32 = *tk.add(2);
    let si_i32 = *tk.add(3);
    if raw_pos_i32 < 0
        || n_pos_i32 < 0
        || si_i32 < 0
        || agents == 0
        || (si_i32 as usize) >= agents
        || cslot == 0
        || (raw_pos_i32 as usize) >= cslot
    {
        zero_triggered(cx);
        return;
    }
    let n_pos = n_pos_i32 as usize;
    let raw_pos = raw_pos_i32 as usize;
    let si = si_i32 as usize;
    let paged_ok =
        !pagetbl.is_null() && max_pages > 0 && cslot <= max_pages * 512 && maxp % 512 == 0;
    let seg_ok = pagetbl.is_null() && si * cslot + n_pos <= maxp && si * cslot + raw_pos < maxp;
    if n_pos > cslot || (!paged_ok && !seg_ok) {
        zero_triggered(cx);
        return;
    }
    if mg_ptr(dtb, super::qsa_kv::MG_D_KCODE as usize) == 0
        || mg_ptr(dtb, super::qsa_kv::MG_D_KSCALE as usize) == 0
        || mg_ptr(dtb, super::qsa_kv::MG_D_VCODE as usize) == 0
        || mg_ptr(dtb, super::qsa_kv::MG_D_VSCALE as usize) == 0
        || mg_ptr(dtb, MG_D_QFULL) == 0
        || mg_ptr(dtb, MG_D_QSA_ATTN) == 0
        || mg_ptr(dtb, MG_D_ATTN_PART as usize) == 0
        || mg_ptr(dtb, MG_D_ATTN_PARTM as usize) == 0
        || mg_ptr(dtb, MG_D_ATTN_PARTL as usize) == 0
    {
        zero_triggered(cx);
        return;
    }
    if n_pos == 0 {
        if cx.bx < 24 {
            let out = mg_ptr(dtb, MG_D_QSA_ATTN) as *mut f32;
            *out.add(cx.bx * 256 + cx.tid) = 0.0f32;
        }
        zero_triggered(cx);
        return;
    }
    let pagetbl_si_chk = if pagetbl.is_null() {
        core::ptr::null()
    } else {
        pagetbl.add(si * max_pages)
    };
    let _ = kv_phys_slot(raw_pos, pagetbl_si_chk);

    let mut dt_u = cx.dt;
    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut l_u = l;
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    let cx = Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt: dt_u,
        wt: 1,
        args: args_u,
        aux: 0,
    };
    let tk_p = mg_ptr(dt_u as *const u64, MG_D_TOKPOS as usize) as *const i32;
    let raw_pos_u = (*tk_p.add(1)) as u32;
    let n_pos_u = (*tk_p.add(2)) as u32;
    let chunks_u = decode_attn_chunks(n_pos_u as usize) as u32;
    if chunks_u == 1 {
        if bx_u < 24 {
            run_fused_prep_attn_single_chunk_h1(
                &cx, dt_u, args_u, bx_u, tid_u, l_u, n_pos_u, raw_pos_u,
            );
        }
        return;
    }
    let mut vb = bx_u;

    while vb < (NG as u32) * chunks_u * 2 {
        run_fused_prep_attn_chunk_body(
            &cx,
            dt_u,
            args_u,
            tid_u,
            l_u,
            vb,
            chunks_u,
            n_pos_u,
            raw_pos_u,
            core::ptr::null_mut(),
        );
        vb += FUSED_CTAS as u32;
    }
}

#[inline(always)]
unsafe fn s7_ld_relaxed_gpu_u32(ptr: *const u32) -> u32 {
    let v: u32;
    ptx_asm!(
        "ld.relaxed.gpu.global.u32 %0, [%1];",
        out("=r") v,
        in("l") ptr,
        clobber("memory"),
    );
    v
}

#[inline(always)]
unsafe fn s7_red_release_gpu_add_u32(ptr: *mut u32, val: u32) {
    ptx_asm!(
        "red.release.gpu.global.add.u32 [%0], %1;",
        in("l") ptr,
        in("r") val,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn s7_st_release_gpu_u32(ptr: *mut u32, val: u32) {
    ptx_asm!(
        "st.release.gpu.global.u32 [%0], %1;",
        in("l") ptr,
        in("r") val,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn s7_atom_release_gpu_add_u32(ptr: *mut u32, val: u32) -> u32 {
    let old: u32;
    ptx_asm!(
        "atom.release.gpu.global.add.u32 %0, [%1], %2;",
        out("=r") old,
        in("l") ptr,
        in("r") val,
        clobber("memory"),
    );
    old
}

#[inline(always)]
unsafe fn s7_atom_relaxed_gpu_add_u32(ptr: *mut u32, val: u32) -> u32 {
    let old: u32;
    ptx_asm!(
        "atom.relaxed.gpu.global.add.u32 %0, [%1], %2;",
        out("=r") old,
        in("l") ptr,
        in("r") val,
        clobber("memory"),
    );
    old
}

#[inline(always)]
unsafe fn s7_red_relaxed_gpu_add_u32(ptr: *mut u32, val: u32) {
    ptx_asm!(
        "red.relaxed.gpu.global.add.u32 [%0], %1;",
        in("l") ptr,
        in("r") val,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn s7e_ld_v4_f32_l1el(ptr: *const f32) -> (f32, f32, f32, f32) {
    let (a, b, c, d): (f32, f32, f32, f32);
    ptx_asm!(
        "ld.global.L1::evict_last.v4.f32 {%0,%1,%2,%3}, [%4];",
        out("=f") a,
        out("=f") b,
        out("=f") c,
        out("=f") d,
        in("l") ptr,
    );
    (a, b, c, d)
}

#[inline(always)]
unsafe fn s7e_st_v4_f32(ptr: *mut f32, a: f32, b: f32, c: f32, d: f32) {
    ptx_asm!(
        "st.global.v4.f32 [%0], {%1,%2,%3,%4};",
        in("l") ptr,
        in("f") a,
        in("f") b,
        in("f") c,
        in("f") d,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn s7e_ld_shared_u64(saddr: u32) -> u64 {
    let v: u64;
    ptx_asm!("ld.shared.u64 %0, [%1];", out("=l") v, in("r") saddr, clobber("memory"));
    v
}

#[inline(always)]
unsafe fn s7e_ld_shared_u64_ro(saddr: u32) -> u64 {
    let v: u64;
    ptx_asm!("ld.shared.u64 %0, [%1];", out("=l") v, in("r") saddr);
    v
}

#[inline(always)]
unsafe fn s7e_st_shared_u64(saddr: u32, v: u64) {
    ptx_asm!("st.shared.u64 [%0], %1;", in("r") saddr, in("l") v, clobber("memory"));
}

#[inline(always)]
unsafe fn s7e_ld_shared_u32(saddr: u32) -> u32 {
    let v: u32;
    ptx_asm!("ld.shared.u32 %0, [%1];", out("=r") v, in("r") saddr, clobber("memory"));
    v
}

#[inline(always)]
unsafe fn s7e_ld_shared_u32_ro(saddr: u32) -> u32 {
    let v: u32;
    ptx_asm!("ld.shared.u32 %0, [%1];", out("=r") v, in("r") saddr);
    v
}

#[inline(always)]
unsafe fn s7e_st_shared_u32(saddr: u32, v: u32) {
    ptx_asm!("st.shared.u32 [%0], %1;", in("r") saddr, in("r") v, clobber("memory"));
}

#[inline(always)]
unsafe fn s7e_ld_shared_v2_u32(saddr: u32) -> (u32, u32) {
    let (a, b): (u32, u32);
    ptx_asm!("ld.shared.v2.u32 {%0,%1}, [%2];", out("=r") a, out("=r") b, in("r") saddr);
    (a, b)
}

#[inline(always)]
unsafe fn s7e_fresh_lane_warp() -> (u32, u32) {
    let (lane, warp): (u32, u32);
    ptx_asm!(
        "mov.u32 %0, %%tid.x; mov.u32 %1, %%tid.y;",
        out("=r") lane,
        out("=r") warp,
    );
    (lane, warp)
}

#[inline(always)]
unsafe fn s7e_ld_shared_u8(saddr: u32) -> u8 {
    let v: u32;
    ptx_asm!("ld.shared.u8 %0, [%1];", out("=r") v, in("r") saddr);
    v as u8
}

#[inline(always)]
unsafe fn s7e_st_shared_u16(saddr: u32, v: u16) {
    ptx_asm!("st.shared.u16 [%0], %1;", in("r") saddr, in("h") v);
}

#[inline(always)]
unsafe fn s7e_cp_async16_s(saddr: u32, src: *const u8) {
    ptx_asm!(
        "cp.async.cg.shared.global [%0], [%1], 16;",
        in("r") saddr,
        in("l") src,
    );
}

/// Reads the 8 elements `d = lane * 8 + (0..8)` written by `q_prep_to_qsm_warp` into
/// a bank-conflict-free swizzled `qsm_head[256]` SMEM tile.
#[inline(always)]
unsafe fn s7e_read_qsm_swizzled(
    qsm: *const f32,
    lane: usize,
) -> (f32, f32, f32, f32, f32, f32, f32, f32) {
    (
        *qsm.add(lane),
        *qsm.add(32 + (lane ^ 4)),
        *qsm.add(64 + (lane ^ 8)),
        *qsm.add(96 + (lane ^ 12)),
        *qsm.add(128 + (lane ^ 16)),
        *qsm.add(160 + (lane ^ 20)),
        *qsm.add(192 + (lane ^ 24)),
        *qsm.add(224 + (lane ^ 28)),
    )
}

// ===========================================================================
// Stage-7E Long-Context Full-GQA `HB = 12` QSA Attention (`n_pos >= 2048`):
//   - Cuts GDDR7 K8V4 KV traffic from `6x`/`12x` (Plain) and `24x`/`48x` (Verify)
//     to `1.0x` KV stream across all `12` Q-heads of each `kvh`!
//   - Shared `S7E_GQA_CHUNKS = 47` (`4 r_blk x 47 chunks = 188 CTAs/kvh = 376/376` in Verify
//     Uniform, `3` pairs/warp -> `54` persistent GPRs -> `0` global Q reloads, `0/0/0 B` spill),
//     shared `S7E_GQA_STEP`-aligned `s7e_gqa_per(n_pos)` (`1,128`-tok uniform bands -> `0`
//     boundary rounds across `39,481..40,608`!), sequential ascending `p = begin..end` sweep,
//     and identical FP32 dot/exp/V/merge order guarantee strict `0`-ULP `Plain == Spec` parity.
//   - `+0 B` static SMEM (`<= 24,576 B` inside `ARENA_W_ATTN_PART = (0, 6144)`).
// ===========================================================================
const S7E_GQA_MIN_NPOS: usize = 2048;
const S7E_GQA_CHUNKS: u32 = 47;
const S7E_GQA_STEP: usize = 24;
const S7E_GQA_BUF_BYTES: usize = S7E_GQA_STEP * PRE_TILE_BYTES; // 24 * 416 = 9,984 B
const S7E_GQA_TILE_WORDS: usize = (2 * S7E_GQA_BUF_BYTES) / 4; // 4,992 words = 19,968 B
const S7E_GQA_SH_RAW_KV: usize = S7E_GQA_TILE_WORDS; // [4992..5096) = 104 u32 = 416 B
const S7E_GQA_SH_KS_TMP: usize = S7E_GQA_SH_RAW_KV + 104; // [5096..5098) = 2 u32
const S7E_GQA_SH_VS_TMP: usize = S7E_GQA_SH_KS_TMP + 2; // [5098..5114) = 16 u32
const S7E_GQA_SH_VER_META: usize = S7E_GQA_TILE_WORDS; // [4992..5024) = 32 u32 = 128 B
const S7E_GQA_SH_BDRY_KV: usize = S7E_GQA_TILE_WORDS; // [4992..5824) = 8 * 104 = 832 u32
const S7E_GQA_SH_BDRY_KS_TMP: usize = S7E_GQA_SH_BDRY_KV + VERIFY_W * 104; // [5824..5826)
const S7E_GQA_SH_BDRY_VS_TMP: usize = S7E_GQA_SH_BDRY_KS_TMP + 2; // [5826..5842)
// Dedicated self-resetting 64-byte buckets in `d_qsa_ctr` (`832` total; `0..208` legacy):
const S7E_GQA_DEC_CTR_BASE: usize = 224; // 2 kvh x 3 buckets (SWEEP, READY, MERGE) = 224..230
const S7E_GQA_VER_CTR_BASE: usize = 240; // 2 kvh x 4 buckets (PREP, SWEEP, READY, MERGE) = 240..248
const S7E_GQA_BDRY_CTR_BASE: usize = 256; // 8 rows x 2 kvh x 3 buckets = 256..304 < 832
const S7E_IDX_K_DEC_CTR: usize = 320; // 1 self-resetting bucket for 8-CTA dense decode Idx_K
const S7E_IDX_K_VER_CTR: usize = 321; // 1 self-resetting bucket for 8-CTA dense verify Idx_K

/// Shared `S7E_GQA_STEP`-aligned chunk width for Stage-7E GQA `HB = 12` (`n_pos >= 2048`):
/// constant over `47 * 24 = 1,128`-token bands (e.g. `per = 864` across `39,481..=40,608`),
/// keeping Verify Uniform active `99.4%` of all steps (`100%` on 40K) while guaranteeing
/// strict `0`-ULP bit-exact `Plain == Spec` parity across Plain Decode, Verify Uniform, and
/// Verify Boundary.
#[inline(always)]
fn s7e_gqa_per(n_pos: u32) -> u32 {
    let raw = (n_pos + S7E_GQA_CHUNKS - 1) / S7E_GQA_CHUNKS;
    let step = S7E_GQA_STEP as u32;
    ((raw + step - 1) / step) * step
}

const _: () = assert!(
    S7E_GQA_CHUNKS * 4 == (FUSED_CTAS / 2) as u32
        && S7E_GQA_CHUNKS >= 12
        && S7E_GQA_CHUNKS <= 125
        && S7E_GQA_CHUNKS <= S7C_BOUNDARY_STRIDE
        && S7E_GQA_STEP <= 32
        && S7E_GQA_BUF_BYTES % 16 == 0
        && VERIFY_W * 24 * (S7E_GQA_CHUNKS as usize) <= PART_SLOTS
        && 4 * 24 * (FUSED_CTAS / 4) <= PART_SLOTS
        && 2 * 24 * (FUSED_CTAS / 2) <= PART_SLOTS
        && S7E_GQA_SH_VS_TMP + 16 <= super::fused::SH_F32
        && S7E_GQA_SH_BDRY_VS_TMP + 16 <= super::fused::SH_F32
        && S7E_GQA_SH_BDRY_VS_TMP + 16
            <= super::fused::ARENA_W_ATTN_PART.0 + super::fused::ARENA_W_ATTN_PART.1
        && S7E_GQA_BDRY_CTR_BASE + VERIFY_W * 2 * 3 <= S7E_IDX_K_DEC_CTR
        && S7E_IDX_K_VER_CTR < 832
        && (FUSED_CTAS / 2) - 180 == 8
        && S7E_GQA_STEP <= 24,
    "Stage-7E GQA HB=12 SMEM / PART_SLOTS / d_qsa_ctr invariants drifted"
);

/// 2-warp (`warps 6..7`, `pw in 0..2`) producer helper for Stage-7E GQA `HB = 12` (Plain Decode
/// and Verify Regime-3 boundary): streams `tp <= 24` contiguous positions from one physical page
/// via `cp.async.cg` + coalesced `ld_global_cs_u16`, substituting CTA-local `local_kv_base`
/// (`PRE_TILE_BYTES` layout) for any position in `[local_kv_start, local_kv_end)` with zero race.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn s7e_gqa_stage_tile_2w(
    tile: *mut u8,
    kc: *const u8,
    ks: *const u8,
    vc: *const u8,
    vs: *const u8,
    phys_page_base: usize,
    page_off0: usize,
    p_tile: u32,
    end: u32,
    tp: usize,
    local_kv_base: *const u32,
    local_kv_start: u32,
    local_kv_end: u32,
    pw: usize,
    lane: usize,
) {
    let d0: usize = phys_page_base + page_off0;
    let has_local = local_kv_start != u32::MAX
        && p_tile + (tp as u32) > local_kv_start
        && p_tile < local_kv_end;
    let mut pi = pw;
    while pi < tp {
        let pos_i = p_tile + (pi as u32);
        let is_loc = has_local && pos_i >= local_kv_start && pos_i < local_kv_end;
        if !is_loc {
            let d: usize = d0 + pi;
            let dst = tile.add(pi * PRE_TILE_BYTES);
            if lane < 16 {
                cp_async16(dst.add(lane * 16), kc.add(d * 512 + lane * 16));
            } else if lane < 24 {
                let vl = lane - 16;
                cp_async16(dst.add(256 + vl * 16), vc.add(d * 256 + vl * 16));
            }
        }
        pi += 2;
    }
    if pw == 0 && lane < tp {
        let pos_l = p_tile + (lane as u32);
        let is_loc = has_local && pos_l >= local_kv_start && pos_l < local_kv_end;
        if !is_loc {
            cp_async16(
                tile.add(lane * PRE_TILE_BYTES + 384),
                vs.add((d0 + lane) * 32),
            );
        }
    }
    cp_commit();
    if pw == 1 && lane < tp {
        let pos_l = p_tile + (lane as u32);
        let is_loc = has_local && pos_l >= local_kv_start && pos_l < local_kv_end;
        if !is_loc {
            *(tile.add(lane * PRE_TILE_BYTES + 400) as *mut u16) =
                ld_global_cs_u16(ks.add((d0 + lane) * 4));
        }
    }
    // Same-page lookahead K8V4 L2 prefetch (`p_tile + tp`) overlapped with `cp_wait(0)` (0 extra
    // pagetbl lookups, strictly in-bounds within `[p_tile + tp, min(end, page_end))`).
    let p_pf = p_tile + (tp as u32);
    let page_rem = 512usize.saturating_sub(page_off0 + tp);
    if p_pf < end && page_rem > 0 && (lane == 0 || lane == 8 || lane == 16 || lane == 24 || lane == 25)
    {
        let pf_n = ((end - p_pf) as usize).min(page_rem).min(S7E_GQA_STEP);
        let mut pfi = pw;
        while pfi < pf_n {
            let d_pf = d0 + tp + pfi;
            let pf_addr = if lane == 0 {
                kc.add(d_pf * 512)
            } else if lane == 8 {
                kc.add(d_pf * 512 + 128)
            } else if lane == 16 {
                vc.add(d_pf * 256)
            } else if lane == 24 {
                vs.add(d_pf * 32)
            } else {
                ks.add(d_pf * 4)
            };
            ptx_asm!("prefetch.global.L2 [%0];", in("l") pf_addr);
            pfi += 2;
        }
    }
    cp_wait(0);
    if has_local {
        let mut pi_l = pw;
        while pi_l < tp {
            let pos_i = p_tile + (pi_l as u32);
            if pos_i >= local_kv_start && pos_i < local_kv_end {
                let src = local_kv_base.add(((pos_i - local_kv_start) as usize) * 104);
                let dst = tile.add(pi_l * PRE_TILE_BYTES) as *mut u32;
                let mut k = lane;
                while k < 104 {
                    *dst.add(k) = *src.add(k);
                    k += 32;
                }
            }
            pi_l += 2;
        }
    }
}

/// Shared Stage-7E GQA `HB = 12` 2-head consumer sweep (used by Plain Decode `n_pos >= 2048`
/// and Verify Regime-3 boundary `n_pos_r >= 2048`): exact `0`-ULP FP32 dot/exp/V order matching
/// `s7e_gqa_ver_sweep_pair3` bit-for-bit (`va = vsc * ea; a = a * c + w * va;`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn s7e_gqa_hb12_sweep_h2<const TREE_MASKED: bool>(
    tile: *const u8,
    tp: usize,
    lane: usize,
    p_base: u32,
    prefix_u: u32,
    row_tm: u32,
    q0_0: f32,
    q0_1: f32,
    q0_2: f32,
    q0_3: f32,
    q0_4: f32,
    q0_5: f32,
    q0_6: f32,
    q0_7: f32,
    q1_0: f32,
    q1_1: f32,
    q1_2: f32,
    q1_3: f32,
    q1_4: f32,
    q1_5: f32,
    q1_6: f32,
    q1_7: f32,
    m0: &mut f32,
    l0: &mut f32,
    a0_0: &mut f32,
    a0_1: &mut f32,
    a0_2: &mut f32,
    a0_3: &mut f32,
    a0_4: &mut f32,
    a0_5: &mut f32,
    a0_6: &mut f32,
    a0_7: &mut f32,
    m1: &mut f32,
    l1: &mut f32,
    a1_0: &mut f32,
    a1_1: &mut f32,
    a1_2: &mut f32,
    a1_3: &mut f32,
    a1_4: &mut f32,
    a1_5: &mut f32,
    a1_6: &mut f32,
    a1_7: &mut f32,
) {
    let d0 = lane * 8;
    let kg = lane >> 4;
    let vg = lane >> 1;
    let mut i = 0usize;
    while i < tp {
        if TREE_MASKED {
            let p_i = p_base + (i as u32);
            if p_i >= prefix_u {
                let s = p_i - prefix_u;
                if s >= 8 || ((row_tm >> s) & 1) == 0 {
                    i += 1;
                    continue;
                }
            }
        }
        let base = tile.add(i * PRE_TILE_BYTES);
        let k0w = *(base.add(d0) as *const u32);
        let k1w = *(base.add(d0 + 4) as *const u32);
        let (k0, k1, k2, k3) = cvt_e4m3x4_f32x4_hw(k0w);
        let (k4, k5, k6, k7) = cvt_e4m3x4_f32x4_hw(k1w);
        let kf = e8m0_to_f32(*base.add(400 + kg));

        let mut dot0 = (((q0_0 * k0 + q0_1 * k1) + (q0_2 * k2 + q0_3 * k3))
            + ((q0_4 * k4 + q0_5 * k5) + (q0_6 * k6 + q0_7 * k7)))
            * kf;
        let mut dot1 = (((q1_0 * k0 + q1_1 * k1) + (q1_2 * k2 + q1_3 * k3))
            + ((q1_4 * k4 + q1_5 * k5) + (q1_6 * k6 + q1_7 * k7)))
            * kf;
        let mut off = 16u32;
        while off > 0 {
            dot0 += warp::shuffle_xor_f32(dot0, off);
            dot1 += warp::shuffle_xor_f32(dot1, off);
            off >>= 1;
        }

        let sc0 = dot0 * 0.0625f32;
        let mn0 = if sc0 > *m0 { sc0 } else { *m0 };
        let c0 = (*m0 - mn0).exp();
        let w0 = (sc0 - mn0).exp();
        *m0 = mn0;
        *l0 = *l0 * c0 + w0;

        let sc1 = dot1 * 0.0625f32;
        let mn1 = if sc1 > *m1 { sc1 } else { *m1 };
        let c1 = (*m1 - mn1).exp();
        let w1 = (sc1 - mn1).exp();
        *m1 = mn1;
        *l1 = *l1 * c1 + w1;

        let vp = *(base.add(256 + lane * 4) as *const u32);
        let vsc = cvt_e4m3_f32_hw(*base.add(384 + vg));

        let (e0, e1) = cvt_e2m1x2_f32_s01(vp);
        let v0 = vsc * e0;
        let v1 = vsc * e1;
        *a0_0 = *a0_0 * c0 + w0 * v0;
        *a0_1 = *a0_1 * c0 + w0 * v1;
        *a1_0 = *a1_0 * c1 + w1 * v0;
        *a1_1 = *a1_1 * c1 + w1 * v1;

        let (e2, e3) = cvt_e2m1x2_f32_s01(vp >> 8);
        let v2 = vsc * e2;
        let v3 = vsc * e3;
        *a0_2 = *a0_2 * c0 + w0 * v2;
        *a0_3 = *a0_3 * c0 + w0 * v3;
        *a1_2 = *a1_2 * c1 + w1 * v2;
        *a1_3 = *a1_3 * c1 + w1 * v3;

        let (e4, e5) = cvt_e2m1x2_f32_s01(vp >> 16);
        let v4 = vsc * e4;
        let v5 = vsc * e5;
        *a0_4 = *a0_4 * c0 + w0 * v4;
        *a0_5 = *a0_5 * c0 + w0 * v5;
        *a1_4 = *a1_4 * c1 + w1 * v4;
        *a1_5 = *a1_5 * c1 + w1 * v5;

        let (e6, e7) = cvt_e2m1x2_f32_s01(vp >> 24);
        let v6 = vsc * e6;
        let v7 = vsc * e7;
        *a0_6 = *a0_6 * c0 + w0 * v6;
        *a0_7 = *a0_7 * c0 + w0 * v7;
        *a1_6 = *a1_6 * c1 + w1 * v6;
        *a1_7 = *a1_7 * c1 + w1 * v7;

        i += 1;
    }
}

/// Stage-7E Plain Decode (`M = 1`, `n_pos >= 2048`) Full-GQA `HB = 12` (`1.0x` KV DRAM reads):
/// - `94` active CTAs/`kvh` (`188` CTAs = `1` CTA/SM; remaining `94` CTAs/`kvh` jump to `out_proj`).
/// - Warps `0..5` prep & sweep all `12` Q-heads (`2` heads/warp in registers); warps `6..7`
///   pack `raw_pos` (when owned) + double-buffer `KV_tile[2][24][416 B]` (`19,968 B`) via `cp.async.cg`.
/// - `6` CTAs/`kvh` (`lx < 6`) run parallel `merge_pair2_decode(..., 94)` and signal `half_ctr += 12`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn s7e_gqa_dec_hb12_body(
    cx_in: &Ctx,
    mut dt_u: u64,
    mut args_u: u64,
    mut half_ctr_u: u64,
    mut kvh_u: u32,
    mut lx_u: u32,
    mut tid_u: u32,
    mut l_u: u32,
    mut n_pos_u: u32,
    mut raw_pos_u: u32,
) {
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+l") half_ctr_u,
        inout("+r") kvh_u,
        inout("+r") lx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") n_pos_u,
        inout("+r") raw_pos_u,
        clobber("memory"),
    );

    let cx = Ctx {
        bx: cx_in.bx,
        tid: tid_u as usize,
        dt: dt_u,
        wt: 1,
        args: args_u,
        aux: 0,
    };
    let c_u = lx_u;
    let per_u = s7e_gqa_per(n_pos_u);
    let begin: u32 = c_u * per_u;
    let end: u32 = if begin + per_u < n_pos_u {
        begin + per_u
    } else {
        n_pos_u
    };
    let warp_id = (tid_u >> 5) as usize;
    let lane_u = tid_u & 31;
    let lane = lane_u as usize;

    if warp_id >= 6 {
        // ---- Producer warps 6..7: Phase 1 pack `raw_pos` + Phase 2 `cp.async.cg` KV stream ----
        let chunk_has_raw = raw_pos_u >= begin && raw_pos_u < end;
        let write_kv = chunk_has_raw || (raw_pos_u >= n_pos_u && c_u == 0);
        let dtb = dt_u as *const u64;
        let qidx = ((l_u + 1) / 4 - 1) as usize;
        let maxp = arg_u64(args_u, A_MAXP) as usize;
        let pagetbl = arg_u64(args_u, A_PAGETBL) as *const u32;
        let si = (*(mg_ptr(dtb, MG_D_TOKPOS as usize) as *const i32).add(3)) as usize;
        let (pagetbl_si, layer_cbase) = if pagetbl.is_null() {
            let cslot = arg_u64(args_u, A_CSLOT) as usize;
            (core::ptr::null(), qidx * maxp + si * cslot)
        } else {
            let max_pages = arg_u64(args_u, A_MAX_PAGES) as usize;
            (pagetbl.add(si * max_pages), qidx * maxp)
        };
        let kc = (mg_ptr(dtb, super::qsa_kv::MG_D_KCODE as usize) as *mut u8)
            .add(layer_cbase * 512 + (kvh_u as usize) * 256);
        let ks = (mg_ptr(dtb, super::qsa_kv::MG_D_KSCALE as usize) as *mut u8)
            .add(layer_cbase * 4 + (kvh_u as usize) * 2);
        let vc = (mg_ptr(dtb, super::qsa_kv::MG_D_VCODE as usize) as *mut u8)
            .add(layer_cbase * 256 + (kvh_u as usize) * 128);
        let vs = (mg_ptr(dtb, super::qsa_kv::MG_D_VSCALE as usize) as *mut u8)
            .add(layer_cbase * 32 + (kvh_u as usize) * 16);

        if write_kv {
            let dp_w = kv_phys_slot(raw_pos_u as usize, pagetbl_si);
            let raw_sh_u32 = cx.sh_f32(S7E_GQA_SH_RAW_KV) as *mut u32;
            let raw_sh_u8 = raw_sh_u32 as *mut u8;
            if warp_id == 6 {
                let kn_tab = arg_u64(args_u, A_PREP_KN) as *const u64;
                let kn = *kn_tab.add(qidx) as *const f32;
                let kv = arg_u64(args_u, A_PREP_KV) as *const f32;
                let ks_tmp = cx.sh_f32(S7E_GQA_SH_KS_TMP) as *mut u32;
                super::fused_st_qsa_prep::k_stage_pack_warp(
                    kv.add((kvh_u as usize) * 256),
                    kn,
                    cx.sh_f32(1536),
                    raw_sh_u32,
                    ks_tmp,
                    kc.add(dp_w * 512),
                    ks.add(dp_w * 4),
                    true,
                    raw_pos_u,
                    lane_u,
                );
                ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
                if lane < 2 {
                    *raw_sh_u8.add(400 + lane) = (*ks_tmp.add(lane)) as u8;
                }
            } else {
                let vv = arg_u64(args_u, A_PREP_VV) as *const f32;
                let vs_tmp = cx.sh_f32(S7E_GQA_SH_VS_TMP) as *mut u32;
                super::fused_st_qsa_prep::v_pack_warp(
                    vv.add((kvh_u as usize) * 256),
                    cx.sh_f32(1792),
                    raw_sh_u32.add(64),
                    vs_tmp,
                    vc.add(dp_w * 256),
                    vs.add(dp_w * 32),
                    true,
                    lane_u,
                );
                ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
                if lane < 16 {
                    *raw_sh_u8.add(384 + lane) = (*vs_tmp.add(lane)) as u8;
                }
            }
        }
        thread::sync_threads();

        if begin < end {
            let tile0 = cx.sh_f32(0) as *mut u8;
            let tile1 = tile0.add(S7E_GQA_BUF_BYTES);
            let raw_sh_c = cx.sh_f32(S7E_GQA_SH_RAW_KV) as *const u32;
            let loc_s = if chunk_has_raw { raw_pos_u } else { u32::MAX };
            let loc_e = if chunk_has_raw { raw_pos_u + 1 } else { 0u32 };
            let pw = warp_id - 6;

            let lp0 = begin >> 9;
            let pe0 = ((lp0 + 1) << 9).min(end);
            let tp0 = (pe0 - begin).min(S7E_GQA_STEP as u32);
            let mut cached_lp = lp0;
            let mut cached_phys_base: usize = if pagetbl_si.is_null() {
                (lp0 as usize) << 9
            } else {
                let pp = *pagetbl_si.add(lp0 as usize);
                if pp == u32::MAX {
                    ptx_asm!("trap;");
                }
                (pp as usize) * 512
            };
            s7e_gqa_stage_tile_2w(
                tile0,
                kc as *const u8,
                ks as *const u8,
                vc as *const u8,
                vs as *const u8,
                cached_phys_base,
                (begin & 511) as usize,
                begin,
                end,
                tp0 as usize,
                raw_sh_c,
                loc_s,
                loc_e,
                pw,
                lane,
            );
            thread::sync_threads();

            let mut p_next = begin + tp0;
            let mut buf = 0u32;
            while p_next < end {
                let lp_nxt = p_next >> 9;
                let pe_nxt = ((lp_nxt + 1) << 9).min(end);
                let tp_nxt = (pe_nxt - p_next).min(S7E_GQA_STEP as u32);
                let nxt_tile = if buf == 0 { tile1 } else { tile0 };
                if lp_nxt != cached_lp {
                    cached_lp = lp_nxt;
                    cached_phys_base = if pagetbl_si.is_null() {
                        (lp_nxt as usize) << 9
                    } else {
                        let pp = *pagetbl_si.add(lp_nxt as usize);
                        if pp == u32::MAX {
                            ptx_asm!("trap;");
                        }
                        (pp as usize) * 512
                    };
                }
                s7e_gqa_stage_tile_2w(
                    nxt_tile,
                    kc as *const u8,
                    ks as *const u8,
                    vc as *const u8,
                    vs as *const u8,
                    cached_phys_base,
                    (p_next & 511) as usize,
                    p_next,
                    end,
                    tp_nxt as usize,
                    raw_sh_c,
                    loc_s,
                    loc_e,
                    pw,
                    lane,
                );
                thread::sync_threads();
                buf ^= 1;
                p_next += tp_nxt;
            }
        }
    } else {
        // ---- Consumer warps 0..5: Phase 1 Q prep into registers + Phase 2 2-head sweep ----
        let h0 = (kvh_u as usize) * 12 + warp_id * 2;
        if begin < end {
            let qidx = ((l_u + 1) / 4 - 1) as usize;
            let qn_tab = arg_u64(args_u, A_PREP_QN) as *const u64;
            let qn = *qn_tab.add(qidx) as *const f32;
            let qf = arg_u64(args_u, A_PREP_QF) as *const f32;
            let qsm_w = cx.sh_f32(warp_id * 256);

            super::fused_st_qsa_prep::q_prep_to_qsm_warp(
                qf.add(h0 * 512),
                qn,
                qsm_w,
                raw_pos_u,
                lane_u,
            );
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
            let (q0_0, q0_1, q0_2, q0_3, q0_4, q0_5, q0_6, q0_7) =
                s7e_read_qsm_swizzled(qsm_w, lane);

            super::fused_st_qsa_prep::q_prep_to_qsm_warp(
                qf.add((h0 + 1) * 512),
                qn,
                qsm_w,
                raw_pos_u,
                lane_u,
            );
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
            let (q1_0, q1_1, q1_2, q1_3, q1_4, q1_5, q1_6, q1_7) =
                s7e_read_qsm_swizzled(qsm_w, lane);
            thread::sync_threads();

            let mut m0 = -1e30f32;
            let mut l0 = 0.0f32;
            let (mut a0_0, mut a0_1, mut a0_2, mut a0_3, mut a0_4, mut a0_5, mut a0_6, mut a0_7) = (
                0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32,
            );
            let mut m1 = -1e30f32;
            let mut l1 = 0.0f32;
            let (mut a1_0, mut a1_1, mut a1_2, mut a1_3, mut a1_4, mut a1_5, mut a1_6, mut a1_7) = (
                0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32,
            );

            let tile0 = cx.sh_f32(0) as *const u8;
            let tile1 = tile0.add(S7E_GQA_BUF_BYTES);
            let lp0 = begin >> 9;
            let pe0 = ((lp0 + 1) << 9).min(end);
            let mut tp_cur = (pe0 - begin).min(S7E_GQA_STEP as u32);
            let mut p_next = begin + tp_cur;

            thread::sync_threads();

            let mut buf = 0u32;
            while p_next < end {
                let lp_nxt = p_next >> 9;
                let pe_nxt = ((lp_nxt + 1) << 9).min(end);
                let tp_nxt = (pe_nxt - p_next).min(S7E_GQA_STEP as u32);
                let cur_tile = if buf == 0 { tile0 } else { tile1 };
                s7e_gqa_hb12_sweep_h2::<false>(
                    cur_tile,
                    tp_cur as usize,
                    lane,
                    0,
                    0,
                    0,
                    q0_0,
                    q0_1,
                    q0_2,
                    q0_3,
                    q0_4,
                    q0_5,
                    q0_6,
                    q0_7,
                    q1_0,
                    q1_1,
                    q1_2,
                    q1_3,
                    q1_4,
                    q1_5,
                    q1_6,
                    q1_7,
                    &mut m0,
                    &mut l0,
                    &mut a0_0,
                    &mut a0_1,
                    &mut a0_2,
                    &mut a0_3,
                    &mut a0_4,
                    &mut a0_5,
                    &mut a0_6,
                    &mut a0_7,
                    &mut m1,
                    &mut l1,
                    &mut a1_0,
                    &mut a1_1,
                    &mut a1_2,
                    &mut a1_3,
                    &mut a1_4,
                    &mut a1_5,
                    &mut a1_6,
                    &mut a1_7,
                );
                thread::sync_threads();
                buf ^= 1;
                tp_cur = tp_nxt;
                p_next += tp_nxt;
            }

            let cur_tile = if buf == 0 { tile0 } else { tile1 };
            s7e_gqa_hb12_sweep_h2::<false>(
                cur_tile,
                tp_cur as usize,
                lane,
                0,
                0,
                0,
                q0_0,
                q0_1,
                q0_2,
                q0_3,
                q0_4,
                q0_5,
                q0_6,
                q0_7,
                q1_0,
                q1_1,
                q1_2,
                q1_3,
                q1_4,
                q1_5,
                q1_6,
                q1_7,
                &mut m0,
                &mut l0,
                &mut a0_0,
                &mut a0_1,
                &mut a0_2,
                &mut a0_3,
                &mut a0_4,
                &mut a0_5,
                &mut a0_6,
                &mut a0_7,
                &mut m1,
                &mut l1,
                &mut a1_0,
                &mut a1_1,
                &mut a1_2,
                &mut a1_3,
                &mut a1_4,
                &mut a1_5,
                &mut a1_6,
                &mut a1_7,
            );

            // Direct coalesced partial store into `(h * S7E_GQA_CHUNKS + c)` (0 cross-warp merge!).
            let dtb = dt_u as *const u64;
            let part = mg_ptr(dtb, MG_D_ATTN_PART as usize) as *mut f32;
            let partm = mg_ptr(dtb, MG_D_ATTN_PARTM as usize) as *mut f32;
            let partl = mg_ptr(dtb, MG_D_ATTN_PARTL as usize) as *mut f32;
            let idx0 = h0 * (S7E_GQA_CHUNKS as usize) + (c_u as usize);
            let idx1 = (h0 + 1) * (S7E_GQA_CHUNKS as usize) + (c_u as usize);
            let p0 = part.add(idx0 * 256 + lane * 8);
            s7e_st_v4_f32(p0, a0_0, a0_1, a0_2, a0_3);
            s7e_st_v4_f32(p0.add(4), a0_4, a0_5, a0_6, a0_7);
            let p1 = part.add(idx1 * 256 + lane * 8);
            s7e_st_v4_f32(p1, a1_0, a1_1, a1_2, a1_3);
            s7e_st_v4_f32(p1.add(4), a1_4, a1_5, a1_6, a1_7);
            if lane == 0 {
                *partm.add(idx0) = m0;
                *partl.add(idx0) = l0;
                *partm.add(idx1) = m1;
                *partl.add(idx1) = l1;
            }
        } else {
            // Empty chunk (`begin >= end`, CTA-uniform): match producer barrier #1, skip Q prep
            // and 2 KB `d_attn_part` zero stores (`merge_pair2_decode` skips `partl == 0.0`).
            thread::sync_threads();
            if lane == 0 {
                let dtb = dt_u as *const u64;
                let partm = mg_ptr(dtb, MG_D_ATTN_PARTM as usize) as *mut f32;
                let partl = mg_ptr(dtb, MG_D_ATTN_PARTL as usize) as *mut f32;
                let idx0 = h0 * (S7E_GQA_CHUNKS as usize) + (c_u as usize);
                let idx1 = (h0 + 1) * (S7E_GQA_CHUNKS as usize) + (c_u as usize);
                *partm.add(idx0) = -1e30f32;
                *partl.add(idx0) = 0.0f32;
                *partm.add(idx1) = -1e30f32;
                *partl.add(idx1) = 0.0f32;
            }
        }
    }
    thread::sync_threads();

    // Opaque Phase 2 -> Phase 3 fence (kills all sweep GPRs).
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+l") half_ctr_u,
        inout("+r") kvh_u,
        inout("+r") lx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );

    // ---- Phase 3: Self-resetting 47-CTA arrival -> parallel 6-CTA `merge_pair2_decode` ----
    let qsa_ctr = arg_u64(args_u, A_QSA_CTR) as *mut u32;
    let b_base = S7E_GQA_DEC_CTR_BASE + (kvh_u as usize) * 3;
    let c_sweep = qsa_ctr.add((b_base + 0) * 16 + 1);
    let c_ready = qsa_ctr.add((b_base + 1) * 16 + 1);
    let c_merge = qsa_ctr.add((b_base + 2) * 16 + 1);

    if tid_u == 0 {
        let old = s7_atom_release_gpu_add_u32(c_sweep, 1);
        if old == S7E_GQA_CHUNKS - 1 {
            ptx_asm!(
                "fence.acquire.gpu; st.global.u32 [%0], 0;",
                in("l") c_sweep,
                clobber("memory"),
            );
            s7_st_release_gpu_u32(c_ready, 1);
        }
    }

    if lx_u < 6 {
        if tid_u == 0 {
            while s7_ld_relaxed_gpu_u32(c_ready) == 0 {}
        }
        ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
        let cx_m = Ctx {
            bx: 0,
            tid: tid_u as usize,
            dt: dt_u,
            wt: 1,
            args: args_u,
            aux: 0,
        };
        let h0_u = kvh_u * 12 + lx_u * 2;
        super::fused_st_attn_merge::merge_pair2_decode(
            &cx_m,
            dt_u,
            tid_u,
            h0_u,
            S7E_GQA_CHUNKS,
        );
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        if tid_u == 0 {
            let m_old = s7_atom_release_gpu_add_u32(c_merge, 1);
            if m_old == 5 {
                ptx_asm!(
                    "fence.acquire.gpu; st.global.u32 [%0], 0; st.global.u32 [%1], 0;",
                    in("l") c_merge,
                    in("l") c_ready,
                    clobber("memory"),
                );
                s7_red_release_gpu_add_u32(half_ctr_u as *mut u32, 12);
            }
        }
    }
}

// ===========================================================================
// Bottleneck 1 — QSA Top-512 Lightning Indexer + IndexShare (Decode/Verify/Batch)
//   - Boot-invariant descriptors read from `S_ATTN_PART` slots `838..=855`.
//   - Exact `n_pos <= 2051` dense fast path preserved (`0`-ULP); incremental
//     `d_idx_k_cache` + rollback-safe `d_idx_tail_state` / `d_idx_verify_stage`
//     kept warm at all lengths.
//   - For `n_pos > 2051` (`AKS_QSA_SPARSE_DECODE != "0"`): anchor `r = 0`
//     IndexShare scoring across all 376 CTAs, deterministic `select_top512_hist12`
//     via `sub_bar_sync` (`0` `N_BOUND` impact), unpooled causal tail
//     `[4*n_blocks .. prefix+r+1)`, and `HB = 12` (`1.0x` K8V4) sparse sweep.
// ===========================================================================

/// 376-CTA-parallel Lightning Indexer anchor scoring (`n_blocks > 512`):
/// - Warps `0..4` normalize + NeoX-RoPE (`theta = 1e7`) + E4M3-round `q_raw_row[0..512]`
///   locally into `sh_q[4][128]` (`2,048 B` SMEM, zero extra barrier).
/// - All `376 * 8 = 3,008` warps stream `d_idx_k_cache[0..n_blocks]` (`128 B`/blk coalesced),
///   accumulate ReLU-weighted 4-head dot product scaled by `1/sqrt(128)`, and store
///   `d_qsa_scores[g]` (`~0.94 us` at 47K, `24` GPRs, `0 B` spills).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn idx_score_anchor_376<const PRE_HIST: bool>(
    mut args_u: u64,
    mut sh_u: u64,
    mut bx_u: u32,
    mut tid_u: u32,
    mut qi_u: u32,
    mut anchor_pos_u: u32,
    mut n_blocks_u: u32,
    mut q_raw_row_u: u64,
    mut maxp_u: u64,
    mut pagetbl_si_u: u64,
    mut si_cbase_u: u64,
) {
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") sh_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") qi_u,
        inout("+r") anchor_pos_u,
        inout("+r") n_blocks_u,
        inout("+l") q_raw_row_u,
        inout("+l") maxp_u,
        inout("+l") pagetbl_si_u,
        inout("+l") si_cbase_u,
        clobber("memory"),
    );

    let warp_id = (tid_u >> 5) as usize;
    let lane = (tid_u & 31) as usize;
    let sh_q = sh_u as *mut f32; // [4][128] = 512 f32 = 2,048 B

    if warp_id < 4 {
        let qn_tab = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_QN_TAB) as *const u64;
        let qn = *qn_tab.add(qi_u as usize) as *const u16;
        let src = (q_raw_row_u as *const f32).add(warp_id * 128);
        let x0 = *src.add(lane);
        let x1 = *src.add(lane + 32);
        let x2 = *src.add(lane + 64);
        let x3 = *src.add(lane + 96);
        let (r0, r1, r2, r3) = super::fused_st_qsa_prep::idx_norm_neox_rope_4(
            x0,
            x1,
            x2,
            x3,
            qn,
            lane,
            anchor_pos_u as usize,
        );
        // Round through E4M3 identically to `qsa_idx_prep_pre` + `idx_score_mma_window`.
        let p01 = super::prompt_mma::pm_cvt_e4m3x2(r0, r1) as u32;
        let p23 = super::prompt_mma::pm_cvt_e4m3x2(r2, r3) as u32;
        let (q0, q1, q2, q3) = cvt_e4m3x4_f32x4_hw((p01 & 0xFFFF) | (p23 << 16));
        let dst = sh_q.add(warp_id * 128);
        *dst.add(lane) = q0;
        *dst.add(lane + 32) = q1;
        *dst.add(lane + 64) = q2;
        *dst.add(lane + 96) = q3;
    }
    if PRE_HIST && n_blocks_u > 2048 {
        const _: () = assert!(2048 + 4096 * 4 <= super::fused::SH_F32 * 4);
        let sh_hist_s = shared::cvta_generic_to_shared_u32(sh_u as *const u8) + 2048u32;
        let base_s = sh_hist_s + (tid_u << 6);
        super::sts_v4_u32_s(base_s, 0, 0, 0, 0);
        super::sts_v4_u32_s(base_s + 16, 0, 0, 0, 0);
        super::sts_v4_u32_s(base_s + 32, 0, 0, 0, 0);
        super::sts_v4_u32_s(base_s + 48, 0, 0, 0, 0);
    }
    thread::sync_threads();

    // Every warp loads its lane's 4 contiguous dims (`lane*4 .. lane*4+4`) for all 4 Q heads.
    let d4 = lane * 4;
    let (q0_0, q0_1, q0_2, q0_3) = (
        *sh_q.add(d4),
        *sh_q.add(d4 + 1),
        *sh_q.add(d4 + 2),
        *sh_q.add(d4 + 3),
    );
    let (q1_0, q1_1, q1_2, q1_3) = (
        *sh_q.add(128 + d4),
        *sh_q.add(128 + d4 + 1),
        *sh_q.add(128 + d4 + 2),
        *sh_q.add(128 + d4 + 3),
    );
    let (q2_0, q2_1, q2_2, q2_3) = (
        *sh_q.add(256 + d4),
        *sh_q.add(256 + d4 + 1),
        *sh_q.add(256 + d4 + 2),
        *sh_q.add(256 + d4 + 3),
    );
    let (q3_0, q3_1, q3_2, q3_3) = (
        *sh_q.add(384 + d4),
        *sh_q.add(384 + d4 + 1),
        *sh_q.add(384 + d4 + 2),
        *sh_q.add(384 + d4 + 3),
    );

    let kcache = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_KCACHE) as *const u8;
    let scores = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_SCORES) as *mut f32;
    let pagetbl_si = pagetbl_si_u as *const u32;
    let pool_blocks = (maxp_u >> 2) as usize;
    let layer_blk_base = (qi_u as usize) * pool_blocks;
    let seg_blk_base = (si_cbase_u >> 2) as usize;

    let mut g = (bx_u as usize) * 8 + warp_id;
    let nb = n_blocks_u as usize;
    let mut zero_cnt = 0u32;
    while g < nb {
        let phys_blk: usize = if pagetbl_si.is_null() {
            seg_blk_base + g
        } else {
            let pp = *pagetbl_si.add(g >> 7);
            if pp == u32::MAX {
                ptx_asm!("trap;");
            }
            (pp as usize) * 128 + (g & 127)
        };
        let kw: u32;
        ptx_asm!(
            "ld.global.nc.L1::no_allocate.u32 %0, [%1];",
            out("=r") kw,
            in("l") kcache.add((layer_blk_base + phys_blk) * 128 + d4) as u64,
        );
        // Prefetch next iteration's 128 B E4M3 K-block (`g + FUSED_CTAS * 8`) into L2 while
        // dequantizing and reducing this block (1 cache line / warp, non-trapping, 0 extra GPRs).
        let g_pf = g + FUSED_CTAS * 8;
        if lane == 0 && g_pf < nb {
            let pf_blk: usize = if pagetbl_si.is_null() {
                seg_blk_base + g_pf
            } else {
                let pp_pf = *pagetbl_si.add(g_pf >> 7);
                if pp_pf == u32::MAX {
                    usize::MAX
                } else {
                    (pp_pf as usize) * 128 + (g_pf & 127)
                }
            };
            if pf_blk != usize::MAX {
                ptx_asm!(
                    "prefetch.global.L2 [%0];",
                    in("l") kcache.add((layer_blk_base + pf_blk) * 128),
                );
            }
        }
        let (k0, k1, k2, k3) = cvt_e4m3x4_f32x4_hw(kw);

        let mut s0 = q0_0 * k0 + q0_1 * k1 + q0_2 * k2 + q0_3 * k3;
        let mut s1 = q1_0 * k0 + q1_1 * k1 + q1_2 * k2 + q1_3 * k3;
        let mut s2 = q2_0 * k0 + q2_1 * k1 + q2_2 * k2 + q2_3 * k3;
        let mut s3 = q3_0 * k0 + q3_1 * k1 + q3_2 * k2 + q3_3 * k3;

        let mut off = 16u32;
        while off > 0 {
            s0 += warp::shuffle_xor_f32(s0, off);
            s1 += warp::shuffle_xor_f32(s1, off);
            s2 += warp::shuffle_xor_f32(s2, off);
            s3 += warp::shuffle_xor_f32(s3, off);
            off >>= 1;
        }
        if lane == 0 {
            let mut sum = 0.0f32;
            if s0 > 0.0f32 {
                sum += s0;
            }
            if s1 > 0.0f32 {
                sum += s1;
            }
            if s2 > 0.0f32 {
                sum += s2;
            }
            if s3 > 0.0f32 {
                sum += s3;
            }
            let sc = sum * IDX_SCORE_SCALE;
            *scores.add(g) = sc;
            if PRE_HIST && n_blocks_u > 2048 {
                if (sc.to_bits() & 0x7FFF_FFFFu32) == 0 {
                    zero_cnt += 1;
                } else {
                    let sh_hist_s =
                        shared::cvta_generic_to_shared_u32(sh_u as *const u8) + 2048u32;
                    let _ = topk_atom_inc_sh(sh_hist_s, topk_extract_coarse_bin12(sc));
                }
            }
        }
        g += FUSED_CTAS * 8;
    }
    if PRE_HIST {
        if n_blocks_u > 2048 {
            if lane == 0 && zero_cnt != 0 {
                let addr = shared::cvta_generic_to_shared_u32(sh_u as *const u8)
                    + 2048u32
                    + (2048u32 << 2);
                let _old: u32;
                ptx_asm!(
                    "atom.shared.add.u32 %0, [%1], %2;",
                    out("=r") _old,
                    in("r") addr,
                    in("r") zero_cnt,
                    clobber("memory"),
                );
            }
            thread::sync_threads();
            let sh_hist = (sh_u as *const u32).add(512);
            let g_hist = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_CAND_A) as *mut u32;
            let mut b = tid_u as usize;
            while b < 4096 {
                let c = *sh_hist.add(b);
                if c != 0 {
                    s7_red_relaxed_gpu_add_u32(g_hist.add(b), c);
                }
                b += BLOCK;
            }
        }
    } else {
        // Zero `cand_a` control + histogram region before the following `sub_bar_sync`
        // so `select_top512_hist12_mcta` starts with clean state across arbitrary slab reuse.
        if n_blocks_u > 2048 {
            let cand_a = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_CAND_A) as *mut u32;
            if bx_u < 64 {
                if tid_u < 64 {
                    *cand_a.add((bx_u as usize) * 64 + (tid_u as usize)) = 0;
                }
                if bx_u == 0 && tid_u < 32 {
                    *cand_a.add(4096 + (tid_u as usize)) = 0;
                }
            }
        }
    }
    thread::sync_threads();
    ptx_asm!("", clobber("memory"));
}

/// Top-512 block selection over `d_qsa_scores[0..n_blocks]`:
/// - `n_blocks <= 2048`: single-CTA `select_top512_hist12` with zero-score SMEM skip.
/// - `n_blocks > 2048`: 64-CTA parallel `select_top512_hist12_mcta` (`bx < 64`, disjoint
///   from Verify Phase IIIa `bx = 349..375`) using `AP_IDX_CAND_A` (`35 KB` L2-resident).
/// Followed by ONE closing `sub_bar_sync` across all `376` CTAs.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn idx_select_top512_376<const PRE_HIST: bool>(
    mut args_u: u64,
    mut sh_u: u64,
    mut bx_u: u32,
    mut tid_u: u32,
    mut n_blocks_u: u32,
    mut out_ids_u: u64,
    mut out_cnt_u: u64,
) {
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") sh_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") n_blocks_u,
        inout("+l") out_ids_u,
        inout("+l") out_cnt_u,
        clobber("memory"),
    );

    if n_blocks_u <= 2048 {
        if bx_u == 0 {
            let scores_u = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_SCORES);
            select_top512_hist12(sh_u, tid_u, scores_u, n_blocks_u, out_ids_u, out_cnt_u);
        }
    } else if bx_u < 64 {
        let scores_u = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_SCORES);
        let cand_a_u = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_CAND_A);
        select_top512_hist12_mcta::<PRE_HIST>(
            sh_u,
            bx_u,
            tid_u,
            scores_u,
            cand_a_u,
            n_blocks_u,
            out_ids_u,
            out_cnt_u,
        );
    }

    let sub_done = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_SUB_DONE) as *mut u64;
    let sub_grp = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_SUB_GRP) as *mut u64;
    let mut dummy_t = 0u64;
    super::fused::sub_bar_sync(bx_u as usize, tid_u as usize, sub_done, sub_grp, &mut dummy_t);
    ptx_asm!("", clobber("memory"));
}

/// 2-warp (`warps 6..7`, `pw in 0..2`) sparse K8V4 tile stager for Decode & Batch `HB = 12`:
/// maps virtual positions `vi in [v_tile .. v_tile + tp)` through `block_ids[0..k_cnt]` +
/// unpooled causal tail `[tail_start .. n_pos)` with a hard causal check `p < n_pos` and
/// single-lookup paged/segmented `kv_phys_slot` into `PRE_TILE_BYTES = 416` SMEM slots,
/// plus 2-step-ahead L2 cache-line prefetching (`v_tile + 2 * step`) overlapped with `cp_wait(0)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn s7e_sparse_stage_tile_2w<const PF_STEP1: bool>(
    tile: *mut u8,
    kc: *const u8,
    ks: *const u8,
    vc: *const u8,
    vs: *const u8,
    pagetbl_si: *const u32,
    block_ids: *const i32,
    sel_toks: u32,
    tail_start: u32,
    n_pos: u32,
    v_tile: u32,
    v_end: u32,
    step: u32,
    tp: usize,
    pw: usize,
    lane: usize,
) {
    let mut pi = pw;
    while pi < tp {
        let vi = v_tile + (pi as u32);
        let p_u: u32 = if vi < sel_toks {
            let blk_i = *block_ids.add((vi >> 2) as usize);
            if blk_i < 0 || (blk_i as u32) >= (n_pos >> 2) {
                ptx_asm!("trap;");
            }
            ((blk_i as u32) << 2) | (vi & 3)
        } else {
            tail_start + (vi - sel_toks)
        };
        if p_u >= n_pos {
            ptx_asm!("trap;");
        }
        let d = kv_phys_slot(p_u as usize, pagetbl_si);
        let dst = tile.add(pi * PRE_TILE_BYTES);
        if lane < 16 {
            cp_async16(dst.add(lane * 16), kc.add(d * 512 + lane * 16));
        } else if lane < 24 {
            let vl = lane - 16;
            cp_async16(dst.add(256 + vl * 16), vc.add(d * 256 + vl * 16));
        } else if lane == 24 {
            cp_async16(dst.add(384), vs.add(d * 32));
        } else if lane == 25 {
            *(dst.add(400) as *mut u16) = ld_global_cs_u16(ks.add(d * 4));
        }
        pi += 2;
    }
    cp_commit();
    // Prefetch K8V4 L2 cache lines (`+1` step on prologue Tile 0 so 2-tile 47K chunks warm Tile 1,
    // plus `+2` steps ahead on every tile) while `cp_wait(0)` drains, skipping sentinel /
    // out-of-range / causal-future blocks immediately before `pagetbl_si` or `prefetch.global.L2`.
    if lane == 0 || lane == 8 || lane == 16 || lane == 24 || lane == 25 {
        macro_rules! pf_sparse_win {
            ($v_pf_start:expr) => {{
                let v_pf = $v_pf_start;
                if v_pf < v_end {
                    let tp_pf = (v_end - v_pf).min(step) as usize;
                    let mut pfi = pw;
                    while pfi < tp_pf {
                        let vi = v_pf + (pfi as u32);
                        let p_u: u32 = if vi < sel_toks {
                            let blk_i = *block_ids.add((vi >> 2) as usize);
                            if blk_i < 0 || (blk_i as u32) >= (n_pos >> 2) {
                                n_pos
                            } else {
                                ((blk_i as u32) << 2) | (vi & 3)
                            }
                        } else {
                            tail_start + (vi - sel_toks)
                        };
                        if p_u < n_pos {
                            let p_us = p_u as usize;
                            let d_opt = if pagetbl_si.is_null() {
                                p_us
                            } else {
                                let pp = *pagetbl_si.add(p_us >> 9);
                                if pp == u32::MAX {
                                    usize::MAX
                                } else {
                                    (pp as usize) * 512 + (p_us & 511)
                                }
                            };
                            if d_opt != usize::MAX {
                                let pf_addr = if lane == 0 {
                                    kc.add(d_opt * 512)
                                } else if lane == 8 {
                                    kc.add(d_opt * 512 + 128)
                                } else if lane == 16 {
                                    vc.add(d_opt * 256)
                                } else if lane == 24 {
                                    vs.add(d_opt * 32)
                                } else {
                                    ks.add(d_opt * 4)
                                };
                                ptx_asm!("prefetch.global.L2 [%0];", in("l") pf_addr);
                            }
                        }
                        pfi += 2;
                    }
                }
            }};
        }
        if PF_STEP1 {
            pf_sparse_win!(v_tile.saturating_add(step));
        }
        pf_sparse_win!(v_tile.saturating_add(step << 1));
    }
    cp_wait(0);
}

/// Sparse Top-512 Decode `HB = 12` (`1.0x` K8V4 cache read) sweep + merge (`47` CTAs/`kvh`):
/// attends strictly to `k_cnt <= 512` selected blocks (`<= 2,048` tokens) + unpooled causal tail
/// `[4*n_blocks .. raw_pos+1)` (`1..=4` tokens), reusing `s7e_gqa_hb12_sweep_h2` and
/// `merge_pair2_decode(..., S7E_GQA_CHUNKS)` (`half_ctr += 12`).
/// `meta_u` packs `(l: u6, kvh: u1, lx: u8, tid: u8)` into 23 bits to minimize live GPRs.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn s7e_sparse_dec_hb12_body(
    mut dt_u: u64,
    mut args_u: u64,
    mut half_ctr_u: u64,
    mut meta_u: u32,
    mut raw_pos_u: u32,
) {
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+l") half_ctr_u,
        inout("+r") meta_u,
        inout("+r") raw_pos_u,
        clobber("memory"),
    );

    let tid_u = (meta_u >> 15) & 0xFF;
    let lx_u = (meta_u >> 7) & 0xFF;
    let cx = Ctx {
        bx: 0,
        tid: tid_u as usize,
        dt: dt_u,
        wt: 1,
        args: args_u,
        aux: 0,
    };
    let k_cnt: u32 = {
        let counts = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_COUNTS) as *const i32;
        let kr = *counts;
        if kr <= 0 {
            0
        } else if (kr as u32) > IDX_TOP_K {
            IDX_TOP_K
        } else {
            kr as u32
        }
    };
    let eff_n: u32 = (k_cnt << 2) + ((raw_pos_u & 3u32) + 1u32);
    let per_v: u32 = (eff_n + S7E_GQA_CHUNKS - 1) / S7E_GQA_CHUNKS;
    let v_begin: u32 = lx_u * per_v;
    let v_end: u32 = if v_begin + per_v < eff_n {
        v_begin + per_v
    } else {
        eff_n
    };
    let warp_id = (tid_u >> 5) as usize;
    let lane_u = tid_u & 31;
    let lane = lane_u as usize;

    if warp_id >= 6 {
        thread::sync_threads();
        if v_begin < v_end {
            let l_u = meta_u & 0x3F;
            let kvh_u = (meta_u >> 6) & 1;
            let block_ids =
                arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_BLOCK_IDS) as *const i32;
            let tail_start: u32 = raw_pos_u & !3u32;
            let sel_toks: u32 = k_cnt << 2;
            let n_pos_u: u32 = raw_pos_u + 1u32;
            let dtb = dt_u as *const u64;
            let qidx = ((l_u + 1) / 4 - 1) as usize;
            let maxp = arg_u64(args_u, A_MAXP) as usize;
            let pagetbl = arg_u64(args_u, A_PAGETBL) as *const u32;
            let si = (*(mg_ptr(dtb, MG_D_TOKPOS as usize) as *const i32).add(3)) as usize;
            let (pagetbl_si, layer_cbase) = if pagetbl.is_null() {
                let cslot = arg_u64(args_u, A_CSLOT) as usize;
                (core::ptr::null(), qidx * maxp + si * cslot)
            } else {
                let max_pages = arg_u64(args_u, A_MAX_PAGES) as usize;
                (pagetbl.add(si * max_pages), qidx * maxp)
            };
            let kc = (mg_ptr(dtb, super::qsa_kv::MG_D_KCODE as usize) as *const u8)
                .add(layer_cbase * 512 + (kvh_u as usize) * 256);
            let ks = (mg_ptr(dtb, super::qsa_kv::MG_D_KSCALE as usize) as *const u8)
                .add(layer_cbase * 4 + (kvh_u as usize) * 2);
            let vc = (mg_ptr(dtb, super::qsa_kv::MG_D_VCODE as usize) as *const u8)
                .add(layer_cbase * 256 + (kvh_u as usize) * 128);
            let vs = (mg_ptr(dtb, super::qsa_kv::MG_D_VSCALE as usize) as *const u8)
                .add(layer_cbase * 32 + (kvh_u as usize) * 16);

            let tile0 = cx.sh_f32(0) as *mut u8;
            let tile1 = tile0.add(S7E_GQA_BUF_BYTES);
            let pw = warp_id - 6;
            let tp0 = (v_end - v_begin).min(S7E_GQA_STEP as u32);
            s7e_sparse_stage_tile_2w::<true>(
                tile0,
                kc,
                ks,
                vc,
                vs,
                pagetbl_si,
                block_ids,
                sel_toks,
                tail_start,
                n_pos_u,
                v_begin,
                v_end,
                S7E_GQA_STEP as u32,
                tp0 as usize,
                pw,
                lane,
            );
            thread::sync_threads();

            let mut v_next = v_begin + tp0;
            let mut buf = 0u32;
            while v_next < v_end {
                let tp_nxt = (v_end - v_next).min(S7E_GQA_STEP as u32);
                let nxt_tile = if buf == 0 { tile1 } else { tile0 };
                s7e_sparse_stage_tile_2w::<false>(
                    nxt_tile,
                    kc,
                    ks,
                    vc,
                    vs,
                    pagetbl_si,
                    block_ids,
                    sel_toks,
                    tail_start,
                    n_pos_u,
                    v_next,
                    v_end,
                    S7E_GQA_STEP as u32,
                    tp_nxt as usize,
                    pw,
                    lane,
                );
                thread::sync_threads();
                buf ^= 1;
                v_next += tp_nxt;
            }
        }
    } else {
        let kvh_u = (meta_u >> 6) & 1;
        let h0 = (kvh_u as usize) * 12 + warp_id * 2;
        if v_begin < v_end {
            let l_u = meta_u & 0x3F;
            let qidx = ((l_u + 1) / 4 - 1) as usize;
            let qn_tab = arg_u64(args_u, A_PREP_QN) as *const u64;
            let qn = *qn_tab.add(qidx) as *const f32;
            let qf = arg_u64(args_u, A_PREP_QF) as *const f32;
            let qsm_w = cx.sh_f32(warp_id * 256);

            super::fused_st_qsa_prep::q_prep_to_qsm_warp(qf.add(h0 * 512), qn, qsm_w, raw_pos_u, lane_u);
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
            let (q0_0, q0_1, q0_2, q0_3, q0_4, q0_5, q0_6, q0_7) =
                s7e_read_qsm_swizzled(qsm_w, lane);

            super::fused_st_qsa_prep::q_prep_to_qsm_warp(
                qf.add((h0 + 1) * 512),
                qn,
                qsm_w,
                raw_pos_u,
                lane_u,
            );
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
            let (q1_0, q1_1, q1_2, q1_3, q1_4, q1_5, q1_6, q1_7) =
                s7e_read_qsm_swizzled(qsm_w, lane);
            thread::sync_threads();

            let mut m0 = -1e30f32;
            let mut l0 = 0.0f32;
            let (mut a0_0, mut a0_1, mut a0_2, mut a0_3, mut a0_4, mut a0_5, mut a0_6, mut a0_7) =
                (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let mut m1 = -1e30f32;
            let mut l1 = 0.0f32;
            let (mut a1_0, mut a1_1, mut a1_2, mut a1_3, mut a1_4, mut a1_5, mut a1_6, mut a1_7) =
                (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);

            let tile0 = cx.sh_f32(0) as *const u8;
            let tile1 = tile0.add(S7E_GQA_BUF_BYTES);
            let mut tp_cur = (v_end - v_begin).min(S7E_GQA_STEP as u32);
            let mut v_next = v_begin + tp_cur;
            thread::sync_threads();

            let mut buf = 0u32;
            while v_next < v_end {
                let tp_nxt = (v_end - v_next).min(S7E_GQA_STEP as u32);
                let cur_tile = if buf == 0 { tile0 } else { tile1 };
                s7e_gqa_hb12_sweep_h2::<false>(
                    cur_tile, tp_cur as usize, lane, 0, 0, 0,
                    q0_0, q0_1, q0_2, q0_3, q0_4, q0_5, q0_6, q0_7,
                    q1_0, q1_1, q1_2, q1_3, q1_4, q1_5, q1_6, q1_7,
                    &mut m0, &mut l0, &mut a0_0, &mut a0_1, &mut a0_2, &mut a0_3, &mut a0_4, &mut a0_5, &mut a0_6, &mut a0_7,
                    &mut m1, &mut l1, &mut a1_0, &mut a1_1, &mut a1_2, &mut a1_3, &mut a1_4, &mut a1_5, &mut a1_6, &mut a1_7,
                );
                thread::sync_threads();
                buf ^= 1;
                tp_cur = tp_nxt;
                v_next += tp_nxt;
            }
            let cur_tile = if buf == 0 { tile0 } else { tile1 };
            s7e_gqa_hb12_sweep_h2::<false>(
                cur_tile, tp_cur as usize, lane, 0, 0, 0,
                q0_0, q0_1, q0_2, q0_3, q0_4, q0_5, q0_6, q0_7,
                q1_0, q1_1, q1_2, q1_3, q1_4, q1_5, q1_6, q1_7,
                &mut m0, &mut l0, &mut a0_0, &mut a0_1, &mut a0_2, &mut a0_3, &mut a0_4, &mut a0_5, &mut a0_6, &mut a0_7,
                &mut m1, &mut l1, &mut a1_0, &mut a1_1, &mut a1_2, &mut a1_3, &mut a1_4, &mut a1_5, &mut a1_6, &mut a1_7,
            );

            let dtb = dt_u as *const u64;
            let part = mg_ptr(dtb, MG_D_ATTN_PART as usize) as *mut f32;
            let partm = mg_ptr(dtb, MG_D_ATTN_PARTM as usize) as *mut f32;
            let partl = mg_ptr(dtb, MG_D_ATTN_PARTL as usize) as *mut f32;
            let idx0 = h0 * (S7E_GQA_CHUNKS as usize) + (lx_u as usize);
            let idx1 = (h0 + 1) * (S7E_GQA_CHUNKS as usize) + (lx_u as usize);
            let p0 = part.add(idx0 * 256 + lane * 8);
            s7e_st_v4_f32(p0, a0_0, a0_1, a0_2, a0_3);
            s7e_st_v4_f32(p0.add(4), a0_4, a0_5, a0_6, a0_7);
            let p1 = part.add(idx1 * 256 + lane * 8);
            s7e_st_v4_f32(p1, a1_0, a1_1, a1_2, a1_3);
            s7e_st_v4_f32(p1.add(4), a1_4, a1_5, a1_6, a1_7);
            if lane == 0 {
                *partm.add(idx0) = m0;
                *partl.add(idx0) = l0;
                *partm.add(idx1) = m1;
                *partl.add(idx1) = l1;
            }
        } else {
            // Empty chunk (`v_begin >= v_end`, CTA-uniform): match producer barrier #1, skip Q prep
            // and 2 KB `d_attn_part` zero stores (`merge_pair2_decode` skips `partl == 0.0`).
            thread::sync_threads();
            if lane == 0 {
                let dtb = dt_u as *const u64;
                let partm = mg_ptr(dtb, MG_D_ATTN_PARTM as usize) as *mut f32;
                let partl = mg_ptr(dtb, MG_D_ATTN_PARTL as usize) as *mut f32;
                let idx0 = h0 * (S7E_GQA_CHUNKS as usize) + (lx_u as usize);
                let idx1 = (h0 + 1) * (S7E_GQA_CHUNKS as usize) + (lx_u as usize);
                *partm.add(idx0) = -1e30f32;
                *partl.add(idx0) = 0.0f32;
                *partm.add(idx1) = -1e30f32;
                *partl.add(idx1) = 0.0f32;
            }
        }
    }
    thread::sync_threads();

    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+l") half_ctr_u,
        inout("+r") meta_u,
        clobber("memory"),
    );

    let kvh_u = (meta_u >> 6) & 1;
    let lx_u = (meta_u >> 7) & 0xFF;
    let tid_u = (meta_u >> 15) & 0xFF;
    let qsa_ctr = arg_u64(args_u, A_QSA_CTR) as *mut u32;
    let b_base = S7E_GQA_DEC_CTR_BASE + (kvh_u as usize) * 3;
    let c_sweep = qsa_ctr.add((b_base + 0) * 16 + 1);
    let c_ready = qsa_ctr.add((b_base + 1) * 16 + 1);
    let c_merge = qsa_ctr.add((b_base + 2) * 16 + 1);

    if tid_u == 0 {
        let old = s7_atom_release_gpu_add_u32(c_sweep, 1);
        if old == S7E_GQA_CHUNKS - 1 {
            ptx_asm!(
                "fence.acquire.gpu; st.global.u32 [%0], 0;",
                in("l") c_sweep,
                clobber("memory"),
            );
            s7_st_release_gpu_u32(c_ready, 1);
        }
    }

    if lx_u < 6 {
        if tid_u == 0 {
            while s7_ld_relaxed_gpu_u32(c_ready) == 0 {}
        }
        ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
        let cx_m = Ctx {
            bx: 0,
            tid: tid_u as usize,
            dt: dt_u,
            wt: 1,
            args: args_u,
            aux: 0,
        };
        let h0_u = kvh_u * 12 + lx_u * 2;
        super::fused_st_attn_merge::merge_pair2_decode(&cx_m, dt_u, tid_u, h0_u, S7E_GQA_CHUNKS);
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        if tid_u == 0 {
            let m_old = s7_atom_release_gpu_add_u32(c_merge, 1);
            if m_old == 5 {
                ptx_asm!(
                    "fence.acquire.gpu; st.global.u32 [%0], 0; st.global.u32 [%1], 0;",
                    in("l") c_merge,
                    in("l") c_ready,
                    clobber("memory"),
                );
                s7_red_release_gpu_add_u32(half_ctr_u as *mut u32, 12);
            }
        }
    }
}

/// Self-contained decode sparse descriptor guard with opaque entry fence (prevents LLVM CSE of
/// `qi * 8` or `AP_IDX_*` table pointers across surrounding validation/dense decode paths).
#[inline(always)]
unsafe fn idx_can_sparse_dec(mut args_u: u64, mut l_u: u32) -> bool {
    ptx_asm!("", inout("+l") args_u, inout("+r") l_u, clobber("memory"));
    let maxp = arg_u64(args_u, A_MAXP) as usize;
    let cslot = arg_u64(args_u, A_CSLOT) as usize;
    let pagetbl = arg_u64(args_u, A_PAGETBL);
    if (maxp & 3) != 0 || (pagetbl == 0 && (cslot & 3) != 0) {
        return false;
    }
    let qi = ((l_u + 1) / 4 - 1) as usize;
    let w_tab = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_QK_W_TAB) as *const u64;
    let s_tab = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_QK_S_TAB) as *const u64;
    let qn_tab = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_QN_TAB) as *const u64;
    let kn_tab = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_KN_TAB) as *const u64;
    !w_tab.is_null()
        && !s_tab.is_null()
        && !qn_tab.is_null()
        && !kn_tab.is_null()
        && *w_tab.add(qi) != 0
        && *s_tab.add(qi) != 0
        && *qn_tab.add(qi) != 0
        && *kn_tab.add(qi) != 0
        && arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_KCACHE) != 0
        && arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_TAIL) != 0
        && arg_u64(args_u, A_CUR_SLOT) != 0
        && arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_Q_RAW) != 0
        && arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_K_RAW) != 0
        && arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_SCORES) != 0
        && arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_CAND_A) != 0
        && arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_CAND_B) != 0
        && arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_BLOCK_IDS) != 0
        && arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_COUNTS) != 0
        && arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_SUB_DONE) != 0
        && arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_SUB_GRP) != 0
}

/// Self-contained 8-CTA parallel dense decode incremental K-cache update (`n_pos <= 2051` or
/// `AKS_QSA_SPARSE_DECODE=0`): runs on `kvh == 0, lx in 180..188` (idle on `short_65`, 100%
/// concurrent with dense attention, leaving 56 more idle CTAs free for `out_proj` preload), using
/// 0-inner-barrier `idx_project_k_8cta` + self-resetting `d_qsa_ctr[S7E_IDX_K_DEC_CTR]` (`old == 7`)
/// where the 8th arriver runs `fence.acquire.gpu` + 1-warp `idx_commit_k_rows_warp`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn idx_dense_kcache_update_dec_8(
    mut dt_u: u64,
    mut args_u: u64,
    mut meta_u: u32,
    mut raw_pos_u: u32,
) {
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") meta_u,
        inout("+r") raw_pos_u,
        clobber("memory"),
    );
    let maxp = arg_u64(args_u, A_MAXP) as usize;
    let cslot = arg_u64(args_u, A_CSLOT) as usize;
    let pagetbl = arg_u64(args_u, A_PAGETBL) as *const u32;
    let w_tab = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_QK_W_TAB) as *const u64;
    let s_tab = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_QK_S_TAB) as *const u64;
    let kn_tab = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_KN_TAB) as *const u64;
    let kcache = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_KCACHE) as *mut u8;
    let tail_buf = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_TAIL) as *mut u16;
    let cur_u = arg_u64(args_u, A_CUR_SLOT);
    let k_raw_u = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_K_RAW);
    if (maxp & 3) == 0
        && (!pagetbl.is_null() || (cslot & 3) == 0)
        && !w_tab.is_null()
        && !s_tab.is_null()
        && !kn_tab.is_null()
        && !kcache.is_null()
        && !tail_buf.is_null()
        && cur_u != 0
        && k_raw_u != 0
    {
        let l_u = meta_u & 0x3F;
        let sub_bx = ((meta_u >> 7) & 0xFF) - 180;
        let tid_u = (meta_u >> 15) & 0xFF;
        let qi = ((l_u + 1) / 4 - 1) as usize;
        let w_qk = *w_tab.add(qi);
        let s_qk = *s_tab.add(qi);
        let kn = *kn_tab.add(qi) as *const u16;
        if w_qk != 0 && s_qk != 0 && !kn.is_null() {
            let cx_sh = Ctx {
                bx: 0,
                tid: tid_u as usize,
                dt: dt_u,
                wt: 1,
                args: args_u,
                aux: 0,
            };
            let sh_u = cx_sh.sh_f32(0) as u64;
            super::fused_st_qsa_prep::idx_project_k_8cta(
                w_qk, s_qk, cur_u, k_raw_u, 1, sub_bx, tid_u,
            );
            if tid_u == 0 {
                let c_kdone = (arg_u64(args_u, A_QSA_CTR) as *mut u32)
                    .add(S7E_IDX_K_DEC_CTR * 16 + 1);
                let old = s7_atom_release_gpu_add_u32(c_kdone, 1);
                let last: u32 = if old == 7 {
                    ptx_asm!(
                        "fence.acquire.gpu; st.global.u32 [%0], 0;",
                        in("l") c_kdone,
                        clobber("memory"),
                    );
                    1u32
                } else {
                    0u32
                };
                *(sh_u as *mut u32) = last;
            }
            thread::sync_threads();
            if *(sh_u as *const u32) != 0 && tid_u < 32 {
                ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                let dtb = dt_u as *const u64;
                let si = (*(mg_ptr(dtb, MG_D_TOKPOS as usize) as *const i32).add(3)) as usize;
                let agents = arg_u64(args_u, A_AGENTS) as usize;
                let pagetbl_si = if pagetbl.is_null() {
                    core::ptr::null()
                } else {
                    pagetbl.add(si * (arg_u64(args_u, A_MAX_PAGES) as usize))
                };
                let stage_buf =
                    arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_VERIFY_STAGE) as *mut u16;
                let tail_sess = tail_buf.add((qi * agents + si) * 3 * 128);
                let stage_sess = if stage_buf.is_null() {
                    core::ptr::null_mut()
                } else {
                    stage_buf.add(
                        (qi * agents + si)
                            * super::fused_st_qsa_prep::IDX_VERIFY_STAGE_U16_PER_ENTRY,
                    )
                };
                super::fused_st_qsa_prep::idx_commit_k_rows_warp(
                    k_raw_u as *const f32,
                    kn,
                    kcache,
                    tail_sess,
                    stage_sess,
                    pagetbl_si,
                    si * cslot,
                    qi,
                    maxp >> 2,
                    raw_pos_u as usize,
                    1,
                    false,
                    tid_u as usize,
                );
            }
            thread::sync_threads();
        }
    }
    ptx_asm!("", clobber("memory"));
}

/// All-376-CTA Sparse Decode driver (`n_pos > 2051` when `AKS_QSA_SPARSE_DECODE != "0"`):
/// Phase I (`idx_project_qk_grid`) -> `sub_bar #1` -> Phase II (`idx_score_anchor_376` +
/// `sub_bar #2` when `n_blocks > 512`) -> Phase III (`idx_select_top512_376` on `bx == 0`
/// overlapped with `raw_pos` K8V4 pack on `bx = 373..375` + `idx_commit` on `bx = 375`) ->
/// Phase IV (`lx < 47` `s7e_sparse_dec_hb12_body`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn s7e_sparse_dec_driver(
    mut dt_u: u64,
    mut args_u: u64,
    mut half_ctr_u: u64,
    mut meta_u: u32,
    mut raw_pos_u: u32,
) {
    const HALF_CTAS: u32 = (FUSED_CTAS / 2) as u32;
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+l") half_ctr_u,
        inout("+r") meta_u,
        inout("+r") raw_pos_u,
        clobber("memory"),
    );

    // Phase I: 320-CTA `Idx_Q` (512) + `Idx_K` (128) projection from `d_cur` (`642`).
    {
        let l_u = meta_u & 0x3F;
        let kvh_u = (meta_u >> 6) & 1;
        let lx_u = (meta_u >> 7) & 0xFF;
        let tid_u = (meta_u >> 15) & 0xFF;
        let bx_u = kvh_u * HALF_CTAS + lx_u;
        let qi_u = ((l_u + 1) / 4 - 1) as usize;
        let cx0 = Ctx {
            bx: bx_u as usize,
            tid: tid_u as usize,
            dt: dt_u,
            wt: 1,
            args: args_u,
            aux: 0,
        };
        let w_tab = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_QK_W_TAB) as *const u64;
        let s_tab = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_QK_S_TAB) as *const u64;
        let w_qk = *w_tab.add(qi_u);
        let s_qk = *s_tab.add(qi_u);
        let d_cur = arg_u64(args_u, A_CUR_SLOT);
        let q_raw = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_Q_RAW);
        let k_raw = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_K_RAW);
        super::fused_st_qsa_prep::idx_project_qk_grid(
            w_qk,
            s_qk,
            d_cur,
            q_raw,
            k_raw,
            1,
            1,
            bx_u,
            tid_u,
            cx0.sh_f32(0) as u64,
        );
        let sub_done = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_SUB_DONE) as *mut u64;
        let sub_grp = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_SUB_GRP) as *mut u64;
        let mut dummy_t = 0u64;
        super::fused::sub_bar_sync(bx_u as usize, tid_u as usize, sub_done, sub_grp, &mut dummy_t);
    }

    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+l") half_ctr_u,
        inout("+r") meta_u,
        inout("+r") raw_pos_u,
        clobber("memory"),
    );

    // Phase II: All 376 CTAs score `d_idx_k_cache[0..n_blocks]` if `n_blocks > 512`, then sync.
    {
        let l_u = meta_u & 0x3F;
        let kvh_u = (meta_u >> 6) & 1;
        let lx_u = (meta_u >> 7) & 0xFF;
        let tid_u = (meta_u >> 15) & 0xFF;
        let bx_u = kvh_u * HALF_CTAS + lx_u;
        let n_blocks_u = raw_pos_u >> 2;
        if n_blocks_u > IDX_TOP_K {
            let qi_u = (l_u + 1) / 4 - 1;
            let cx2 = Ctx {
                bx: bx_u as usize,
                tid: tid_u as usize,
                dt: dt_u,
                wt: 1,
                args: args_u,
                aux: 0,
            };
            let dtb = dt_u as *const u64;
            let maxp = arg_u64(args_u, A_MAXP);
            let pagetbl = arg_u64(args_u, A_PAGETBL) as *const u32;
            let si = (*(mg_ptr(dtb, MG_D_TOKPOS as usize) as *const i32).add(3)) as usize;
            let (pagetbl_si_u, si_cbase_u) = if pagetbl.is_null() {
                let cslot = arg_u64(args_u, A_CSLOT);
                (0u64, (si as u64) * cslot)
            } else {
                let max_pages = arg_u64(args_u, A_MAX_PAGES) as usize;
                (pagetbl.add(si * max_pages) as u64, 0u64)
            };
            let q_raw = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_Q_RAW);
            idx_score_anchor_376::<false>(
                args_u,
                cx2.sh_f32(0) as u64,
                bx_u,
                tid_u,
                qi_u,
                raw_pos_u,
                n_blocks_u,
                q_raw,
                maxp,
                pagetbl_si_u,
                si_cbase_u,
            );
            let sub_done = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_SUB_DONE) as *mut u64;
            let sub_grp = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_SUB_GRP) as *mut u64;
            let mut dummy_t = 0u64;
            super::fused::sub_bar_sync(bx_u as usize, tid_u as usize, sub_done, sub_grp, &mut dummy_t);
        }
    }

    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+l") half_ctr_u,
        inout("+r") meta_u,
        inout("+r") raw_pos_u,
        clobber("memory"),
    );

    // Phase IIIa (overlapped with Phase IIIb `lvl = 0` on `bx < 64`):
    // CTAs `373..375` pack `raw_pos` to global K8V4 (`kvh = 0, 1`);
    // CTA `375` warp 0 updates `d_idx_tail_state` / `d_idx_k_cache`.
    // Published globally by `idx_select_top512_376`'s L0 `sub_bar_sync` (`0` extra barriers).
    {
        let l_u = meta_u & 0x3F;
        let kvh_u = (meta_u >> 6) & 1;
        let lx_u = (meta_u >> 7) & 0xFF;
        let tid_u = (meta_u >> 15) & 0xFF;
        let bx_u = kvh_u * HALF_CTAS + lx_u;
        if bx_u == 373 || bx_u == 374 {
            let warp_id = tid_u >> 5;
            let lane_u = tid_u & 31;
            if warp_id >= 6 {
                let kvh_kv = (bx_u - 373) as usize;
                let qi_u = ((l_u + 1) / 4 - 1) as usize;
                let cx2 = Ctx {
                    bx: bx_u as usize,
                    tid: tid_u as usize,
                    dt: dt_u,
                    wt: 1,
                    args: args_u,
                    aux: 0,
                };
                let dtb = dt_u as *const u64;
                let maxp = arg_u64(args_u, A_MAXP) as usize;
                let pagetbl = arg_u64(args_u, A_PAGETBL) as *const u32;
                let si = (*(mg_ptr(dtb, MG_D_TOKPOS as usize) as *const i32).add(3)) as usize;
                let (pagetbl_si, layer_cbase) = if pagetbl.is_null() {
                    let cslot = arg_u64(args_u, A_CSLOT) as usize;
                    (core::ptr::null(), qi_u * maxp + si * cslot)
                } else {
                    let max_pages = arg_u64(args_u, A_MAX_PAGES) as usize;
                    (pagetbl.add(si * max_pages), qi_u * maxp)
                };
                let dp_w = kv_phys_slot(raw_pos_u as usize, pagetbl_si);
                let raw_sh_u32 = cx2.sh_f32(S7E_GQA_SH_RAW_KV) as *mut u32;
                if warp_id == 6 {
                    let kc = (mg_ptr(dtb, super::qsa_kv::MG_D_KCODE as usize) as *mut u8)
                        .add(layer_cbase * 512 + kvh_kv * 256);
                    let ks = (mg_ptr(dtb, super::qsa_kv::MG_D_KSCALE as usize) as *mut u8)
                        .add(layer_cbase * 4 + kvh_kv * 2);
                    let kn_tab = arg_u64(args_u, A_PREP_KN) as *const u64;
                    let kn = *kn_tab.add(qi_u) as *const f32;
                    let kv = arg_u64(args_u, A_PREP_KV) as *const f32;
                    super::fused_st_qsa_prep::k_stage_pack_warp(
                        kv.add(kvh_kv * 256),
                        kn,
                        cx2.sh_f32(1536),
                        raw_sh_u32,
                        cx2.sh_f32(S7E_GQA_SH_KS_TMP) as *mut u32,
                        kc.add(dp_w * 512),
                        ks.add(dp_w * 4),
                        true,
                        raw_pos_u,
                        lane_u,
                    );
                } else {
                    let vc = (mg_ptr(dtb, super::qsa_kv::MG_D_VCODE as usize) as *mut u8)
                        .add(layer_cbase * 256 + kvh_kv * 128);
                    let vs = (mg_ptr(dtb, super::qsa_kv::MG_D_VSCALE as usize) as *mut u8)
                        .add(layer_cbase * 32 + kvh_kv * 16);
                    let vv = arg_u64(args_u, A_PREP_VV) as *const f32;
                    super::fused_st_qsa_prep::v_pack_warp(
                        vv.add(kvh_kv * 256),
                        cx2.sh_f32(1792),
                        raw_sh_u32.add(64),
                        cx2.sh_f32(S7E_GQA_SH_VS_TMP) as *mut u32,
                        vc.add(dp_w * 256),
                        vs.add(dp_w * 32),
                        true,
                        lane_u,
                    );
                }
            }
        } else if bx_u == 375 && tid_u < 32 {
            let qi_u = ((l_u + 1) / 4 - 1) as usize;
            let dtb = dt_u as *const u64;
            let maxp = arg_u64(args_u, A_MAXP) as usize;
            let cslot = arg_u64(args_u, A_CSLOT) as usize;
            let pagetbl = arg_u64(args_u, A_PAGETBL) as *const u32;
            let agents = arg_u64(args_u, A_AGENTS) as usize;
            let si = (*(mg_ptr(dtb, MG_D_TOKPOS as usize) as *const i32).add(3)) as usize;
            let (pagetbl_si, si_cbase) = if pagetbl.is_null() {
                (core::ptr::null(), si * cslot)
            } else {
                let max_pages = arg_u64(args_u, A_MAX_PAGES) as usize;
                (pagetbl.add(si * max_pages), 0usize)
            };
            let k_raw = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_K_RAW) as *const f32;
            let kn_tab = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_KN_TAB) as *const u64;
            let kn = *kn_tab.add(qi_u) as *const u16;
            let kcache = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_KCACHE) as *mut u8;
            let tail_buf = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_TAIL) as *mut u16;
            let stage_buf =
                arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_VERIFY_STAGE) as *mut u16;
            let tail_sess = tail_buf.add((qi_u * agents + si) * 3 * 128);
            let stage_sess = if stage_buf.is_null() {
                core::ptr::null_mut()
            } else {
                stage_buf.add(
                    (qi_u * agents + si)
                        * super::fused_st_qsa_prep::IDX_VERIFY_STAGE_U16_PER_ENTRY,
                )
            };
            super::fused_st_qsa_prep::idx_commit_k_rows_warp(
                k_raw,
                kn,
                kcache,
                tail_sess,
                stage_sess,
                pagetbl_si,
                si_cbase,
                qi_u,
                maxp >> 2,
                raw_pos_u as usize,
                1,
                false,
                tid_u as usize,
            );
        }
    }

    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+l") half_ctr_u,
        inout("+r") meta_u,
        inout("+r") raw_pos_u,
        clobber("memory"),
    );

    // Phase IIIb: Deterministic Top-512 selection (`out_ids`, `out_cnt`, K8V4 & Idx_K all globally
    // visible on exit via `idx_select_top512_376`'s `sub_bar_sync`).
    {
        let kvh_u = (meta_u >> 6) & 1;
        let lx_u = (meta_u >> 7) & 0xFF;
        let tid_u = (meta_u >> 15) & 0xFF;
        let bx_u = kvh_u * HALF_CTAS + lx_u;
        let cx3 = Ctx {
            bx: bx_u as usize,
            tid: tid_u as usize,
            dt: dt_u,
            wt: 1,
            args: args_u,
            aux: 0,
        };
        let out_ids = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_BLOCK_IDS);
        let out_cnt = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_COUNTS);
        idx_select_top512_376::<false>(
            args_u,
            cx3.sh_f32(0) as u64,
            bx_u,
            tid_u,
            raw_pos_u >> 2,
            out_ids,
            out_cnt,
        );
    }

    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+l") half_ctr_u,
        inout("+r") meta_u,
        inout("+r") raw_pos_u,
        clobber("memory"),
    );

    // Phase IV: `47` CTAs/`kvh` run sparse `HB = 12` sweep + merge (`half_ctr += 12`).
    if ((meta_u >> 7) & 0xFF) < S7E_GQA_CHUNKS {
        s7e_sparse_dec_hb12_body(dt_u, args_u, half_ctr_u, meta_u, raw_pos_u);
    }
}

/// Shared multi-chunk (`chunks_u > 1`, `HB = 2`) virtual-CTA body for `run_fused_prep_attn`
/// and Stage-7 `S7-F4` `run_s7_f4_prep_attn_half`. When `half_ctr` is non-null, each of the `6`
/// last-chunk-wins CTAs signals `+2` after `merge_pair2_decode` + `bar.sync` (`6 x 2 = 12` total).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_fused_prep_attn_chunk_body(
    cx_in: &Ctx,
    mut dt_u: u64,
    mut args_u: u64,
    mut tid_u: u32,
    mut l_u: u32,
    mut vb: u32,
    mut chunks_u: u32,
    mut n_pos_u: u32,
    mut raw_pos_u: u32,
    half_ctr: *mut u32,
) {
    const HB: usize = 2;
    const NG: usize = 12 / HB;
    let mut half_ctr_u = half_ctr as u64;
    let cx = Ctx {
        bx: cx_in.bx,
        tid: tid_u as usize,
        dt: dt_u,
        wt: 1,
        args: args_u,
        aux: 0,
    };
    // ---- Phase 1: Concurrent 4-warp inline Q + K + V prep prologue ---------
    {
        let g = vb % (NG as u32);
        let cc = vb / (NG as u32);
        let c = cc % chunks_u;
        let kvh = cc / chunks_u;
        let per = (n_pos_u + chunks_u - 1) / chunks_u;
        let begin = c * per;
        let end = if begin + per < n_pos_u {
            begin + per
        } else {
            n_pos_u
        };
        let chunk_has_raw = raw_pos_u >= begin && raw_pos_u < end;
        let write_kv = (g == 0) && (chunk_has_raw || (raw_pos_u >= n_pos_u && c == 0));
        let need_kv = chunk_has_raw || write_kv;
        let mut tid_p1 = tid_u;
        ptx_asm!("", inout("+r") tid_p1);
        let warp_id = tid_p1 >> 5;
        let lane_u = tid_p1 & 31;

        if warp_id < 2 {
            let j = warp_id as usize;
            let h = (kvh * 12 + g * (HB as u32)) as usize + j;
            let qidx = ((l_u + 1) / 4 - 1) as usize;
            let qn_tab = arg_u64(args_u, A_PREP_QN) as *const u64;
            let qn = *qn_tab.add(qidx) as *const f32;
            let qf = arg_u64(args_u, A_PREP_QF) as *const f32;
            super::fused_st_qsa_prep::q_prep_to_qsm_warp(
                qf.add(h * 512),
                qn,
                cx.sh_f32(j * 256),
                raw_pos_u,
                lane_u,
            );
        } else if warp_id == 2 && need_kv {
            let qidx = ((l_u + 1) / 4 - 1) as usize;
            let kn_tab = arg_u64(args_u, A_PREP_KN) as *const u64;
            let kn = *kn_tab.add(qidx) as *const f32;
            let kv = arg_u64(args_u, A_PREP_KV) as *const f32;
            let (kc_w, ks_w) = if write_kv {
                let dtb = dt_u as *const u64;
                let maxp = arg_u64(args_u, A_MAXP) as usize;
                let pagetbl = arg_u64(args_u, A_PAGETBL) as *const u32;
                let si = (*(mg_ptr(dtb, MG_D_TOKPOS as usize) as *const i32).add(3)) as usize;
                let (pagetbl_si, layer_cbase) = if pagetbl.is_null() {
                    let cslot = arg_u64(args_u, A_CSLOT) as usize;
                    (core::ptr::null(), qidx * maxp + si * cslot)
                } else {
                    let max_pages = arg_u64(args_u, A_MAX_PAGES) as usize;
                    (pagetbl.add(si * max_pages), qidx * maxp)
                };
                let dp_w = kv_phys_slot(raw_pos_u as usize, pagetbl_si);
                let off_pos = layer_cbase + dp_w;
                (
                    (mg_ptr(dtb, super::qsa_kv::MG_D_KCODE as usize) as *mut u8)
                        .add(off_pos * 512 + (kvh as usize) * 256),
                    (mg_ptr(dtb, super::qsa_kv::MG_D_KSCALE as usize) as *mut u8)
                        .add(off_pos * 4 + (kvh as usize) * 2),
                )
            } else {
                (core::ptr::null_mut(), core::ptr::null_mut())
            };
            super::fused_st_qsa_prep::k_stage_pack_warp(
                kv.add((kvh as usize) * 256),
                kn,
                cx.sh_f32(1024),
                cx.sh_f32(SH_KCODE_OFF) as *mut u32,
                cx.sh_f32(SH_KSCALE_OFF) as *mut u32,
                kc_w,
                ks_w,
                write_kv,
                raw_pos_u,
                lane_u,
            );
        } else if warp_id == 3 && need_kv {
            let vv = arg_u64(args_u, A_PREP_VV) as *const f32;
            let (vc_w, vs_w) = if write_kv {
                let dtb = dt_u as *const u64;
                let qidx = ((l_u + 1) / 4 - 1) as usize;
                let maxp = arg_u64(args_u, A_MAXP) as usize;
                let pagetbl = arg_u64(args_u, A_PAGETBL) as *const u32;
                let si = (*(mg_ptr(dtb, MG_D_TOKPOS as usize) as *const i32).add(3)) as usize;
                let (pagetbl_si, layer_cbase) = if pagetbl.is_null() {
                    let cslot = arg_u64(args_u, A_CSLOT) as usize;
                    (core::ptr::null(), qidx * maxp + si * cslot)
                } else {
                    let max_pages = arg_u64(args_u, A_MAX_PAGES) as usize;
                    (pagetbl.add(si * max_pages), qidx * maxp)
                };
                let dp_w = kv_phys_slot(raw_pos_u as usize, pagetbl_si);
                let off_pos = layer_cbase + dp_w;
                (
                    (mg_ptr(dtb, super::qsa_kv::MG_D_VCODE as usize) as *mut u8)
                        .add(off_pos * 256 + (kvh as usize) * 128),
                    (mg_ptr(dtb, super::qsa_kv::MG_D_VSCALE as usize) as *mut u8)
                        .add(off_pos * 32 + (kvh as usize) * 16),
                )
            } else {
                (core::ptr::null_mut(), core::ptr::null_mut())
            };
            super::fused_st_qsa_prep::v_pack_warp(
                vv.add((kvh as usize) * 256),
                cx.sh_f32(1280),
                cx.sh_f32(SH_VCODE_OFF) as *mut u32,
                cx.sh_f32(SH_VSCALE_OFF) as *mut u32,
                vc_w,
                vs_w,
                write_kv,
                lane_u,
            );
        }
    }
    thread::sync_threads();
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+l") half_ctr_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") vb,
        inout("+r") chunks_u,
        inout("+r") n_pos_u,
        inout("+r") raw_pos_u,
        clobber("memory"),
    );

    // ---- Phase 2: K8V4 chunk attention sweep + 8-warp reduction ------------
    {
        let dtb = dt_u as *const u64;
        let g = vb % (NG as u32);
        let cc = vb / (NG as u32);
        let c = cc % chunks_u;
        let kvh = cc / chunks_u;
        let qidx = ((l_u + 1) / 4 - 1) as usize;
        let maxp = arg_u64(args_u, A_MAXP) as usize;
        let pagetbl = arg_u64(args_u, A_PAGETBL) as *const u32;
        let si = (*(mg_ptr(dtb, MG_D_TOKPOS as usize) as *const i32).add(3)) as usize;
        let (pagetbl_si, layer_cbase) = if pagetbl.is_null() {
            let cslot = arg_u64(args_u, A_CSLOT) as usize;
            (core::ptr::null(), qidx * maxp + si * cslot)
        } else {
            let max_pages = arg_u64(args_u, A_MAX_PAGES) as usize;
            (pagetbl.add(si * max_pages), qidx * maxp)
        };
        let per = (n_pos_u + chunks_u - 1) / chunks_u;
        let begin = c * per;
        let end = if begin + per < n_pos_u {
            begin + per
        } else {
            n_pos_u
        };
        let same_page =
            !pagetbl_si.is_null() && begin < end && ((begin >> 9) == ((end - 1) >> 9));
        let page_cbase = if same_page {
            let pp = *pagetbl_si.add((begin >> 9) as usize);
            if pp == u32::MAX {
                ptx_asm!("trap;");
            }
            layer_cbase + (pp as usize) * 512
        } else {
            layer_cbase
        };
        let kc = (mg_ptr(dtb, super::qsa_kv::MG_D_KCODE as usize) as *const u8)
            .add(page_cbase * 512 + (kvh as usize) * 256);
        let ks = (mg_ptr(dtb, super::qsa_kv::MG_D_KSCALE as usize) as *const u8)
            .add(page_cbase * 4 + (kvh as usize) * 2);
        let vc = (mg_ptr(dtb, super::qsa_kv::MG_D_VCODE as usize) as *const u8)
            .add(page_cbase * 256 + (kvh as usize) * 128);
        let vs = (mg_ptr(dtb, super::qsa_kv::MG_D_VSCALE as usize) as *const u8)
            .add(page_cbase * 32 + (kvh as usize) * 16);

        let raw_target = if raw_pos_u >= begin && raw_pos_u < end {
            raw_pos_u
        } else {
            u32::MAX
        };
        let tid = tid_u as usize;
        let lane = (tid_u & 31) as usize;
        let warp_id = tid_u >> 5;
        let d0 = lane * 8;
        let kg = lane >> 4;
        let vg = lane >> 1;
        let h0 = (kvh * 12 + g * (HB as u32)) as usize;
        let qsm = cx.sh_f32(0);
        let sh_u32 = qsm as *const u32;

        let mut m0 = -1e30f32;
        let mut l0 = 0.0f32;
        let (mut a0_0, mut a0_1, mut a0_2, mut a0_3, mut a0_4, mut a0_5, mut a0_6, mut a0_7) = (
            0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32,
        );
        let mut m1 = -1e30f32;
        let mut l1 = 0.0f32;
        let (mut a1_0, mut a1_1, mut a1_2, mut a1_3, mut a1_4, mut a1_5, mut a1_6, mut a1_7) = (
            0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32,
        );

        let mut p = begin + warp_id;
        if p < end {
            let l2_pol = attn_l2_policy_evict_normal();
            let mut kw: u64;
            let mut vp: u32;
            let mut vs_r: u32;
            let mut ks_r: u32;
            if p == raw_target {
                let k0w = *sh_u32.add(SH_KCODE_OFF + lane * 2);
                let k1w = *sh_u32.add(SH_KCODE_OFF + lane * 2 + 1);
                kw = (k0w as u64) | ((k1w as u64) << 32);
                vp = *sh_u32.add(SH_VCODE_OFF + lane);
                vs_r = *sh_u32.add(SH_VSCALE_OFF + vg);
                ks_r = *sh_u32.add(SH_KSCALE_OFF + kg);
            } else {
                let dp0 = if same_page {
                    (p & 511) as usize
                } else {
                    kv_phys_slot(p as usize, pagetbl_si)
                };
                kw = attn_ld_l2norm_u64(kc.add(dp0 * 512 + d0), l2_pol);
                vp = attn_ld_l2norm_u32(vc.add(dp0 * 256 + lane * 4), l2_pol);
                vs_r = attn_ld_l2norm_u8(vs.add(dp0 * 32 + vg), l2_pol);
                ks_r = attn_ld_l2norm_u8(ks.add(dp0 * 4 + kg), l2_pol);
            }

            while p < end {
                let p_next = p + 8;
                let mut nkw = 0u64;
                let mut nvp = 0u32;
                let mut nvs = 0u32;
                let mut nks = 0u32;
                if p_next < end {
                    if p_next == raw_target {
                        let nk0w = *sh_u32.add(SH_KCODE_OFF + lane * 2);
                        let nk1w = *sh_u32.add(SH_KCODE_OFF + lane * 2 + 1);
                        nkw = (nk0w as u64) | ((nk1w as u64) << 32);
                        nvp = *sh_u32.add(SH_VCODE_OFF + lane);
                        nvs = *sh_u32.add(SH_VSCALE_OFF + vg);
                        nks = *sh_u32.add(SH_KSCALE_OFF + kg);
                    } else {
                        let dpn = if same_page {
                            (p_next & 511) as usize
                        } else {
                            kv_phys_slot(p_next as usize, pagetbl_si)
                        };
                        nkw = attn_ld_l2norm_u64(kc.add(dpn * 512 + d0), l2_pol);
                        nvp = attn_ld_l2norm_u32(vc.add(dpn * 256 + lane * 4), l2_pol);
                        nvs = attn_ld_l2norm_u8(vs.add(dpn * 32 + vg), l2_pol);
                        nks = attn_ld_l2norm_u8(ks.add(dpn * 4 + kg), l2_pol);
                    }
                }

                let (k0, k1, k2, k3) = cvt_e4m3x4_f32x4_hw(kw as u32);
                let (k4, k5, k6, k7) = cvt_e4m3x4_f32x4_hw((kw >> 32) as u32);
                let kf = e8m0_to_f32(ks_r as u8);

                let mut dot0 = ((*qsm.add(lane) * k0 + *qsm.add(32 + (lane ^ 4)) * k1)
                    + (*qsm.add(64 + (lane ^ 8)) * k2 + *qsm.add(96 + (lane ^ 12)) * k3)
                    + ((*qsm.add(128 + (lane ^ 16)) * k4 + *qsm.add(160 + (lane ^ 20)) * k5)
                        + (*qsm.add(192 + (lane ^ 24)) * k6
                            + *qsm.add(224 + (lane ^ 28)) * k7)))
                    * kf;
                let mut dot1 = ((*qsm.add(256 + lane) * k0 + *qsm.add(288 + (lane ^ 4)) * k1)
                    + (*qsm.add(320 + (lane ^ 8)) * k2 + *qsm.add(352 + (lane ^ 12)) * k3)
                    + ((*qsm.add(384 + (lane ^ 16)) * k4 + *qsm.add(416 + (lane ^ 20)) * k5)
                        + (*qsm.add(448 + (lane ^ 24)) * k6
                            + *qsm.add(480 + (lane ^ 28)) * k7)))
                    * kf;

                let mut off = 16u32;
                while off > 0 {
                    dot0 += warp::shuffle_xor_f32(dot0, off);
                    dot1 += warp::shuffle_xor_f32(dot1, off);
                    off >>= 1;
                }

                let sc0 = dot0 * 0.0625;
                let mn0 = if sc0 > m0 { sc0 } else { m0 };
                let c0 = (m0 - mn0).exp();
                let w0 = (sc0 - mn0).exp();
                m0 = mn0;
                l0 = l0 * c0 + w0;

                let sc1 = dot1 * 0.0625;
                let mn1 = if sc1 > m1 { sc1 } else { m1 };
                let c1 = (m1 - mn1).exp();
                let w1 = (sc1 - mn1).exp();
                m1 = mn1;
                l1 = l1 * c1 + w1;

                let vsc = cvt_e4m3_f32_hw(vs_r as u8);
                let (e0, e1) = cvt_e2m1x2_f32_s01(vp);
                let v0 = vsc * e0;
                let v1 = vsc * e1;
                a0_0 = a0_0 * c0 + w0 * v0;
                a0_1 = a0_1 * c0 + w0 * v1;
                a1_0 = a1_0 * c1 + w1 * v0;
                a1_1 = a1_1 * c1 + w1 * v1;
                let (e2, e3) = cvt_e2m1x2_f32_s01(vp >> 8);
                let v2 = vsc * e2;
                let v3 = vsc * e3;
                a0_2 = a0_2 * c0 + w0 * v2;
                a0_3 = a0_3 * c0 + w0 * v3;
                a1_2 = a1_2 * c1 + w1 * v2;
                a1_3 = a1_3 * c1 + w1 * v3;
                let (e4, e5) = cvt_e2m1x2_f32_s01(vp >> 16);
                let v4 = vsc * e4;
                let v5 = vsc * e5;
                a0_4 = a0_4 * c0 + w0 * v4;
                a0_5 = a0_5 * c0 + w0 * v5;
                a1_4 = a1_4 * c1 + w1 * v4;
                a1_5 = a1_5 * c1 + w1 * v5;
                let (e6, e7) = cvt_e2m1x2_f32_s01(vp >> 24);
                let v6 = vsc * e6;
                let v7 = vsc * e7;
                a0_6 = a0_6 * c0 + w0 * v6;
                a0_7 = a0_7 * c0 + w0 * v7;
                a1_6 = a1_6 * c1 + w1 * v6;
                a1_7 = a1_7 * c1 + w1 * v7;

                kw = nkw;
                vp = nvp;
                vs_r = nvs;
                ks_r = nks;
                p = p_next;
            }
        }

        let red = cx.sh_f32(1024);
        let (gm0, gl0, gacc0) = part_reduce_8warp(
            red,
            tid,
            warp_id as usize,
            lane,
            m0,
            l0,
            a0_0,
            a0_1,
            a0_2,
            a0_3,
            a0_4,
            a0_5,
            a0_6,
            a0_7,
        );
        {
            let idx0 = h0 * chunks_u as usize + c as usize;
            let part = mg_ptr(dtb, MG_D_ATTN_PART as usize) as *mut f32;
            *part.add(idx0 * 256 + tid) = gacc0;
            if tid == 0 {
                let partm = mg_ptr(dtb, MG_D_ATTN_PARTM as usize) as *mut f32;
                let partl = mg_ptr(dtb, MG_D_ATTN_PARTL as usize) as *mut f32;
                *partm.add(idx0) = gm0;
                *partl.add(idx0) = gl0;
            }
        }
        thread::sync_threads();

        let (gm1, gl1, gacc1) = part_reduce_8warp(
            red,
            tid,
            warp_id as usize,
            lane,
            m1,
            l1,
            a1_0,
            a1_1,
            a1_2,
            a1_3,
            a1_4,
            a1_5,
            a1_6,
            a1_7,
        );
        {
            let idx1 = (h0 + 1) * chunks_u as usize + c as usize;
            let part = mg_ptr(dtb, MG_D_ATTN_PART as usize) as *mut f32;
            *part.add(idx1 * 256 + tid) = gacc1;
            if tid == 0 {
                let partm = mg_ptr(dtb, MG_D_ATTN_PARTM as usize) as *mut f32;
                let partl = mg_ptr(dtb, MG_D_ATTN_PARTL as usize) as *mut f32;
                *partm.add(idx1) = gm1;
                *partl.add(idx1) = gl1;
            }
        }
        thread::sync_threads();
    }
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+l") half_ctr_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") vb,
        inout("+r") chunks_u,
        inout("+r") n_pos_u,
        inout("+r") raw_pos_u,
        clobber("memory"),
    );

    // ---- Phase 3: Last-chunk-wins merge (`chunks_u > 1`) ------------------
    {
        let g = vb % (NG as u32);
        let cc = vb / (NG as u32);
        let kvh = cc / chunks_u;
        let pair_id = (kvh * (NG as u32) + g) as usize;
        let h0_u = (pair_id * HB) as u32;
        let flag_ptr = cx.sh_f32(SH_FLAG_OFF) as *mut u32;
        if tid_u == 0 {
            let qsa_ctr = arg_u64(args_u, A_QSA_CTR) as *mut u32;
            let ctr_ptr = qsa_ctr.add(pair_id * 16 + 1);
            let old: u32;
            ptx_asm!(
                "atom.release.gpu.global.add.u32 %0, [%1], 1;",
                out("=r") old,
                in("l") ctr_ptr,
                clobber("memory"),
            );
            let is_last = if old == chunks_u - 1 { 1u32 } else { 0u32 };
            if is_last != 0 {
                ptx_asm!(
                    "fence.acquire.gpu; st.global.u32 [%0], 0;",
                    in("l") ctr_ptr,
                    clobber("memory"),
                );
            }
            *flag_ptr = is_last;
        }
        thread::sync_threads();
        if *flag_ptr != 0 {
            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            super::fused_st_attn_merge::merge_pair2_decode(&cx, dt_u, tid_u, h0_u, chunks_u);
            thread::sync_threads();
            if half_ctr_u != 0 && tid_u == 0 {
                s7_red_release_gpu_add_u32(half_ctr_u as *mut u32, 2);
            }
        }
    }
}

/// Stage-7 decode `qsa_kvh_ctr[kvh]` / `qsa_half_ctr[kvh]` byte offsets off `dp = dt[MG_D_DENSE_PART]`
/// (`S7_CTR_BASE_OFF_BYTES (7_340_032) + {3328, 3584}`). Derived locally at `tid == 0` / post-fence
/// so ZERO 64-bit counter pointers straddle the 3 validation guards (`0 B` spill in `fused_mixed`).
const S7_DEC_KVH_CTR_OFF_BYTES: u64 = 7_340_032 + 3_328;
const S7_DEC_HALF_CTR_OFF_BYTES: u64 = 7_340_032 + 3_584;
const _: () = assert!(
    S7_DEC_KVH_CTR_OFF_BYTES == 0x70_0d00
        && S7_DEC_HALF_CTR_OFF_BYTES == 0x70_0e00
        && S7_DEC_HALF_CTR_OFF_BYTES + 2 * 128 <= 8 * 1024 * 1024
);

#[inline(always)]
unsafe fn s7_dec_kvh_ctr_ptr(dt_u: u64, kvh_u: u32) -> *const u32 {
    let dp = mg_ptr(dt_u as *const u64, super::MG_D_DENSE_PART);
    (dp + S7_DEC_KVH_CTR_OFF_BYTES + (kvh_u as u64) * 128) as *const u32
}

#[inline(always)]
unsafe fn s7_dec_half_ctr_ptr(dt_u: u64, kvh_u: u32) -> *mut u32 {
    let dp = mg_ptr(dt_u as *const u64, super::MG_D_DENSE_PART);
    (dp + S7_DEC_HALF_CTR_OFF_BYTES + (kvh_u as u64) * 128) as *mut u32
}

/// Stage-7C verify `qsa_half_ctr[kvh]` byte offset off `dp = dt[MG_D_DENSE_PART]`
/// (`S7C_VERIFY_BRANCH_CTR_OFF_BYTES (7_372_800) + 3584 == 7_376_384 == 0x708e00`).
/// Derived locally inside `tid == 0` signal sites so `half_ctr_u: u64` NEVER occupies 2 GPRs
/// across verify Phase A/B/C bodies (`0 B` spill in `fused_spec_round`).
const S7C_VER_HALF_CTR_OFF_BYTES: u64 = 7_372_800 + 3_584;
const _: () = assert!(
    S7C_VER_HALF_CTR_OFF_BYTES == 0x70_8e00
        && S7C_VER_HALF_CTR_OFF_BYTES + 2 * 128 <= 8 * 1024 * 1024
);

#[inline(always)]
unsafe fn s7c_ver_half_ctr_ptr(dt_u: u64, kvh_u: u32) -> *mut u32 {
    let dp = mg_ptr(dt_u as *const u64, super::MG_D_DENSE_PART);
    (dp + S7C_VER_HALF_CTR_OFF_BYTES + (kvh_u as u64) * 128) as *mut u32
}

/// Stage-7 `S7-F4` Phase-2 `kvh`-localized `qsa_prep + attn_part + attn_merge` entrypoint:
/// - Idle CTAs (`!active_attn`, e.g. `176/188` CTAs for `n_pos <= 64`) bypass `kvh_ctr` completely
///   and jump straight into Phase 3 (`out_proj`) to pre-issue `LDG.256`s!
/// - Active CTAs wait on `qsa_kvh_ctr[kvh] >= kvh_tgt`, run `n_pos == 0` / `chunks_u == 1` /
///   `chunks_u > 1` (`kvh`-local remap), and bump `qsa_half_ctr[kvh]` by exactly `12` total
///   (`12 x +1` for `chunks_u == 1` or `n_pos == 0`, `6 x +2` for `chunks_u > 1`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn run_s7_f4_prep_attn_half(
    cx: &Ctx,
    l: u32,
    kvh: u32,
    lx: u32,
    kvh_ctr: *const u32,
    kvh_tgt: u32,
    half_ctr: *mut u32,
) {
    let _ = (kvh_ctr, half_ctr);
    const HB: usize = 2;
    const NG: usize = 12 / HB;
    const HALF_CTAS: u32 = (FUSED_CTAS / 2) as u32; // 188
    if (l & 3) != 3 || cx.is_barrier_walk() || cx.dt == 0 || cx.args == 0 {
        return;
    }

    // Stage-1 header guard: keep ZERO 64-bit pointers (`tk`, `pagetbl`, `kvh_ctr`, `half_ctr`)
    // live across `if bad` or `if raw_pos_i32 < 0` (`0 B` spill in `fused_mixed` & `fused_compose`).
    let bad = {
        let qidx_u = (l + 1) / 4 - 1;
        let qn_tab = cx.ap::<u64>(A_PREP_QN) as *const u64;
        let kn_tab = cx.ap::<u64>(A_PREP_KN) as *const u64;
        let qsa_ctr = cx.ap::<u32>(A_QSA_CTR);
        let mut b = qidx_u >= 12
            || qn_tab.is_null()
            || kn_tab.is_null()
            || qsa_ctr.is_null()
            || cx.a64(A_PREP_KV) == 0
            || cx.a64(A_PREP_VV) == 0
            || cx.a64(A_PREP_QF) == 0
            || cx.a64(A_PREP_DPOS) == 0;
        if !b {
            let qi = qidx_u as usize;
            if *qn_tab.add(qi) == 0 || *kn_tab.add(qi) == 0 {
                b = true;
            }
        }
        b
    };
    if bad {
        zero_triggered(cx);
        if lx < 12 {
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            if cx.tid == 0 {
                s7_red_release_gpu_add_u32(s7_dec_half_ctr_ptr(cx.dt, kvh), 1);
            }
        }
        return;
    }

    // Stage-2 tokpos guard: fence `(dt_u, args_u)` and load `tk` ONLY after `if bad`, read its 3 i32s
    // so `tk` dies cleanly without CSE/spill across `if bad` or into Stage-3 (`0 B` spill).
    let (raw_pos, n_pos, si, cslot) = {
        let mut dt_u = cx.dt;
        let mut args_u = cx.args;
        ptx_asm!("", inout("+l") dt_u, inout("+l") args_u, clobber("memory"));
        let tk = mg_ptr(dt_u as *const u64, MG_D_TOKPOS as usize) as *const i32;
        if tk.is_null() {
            zero_triggered(cx);
            if lx < 12 {
                ptx_asm!("bar.sync 0, 256;", clobber("memory"));
                if cx.tid == 0 {
                    s7_red_release_gpu_add_u32(s7_dec_half_ctr_ptr(cx.dt, kvh), 1);
                }
            }
            return;
        }
        let raw_pos_i32 = *tk.add(1);
        let n_pos_i32 = *tk.add(2);
        let si_i32 = *tk.add(3);
        let cslot = *((args_u + A_CSLOT as u64 * 8) as *const u64) as usize;
        let agents = *((args_u + A_AGENTS as u64 * 8) as *const u64) as usize;
        if raw_pos_i32 < 0
            || n_pos_i32 < 0
            || si_i32 < 0
            || agents == 0
            || (si_i32 as usize) >= agents
            || cslot == 0
            || (raw_pos_i32 as usize) >= cslot
        {
            zero_triggered(cx);
            if lx < 12 {
                ptx_asm!("bar.sync 0, 256;", clobber("memory"));
                if cx.tid == 0 {
                    s7_red_release_gpu_add_u32(s7_dec_half_ctr_ptr(cx.dt, kvh), 1);
                }
            }
            return;
        }
        (raw_pos_i32 as usize, n_pos_i32 as usize, si_i32 as usize, cslot)
    };

    ptx_asm!("", clobber("memory"));
    // Stage-3 KV geometry & descriptor guard (loads `A_MAXP`/`A_PAGETBL`/`A_MAX_PAGES` ONLY here).
    let kv_bad = {
        let dtb = cx.dt as *const u64;
        let maxp = cx.a64(A_MAXP) as usize;
        let pagetbl = cx.ap::<u32>(A_PAGETBL) as *const u32;
        let max_pages = cx.a64(A_MAX_PAGES) as usize;
        let paged_ok =
            !pagetbl.is_null() && max_pages > 0 && cslot <= max_pages * 512 && maxp % 512 == 0;
        let seg_ok =
            pagetbl.is_null() && si * cslot + n_pos <= maxp && si * cslot + raw_pos < maxp;
        n_pos > cslot
            || (!paged_ok && !seg_ok)
            || mg_ptr(dtb, super::qsa_kv::MG_D_KCODE as usize) == 0
            || mg_ptr(dtb, super::qsa_kv::MG_D_KSCALE as usize) == 0
            || mg_ptr(dtb, super::qsa_kv::MG_D_VCODE as usize) == 0
            || mg_ptr(dtb, super::qsa_kv::MG_D_VSCALE as usize) == 0
            || mg_ptr(dtb, MG_D_QFULL) == 0
            || mg_ptr(dtb, MG_D_QSA_ATTN) == 0
            || mg_ptr(dtb, MG_D_ATTN_PART as usize) == 0
            || mg_ptr(dtb, MG_D_ATTN_PARTM as usize) == 0
            || mg_ptr(dtb, MG_D_ATTN_PARTL as usize) == 0
    };
    if kv_bad {
        zero_triggered(cx);
        if lx < 12 {
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            if cx.tid == 0 {
                s7_red_release_gpu_add_u32(s7_dec_half_ctr_ptr(cx.dt, kvh), 1);
            }
        }
        return;
    }

    // Opaque post-validation fence: kills all validation descriptors/pointers and packs
    // `(l, kvh, lx, tid)` into 1 u32 (`meta_dec`), saving >= 10 peak GPRs in `fused_decode`.
    let mut dt_post = cx.dt;
    let mut args_post = cx.args;
    let mut half_ctr_post = s7_dec_half_ctr_ptr(cx.dt, kvh) as u64;
    let mut kvh_ctr_post = s7_dec_kvh_ctr_ptr(cx.dt, kvh) as u64;
    let mut meta_dec: u32 = (l & 0x3F)
        | ((kvh & 1) << 6)
        | ((lx & 0xFF) << 7)
        | (((cx.tid as u32) & 0xFF) << 15);
    let mut n_pos_u_pre = n_pos as u32;
    let mut raw_pos_pre = raw_pos as u32;
    let mut kvh_tgt_post = kvh_tgt;
    ptx_asm!(
        "",
        inout("+l") dt_post,
        inout("+l") args_post,
        inout("+l") half_ctr_post,
        inout("+l") kvh_ctr_post,
        inout("+r") meta_dec,
        inout("+r") n_pos_u_pre,
        inout("+r") raw_pos_pre,
        inout("+r") kvh_tgt_post,
        clobber("memory"),
    );

    if n_pos_u_pre >= SPARSE_DECODE_MIN_NPOS as u32
        && n_pos_u_pre == raw_pos_pre + 1
        && (arg_u64(args_post, super::fused_st_qsa_prep::AP_IDX_FLAGS) & 3) == 3
        && idx_can_sparse_dec(args_post, meta_dec & 0x3F)
    {
        s7e_sparse_dec_driver(dt_post, args_post, half_ctr_post, meta_dec, raw_pos_pre);
        return;
    }

    let n_pos_p = n_pos_u_pre as usize;
    let lx_p = (meta_dec >> 7) & 0xFF;
    // Keep `d_idx_k_cache` + `d_idx_tail_state` warm on `n_pos <= 2051` (or `AKS_QSA_SPARSE_DECODE=0`)
    // across 8 idle CTAs (`kvh == 0, lx in 180..188` — 8x less atomic contention, concurrent with attn).
    if n_pos_u_pre > 0
        && ((meta_dec >> 6) & 1) == 0
        && lx_p >= 180
        && (arg_u64(args_post, super::fused_st_qsa_prep::AP_IDX_FLAGS) & 2) != 0
    {
        idx_dense_kcache_update_dec_8(dt_post, args_post, meta_dec, raw_pos_pre);
    }

    let use_gqa_pre = n_pos_p >= S7E_GQA_MIN_NPOS;
    let chunks_u_pre = if use_gqa_pre {
        S7E_GQA_CHUNKS
    } else {
        decode_attn_chunks(n_pos_p) as u32
    };
    let active_attn = if use_gqa_pre {
        lx_p < S7E_GQA_CHUNKS
    } else if n_pos_u_pre == 0 || chunks_u_pre == 1 {
        lx_p < 12
    } else {
        lx_p < (NG as u32) * chunks_u_pre
    };
    if !active_attn {
        return;
    }
    let tid_p = (meta_dec >> 15) & 0xFF;
    if n_pos_u_pre > 0 {
        let pagetbl_p = arg_u64(args_post, A_PAGETBL) as *const u32;
        if !pagetbl_p.is_null() {
            let si_p = (*(mg_ptr(dt_post as *const u64, MG_D_TOKPOS as usize) as *const i32).add(3))
                as usize;
            let mp_p = arg_u64(args_post, A_MAX_PAGES) as usize;
            let _ = kv_phys_slot(raw_pos_pre as usize, pagetbl_p.add(si_p * mp_p));
        }
    }

    if tid_p == 0 {
        while (s7_ld_relaxed_gpu_u32(kvh_ctr_post as *const u32).wrapping_sub(kvh_tgt_post) as i32)
            < 0
        {}
    }
    ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));

    let mut dt_u = dt_post;
    let mut args_u = args_post;
    let mut half_ctr_u = half_ctr_post;
    let mut kvh_u = (meta_dec >> 6) & 1;
    let mut lx_u = lx_p;
    let mut tid_u = tid_p;
    let mut l_u = meta_dec & 0x3F;
    let mut raw_pos_u = raw_pos_pre;
    let mut n_pos_u = n_pos_u_pre;
    let mut chunks_u = chunks_u_pre;
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+l") half_ctr_u,
        inout("+r") kvh_u,
        inout("+r") lx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") raw_pos_u,
        inout("+r") n_pos_u,
        inout("+r") chunks_u,
        clobber("memory"),
    );

    let lcx = Ctx {
        bx: (kvh_u * HALF_CTAS + lx_u) as usize,
        tid: tid_u as usize,
        dt: dt_u,
        wt: 1,
        args: args_u,
        aux: 0,
    };
    if n_pos_u == 0 {
        let out = mg_ptr(dt_u as *const u64, MG_D_QSA_ATTN) as *mut f32;
        *out.add(((kvh_u * 12 + lx_u) * 256 + tid_u) as usize) = 0.0f32;
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        if tid_u == 0 {
            s7_red_release_gpu_add_u32(half_ctr_u as *mut u32, 1);
        }
        zero_triggered(&lcx);
        return;
    }
    if n_pos_u >= S7E_GQA_MIN_NPOS as u32 {
        s7e_gqa_dec_hb12_body(
            &lcx,
            dt_u,
            args_u,
            half_ctr_u,
            kvh_u,
            lx_u,
            tid_u,
            l_u,
            n_pos_u,
            raw_pos_u,
        );
        return;
    }
    if chunks_u == 1 {
        let vb = kvh_u * 12 + lx_u;
        run_fused_prep_attn_single_chunk_h1(
            &lcx, dt_u, args_u, vb, tid_u, l_u, n_pos_u, raw_pos_u,
        );
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        if tid_u == 0 {
            s7_red_release_gpu_add_u32(half_ctr_u as *mut u32, 1);
        }
        return;
    }

    let mut v_half = lx_u;
    while v_half < (NG as u32) * chunks_u {
        let g = v_half % (NG as u32);
        let c = v_half / (NG as u32);
        let vb = (kvh_u * chunks_u + c) * (NG as u32) + g;
        run_fused_prep_attn_chunk_body(
            &lcx,
            dt_u,
            args_u,
            tid_u,
            l_u,
            vb,
            chunks_u,
            n_pos_u,
            raw_pos_u,
            half_ctr_u as *mut u32,
        );
        v_half += HALF_CTAS;
    }
}

// ===========================================================================
// Stage-7C `S7C-F4`: Fused Verify `qsa_prep + attn_part + attn_merge` (`5 -> 1` bar)
//   SMEM: `4,113` f32 words (`16,452 B <= 24,576 B`), peak GPRs `<= 88` (`0/0/0 B` spill).
//   0-ULP bit-exact `Plain == Spec` parity across Regimes 1/2/3 (`n_pos = 1..262K`).
// ===========================================================================
const S7C_PQ_CTR: usize = super::fused::P_QSA_Q as usize * super::fused::ARG_STRIDE + 4; // 3076
const S7C_P_PREP: usize = super::fused::P_QSA_PREP as usize * super::fused::ARG_STRIDE; // 3200
const S7C_P_KV: usize = S7C_P_PREP + 0; // 3200: b.kv [8][512]
const S7C_P_VV: usize = S7C_P_PREP + 1; // 3201: b.vv [8][512]
const S7C_P_QF: usize = S7C_P_PREP + 3; // 3203: b.qfull [8][12288]
const S7C_P_KNTAB: usize = S7C_P_PREP + 5; // 3205: u64[12] d_k_norm
const S7C_P_QNTAB: usize = S7C_P_PREP + 6; // 3206: u64[12] d_q_norm
const S7C_P_POSBANK: usize = S7C_P_PREP + 11; // 3211: d_pos_bank i32[8][2]
const S7C_PM_OUT: usize = super::fused::P_ATTN_MERGE as usize * super::fused::ARG_STRIDE + 2; // 3330
const S7C_PM_OUTSTRIDE: usize = super::fused::P_ATTN_MERGE as usize * super::fused::ARG_STRIDE + 3; // 3331
const S7C_SH_KV_BASE: usize = 1024; // 8 rows x 128 u32 = 1,024 words (`[1024..2048)`)
const S7C_SH_ROT_BASE: usize = 2048; // 4 warps x 256 f32 = 1,024 words (`[2048..3072)`)
const S7C_SH_RED_BASE: usize = 2048; // part_reduce_8warp 2,064 words (`[2048..4112)`)
const S7C_SH_VFLAG: usize = 4112; // 1 word (`4,113` words = `16,452 B <= 24,576 B`)
const S7C_BOUNDARY_STRIDE: u32 = 125;

const _: () = assert!(
    S7C_PQ_CTR == 3076
        && S7C_P_KV == 3200
        && S7C_P_VV == 3201
        && S7C_P_QF == 3203
        && S7C_P_KNTAB == 3205
        && S7C_P_QNTAB == 3206
        && S7C_P_POSBANK == 3211
        && S7C_PM_OUT == 3330
        && S7C_PM_OUTSTRIDE == 3331
        && S7C_SH_VFLAG + 1 <= super::fused::SH_F32
        && S7C_SH_VFLAG + 1 <= super::fused::ARENA_W_ATTN_PART.0 + super::fused::ARENA_W_ATTN_PART.1
        && VERIFY_W * 24 * (S7C_BOUNDARY_STRIDE as usize) <= PART_SLOTS
        && 16 + VERIFY_W * 24 < 832,
    "Stage-7C S7C-F4 Verify QSA+Attn SMEM/slot/counter invariants drifted"
);

/// Packs new verify KV rows `t in 0..n_kv_pack` for `kvh` across warps `4..8` into CTA-local
/// `KV_new_sh[t]` (`sh[1024 + t*128 .. +128]`), using warp-private `rot_tmp[w]` (`sh[2048 + w*256]`).
/// When `write_row_mask` matches (`u32::MAX` = write all `t`, or a single `r` = write only `t == r`),
/// persists into global paged/segmented KV cache (`kc/ks/vc/vs`). Zero CTA barriers inside.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn s7c_verify_pack_kv_new_sh(
    cx: &Ctx,
    dt_u: u64,
    args_u: u64,
    l_u: u32,
    kvh_u: u32,
    w_slot: u32,
    lane_u: u32,
    n_kv_pack: u32,
    write_all: bool,
    write_only_row: u32,
) {
    let qidx = ((l_u + 1) / 4 - 1) as usize;
    let kn_tab = arg_u64(args_u, S7C_P_KNTAB) as *const u64;
    let kn = *kn_tab.add(qidx) as *const f32;
    let posbank = arg_u64(args_u, S7C_P_POSBANK) as *const i32;
    let rot_w = cx.sh_f32(S7C_SH_ROT_BASE + (w_slot as usize) * 256);

    let mut t = w_slot;
    while t < n_kv_pack {
        let write_this = write_all || t == write_only_row;
        let slot_pos = (*posbank.add((t as usize) * 2)) as u32;
        let rope_pos = super::fused_st_qsa_prep::tree2_rope_pos(args_u, posbank, t);
        let sh_row = cx.sh_f32(S7C_SH_KV_BASE + (t as usize) * 128) as *mut u32;
        let (kc_w, ks_w, vc_w, vs_w) = if write_this {
            let dtb = dt_u as *const u64;
            let maxp = arg_u64(args_u, PP_MAXP) as usize;
            let pagetbl = arg_u64(args_u, PP_PAGETBL) as *const u32;
            let (pagetbl_si, layer_cbase) = if pagetbl.is_null() {
                let si_cbase = arg_u64(args_u, PP_SICBASE) as usize;
                (core::ptr::null(), qidx * maxp + si_cbase)
            } else {
                let si = arg_u64(args_u, PP_SI) as usize;
                let max_pages = arg_u64(args_u, PP_MAX_PAGES) as usize;
                (pagetbl.add(si * max_pages), qidx * maxp)
            };
            let dp_w = kv_phys_slot(slot_pos as usize, pagetbl_si);
            let off_pos = layer_cbase + dp_w;
            (
                (mg_ptr(dtb, super::qsa_kv::MG_D_KCODE as usize) as *mut u8)
                    .add(off_pos * 512 + (kvh_u as usize) * 256),
                (mg_ptr(dtb, super::qsa_kv::MG_D_KSCALE as usize) as *mut u8)
                    .add(off_pos * 4 + (kvh_u as usize) * 2),
                (mg_ptr(dtb, super::qsa_kv::MG_D_VCODE as usize) as *mut u8)
                    .add(off_pos * 256 + (kvh_u as usize) * 128),
                (mg_ptr(dtb, super::qsa_kv::MG_D_VSCALE as usize) as *mut u8)
                    .add(off_pos * 32 + (kvh_u as usize) * 16),
            )
        } else {
            (
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                core::ptr::null_mut(),
            )
        };
        let kv_src = (arg_u64(args_u, S7C_P_KV) + (t as u64) * 2048) as *const f32;
        super::fused_st_qsa_prep::k_stage_pack_warp(
            kv_src.add((kvh_u as usize) * 256),
            kn,
            rot_w,
            sh_row,
            sh_row.add(112),
            kc_w,
            ks_w,
            write_this,
            rope_pos,
            lane_u,
        );
        let vv_src = (arg_u64(args_u, S7C_P_VV) + (t as u64) * 2048) as *const f32;
        super::fused_st_qsa_prep::v_pack_warp(
            vv_src.add((kvh_u as usize) * 256),
            rot_w,
            sh_row.add(64),
            sh_row.add(96),
            vc_w,
            vs_w,
            write_this,
            lane_u,
        );
        t += 4;
    }
}

/// Stage-7D zero-spill 2-row K8V4 `D=2` `L2::evict_normal` sweep + 8-warp reduction helper
/// for `s7c_verify_quad4_chunk_body` (`J_OFF = 0` for rows `r0..r0+2`, `J_OFF = 2` for `r0+2..r0+4`).
/// Cuts peak live accumulators in half (`40 -> 20` GPRs), streams V nibble pairs `(v0,v1)` inline
/// (`-6` GPRs), pre-folds lane offsets into `kc/ks/vc/vs` (`-3` GPRs), and blocks LICM hoisting
/// across `while v_half < total_v` (`0 B` spill, `+0 B` SMEM, strict `0`-ULP parity vs Decode).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn s7c_verify_sweep_pair2<const J_OFF: u32>(
    dt_u: u64,
    args_u: u64,
    tid_u: u32,
    v_half_u: u32,
    prefix_u: u32,
    per_u: u32,
    meta_u: u32,
) {
    let mut tid_p2 = tid_u;
    ptx_asm!("", inout("+r") tid_p2);
    let cx = Ctx {
        bx: 0,
        tid: tid_p2 as usize,
        dt: dt_u,
        wt: 1,
        args: args_u,
        aux: 0,
    };
    let dtb = dt_u as *const u64;
    let l_u = meta_u & 0x3F;
    let kvh_u = (meta_u >> 6) & 1;
    let live_rows_u = (meta_u >> 7) & 0xF;
    let chunks_u = (meta_u >> 11) & 0x7F;
    let hr = v_half_u % 24;
    let c_u = v_half_u / 24;
    let h_loc_u = hr >> 1;
    let r_blk_u = hr & 1;
    let r0_pair = (r_blk_u << 2) + J_OFF;
    let h = (kvh_u * 12 + h_loc_u) as usize;
    let qidx = ((l_u + 1) / 4 - 1) as usize;
    let maxp = arg_u64(args_u, PP_MAXP) as usize;
    let pagetbl = arg_u64(args_u, PP_PAGETBL) as *const u32;
    let (pagetbl_si, layer_cbase) = if pagetbl.is_null() {
        let si_cbase = arg_u64(args_u, PP_SICBASE) as usize;
        (core::ptr::null(), qidx * maxp + si_cbase)
    } else {
        let si = arg_u64(args_u, PP_SI) as usize;
        let max_pages = arg_u64(args_u, PP_MAX_PAGES) as usize;
        (pagetbl.add(si * max_pages), qidx * maxp)
    };
    let begin = c_u * per_u;
    let chunk_hi = begin + per_u;
    let end0 = if r0_pair < live_rows_u {
        let e = prefix_u + r0_pair + 1;
        if chunk_hi < e { chunk_hi } else { e }
    } else {
        0u32
    };
    let end1 = if r0_pair + 1 < live_rows_u {
        let e = prefix_u + r0_pair + 2;
        if chunk_hi < e { chunk_hi } else { e }
    } else {
        0u32
    };
    let end_max = end0.max(end1);
    let old_end = if end_max < prefix_u {
        end_max
    } else {
        prefix_u
    };
    let same_page =
        !pagetbl_si.is_null() && begin < old_end && ((begin >> 9) == ((old_end - 1) >> 9));
    let page_cbase = if same_page {
        let pp = *pagetbl_si.add((begin >> 9) as usize);
        if pp == u32::MAX {
            ptx_asm!("trap;");
        }
        layer_cbase + (pp as usize) * 512
    } else {
        layer_cbase
    };

    let tid = tid_p2 as usize;
    let lane = (tid_p2 & 31) as usize;
    let warp_id = tid_p2 >> 5;
    let kc = (mg_ptr(dtb, super::qsa_kv::MG_D_KCODE as usize) as *const u8)
        .add(page_cbase * 512 + (kvh_u as usize) * 256 + lane * 8);
    let ks = (mg_ptr(dtb, super::qsa_kv::MG_D_KSCALE as usize) as *const u8)
        .add(page_cbase * 4 + (kvh_u as usize) * 2 + (lane >> 4));
    let vc = (mg_ptr(dtb, super::qsa_kv::MG_D_VCODE as usize) as *const u8)
        .add(page_cbase * 256 + (kvh_u as usize) * 128 + lane * 4);
    let vs = (mg_ptr(dtb, super::qsa_kv::MG_D_VSCALE as usize) as *const u8)
        .add(page_cbase * 32 + (kvh_u as usize) * 16 + (lane >> 1));
    let qsm = cx.sh_f32(0);
    let sh_u32 = qsm as *const u32;

    let mut m0 = -1e30f32;
    let mut l0 = 0.0f32;
    let (mut a0_0, mut a0_1, mut a0_2, mut a0_3, mut a0_4, mut a0_5, mut a0_6, mut a0_7) = (
        0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32,
    );
    let mut m1 = -1e30f32;
    let mut l1 = 0.0f32;
    let (mut a1_0, mut a1_1, mut a1_2, mut a1_3, mut a1_4, mut a1_5, mut a1_6, mut a1_7) = (
        0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32,
    );

    let tree_pm = super::fused_st_qsa_prep::tree2_pair_mask(args_u, r0_pair);
    let mut p = begin + warp_id;
    if p < end_max {
        let l2_pol = attn_l2_policy_evict_normal();
        let mut kw: u64;
        let mut vp: u32;
        let mut vs_r: u32;
        let mut ks_r: u32;
        if p >= prefix_u {
            let kv_off = S7C_SH_KV_BASE + ((p - prefix_u) as usize) * 128;
            let k0w = *sh_u32.add(kv_off + lane * 2);
            let k1w = *sh_u32.add(kv_off + lane * 2 + 1);
            kw = (k0w as u64) | ((k1w as u64) << 32);
            vp = *sh_u32.add(kv_off + 64 + lane);
            vs_r = *sh_u32.add(kv_off + 96 + (lane >> 1));
            ks_r = *sh_u32.add(kv_off + 112 + (lane >> 4));
        } else {
            let dp0 = if same_page {
                (p & 511) as usize
            } else {
                kv_phys_slot(p as usize, pagetbl_si)
            };
            kw = attn_ld_l2norm_u64(kc.add(dp0 * 512), l2_pol);
            vp = attn_ld_l2norm_u32(vc.add(dp0 * 256), l2_pol);
            vs_r = attn_ld_l2norm_u8(vs.add(dp0 * 32), l2_pol);
            ks_r = attn_ld_l2norm_u8(ks.add(dp0 * 4), l2_pol);
        }

        while p < end_max {
            let p_next = p + 8;
            let mut nkw = 0u64;
            let mut nvp = 0u32;
            let mut nvs = 0u32;
            let mut nks = 0u32;
            if p_next < end_max {
                if p_next >= prefix_u {
                    let kv_off = S7C_SH_KV_BASE + ((p_next - prefix_u) as usize) * 128;
                    let nk0w = *sh_u32.add(kv_off + lane * 2);
                    let nk1w = *sh_u32.add(kv_off + lane * 2 + 1);
                    nkw = (nk0w as u64) | ((nk1w as u64) << 32);
                    nvp = *sh_u32.add(kv_off + 64 + lane);
                    nvs = *sh_u32.add(kv_off + 96 + (lane >> 1));
                    nks = *sh_u32.add(kv_off + 112 + (lane >> 4));
                } else {
                    let dpn = if same_page {
                        (p_next & 511) as usize
                    } else {
                        kv_phys_slot(p_next as usize, pagetbl_si)
                    };
                    nkw = attn_ld_l2norm_u64(kc.add(dpn * 512), l2_pol);
                    nvp = attn_ld_l2norm_u32(vc.add(dpn * 256), l2_pol);
                    nvs = attn_ld_l2norm_u8(vs.add(dpn * 32), l2_pol);
                    nks = attn_ld_l2norm_u8(ks.add(dpn * 4), l2_pol);
                }
            }

            let (act0, act1) = if tree_pm == 0 || p < prefix_u {
                (p < end0, p < end1)
            } else {
                let s = p - prefix_u;
                (
                    p < end0 && s < 8 && (((tree_pm >> s) & 1) != 0),
                    p < end1 && s < 8 && (((tree_pm >> (8 + s)) & 1) != 0),
                )
            };

            let (k0, k1, k2, k3) = cvt_e4m3x4_f32x4_hw(kw as u32);
            let (k4, k5, k6, k7) = cvt_e4m3x4_f32x4_hw((kw >> 32) as u32);
            let kf = e8m0_to_f32(ks_r as u8);

            macro_rules! q_dot_pair_row {
                ($q_off:expr, $act:expr) => {{
                    if $act {
                        let qb = qsm.add($q_off);
                        let mut d = ((*qb.add(lane) * k0 + *qb.add(32 + (lane ^ 4)) * k1)
                            + (*qb.add(64 + (lane ^ 8)) * k2 + *qb.add(96 + (lane ^ 12)) * k3)
                            + ((*qb.add(128 + (lane ^ 16)) * k4
                                + *qb.add(160 + (lane ^ 20)) * k5)
                                + (*qb.add(192 + (lane ^ 24)) * k6
                                    + *qb.add(224 + (lane ^ 28)) * k7)))
                            * kf;
                        let mut off = 16u32;
                        while off > 0 {
                            d += warp::shuffle_xor_f32(d, off);
                            off >>= 1;
                        }
                        d
                    } else {
                        0.0f32
                    }
                }};
            }
            let dot0 = q_dot_pair_row!((J_OFF as usize) * 256, act0);
            let dot1 = q_dot_pair_row!(((J_OFF + 1) as usize) * 256, act1);

            let (c0, w0) = if act0 {
                let sc0 = dot0 * 0.0625;
                let mn0 = if sc0 > m0 { sc0 } else { m0 };
                let cf0 = (m0 - mn0).exp();
                let wf0 = (sc0 - mn0).exp();
                m0 = mn0;
                l0 = l0 * cf0 + wf0;
                (cf0, wf0)
            } else {
                (1.0f32, 0.0f32)
            };
            let (c1, w1) = if act1 {
                let sc1 = dot1 * 0.0625;
                let mn1 = if sc1 > m1 { sc1 } else { m1 };
                let cf1 = (m1 - mn1).exp();
                let wf1 = (sc1 - mn1).exp();
                m1 = mn1;
                l1 = l1 * cf1 + wf1;
                (cf1, wf1)
            } else {
                (1.0f32, 0.0f32)
            };

            let vsc = cvt_e4m3_f32_hw(vs_r as u8);
            macro_rules! acc_v_pair {
                ($shift:literal, $a0a:ident, $a0b:ident, $a1a:ident, $a1b:ident) => {{
                    let (ea, eb) = cvt_e2m1x2_f32_s01(vp >> $shift);
                    let va = vsc * ea;
                    let vb = vsc * eb;
                    if act0 {
                        $a0a = $a0a * c0 + w0 * va;
                        $a0b = $a0b * c0 + w0 * vb;
                    }
                    if act1 {
                        $a1a = $a1a * c1 + w1 * va;
                        $a1b = $a1b * c1 + w1 * vb;
                    }
                }};
            }
            acc_v_pair!(0, a0_0, a0_1, a1_0, a1_1);
            acc_v_pair!(8, a0_2, a0_3, a1_2, a1_3);
            acc_v_pair!(16, a0_4, a0_5, a1_4, a1_5);
            acc_v_pair!(24, a0_6, a0_7, a1_6, a1_7);

            kw = nkw;
            vp = nvp;
            vs_r = nvs;
            ks_r = nks;
            p = p_next;
        }
    }

    let red = cx.sh_f32(S7C_SH_RED_BASE);
    macro_rules! finish_pair_j {
        ($j_rel:literal, $mr:ident, $lr:ident, $a0:ident, $a1:ident, $a2:ident, $a3:ident, $a4:ident, $a5:ident, $a6:ident, $a7:ident) => {{
            if r0_pair + $j_rel < live_rows_u {
                let (gm, gl, gacc) = part_reduce_8warp(
                    red,
                    tid,
                    warp_id as usize,
                    lane,
                    $mr,
                    $lr,
                    $a0,
                    $a1,
                    $a2,
                    $a3,
                    $a4,
                    $a5,
                    $a6,
                    $a7,
                );
                if chunks_u == 1 {
                    *cx.sh_f32(((J_OFF + $j_rel) as usize) * 256).add(tid) = if gl > 0.0f32 {
                        (0.0f32 + gacc) / gl
                    } else {
                        0.0f32
                    };
                } else {
                    let idx =
                        ((r0_pair + $j_rel) as usize * 24 + h) * chunks_u as usize + c_u as usize;
                    let part = mg_ptr(dtb, MG_D_ATTN_PART as usize) as *mut f32;
                    *part.add(idx * 256 + tid) = gacc;
                    if tid == 0 {
                        let partm = mg_ptr(dtb, MG_D_ATTN_PARTM as usize) as *mut f32;
                        let partl = mg_ptr(dtb, MG_D_ATTN_PARTL as usize) as *mut f32;
                        *partm.add(idx) = gm;
                        *partl.add(idx) = gl;
                    }
                }
                thread::sync_threads();
            }
        }};
    }
    finish_pair_j!(0, m0, l0, a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7);
    finish_pair_j!(1, m1, l1, a1_0, a1_1, a1_2, a1_3, a1_4, a1_5, a1_6, a1_7);
}

/// Stage-7C/7D `S7C-F4` unified 4-row x 1-head verify chunk body (Regimes 1 & 2, `0 B` spill):
/// - Prologue: warps `0..4` prep Q for rows `r0..r0+4` into `Q_sh[0..1024)`; warps `4..8` pack
///   needed new KV rows into `KV_new_sh[1024..2048)` (with unique global KV persistence).
/// - Sweep: 2 x 2-row `s7c_verify_sweep_pair2` (`20` live acc GPRs vs `40`, Pass B skipped when
///   `r0 + 2 >= live_rows_u`), separated by an opaque lifetime fence -> `<= 88` peak GPRs.
/// - Finalize/Merge: `finalize_quad4_verify` (`chunks == 1`) or `atom.release.gpu` last-chunk-wins
///   `merge_quad4_verify` (`chunks > 1`) + `half_ctr += 4`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn s7c_verify_quad4_chunk_body(
    mut dt_u: u64,
    mut args_u: u64,
    mut tid_u: u32,
    mut v_half_u: u32,
    mut prefix_u: u32,
    mut per_u: u32,
    mut meta_u: u32,
) {
    // ---- Phase 1: Concurrent 8-warp Q (0..4) + KV (4..8) prologue ----------
    {
        let mut tid_p1 = tid_u;
        ptx_asm!("", inout("+r") tid_p1);
        let cx = Ctx {
            bx: 0,
            tid: tid_p1 as usize,
            dt: dt_u,
            wt: 1,
            args: args_u,
            aux: 0,
        };
        let l_u = meta_u & 0x3F;
        let kvh_u = (meta_u >> 6) & 1;
        let live_rows_u = (meta_u >> 7) & 0xF;
        let chunks_u = (meta_u >> 11) & 0x7F;
        let hr = v_half_u % 24;
        let c_u = v_half_u / 24;
        let h_loc_u = hr >> 1;
        let r_blk_u = hr & 1;
        let r0 = r_blk_u << 2;
        let h = kvh_u * 12 + h_loc_u;
        let begin = c_u * per_u;
        let chunk_hi = begin + per_u;
        let last_r_in_blk = if r0 + 4 < live_rows_u {
            r0 + 4
        } else {
            live_rows_u
        };
        let end_max_raw = prefix_u + last_r_in_blk;
        let end_max = if chunk_hi < end_max_raw {
            chunk_hi
        } else {
            end_max_raw
        };
        let write_kv = h_loc_u == 0 && r_blk_u == 0 && c_u == chunks_u - 1;
        let need_kv = (begin < end_max && end_max > prefix_u) || write_kv;
        let warp_id = tid_p1 >> 5;
        let lane_u = tid_p1 & 31;

        if warp_id < 4 {
            let r = r0 + warp_id;
            if r < live_rows_u {
                let qidx = ((l_u + 1) / 4 - 1) as usize;
                let qn_tab = arg_u64(args_u, S7C_P_QNTAB) as *const u64;
                let qn = *qn_tab.add(qidx) as *const f32;
                let qf_row = (arg_u64(args_u, S7C_P_QF) + (r as u64) * 49152) as *const f32;
                let posbank = arg_u64(args_u, S7C_P_POSBANK) as *const i32;
                let pos_r = super::fused_st_qsa_prep::tree2_rope_pos(args_u, posbank, r);
                super::fused_st_qsa_prep::q_prep_to_qsm_warp(
                    qf_row.add((h as usize) * 512),
                    qn,
                    cx.sh_f32((warp_id as usize) * 256),
                    pos_r,
                    lane_u,
                );
            }
        } else if need_kv {
            let n_kv_pack = if write_kv {
                live_rows_u
            } else {
                let need = end_max - prefix_u;
                if need < live_rows_u {
                    need
                } else {
                    live_rows_u
                }
            };
            s7c_verify_pack_kv_new_sh(
                &cx,
                dt_u,
                args_u,
                l_u,
                kvh_u,
                warp_id - 4,
                lane_u,
                n_kv_pack,
                write_kv,
                u32::MAX,
            );
        }
    }
    thread::sync_threads();
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") tid_u,
        inout("+r") v_half_u,
        inout("+r") prefix_u,
        inout("+r") per_u,
        inout("+r") meta_u,
        clobber("memory"),
    );

    // ---- Phase 2A: rows `r0 + 0`, `r0 + 1` (`20` live acc GPRs) ------------
    s7c_verify_sweep_pair2::<0>(dt_u, args_u, tid_u, v_half_u, prefix_u, per_u, meta_u);

    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") tid_u,
        inout("+r") v_half_u,
        inout("+r") prefix_u,
        inout("+r") per_u,
        inout("+r") meta_u,
        clobber("memory"),
    );

    // ---- Phase 2B: rows `r0 + 2`, `r0 + 3` (skipped when `r0 + 2 >= live_rows_u`)
    {
        let r_blk_u = (v_half_u % 24) & 1;
        let live_rows_u = (meta_u >> 7) & 0xF;
        if (r_blk_u << 2) + 2 < live_rows_u {
            s7c_verify_sweep_pair2::<2>(dt_u, args_u, tid_u, v_half_u, prefix_u, per_u, meta_u);
        }
    }

    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") tid_u,
        inout("+r") v_half_u,
        inout("+r") meta_u,
        clobber("memory"),
    );

    // ---- Phase 3: Inline finalize (`chunks == 1`) or Last-chunk-wins merge (`chunks > 1`)
    let cx = Ctx {
        bx: 0,
        tid: tid_u as usize,
        dt: dt_u,
        wt: 1,
        args: args_u,
        aux: 0,
    };
    let kvh_u = (meta_u >> 6) & 1;
    let live_rows_u = (meta_u >> 7) & 0xF;
    let chunks_u = (meta_u >> 11) & 0x7F;
    let hr = v_half_u % 24;
    let h_loc_u = hr >> 1;
    let r_blk_u = hr & 1;
    let h_u = kvh_u * 12 + h_loc_u;
    let r0_u = r_blk_u << 2;
    if chunks_u == 1 {
        super::fused_st_attn_merge::finalize_quad4_verify(
            &cx,
            args_u,
            tid_u,
            h_u,
            r0_u,
            live_rows_u,
        );
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        if tid_u == 0 {
            s7_red_release_gpu_add_u32(s7c_ver_half_ctr_ptr(dt_u, kvh_u), 4);
        }
    } else {
        let flag_ptr = cx.sh_f32(S7C_SH_VFLAG) as *mut u32;
        if tid_u == 0 {
            let qsa_ctr = arg_u64(args_u, S7C_PQ_CTR) as *mut u32;
            let bucket = (16 + (h_u as usize) * 2 + (r_blk_u as usize)) * 16 + 1;
            let ctr_ptr = qsa_ctr.add(bucket);
            let old: u32;
            ptx_asm!(
                "atom.release.gpu.global.add.u32 %0, [%1], 1;",
                out("=r") old,
                in("l") ctr_ptr,
                clobber("memory"),
            );
            let is_last = if old == chunks_u - 1 { 1u32 } else { 0u32 };
            if is_last != 0 {
                ptx_asm!(
                    "fence.acquire.gpu; st.global.u32 [%0], 0;",
                    in("l") ctr_ptr,
                    clobber("memory"),
                );
            }
            *flag_ptr = is_last;
        }
        thread::sync_threads();
        if *flag_ptr != 0 {
            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            super::fused_st_attn_merge::merge_quad4_verify(
                &cx,
                dt_u,
                args_u,
                tid_u,
                h_u,
                r0_u,
                live_rows_u,
                chunks_u,
            );
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            if tid_u == 0 {
                s7_red_release_gpu_add_u32(s7c_ver_half_ctr_ptr(dt_u, kvh_u), 4);
            }
        }
        thread::sync_threads();
    }
}

/// Stage-7C `S7C-F4` rare boundary-step (`!uniform_chunks`) 1-row x 1-head verify chunk body:
/// uses fixed `S7C_BOUNDARY_STRIDE = 125` partial stride and disjoint per-`(r, h)` counter
/// buckets `16 + r * 24 + h` (`16..208 < 832`) so rows execute concurrently without cross-row
/// barriers (`0`-ULP exact vs Decode).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn s7c_verify_row1_boundary(
    cx_in: &Ctx,
    mut dt_u: u64,
    mut args_u: u64,
    mut tid_u: u32,
    mut l_u: u32,
    mut kvh_u: u32,
    mut h_loc_u: u32,
    mut r_u: u32,
    mut c_u: u32,
    mut chunks_u: u32,
    mut prefix_u: u32,
) {
    // ---- Phase 1: Warp 0 Q prep + Warps 4..8 new-KV pack -------------------
    {
        let cx = Ctx {
            bx: cx_in.bx,
            tid: tid_u as usize,
            dt: dt_u,
            wt: 1,
            args: args_u,
            aux: 0,
        };
        let h = kvh_u * 12 + h_loc_u;
        let n_pos_r = prefix_u + r_u + 1;
        let per = (n_pos_r + chunks_u - 1) / chunks_u;
        let begin = c_u * per;
        let end = if begin + per < n_pos_r {
            begin + per
        } else {
            n_pos_r
        };
        let write_kv = h_loc_u == 0 && c_u == chunks_u - 1;
        let need_kv = (begin < end && end > prefix_u) || write_kv;
        let mut tid_p1 = tid_u;
        ptx_asm!("", inout("+r") tid_p1);
        let warp_id = tid_p1 >> 5;
        let lane_u = tid_p1 & 31;

        if warp_id == 0 {
            let qidx = ((l_u + 1) / 4 - 1) as usize;
            let qn_tab = arg_u64(args_u, S7C_P_QNTAB) as *const u64;
            let qn = *qn_tab.add(qidx) as *const f32;
            let qf_row = (arg_u64(args_u, S7C_P_QF) + (r_u as u64) * 49152) as *const f32;
            let posbank = arg_u64(args_u, S7C_P_POSBANK) as *const i32;
            let pos_r = super::fused_st_qsa_prep::tree2_rope_pos(args_u, posbank, r_u);
            super::fused_st_qsa_prep::q_prep_to_qsm_warp(
                qf_row.add((h as usize) * 512),
                qn,
                cx.sh_f32(0),
                pos_r,
                lane_u,
            );
        } else if warp_id >= 4 && need_kv {
            let n_kv_pack = r_u + 1;
            s7c_verify_pack_kv_new_sh(
                &cx,
                dt_u,
                args_u,
                l_u,
                kvh_u,
                warp_id - 4,
                lane_u,
                n_kv_pack,
                false,
                if write_kv { r_u } else { u32::MAX },
            );
        }
    }
    thread::sync_threads();
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") kvh_u,
        inout("+r") h_loc_u,
        inout("+r") r_u,
        inout("+r") c_u,
        inout("+r") chunks_u,
        inout("+r") prefix_u,
        clobber("memory"),
    );

    // ---- Phase 2: Single-row K8V4 D=2 L2::evict_normal sweep + reduction ---
    {
        let cx = Ctx {
            bx: 0,
            tid: tid_u as usize,
            dt: dt_u,
            wt: 1,
            args: args_u,
            aux: 0,
        };
        let dtb = dt_u as *const u64;
        let h = (kvh_u * 12 + h_loc_u) as usize;
        let qidx = ((l_u + 1) / 4 - 1) as usize;
        let maxp = arg_u64(args_u, PP_MAXP) as usize;
        let pagetbl = arg_u64(args_u, PP_PAGETBL) as *const u32;
        let (pagetbl_si, layer_cbase) = if pagetbl.is_null() {
            let si_cbase = arg_u64(args_u, PP_SICBASE) as usize;
            (core::ptr::null(), qidx * maxp + si_cbase)
        } else {
            let si = arg_u64(args_u, PP_SI) as usize;
            let max_pages = arg_u64(args_u, PP_MAX_PAGES) as usize;
            (pagetbl.add(si * max_pages), qidx * maxp)
        };
        let n_pos_r = prefix_u + r_u + 1;
        let per = (n_pos_r + chunks_u - 1) / chunks_u;
        let begin = c_u * per;
        let end = if begin + per < n_pos_r {
            begin + per
        } else {
            n_pos_r
        };
        let old_end = if end < prefix_u { end } else { prefix_u };
        let same_page =
            !pagetbl_si.is_null() && begin < old_end && ((begin >> 9) == ((old_end - 1) >> 9));
        let page_cbase = if same_page {
            let pp = *pagetbl_si.add((begin >> 9) as usize);
            if pp == u32::MAX {
                ptx_asm!("trap;");
            }
            layer_cbase + (pp as usize) * 512
        } else {
            layer_cbase
        };
        let kc = (mg_ptr(dtb, super::qsa_kv::MG_D_KCODE as usize) as *const u8)
            .add(page_cbase * 512 + (kvh_u as usize) * 256);
        let ks = (mg_ptr(dtb, super::qsa_kv::MG_D_KSCALE as usize) as *const u8)
            .add(page_cbase * 4 + (kvh_u as usize) * 2);
        let vc = (mg_ptr(dtb, super::qsa_kv::MG_D_VCODE as usize) as *const u8)
            .add(page_cbase * 256 + (kvh_u as usize) * 128);
        let vs = (mg_ptr(dtb, super::qsa_kv::MG_D_VSCALE as usize) as *const u8)
            .add(page_cbase * 32 + (kvh_u as usize) * 16);

        let tid = tid_u as usize;
        let lane = (tid_u & 31) as usize;
        let warp_id = tid_u >> 5;
        let d0 = lane * 8;
        let kg = lane >> 4;
        let vg = lane >> 1;

        let mut m0 = -1e30f32;
        let mut l0 = 0.0f32;
        let (mut a0_0, mut a0_1, mut a0_2, mut a0_3, mut a0_4, mut a0_5, mut a0_6, mut a0_7) = (
            0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32,
        );

        let row_tm = super::fused_st_qsa_prep::tree2_row_mask(args_u, r_u);
        let mut p = begin + warp_id;
        if p < end {
            let qsm = cx.sh_f32(0);
            let sh_u32 = qsm as *const u32;
            let q0 = *qsm.add(lane);
            let q1 = *qsm.add(32 + (lane ^ 4));
            let q2 = *qsm.add(64 + (lane ^ 8));
            let q3 = *qsm.add(96 + (lane ^ 12));
            let q4 = *qsm.add(128 + (lane ^ 16));
            let q5 = *qsm.add(160 + (lane ^ 20));
            let q6 = *qsm.add(192 + (lane ^ 24));
            let q7 = *qsm.add(224 + (lane ^ 28));

            let l2_pol = attn_l2_policy_evict_normal();
            let mut kw: u64;
            let mut vp: u32;
            let mut vs_r: u32;
            let mut ks_r: u32;
            if p >= prefix_u {
                let kv_off = S7C_SH_KV_BASE + ((p - prefix_u) as usize) * 128;
                let k0w = *sh_u32.add(kv_off + lane * 2);
                let k1w = *sh_u32.add(kv_off + lane * 2 + 1);
                kw = (k0w as u64) | ((k1w as u64) << 32);
                vp = *sh_u32.add(kv_off + 64 + lane);
                vs_r = *sh_u32.add(kv_off + 96 + vg);
                ks_r = *sh_u32.add(kv_off + 112 + kg);
            } else {
                let dp0 = if same_page {
                    (p & 511) as usize
                } else {
                    kv_phys_slot(p as usize, pagetbl_si)
                };
                kw = attn_ld_l2norm_u64(kc.add(dp0 * 512 + d0), l2_pol);
                vp = attn_ld_l2norm_u32(vc.add(dp0 * 256 + lane * 4), l2_pol);
                vs_r = attn_ld_l2norm_u8(vs.add(dp0 * 32 + vg), l2_pol);
                ks_r = attn_ld_l2norm_u8(ks.add(dp0 * 4 + kg), l2_pol);
            }

            while p < end {
                let p_next = p + 8;
                let mut nkw = 0u64;
                let mut nvp = 0u32;
                let mut nvs = 0u32;
                let mut nks = 0u32;
                if p_next < end {
                    if p_next >= prefix_u {
                        let kv_off = S7C_SH_KV_BASE + ((p_next - prefix_u) as usize) * 128;
                        let nk0w = *sh_u32.add(kv_off + lane * 2);
                        let nk1w = *sh_u32.add(kv_off + lane * 2 + 1);
                        nkw = (nk0w as u64) | ((nk1w as u64) << 32);
                        nvp = *sh_u32.add(kv_off + 64 + lane);
                        nvs = *sh_u32.add(kv_off + 96 + vg);
                        nks = *sh_u32.add(kv_off + 112 + kg);
                    } else {
                        let dpn = if same_page {
                            (p_next & 511) as usize
                        } else {
                            kv_phys_slot(p_next as usize, pagetbl_si)
                        };
                        nkw = attn_ld_l2norm_u64(kc.add(dpn * 512 + d0), l2_pol);
                        nvp = attn_ld_l2norm_u32(vc.add(dpn * 256 + lane * 4), l2_pol);
                        nvs = attn_ld_l2norm_u8(vs.add(dpn * 32 + vg), l2_pol);
                        nks = attn_ld_l2norm_u8(ks.add(dpn * 4 + kg), l2_pol);
                    }
                }

                let act = row_tm == 0
                    || p < prefix_u
                    || ((p - prefix_u) < 8 && (((row_tm >> (p - prefix_u)) & 1) != 0));
                if act {
                    let (k0, k1, k2, k3) = cvt_e4m3x4_f32x4_hw(kw as u32);
                    let (k4, k5, k6, k7) = cvt_e4m3x4_f32x4_hw((kw >> 32) as u32);
                    let kf = e8m0_to_f32(ks_r as u8);
                    let mut dot0 = ((q0 * k0 + q1 * k1)
                        + (q2 * k2 + q3 * k3)
                        + ((q4 * k4 + q5 * k5) + (q6 * k6 + q7 * k7)))
                        * kf;
                    let mut off = 16u32;
                    while off > 0 {
                        dot0 += warp::shuffle_xor_f32(dot0, off);
                        off >>= 1;
                    }
                    let sc0 = dot0 * 0.0625;
                    let mn0 = if sc0 > m0 { sc0 } else { m0 };
                    let c0 = (m0 - mn0).exp();
                    let w0 = (sc0 - mn0).exp();
                    m0 = mn0;
                    l0 = l0 * c0 + w0;

                    let vsc = cvt_e4m3_f32_hw(vs_r as u8);
                    let (e0, e1) = cvt_e2m1x2_f32_s01(vp);
                    a0_0 = a0_0 * c0 + w0 * (vsc * e0);
                    a0_1 = a0_1 * c0 + w0 * (vsc * e1);
                    let (e2, e3) = cvt_e2m1x2_f32_s01(vp >> 8);
                    a0_2 = a0_2 * c0 + w0 * (vsc * e2);
                    a0_3 = a0_3 * c0 + w0 * (vsc * e3);
                    let (e4, e5) = cvt_e2m1x2_f32_s01(vp >> 16);
                    a0_4 = a0_4 * c0 + w0 * (vsc * e4);
                    a0_5 = a0_5 * c0 + w0 * (vsc * e5);
                    let (e6, e7) = cvt_e2m1x2_f32_s01(vp >> 24);
                    a0_6 = a0_6 * c0 + w0 * (vsc * e6);
                    a0_7 = a0_7 * c0 + w0 * (vsc * e7);
                }

                kw = nkw;
                vp = nvp;
                vs_r = nvs;
                ks_r = nks;
                p = p_next;
            }
        }

        let red = cx.sh_f32(S7C_SH_RED_BASE);
        let (gm, gl, gacc) = part_reduce_8warp(
            red,
            tid,
            warp_id as usize,
            lane,
            m0,
            l0,
            a0_0,
            a0_1,
            a0_2,
            a0_3,
            a0_4,
            a0_5,
            a0_6,
            a0_7,
        );
        if chunks_u == 1 {
            *cx.sh_f32(0).add(tid) = if gl > 0.0f32 {
                (0.0f32 + gacc) / gl
            } else {
                0.0f32
            };
        } else {
            let idx =
                ((r_u as usize) * 24 + h) * (S7C_BOUNDARY_STRIDE as usize) + (c_u as usize);
            let part = mg_ptr(dtb, MG_D_ATTN_PART as usize) as *mut f32;
            *part.add(idx * 256 + tid) = gacc;
            if tid == 0 {
                let partm = mg_ptr(dtb, MG_D_ATTN_PARTM as usize) as *mut f32;
                let partl = mg_ptr(dtb, MG_D_ATTN_PARTL as usize) as *mut f32;
                *partm.add(idx) = gm;
                *partl.add(idx) = gl;
            }
        }
        thread::sync_threads();
    }

    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") tid_u,
        inout("+r") kvh_u,
        inout("+r") h_loc_u,
        inout("+r") r_u,
        inout("+r") chunks_u,
        clobber("memory"),
    );

    let cx = Ctx {
        bx: 0,
        tid: tid_u as usize,
        dt: dt_u,
        wt: 1,
        args: args_u,
        aux: 0,
    };
    let h_u = kvh_u * 12 + h_loc_u;
    if chunks_u == 1 {
        super::fused_st_attn_merge::finalize_row1_verify(&cx, args_u, tid_u, h_u, r_u);
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        if tid_u == 0 {
            s7_red_release_gpu_add_u32(s7c_ver_half_ctr_ptr(dt_u, kvh_u), 1);
        }
    } else {
        let flag_ptr = cx.sh_f32(S7C_SH_VFLAG) as *mut u32;
        if tid_u == 0 {
            let qsa_ctr = arg_u64(args_u, S7C_PQ_CTR) as *mut u32;
            let bucket = (16 + (r_u as usize) * 24 + (h_u as usize)) * 16 + 1;
            let ctr_ptr = qsa_ctr.add(bucket);
            let old: u32;
            ptx_asm!(
                "atom.release.gpu.global.add.u32 %0, [%1], 1;",
                out("=r") old,
                in("l") ctr_ptr,
                clobber("memory"),
            );
            let is_last = if old == chunks_u - 1 { 1u32 } else { 0u32 };
            if is_last != 0 {
                ptx_asm!(
                    "fence.acquire.gpu; st.global.u32 [%0], 0;",
                    in("l") ctr_ptr,
                    clobber("memory"),
                );
            }
            *flag_ptr = is_last;
        }
        thread::sync_threads();
        if *flag_ptr != 0 {
            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            super::fused_st_attn_merge::merge_row1_verify(
                &cx,
                dt_u,
                args_u,
                tid_u,
                h_u,
                r_u,
                chunks_u,
                S7C_BOUNDARY_STRIDE,
            );
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            if tid_u == 0 {
                s7_red_release_gpu_add_u32(s7c_ver_half_ctr_ptr(dt_u, kvh_u), 1);
            }
        }
        thread::sync_threads();
    }
}

// Byte offsets inside `SH_VER_META` (`S7E_GQA_SH_VER_META * 4 = 19,968 B`, `88 B <= 128 B`):
const S7E_VM_KC: u32 = (S7E_GQA_SH_VER_META * 4) as u32;
const S7E_VM_KS: u32 = S7E_VM_KC + 8;
const S7E_VM_VC: u32 = S7E_VM_KC + 16;
const S7E_VM_VS: u32 = S7E_VM_KC + 24;
const S7E_VM_PTBL: u32 = S7E_VM_KC + 32;
const S7E_VM_QBASE: u32 = S7E_VM_KC + 40;
const S7E_VM_DT: u32 = S7E_VM_KC + 48;
const S7E_VM_ARGS: u32 = S7E_VM_KC + 56;
const S7E_VM_META: u32 = S7E_VM_KC + 72;
const S7E_VM_PREFIX: u32 = S7E_VM_KC + 76;
const S7E_VM_R0LIVE: u32 = S7E_VM_KC + 80;
const S7E_VM_ENDMAX: u32 = S7E_VM_KC + 84;
// Extended sparse-verify metadata (fits inside existing 128 B `S7E_GQA_SH_VER_META`: 112 <= 128 B):
const S7E_VM_BLKIDS: u32 = S7E_VM_KC + 88;    // u64: *const i32 selected block IDs
const S7E_VM_SELTOKS: u32 = S7E_VM_KC + 96;   // u32: k_cnt * 4
const S7E_VM_TAILSTART: u32 = S7E_VM_KC + 100;// u32: n_blocks * 4
const S7E_VM_RAW_NPOS: u32 = S7E_VM_KC + 104; // u32: prefix + last_r_in_blk (hard causal clamp)
const S7E_VM_NCHUNKS_C: u32 = S7E_VM_KC + 108;// u32: (n_chunks_dyn & 0xFF) | ((c_u & 0xFF) << 8)
const S7E_VM_TREEMASK_PAIR: u32 = S7E_VM_KC + 112; // u32: 0 = linear, else 0x8000_0000 | m0 | (m1 << 8)
const _: () = assert!(S7E_VM_TREEMASK_PAIR + 4 <= S7E_VM_KC + 128);

/// 8-warp cooperative non-blocking `cp.async.cg` + batched non-blocking `ld_global_cs_u16`
/// sparse K8V4 tile staging helper for `s7e_sparse_ver_hb12_body` (`S7E_GQA_STEP <= 24` ->
/// `<= 3` iterations/warp unrolled so all 3 `ks` loads and all 3 `kc/vc/vs` `cp.async` groups
/// fly concurrently before `cp_commit()`).
#[inline(always)]
unsafe fn s7e_gqa_ver_stage_sparse_8w_issue(
    mut sh_s: u32,
    tile_off: u32,
    v_tile: u32,
    tp: u32,
) {
    ptx_asm!("", inout("+r") sh_s, clobber("memory"));
    let (lane_u, warp_u) = s7e_fresh_lane_warp();
    let warp_id = warp_u as usize;
    let lane = lane_u as usize;
    let pagetbl_si = s7e_ld_shared_u64_ro(sh_s + S7E_VM_PTBL) as *const u32;
    let block_ids = s7e_ld_shared_u64_ro(sh_s + S7E_VM_BLKIDS) as *const i32;
    let sel_toks = s7e_ld_shared_u32_ro(sh_s + S7E_VM_SELTOKS);
    let tail_start = s7e_ld_shared_u32_ro(sh_s + S7E_VM_TAILSTART);
    let raw_npos = s7e_ld_shared_u32_ro(sh_s + S7E_VM_RAW_NPOS);
    let kc = s7e_ld_shared_u64_ro(sh_s + S7E_VM_KC) as *const u8;
    let vc = s7e_ld_shared_u64_ro(sh_s + S7E_VM_VC) as *const u8;
    let vs = s7e_ld_shared_u64_ro(sh_s + S7E_VM_VS) as *const u8;
    let ks = s7e_ld_shared_u64_ro(sh_s + S7E_VM_KS) as *const u8;
    let tile_s = sh_s + tile_off;
    let tp_u = tp as usize;

    let mut ks0 = 0u16;
    let mut ks1 = 0u16;
    let mut ks2 = 0u16;
    macro_rules! issue_sp_tok {
        ($it:literal, $ks_out:ident) => {{
            let pi = warp_id + ($it * 8);
            if pi < tp_u {
                let v_i = v_tile + (pi as u32);
                let p_i: u32 = if v_i < sel_toks {
                    let blk_i = *block_ids.add((v_i >> 2) as usize);
                    if blk_i < 0 || (blk_i as u32) >= (raw_npos >> 2) {
                        ptx_asm!("trap;");
                    }
                    ((blk_i as u32) << 2) | (v_i & 3)
                } else {
                    tail_start + (v_i - sel_toks)
                };
                if p_i >= raw_npos {
                    ptx_asm!("trap;");
                }
                let d = kv_phys_slot(p_i as usize, pagetbl_si);
                let dst_s = tile_s + (pi * PRE_TILE_BYTES) as u32;
                if lane < 16 {
                    s7e_cp_async16_s(dst_s + (lane * 16) as u32, kc.add(d * 512 + lane * 16));
                } else if lane < 24 {
                    let vl = lane - 16;
                    s7e_cp_async16_s(
                        dst_s + (256 + vl * 16) as u32,
                        vc.add(d * 256 + vl * 16),
                    );
                } else if lane == 24 {
                    s7e_cp_async16_s(dst_s + 384, vs.add(d * 32));
                } else if lane == 25 {
                    $ks_out = ld_global_cs_u16(ks.add(d * 4));
                }
            }
        }};
    }
    issue_sp_tok!(0, ks0);
    issue_sp_tok!(1, ks1);
    issue_sp_tok!(2, ks2);
    cp_commit();
    if lane == 25 {
        if warp_id < tp_u {
            s7e_st_shared_u16(tile_s + (warp_id * PRE_TILE_BYTES + 400) as u32, ks0);
        }
        if warp_id + 8 < tp_u {
            s7e_st_shared_u16(tile_s + ((warp_id + 8) * PRE_TILE_BYTES + 400) as u32, ks1);
        }
        if warp_id + 16 < tp_u {
            s7e_st_shared_u16(tile_s + ((warp_id + 16) * PRE_TILE_BYTES + 400) as u32, ks2);
        }
    }
}

/// 8-warp cooperative non-trapping Top-512 K8V4 L2 cache-line prefetcher (5 lanes/warp cover
/// all 5 cache lines per token: `kc+0`, `kc+128`, `vc+0`, `vs+0`, `ks+0`; 1 base ptr/lane),
/// skipping sentinel (`< 0`) / out-of-range / causal-future blocks before `pagetbl_si` or `L2`.
#[inline(always)]
unsafe fn s7e_gqa_ver_prefetch_sparse_8w(mut sh_s: u32, v_pf: u32, tp_pf: u32) {
    ptx_asm!("", inout("+r") sh_s, clobber("memory"));
    let (lane_u, warp_u) = s7e_fresh_lane_warp();
    if lane_u == 0 || lane_u == 8 || lane_u == 16 || lane_u == 24 || lane_u == 25 {
        let warp_id = warp_u as usize;
        let pagetbl_si = s7e_ld_shared_u64_ro(sh_s + S7E_VM_PTBL) as *const u32;
        let block_ids = s7e_ld_shared_u64_ro(sh_s + S7E_VM_BLKIDS) as *const i32;
        let sel_toks = s7e_ld_shared_u32_ro(sh_s + S7E_VM_SELTOKS);
        let tail_start = s7e_ld_shared_u32_ro(sh_s + S7E_VM_TAILSTART);
        let raw_npos = s7e_ld_shared_u32_ro(sh_s + S7E_VM_RAW_NPOS);
        let base_p = if lane_u <= 8 {
            s7e_ld_shared_u64_ro(sh_s + S7E_VM_KC) as *const u8
        } else if lane_u == 16 {
            s7e_ld_shared_u64_ro(sh_s + S7E_VM_VC) as *const u8
        } else if lane_u == 24 {
            s7e_ld_shared_u64_ro(sh_s + S7E_VM_VS) as *const u8
        } else {
            s7e_ld_shared_u64_ro(sh_s + S7E_VM_KS) as *const u8
        };
        let tp_u = tp_pf as usize;
        let mut pi = warp_id;
        while pi < tp_u {
            let v_i = v_pf + (pi as u32);
            let p_i: u32 = if v_i < sel_toks {
                let blk_i = *block_ids.add((v_i >> 2) as usize);
                if blk_i < 0 || (blk_i as u32) >= (raw_npos >> 2) {
                    raw_npos
                } else {
                    ((blk_i as u32) << 2) | (v_i & 3)
                }
            } else {
                tail_start + (v_i - sel_toks)
            };
            if p_i < raw_npos {
                let p_us = p_i as usize;
                let d_opt = if pagetbl_si.is_null() {
                    p_us
                } else {
                    let pp = *pagetbl_si.add(p_us >> 9);
                    if pp == u32::MAX {
                        usize::MAX
                    } else {
                        (pp as usize) * 512 + (p_us & 511)
                    }
                };
                if d_opt != usize::MAX {
                    let p_addr = if lane_u == 0 {
                        base_p.add(d_opt * 512)
                    } else if lane_u == 8 {
                        base_p.add(d_opt * 512 + 128)
                    } else if lane_u == 16 {
                        base_p.add(d_opt * 256)
                    } else if lane_u == 24 {
                        base_p.add(d_opt * 32)
                    } else {
                        base_p.add(d_opt * 4)
                    };
                    ptx_asm!("prefetch.global.L2 [%0];", in("l") p_addr);
                }
            }
            pi += 8;
        }
    }
}

/// 8-warp cooperative non-trapping dense single-page K8V4 L2 cache-line prefetcher for
/// `s7e_gqa_ver_uniform_body` (zero live GPRs across `s7e_gqa_ver_sweep_pair3`).
#[inline(always)]
unsafe fn s7e_gqa_ver_prefetch_8w(mut sh_s: u32, p_pf: u32, tp_pf: u32) {
    ptx_asm!("", inout("+r") sh_s, clobber("memory"));
    let (lane_u, warp_u) = s7e_fresh_lane_warp();
    if lane_u == 0 || lane_u == 8 || lane_u == 16 || lane_u == 24 || lane_u == 25 {
        let pagetbl_si = s7e_ld_shared_u64_ro(sh_s + S7E_VM_PTBL) as *const u32;
        let lp = (p_pf >> 9) as usize;
        let phys_base_opt: usize = if pagetbl_si.is_null() {
            lp << 9
        } else {
            let pp = *pagetbl_si.add(lp);
            if pp == u32::MAX {
                usize::MAX
            } else {
                (pp as usize) * 512
            }
        };
        if phys_base_opt != usize::MAX {
            let d0 = phys_base_opt + ((p_pf & 511) as usize);
            let base_p = if lane_u <= 8 {
                s7e_ld_shared_u64_ro(sh_s + S7E_VM_KC) as *const u8
            } else if lane_u == 16 {
                s7e_ld_shared_u64_ro(sh_s + S7E_VM_VC) as *const u8
            } else if lane_u == 24 {
                s7e_ld_shared_u64_ro(sh_s + S7E_VM_VS) as *const u8
            } else {
                s7e_ld_shared_u64_ro(sh_s + S7E_VM_KS) as *const u8
            };
            let tp_u = tp_pf as usize;
            let mut pi = warp_u as usize;
            while pi < tp_u {
                let d = d0 + pi;
                let p_addr = if lane_u == 0 {
                    base_p.add(d * 512)
                } else if lane_u == 8 {
                    base_p.add(d * 512 + 128)
                } else if lane_u == 16 {
                    base_p.add(d * 256)
                } else if lane_u == 24 {
                    base_p.add(d * 32)
                } else {
                    base_p.add(d * 4)
                };
                ptx_asm!("prefetch.global.L2 [%0];", in("l") p_addr);
                pi += 8;
            }
        }
    }
}

/// 8-warp cooperative non-blocking `cp.async.cg` + `ld_global_cs_u16` tile staging helper
/// for Stage-7E Verify Uniform GQA `HB = 12`: uses 32-bit shared addressing (`sh_s`) and
/// no-clobber `_ro` `ld.shared.u64` reads behind one opaque `sh_s` `clobber("memory")` fence
/// so LLVM never hoists `kc/ks/vc/vs/pagetbl_si` across `s7e_gqa_ver_sweep_pair3` while
/// allowing back-to-back `cp.async.cg` issue before `cp_commit()`.
#[inline(always)]
unsafe fn s7e_gqa_ver_stage_8w_issue(
    mut sh_s: u32,
    tile_off: u32,
    p_tile: u32,
    tp: u32,
) {
    ptx_asm!("", inout("+r") sh_s, clobber("memory"));
    let (lane_u, warp_u) = s7e_fresh_lane_warp();
    let warp_id = warp_u as usize;
    let lane = lane_u as usize;
    let pagetbl_si = s7e_ld_shared_u64_ro(sh_s + S7E_VM_PTBL) as *const u32;
    let lp = (p_tile >> 9) as usize;
    let phys_base: usize = if pagetbl_si.is_null() {
        lp << 9
    } else {
        let pp = *pagetbl_si.add(lp);
        if pp == u32::MAX {
            ptx_asm!("trap;");
        }
        (pp as usize) * 512
    };
    let d0 = phys_base + ((p_tile & 511) as usize);
    let tile_s = sh_s + tile_off;
    let tp_u = tp as usize;

    {
        let kc = s7e_ld_shared_u64_ro(sh_s + S7E_VM_KC) as *const u8;
        let vc = s7e_ld_shared_u64_ro(sh_s + S7E_VM_VC) as *const u8;
        let mut pi = warp_id;
        while pi < tp_u {
            let d = d0 + pi;
            let dst_s = tile_s + (pi * PRE_TILE_BYTES) as u32;
            if lane < 16 {
                s7e_cp_async16_s(dst_s + (lane * 16) as u32, kc.add(d * 512 + lane * 16));
            } else if lane < 24 {
                let vl = lane - 16;
                s7e_cp_async16_s(
                    dst_s + (256 + vl * 16) as u32,
                    vc.add(d * 256 + vl * 16),
                );
            }
            pi += 8;
        }
    }
    if warp_id == 0 && lane < tp_u {
        let vs = s7e_ld_shared_u64_ro(sh_s + S7E_VM_VS) as *const u8;
        s7e_cp_async16_s(
            tile_s + (lane * PRE_TILE_BYTES + 384) as u32,
            vs.add((d0 + lane) * 32),
        );
    }
    cp_commit();
    if warp_id == 1 && lane < tp_u {
        let ks = s7e_ld_shared_u64_ro(sh_s + S7E_VM_KS) as *const u8;
        s7e_st_shared_u16(
            tile_s + (lane * PRE_TILE_BYTES + 400) as u32,
            ld_global_cs_u16(ks.add((d0 + lane) * 4)),
        );
    }
}

/// 8-warp cooperative 3-pair (`24` pairs/CTA = `2` rows x `12` Q-heads) Verify GQA consumer
/// sweep over one `tp <= 24` SMEM tile (`4 r_blk x 47 chunks = 188 CTAs/kvh`):
/// - All `3` Q vectors (`24` GPRs), `3` `a` accs (`24` GPRs), and `3` `(m, l)` pairs (`6` GPRs)
///   stay permanently resident in registers (`54` persistent GPRs -> `74` free GPRs, `0/0/0 B` spill).
/// - Inside `while i < tp_cur`: `0` global `LDG`s, `0` `clobber("memory")`, `0` `SH_VER_ML` SMEM
///   traffic, `0` divergent `if lane == 0` `BSSY/BSYNC`, `1x` K8 unpack (`k0..k7, kf`) and `1x` V4
///   unpack (`vp, vsc -> v0..v7`) shared across all `3` pairs, exact `0`-ULP FP32 parity with
///   `s7e_gqa_hb12_sweep_h2`.
/// - `FULL_ACTIVE == true` (`99.9%+` of 40K tiles: `r0 + 2 <= live_rows && p_cur + tp_cur <= prefix + r0 + 1`)
///   compiles completely branchless inside `while i < tp_cur`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn s7e_gqa_ver_sweep_pair3<const FULL_ACTIVE: bool>(
    sh_s: u32,
    tile_off: u32,
    tp_cur: u32,
    p_cur: u32,
    q0_0: f32,
    q0_1: f32,
    q0_2: f32,
    q0_3: f32,
    q0_4: f32,
    q0_5: f32,
    q0_6: f32,
    q0_7: f32,
    q1_0: f32,
    q1_1: f32,
    q1_2: f32,
    q1_3: f32,
    q1_4: f32,
    q1_5: f32,
    q1_6: f32,
    q1_7: f32,
    q2_0: f32,
    q2_1: f32,
    q2_2: f32,
    q2_3: f32,
    q2_4: f32,
    q2_5: f32,
    q2_6: f32,
    q2_7: f32,
    m0: &mut f32,
    l0: &mut f32,
    a0_0: &mut f32,
    a0_1: &mut f32,
    a0_2: &mut f32,
    a0_3: &mut f32,
    a0_4: &mut f32,
    a0_5: &mut f32,
    a0_6: &mut f32,
    a0_7: &mut f32,
    m1: &mut f32,
    l1: &mut f32,
    a1_0: &mut f32,
    a1_1: &mut f32,
    a1_2: &mut f32,
    a1_3: &mut f32,
    a1_4: &mut f32,
    a1_5: &mut f32,
    a1_6: &mut f32,
    a1_7: &mut f32,
    m2: &mut f32,
    l2: &mut f32,
    a2_0: &mut f32,
    a2_1: &mut f32,
    a2_2: &mut f32,
    a2_3: &mut f32,
    a2_4: &mut f32,
    a2_5: &mut f32,
    a2_6: &mut f32,
    a2_7: &mut f32,
) {
    let (lane, warp_id) = s7e_fresh_lane_warp();
    let odd = (warp_id & 1) != 0;
    let mut tile_s = sh_s + tile_off;
    let mut i = 0u32;
    while i < tp_cur {
        let rm_w = if FULL_ACTIVE {
            0x3u32
        } else {
            let prefix_u = s7e_ld_shared_u32_ro(sh_s + S7E_VM_PREFIX);
            let r0_live = s7e_ld_shared_u32_ro(sh_s + S7E_VM_R0LIVE);
            let tm_pair = s7e_ld_shared_u32_ro(sh_s + S7E_VM_TREEMASK_PAIR);
            let r0_u = r0_live & 0xF;
            let live_rows_u = r0_live >> 4;
            let p_i = p_cur + i;
            let (vis0, vis1) = if tm_pair == 0 || p_i < prefix_u {
                (true, true)
            } else {
                let s = p_i - prefix_u;
                (
                    s < 8 && (((tm_pair >> s) & 1) != 0),
                    s < 8 && (((tm_pair >> (8 + s)) & 1) != 0),
                )
            };
            let rm = ((r0_u < live_rows_u && p_i <= prefix_u + r0_u && vis0) as u32)
                | (((r0_u + 1 < live_rows_u && p_i <= prefix_u + r0_u + 1 && vis1) as u32) << 1);
            // Warp `w` owns `3` pairs `3w + {0, 1, 2}`:
            //   even warp (`j = 0, 1, 0`): bits `1, 2, 1`
            //   odd  warp (`j = 1, 0, 1`): swap bits 0<->1 -> bits `1, 2, 1`!
            if odd {
                ((rm >> 1) | (rm << 1)) & 0x3
            } else {
                rm
            }
        };

        if FULL_ACTIVE || rm_w != 0 {
            let (k0w, k1w) = s7e_ld_shared_v2_u32(tile_s + (lane << 3));
            let (k0, k1, k2, k3) = cvt_e4m3x4_f32x4_hw(k0w);
            let (k4, k5, k6, k7) = cvt_e4m3x4_f32x4_hw(k1w);
            let kf = e8m0_to_f32(s7e_ld_shared_u8(tile_s + 400 + (lane >> 4)));

            // `rm_w` is warp-uniform: skip dead-row dot FMAs + warp shuffles when `FULL_ACTIVE == false`
            // while killing `k0..k7, kf` BEFORE `exp()` / `(c0, w0, c1, w1, c2, w2)` (+0 peak GPRs, 0-ULP exact).
            let (dot0, dot2) = if FULL_ACTIVE || (rm_w & 1) != 0 {
                let mut d0 = (((q0_0 * k0 + q0_1 * k1) + (q0_2 * k2 + q0_3 * k3))
                    + ((q0_4 * k4 + q0_5 * k5) + (q0_6 * k6 + q0_7 * k7)))
                    * kf;
                let mut d2 = (((q2_0 * k0 + q2_1 * k1) + (q2_2 * k2 + q2_3 * k3))
                    + ((q2_4 * k4 + q2_5 * k5) + (q2_6 * k6 + q2_7 * k7)))
                    * kf;
                let mut off = 16u32;
                while off > 0 {
                    d0 += warp::shuffle_xor_f32(d0, off);
                    d2 += warp::shuffle_xor_f32(d2, off);
                    off >>= 1;
                }
                (d0, d2)
            } else {
                (0.0f32, 0.0f32)
            };
            let dot1 = if FULL_ACTIVE || (rm_w & 2) != 0 {
                let mut d1 = (((q1_0 * k0 + q1_1 * k1) + (q1_2 * k2 + q1_3 * k3))
                    + ((q1_4 * k4 + q1_5 * k5) + (q1_6 * k6 + q1_7 * k7)))
                    * kf;
                let mut off = 16u32;
                while off > 0 {
                    d1 += warp::shuffle_xor_f32(d1, off);
                    off >>= 1;
                }
                d1
            } else {
                0.0f32
            };

            let (c0, w0, c2, w2) = if FULL_ACTIVE || (rm_w & 1) != 0 {
                let sc0 = dot0 * 0.0625f32;
                let mn0 = if sc0 > *m0 { sc0 } else { *m0 };
                let cf0 = (*m0 - mn0).exp();
                let wf0 = (sc0 - mn0).exp();
                *m0 = mn0;
                *l0 = *l0 * cf0 + wf0;
                let sc2 = dot2 * 0.0625f32;
                let mn2 = if sc2 > *m2 { sc2 } else { *m2 };
                let cf2 = (*m2 - mn2).exp();
                let wf2 = (sc2 - mn2).exp();
                *m2 = mn2;
                *l2 = *l2 * cf2 + wf2;
                (cf0, wf0, cf2, wf2)
            } else {
                (1.0f32, 0.0f32, 1.0f32, 0.0f32)
            };
            let (c1, w1) = if FULL_ACTIVE || (rm_w & 2) != 0 {
                let sc1 = dot1 * 0.0625f32;
                let mn1 = if sc1 > *m1 { sc1 } else { *m1 };
                let cf1 = (*m1 - mn1).exp();
                let wf1 = (sc1 - mn1).exp();
                *m1 = mn1;
                *l1 = *l1 * cf1 + wf1;
                (cf1, wf1)
            } else {
                (1.0f32, 0.0f32)
            };

            let vp = s7e_ld_shared_u32_ro(tile_s + 256 + (lane << 2));
            let vsc = cvt_e4m3_f32_hw(s7e_ld_shared_u8(tile_s + 384 + (lane >> 1)));

            macro_rules! acc_v3 {
                ($sh:literal, $x0a:ident, $x0b:ident, $x1a:ident, $x1b:ident, $x2a:ident, $x2b:ident) => {{
                    let (ea, eb) = cvt_e2m1x2_f32_s01(vp >> $sh);
                    let va = vsc * ea;
                    let vb = vsc * eb;
                    if FULL_ACTIVE || (rm_w & 1) != 0 {
                        *$x0a = *$x0a * c0 + w0 * va;
                        *$x0b = *$x0b * c0 + w0 * vb;
                    }
                    if FULL_ACTIVE || (rm_w & 2) != 0 {
                        *$x1a = *$x1a * c1 + w1 * va;
                        *$x1b = *$x1b * c1 + w1 * vb;
                    }
                    if FULL_ACTIVE || (rm_w & 1) != 0 {
                        *$x2a = *$x2a * c2 + w2 * va;
                        *$x2b = *$x2b * c2 + w2 * vb;
                    }
                }};
            }

            acc_v3!(0, a0_0, a0_1, a1_0, a1_1, a2_0, a2_1);
            acc_v3!(8, a0_2, a0_3, a1_2, a1_3, a2_2, a2_3);
            acc_v3!(16, a0_4, a0_5, a1_4, a1_5, a2_4, a2_5);
            acc_v3!(24, a0_6, a0_7, a1_6, a1_7, a2_6, a2_7);
        }

        tile_s += PRE_TILE_BYTES as u32;
        i += 1;
    }
}

/// Stage-7E Wave-2 Long-Context Verify Uniform GQA `HB = 12` (`n_pos_0 >= 2048`):
/// - `188` CTAs/`kvh` = `376/376` CTAs (`100%` 1-wave SM120 fill): `c = lx >> 2` (`0..47`),
///   `r_blk = lx & 3` (`0..4`, `2` rows x `12` Q-heads = `24` pairs/CTA = `3` pairs/warp).
/// - Phase A (`lx < 13`): `12` CTAs prep all `live_rows x 12` Q vectors in-place into
///   `b.qfull[r][h*512 + 0..256]` (leaving `[256..512)` gate intact); CTA `12` persists new KV
///   rows `0..live_rows` to global paged/segmented `kc/ks/vc/vs` -> `C_PREP == 13`.
/// - Phase B (`188` CTAs): loads all `3` Q vectors ONCE into `24` GPRs, keeps `3` `a` accs (`24` GPRs)
///   and `3` `(m, l)` pairs (`6` GPRs) permanently resident (`54` persistent GPRs -> `0` global Q reloads,
///   `0/0/0 B` spill), runs cooperative 8-warp double-buffered `cp.async.cg` (`KV_tile[2][24][416 B]`)
///   and writes coalesced partials with stride `S7E_GQA_CHUNKS = 47` -> `C_SWEEP == 188`.
/// - Phase C (`lx < 24`): parallel 24-CTA `merge_quad4_verify(..., 47)` + padded-row zeroing ->
///   self-resets all 4 `d_qsa_ctr` buckets and signals `half_ctr += 96`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn s7e_gqa_ver_uniform_body(
    mut dt_u: u64,
    mut args_u: u64,
    mut tid_u: u32,
    mut prefix_u: u32,
    mut meta_u: u32,
) {
    const HALF_CTAS: u32 = (FUSED_CTAS / 2) as u32; // 188

    // Fence `meta_u` at entry so LLVM cannot hoist `lx_u = (meta_u >> 19) & 0xFF` above the
    // `use_gqa` branch across both GQA and legacy `quad4` arms.
    ptx_asm!("", inout("+r") meta_u);

    // ---- Phase A: 12-CTA Q prep into `b.qfull[0..256)` + 1-CTA global KV persist ----
    {
        let mut tid_p1 = tid_u;
        ptx_asm!("", inout("+r") tid_p1);
        let cx = Ctx {
            bx: 0,
            tid: tid_p1 as usize,
            dt: dt_u,
            wt: 1,
            args: args_u,
            aux: 0,
        };
        let l_u = meta_u & 0x3F;
        let kvh_u = (meta_u >> 6) & 1;
        let live_rows_u = (meta_u >> 7) & 0xF;
        let lx_u = (meta_u >> 19) & 0xFF;
        let qsa_ctr = arg_u64(args_u, S7C_PQ_CTR) as *mut u32;
        let c_prep = qsa_ctr.add((S7E_GQA_VER_CTR_BASE + (kvh_u as usize) * 4 + 0) * 16 + 1);
        let warp_id = tid_p1 >> 5;
        let lane_u = tid_p1 & 31;

        if lx_u < 12 {
            if warp_id < live_rows_u {
                let r = warp_id;
                let h = (kvh_u * 12 + lx_u) as usize;
                let qidx = ((l_u + 1) / 4 - 1) as usize;
                let qn_tab = arg_u64(args_u, S7C_P_QNTAB) as *const u64;
                let qn = *qn_tab.add(qidx) as *const f32;
                let qf_row = (arg_u64(args_u, S7C_P_QF) + (r as u64) * 49152) as *mut f32;
                let posbank = arg_u64(args_u, S7C_P_POSBANK) as *const i32;
                let pos_r = super::fused_st_qsa_prep::tree2_rope_pos(args_u, posbank, r);
                let qsm_w = cx.sh_f32((warp_id as usize) * 256);
                super::fused_st_qsa_prep::q_prep_to_qsm_warp(
                    qf_row.add(h * 512),
                    qn,
                    qsm_w,
                    pos_r,
                    lane_u,
                );
                ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
                let (q0, q1, q2, q3, q4, q5, q6, q7) =
                    s7e_read_qsm_swizzled(qsm_w, lane_u as usize);
                let q_dst = qf_row.add(h * 512 + (lane_u as usize) * 8);
                s7e_st_v4_f32(q_dst, q0, q1, q2, q3);
                s7e_st_v4_f32(q_dst.add(4), q4, q5, q6, q7);
            }
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            if tid_p1 == 0 {
                s7_red_release_gpu_add_u32(c_prep, 1);
            }
        } else if lx_u == 12 {
            if warp_id < 4 {
                s7c_verify_pack_kv_new_sh(
                    &cx,
                    dt_u,
                    args_u,
                    l_u,
                    kvh_u,
                    warp_id,
                    lane_u,
                    live_rows_u,
                    true,
                    u32::MAX,
                );
            }
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            if tid_p1 == 0 {
                s7_red_release_gpu_add_u32(c_prep, 1);
            }
        }

        if tid_p1 == 0 {
            while s7_ld_relaxed_gpu_u32(c_prep) < 13 {}
        }
        ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
    }

    // Opaque Phase A -> Phase B fence (kills all Phase A GPRs).
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") tid_u,
        inout("+r") prefix_u,
        inout("+r") meta_u,
        clobber("memory"),
    );

    // ---- Phase B: Cooperative 8-warp double-buffered 2-row x 12-head sweep (`47` chunks) ----
    {
        let tid_p2 = tid_u;
        let cx = Ctx {
            bx: 0,
            tid: tid_p2 as usize,
            dt: dt_u,
            wt: 1,
            args: args_u,
            aux: 0,
        };
        let mut sh_s = shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
        let l_u = meta_u & 0x3F;
        let kvh_u = (meta_u >> 6) & 1;
        let live_rows_u = (meta_u >> 7) & 0xF;
        let lx_u = (meta_u >> 19) & 0xFF;
        let per_u = s7e_gqa_per(prefix_u + live_rows_u);
        let c_u = lx_u >> 2;
        let r_blk_u = lx_u & 3;
        let r0_u = r_blk_u << 1;
        let mut begin: u32 = c_u * per_u;
        let chunk_hi = begin + per_u;
        let last_r_in_blk = if r0_u + 2 < live_rows_u {
            r0_u + 2
        } else {
            live_rows_u
        };
        let end_max_raw = prefix_u + last_r_in_blk;
        let end_max_init: u32 = if chunk_hi < end_max_raw {
            chunk_hi
        } else {
            end_max_raw
        };
        let r0_live_init: u32 = r0_u | (live_rows_u << 4);

        if tid_p2 == 0 {
            let dtb = dt_u as *const u64;
            let qidx = ((l_u + 1) / 4 - 1) as usize;
            let maxp = arg_u64(args_u, PP_MAXP) as usize;
            let pagetbl = arg_u64(args_u, PP_PAGETBL) as *const u32;
            let (pagetbl_si, layer_cbase) = if pagetbl.is_null() {
                let si_cbase = arg_u64(args_u, PP_SICBASE) as usize;
                (core::ptr::null(), qidx * maxp + si_cbase)
            } else {
                let si = arg_u64(args_u, PP_SI) as usize;
                let max_pages = arg_u64(args_u, PP_MAX_PAGES) as usize;
                (pagetbl.add(si * max_pages), qidx * maxp)
            };
            let kc = (mg_ptr(dtb, super::qsa_kv::MG_D_KCODE as usize) as *const u8)
                .add(layer_cbase * 512 + (kvh_u as usize) * 256);
            let ks = (mg_ptr(dtb, super::qsa_kv::MG_D_KSCALE as usize) as *const u8)
                .add(layer_cbase * 4 + (kvh_u as usize) * 2);
            let vc = (mg_ptr(dtb, super::qsa_kv::MG_D_VCODE as usize) as *const u8)
                .add(layer_cbase * 256 + (kvh_u as usize) * 128);
            let vs = (mg_ptr(dtb, super::qsa_kv::MG_D_VSCALE as usize) as *const u8)
                .add(layer_cbase * 32 + (kvh_u as usize) * 16);
            let q_base =
                arg_u64(args_u, S7C_P_QF) + ((r0_u as u64) * 24 + (kvh_u as u64) * 12) * 2048;

            s7e_st_shared_u64(sh_s + S7E_VM_KC, kc as u64);
            s7e_st_shared_u64(sh_s + S7E_VM_KS, ks as u64);
            s7e_st_shared_u64(sh_s + S7E_VM_VC, vc as u64);
            s7e_st_shared_u64(sh_s + S7E_VM_VS, vs as u64);
            s7e_st_shared_u64(sh_s + S7E_VM_PTBL, pagetbl_si as u64);
            s7e_st_shared_u64(sh_s + S7E_VM_QBASE, q_base);
            s7e_st_shared_u64(sh_s + S7E_VM_DT, dt_u);
            s7e_st_shared_u64(sh_s + S7E_VM_ARGS, args_u);
            s7e_st_shared_u32(sh_s + S7E_VM_META, meta_u);
            s7e_st_shared_u32(sh_s + S7E_VM_PREFIX, prefix_u);
            s7e_st_shared_u32(sh_s + S7E_VM_R0LIVE, r0_live_init);
            s7e_st_shared_u32(sh_s + S7E_VM_ENDMAX, end_max_init);
            s7e_st_shared_u32(
                sh_s + S7E_VM_TREEMASK_PAIR,
                super::fused_st_qsa_prep::tree2_pair_mask(args_u, r0_u),
            );
        }
        thread::sync_threads();

        // Only 2 u32 values (`sh_s`, `begin`) cross into the 54-GPR register-resident Q sweep!
        ptx_asm!(
            "",
            inout("+r") sh_s,
            inout("+r") begin,
            clobber("memory"),
        );

        let r0_chk = s7e_ld_shared_u32(sh_s + S7E_VM_R0LIVE);
        if (r0_chk & 0xF) < (r0_chk >> 4) {
            if begin < s7e_ld_shared_u32(sh_s + S7E_VM_ENDMAX) {
                // Issue Tile 0 `cp.async` + Tile 1/2 L2 prefetch BEFORE loading `Q` so cold K8V4
                // latency overlaps 100% with `Q` loads (`0` extra live GPRs).
                {
                    let end_pre = s7e_ld_shared_u32(sh_s + S7E_VM_ENDMAX);
                    let lp0 = begin >> 9;
                    let pe0 = ((lp0 + 1) << 9).min(end_pre);
                    let tp0_pre = (pe0 - begin).min(S7E_GQA_STEP as u32);
                    s7e_gqa_ver_stage_8w_issue(sh_s, 0, begin, tp0_pre);
                    let p_pf1 = begin + tp0_pre;
                    if p_pf1 < end_pre {
                        let lp1 = p_pf1 >> 9;
                        let pe1 = ((lp1 + 1) << 9).min(end_pre);
                        let tp_pf1 = (pe1 - p_pf1).min(S7E_GQA_STEP as u32);
                        s7e_gqa_ver_prefetch_8w(sh_s, p_pf1, tp_pf1);
                        let p_pf2 = p_pf1 + tp_pf1;
                        if p_pf2 < end_pre {
                            let lp2 = p_pf2 >> 9;
                            let pe2 = ((lp2 + 1) << 9).min(end_pre);
                            let tp_pf2 = (pe2 - p_pf2).min(S7E_GQA_STEP as u32);
                            s7e_gqa_ver_prefetch_8w(sh_s, p_pf2, tp_pf2);
                        }
                    }
                }

                // Load all 3 FP32 Q vectors ONCE into `24` persistent GPRs (`0` global LDGs inside sweep!).
                let (
                    q0_0, q0_1, q0_2, q0_3, q0_4, q0_5, q0_6, q0_7,
                    q1_0, q1_1, q1_2, q1_3, q1_4, q1_5, q1_6, q1_7,
                    q2_0, q2_1, q2_2, q2_3, q2_4, q2_5, q2_6, q2_7,
                ) = {
                    let (lane_q, warp_q) = s7e_fresh_lane_warp();
                    let q_base = s7e_ld_shared_u64_ro(sh_s + S7E_VM_QBASE) as *const f32;
                    let r0_q = r0_chk & 0xF;
                    let lr_q = r0_chk >> 4;
                    let pair0_q = warp_q * 3;
                    macro_rules! load_q_pair {
                        ($k:literal) => {{
                            let pr = pair0_q + $k;
                            let h_q = pr >> 1;
                            let j_q = pr & 1;
                            if r0_q + j_q < lr_q {
                                let qp = q_base
                                    .add(((j_q * 12288) + (h_q << 9) + (lane_q << 3)) as usize);
                                let (a, b, c, d) = s7e_ld_v4_f32_l1el(qp);
                                let (e, f, g, h) = s7e_ld_v4_f32_l1el(qp.add(4));
                                (a, b, c, d, e, f, g, h)
                            } else {
                                (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32)
                            }
                        }};
                    }
                    let (a0, a1, a2, a3, a4, a5, a6, a7) = load_q_pair!(0);
                    let (b0, b1, b2, b3, b4, b5, b6, b7) = load_q_pair!(1);
                    let (c0, c1, c2, c3, c4, c5, c6, c7) = load_q_pair!(2);
                    (
                        a0, a1, a2, a3, a4, a5, a6, a7,
                        b0, b1, b2, b3, b4, b5, b6, b7,
                        c0, c1, c2, c3, c4, c5, c6, c7,
                    )
                };

                let mut m0 = -1e30f32;
                let mut l0 = 0.0f32;
                let (mut a0_0, mut a0_1, mut a0_2, mut a0_3, mut a0_4, mut a0_5, mut a0_6, mut a0_7) =
                    (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let mut m1 = -1e30f32;
                let mut l1 = 0.0f32;
                let (mut a1_0, mut a1_1, mut a1_2, mut a1_3, mut a1_4, mut a1_5, mut a1_6, mut a1_7) =
                    (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let mut m2 = -1e30f32;
                let mut l2 = 0.0f32;
                let (mut a2_0, mut a2_1, mut a2_2, mut a2_3, mut a2_4, mut a2_5, mut a2_6, mut a2_7) =
                    (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);

                let end_max0 = s7e_ld_shared_u32(sh_s + S7E_VM_ENDMAX);
                let lp0 = begin >> 9;
                let pe0 = ((lp0 + 1) << 9).min(end_max0);
                let tp0 = (pe0 - begin).min(S7E_GQA_STEP as u32);
                // Pack `(p_cur: u24, tp_cur: u6, buf: u1)` into ONE CTA-uniform `u32` (`p_buf`).
                let mut p_buf: u32 = begin | (tp0 << 24);

                cp_wait(0);
                thread::sync_threads();

                loop {
                    ptx_asm!("", inout("+r") p_buf);
                    {
                        let p_cur = p_buf & 0x00FF_FFFF;
                        let tp_cur = (p_buf >> 24) & 0x3F;
                        let p_next = p_cur + tp_cur;
                        let end_m = s7e_ld_shared_u32(sh_s + S7E_VM_ENDMAX);
                        if p_next < end_m {
                            let lp_n = p_next >> 9;
                            let pe_n = ((lp_n + 1) << 9).min(end_m);
                            let tp_n = (pe_n - p_next).min(S7E_GQA_STEP as u32);
                            let nxt_off = if (p_buf >> 31) == 0 {
                                S7E_GQA_BUF_BYTES as u32
                            } else {
                                0u32
                            };
                            s7e_gqa_ver_stage_8w_issue(sh_s, nxt_off, p_next, tp_n);
                            // Prefetch Tile `k+2` (2 steps ahead of `p_cur`) into L2.
                            let p_pf = p_next + tp_n;
                            if p_pf < end_m {
                                let lp_pf = p_pf >> 9;
                                let pe_pf = ((lp_pf + 1) << 9).min(end_m);
                                let tp_pf = (pe_pf - p_pf).min(S7E_GQA_STEP as u32);
                                s7e_gqa_ver_prefetch_8w(sh_s, p_pf, tp_pf);
                            }
                        }
                    }

                    {
                        let p_cur = p_buf & 0x00FF_FFFF;
                        let tp_cur = (p_buf >> 24) & 0x3F;
                        let cur_off = if (p_buf >> 31) == 0 {
                            0u32
                        } else {
                            S7E_GQA_BUF_BYTES as u32
                        };
                        let full_active = {
                            let r0_live_t = s7e_ld_shared_u32_ro(sh_s + S7E_VM_R0LIVE);
                            let prefix_t = s7e_ld_shared_u32_ro(sh_s + S7E_VM_PREFIX);
                            let tm_t = s7e_ld_shared_u32_ro(sh_s + S7E_VM_TREEMASK_PAIR);
                            let r0_t = r0_live_t & 0xF;
                            let lr_t = r0_live_t >> 4;
                            let full_lim = if tm_t == 0 {
                                prefix_t + r0_t + 1
                            } else {
                                prefix_t
                            };
                            (r0_t + 2 <= lr_t) && (p_cur + tp_cur <= full_lim)
                        };
                        if full_active {
                            s7e_gqa_ver_sweep_pair3::<true>(
                                sh_s, cur_off, tp_cur, p_cur,
                                q0_0, q0_1, q0_2, q0_3, q0_4, q0_5, q0_6, q0_7,
                                q1_0, q1_1, q1_2, q1_3, q1_4, q1_5, q1_6, q1_7,
                                q2_0, q2_1, q2_2, q2_3, q2_4, q2_5, q2_6, q2_7,
                                &mut m0, &mut l0, &mut a0_0, &mut a0_1, &mut a0_2, &mut a0_3,
                                &mut a0_4, &mut a0_5, &mut a0_6, &mut a0_7,
                                &mut m1, &mut l1, &mut a1_0, &mut a1_1, &mut a1_2, &mut a1_3,
                                &mut a1_4, &mut a1_5, &mut a1_6, &mut a1_7,
                                &mut m2, &mut l2, &mut a2_0, &mut a2_1, &mut a2_2, &mut a2_3,
                                &mut a2_4, &mut a2_5, &mut a2_6, &mut a2_7,
                            );
                        } else {
                            s7e_gqa_ver_sweep_pair3::<false>(
                                sh_s, cur_off, tp_cur, p_cur,
                                q0_0, q0_1, q0_2, q0_3, q0_4, q0_5, q0_6, q0_7,
                                q1_0, q1_1, q1_2, q1_3, q1_4, q1_5, q1_6, q1_7,
                                q2_0, q2_1, q2_2, q2_3, q2_4, q2_5, q2_6, q2_7,
                                &mut m0, &mut l0, &mut a0_0, &mut a0_1, &mut a0_2, &mut a0_3,
                                &mut a0_4, &mut a0_5, &mut a0_6, &mut a0_7,
                                &mut m1, &mut l1, &mut a1_0, &mut a1_1, &mut a1_2, &mut a1_3,
                                &mut a1_4, &mut a1_5, &mut a1_6, &mut a1_7,
                                &mut m2, &mut l2, &mut a2_0, &mut a2_1, &mut a2_2, &mut a2_3,
                                &mut a2_4, &mut a2_5, &mut a2_6, &mut a2_7,
                            );
                        }
                    }

                    ptx_asm!("", inout("+r") p_buf);
                    let p_next = (p_buf & 0x00FF_FFFF) + ((p_buf >> 24) & 0x3F);
                    let end_m = s7e_ld_shared_u32(sh_s + S7E_VM_ENDMAX);
                    if p_next >= end_m {
                        break;
                    }
                    cp_wait(0);
                    thread::sync_threads();
                    let lp_n = p_next >> 9;
                    let pe_n = ((lp_n + 1) << 9).min(end_m);
                    let tp_n = (pe_n - p_next).min(S7E_GQA_STEP as u32);
                    p_buf = p_next | (tp_n << 24) | ((p_buf & 0x8000_0000) ^ 0x8000_0000);
                }

                // Direct coalesced partial store for all live `(r, h)` pairs (stride `47`, 0 cross-warp merge!).
                let (lane_e_u, warp_e_u) = s7e_fresh_lane_warp();
                let warp_e = warp_e_u as usize;
                let lane_e = lane_e_u as usize;
                let dt_e = s7e_ld_shared_u64(sh_s + S7E_VM_DT);
                let meta_e = s7e_ld_shared_u32(sh_s + S7E_VM_META);
                let kvh_e = ((meta_e >> 6) & 1) as usize;
                let live_e = ((meta_e >> 7) & 0xF) as usize;
                let lx_e = ((meta_e >> 19) & 0xFF) as usize;
                let c_e = lx_e >> 2;
                let r0_e = (lx_e & 3) << 1;
                let dtb = dt_e as *const u64;
                let part = mg_ptr(dtb, MG_D_ATTN_PART as usize) as *mut f32;
                let partm = mg_ptr(dtb, MG_D_ATTN_PARTM as usize) as *mut f32;
                let partl = mg_ptr(dtb, MG_D_ATTN_PARTL as usize) as *mut f32;
                let pair0 = warp_e * 3;

                macro_rules! store_pair {
                    ($k:literal, $mv:ident, $lv:ident, $x0:ident, $x1:ident, $x2:ident, $x3:ident, $x4:ident, $x5:ident, $x6:ident, $x7:ident) => {{
                        let pr = pair0 + $k;
                        let r = r0_e + (pr & 1);
                        if r < live_e {
                            let h = kvh_e * 12 + (pr >> 1);
                            let idx = (r * 24 + h) * (S7E_GQA_CHUNKS as usize) + c_e;
                            let dst = part.add(idx * 256 + lane_e * 8);
                            s7e_st_v4_f32(dst, $x0, $x1, $x2, $x3);
                            s7e_st_v4_f32(dst.add(4), $x4, $x5, $x6, $x7);
                            if lane_e == 0 {
                                *partm.add(idx) = $mv;
                                *partl.add(idx) = $lv;
                            }
                        }
                    }};
                }

                store_pair!(0, m0, l0, a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7);
                store_pair!(1, m1, l1, a1_0, a1_1, a1_2, a1_3, a1_4, a1_5, a1_6, a1_7);
                store_pair!(2, m2, l2, a2_0, a2_1, a2_2, a2_3, a2_4, a2_5, a2_6, a2_7);
            } else {
                // Empty chunk (`begin >= end_max0`, CTA-uniform): skip Q loads & 24 KB `d_attn_part`
                // zero stores (`merge_quad4_verify` skips all chunks with `partl == 0.0`).
                let (lane_e_u, warp_e_u) = s7e_fresh_lane_warp();
                if lane_e_u == 0 {
                    let warp_e = warp_e_u as usize;
                    let dt_e = s7e_ld_shared_u64(sh_s + S7E_VM_DT);
                    let meta_e = s7e_ld_shared_u32(sh_s + S7E_VM_META);
                    let kvh_e = ((meta_e >> 6) & 1) as usize;
                    let live_e = ((meta_e >> 7) & 0xF) as usize;
                    let lx_e = ((meta_e >> 19) & 0xFF) as usize;
                    let c_e = lx_e >> 2;
                    let r0_e = (lx_e & 3) << 1;
                    let dtb = dt_e as *const u64;
                    let partm = mg_ptr(dtb, MG_D_ATTN_PARTM as usize) as *mut f32;
                    let partl = mg_ptr(dtb, MG_D_ATTN_PARTL as usize) as *mut f32;
                    let pair0 = warp_e * 3;
                    let mut k = 0usize;
                    while k < 3 {
                        let pr = pair0 + k;
                        let r = r0_e + (pr & 1);
                        if r < live_e {
                            let h = kvh_e * 12 + (pr >> 1);
                            let idx = (r * 24 + h) * (S7E_GQA_CHUNKS as usize) + c_e;
                            *partm.add(idx) = -1e30f32;
                            *partl.add(idx) = 0.0f32;
                        }
                        k += 1;
                    }
                }
            }
        }

        thread::sync_threads();
        dt_u = s7e_ld_shared_u64(sh_s + S7E_VM_DT);
        args_u = s7e_ld_shared_u64(sh_s + S7E_VM_ARGS);
        meta_u = s7e_ld_shared_u32(sh_s + S7E_VM_META);
        let (l_end, w_end) = s7e_fresh_lane_warp();
        tid_u = (w_end << 5) | l_end;
    }

    // Opaque Phase B -> Phase C fence (kills all Phase B GPRs).
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") tid_u,
        inout("+r") meta_u,
        clobber("memory"),
    );

    // ---- Phase C: Self-resetting 188-CTA arrival -> parallel 24-CTA `merge_quad4_verify(..., 47)` ----
    let kvh_u = (meta_u >> 6) & 1;
    let live_rows_u = (meta_u >> 7) & 0xF;
    let lx_u = (meta_u >> 19) & 0xFF;
    let qsa_ctr = arg_u64(args_u, S7C_PQ_CTR) as *mut u32;
    let b_base = S7E_GQA_VER_CTR_BASE + (kvh_u as usize) * 4;
    let c_prep = qsa_ctr.add((b_base + 0) * 16 + 1);
    let c_sweep = qsa_ctr.add((b_base + 1) * 16 + 1);
    let c_ready = qsa_ctr.add((b_base + 2) * 16 + 1);
    let c_merge = qsa_ctr.add((b_base + 3) * 16 + 1);

    if tid_u == 0 {
        let old = s7_atom_release_gpu_add_u32(c_sweep, 1);
        if old == HALF_CTAS - 1 {
            ptx_asm!(
                "fence.acquire.gpu; st.global.u32 [%0], 0; st.global.u32 [%1], 0;",
                in("l") c_prep,
                in("l") c_sweep,
                clobber("memory"),
            );
            s7_st_release_gpu_u32(c_ready, 1);
        }
    }

    if lx_u < 24 {
        if tid_u == 0 {
            while s7_ld_relaxed_gpu_u32(c_ready) == 0 {}
        }
        ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
        let cx_m = Ctx {
            bx: 0,
            tid: tid_u as usize,
            dt: dt_u,
            wt: 1,
            args: args_u,
            aux: 0,
        };
        let h_loc_u = lx_u >> 1;
        let r_blk_u = lx_u & 1;
        let h_u = kvh_u * 12 + h_loc_u;
        let r0_u = r_blk_u << 2;
        if r0_u < live_rows_u {
            super::fused_st_attn_merge::merge_quad4_verify(
                &cx_m,
                dt_u,
                args_u,
                tid_u,
                h_u,
                r0_u,
                live_rows_u,
                S7E_GQA_CHUNKS,
            );
        } else {
            let ostride_bytes = arg_u64(args_u, S7C_PM_OUTSTRIDE) * 4;
            let mut j = 0u32;
            while j < 4 {
                let out_row = cx_m.ap_row::<f32>(S7C_PM_OUT, r0_u + j, ostride_bytes);
                *out_row.add((h_u as usize) * 256 + tid_u as usize) = 0.0f32;
                j += 1;
            }
        }
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        if tid_u == 0 {
            let m_old = s7_atom_release_gpu_add_u32(c_merge, 1);
            if m_old == 23 {
                ptx_asm!(
                    "fence.acquire.gpu; st.global.u32 [%0], 0; st.global.u32 [%1], 0;",
                    in("l") c_merge,
                    in("l") c_ready,
                    clobber("memory"),
                );
                s7_red_release_gpu_add_u32(s7c_ver_half_ctr_ptr(dt_u, kvh_u), 96);
            }
        }
    }
}

/// Sparse Top-512 + IndexShare Verify `HB = 12` Phase B+C (`188` CTAs/`kvh` = `376/376` CTAs):
/// attends all `0..live_rows` to anchor `r = 0`'s Top-512 blocks (`<= 2,048` tokens) +
/// per-row causal unpooled tail `[4*(prefix/4) .. prefix + r + 1)`, reusing the exact 54-GPR
/// `s7e_gqa_ver_sweep_pair3<FULL_ACTIVE>` consumer via virtual prefix
/// `v_prefix = sel_toks + (prefix - tail_start)` and dynamic 100%-CTA `n_chunks in {47, 94, 188}`
/// with `merge_quad4_verify(..., n_chunks)` (`half_ctr += 96`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn s7e_sparse_ver_hb12_body(
    mut dt_u: u64,
    mut args_u: u64,
    mut tid_u: u32,
    mut prefix_u: u32,
    mut meta_u: u32,
) {
    const HALF_CTAS: u32 = (FUSED_CTAS / 2) as u32;
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") tid_u,
        inout("+r") prefix_u,
        inout("+r") meta_u,
        clobber("memory"),
    );

    {
        let tid_p2 = tid_u;
        let cx = Ctx {
            bx: 0,
            tid: tid_p2 as usize,
            dt: dt_u,
            wt: 1,
            args: args_u,
            aux: 0,
        };
        let mut sh_s = shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
        let l_u = meta_u & 0x3F;
        let kvh_u = (meta_u >> 6) & 1;
        let live_rows_u = (meta_u >> 7) & 0xF;
        let lx_u = (meta_u >> 19) & 0xFF;
        let n_sweep_ctas = if live_rows_u <= 2 {
            HALF_CTAS >> 1
        } else {
            HALF_CTAS
        };
        if lx_u >= n_sweep_ctas {
            return;
        }
        let block_ids_u = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_BLOCK_IDS);
        let counts = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_COUNTS) as *const i32;
        let k_cnt_raw = *counts;
        let k_cnt: u32 = if k_cnt_raw <= 0 {
            0
        } else if (k_cnt_raw as u32) > IDX_TOP_K {
            IDX_TOP_K
        } else {
            k_cnt_raw as u32
        };
        let sel_toks: u32 = k_cnt << 2;
        let tail_start: u32 = prefix_u & !3u32;
        let v_prefix: u32 = sel_toks + (prefix_u - tail_start);
        let v_total_all: u32 = v_prefix + live_rows_u;
        // - `live_rows <= 2`: 94 chunks x 2 rows (`lx < 94`), 188 idle CTAs pre-enter `out_proj`
        // - `live_rows in 3..=4`: 94 chunks x 2 rows (`lx < 188`, 2x parallelism on 52% of rounds)
        // - `live_rows > 4`: 47 chunks x 8 rows (`lx < 188`)
        let (n_chunks_dyn, c_u, r0_u) = if live_rows_u <= 2 {
            (HALF_CTAS >> 1, lx_u, 0u32)
        } else if live_rows_u <= 4 {
            (HALF_CTAS >> 1, lx_u >> 1, (lx_u & 1) << 1)
        } else {
            (S7E_GQA_CHUNKS, lx_u >> 2, (lx_u & 3) << 1)
        };
        let per_v: u32 = (v_total_all + n_chunks_dyn - 1) / n_chunks_dyn;
        let mut v_begin: u32 = c_u * per_v;
        let chunk_hi = v_begin + per_v;
        let last_r_in_blk = if r0_u + 2 < live_rows_u {
            r0_u + 2
        } else {
            live_rows_u
        };
        let v_end_max_raw = v_prefix + last_r_in_blk;
        let v_end_max_init: u32 = if chunk_hi < v_end_max_raw {
            chunk_hi
        } else {
            v_end_max_raw
        };
        let r0_live_init: u32 = r0_u | (live_rows_u << 4);
        let raw_npos_blk: u32 = prefix_u + last_r_in_blk;

        if tid_p2 == 0 {
            let dtb = dt_u as *const u64;
            let qidx = ((l_u + 1) / 4 - 1) as usize;
            let maxp = arg_u64(args_u, PP_MAXP) as usize;
            let pagetbl = arg_u64(args_u, PP_PAGETBL) as *const u32;
            let (pagetbl_si, layer_cbase) = if pagetbl.is_null() {
                let si_cbase = arg_u64(args_u, PP_SICBASE) as usize;
                (core::ptr::null(), qidx * maxp + si_cbase)
            } else {
                let si = arg_u64(args_u, PP_SI) as usize;
                let max_pages = arg_u64(args_u, PP_MAX_PAGES) as usize;
                (pagetbl.add(si * max_pages), qidx * maxp)
            };
            let kc = (mg_ptr(dtb, super::qsa_kv::MG_D_KCODE as usize) as *const u8)
                .add(layer_cbase * 512 + (kvh_u as usize) * 256);
            let ks = (mg_ptr(dtb, super::qsa_kv::MG_D_KSCALE as usize) as *const u8)
                .add(layer_cbase * 4 + (kvh_u as usize) * 2);
            let vc = (mg_ptr(dtb, super::qsa_kv::MG_D_VCODE as usize) as *const u8)
                .add(layer_cbase * 256 + (kvh_u as usize) * 128);
            let vs = (mg_ptr(dtb, super::qsa_kv::MG_D_VSCALE as usize) as *const u8)
                .add(layer_cbase * 32 + (kvh_u as usize) * 16);
            let q_base =
                arg_u64(args_u, S7C_P_QF) + ((r0_u as u64) * 24 + (kvh_u as u64) * 12) * 2048;

            s7e_st_shared_u64(sh_s + S7E_VM_KC, kc as u64);
            s7e_st_shared_u64(sh_s + S7E_VM_KS, ks as u64);
            s7e_st_shared_u64(sh_s + S7E_VM_VC, vc as u64);
            s7e_st_shared_u64(sh_s + S7E_VM_VS, vs as u64);
            s7e_st_shared_u64(sh_s + S7E_VM_PTBL, pagetbl_si as u64);
            s7e_st_shared_u64(sh_s + S7E_VM_QBASE, q_base);
            s7e_st_shared_u64(sh_s + S7E_VM_DT, dt_u);
            s7e_st_shared_u64(sh_s + S7E_VM_ARGS, args_u);
            s7e_st_shared_u32(sh_s + S7E_VM_META, meta_u);
            // Store virtual prefix `v_prefix`: `v_i <= v_prefix + r` iff `p_i <= prefix + r`!
            s7e_st_shared_u32(sh_s + S7E_VM_PREFIX, v_prefix);
            s7e_st_shared_u32(sh_s + S7E_VM_R0LIVE, r0_live_init);
            s7e_st_shared_u32(sh_s + S7E_VM_ENDMAX, v_end_max_init);
            s7e_st_shared_u64(sh_s + S7E_VM_BLKIDS, block_ids_u);
            s7e_st_shared_u32(sh_s + S7E_VM_SELTOKS, sel_toks);
            s7e_st_shared_u32(sh_s + S7E_VM_TAILSTART, tail_start);
            s7e_st_shared_u32(sh_s + S7E_VM_RAW_NPOS, raw_npos_blk);
            s7e_st_shared_u32(sh_s + S7E_VM_NCHUNKS_C, (n_chunks_dyn & 0xFF) | ((c_u & 0xFF) << 8));
            s7e_st_shared_u32(
                sh_s + S7E_VM_TREEMASK_PAIR,
                super::fused_st_qsa_prep::tree2_pair_mask(args_u, r0_u),
            );
        }
        thread::sync_threads();

        ptx_asm!("", inout("+r") sh_s, inout("+r") v_begin, clobber("memory"));

        let r0_chk = s7e_ld_shared_u32(sh_s + S7E_VM_R0LIVE);
        if (r0_chk & 0xF) < (r0_chk >> 4) {
            if v_begin < s7e_ld_shared_u32(sh_s + S7E_VM_ENDMAX) {
                // Issue Tile 0 `cp.async` + Tile 1 & Tile 2 L2 prefetch BEFORE loading `Q` so cold
                // random-block Top-512 gather latency overlaps 100% with `Q` loads (`0` extra GPRs).
                {
                    let v_end_pre = s7e_ld_shared_u32(sh_s + S7E_VM_ENDMAX);
                    let tp0_pre = (v_end_pre - v_begin).min(S7E_GQA_STEP as u32);
                    s7e_gqa_ver_stage_sparse_8w_issue(sh_s, 0, v_begin, tp0_pre);
                    let v_pf1 = v_begin + tp0_pre;
                    if v_pf1 < v_end_pre {
                        let tp_pf1 = (v_end_pre - v_pf1).min(S7E_GQA_STEP as u32);
                        s7e_gqa_ver_prefetch_sparse_8w(sh_s, v_pf1, tp_pf1);
                        let v_pf2 = v_pf1 + tp_pf1;
                        if v_pf2 < v_end_pre {
                            let tp_pf2 = (v_end_pre - v_pf2).min(S7E_GQA_STEP as u32);
                            s7e_gqa_ver_prefetch_sparse_8w(sh_s, v_pf2, tp_pf2);
                        }
                    }
                }

                let (
                    q0_0, q0_1, q0_2, q0_3, q0_4, q0_5, q0_6, q0_7,
                    q1_0, q1_1, q1_2, q1_3, q1_4, q1_5, q1_6, q1_7,
                    q2_0, q2_1, q2_2, q2_3, q2_4, q2_5, q2_6, q2_7,
                ) = {
                    let (lane_q, warp_q) = s7e_fresh_lane_warp();
                    let q_base = s7e_ld_shared_u64_ro(sh_s + S7E_VM_QBASE) as *const f32;
                    let r0_q = r0_chk & 0xF;
                    let lr_q = r0_chk >> 4;
                    let pair0_q = warp_q * 3;
                    macro_rules! load_q_pair_sp {
                        ($k:literal) => {{
                            let pr = pair0_q + $k;
                            let h_q = pr >> 1;
                            let j_q = pr & 1;
                            if r0_q + j_q < lr_q {
                                let qp = q_base
                                    .add(((j_q * 12288) + (h_q << 9) + (lane_q << 3)) as usize);
                                let (a, b, c, d) = s7e_ld_v4_f32_l1el(qp);
                                let (e, f, g, h) = s7e_ld_v4_f32_l1el(qp.add(4));
                                (a, b, c, d, e, f, g, h)
                            } else {
                                (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32)
                            }
                        }};
                    }
                    let (a0, a1, a2, a3, a4, a5, a6, a7) = load_q_pair_sp!(0);
                    let (b0, b1, b2, b3, b4, b5, b6, b7) = load_q_pair_sp!(1);
                    let (c0, c1, c2, c3, c4, c5, c6, c7) = load_q_pair_sp!(2);
                    (
                        a0, a1, a2, a3, a4, a5, a6, a7,
                        b0, b1, b2, b3, b4, b5, b6, b7,
                        c0, c1, c2, c3, c4, c5, c6, c7,
                    )
                };

                let mut m0 = -1e30f32;
                let mut l0 = 0.0f32;
                let (mut a0_0, mut a0_1, mut a0_2, mut a0_3, mut a0_4, mut a0_5, mut a0_6, mut a0_7) =
                    (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let mut m1 = -1e30f32;
                let mut l1 = 0.0f32;
                let (mut a1_0, mut a1_1, mut a1_2, mut a1_3, mut a1_4, mut a1_5, mut a1_6, mut a1_7) =
                    (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let mut m2 = -1e30f32;
                let mut l2 = 0.0f32;
                let (mut a2_0, mut a2_1, mut a2_2, mut a2_3, mut a2_4, mut a2_5, mut a2_6, mut a2_7) =
                    (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);

                let v_end_max0 = s7e_ld_shared_u32(sh_s + S7E_VM_ENDMAX);
                let tp0 = (v_end_max0 - v_begin).min(S7E_GQA_STEP as u32);
                let mut p_buf: u32 = v_begin | (tp0 << 24);

                cp_wait(0);
                thread::sync_threads();

                loop {
                    ptx_asm!("", inout("+r") p_buf);
                    {
                        let v_cur = p_buf & 0x00FF_FFFF;
                        let tp_cur = (p_buf >> 24) & 0x3F;
                        let v_next = v_cur + tp_cur;
                        let end_m = s7e_ld_shared_u32(sh_s + S7E_VM_ENDMAX);
                        if v_next < end_m {
                            let tp_n = (end_m - v_next).min(S7E_GQA_STEP as u32);
                            let nxt_off = if (p_buf >> 31) == 0 {
                                S7E_GQA_BUF_BYTES as u32
                            } else {
                                0u32
                            };
                            s7e_gqa_ver_stage_sparse_8w_issue(sh_s, nxt_off, v_next, tp_n);
                            // Prefetch Tile `k+2` (2 steps ahead of `v_cur`) into L2.
                            let v_pf = v_next + tp_n;
                            if v_pf < end_m {
                                let tp_pf = (end_m - v_pf).min(S7E_GQA_STEP as u32);
                                s7e_gqa_ver_prefetch_sparse_8w(sh_s, v_pf, tp_pf);
                            }
                        }
                    }

                    {
                        let v_cur = p_buf & 0x00FF_FFFF;
                        let tp_cur = (p_buf >> 24) & 0x3F;
                        let cur_off = if (p_buf >> 31) == 0 {
                            0u32
                        } else {
                            S7E_GQA_BUF_BYTES as u32
                        };
                        let full_active = {
                            let r0_live_t = s7e_ld_shared_u32_ro(sh_s + S7E_VM_R0LIVE);
                            let v_pref_t = s7e_ld_shared_u32_ro(sh_s + S7E_VM_PREFIX);
                            let tm_t = s7e_ld_shared_u32_ro(sh_s + S7E_VM_TREEMASK_PAIR);
                            let r0_t = r0_live_t & 0xF;
                            let lr_t = r0_live_t >> 4;
                            let full_lim = if tm_t == 0 {
                                v_pref_t + r0_t + 1
                            } else {
                                v_pref_t
                            };
                            (r0_t + 2 <= lr_t) && (v_cur + tp_cur <= full_lim)
                        };
                        if full_active {
                            s7e_gqa_ver_sweep_pair3::<true>(
                                sh_s, cur_off, tp_cur, v_cur,
                                q0_0, q0_1, q0_2, q0_3, q0_4, q0_5, q0_6, q0_7,
                                q1_0, q1_1, q1_2, q1_3, q1_4, q1_5, q1_6, q1_7,
                                q2_0, q2_1, q2_2, q2_3, q2_4, q2_5, q2_6, q2_7,
                                &mut m0, &mut l0, &mut a0_0, &mut a0_1, &mut a0_2, &mut a0_3,
                                &mut a0_4, &mut a0_5, &mut a0_6, &mut a0_7,
                                &mut m1, &mut l1, &mut a1_0, &mut a1_1, &mut a1_2, &mut a1_3,
                                &mut a1_4, &mut a1_5, &mut a1_6, &mut a1_7,
                                &mut m2, &mut l2, &mut a2_0, &mut a2_1, &mut a2_2, &mut a2_3,
                                &mut a2_4, &mut a2_5, &mut a2_6, &mut a2_7,
                            );
                        } else {
                            s7e_gqa_ver_sweep_pair3::<false>(
                                sh_s, cur_off, tp_cur, v_cur,
                                q0_0, q0_1, q0_2, q0_3, q0_4, q0_5, q0_6, q0_7,
                                q1_0, q1_1, q1_2, q1_3, q1_4, q1_5, q1_6, q1_7,
                                q2_0, q2_1, q2_2, q2_3, q2_4, q2_5, q2_6, q2_7,
                                &mut m0, &mut l0, &mut a0_0, &mut a0_1, &mut a0_2, &mut a0_3,
                                &mut a0_4, &mut a0_5, &mut a0_6, &mut a0_7,
                                &mut m1, &mut l1, &mut a1_0, &mut a1_1, &mut a1_2, &mut a1_3,
                                &mut a1_4, &mut a1_5, &mut a1_6, &mut a1_7,
                                &mut m2, &mut l2, &mut a2_0, &mut a2_1, &mut a2_2, &mut a2_3,
                                &mut a2_4, &mut a2_5, &mut a2_6, &mut a2_7,
                            );
                        }
                    }

                    ptx_asm!("", inout("+r") p_buf);
                    let v_next = (p_buf & 0x00FF_FFFF) + ((p_buf >> 24) & 0x3F);
                    let end_m = s7e_ld_shared_u32(sh_s + S7E_VM_ENDMAX);
                    if v_next >= end_m {
                        break;
                    }
                    cp_wait(0);
                    thread::sync_threads();
                    let tp_n = (end_m - v_next).min(S7E_GQA_STEP as u32);
                    p_buf = v_next | (tp_n << 24) | ((p_buf & 0x8000_0000) ^ 0x8000_0000);
                }

                let (lane_e_u, warp_e_u) = s7e_fresh_lane_warp();
                let warp_e = warp_e_u as usize;
                let lane_e = lane_e_u as usize;
                let dt_e = s7e_ld_shared_u64(sh_s + S7E_VM_DT);
                let meta_e = s7e_ld_shared_u32(sh_s + S7E_VM_META);
                let r0_live_e = s7e_ld_shared_u32(sh_s + S7E_VM_R0LIVE);
                let nc_c_e = s7e_ld_shared_u32(sh_s + S7E_VM_NCHUNKS_C);
                let kvh_e = ((meta_e >> 6) & 1) as usize;
                let r0_e = (r0_live_e & 0xF) as usize;
                let live_e = (r0_live_e >> 4) as usize;
                let n_chunks_e = (nc_c_e & 0xFF) as usize;
                let c_e = (nc_c_e >> 8) as usize;
                let dtb = dt_e as *const u64;
                let part = mg_ptr(dtb, MG_D_ATTN_PART as usize) as *mut f32;
                let pair0 = warp_e * 3;

                macro_rules! store_pair_sp {
                    ($k:literal, $mv:ident, $lv:ident, $x0:ident, $x1:ident, $x2:ident, $x3:ident, $x4:ident, $x5:ident, $x6:ident, $x7:ident) => {{
                        let pr = pair0 + $k;
                        let r = r0_e + (pr & 1);
                        if r < live_e {
                            let h = kvh_e * 12 + (pr >> 1);
                            let idx = (r * 24 + h) * n_chunks_e + c_e;
                            let dst = part.add(idx * 256 + lane_e * 8);
                            s7e_st_v4_f32(dst, $x0, $x1, $x2, $x3);
                            s7e_st_v4_f32(dst.add(4), $x4, $x5, $x6, $x7);
                            if lane_e == 0 {
                                let partm = mg_ptr(dtb, MG_D_ATTN_PARTM as usize) as *mut f32;
                                let partl = mg_ptr(dtb, MG_D_ATTN_PARTL as usize) as *mut f32;
                                *partm.add(idx) = $mv;
                                *partl.add(idx) = $lv;
                            }
                        }
                    }};
                }

                store_pair_sp!(0, m0, l0, a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7);
                store_pair_sp!(1, m1, l1, a1_0, a1_1, a1_2, a1_3, a1_4, a1_5, a1_6, a1_7);
                store_pair_sp!(2, m2, l2, a2_0, a2_1, a2_2, a2_3, a2_4, a2_5, a2_6, a2_7);
            } else {
                // Empty chunk (`v_begin >= v_end_max`, CTA-uniform): skip Q loads & 24 KB `d_attn_part`
                // zero stores (`merge_quad4_verify` skips all chunks with `partl == 0.0`).
                let (lane_e_u, warp_e_u) = s7e_fresh_lane_warp();
                if lane_e_u == 0 {
                    let warp_e = warp_e_u as usize;
                    let dt_e = s7e_ld_shared_u64(sh_s + S7E_VM_DT);
                    let meta_e = s7e_ld_shared_u32(sh_s + S7E_VM_META);
                    let r0_live_e = s7e_ld_shared_u32(sh_s + S7E_VM_R0LIVE);
                    let nc_c_e = s7e_ld_shared_u32(sh_s + S7E_VM_NCHUNKS_C);
                    let kvh_e = ((meta_e >> 6) & 1) as usize;
                    let r0_e = (r0_live_e & 0xF) as usize;
                    let live_e = (r0_live_e >> 4) as usize;
                    let n_chunks_e = (nc_c_e & 0xFF) as usize;
                    let c_e = (nc_c_e >> 8) as usize;
                    let dtb = dt_e as *const u64;
                    let partm = mg_ptr(dtb, MG_D_ATTN_PARTM as usize) as *mut f32;
                    let partl = mg_ptr(dtb, MG_D_ATTN_PARTL as usize) as *mut f32;
                    let pair0 = warp_e * 3;
                    let mut k = 0usize;
                    while k < 3 {
                        let pr = pair0 + k;
                        let r = r0_e + (pr & 1);
                        if r < live_e {
                            let h = kvh_e * 12 + (pr >> 1);
                            let idx = (r * 24 + h) * n_chunks_e + c_e;
                            *partm.add(idx) = -1e30f32;
                            *partl.add(idx) = 0.0f32;
                        }
                        k += 1;
                    }
                }
            }
        }

        thread::sync_threads();
        dt_u = s7e_ld_shared_u64(sh_s + S7E_VM_DT);
        args_u = s7e_ld_shared_u64(sh_s + S7E_VM_ARGS);
        meta_u = s7e_ld_shared_u32(sh_s + S7E_VM_META);
        let (l_end, w_end) = s7e_fresh_lane_warp();
        tid_u = (w_end << 5) | l_end;
    }

    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") tid_u,
        inout("+r") meta_u,
        clobber("memory"),
    );

    let kvh_u = (meta_u >> 6) & 1;
    let live_rows_u = (meta_u >> 7) & 0xF;
    let lx_u = (meta_u >> 19) & 0xFF;
    let n_sweep_c = if live_rows_u <= 2 {
        HALF_CTAS >> 1
    } else {
        HALF_CTAS
    };
    let qsa_ctr = arg_u64(args_u, S7C_PQ_CTR) as *mut u32;
    let b_base = S7E_GQA_VER_CTR_BASE + (kvh_u as usize) * 4;
    let c_prep = qsa_ctr.add((b_base + 0) * 16 + 1);
    let c_sweep = qsa_ctr.add((b_base + 1) * 16 + 1);
    let c_ready = qsa_ctr.add((b_base + 2) * 16 + 1);
    let c_merge = qsa_ctr.add((b_base + 3) * 16 + 1);

    if tid_u == 0 {
        let old = s7_atom_release_gpu_add_u32(c_sweep, 1);
        if old == n_sweep_c - 1 {
            ptx_asm!(
                "fence.acquire.gpu; st.global.u32 [%0], 0; st.global.u32 [%1], 0;",
                in("l") c_prep,
                in("l") c_sweep,
                clobber("memory"),
            );
            s7_st_release_gpu_u32(c_ready, 1);
        }
    }

    if lx_u < 24 {
        if tid_u == 0 {
            while s7_ld_relaxed_gpu_u32(c_ready) == 0 {}
        }
        ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
        let cx_m = Ctx {
            bx: 0,
            tid: tid_u as usize,
            dt: dt_u,
            wt: 1,
            args: args_u,
            aux: 0,
        };
        let h_loc_u = lx_u >> 1;
        let r_blk_u = lx_u & 1;
        let h_u = kvh_u * 12 + h_loc_u;
        if live_rows_u <= 4 {
            let r0_m = r_blk_u << 1;
            let n_chunks_m = HALF_CTAS >> 1;
            super::fused_st_attn_merge::merge_quad4_verify_cap::<2>(
                &cx_m,
                dt_u,
                args_u,
                tid_u,
                h_u,
                r0_m,
                live_rows_u,
                n_chunks_m,
            );
            let ostride_bytes = arg_u64(args_u, S7C_PM_OUTSTRIDE) * 4;
            let z_r0 = 4 + (r_blk_u << 1);
            let mut jz = 0u32;
            while jz < 2 {
                let out_row = cx_m.ap_row::<f32>(S7C_PM_OUT, z_r0 + jz, ostride_bytes);
                *out_row.add((h_u as usize) * 256 + tid_u as usize) = 0.0f32;
                jz += 1;
            }
        } else {
            let r0_u = r_blk_u << 2;
            if r0_u < live_rows_u {
                super::fused_st_attn_merge::merge_quad4_verify(
                    &cx_m,
                    dt_u,
                    args_u,
                    tid_u,
                    h_u,
                    r0_u,
                    live_rows_u,
                    S7E_GQA_CHUNKS,
                );
            } else {
                let ostride_bytes = arg_u64(args_u, S7C_PM_OUTSTRIDE) * 4;
                let mut j = 0u32;
                while j < 4 {
                    let out_row = cx_m.ap_row::<f32>(S7C_PM_OUT, r0_u + j, ostride_bytes);
                    *out_row.add((h_u as usize) * 256 + tid_u as usize) = 0.0f32;
                    j += 1;
                }
            }
        }
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        if tid_u == 0 {
            let m_old = s7_atom_release_gpu_add_u32(c_merge, 1);
            if m_old == 23 {
                ptx_asm!(
                    "fence.acquire.gpu; st.global.u32 [%0], 0; st.global.u32 [%1], 0;",
                    in("l") c_merge,
                    in("l") c_ready,
                    clobber("memory"),
                );
                s7_red_release_gpu_add_u32(s7c_ver_half_ctr_ptr(dt_u, kvh_u), 96);
            }
        }
    }
}

/// Self-contained verify sparse descriptor guard with opaque entry fence (eliminates `qi * 8`
/// `STL.64 [R1]` CSE spill across `run_s7c_f4_prep_attn_verify_half` branches).
#[inline(always)]
unsafe fn idx_can_sparse_ver(mut args_u: u64, mut l_u: u32) -> bool {
    ptx_asm!("", inout("+l") args_u, inout("+r") l_u, clobber("memory"));
    let maxp = arg_u64(args_u, PP_MAXP) as usize;
    let pagetbl = arg_u64(args_u, PP_PAGETBL);
    let si_cbase = arg_u64(args_u, PP_SICBASE) as usize;
    if (maxp & 3) != 0 || (pagetbl == 0 && (si_cbase & 3) != 0) {
        return false;
    }
    let qi = ((l_u + 1) / 4 - 1) as usize;
    let w_tab = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_QK_W_TAB) as *const u64;
    let s_tab = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_QK_S_TAB) as *const u64;
    let qn_tab = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_QN_TAB) as *const u64;
    let kn_tab = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_KN_TAB) as *const u64;
    !w_tab.is_null()
        && !s_tab.is_null()
        && !qn_tab.is_null()
        && !kn_tab.is_null()
        && *w_tab.add(qi) != 0
        && *s_tab.add(qi) != 0
        && *qn_tab.add(qi) != 0
        && *kn_tab.add(qi) != 0
        && arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_KCACHE) != 0
        && arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_TAIL) != 0
        && arg_u64(args_u, PQ_X_SLOT) != 0
        && arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_Q_RAW) != 0
        && arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_K_RAW) != 0
        && arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_SCORES) != 0
        && arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_CAND_A) != 0
        && arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_CAND_B) != 0
        && arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_BLOCK_IDS) != 0
        && arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_COUNTS) != 0
        && arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_SUB_DONE) != 0
        && arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_SUB_GRP) != 0
}

/// Sparse-verify TC Indexer eligibility helper (`qsa_s7c_f4_ver_tc_core` == `s7e_sparse_ver_driver`):
/// returns `true` iff `n_pos_0 >= SPARSE_DECODE_MIN_NPOS`, `AP_IDX_FLAGS` bits `0..2 == 3`,
/// `idx_can_sparse_ver(args, l)` holds, and `qsa_index_qk` weight/scale alignment (`32 B`/`4 B`)
/// matches native MXFP8 Tensor Core loads.
#[inline(always)]
pub(crate) unsafe fn idx_can_sparse_ver_tc(mut args_u: u64, mut l_u: u32) -> bool {
    ptx_asm!("", inout("+l") args_u, inout("+r") l_u, clobber("memory"));
    let prefix_u = arg_u64(args_u, PP_PREFIX) as u32;
    let n_pos_0 = (prefix_u + 1) as usize;
    if n_pos_0 < SPARSE_DECODE_MIN_NPOS
        || (arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_FLAGS) & 3) != 3
        || !idx_can_sparse_ver(args_u, l_u)
    {
        return false;
    }
    let qi = ((l_u + 1) / 4 - 1) as usize;
    let w_qk =
        *(arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_QK_W_TAB) as *const u64).add(qi);
    let s_qk =
        *(arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_QK_S_TAB) as *const u64).add(qi);
    (w_qk & 31) == 0 && (s_qk & 3) == 0
}

/// Self-contained 8-CTA parallel dense verify incremental K-cache update (`n_pos_0 <= 2051` or
/// `AKS_QSA_SPARSE_DECODE=0`): runs on `kvh == 0, lx in 180..188` (100% idle on `short_65` where
/// `lx < 24`, running concurrently with dense attention while leaving 56 more idle CTAs free for
/// `out_proj` preload), using 0-inner-barrier `idx_project_k_8cta` (4-tok batched weight walk) +
/// self-resetting `d_qsa_ctr[S7E_IDX_K_VER_CTR]` (`old == 7`) where the 8th arriver runs
/// `fence.acquire.gpu` + 1-warp `idx_commit_k_rows_warp`. `kmeta_u` packs `(l: u6, sub_bx: u6, live_rows: u4, tid: u8)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn idx_dense_kcache_update_ver_8(
    mut args_u: u64,
    mut prefix_u: u32,
    mut kmeta_u: u32,
    mut sh_u: u64,
) {
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") prefix_u,
        inout("+r") kmeta_u,
        inout("+l") sh_u,
        clobber("memory"),
    );
    let maxp = arg_u64(args_u, PP_MAXP) as usize;
    let pagetbl = arg_u64(args_u, PP_PAGETBL) as *const u32;
    let si_cbase_raw = arg_u64(args_u, PP_SICBASE) as usize;
    let w_tab = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_QK_W_TAB) as *const u64;
    let s_tab = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_QK_S_TAB) as *const u64;
    let kn_tab = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_KN_TAB) as *const u64;
    let kcache = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_KCACHE) as *mut u8;
    let tail_buf = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_TAIL) as *mut u16;
    let x_cur = arg_u64(args_u, PQ_X_SLOT);
    let k_raw_u = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_K_RAW);
    if (maxp & 3) == 0
        && (!pagetbl.is_null() || (si_cbase_raw & 3) == 0)
        && !w_tab.is_null()
        && !s_tab.is_null()
        && !kn_tab.is_null()
        && !kcache.is_null()
        && !tail_buf.is_null()
        && x_cur != 0
        && k_raw_u != 0
    {
        let l_u = kmeta_u & 0x3F;
        let sub_bx = (kmeta_u >> 6) & 0x3F;
        let live_rows_u = (kmeta_u >> 12) & 0xF;
        let tid_u = (kmeta_u >> 16) & 0xFF;
        let qi = ((l_u + 1) / 4 - 1) as usize;
        let w_qk = *w_tab.add(qi);
        let s_qk = *s_tab.add(qi);
        let kn = *kn_tab.add(qi) as *const u16;
        if w_qk != 0 && s_qk != 0 && !kn.is_null() {
            super::fused_st_qsa_prep::idx_project_k_8cta(
                w_qk,
                s_qk,
                x_cur,
                k_raw_u,
                live_rows_u,
                sub_bx,
                tid_u,
            );
            if tid_u == 0 {
                let c_kdone = (arg_u64(args_u, S7C_PQ_CTR) as *mut u32)
                    .add(S7E_IDX_K_VER_CTR * 16 + 1);
                let old = s7_atom_release_gpu_add_u32(c_kdone, 1);
                let last: u32 = if old == 7 {
                    ptx_asm!(
                        "fence.acquire.gpu; st.global.u32 [%0], 0;",
                        in("l") c_kdone,
                        clobber("memory"),
                    );
                    1u32
                } else {
                    0u32
                };
                *(sh_u as *mut u32) = last;
            }
            thread::sync_threads();
            if *(sh_u as *const u32) != 0 && tid_u < 32 {
                ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                let si_v = arg_u64(args_u, PP_SI) as usize;
                let agents_v = arg_u64(args_u, PP_AGENTS) as usize;
                let (pagetbl_si_v, si_cbase_v) = if pagetbl.is_null() {
                    (core::ptr::null(), si_cbase_raw)
                } else {
                    let mp_v = arg_u64(args_u, PP_MAX_PAGES) as usize;
                    (pagetbl.add(si_v * mp_v), 0usize)
                };
                let stage_buf =
                    arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_VERIFY_STAGE) as *mut u16;
                let tail_sess = tail_buf.add((qi * agents_v + si_v) * 3 * 128);
                let stage_sess = if stage_buf.is_null() {
                    core::ptr::null_mut()
                } else {
                    stage_buf.add(
                        (qi * agents_v + si_v)
                            * super::fused_st_qsa_prep::IDX_VERIFY_STAGE_U16_PER_ENTRY,
                    )
                };
                super::fused_st_qsa_prep::idx_commit_k_rows_warp(
                    k_raw_u as *const f32,
                    kn,
                    kcache,
                    tail_sess,
                    stage_sess,
                    pagetbl_si_v,
                    si_cbase_v,
                    qi,
                    maxp >> 2,
                    prefix_u as usize,
                    live_rows_u as usize,
                    true,
                    tid_u as usize,
                );
            }
            thread::sync_threads();
        }
    }
    ptx_asm!("", clobber("memory"));
}

/// All-376-CTA Sparse IndexShare Verify driver (`prefix + 1 > 2051` when `AKS_QSA_SPARSE_DECODE != "0"`):
/// Phase I (`idx_project_qk_grid`: `1` anchor Q + `live_rows` K) -> `sub_bar #1` -> Phase II
/// (376-CTA `idx_score_anchor_376` + `sub_bar #2` when `n_blocks > 512`) -> Phase III
/// (`idx_select_top512_376` on `bx == 0` overlapped with 24-CTA Q prep on `bx = 349..373` +
/// 2-CTA KV persist on `bx = 373..375` + `idx_commit` on `bx = 375`) -> Phase IV
/// (`s7e_sparse_ver_hb12_body`, `half_ctr += 96`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn s7e_sparse_ver_driver(
    mut dt_u: u64,
    mut args_u: u64,
    mut tid_u: u32,
    mut prefix_u: u32,
    mut meta_u: u32,
    idx_fused_done: bool,
) {
    const HALF_CTAS: u32 = (FUSED_CTAS / 2) as u32;
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") tid_u,
        inout("+r") prefix_u,
        inout("+r") meta_u,
        clobber("memory"),
    );

    // Phase I: IndexShare `r = 0` Q (512 rows) + all `0..live_rows` K (128 rows) from `b.cur`
    // (already completed inside `qsa_s7c_f4_ver_tc_core` 2-tile CTAs when `idx_fused_done`).
    {
        let l_u = meta_u & 0x3F;
        let kvh_u = (meta_u >> 6) & 1;
        let live_rows_u = (meta_u >> 7) & 0xF;
        let lx_u = (meta_u >> 19) & 0xFF;
        let bx_u = kvh_u * HALF_CTAS + lx_u;
        if !idx_fused_done {
            let qi_u = ((l_u + 1) / 4 - 1) as usize;
            let cx0 = Ctx {
                bx: bx_u as usize,
                tid: tid_u as usize,
                dt: dt_u,
                wt: 1,
                args: args_u,
                aux: 0,
            };
            let w_tab =
                arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_QK_W_TAB) as *const u64;
            let s_tab =
                arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_QK_S_TAB) as *const u64;
            let w_qk = *w_tab.add(qi_u);
            let s_qk = *s_tab.add(qi_u);
            let b_cur = arg_u64(args_u, PQ_X_SLOT);
            let q_raw = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_Q_RAW);
            let k_raw = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_K_RAW);
            super::fused_st_qsa_prep::idx_project_qk_grid(
                w_qk,
                s_qk,
                b_cur,
                q_raw,
                k_raw,
                1,
                live_rows_u,
                bx_u,
                tid_u,
                cx0.sh_f32(0) as u64,
            );
            if (prefix_u >> 2) > 2048 && bx_u < 17 {
                let cand_a =
                    arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_CAND_A) as *mut u32;
                let idx = (bx_u as usize) * 256 + (tid_u as usize);
                if idx < 4128 {
                    *cand_a.add(idx) = 0;
                }
            }
        }
        let sub_done = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_SUB_DONE) as *mut u64;
        let sub_grp = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_SUB_GRP) as *mut u64;
        let mut dummy_t = 0u64;
        super::fused::sub_bar_sync(bx_u as usize, tid_u as usize, sub_done, sub_grp, &mut dummy_t);
    }

    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") tid_u,
        inout("+r") prefix_u,
        inout("+r") meta_u,
        clobber("memory"),
    );

    // Phase II: 376-CTA anchor scoring over `d_idx_k_cache[0..prefix/4]`, then `sub_bar #2`
    // (only when `n_blocks > 512`).
    {
        let l_u = meta_u & 0x3F;
        let kvh_u = (meta_u >> 6) & 1;
        let lx_u = (meta_u >> 19) & 0xFF;
        let bx_u = kvh_u * HALF_CTAS + lx_u;
        let n_blocks_u = prefix_u >> 2;
        if n_blocks_u > IDX_TOP_K {
            let qi_u = (l_u + 1) / 4 - 1;
            let cx2 = Ctx {
                bx: bx_u as usize,
                tid: tid_u as usize,
                dt: dt_u,
                wt: 1,
                args: args_u,
                aux: 0,
            };
            let maxp = arg_u64(args_u, PP_MAXP);
            let pagetbl = arg_u64(args_u, PP_PAGETBL) as *const u32;
            let (pagetbl_si_u, si_cbase_u) = if pagetbl.is_null() {
                (0u64, arg_u64(args_u, PP_SICBASE))
            } else {
                let si = arg_u64(args_u, PP_SI) as usize;
                let max_pages = arg_u64(args_u, PP_MAX_PAGES) as usize;
                (pagetbl.add(si * max_pages) as u64, 0u64)
            };
            let q_raw = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_Q_RAW);
            idx_score_anchor_376::<true>(
                args_u,
                cx2.sh_f32(0) as u64,
                bx_u,
                tid_u,
                qi_u,
                prefix_u,
                n_blocks_u,
                q_raw,
                maxp,
                pagetbl_si_u,
                si_cbase_u,
            );
            let sub_done = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_SUB_DONE) as *mut u64;
            let sub_grp = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_SUB_GRP) as *mut u64;
            let mut dummy_t = 0u64;
            super::fused::sub_bar_sync(bx_u as usize, tid_u as usize, sub_done, sub_grp, &mut dummy_t);
        }
    }

    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") tid_u,
        inout("+r") prefix_u,
        inout("+r") meta_u,
        clobber("memory"),
    );

    // Phase IIIa (overlapped with Phase IIIb `lvl = 0` on `bx < 64`):
    // 24 CTAs `349..373` prep Q, 2 CTAs `373..375` persist KV, CTA `375` warp 0 commits `Idx_K`.
    // Published globally by `idx_select_top512_376`'s L0 `sub_bar_sync` (`0` extra barriers).
    {
        let l_u = meta_u & 0x3F;
        let kvh_u = (meta_u >> 6) & 1;
        let live_rows_u = (meta_u >> 7) & 0xF;
        let lx_u = (meta_u >> 19) & 0xFF;
        let bx_u = kvh_u * HALF_CTAS + lx_u;
        if bx_u >= 349 {
            let qi_u = ((l_u + 1) / 4 - 1) as usize;
            let cx2 = Ctx {
                bx: bx_u as usize,
                tid: tid_u as usize,
                dt: dt_u,
                wt: 1,
                args: args_u,
                aux: 0,
            };
            let warp_id = tid_u >> 5;
            let lane_u = tid_u & 31;

            if bx_u < 373 {
                if warp_id < live_rows_u {
                    let r = warp_id;
                    let h = (bx_u - 349) as usize;
                    let qn_tab = arg_u64(args_u, S7C_P_QNTAB) as *const u64;
                    let qn = *qn_tab.add(qi_u) as *const f32;
                    let qf_row = (arg_u64(args_u, S7C_P_QF) + (r as u64) * 49152) as *mut f32;
                    let posbank = arg_u64(args_u, S7C_P_POSBANK) as *const i32;
                    let pos_r = super::fused_st_qsa_prep::tree2_rope_pos(args_u, posbank, r);
                    let qsm_w = cx2.sh_f32((warp_id as usize) * 256);
                    super::fused_st_qsa_prep::q_prep_to_qsm_warp(
                        qf_row.add(h * 512),
                        qn,
                        qsm_w,
                        pos_r,
                        lane_u,
                    );
                    ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
                    let (q0, q1, q2, q3, q4, q5, q6, q7) =
                        s7e_read_qsm_swizzled(qsm_w, lane_u as usize);
                    let q_dst = qf_row.add(h * 512 + (lane_u as usize) * 8);
                    s7e_st_v4_f32(q_dst, q0, q1, q2, q3);
                    s7e_st_v4_f32(q_dst.add(4), q4, q5, q6, q7);
                }
            } else if bx_u < 375 {
                if warp_id < 4 {
                    s7c_verify_pack_kv_new_sh(
                        &cx2,
                        dt_u,
                        args_u,
                        l_u,
                        bx_u - 373,
                        warp_id,
                        lane_u,
                        live_rows_u,
                        true,
                        u32::MAX,
                    );
                }
            } else if tid_u < 32 {
                let maxp = arg_u64(args_u, PP_MAXP) as usize;
                let pagetbl = arg_u64(args_u, PP_PAGETBL) as *const u32;
                let si = arg_u64(args_u, PP_SI) as usize;
                let agents = arg_u64(args_u, PP_AGENTS) as usize;
                let (pagetbl_si, si_cbase) = if pagetbl.is_null() {
                    (core::ptr::null(), arg_u64(args_u, PP_SICBASE) as usize)
                } else {
                    let max_pages = arg_u64(args_u, PP_MAX_PAGES) as usize;
                    (pagetbl.add(si * max_pages), 0usize)
                };
                let k_raw = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_K_RAW) as *const f32;
                let kn_tab = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_KN_TAB) as *const u64;
                let kn = *kn_tab.add(qi_u) as *const u16;
                let kcache = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_KCACHE) as *mut u8;
                let tail_buf = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_TAIL) as *mut u16;
                let stage_buf =
                    arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_VERIFY_STAGE) as *mut u16;
                let tail_sess = tail_buf.add((qi_u * agents + si) * 3 * 128);
                let stage_sess = if stage_buf.is_null() {
                    core::ptr::null_mut()
                } else {
                    stage_buf.add(
                        (qi_u * agents + si)
                            * super::fused_st_qsa_prep::IDX_VERIFY_STAGE_U16_PER_ENTRY,
                    )
                };
                super::fused_st_qsa_prep::idx_commit_k_rows_warp(
                    k_raw,
                    kn,
                    kcache,
                    tail_sess,
                    stage_sess,
                    pagetbl_si,
                    si_cbase,
                    qi_u,
                    maxp >> 2,
                    prefix_u as usize,
                    live_rows_u as usize,
                    true,
                    tid_u as usize,
                );
            }
        }
    }

    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") tid_u,
        inout("+r") prefix_u,
        inout("+r") meta_u,
        clobber("memory"),
    );

    // Phase IIIb: Deterministic Top-512 selection (`out_ids`, `out_cnt`, prepped Q, global KV,
    // and `Idx_K` all globally visible on exit via `idx_select_top512_376`'s `sub_bar_sync`).
    {
        let kvh_u = (meta_u >> 6) & 1;
        let lx_u = (meta_u >> 19) & 0xFF;
        let bx_u = kvh_u * HALF_CTAS + lx_u;
        let cx3 = Ctx {
            bx: bx_u as usize,
            tid: tid_u as usize,
            dt: dt_u,
            wt: 1,
            args: args_u,
            aux: 0,
        };
        let out_ids = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_BLOCK_IDS);
        let out_cnt = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_COUNTS);
        idx_select_top512_376::<true>(
            args_u,
            cx3.sh_f32(0) as u64,
            bx_u,
            tid_u,
            prefix_u >> 2,
            out_ids,
            out_cnt,
        );
    }

    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") tid_u,
        inout("+r") prefix_u,
        inout("+r") meta_u,
        clobber("memory"),
    );

    // Phase IV: All 376 CTAs run sparse `HB = 12` verify sweep + merge (`half_ctr += 96`).
    s7e_sparse_ver_hb12_body(dt_u, args_u, tid_u, prefix_u, meta_u);
}

/// Stage-7E Regime-3 boundary (`!uniform_chunks`) 1-row x 12-head GQA `HB = 12` helper for rows
/// with `n_pos_r = prefix + r + 1 >= 2048`: reuses the exact `s7e_gqa_hb12_sweep_h2` consumer
/// sweep (strict `0`-ULP parity with Plain Decode `n_pos >= 2048`), packs CTA-local `0..=r` new KV
/// into `SH_BDRY_KV` (`8 * 416 = 3,328 B`, zero inter-row race when straddling `2048`), persists
/// row `r` uniquely on the chunk owning `prefix + r`, and runs parallel 12-CTA `merge_row1_verify`
/// (`half_ctr += 12`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn s7e_gqa_ver_row1_boundary_body(
    mut dt_u: u64,
    mut args_u: u64,
    mut tid_u: u32,
    mut l_u: u32,
    mut kvh_u: u32,
    mut lx_u: u32,
    mut r_u: u32,
    mut prefix_u: u32,
) {
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") kvh_u,
        inout("+r") lx_u,
        inout("+r") r_u,
        inout("+r") prefix_u,
        clobber("memory"),
    );

    let cx = Ctx {
        bx: 0,
        tid: tid_u as usize,
        dt: dt_u,
        wt: 1,
        args: args_u,
        aux: 0,
    };
    let c_u = lx_u;
    let n_pos_r = prefix_u + r_u + 1;
    let per_r = s7e_gqa_per(n_pos_r);
    let begin: u32 = c_u * per_r;
    let end: u32 = if begin + per_r < n_pos_r {
        begin + per_r
    } else {
        n_pos_r
    };
    let warp_id = (tid_u >> 5) as usize;
    let lane_u = tid_u & 31;
    let lane = lane_u as usize;

    if warp_id >= 6 {
        let dtb = dt_u as *const u64;
        let qidx = ((l_u + 1) / 4 - 1) as usize;
        let maxp = arg_u64(args_u, PP_MAXP) as usize;
        let pagetbl = arg_u64(args_u, PP_PAGETBL) as *const u32;
        let (pagetbl_si, layer_cbase) = if pagetbl.is_null() {
            let si_cbase = arg_u64(args_u, PP_SICBASE) as usize;
            (core::ptr::null(), qidx * maxp + si_cbase)
        } else {
            let si = arg_u64(args_u, PP_SI) as usize;
            let max_pages = arg_u64(args_u, PP_MAX_PAGES) as usize;
            (pagetbl.add(si * max_pages), qidx * maxp)
        };
        let kc = (mg_ptr(dtb, super::qsa_kv::MG_D_KCODE as usize) as *mut u8)
            .add(layer_cbase * 512 + (kvh_u as usize) * 256);
        let ks = (mg_ptr(dtb, super::qsa_kv::MG_D_KSCALE as usize) as *mut u8)
            .add(layer_cbase * 4 + (kvh_u as usize) * 2);
        let vc = (mg_ptr(dtb, super::qsa_kv::MG_D_VCODE as usize) as *mut u8)
            .add(layer_cbase * 256 + (kvh_u as usize) * 128);
        let vs = (mg_ptr(dtb, super::qsa_kv::MG_D_VSCALE as usize) as *mut u8)
            .add(layer_cbase * 32 + (kvh_u as usize) * 16);

        let chunk_has_new = begin < end && end > prefix_u;
        let write_kv = (prefix_u + r_u) >= begin && (prefix_u + r_u) < end;
        if chunk_has_new || write_kv {
            let kn_tab = arg_u64(args_u, S7C_P_KNTAB) as *const u64;
            let kn = *kn_tab.add(qidx) as *const f32;
            let posbank = arg_u64(args_u, S7C_P_POSBANK) as *const i32;
            let mut t = 0u32;
            while t <= r_u {
                let write_this = write_kv && t == r_u;
                let slot_pos = (*posbank.add((t as usize) * 2)) as u32;
                let rope_pos = super::fused_st_qsa_prep::tree2_rope_pos(args_u, posbank, t);
                let row_u32 =
                    cx.sh_f32(S7E_GQA_SH_BDRY_KV + (t as usize) * 104) as *mut u32;
                let row_u8 = row_u32 as *mut u8;
                let dp_w = if write_this {
                    kv_phys_slot(slot_pos as usize, pagetbl_si)
                } else {
                    0usize
                };
                if warp_id == 6 {
                    let kv_src = (arg_u64(args_u, S7C_P_KV) + (t as u64) * 2048) as *const f32;
                    let ks_tmp = cx.sh_f32(S7E_GQA_SH_BDRY_KS_TMP) as *mut u32;
                    super::fused_st_qsa_prep::k_stage_pack_warp(
                        kv_src.add((kvh_u as usize) * 256),
                        kn,
                        cx.sh_f32(1536),
                        row_u32,
                        ks_tmp,
                        if write_this { kc.add(dp_w * 512) } else { core::ptr::null_mut() },
                        if write_this { ks.add(dp_w * 4) } else { core::ptr::null_mut() },
                        write_this,
                        rope_pos,
                        lane_u,
                    );
                    ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
                    if lane < 2 {
                        *row_u8.add(400 + lane) = (*ks_tmp.add(lane)) as u8;
                    }
                } else {
                    let vv_src = (arg_u64(args_u, S7C_P_VV) + (t as u64) * 2048) as *const f32;
                    let vs_tmp = cx.sh_f32(S7E_GQA_SH_BDRY_VS_TMP) as *mut u32;
                    super::fused_st_qsa_prep::v_pack_warp(
                        vv_src.add((kvh_u as usize) * 256),
                        cx.sh_f32(1792),
                        row_u32.add(64),
                        vs_tmp,
                        if write_this { vc.add(dp_w * 256) } else { core::ptr::null_mut() },
                        if write_this { vs.add(dp_w * 32) } else { core::ptr::null_mut() },
                        write_this,
                        lane_u,
                    );
                    ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
                    if lane < 16 {
                        *row_u8.add(384 + lane) = (*vs_tmp.add(lane)) as u8;
                    }
                }
                t += 1;
            }
        }
        thread::sync_threads();

        if begin < end {
            let tile0 = cx.sh_f32(0) as *mut u8;
            let tile1 = tile0.add(S7E_GQA_BUF_BYTES);
            let bdry_sh_c = cx.sh_f32(S7E_GQA_SH_BDRY_KV) as *const u32;
            let loc_s = if chunk_has_new { prefix_u } else { u32::MAX };
            let loc_e = if chunk_has_new { n_pos_r } else { 0u32 };
            let pw = warp_id - 6;

            let lp0 = begin >> 9;
            let pe0 = ((lp0 + 1) << 9).min(end);
            let tp0 = (pe0 - begin).min(S7E_GQA_STEP as u32);
            let mut cached_lp = lp0;
            let mut cached_phys_base: usize = if pagetbl_si.is_null() {
                (lp0 as usize) << 9
            } else {
                let pp = *pagetbl_si.add(lp0 as usize);
                if pp == u32::MAX {
                    ptx_asm!("trap;");
                }
                (pp as usize) * 512
            };
            s7e_gqa_stage_tile_2w(
                tile0,
                kc as *const u8,
                ks as *const u8,
                vc as *const u8,
                vs as *const u8,
                cached_phys_base,
                (begin & 511) as usize,
                begin,
                end,
                tp0 as usize,
                bdry_sh_c,
                loc_s,
                loc_e,
                pw,
                lane,
            );
            thread::sync_threads();

            let mut p_next = begin + tp0;
            let mut buf = 0u32;
            while p_next < end {
                let lp_nxt = p_next >> 9;
                let pe_nxt = ((lp_nxt + 1) << 9).min(end);
                let tp_nxt = (pe_nxt - p_next).min(S7E_GQA_STEP as u32);
                let nxt_tile = if buf == 0 { tile1 } else { tile0 };
                if lp_nxt != cached_lp {
                    cached_lp = lp_nxt;
                    cached_phys_base = if pagetbl_si.is_null() {
                        (lp_nxt as usize) << 9
                    } else {
                        let pp = *pagetbl_si.add(lp_nxt as usize);
                        if pp == u32::MAX {
                            ptx_asm!("trap;");
                        }
                        (pp as usize) * 512
                    };
                }
                s7e_gqa_stage_tile_2w(
                    nxt_tile,
                    kc as *const u8,
                    ks as *const u8,
                    vc as *const u8,
                    vs as *const u8,
                    cached_phys_base,
                    (p_next & 511) as usize,
                    p_next,
                    end,
                    tp_nxt as usize,
                    bdry_sh_c,
                    loc_s,
                    loc_e,
                    pw,
                    lane,
                );
                thread::sync_threads();
                buf ^= 1;
                p_next += tp_nxt;
            }
        }
    } else {
        let qidx = ((l_u + 1) / 4 - 1) as usize;
        let qn_tab = arg_u64(args_u, S7C_P_QNTAB) as *const u64;
        let qn = *qn_tab.add(qidx) as *const f32;
        let qf_row = (arg_u64(args_u, S7C_P_QF) + (r_u as u64) * 49152) as *const f32;
        let posbank = arg_u64(args_u, S7C_P_POSBANK) as *const i32;
        let pos_r = super::fused_st_qsa_prep::tree2_rope_pos(args_u, posbank, r_u);
        let h0 = (kvh_u as usize) * 12 + warp_id * 2;
        let qsm_w = cx.sh_f32(warp_id * 256);

        super::fused_st_qsa_prep::q_prep_to_qsm_warp(
            qf_row.add(h0 * 512),
            qn,
            qsm_w,
            pos_r,
            lane_u,
        );
        ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        let (q0_0, q0_1, q0_2, q0_3, q0_4, q0_5, q0_6, q0_7) =
            s7e_read_qsm_swizzled(qsm_w, lane);

        super::fused_st_qsa_prep::q_prep_to_qsm_warp(
            qf_row.add((h0 + 1) * 512),
            qn,
            qsm_w,
            pos_r,
            lane_u,
        );
        ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        let (q1_0, q1_1, q1_2, q1_3, q1_4, q1_5, q1_6, q1_7) =
            s7e_read_qsm_swizzled(qsm_w, lane);
        thread::sync_threads();

        let mut m0 = -1e30f32;
        let mut l0 = 0.0f32;
        let (mut a0_0, mut a0_1, mut a0_2, mut a0_3, mut a0_4, mut a0_5, mut a0_6, mut a0_7) = (
            0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32,
        );
        let mut m1 = -1e30f32;
        let mut l1 = 0.0f32;
        let (mut a1_0, mut a1_1, mut a1_2, mut a1_3, mut a1_4, mut a1_5, mut a1_6, mut a1_7) = (
            0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32,
        );

        let row_tm = super::fused_st_qsa_prep::tree2_row_mask(args_u, r_u);
        if begin < end {
            let tile0 = cx.sh_f32(0) as *const u8;
            let tile1 = tile0.add(S7E_GQA_BUF_BYTES);
            let lp0 = begin >> 9;
            let pe0 = ((lp0 + 1) << 9).min(end);
            let mut p_cur = begin;
            let mut tp_cur = (pe0 - begin).min(S7E_GQA_STEP as u32);
            let mut p_next = begin + tp_cur;

            thread::sync_threads();

            let mut buf = 0u32;
            while p_next < end {
                let lp_nxt = p_next >> 9;
                let pe_nxt = ((lp_nxt + 1) << 9).min(end);
                let tp_nxt = (pe_nxt - p_next).min(S7E_GQA_STEP as u32);
                let cur_tile = if buf == 0 { tile0 } else { tile1 };
                if row_tm != 0 && p_cur + tp_cur > prefix_u {
                    s7e_gqa_hb12_sweep_h2::<true>(
                        cur_tile, tp_cur as usize, lane, p_cur, prefix_u, row_tm,
                        q0_0, q0_1, q0_2, q0_3, q0_4, q0_5, q0_6, q0_7,
                        q1_0, q1_1, q1_2, q1_3, q1_4, q1_5, q1_6, q1_7,
                        &mut m0, &mut l0, &mut a0_0, &mut a0_1, &mut a0_2, &mut a0_3,
                        &mut a0_4, &mut a0_5, &mut a0_6, &mut a0_7,
                        &mut m1, &mut l1, &mut a1_0, &mut a1_1, &mut a1_2, &mut a1_3,
                        &mut a1_4, &mut a1_5, &mut a1_6, &mut a1_7,
                    );
                } else {
                    s7e_gqa_hb12_sweep_h2::<false>(
                        cur_tile, tp_cur as usize, lane, 0, 0, 0,
                        q0_0, q0_1, q0_2, q0_3, q0_4, q0_5, q0_6, q0_7,
                        q1_0, q1_1, q1_2, q1_3, q1_4, q1_5, q1_6, q1_7,
                        &mut m0, &mut l0, &mut a0_0, &mut a0_1, &mut a0_2, &mut a0_3,
                        &mut a0_4, &mut a0_5, &mut a0_6, &mut a0_7,
                        &mut m1, &mut l1, &mut a1_0, &mut a1_1, &mut a1_2, &mut a1_3,
                        &mut a1_4, &mut a1_5, &mut a1_6, &mut a1_7,
                    );
                }
                thread::sync_threads();
                buf ^= 1;
                p_cur = p_next;
                tp_cur = tp_nxt;
                p_next += tp_nxt;
            }

            let cur_tile = if buf == 0 { tile0 } else { tile1 };
            if row_tm != 0 && p_cur + tp_cur > prefix_u {
                s7e_gqa_hb12_sweep_h2::<true>(
                    cur_tile, tp_cur as usize, lane, p_cur, prefix_u, row_tm,
                    q0_0, q0_1, q0_2, q0_3, q0_4, q0_5, q0_6, q0_7,
                    q1_0, q1_1, q1_2, q1_3, q1_4, q1_5, q1_6, q1_7,
                    &mut m0, &mut l0, &mut a0_0, &mut a0_1, &mut a0_2, &mut a0_3,
                    &mut a0_4, &mut a0_5, &mut a0_6, &mut a0_7,
                    &mut m1, &mut l1, &mut a1_0, &mut a1_1, &mut a1_2, &mut a1_3,
                    &mut a1_4, &mut a1_5, &mut a1_6, &mut a1_7,
                );
            } else {
                s7e_gqa_hb12_sweep_h2::<false>(
                    cur_tile, tp_cur as usize, lane, 0, 0, 0,
                    q0_0, q0_1, q0_2, q0_3, q0_4, q0_5, q0_6, q0_7,
                    q1_0, q1_1, q1_2, q1_3, q1_4, q1_5, q1_6, q1_7,
                    &mut m0, &mut l0, &mut a0_0, &mut a0_1, &mut a0_2, &mut a0_3,
                    &mut a0_4, &mut a0_5, &mut a0_6, &mut a0_7,
                    &mut m1, &mut l1, &mut a1_0, &mut a1_1, &mut a1_2, &mut a1_3,
                    &mut a1_4, &mut a1_5, &mut a1_6, &mut a1_7,
                );
            }
        }

        let dtb = dt_u as *const u64;
        let part = mg_ptr(dtb, MG_D_ATTN_PART as usize) as *mut f32;
        let partm = mg_ptr(dtb, MG_D_ATTN_PARTM as usize) as *mut f32;
        let partl = mg_ptr(dtb, MG_D_ATTN_PARTL as usize) as *mut f32;
        let idx0 = ((r_u as usize) * 24 + h0) * (S7C_BOUNDARY_STRIDE as usize) + (c_u as usize);
        let idx1 =
            ((r_u as usize) * 24 + h0 + 1) * (S7C_BOUNDARY_STRIDE as usize) + (c_u as usize);
        let p0 = part.add(idx0 * 256 + lane * 8);
        s7e_st_v4_f32(p0, a0_0, a0_1, a0_2, a0_3);
        s7e_st_v4_f32(p0.add(4), a0_4, a0_5, a0_6, a0_7);
        let p1 = part.add(idx1 * 256 + lane * 8);
        s7e_st_v4_f32(p1, a1_0, a1_1, a1_2, a1_3);
        s7e_st_v4_f32(p1.add(4), a1_4, a1_5, a1_6, a1_7);
        if lane == 0 {
            *partm.add(idx0) = m0;
            *partl.add(idx0) = l0;
            *partm.add(idx1) = m1;
            *partl.add(idx1) = l1;
        }
    }
    thread::sync_threads();

    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") tid_u,
        inout("+r") kvh_u,
        inout("+r") lx_u,
        inout("+r") r_u,
        clobber("memory"),
    );

    let qsa_ctr = arg_u64(args_u, S7C_PQ_CTR) as *mut u32;
    let b_base = S7E_GQA_BDRY_CTR_BASE + ((r_u as usize) * 2 + (kvh_u as usize)) * 3;
    let c_sweep = qsa_ctr.add((b_base + 0) * 16 + 1);
    let c_ready = qsa_ctr.add((b_base + 1) * 16 + 1);
    let c_merge = qsa_ctr.add((b_base + 2) * 16 + 1);

    if tid_u == 0 {
        let old = s7_atom_release_gpu_add_u32(c_sweep, 1);
        if old == S7E_GQA_CHUNKS - 1 {
            ptx_asm!(
                "fence.acquire.gpu; st.global.u32 [%0], 0;",
                in("l") c_sweep,
                clobber("memory"),
            );
            s7_st_release_gpu_u32(c_ready, 1);
        }
    }

    if lx_u < 12 {
        if tid_u == 0 {
            while s7_ld_relaxed_gpu_u32(c_ready) == 0 {}
        }
        ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
        let cx_m = Ctx {
            bx: 0,
            tid: tid_u as usize,
            dt: dt_u,
            wt: 1,
            args: args_u,
            aux: 0,
        };
        let h_u = kvh_u * 12 + lx_u;
        super::fused_st_attn_merge::merge_row1_verify(
            &cx_m,
            dt_u,
            args_u,
            tid_u,
            h_u,
            r_u,
            S7E_GQA_CHUNKS,
            S7C_BOUNDARY_STRIDE,
        );
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        if tid_u == 0 {
            let m_old = s7_atom_release_gpu_add_u32(c_merge, 1);
            if m_old == 11 {
                ptx_asm!(
                    "fence.acquire.gpu; st.global.u32 [%0], 0; st.global.u32 [%1], 0;",
                    in("l") c_merge,
                    in("l") c_ready,
                    clobber("memory"),
                );
                s7_red_release_gpu_add_u32(s7c_ver_half_ctr_ptr(dt_u, kvh_u), 12);
            }
        }
    }
}

/// Stage-7C `S7C-F4` Phase-2 `kvh`-localized Verify `qsa_prep + attn_part + attn_merge` entrypoint:
/// - Guarantees `half_ctr[kvh]` is incremented by EXACTLY `96` (`24 x +4` in Regimes 1/2/error,
///   `+96` in Stage-7E GQA uniform `n_pos >= 2048`, `8 x +12` in Regime 3) on every call,
///   matching Phase 3 `out_proj` `wait_tgt = gen_qsa * 96`.
/// - Idle CTAs in Regimes 1 & 2 (`lx >= 24 * chunks` for `< 2048`) bypass `kvh_ctr` straight
///   into Phase 3!
/// - All active CTAs execute CTA-wide `bar.sync 0, 256; fence.acquire.gpu;` after `kvh_ctr` spin.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn run_s7c_f4_prep_attn_verify_half(
    cx: &Ctx,
    l: u32,
    kvh: u32,
    lx: u32,
    half_ctr: *mut u32,
    idx_fused_done: bool,
) {
    let _ = half_ctr;
    const HALF_CTAS: u32 = (FUSED_CTAS / 2) as u32; // 188
    if (l & 3) != 3 || cx.is_barrier_walk() || cx.dt == 0 || cx.args == 0 {
        return;
    }
    let dtb = cx.dt as *const u64;
    let qidx_u = (l + 1) / 4 - 1;
    let maxp = cx.a64(PP_MAXP) as usize;
    let prefix = cx.a64(PP_PREFIX) as usize;
    let rows = cx.a64(PP_ROWS) as usize;
    let width = cx.a64(PP_WIDTH) as usize;
    let si_cbase = cx.a64(PP_SICBASE) as usize;
    let cslot = cx.a64(PP_CSLOT) as usize;
    let pagetbl = cx.ap::<u32>(PP_PAGETBL) as *const u32;
    let max_pages = cx.a64(PP_MAX_PAGES) as usize;
    let si = cx.a64(PP_SI) as usize;
    let agents = cx.a64(PP_AGENTS) as usize;
    let aux_lr = (cx.aux & 0xF) as usize;
    let live_rows = if aux_lr > 0 && aux_lr < rows {
        aux_lr
    } else {
        rows
    };
    let qn_tab = cx.ap::<u64>(S7C_P_QNTAB) as *const u64;
    let kn_tab = cx.ap::<u64>(S7C_P_KNTAB) as *const u64;
    let qsa_ctr = cx.ap::<u32>(S7C_PQ_CTR);
    let paged_ok =
        !pagetbl.is_null() && max_pages > 0 && cslot <= max_pages * 512 && maxp % 512 == 0;
    let seg_ok =
        pagetbl.is_null() && si_cbase == si * cslot && si_cbase + prefix + live_rows <= maxp;
    let mut bad = qidx_u >= 12
        || maxp == 0
        || width != VERIFY_W
        || rows == 0
        || rows > width
        || live_rows == 0
        || live_rows > VERIFY_W
        || agents == 0
        || si >= agents
        || cslot == 0
        || prefix + live_rows > cslot
        || (!paged_ok && !seg_ok)
        || qn_tab.is_null()
        || kn_tab.is_null()
        || qsa_ctr.is_null()
        || cx.a64(S7C_P_KV) == 0
        || cx.a64(S7C_P_VV) == 0
        || cx.a64(S7C_P_QF) == 0
        || cx.a64(S7C_P_POSBANK) == 0
        || cx.a64(S7C_PM_OUT) == 0
        || mg_ptr(dtb, super::qsa_kv::MG_D_KCODE as usize) == 0
        || mg_ptr(dtb, super::qsa_kv::MG_D_KSCALE as usize) == 0
        || mg_ptr(dtb, super::qsa_kv::MG_D_VCODE as usize) == 0
        || mg_ptr(dtb, super::qsa_kv::MG_D_VSCALE as usize) == 0
        || mg_ptr(dtb, MG_D_ATTN_PART as usize) == 0
        || mg_ptr(dtb, MG_D_ATTN_PARTM as usize) == 0
        || mg_ptr(dtb, MG_D_ATTN_PARTL as usize) == 0;
    if !bad {
        let qi = qidx_u as usize;
        if *qn_tab.add(qi) == 0 || *kn_tab.add(qi) == 0 {
            bad = true;
        }
    }
    if bad {
        zero_triggered(cx);
        if lx < 24 {
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            if cx.tid == 0 {
                s7_red_release_gpu_add_u32(s7c_ver_half_ctr_ptr(cx.dt, kvh), 4);
            }
        }
        return;
    }

    // Break 64-bit CSE of `prefix`, `live_rows`, and `prefix + live_rows` across `if bad` +
    // `zero_triggered(cx)` + `decode_attn_chunks(n_pos_0)` (eliminates the last 8 B `STL.64`/`LDL.64`
    // spill in `fused_verify` and `fused_spec_round` — freeing 6 GPRs across validation).
    let mut args_post = cx.args;
    let mut l_post = l;
    ptx_asm!("", inout("+l") args_post, inout("+r") l_post, clobber("memory"));
    let mut prefix_u = arg_u64(args_post, PP_PREFIX) as u32;
    let rows_u = arg_u64(args_post, PP_ROWS) as u32;
    let aux_lr_u = (cx.aux & 0xF) as u32;
    let live_rows_u = if aux_lr_u > 0 && aux_lr_u < rows_u {
        aux_lr_u
    } else {
        rows_u
    };
    let n_pos_0 = (prefix_u + 1) as usize;
    if n_pos_0 >= SPARSE_DECODE_MIN_NPOS
        && (arg_u64(args_post, super::fused_st_qsa_prep::AP_IDX_FLAGS) & 3) == 3
        && idx_can_sparse_ver(args_post, l_post)
    {
        let meta_sp = (l_post & 0x3F)
            | ((kvh & 1) << 6)
            | ((live_rows_u & 0xF) << 7)
            | ((S7E_GQA_CHUNKS & 0x7F) << 11)
            | (1u32 << 18)
            | ((lx & 0xFF) << 19)
            | (1u32 << 27);
        s7e_sparse_ver_driver(
            cx.dt,
            args_post,
            cx.tid as u32,
            prefix_u,
            meta_sp,
            idx_fused_done,
        );
        return;
    }

    // Keep `d_idx_k_cache` + `d_idx_verify_stage` warm on dense verify (`n_pos_0 <= 2051` or
    // `AKS_QSA_SPARSE_DECODE=0`) across 8 idle CTAs (`kvh == 0, lx in 180..188` — 8x less atomic
    // contention, 56 more CTAs free for `out_proj` preload, 0 extra barriers, 0 GPR leak).
    if kvh == 0 && lx >= 180 && (arg_u64(args_post, super::fused_st_qsa_prep::AP_IDX_FLAGS) & 2) != 0
    {
        let kmeta = (l_post & 0x3F)
            | (((lx - 180) & 0x3F) << 6)
            | ((live_rows_u & 0xF) << 12)
            | (((cx.tid as u32) & 0xFF) << 16);
        idx_dense_kcache_update_ver_8(args_post, prefix_u, kmeta, cx.sh_f32(0) as u64);
    }

    let gqa_0 = n_pos_0 >= S7E_GQA_MIN_NPOS;
    let c_0 = if gqa_0 {
        S7E_GQA_CHUNKS
    } else {
        decode_attn_chunks(n_pos_0) as u32
    };
    let per_0 = if gqa_0 {
        s7e_gqa_per(n_pos_0 as u32)
    } else {
        ((n_pos_0 as u32) + c_0 - 1) / c_0
    };
    let n_pos_last = (prefix_u + live_rows_u) as usize;
    let gqa_last = n_pos_last >= S7E_GQA_MIN_NPOS;
    let c_last = if gqa_last {
        S7E_GQA_CHUNKS
    } else {
        decode_attn_chunks(n_pos_last) as u32
    };
    let per_last = if gqa_last {
        s7e_gqa_per(n_pos_last as u32)
    } else {
        ((n_pos_last as u32) + c_last - 1) / c_last
    };
    let uniform_chunks = (gqa_0 == gqa_last) && (c_0 == c_last) && (per_0 == per_last);
    let active_attn = if uniform_chunks {
        if gqa_last {
            true
        } else {
            lx < 24 * c_last
        }
    } else {
        true
    };
    if !active_attn {
        return;
    }

    if cx.tid == 0 {
        // Reload verify counter base & generation locally inside `tid == 0` so neither spans
        // validation / sparse-verify / `decode_attn_chunks` -> eliminates `qsa_q:5169` / `L7642` spill.
        let (ctr_w, gen_w) = super::fused_st_qsa_q::s7c_reload_ver_ctr_gen(cx.dt);
        let qidx_w = (l_post + 1) / 4 - 1;
        let gen_qsa_w = gen_w.wrapping_sub(1).wrapping_mul(12).wrapping_add(qidx_w + 1);
        let kvh_ctr_w = (ctr_w + 3328 + (kvh as u64) * 128) as *const u32;
        let kvh_tgt_w = gen_qsa_w.wrapping_mul(HALF_CTAS);
        while (s7_ld_relaxed_gpu_u32(kvh_ctr_w).wrapping_sub(kvh_tgt_w) as i32) < 0 {}
    }
    ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));

    // Pack `(l, kvh, live_rows, chunks, uniform, lx, use_gqa)` into one 28-bit `u32` (`meta_u`) so
    // the Phase-2 outer loop carries only 10 GPRs instead of 18 (`kvh_ctr`/`kvh_tgt` already dead).
    const _: () = assert!(
        VERIFY_W <= 15
            && S7C_BOUNDARY_STRIDE <= 127
            && (FUSED_CTAS / 2) <= 255,
        "S7C meta_u bitfield widths drifted"
    );
    let mut dt_u = cx.dt;
    let mut args_u = args_post;
    let mut tid_u = cx.tid as u32;
    let mut meta_u = (l_post & 0x3F)
        | ((kvh & 1) << 6)
        | ((live_rows_u & 0xF) << 7)
        | ((c_last & 0x7F) << 11)
        | ((if uniform_chunks { 1u32 } else { 0u32 }) << 18)
        | ((lx & 0xFF) << 19)
        | ((if gqa_last { 1u32 } else { 0u32 }) << 27);
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") tid_u,
        inout("+r") prefix_u,
        inout("+r") meta_u,
        clobber("memory"),
    );

    if ((meta_u >> 18) & 1) != 0 {
        if ((meta_u >> 27) & 1) != 0 {
            // ---- Stage-7E Long-Context Full-GQA `HB = 12` (`n_pos >= 2048`, `1.0x` KV) ----
            s7e_gqa_ver_uniform_body(dt_u, args_u, tid_u, prefix_u, meta_u);
            return;
        }
        // ---- Regimes 1 & 2 (unified, `< 2048`): `24 * chunks` virtual CTAs/`kvh` ----
        ptx_asm!("", inout("+r") meta_u);
        let chunks_u = (meta_u >> 11) & 0x7F;
        let live_rows_q = (meta_u >> 7) & 0xF;
        let per_u = (prefix_u + live_rows_q + chunks_u - 1) / chunks_u;
        let total_v = 24 * chunks_u;
        let mut v_half = (meta_u >> 19) & 0xFF;
        while v_half < total_v {
            let hr = v_half % 24;
            let h_loc = hr >> 1;
            let r_blk = hr & 1;
            let r0 = r_blk << 2;
            let live_rows_u = (meta_u >> 7) & 0xF;
            if r0 < live_rows_u {
                s7c_verify_quad4_chunk_body(
                    dt_u, args_u, tid_u, v_half, prefix_u, per_u, meta_u,
                );
            } else if v_half < 24 {
                let kvh_u = (meta_u >> 6) & 1;
                let h = (kvh_u * 12 + h_loc) as usize;
                let ostride_bytes = arg_u64(args_u, S7C_PM_OUTSTRIDE) * 4;
                let lcx = Ctx {
                    bx: 0,
                    tid: tid_u as usize,
                    dt: dt_u,
                    wt: 1,
                    args: args_u,
                    aux: 0,
                };
                let mut j = 0u32;
                while j < 4 {
                    let out_row = lcx.ap_row::<f32>(S7C_PM_OUT, r0 + j, ostride_bytes);
                    *out_row.add(h * 256 + tid_u as usize) = 0.0f32;
                    j += 1;
                }
                ptx_asm!("bar.sync 0, 256;", clobber("memory"));
                if tid_u == 0 {
                    s7_red_release_gpu_add_u32(s7c_ver_half_ctr_ptr(dt_u, kvh_u), 4);
                }
            }
            v_half += HALF_CTAS;
        }
        return;
    }

    // ---- Regime 3: rare `!uniform_chunks` boundary step (`8` rows x `+12` = `96` total) ----
    let l_u = meta_u & 0x3F;
    let kvh_u = (meta_u >> 6) & 1;
    let live_rows_u = (meta_u >> 7) & 0xF;
    let lx_u = (meta_u >> 19) & 0xFF;
    let lcx = Ctx {
        bx: (kvh_u * HALF_CTAS + lx_u) as usize,
        tid: tid_u as usize,
        dt: dt_u,
        wt: 1,
        args: args_u,
        aux: 0,
    };
    let mut r = 0u32;
    while r < VERIFY_W as u32 {
        if r >= live_rows_u {
            if lx_u < 12 {
                let h = (kvh_u * 12 + lx_u) as usize;
                let ostride_bytes = arg_u64(args_u, S7C_PM_OUTSTRIDE) * 4;
                let out_row = lcx.ap_row::<f32>(S7C_PM_OUT, r, ostride_bytes);
                *out_row.add(h * 256 + tid_u as usize) = 0.0f32;
                ptx_asm!("bar.sync 0, 256;", clobber("memory"));
                if tid_u == 0 {
                    s7_red_release_gpu_add_u32(s7c_ver_half_ctr_ptr(dt_u, kvh_u), 1);
                }
            }
        } else if (prefix_u + r + 1) as usize >= S7E_GQA_MIN_NPOS {
            if lx_u < S7E_GQA_CHUNKS {
                s7e_gqa_ver_row1_boundary_body(
                    dt_u, args_u, tid_u, l_u, kvh_u, lx_u, r, prefix_u,
                );
            }
        } else {
            let c_r = decode_attn_chunks((prefix_u + r + 1) as usize) as u32;
            let total_vr = 12 * c_r;
            let mut v_half = lx_u;
            while v_half < total_vr {
                let h_loc = v_half % 12;
                let c = v_half / 12;
                s7c_verify_row1_boundary(
                    &lcx, dt_u, args_u, tid_u, l_u, kvh_u, h_loc, r, c, c_r, prefix_u,
                );
                v_half += HALF_CTAS;
            }
        }
        r += 1;
    }
}

// ===========================================================================
// PF13 — the w-row PREFILL / VERIFY twin: `run_pre`
// ===========================================================================
pub const PRE_W: usize = 16;
const VERIFY_W: usize = super::fused::VERIFY_W as usize;
const PRE_HB: usize = 4;
const PRE_R: usize = 4;
const PRE_PAIRS: usize = PRE_HB * PRE_R;
const PRE_KGRP: usize = 12 / PRE_HB;
const PRE_PW: usize = PRE_PAIRS / (BLOCK / 32);
const PRE_TP: usize = 29;
/// 16-byte-aligned staged bytes per position:
///   K[0..256], V[256..384], VS[384..400], KS[400..402], pad[402..416].
const PRE_TILE_BYTES: usize = 416;
const PRE_TILE_WORDS: usize = PRE_TILE_BYTES / 4;
/// (head, chunk) slots in `d_attn_part` (`24 * 1024 = 24,576` slots).
const PART_SLOTS: usize = 24 * 1024;

const _: () = assert!(PRE_PAIRS == PRE_PW * (BLOCK / 32) && PRE_W % PRE_R == 0);
const _: () = assert!(PRE_KGRP * PRE_HB == 12);
const _: () = assert!(
    PRE_TP * PRE_TILE_WORDS <= SH_F32,
    "prefill KV tile escaped the stage arena"
);
const _: () = assert!(PRE_TILE_BYTES % 16 == 0 && PRE_TILE_BYTES % 4 == 0);
const _: () = assert!(PRE_W * 24 * (PART_SLOTS / (PRE_W * 24)) == PART_SLOTS);

const BANK_PRE: usize = super::fused::P_ATTN_PART as usize * super::fused::ARG_STRIDE;
const PP_QROWS: usize = BANK_PRE + 0;
const PP_QSTRIDE: usize = BANK_PRE + 1;
const PP_MAXP: usize = BANK_PRE + 2;
pub(crate) const PP_PREFIX: usize = BANK_PRE + 3;
const PP_ROWS: usize = BANK_PRE + 4;
const PP_WIDTH: usize = BANK_PRE + 5;
const PP_CHUNKS: usize = BANK_PRE + 6;
const PP_SICBASE: usize = BANK_PRE + 7;
const PP_CSLOT: usize = BANK_PRE + 8;
const PP_PAGETBL: usize = BANK_PRE + 9;
const PP_MAX_PAGES: usize = BANK_PRE + 10;
const PP_SI: usize = BANK_PRE + 11;
const PP_AGENTS: usize = BANK_PRE + 12;
/// Wide-`W` Q3 Lightning Indexer & Q4 Dual-Mode K8V4 TC slots (`WIDE_W_ABI_CONTRACT.md` §2.2).
const PP_QFULL_GATE: usize = BANK_PRE + 13;
const PP_OUT_E4M3: usize = BANK_PRE + 14;
const PP_OUT_SC: usize = BANK_PRE + 15;
const PP_IDX_KCACHE: usize = BANK_PRE + 16;
const PP_IDX_Q_FP8: usize = BANK_PRE + 17;
const PP_IDX_SCORES: usize = BANK_PRE + 18;
const PP_IDX_BLOCK_IDS: usize = BANK_PRE + 21;
const PP_IDX_COUNTS: usize = BANK_PRE + 22;
const PP_IDX_KSCALE: usize = BANK_PRE + 23;
/// bit 0 = `sparse_enable`, bit 1 = `fused_epilogue_split1`, bit 2 = `hybrid_mxfp8_qk`.
const PP_FLAGS: usize = BANK_PRE + 24;
const PP_SUB_DONE: usize = BANK_PRE + 25;
const PP_SUB_GRP: usize = BANK_PRE + 26;

const PRE_W_MAX: usize = super::fused::PRE_W_MAX as usize;
const WIDE_SH_F32: usize = 6144;
const IDX_SCORE_SCALE: f32 = 0.08838834764831845f32; // 1 / sqrt(128)
const IDX_MAX_SCORES_F32: usize = 16_777_216; // 64 MiB
const IDX_TOP_K: u32 = 512;

const _: () = assert!(
    WIDE_SH_F32 <= super::fused::SH_F32
        && super::fused::ARENA_W_ATTN_PART.0 + super::fused::ARENA_W_ATTN_PART.1 >= WIDE_SH_F32
        && PP_QFULL_GATE == 3277
        && PP_SUB_GRP == 3290
        && PP_SUB_GRP < (super::fused::P_ATTN_PART as usize + 1) * super::fused::ARG_STRIDE
);

#[inline(always)]
unsafe fn cvt_rn_f16x2(even: f32, odd: f32) -> u32 {
    let out: u32;
    ptx_asm!(
        "cvt.rn.f16x2.f32 %0, %1, %2;",
        out("=r") out,
        in("f") odd,
        in("f") even,
    );
    out
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn mma_m16n8k16_f16(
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
    let mut r0 = *d0;
    let mut r1 = *d1;
    let mut r2 = *d2;
    let mut r3 = *d3;
    ptx_asm!(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};",
        inout("+f") r0,
        inout("+f") r1,
        inout("+f") r2,
        inout("+f") r3,
        in("r") a0,
        in("r") a1,
        in("r") a2,
        in("r") a3,
        in("r") b0,
        in("r") b1,
    );
    *d0 = r0;
    *d1 = r1;
    *d2 = r2;
    *d3 = r3;
}

#[inline(always)]
unsafe fn ld_global_cs_u16(ptr: *const u8) -> u16 {
    let out: u32;
    ptx_asm!(
        "ld.global.cs.u16 %0, [%1];",
        out("=r") out,
        in("l") ptr,
    );
    out as u16
}

/// Helper for Stage Q3a: load one `64 x 128` E4M3 K-block tile into `sh_s + sh_off`
/// via `cp.async.cg.16`, reloading cold metadata pointers from L1-cached `args_s`
/// so none of `(pagetbl_si, si_cbase, pool_blocks, idx_kcache)` live across the MMA loop.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn idx_load_k_tile(
    args_s: u64,
    sh_s: u64,
    sh_off: usize,
    kt_idx: u32,
    tblk_s: u32,
    tid_s: u32,
    l_s: u32,
) {
    let dst_buf = (sh_s as *mut u8).add(sh_off);
    let qi = ((l_s + 1) / 4 - 1) as usize;
    let pool_blocks = (arg_u64(args_s, PP_MAXP) as usize) >> 2;
    let si_cbase = arg_u64(args_s, PP_SICBASE) as usize;
    let pagetbl = arg_u64(args_s, PP_PAGETBL) as *const u32;
    let pagetbl_si = if pagetbl.is_null() {
        core::ptr::null()
    } else {
        let max_pages = arg_u64(args_s, PP_MAX_PAGES) as usize;
        let si = arg_u64(args_s, PP_SI) as usize;
        pagetbl.add(si * max_pages)
    };
    let idx_kcache = arg_u64(args_s, PP_IDX_KCACHE) as *const u8;
    let g0 = (kt_idx as usize) * 64;
    let tblk_z = tblk_s as usize;
    let tid = tid_s as usize;
    let mut vi = 0usize;
    while vi < 2 {
        let vec = vi * 256 + tid;
        let r = vec >> 3;
        let v = vec & 7;
        let g = g0 + r;
        let dp = dst_buf.add(r * 128 + (v ^ (r & 7)) * 16);
        if g < tblk_z {
            let phys_blk: usize = if pagetbl_si.is_null() {
                (si_cbase >> 2) + g
            } else {
                let pp = *pagetbl_si.add(g >> 7);
                if pp == u32::MAX {
                    ptx_asm!("trap;");
                }
                (pp as usize) * 128 + (g & 127)
            };
            let blk_off = qi * pool_blocks + phys_blk;
            cp_async16(dp, idx_kcache.add(blk_off * 128 + v * 16));
        } else {
            *(dp as *mut u64) = 0;
            *(dp.add(8) as *mut u64) = 0;
        }
        vi += 1;
    }
}

/// Stage Q3a: L2-windowed QSA Lightning Indexer score MMA (`Q_TILE=16` = 64 rows,
/// double-buffered `K_TILE=64`, exact `24,576 B` SMEM, full-rate `mxf8f6f4` `m16n8k32`,
/// in-register ReLU + 4-head warp-XOR sum * `1/sqrt(128)`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn idx_score_mma_window(
    args_u: u64,
    sh_u: u64,
    bx_u: u32,
    tid_u: u32,
    l_u: u32,
    q0: usize,
    cur_w: usize,
    total_blocks: usize,
) {
    let mut args_s = args_u;
    let mut sh_s = sh_u;
    let mut bx_s = bx_u;
    let mut tid_s = tid_u;
    let mut l_s = l_u;
    let mut q0_s = q0 as u32;
    let mut cur_w_s = cur_w as u32;
    let mut tblk_s = total_blocks as u32;
    ptx_asm!(
        "",
        inout("+l") args_s,
        inout("+l") sh_s,
        inout("+r") bx_s,
        inout("+r") tid_s,
        inout("+r") l_s,
        inout("+r") q0_s,
        inout("+r") cur_w_s,
        inout("+r") tblk_s,
        clobber("memory"),
    );

    let n_qt = (cur_w_s + 15) >> 4;
    let n_kt = (tblk_s + 63) >> 6;
    let total_tiles = (n_qt as usize) * (n_kt as usize);
    let k_per_stripe: u32 = if total_tiles <= FUSED_CTAS {
        1
    } else if total_tiles <= FUSED_CTAS * 4 {
        2
    } else {
        8
    };
    let n_stripes = (n_kt + k_per_stripe - 1) / k_per_stripe;
    let nv = n_qt * n_stripes;

    let mut vb = bx_s;
    while vb < nv {
        // W4 LPT scheduling: reverse `qt` so heavy late-causal query tiles execute first
        // and light early-causal tiles fill the partial tail wave (`0`-ULP).
        let qt = (n_qt - 1) - (vb / n_stripes);
        let stripe = vb % n_stripes;
        let kt0 = stripe * k_per_stripe;
        // L3-A2: causal `kt_hi_blk` skip — `select_top512_hist12` never reads blocks >=
        // `((prefix + q0 + lq + 1) >> 2).min(tblk_s)`, so for tile `qt` (max `lq + 1 = lq_hi`)
        // all K-tiles `kt >= n_kt_qt` are strictly causal-masked and can be skipped (`0`-ULP).
        let lq_hi = ((qt + 1) * 16).min(cur_w_s);
        let prefix_kt = arg_u64(args_s, PP_PREFIX) as u32;
        let kt_hi_blk = ((prefix_kt + q0_s + lq_hi) >> 2).min(tblk_s);
        let n_kt_qt = (kt_hi_blk + 63) >> 6;
        if kt0 >= n_kt_qt {
            vb += FUSED_CTAS as u32;
            continue;
        }
        let s_len = (n_kt_qt - kt0).min(k_per_stripe);

        // Stage Q_sh[64][128] once for the entire K stripe (cold `idx_q_fp8` dies right after).
        {
            let q_sh = sh_s as *mut u8;
            let idx_q_fp8 = arg_u64(args_s, PP_IDX_Q_FP8) as *const u8;
            let tid = tid_s as usize;
            let mut vi = 0usize;
            while vi < 2 {
                let vec = vi * 256 + tid;
                let r = vec >> 3;
                let v = vec & 7;
                let lq = qt * 16 + ((r as u32) >> 2);
                let qh = r & 3;
                let dp = q_sh.add(r * 128 + (v ^ (r & 7)) * 16);
                if lq < cur_w_s {
                    let q_abs = (q0_s + lq) as usize;
                    cp_async16(dp, idx_q_fp8.add((q_abs * 4 + qh) * 128 + v * 16));
                } else {
                    *(dp as *mut u64) = 0;
                    *(dp.add(8) as *mut u64) = 0;
                }
                vi += 1;
            }
        }
        // Prologue: stage K_sh0 for s = 0 alongside Q_sh, clamping strictly to `kt_hi_blk`
        // so above-diagonal K-blocks inside the boundary K-tile never issue global loads.
        idx_load_k_tile(args_s, sh_s, 8192, kt0, kt_hi_blk, tid_s, l_s);
        cp_commit();
        cp_wait(0);
        thread::sync_threads();

        let mut s = 0u32;
        while s < s_len {
            let kt = kt0 + s;
            if s + 1 < s_len {
                let nxt_off = if (s & 1) == 0 { 16384 } else { 8192 };
                idx_load_k_tile(args_s, sh_s, nxt_off, kt + 1, kt_hi_blk, tid_s, l_s);
                cp_commit();
            }

            // Preload per-block K UE8M0 scales (unit 0x7F when idx_kscale is null);
            // all scale & page-table pointers die immediately after loading `sfb0..sfb3`.
            let (sfb0, sfb1, sfb2, sfb3): (u32, u32, u32, u32) = {
                let idx_kscale = arg_u64(args_s, PP_IDX_KSCALE) as *const u8;
                if idx_kscale.is_null() {
                    (0x7Fu32, 0x7Fu32, 0x7Fu32, 0x7Fu32)
                } else {
                    let warp_n = (tid_s >> 5) & 1;
                    let b_sf_lane = (tid_s & 31) >> 2;
                    let qi = ((l_s + 1) / 4 - 1) as usize;
                    let pool_blocks = (arg_u64(args_s, PP_MAXP) as usize) >> 2;
                    let si_cbase = arg_u64(args_s, PP_SICBASE) as usize;
                    let pagetbl = arg_u64(args_s, PP_PAGETBL) as *const u32;
                    let pagetbl_si = if pagetbl.is_null() {
                        core::ptr::null()
                    } else {
                        let max_pages = arg_u64(args_s, PP_MAX_PAGES) as usize;
                        let si = arg_u64(args_s, PP_SI) as usize;
                        pagetbl.add(si * max_pages)
                    };
                    macro_rules! load_sfb {
                        ($nt:expr) => {{
                            let g_sf = kt * 64 + warp_n * 32 + ($nt as u32) * 8 + b_sf_lane;
                            if g_sf < kt_hi_blk {
                                let g_sf_z = g_sf as usize;
                                let phys_blk: usize = if pagetbl_si.is_null() {
                                    (si_cbase >> 2) + g_sf_z
                                } else {
                                    let pp = *pagetbl_si.add(g_sf_z >> 7);
                                    if pp == u32::MAX {
                                        ptx_asm!("trap;");
                                    }
                                    (pp as usize) * 128 + (g_sf_z & 127)
                                };
                                *idx_kscale.add(qi * pool_blocks + phys_blk) as u32
                            } else {
                                0x7Fu32
                            }
                        }};
                    }
                    (load_sfb!(0), load_sfb!(1), load_sfb!(2), load_sfb!(3))
                }
            };

            let (mut c0_0, mut c0_1, mut c0_2, mut c0_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut c1_0, mut c1_1, mut c1_2, mut c1_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut c2_0, mut c2_1, mut c2_2, mut c2_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut c3_0, mut c3_1, mut c3_2, mut c3_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

            // Prevent LICM from hoisting `q_sh`/`cur_k` shared addresses out of `while s < s_len`.
            let mut sh_m = sh_s;
            let mut tid_m = tid_s;
            ptx_asm!("", inout("+l") sh_m, inout("+r") tid_m);
            {
                let q_sh = sh_m as *mut u8;
                let cur_k = q_sh.add(if (s & 1) == 0 { 8192 } else { 16384 });
                let warp_id = (tid_m >> 5) as usize;
                let lane = (tid_m & 31) as usize;
                let warp_m = warp_id >> 1;
                let warp_n = warp_id & 1;
                let a_mat = lane >> 3;
                let a_row = warp_m * 16 + (lane & 7) + ((a_mat & 1) << 3);
                let a_half = a_mat >> 1;
                let b_mat = (lane >> 3) & 1;
                let b_lane_r = lane & 7;

                let mut k_step = 0u32;
                while k_step < 4 {
                    ptx_asm!("", inout("+r") k_step);
                    let ks_z = k_step as usize;
                    let av = (ks_z * 2 + a_half) ^ (a_row & 7);
                    let a_addr =
                        shared::cvta_generic_to_shared_u32(q_sh.add(a_row * 128 + av * 16));
                    let (a0, a1, a2, a3): (u32, u32, u32, u32);
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                        out("=r") a0,
                        out("=r") a1,
                        out("=r") a2,
                        out("=r") a3,
                        in("r") a_addr,
                    );
                    macro_rules! mma_idx_nt {
                        ($nt:expr, $sfb:expr, $d0:expr, $d1:expr, $d2:expr, $d3:expr) => {{
                            let br = warp_n * 32 + ($nt) * 8 + b_lane_r;
                            let bv = (ks_z * 2 + b_mat) ^ (br & 7);
                            let b_addr =
                                shared::cvta_generic_to_shared_u32(cur_k.add(br * 128 + bv * 16));
                            let (b0, b1): (u32, u32);
                            ptx_asm!(
                                "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                                out("=r") b0,
                                out("=r") b1,
                                in("r") b_addr,
                            );
                            mma_m16n8k32_e4m3(
                                &mut $d0,
                                &mut $d1,
                                &mut $d2,
                                &mut $d3,
                                a0,
                                a1,
                                a2,
                                a3,
                                b0,
                                b1,
                                0x7F7Fu32,
                                $sfb,
                            );
                        }};
                    }
                    mma_idx_nt!(0, sfb0, c0_0, c0_1, c0_2, c0_3);
                    mma_idx_nt!(1, sfb1, c1_0, c1_1, c1_2, c1_3);
                    mma_idx_nt!(2, sfb2, c2_0, c2_1, c2_2, c2_3);
                    mma_idx_nt!(3, sfb3, c3_0, c3_1, c3_2, c3_3);
                    k_step += 1;
                }
            }

            // In-register ReLU + 4-head sum via shfl_xor(^4, ^8) * (1/sqrt(128)) + causal store.
            // Reload cold `idx_scores` and `prefix` strictly after MMA finishes.
            let mut args_ep = args_s;
            ptx_asm!("", inout("+l") args_ep, clobber("memory"));
            {
                let idx_scores = arg_u64(args_ep, PP_IDX_SCORES) as *mut f32;
                let prefix_u = arg_u64(args_ep, PP_PREFIX) as u32;
                let warp_id = tid_s >> 5;
                let lane = tid_s & 31;
                let warp_m = warp_id >> 1;
                let warp_n = warp_id & 1;
                let lq0 = qt * 16 + warp_m * 4 + (lane >> 4);
                let lq1 = lq0 + 2;
                let h0_lane = (lane & 12) == 0;
                macro_rules! store_idx_nt {
                    ($nt:expr, $d0:expr, $d1:expr, $d2:expr, $d3:expr) => {{
                        let mut v0 = if $d0 > 0.0f32 { $d0 } else { 0.0f32 };
                        let mut v1 = if $d1 > 0.0f32 { $d1 } else { 0.0f32 };
                        let mut v2 = if $d2 > 0.0f32 { $d2 } else { 0.0f32 };
                        let mut v3 = if $d3 > 0.0f32 { $d3 } else { 0.0f32 };
                        v0 += warp::shuffle_xor_f32(v0, 4);
                        v0 += warp::shuffle_xor_f32(v0, 8);
                        v0 *= IDX_SCORE_SCALE;
                        v1 += warp::shuffle_xor_f32(v1, 4);
                        v1 += warp::shuffle_xor_f32(v1, 8);
                        v1 *= IDX_SCORE_SCALE;
                        v2 += warp::shuffle_xor_f32(v2, 4);
                        v2 += warp::shuffle_xor_f32(v2, 8);
                        v2 *= IDX_SCORE_SCALE;
                        v3 += warp::shuffle_xor_f32(v3, 4);
                        v3 += warp::shuffle_xor_f32(v3, 8);
                        v3 *= IDX_SCORE_SCALE;
                        if h0_lane {
                            let g0 = kt * 64 + warp_n * 32 + ($nt as u32) * 8 + (lane & 3) * 2;
                            let g1 = g0 + 1;
                            if lq0 < cur_w_s {
                                let comp0 = (prefix_u + q0_s + lq0 + 1) >> 2;
                                let row_p = idx_scores.add((lq0 as usize) * (tblk_s as usize));
                                if g0 < tblk_s {
                                    *row_p.add(g0 as usize) =
                                        if g0 < comp0 { v0 } else { f32::NEG_INFINITY };
                                }
                                if g1 < tblk_s {
                                    *row_p.add(g1 as usize) =
                                        if g1 < comp0 { v1 } else { f32::NEG_INFINITY };
                                }
                            }
                            if lq1 < cur_w_s {
                                let comp1 = (prefix_u + q0_s + lq1 + 1) >> 2;
                                let row_p = idx_scores.add((lq1 as usize) * (tblk_s as usize));
                                if g0 < tblk_s {
                                    *row_p.add(g0 as usize) =
                                        if g0 < comp1 { v2 } else { f32::NEG_INFINITY };
                                }
                                if g1 < tblk_s {
                                    *row_p.add(g1 as usize) =
                                        if g1 < comp1 { v3 } else { f32::NEG_INFINITY };
                                }
                            }
                        }
                    }};
                }
                store_idx_nt!(0, c0_0, c0_1, c0_2, c0_3);
                store_idx_nt!(1, c1_0, c1_1, c1_2, c1_3);
                store_idx_nt!(2, c2_0, c2_1, c2_2, c2_3);
                store_idx_nt!(3, c3_0, c3_1, c3_2, c3_3);
            }

            if s + 1 < s_len {
                cp_wait(0);
                thread::sync_threads();
            }
            s += 1;
        }
        thread::sync_threads();
        vb += FUSED_CTAS as u32;
    }
    ptx_asm!("", clobber("memory"));
}

/// Order-preserving exact FP32 -> `u32` key (`-0.0` canonicalized to `+0.0`).
#[inline(always)]
fn topk_extract_exact_key(score: f32) -> u32 {
    let bits = (score + 0.0f32).to_bits();
    let sign = 0u32.wrapping_sub(bits >> 31);
    bits ^ (sign | 0x8000_0000u32)
}

/// Hardware `sm_120a` `cvt.rn.f16.f32` -> order-preserving 12-bit coarse bin in `0..4096`.
#[inline(always)]
unsafe fn topk_extract_coarse_bin12(score: f32) -> u32 {
    let s = score + 0.0f32;
    let h16: u16;
    ptx_asm!(
        "cvt.rn.f16.f32 %0, %1;",
        out("=h") h16,
        in("f") s,
    );
    let bits = h16 as u32;
    let sign = 0u32.wrapping_sub(bits >> 15);
    let key = (bits ^ (sign | 0x8000u32)) & 0xFFFFu32;
    key >> 4
}

/// Hardware `cvt.f32.f16` from raw IEEE-754 `u16` bits.
#[inline(always)]
unsafe fn topk_f16_bits_to_f32(hb: u16) -> f32 {
    let out: f32;
    ptx_asm!(
        "cvt.f32.f16 %0, %1;",
        out("=f") out,
        in("h") hb,
    );
    out
}

/// Smallest ordered FP32 key that rounds into 12-bit FP16 coarse bin `bin` (`0..=4096`).
/// Exact match to TokenSpeed `dsv4_persistent_topk.cuh::coarse_bin_lower_key<12>`.
#[inline(always)]
unsafe fn topk_coarse_bin12_lower_key(bin: u32) -> u32 {
    if bin == 0 {
        return 0u32;
    }
    if bin >= 4096 {
        return 0xFFFF_FFFFu32;
    }
    let key = bin << 4;
    let to_finite_val = |okey: u32| -> f32 {
        let ob = okey as u16;
        let hb = if (ob & 0x8000u16) != 0 {
            ob ^ 0x8000u16
        } else {
            !ob
        };
        topk_f16_bits_to_f32(hb)
    };
    if key.wrapping_sub(0x0401u32) <= (0xFBFFu32 - 0x0401u32) {
        let mid = 0.5f32 * (to_finite_val(key) + to_finite_val(key - 1));
        let bits = mid.to_bits();
        let sign = 0u32.wrapping_sub(bits >> 31);
        let ek = bits ^ (sign | 0x8000_0000u32);
        return ek.wrapping_add(if key < 0x8000u32 { 1 } else { 0 });
    }
    if key <= 0x03FFu32 {
        return 0x007F_FFFFu32; // ordered(-inf)
    }
    if key > 0xFC00u32 {
        return 0xFF80_0001u32; // ordered(+inf) + 1
    }
    let lo = if key == 0x0400u32 {
        -65536.0f32
    } else {
        to_finite_val(key - 1)
    };
    let hi = if key == 0xFC00u32 {
        65536.0f32
    } else {
        to_finite_val(key)
    };
    let mid = 0.5f32 * (lo + hi);
    let bits = mid.to_bits();
    let sign = 0u32.wrapping_sub(bits >> 31);
    let ek = bits ^ (sign | 0x8000_0000u32);
    ek.wrapping_add(if key < 0x8000u32 { 1 } else { 0 })
}

/// Shared-memory `atom.shared.add.u32` (+1) at `sh_base_s + word_idx * 4`.
#[inline(always)]
unsafe fn topk_atom_inc_sh(sh_base_s: u32, word_idx: u32) -> u32 {
    let old: u32;
    let addr = sh_base_s + (word_idx << 2);
    ptx_asm!(
        "atom.shared.add.u32 %0, [%1], 1;",
        out("=r") old,
        in("r") addr,
        clobber("memory"),
    );
    old
}

/// Vectorized 16 B clear of the 4,096-bin (`16,384 B`) histogram at `sh[32..4128)`.
#[inline(always)]
unsafe fn topk_zero_hist4096(sh_s: u64, tid_s: u32) {
    let base_s = shared::cvta_generic_to_shared_u32((sh_s as *const u8).add(128)) + (tid_s << 6);
    super::sts_v4_u32_s(base_s, 0u32, 0u32, 0u32, 0u32);
    super::sts_v4_u32_s(base_s + 16, 0u32, 0u32, 0u32, 0u32);
    super::sts_v4_u32_s(base_s + 32, 0u32, 0u32, 0u32, 0u32);
    super::sts_v4_u32_s(base_s + 48, 0u32, 0u32, 0u32, 0u32);
}

/// 256-thread ascending prefix scan over `sh_hist[0..4096]` (`16` bins/thread) to locate
/// the unique threshold bin satisfying `above < topk && above + count >= topk`.
/// Publishes `(threshold_bin, threshold_count, threshold_above)` into `sh[2..5]`.
#[inline(always)]
unsafe fn topk_find_threshold_4096(sh_s: u64, tid_s: u32, topk: u32, total_valid: u32) {
    let sh = sh_s as *mut u32;
    let sh_hist = sh.add(32);
    let warp_id = (tid_s >> 5) as usize;
    let lane = tid_s & 31;
    if tid_s == 0 {
        *sh.add(2) = 0;
        *sh.add(3) = 0;
        *sh.add(4) = 0;
    }
    let b0 = (tid_s as usize) << 4;
    let mut local_sum = 0u32;
    let mut i = 0usize;
    while i < 16 {
        local_sum += *sh_hist.add(b0 + i);
        i += 1;
    }
    let mut w_inc = local_sum;
    let u1 = warp::shuffle_up(w_inc, 1);
    if lane >= 1 {
        w_inc += u1;
    }
    let u2 = warp::shuffle_up(w_inc, 2);
    if lane >= 2 {
        w_inc += u2;
    }
    let u4 = warp::shuffle_up(w_inc, 4);
    if lane >= 4 {
        w_inc += u4;
    }
    let u8 = warp::shuffle_up(w_inc, 8);
    if lane >= 8 {
        w_inc += u8;
    }
    let u16 = warp::shuffle_up(w_inc, 16);
    if lane >= 16 {
        w_inc += u16;
    }
    let warp_exc = w_inc - local_sum;
    if lane == 31 {
        *sh.add(8 + warp_id) = w_inc;
    }
    thread::sync_threads();

    let mut prefix_sum = warp_exc;
    let mut w = 0usize;
    while w < warp_id {
        prefix_sum += *sh.add(8 + w);
        w += 1;
    }
    let mut j = 0usize;
    while j < 16 {
        let c = *sh_hist.add(b0 + j);
        prefix_sum += c;
        let above = total_valid.wrapping_sub(prefix_sum);
        if above < topk && above + c >= topk {
            *sh.add(2) = (b0 + j) as u32;
            *sh.add(3) = c;
            *sh.add(4) = above;
        }
        j += 1;
    }
    thread::sync_threads();
}

/// Wave-9 Rank 3 (`reference/tokenspeed/.../dsv4_persistent_topk.cuh`):
/// Single-level 1-pass 12-bit FP16 coarse histogram (`4096` bins = `16,384 B` SMEM) + single
/// threshold-bin refinement + exact `(score DESC, blk_id ASC)` SMEM tie resolution + canonical
/// ascending 512-element bitonic sort (`20,608 B <= 24,576 B` SMEM, `sm_120a`-safe, `0` spills).
///
/// Streams `scores[0..n_blocks]` directly via 16 B alignment-peeled `ld.global.v4.f32` for any
/// `n_blocks` (`0..=262,144+` blocks = `0..=1,000,000+` tokens) with zero `cand_a`/`cand_b` I/O.
#[inline(always)]
unsafe fn select_top512_hist12(
    sh_u: u64,
    tid_u: u32,
    scores_u: u64,
    n_blocks_u: u32,
    out_ids_u: u64,
    out_cnt_u: u64,
) {
    const MAX_NUM_TIE: u32 = 2048;
    const SH_CNT_GT: usize = 0;
    const SH_CNT_EQ: usize = 1;
    const SH_THR_BIN: usize = 2;
    const SH_THR_CNT: usize = 3;
    const SH_THR_ABV: usize = 4;
    const SH_TIE_CTR: usize = 5;
    const SH_HIST_OFF: usize = 32; // [32..4128): 4096 u32s = 16,384 B
    const SH_TIE_HIST_OFF: usize = 32; // [32..544): [2][256] u32s = 2,048 B
    const SH_TIES_OFF: usize = 544; // [544..4640): 2048 x (ek, g) u32 pairs = 16,384 B
    const SH_FINAL_OFF: usize = 4640; // [4640..5152): 512 u32 final ids = 2,048 B
    const _: () = assert!(
        SH_HIST_OFF + 4096 <= WIDE_SH_F32
            && SH_TIE_HIST_OFF + 512 == SH_TIES_OFF
            && SH_TIES_OFF + (MAX_NUM_TIE as usize) * 2 == SH_FINAL_OFF
            && SH_FINAL_OFF + (IDX_TOP_K as usize) <= WIDE_SH_F32
    );

    let mut sh_s = sh_u;
    let mut src_s = scores_u;
    let mut out_s = out_ids_u;
    let mut cnt_s = out_cnt_u;
    let mut tid_s = tid_u;
    let mut n_val = n_blocks_u;
    ptx_asm!(
        "",
        inout("+l") sh_s,
        inout("+l") src_s,
        inout("+l") out_s,
        inout("+l") cnt_s,
        inout("+r") tid_s,
        inout("+r") n_val,
        clobber("memory"),
    );

    let tid = tid_s as usize;

    // Fast path: <= 512 valid blocks (all selected in ascending order, 0 histogram work).
    if n_val <= IDX_TOP_K {
        let mut s = tid;
        while s < IDX_TOP_K as usize {
            *(out_s as *mut i32).add(s) = if s < n_val as usize { s as i32 } else { -1i32 };
            s += BLOCK;
        }
        if tid == 0 {
            *(cnt_s as *mut i32) = n_val as i32;
        }
        thread::sync_threads();
        ptx_asm!("", clobber("memory"));
        return;
    }

    let sh_base_s = shared::cvta_generic_to_shared_u32(sh_s as *const u8);
    let sh_hist_s = sh_base_s + (SH_HIST_OFF as u32) * 4;

    // Phase 1: Zero 16 KB coarse histogram + 1-pass 12-bit FP16 histogram build
    // with zero-score (`+0.0`/`-0.0` -> bin 2048) warp-reduced SMEM atomic skip.
    topk_zero_hist4096(sh_s, tid_s);
    thread::sync_threads();

    {
        let base_ptr = src_s as *const f32;
        let peel = ((4usize - (((base_ptr as usize) >> 2) & 3)) & 3).min(n_val as usize);
        let mut zero_cnt = 0u32;
        macro_rules! hist_inc {
            ($v:expr) => {{
                let vv: f32 = $v;
                if (vv.to_bits() & 0x7FFF_FFFFu32) == 0 {
                    zero_cnt += 1;
                } else {
                    let _ = topk_atom_inc_sh(sh_hist_s, topk_extract_coarse_bin12(vv));
                }
            }};
        }
        if tid < peel {
            hist_inc!(*base_ptr.add(tid));
        }
        let vec_ptr = base_ptr.add(peel);
        let rem = (n_val as usize) - peel;
        let num_full = rem >> 2;
        let tail_start = peel + (num_full << 2);
        let mut vi = tid;
        while vi < num_full {
            let p4 = vec_ptr.add(vi << 2);
            let (v0, v1, v2, v3): (f32, f32, f32, f32);
            ptx_asm!(
                "ld.global.v4.f32 {%0,%1,%2,%3}, [%4];",
                out("=f") v0,
                out("=f") v1,
                out("=f") v2,
                out("=f") v3,
                in("l") p4,
            );
            hist_inc!(v0);
            hist_inc!(v1);
            hist_inc!(v2);
            hist_inc!(v3);
            vi += BLOCK;
        }
        if tid < (n_val as usize) - tail_start {
            hist_inc!(*base_ptr.add(tail_start + tid));
        }
        zero_cnt = zero_cnt.wrapping_add(warp::shuffle_xor(zero_cnt, 16));
        zero_cnt = zero_cnt.wrapping_add(warp::shuffle_xor(zero_cnt, 8));
        zero_cnt = zero_cnt.wrapping_add(warp::shuffle_xor(zero_cnt, 4));
        zero_cnt = zero_cnt.wrapping_add(warp::shuffle_xor(zero_cnt, 2));
        zero_cnt = zero_cnt.wrapping_add(warp::shuffle_xor(zero_cnt, 1));
        if (tid & 31) == 0 && zero_cnt != 0 {
            let addr = sh_hist_s + (2048u32 << 2);
            let _old: u32;
            ptx_asm!(
                "atom.shared.add.u32 %0, [%1], %2;",
                out("=r") _old,
                in("r") addr,
                in("r") zero_cnt,
                clobber("memory"),
            );
        }
    }
    thread::sync_threads();

    // Phase 2: Find coarse threshold bin + refine only if > MAX_NUM_TIE candidates collide.
    topk_find_threshold_4096(sh_s, tid_s, IDX_TOP_K, n_val);
    let sh_ro = sh_s as *const u32;
    let thr_bin = *sh_ro.add(SH_THR_BIN);
    let mut count = *sh_ro.add(SH_THR_CNT);
    let mut remaining = IDX_TOP_K.saturating_sub(*sh_ro.add(SH_THR_ABV));
    let mut lo = topk_coarse_bin12_lower_key(thr_bin);
    let mut hi_incl = if thr_bin >= 4095 {
        0xFFFF_FFFFu32
    } else {
        topk_coarse_bin12_lower_key(thr_bin + 1).wrapping_sub(1)
    };

    // Phase 2a: 12-bit FP32 threshold-bin refinement on coarse-bin overflow.
    if count > MAX_NUM_TIE && lo < hi_incl {
        let diff_bits = 32u32 - (lo ^ hi_incl).leading_zeros();
        let mut mask = if diff_bits == 32 {
            0u32
        } else {
            0xFFFF_FFFFu32 << diff_bits
        };
        let mut prefix = lo & mask;
        let mut shift = diff_bits.saturating_sub(12);
        loop {
            topk_zero_hist4096(sh_s, tid_s);
            thread::sync_threads();
            let mut g = tid_s;
            while g < n_val {
                let ek = topk_extract_exact_key(*(src_s as *const f32).add(g as usize));
                if ek >= lo && ek <= hi_incl && (ek & mask) == prefix {
                    let _ = topk_atom_inc_sh(sh_hist_s, (ek >> shift) & 0xFFFu32);
                }
                g += BLOCK as u32;
            }
            thread::sync_threads();
            topk_find_threshold_4096(sh_s, tid_s, remaining, count);
            let tb = *sh_ro.add(SH_THR_BIN);
            let tc = *sh_ro.add(SH_THR_CNT);
            let ta = *sh_ro.add(SH_THR_ABV);
            if tc == 0 {
                break;
            }
            prefix |= tb << shift;
            mask |= 0xFFFu32 << shift;
            remaining = remaining.saturating_sub(ta);
            count = tc;
            if count <= MAX_NUM_TIE || shift == 0 {
                break;
            }
            shift = shift.saturating_sub(12);
        }
        lo = lo.max(prefix);
        hi_incl = hi_incl.min(prefix | !mask);
    }

    // Phase 2b: Exact-score tie overflow (`> 2048` blocks with identical FP32 score, e.g. all 0.0).
    let mut inv_g_lo = 0u32;
    let mut inv_g_hi_incl = 0xFFFF_FFFFu32;
    if lo == hi_incl && count > MAX_NUM_TIE {
        let mut mask_g = 0u32;
        let mut prefix_g = 0u32;
        let mut shift_g = 20u32;
        loop {
            topk_zero_hist4096(sh_s, tid_s);
            thread::sync_threads();
            let mut g = tid_s;
            while g < n_val {
                let ek = topk_extract_exact_key(*(src_s as *const f32).add(g as usize));
                if ek == lo {
                    let inv_g = 0xFFFF_FFFFu32 - g;
                    if (inv_g & mask_g) == prefix_g {
                        let _ = topk_atom_inc_sh(sh_hist_s, (inv_g >> shift_g) & 0xFFFu32);
                    }
                }
                g += BLOCK as u32;
            }
            thread::sync_threads();
            topk_find_threshold_4096(sh_s, tid_s, remaining, count);
            let tb = *sh_ro.add(SH_THR_BIN);
            let tc = *sh_ro.add(SH_THR_CNT);
            let ta = *sh_ro.add(SH_THR_ABV);
            if tc == 0 {
                break;
            }
            prefix_g |= tb << shift_g;
            mask_g |= 0xFFFu32 << shift_g;
            remaining = remaining.saturating_sub(ta);
            count = tc;
            if count <= MAX_NUM_TIE || shift_g == 0 {
                break;
            }
            shift_g = shift_g.saturating_sub(12);
        }
        inv_g_lo = prefix_g;
        inv_g_hi_incl = prefix_g | !mask_g;
    }

    // Fence Phase 1/2 before Phase 3/4 reuses `sh[32..]` for `SH_TIE_HIST` + `SH_TIES` + `SH_FINAL`.
    ptx_asm!(
        "",
        inout("+l") sh_s,
        inout("+l") src_s,
        inout("+l") out_s,
        inout("+l") cnt_s,
        inout("+r") tid_s,
        inout("+r") n_val,
        inout("+r") lo,
        inout("+r") hi_incl,
        inout("+r") inv_g_lo,
        inout("+r") inv_g_hi_incl,
        clobber("memory"),
    );

    let tid = tid_s as usize;
    let sh = sh_s as *mut u32;
    let sh_base_s = shared::cvta_generic_to_shared_u32(sh_s as *const u8);
    let sh_ties = sh.add(SH_TIES_OFF);
    let sh_final = sh.add(SH_FINAL_OFF);
    if tid == 0 {
        *sh.add(SH_CNT_GT) = 0;
        *sh.add(SH_CNT_EQ) = 0;
        *sh.add(SH_TIE_CTR) = 0;
    }
    thread::sync_threads();

    // Phase 3: Collect strictly-above elements directly to `sh_final` and threshold ties to SMEM.
    macro_rules! collect_item {
        ($ek:expr, $g:expr) => {{
            let ek_v: u32 = $ek;
            let g_v: u32 = $g;
            let inv_g = 0xFFFF_FFFFu32 - g_v;
            if ek_v > hi_incl || (ek_v >= lo && inv_g > inv_g_hi_incl) {
                let pos = topk_atom_inc_sh(sh_base_s, SH_CNT_GT as u32);
                if pos < IDX_TOP_K {
                    *sh_final.add(pos as usize) = g_v;
                }
            } else if ek_v >= lo && inv_g >= inv_g_lo {
                let eq_pos = topk_atom_inc_sh(sh_base_s, SH_CNT_EQ as u32);
                if eq_pos < MAX_NUM_TIE {
                    let tp = sh_ties.add((eq_pos as usize) << 1);
                    *tp = ek_v;
                    *tp.add(1) = g_v;
                }
            }
        }};
    }

    {
        let base_ptr = src_s as *const f32;
        let peel = (4usize - (((base_ptr as usize) >> 2) & 3)) & 3;
        if tid < peel {
            collect_item!(topk_extract_exact_key(*base_ptr.add(tid)), tid_s);
        }
        let vec_ptr = base_ptr.add(peel);
        let rem = (n_val as usize) - peel;
        let num_full = rem >> 2;
        let tail_start = peel + (num_full << 2);
        let mut vi = tid;
        while vi < num_full {
            let p4 = vec_ptr.add(vi << 2);
            let g0 = (peel as u32) + ((vi as u32) << 2);
            let (v0, v1, v2, v3): (f32, f32, f32, f32);
            ptx_asm!(
                "ld.global.v4.f32 {%0,%1,%2,%3}, [%4];",
                out("=f") v0,
                out("=f") v1,
                out("=f") v2,
                out("=f") v3,
                in("l") p4,
            );
            collect_item!(topk_extract_exact_key(v0), g0);
            collect_item!(topk_extract_exact_key(v1), g0 + 1);
            collect_item!(topk_extract_exact_key(v2), g0 + 2);
            collect_item!(topk_extract_exact_key(v3), g0 + 3);
            vi += BLOCK;
        }
        if tid < (n_val as usize) - tail_start {
            let off = tail_start + tid;
            collect_item!(topk_extract_exact_key(*base_ptr.add(off)), off as u32);
        }
    }
    thread::sync_threads();

    // Phase 4 + Phase 5: Exact SMEM tie resolution + 512-element ascending bitonic sort.
    let above_count = *sh.add(SH_CNT_GT);
    let tie_count = (*sh.add(SH_CNT_EQ)).min(MAX_NUM_TIE);
    select_top512_finish_ties_and_sort(
        sh_s,
        tid_s,
        lo,
        hi_incl,
        inv_g_lo,
        inv_g_hi_incl,
        above_count,
        tie_count,
        out_s,
        cnt_s,
    );
}

/// Shared SMEM Phase 4 (exact tie radix over `sh_ties[0..tie_count]`) + Phase 5 (ascending
/// 512-element bitonic sort + coalesced write to `out_ids[0..512]` / `out_cnt = 512`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn select_top512_finish_ties_and_sort(
    sh_s: u64,
    tid_s: u32,
    lo: u32,
    hi_incl: u32,
    inv_g_lo: u32,
    inv_g_hi_incl: u32,
    above_count: u32,
    tie_count: u32,
    out_s: u64,
    cnt_s: u64,
) {
    const SH_TIE_CTR: usize = 5;
    const SH_WARP_SUM: usize = 8;
    const SH_MATCH: usize = 16;
    const SH_TIE_HIST_OFF: usize = 32;
    const SH_TIES_OFF: usize = 544;
    const SH_FINAL_OFF: usize = 4640;

    let tid = tid_s as usize;
    let sh = sh_s as *mut u32;
    let sh_base_s = shared::cvta_generic_to_shared_u32(sh_s as *const u8);
    let sh_ties = sh.add(SH_TIES_OFF);
    let sh_final = sh.add(SH_FINAL_OFF);
    if tid == 0 {
        *sh.add(SH_TIE_CTR) = 0;
    }
    thread::sync_threads();

    // Phase 4: Exact SMEM tie resolution over `sh_ties[0..tie_count]` (<= 2048, <= 8 items/thread).
    let remain_topk = IDX_TOP_K.saturating_sub(above_count);
    if remain_topk > 0 {
        if tie_count <= remain_topk {
            let mut t = tid_s;
            while t < tie_count {
                let g_v = *sh_ties.add(((t as usize) << 1) + 1);
                let pos = above_count + t;
                if pos < IDX_TOP_K {
                    *sh_final.add(pos as usize) = g_v;
                }
                t += BLOCK as u32;
            }
        } else {
            let warp_id = tid >> 5;
            let lane = tid & 31;
            let mut active: u32 = 0;
            if tid_s < tie_count {
                let n_it = (((tie_count - tid_s - 1) >> 8) + 1).min(8);
                active = (1u32 << n_it) - 1;
            }
            let mut rem_tie = remain_topk;
            let mut total_act = tie_count;
            let mut rnd = 0u32;
            while rnd < 8 && rem_tie > 0 {
                let shift = 24u32 - (rnd & 3) * 8;
                let skip_byte = if rnd < 4 {
                    (lo >> shift) == (hi_incl >> shift)
                } else {
                    (inv_g_lo >> shift) == (inv_g_hi_incl >> shift)
                };
                if skip_byte {
                    rnd += 1;
                    continue;
                }
                let h_off = SH_TIE_HIST_OFF + ((rnd as usize & 1) << 8);
                let h_ptr = sh.add(h_off);
                let h_s = sh_base_s + (h_off as u32) * 4;
                *h_ptr.add(tid) = 0;
                thread::sync_threads();

                let mut m_h = active;
                while m_h != 0 {
                    let it = m_h.trailing_zeros();
                    m_h &= m_h - 1;
                    let idx_t = ((it << 8) + tid_s) as usize;
                    let tp = sh_ties.add(idx_t << 1);
                    let w_val = if rnd < 4 {
                        *tp
                    } else {
                        0xFFFF_FFFFu32 - *tp.add(1)
                    };
                    let _ = topk_atom_inc_sh(h_s, (w_val >> shift) & 0xFFu32);
                }
                thread::sync_threads();

                let hv = *h_ptr.add(tid);
                let mut wi = hv;
                let u1 = warp::shuffle_up(wi, 1);
                if lane >= 1 {
                    wi += u1;
                }
                let u2 = warp::shuffle_up(wi, 2);
                if lane >= 2 {
                    wi += u2;
                }
                let u4 = warp::shuffle_up(wi, 4);
                if lane >= 4 {
                    wi += u4;
                }
                let u8 = warp::shuffle_up(wi, 8);
                if lane >= 8 {
                    wi += u8;
                }
                let u16 = warp::shuffle_up(wi, 16);
                if lane >= 16 {
                    wi += u16;
                }
                if lane == 31 {
                    *sh.add(SH_WARP_SUM + warp_id) = wi;
                }
                thread::sync_threads();

                let mut w_off = 0u32;
                let mut u = 0usize;
                while u < warp_id {
                    w_off += *sh.add(SH_WARP_SUM + u);
                    u += 1;
                }
                let pref = w_off + wi;
                let abv = total_act.wrapping_sub(pref);
                if abv < rem_tie && abv + hv >= rem_tie {
                    *sh.add(SH_MATCH) = tid_s;
                    *sh.add(SH_MATCH + 1) = abv;
                    *sh.add(SH_MATCH + 2) = hv;
                }
                thread::sync_threads();

                let thr_b = *sh.add(SH_MATCH);
                let abv_c = *sh.add(SH_MATCH + 1);
                let eq_c = *sh.add(SH_MATCH + 2);
                let accept_eq = abv_c + eq_c == rem_tie || rnd == 7;

                let mut m_f = active;
                while m_f != 0 {
                    let it = m_f.trailing_zeros();
                    m_f &= m_f - 1;
                    let idx_t = ((it << 8) + tid_s) as usize;
                    let tp = sh_ties.add(idx_t << 1);
                    let g_v = *tp.add(1);
                    let w_val = if rnd < 4 { *tp } else { 0xFFFF_FFFFu32 - g_v };
                    let b = (w_val >> shift) & 0xFFu32;
                    if b > thr_b || (accept_eq && b == thr_b) {
                        let pos = above_count + topk_atom_inc_sh(sh_base_s, SH_TIE_CTR as u32);
                        if pos < IDX_TOP_K {
                            *sh_final.add(pos as usize) = g_v;
                        }
                        active &= !(1u32 << it);
                    } else if b < thr_b {
                        active &= !(1u32 << it);
                    }
                }
                total_act = eq_c;
                rem_tie = if accept_eq {
                    0
                } else {
                    rem_tie.saturating_sub(abv_c)
                };
                rnd += 1;
            }
        }
        thread::sync_threads();
    }

    // Phase 5: Canonical ascending 512-element bitonic sort + coalesced emit.
    let mut k = 2u32;
    while k <= IDX_TOP_K {
        let mut j = k >> 1;
        while j > 0 {
            let bm = j - 1;
            let lo_i = ((tid_s & !bm) << 1) | (tid_s & bm);
            let hi_i = lo_i | j;
            let a = *sh_final.add(lo_i as usize);
            let b = *sh_final.add(hi_i as usize);
            let dir_asc = (lo_i & k) == 0;
            if (dir_asc && a > b) || (!dir_asc && a < b) {
                *sh_final.add(lo_i as usize) = b;
                *sh_final.add(hi_i as usize) = a;
            }
            if j <= 16 && !(j == 1 && k >= 32) {
                ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
            } else {
                thread::sync_threads();
            }
            j >>= 1;
        }
        k <<= 1;
    }
    let mut s = tid;
    while s < IDX_TOP_K as usize {
        *(out_s as *mut i32).add(s) = *sh_final.add(s) as i32;
        s += BLOCK;
    }
    if tid == 0 {
        *(cnt_s as *mut i32) = IDX_TOP_K as i32;
    }
    thread::sync_threads();
    ptx_asm!("", clobber("memory"));
}

/// 64-CTA parallel deterministic 12-bit FP16 coarse-histogram Top-512 selection (`bx < 64`)
/// over `scores[0..n_blocks]` (`n_blocks > 2048`), staged in L2-resident `AP_IDX_CAND_A` (`35 KB`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn select_top512_hist12_mcta<const PRE_HIST: bool>(
    sh_u: u64,
    bx_u: u32,
    tid_u: u32,
    scores_u: u64,
    cand_a_u: u64,
    n_blocks_u: u32,
    out_ids_u: u64,
    out_cnt_u: u64,
) {
    const MCTA_K: u32 = 64;
    const MAX_NUM_TIE: u32 = 2048;
    const SH_THR_BIN: usize = 2;
    const SH_THR_CNT: usize = 3;
    const SH_THR_ABV: usize = 4;
    const SH_HIST_OFF: usize = 32;
    const SH_TIES_OFF: usize = 544;
    const SH_FINAL_OFF: usize = 4640;

    // `cand_a` word layout (8,768 u32 words = 35,072 B << 16 MiB):
    const CA_HIST: usize = 0; // [0..4096)
    const CA_ARR_H: usize = 4096;
    const CA_PUB_SEQ: usize = 4097;
    const CA_CMD: usize = 4098;
    const CA_P0: usize = 4099;
    const CA_P1: usize = 4100;
    const CA_P2: usize = 4101;
    const CA_P3: usize = 4102;
    const CA_P4: usize = 4103;
    const CA_CNT_GT: usize = 4106;
    const CA_CNT_EQ: usize = 4107;
    const CA_ARR_COL: usize = 4108;
    const CA_FINAL: usize = 4160; // [4160..4672): 512 u32
    const CA_TIES: usize = 4672; // [4672..8768): 2048 * 2 u32

    let mut sh_s = sh_u;
    let mut bx_s = bx_u;
    let mut tid_s = tid_u;
    let mut src_s = scores_u;
    let mut ca_s = cand_a_u;
    let mut n_val = n_blocks_u;
    let mut out_s = out_ids_u;
    let mut cnt_s = out_cnt_u;
    ptx_asm!(
        "",
        inout("+l") sh_s,
        inout("+r") bx_s,
        inout("+r") tid_s,
        inout("+l") src_s,
        inout("+l") ca_s,
        inout("+r") n_val,
        inout("+l") out_s,
        inout("+l") cnt_s,
        clobber("memory"),
    );

    let tid = tid_s as usize;
    let sh = sh_s as *mut u32;
    let sh_ro = sh_s as *const u32;
    let sh_hist = sh.add(SH_HIST_OFF);
    let sh_base_s = shared::cvta_generic_to_shared_u32(sh_s as *const u8);
    let sh_hist_s = sh_base_s + (SH_HIST_OFF as u32) * 4;
    let ca = ca_s as *mut u32;
    let g_hist = ca.add(CA_HIST);

    let chunk = (n_val + MCTA_K - 1) >> 6;
    let g_start = bx_s.saturating_mul(chunk).min(n_val);
    let g_end = (bx_s + 1).saturating_mul(chunk).min(n_val);
    let slice_len = (g_end - g_start) as usize;
    let slice_ptr = (src_s as *const f32).add(g_start as usize);

    // Phase 1: 64 CTAs build SMEM histograms in parallel (skipping score == 0.0 atomics)
    // and flush non-zero bins into `cand_a[CA_HIST..]`.
    if !PRE_HIST {
        topk_zero_hist4096(sh_s, tid_s);
        thread::sync_threads();
        if slice_len > 0 {
            let peel = ((4usize - (((slice_ptr as usize) >> 2) & 3)) & 3).min(slice_len);
            let mut zero_cnt = 0u32;
            macro_rules! hist_mcta_inc {
                ($v:expr) => {{
                    let vv: f32 = $v;
                    if (vv.to_bits() & 0x7FFF_FFFFu32) == 0 {
                        zero_cnt += 1;
                    } else {
                        let _ = topk_atom_inc_sh(sh_hist_s, topk_extract_coarse_bin12(vv));
                    }
                }};
            }
            if tid < peel {
                hist_mcta_inc!(*slice_ptr.add(tid));
            }
            let vec_ptr = slice_ptr.add(peel);
            let rem = slice_len - peel;
            let num_full = rem >> 2;
            let tail_start = peel + (num_full << 2);
            let mut vi = tid;
            while vi < num_full {
                let p4 = vec_ptr.add(vi << 2);
                let (v0, v1, v2, v3): (f32, f32, f32, f32);
                ptx_asm!(
                    "ld.global.v4.f32 {%0,%1,%2,%3}, [%4];",
                    out("=f") v0,
                    out("=f") v1,
                    out("=f") v2,
                    out("=f") v3,
                    in("l") p4,
                );
                hist_mcta_inc!(v0);
                hist_mcta_inc!(v1);
                hist_mcta_inc!(v2);
                hist_mcta_inc!(v3);
                vi += BLOCK;
            }
            if tid < slice_len - tail_start {
                hist_mcta_inc!(*slice_ptr.add(tail_start + tid));
            }
            zero_cnt = zero_cnt.wrapping_add(warp::shuffle_xor(zero_cnt, 16));
            zero_cnt = zero_cnt.wrapping_add(warp::shuffle_xor(zero_cnt, 8));
            zero_cnt = zero_cnt.wrapping_add(warp::shuffle_xor(zero_cnt, 4));
            zero_cnt = zero_cnt.wrapping_add(warp::shuffle_xor(zero_cnt, 2));
            zero_cnt = zero_cnt.wrapping_add(warp::shuffle_xor(zero_cnt, 1));
            if (tid & 31) == 0 && zero_cnt != 0 {
                let addr = sh_hist_s + (2048u32 << 2);
                let _old: u32;
                ptx_asm!(
                    "atom.shared.add.u32 %0, [%1], %2;",
                    out("=r") _old,
                    in("r") addr,
                    in("r") zero_cnt,
                    clobber("memory"),
                );
            }
        }
        thread::sync_threads();
        {
            let mut b = tid;
            while b < 4096 {
                let c = *sh_hist.add(b);
                if c != 0 {
                    s7_red_relaxed_gpu_add_u32(g_hist.add(b), c);
                }
                b += BLOCK;
            }
        }
        thread::sync_threads();
        if tid == 0 {
            let _ = s7_atom_release_gpu_add_u32(ca.add(CA_ARR_H), 1);
        }
    }

    // Phase 2: CTA 0 finds threshold bin & drives any Phase 2a/2b refinement loops across all 64 CTAs.
    let (mut lo, mut hi_incl, mut inv_g_lo, mut inv_g_hi_incl) = if bx_s == 0 {
        let mut inv_g_lo = 0u32;
        let mut inv_g_hi_incl = 0xFFFF_FFFFu32;
        let mut exp_arr = if PRE_HIST { 0u32 } else { MCTA_K };
        let mut seq = 0u32;
        if !PRE_HIST {
            if tid == 0 {
                while s7_ld_relaxed_gpu_u32(ca.add(CA_ARR_H)) < exp_arr {}
                ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            }
            thread::sync_threads();
        }

        let mut b = tid;
        while b < 4096 {
            let gv = *g_hist.add(b);
            *sh_hist.add(b) = gv;
            *g_hist.add(b) = 0;
            b += BLOCK;
        }
        thread::sync_threads();

        topk_find_threshold_4096(sh_s, tid_s, IDX_TOP_K, n_val);
        let thr_bin = *sh_ro.add(SH_THR_BIN);
        let mut count = *sh_ro.add(SH_THR_CNT);
        let mut remaining = IDX_TOP_K.saturating_sub(*sh_ro.add(SH_THR_ABV));
        let mut lo = topk_coarse_bin12_lower_key(thr_bin);
        let mut hi_incl = if thr_bin >= 4095 {
            0xFFFF_FFFFu32
        } else {
            topk_coarse_bin12_lower_key(thr_bin + 1).wrapping_sub(1)
        };

        if count > MAX_NUM_TIE && lo < hi_incl {
            let diff_bits = 32u32 - (lo ^ hi_incl).leading_zeros();
            let mut mask = if diff_bits == 32 {
                0u32
            } else {
                0xFFFF_FFFFu32 << diff_bits
            };
            let mut prefix = lo & mask;
            let mut shift = diff_bits.saturating_sub(12);
            loop {
                thread::sync_threads();
                if tid == 0 {
                    *ca.add(CA_CMD) = 1;
                    *ca.add(CA_P0) = lo;
                    *ca.add(CA_P1) = hi_incl;
                    *ca.add(CA_P2) = mask;
                    *ca.add(CA_P3) = prefix;
                    *ca.add(CA_P4) = shift;
                    seq = seq.wrapping_add(1);
                    s7_st_release_gpu_u32(ca.add(CA_PUB_SEQ), seq);
                }
                topk_zero_hist4096(sh_s, tid_s);
                thread::sync_threads();

                if slice_len > 0 {
                    let mut i_s = tid;
                    while i_s < slice_len {
                        let ek = topk_extract_exact_key(*slice_ptr.add(i_s));
                        if ek >= lo && ek <= hi_incl && (ek & mask) == prefix {
                            let _ = topk_atom_inc_sh(sh_hist_s, (ek >> shift) & 0xFFFu32);
                        }
                        i_s += BLOCK;
                    }
                }
                thread::sync_threads();
                let mut b2 = tid;
                while b2 < 4096 {
                    let c = *sh_hist.add(b2);
                    if c != 0 {
                        s7_red_relaxed_gpu_add_u32(g_hist.add(b2), c);
                    }
                    b2 += BLOCK;
                }
                thread::sync_threads();
                exp_arr = exp_arr.wrapping_add(MCTA_K);
                if tid == 0 {
                    let _ = s7_atom_release_gpu_add_u32(ca.add(CA_ARR_H), 1);
                    while s7_ld_relaxed_gpu_u32(ca.add(CA_ARR_H)) < exp_arr {}
                    ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                }
                thread::sync_threads();

                let mut b3 = tid;
                while b3 < 4096 {
                    let gv = *g_hist.add(b3);
                    *sh_hist.add(b3) = gv;
                    *g_hist.add(b3) = 0;
                    b3 += BLOCK;
                }
                thread::sync_threads();

                topk_find_threshold_4096(sh_s, tid_s, remaining, count);
                let tb = *sh_ro.add(SH_THR_BIN);
                let tc = *sh_ro.add(SH_THR_CNT);
                let ta = *sh_ro.add(SH_THR_ABV);
                if tc == 0 {
                    break;
                }
                prefix |= tb << shift;
                mask |= 0xFFFu32 << shift;
                remaining = remaining.saturating_sub(ta);
                count = tc;
                if count <= MAX_NUM_TIE || shift == 0 {
                    break;
                }
                shift = shift.saturating_sub(12);
            }
            lo = lo.max(prefix);
            hi_incl = hi_incl.min(prefix | !mask);
        }

        if lo == hi_incl && count > MAX_NUM_TIE {
            let mut mask_g = 0u32;
            let mut prefix_g = 0u32;
            let mut shift_g = 20u32;
            loop {
                thread::sync_threads();
                if tid == 0 {
                    *ca.add(CA_CMD) = 2;
                    *ca.add(CA_P0) = lo;
                    *ca.add(CA_P1) = mask_g;
                    *ca.add(CA_P2) = prefix_g;
                    *ca.add(CA_P3) = shift_g;
                    seq = seq.wrapping_add(1);
                    s7_st_release_gpu_u32(ca.add(CA_PUB_SEQ), seq);
                }
                topk_zero_hist4096(sh_s, tid_s);
                thread::sync_threads();

                if slice_len > 0 {
                    let mut i_s = tid;
                    while i_s < slice_len {
                        let ek = topk_extract_exact_key(*slice_ptr.add(i_s));
                        if ek == lo {
                            let inv_g = 0xFFFF_FFFFu32 - (g_start + (i_s as u32));
                            if (inv_g & mask_g) == prefix_g {
                                let _ = topk_atom_inc_sh(sh_hist_s, (inv_g >> shift_g) & 0xFFFu32);
                            }
                        }
                        i_s += BLOCK;
                    }
                }
                thread::sync_threads();
                let mut b2 = tid;
                while b2 < 4096 {
                    let c = *sh_hist.add(b2);
                    if c != 0 {
                        s7_red_relaxed_gpu_add_u32(g_hist.add(b2), c);
                    }
                    b2 += BLOCK;
                }
                thread::sync_threads();
                exp_arr = exp_arr.wrapping_add(MCTA_K);
                if tid == 0 {
                    let _ = s7_atom_release_gpu_add_u32(ca.add(CA_ARR_H), 1);
                    while s7_ld_relaxed_gpu_u32(ca.add(CA_ARR_H)) < exp_arr {}
                    ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                }
                thread::sync_threads();

                let mut b3 = tid;
                while b3 < 4096 {
                    let gv = *g_hist.add(b3);
                    *sh_hist.add(b3) = gv;
                    *g_hist.add(b3) = 0;
                    b3 += BLOCK;
                }
                thread::sync_threads();

                topk_find_threshold_4096(sh_s, tid_s, remaining, count);
                let tb = *sh_ro.add(SH_THR_BIN);
                let tc = *sh_ro.add(SH_THR_CNT);
                let ta = *sh_ro.add(SH_THR_ABV);
                if tc == 0 {
                    break;
                }
                prefix_g |= tb << shift_g;
                mask_g |= 0xFFFu32 << shift_g;
                remaining = remaining.saturating_sub(ta);
                count = tc;
                if count <= MAX_NUM_TIE || shift_g == 0 {
                    break;
                }
                shift_g = shift_g.saturating_sub(12);
            }
            inv_g_lo = prefix_g;
            inv_g_hi_incl = prefix_g | !mask_g;
        }

        thread::sync_threads();
        if tid == 0 {
            *ca.add(CA_CMD) = 3;
            *ca.add(CA_P0) = lo;
            *ca.add(CA_P1) = hi_incl;
            *ca.add(CA_P2) = inv_g_lo;
            *ca.add(CA_P3) = inv_g_hi_incl;
            seq = seq.wrapping_add(1);
            s7_st_release_gpu_u32(ca.add(CA_PUB_SEQ), seq);
        }
        thread::sync_threads();
        (lo, hi_incl, inv_g_lo, inv_g_hi_incl)
    } else {
        let mut seen_seq = 0u32;
        loop {
            if tid == 0 {
                while s7_ld_relaxed_gpu_u32(ca.add(CA_PUB_SEQ)) <= seen_seq {}
                ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                *sh.add(0) = *ca.add(CA_CMD);
                *sh.add(1) = *ca.add(CA_P0);
                *sh.add(2) = *ca.add(CA_P1);
                *sh.add(3) = *ca.add(CA_P2);
                *sh.add(4) = *ca.add(CA_P3);
                *sh.add(5) = *ca.add(CA_P4);
            }
            thread::sync_threads();
            seen_seq = seen_seq.wrapping_add(1);
            let cmd = *sh_ro.add(0);
            if cmd == 3 {
                break (*sh_ro.add(1), *sh_ro.add(2), *sh_ro.add(3), *sh_ro.add(4));
            }
            topk_zero_hist4096(sh_s, tid_s);
            thread::sync_threads();
            if cmd == 1 && slice_len > 0 {
                let lo_r = *sh_ro.add(1);
                let hi_r = *sh_ro.add(2);
                let mask_r = *sh_ro.add(3);
                let pref_r = *sh_ro.add(4);
                let shf_r = *sh_ro.add(5);
                let mut i_s = tid;
                while i_s < slice_len {
                    let ek = topk_extract_exact_key(*slice_ptr.add(i_s));
                    if ek >= lo_r && ek <= hi_r && (ek & mask_r) == pref_r {
                        let _ = topk_atom_inc_sh(sh_hist_s, (ek >> shf_r) & 0xFFFu32);
                    }
                    i_s += BLOCK;
                }
            } else if cmd == 2 && slice_len > 0 {
                let lo_r = *sh_ro.add(1);
                let mg_r = *sh_ro.add(2);
                let pg_r = *sh_ro.add(3);
                let sg_r = *sh_ro.add(4);
                let mut i_s = tid;
                while i_s < slice_len {
                    let ek = topk_extract_exact_key(*slice_ptr.add(i_s));
                    if ek == lo_r {
                        let inv_g = 0xFFFF_FFFFu32 - (g_start + (i_s as u32));
                        if (inv_g & mg_r) == pg_r {
                            let _ = topk_atom_inc_sh(sh_hist_s, (inv_g >> sg_r) & 0xFFFu32);
                        }
                    }
                    i_s += BLOCK;
                }
            }
            thread::sync_threads();
            let mut b2 = tid;
            while b2 < 4096 {
                let c = *sh_hist.add(b2);
                if c != 0 {
                    s7_red_relaxed_gpu_add_u32(g_hist.add(b2), c);
                }
                b2 += BLOCK;
            }
            thread::sync_threads();
            if tid == 0 {
                let _ = s7_atom_release_gpu_add_u32(ca.add(CA_ARR_H), 1);
            }
        }
    };

    // Fence Phase 2 before Phase 3/4 reuses `sh` / `cand_a[CA_FINAL..]`.
    ptx_asm!(
        "",
        inout("+l") sh_s,
        inout("+r") bx_s,
        inout("+r") tid_s,
        inout("+l") src_s,
        inout("+l") ca_s,
        inout("+r") n_val,
        inout("+l") out_s,
        inout("+l") cnt_s,
        inout("+r") lo,
        inout("+r") hi_incl,
        inout("+r") inv_g_lo,
        inout("+r") inv_g_hi_incl,
        clobber("memory"),
    );

    let tid = tid_s as usize;
    let ca = ca_s as *mut u32;
    let chunk = (n_val + MCTA_K - 1) >> 6;
    let g_start = bx_s.saturating_mul(chunk).min(n_val);
    let g_end = (bx_s + 1).saturating_mul(chunk).min(n_val);
    let slice_len = (g_end - g_start) as usize;
    let slice_ptr = (src_s as *const f32).add(g_start as usize);

    // Phase 3: All 64 CTAs collect strictly-above & threshold-tie candidates in parallel into `cand_a`.
    if slice_len > 0 {
        let ca_cnt_gt = ca.add(CA_CNT_GT);
        let ca_cnt_eq = ca.add(CA_CNT_EQ);
        let ca_final = ca.add(CA_FINAL);
        let ca_ties = ca.add(CA_TIES);
        macro_rules! collect_mcta {
            ($ek:expr, $g:expr) => {{
                let ek_v: u32 = $ek;
                let g_v: u32 = $g;
                let inv_g = 0xFFFF_FFFFu32 - g_v;
                if ek_v > hi_incl || (ek_v >= lo && inv_g > inv_g_hi_incl) {
                    let pos = s7_atom_relaxed_gpu_add_u32(ca_cnt_gt, 1);
                    if pos < IDX_TOP_K {
                        *ca_final.add(pos as usize) = g_v;
                    }
                } else if ek_v >= lo && inv_g >= inv_g_lo {
                    let eq_pos = s7_atom_relaxed_gpu_add_u32(ca_cnt_eq, 1);
                    if eq_pos < MAX_NUM_TIE {
                        let tp = ca_ties.add((eq_pos as usize) << 1);
                        *tp = ek_v;
                        *tp.add(1) = g_v;
                    }
                }
            }};
        }
        let peel = ((4usize - (((slice_ptr as usize) >> 2) & 3)) & 3).min(slice_len);
        if tid < peel {
            collect_mcta!(
                topk_extract_exact_key(*slice_ptr.add(tid)),
                g_start + tid_s
            );
        }
        let vec_ptr = slice_ptr.add(peel);
        let rem = slice_len - peel;
        let num_full = rem >> 2;
        let tail_start = peel + (num_full << 2);
        let mut vi = tid;
        while vi < num_full {
            let p4 = vec_ptr.add(vi << 2);
            let g0 = g_start + (peel as u32) + ((vi as u32) << 2);
            let (v0, v1, v2, v3): (f32, f32, f32, f32);
            ptx_asm!(
                "ld.global.v4.f32 {%0,%1,%2,%3}, [%4];",
                out("=f") v0,
                out("=f") v1,
                out("=f") v2,
                out("=f") v3,
                in("l") p4,
            );
            collect_mcta!(topk_extract_exact_key(v0), g0);
            collect_mcta!(topk_extract_exact_key(v1), g0 + 1);
            collect_mcta!(topk_extract_exact_key(v2), g0 + 2);
            collect_mcta!(topk_extract_exact_key(v3), g0 + 3);
            vi += BLOCK;
        }
        if tid < slice_len - tail_start {
            let off = tail_start + tid;
            collect_mcta!(
                topk_extract_exact_key(*slice_ptr.add(off)),
                g_start + (off as u32)
            );
        }
    }
    thread::sync_threads();
    if tid == 0 {
        let _ = s7_atom_release_gpu_add_u32(ca.add(CA_ARR_COL), 1);
    }

    // Phase 4 + 5: CTA 0 pulls survivors into SMEM, resolves ties, bitonic-sorts, and emits `out_ids`.
    if bx_s == 0 {
        if tid == 0 {
            while s7_ld_relaxed_gpu_u32(ca.add(CA_ARR_COL)) < MCTA_K {}
            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
        }
        thread::sync_threads();

        let above_count = (*ca.add(CA_CNT_GT)).min(IDX_TOP_K);
        let tie_count = (*ca.add(CA_CNT_EQ)).min(MAX_NUM_TIE);
        let sh = sh_s as *mut u32;
        let sh_final = sh.add(SH_FINAL_OFF);
        let sh_ties = sh.add(SH_TIES_OFF);
        let ca_final = ca.add(CA_FINAL);
        let ca_ties = ca.add(CA_TIES);

        let mut i_f = tid_s;
        while i_f < above_count {
            *sh_final.add(i_f as usize) = *ca_final.add(i_f as usize);
            i_f += BLOCK as u32;
        }
        let mut i_t = tid_s;
        while i_t < tie_count {
            let p_dst = sh_ties.add((i_t as usize) << 1);
            let p_src = ca_ties.add((i_t as usize) << 1);
            *p_dst = *p_src;
            *p_dst.add(1) = *p_src.add(1);
            i_t += BLOCK as u32;
        }
        thread::sync_threads();

        select_top512_finish_ties_and_sort(
            sh_s,
            tid_s,
            lo,
            hi_incl,
            inv_g_lo,
            inv_g_hi_incl,
            above_count,
            tie_count,
            out_s,
            cnt_s,
        );
    }
}

/// Stage Q3 driver: L2-windowed Lightning Indexer score MMA + single-level deterministic
/// 12-bit FP16 coarse-histogram Top-512 selection (`select_top512_hist12`) synchronized
/// exclusively via `super::fused::sub_bar_sync` (`2` uniform barriers per `q0` window across
/// all `376` CTAs for every `rows in 1..=2048` and `total_seq in 1..=1_000_000+`, zero
/// `PP_IDX_CAND_A`/`PP_IDX_CAND_B` traffic).
#[inline(always)]
unsafe fn qsa_idx_run_pre(args_u: u64, sh_u: u64, bx_u: u32, tid_u: u32, l_u: u32) {
    let mut args_s = args_u;
    let mut sh_s = sh_u;
    let mut bx_s = bx_u;
    let mut tid_s = tid_u;
    let mut l_s = l_u;
    ptx_asm!(
        "",
        inout("+l") args_s,
        inout("+l") sh_s,
        inout("+r") bx_s,
        inout("+r") tid_s,
        inout("+r") l_s,
        clobber("memory"),
    );

    let rows_init = arg_u64(args_s, PP_ROWS) as u32;
    let prefix_init = arg_u64(args_s, PP_PREFIX) as u32;
    let total_blocks_init = ((prefix_init + rows_init) >> 2).max(1);
    let w_scores = (IDX_MAX_SCORES_F32 / (total_blocks_init as usize)).max(1);
    let mut q_win_z = (rows_init as usize).min(w_scores).max(1);
    if q_win_z > 16 {
        q_win_z &= !15;
    }
    let mut q_win_u = q_win_z as u32;
    let sub_done0 = arg_u64(args_s, PP_SUB_DONE) as *const u64;
    let _ = super::fused::ld_relaxed_gpu_u64(sub_done0);
    let mut q0_u = 0u32;

    ptx_asm!(
        "",
        inout("+l") args_s,
        inout("+l") sh_s,
        inout("+r") bx_s,
        inout("+r") tid_s,
        inout("+r") l_s,
        inout("+r") q0_u,
        inout("+r") q_win_u,
        clobber("memory"),
    );

    while q0_u < (arg_u64(args_s, PP_ROWS) as u32) {
        let rows_w = arg_u64(args_s, PP_ROWS) as u32;
        let prefix_w = arg_u64(args_s, PP_PREFIX) as u32;
        let tblk_w = (prefix_w + rows_w) >> 2;
        let cur_w_u = (rows_w - q0_u).min(q_win_u);

        // Phase Q3a: Score MMA into L2-sized window `scores[cur_w, total_blocks]` (<= 64 MiB).
        idx_score_mma_window(
            args_s,
            sh_s,
            bx_s,
            tid_s,
            l_s,
            q0_u as usize,
            cur_w_u as usize,
            tblk_w as usize,
        );
        ptx_asm!(
            "",
            inout("+l") args_s,
            inout("+l") sh_s,
            inout("+r") bx_s,
            inout("+r") tid_s,
            inout("+r") l_s,
            inout("+r") q0_u,
            inout("+r") q_win_u,
            clobber("memory"),
        );
        {
            let sub_done = arg_u64(args_s, PP_SUB_DONE) as *mut u64;
            let sub_grp = arg_u64(args_s, PP_SUB_GRP) as *mut u64;
            let mut dummy_t = 0u64;
            super::fused::sub_bar_sync(
                bx_s as usize,
                tid_s as usize,
                sub_done,
                sub_grp,
                &mut dummy_t,
            );
        }

        // Phase Q3b: Single-level 12-bit FP16 coarse-histogram Top-512 (1 CTA per query row,
        // arbitrary `valid_lim` up to 1M+ tokens, zero `cand_a`/`cand_b` global staging).
        {
            let rows_l = arg_u64(args_s, PP_ROWS) as u32;
            let prefix_l = arg_u64(args_s, PP_PREFIX) as u32;
            let tblk_l = (prefix_l + rows_l) >> 2;
            let cur_w_l = (rows_l - q0_u).min(q_win_u);
            let mut lq = bx_s;
            while lq < cur_w_l {
                let q_abs = q0_u + lq;
                let comp = (prefix_l + q_abs + 1) >> 2;
                let valid_lim = comp.min(tblk_l);
                let srow = (arg_u64(args_s, PP_IDX_SCORES) as *const f32)
                    .add((lq as usize) * (tblk_l as usize)) as u64;
                let bids = (arg_u64(args_s, PP_IDX_BLOCK_IDS) as *mut i32)
                    .add((q_abs as usize) * 512) as u64;
                let cnts =
                    (arg_u64(args_s, PP_IDX_COUNTS) as *mut i32).add(q_abs as usize) as u64;
                select_top512_hist12(sh_s, tid_s, srow, valid_lim, bids, cnts);
                lq += FUSED_CTAS as u32;
            }
        }

        ptx_asm!(
            "",
            inout("+l") args_s,
            inout("+l") sh_s,
            inout("+r") bx_s,
            inout("+r") tid_s,
            inout("+r") l_s,
            inout("+r") q0_u,
            inout("+r") q_win_u,
            clobber("memory"),
        );
        {
            let sub_done = arg_u64(args_s, PP_SUB_DONE) as *mut u64;
            let sub_grp = arg_u64(args_s, PP_SUB_GRP) as *mut u64;
            let mut dummy_t = 0u64;
            super::fused::sub_bar_sync(
                bx_s as usize,
                tid_s as usize,
                sub_done,
                sub_grp,
                &mut dummy_t,
            );
        }

        let rows_end = arg_u64(args_s, PP_ROWS) as u32;
        q0_u += (rows_end - q0_u).min(q_win_u);
    }
    ptx_asm!("", clobber("memory"));
}

/// Stage Q4: Dual-Mode K8V4 Tensor Core Attention (`12` Q-heads packed into `M = 16`,
/// `2 seq_w x 4 d_w` = `8` warps, `N_KV = 32` tile, exact `24,576 B` SMEM, `~88` GPRs, `0` spills).
/// Supports Dense All-Select (`pos < 2051` or `!sparse`) + Sparse Top-512 + unconditional
/// `(pos + 1) & 3` live tail, Pure FP16 `QK^T` (`PP_FLAGS & 4 == 0`) OR Hybrid MXFP8 `QK^T`
/// (`PP_FLAGS & 4 != 0`), and fused single-pass H256 + `sigmoid(gate)` + optional `b.qsa_e4m3`/`b.qsa_sc`
/// epilogue (`PP_FLAGS & 2 != 0`) or split-K `d_attn_part` storeback (`PP_FLAGS & 2 == 0`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn qsa_k8v4_tc_attn(
    dt_u: u64,
    args_u: u64,
    sh_u: u64,
    bx_u: u32,
    tid_u: u32,
    l_u: u32,
    sparse_active: bool,
) {
    let mut dt_s = dt_u;
    let mut args_s = args_u;
    let mut sh_s = sh_u;
    let mut bx_s = bx_u;
    let mut tid_s = tid_u;
    let mut l_s = l_u;
    let mut sp_s = if sparse_active { 1u32 } else { 0u32 };
    ptx_asm!(
        "",
        inout("+l") dt_s,
        inout("+l") args_s,
        inout("+l") sh_s,
        inout("+r") bx_s,
        inout("+r") tid_s,
        inout("+r") l_s,
        inout("+r") sp_s,
        clobber("memory"),
    );

    let rows_init = arg_u64(args_s, PP_ROWS) as u32;
    let pp_flags_init = arg_u64(args_s, PP_FLAGS) as u32;
    let eff_chunks_init = if (pp_flags_init & 2) != 0 {
        1u32
    } else {
        arg_u64(args_s, PP_CHUNKS) as u32
    };
    let mut nv: u32 = rows_init * 2 * eff_chunks_init;
    let mut vb: u32 = bx_s;

    while vb < nv {
        // Phase 1: Stage Q[12 heads x 256 dims] (padded to 16 rows) into sh[0..8192).
        // Fence ensures Q-staging pointers (`qbase`/`qstride_b`/`qrow_ptr`) die before KV loop.
        ptx_asm!(
            "",
            inout("+l") dt_s,
            inout("+l") args_s,
            inout("+l") sh_s,
            inout("+r") vb,
            inout("+r") nv,
            inout("+r") tid_s,
            inout("+r") l_s,
            inout("+r") sp_s,
            clobber("memory"),
        );
        // W4 causal empty-chunk fast-skip (split-K mode, `1 < eff_chunks <= 128`, CTA-uniform):
        // when `c_u * kv_per_u >= kv_total_u` (strictly above causal diagonal for early `q`),
        // skip Phase 1 Q load/quantize, Phase 2, and Phase 3 SMEM epilogue (`pre_merge_pair2`
        // skips `partl == 0.0` chunks without reading `d_attn_part`).
        let mut skip_empty = false;
        {
            let pp_flags_chk = arg_u64(args_s, PP_FLAGS) as u32;
            if (pp_flags_chk & 2) == 0 {
                let eff_ch_chk = arg_u64(args_s, PP_CHUNKS) as u32;
                if eff_ch_chk > 1 && eff_ch_chk <= 128 {
                    let rows_chk = arg_u64(args_s, PP_ROWS) as u32;
                    let c_chk = vb / (rows_chk * 2);
                    let rem_chk = vb % (rows_chk * 2);
                    let kvh_chk = rem_chk & 1;
                    let q_chk = rows_chk - 1 - (rem_chk >> 1);
                    let n_pos_chk = (arg_u64(args_s, PP_PREFIX) as u32) + q_chk + 1;
                    let kv_tot_chk = if sp_s != 0 && (n_pos_chk >> 2) > 512 {
                        let counts_all = arg_u64(args_s, PP_IDX_COUNTS) as *const i32;
                        let kc = (*counts_all.add(q_chk as usize)).max(0).min(512) as u32;
                        kc * 4
                    } else {
                        n_pos_chk
                    };
                    let kv_per_chk = (kv_tot_chk + eff_ch_chk - 1) / eff_ch_chk;
                    if c_chk * kv_per_chk >= kv_tot_chk {
                        if tid_s < 12 {
                            let dt = dt_s as *const u64;
                            let partm = mg_ptr(dt, MG_D_ATTN_PARTM) as *mut f32;
                            let partl = mg_ptr(dt, MG_D_ATTN_PARTL) as *mut f32;
                            let h = (kvh_chk * 12 + tid_s) as usize;
                            let idx = ((q_chk as usize) * 24 + h) * (eff_ch_chk as usize)
                                + (c_chk as usize);
                            *partm.add(idx) = -1e30f32;
                            *partl.add(idx) = 0.0f32;
                        }
                        skip_empty = true;
                    }
                }
            }
        }
        if skip_empty {
            vb += FUSED_CTAS as u32;
            continue;
        }
        {
            let tid = tid_s as usize;
            let warp_id = tid >> 5;
            let lane = tid & 31;
            let rows_q = arg_u64(args_s, PP_ROWS) as u32;
            // W4 LPT + KV-head L2 pairing: schedule heaviest `q = rows-1` down to `0` with
            // `(kvh=0, kvh=1)` adjacent so both KV halves share L2 `pagetbl`/`kscale`/`vscale`
            // and the partial tail wave executes only the shortest early-causal queries.
            let rem_q = vb % (rows_q * 2);
            let kvh = (rem_q & 1) as usize;
            let q = (rows_q - 1 - (rem_q >> 1)) as usize;
            let hybrid_fp8 = (arg_u64(args_s, PP_FLAGS) & 4) != 0;
            let qbase = arg_u64(args_s, PP_QROWS);
            let qstride_b = arg_u64(args_s, PP_QSTRIDE) * 4;
            let qrow_ptr = (qbase + (q as u64) * qstride_b) as *const f32;
            let sh_bytes = sh_s as *mut u8;

            if !hybrid_fp8 {
                let mut i = 0usize;
                while i < 8 {
                    let idx = i * 256 + tid;
                    let row = idx >> 7; // 0..15
                    let pair = idx & 127; // 0..127 (2 dims per pair)
                    let blk = pair >> 2; // 0..31 (16 B block)
                    let sub = pair & 3; // 0..3 (4 B f16x2 word)
                    let swiz_blk = blk ^ (row & 7);
                    let dst = sh_bytes.add(row * 512 + swiz_blk * 16 + sub * 4) as *mut u32;
                    if row < 12 {
                        let qp = qrow_ptr.add((kvh * 12 + row) * 256 + pair * 2);
                        *dst = cvt_rn_f16x2(*qp, *qp.add(1));
                    } else {
                        *dst = 0u32;
                    }
                    i += 1;
                }
            } else {
                let q_sc = sh_bytes.add(4096); // [8 k_groups][24 rows] UE8M0
                let mut g_idx = warp_id;
                while g_idx < 96 {
                    let row = g_idx >> 3; // 0..11
                    let kg = g_idx & 7; // 0..7
                    let qv = *qrow_ptr.add((kvh * 12 + row) * 256 + kg * 32 + lane);
                    let mut amax = qv.abs();
                    let mut off = 16u32;
                    while off > 0 {
                        let ov = warp::shuffle_xor_f32(amax, off);
                        if ov > amax {
                            amax = ov;
                        }
                        off >>= 1;
                    }
                    let sb = super::prompt_mma::pm_ue8m0_for_e4m3(amax);
                    let qsc = super::prompt_mma::pm_ue8m0_inv(sb);
                    let qs = qv * qsc;
                    let qs_odd = warp::shuffle_xor_f32(qs, 1);
                    if (lane & 1) == 0 {
                        let blk = kg * 2 + (lane >> 4);
                        let off16 = lane & 15;
                        let swiz_blk = blk ^ (row & 7);
                        *(sh_bytes.add(row * 256 + swiz_blk * 16 + off16) as *mut u16) =
                            super::prompt_mma::pm_cvt_e4m3x2(qs, qs_odd);
                    }
                    if lane == 0 {
                        *q_sc.add(kg * 24 + row) = sb;
                    }
                    g_idx += 8;
                }
                // Zero padded Q rows 12..16 (1,024 B = 256 u32s) and fill 0x7F scale guard rows 12..24.
                *(sh_bytes.add(12 * 256 + tid * 4) as *mut u32) = 0u32;
                if tid < 96 {
                    let kg = tid / 12;
                    let r_pad = 12 + (tid % 12);
                    *q_sc.add(kg * 24 + r_pad) = 0x7Fu8;
                }
            }
        }
        thread::sync_threads();
        ptx_asm!(
            "",
            inout("+l") dt_s,
            inout("+l") args_s,
            inout("+l") sh_s,
            inout("+r") vb,
            inout("+r") nv,
            inout("+r") tid_s,
            inout("+r") l_s,
            inout("+r") sp_s,
            clobber("memory"),
        );

        // Phase 2: Minimal `u32` KV loop bounds + online softmax + Tensor Core K/V loop.
        let rows_u = arg_u64(args_s, PP_ROWS) as u32;
        let pp_flags = arg_u64(args_s, PP_FLAGS) as u32;
        let eff_chunks_u = if (pp_flags & 2) != 0 {
            1u32
        } else {
            arg_u64(args_s, PP_CHUNKS) as u32
        };
        let c_u = vb / (rows_u * 2);
        let rem_u = vb % (rows_u * 2);
        let kvh_u = rem_u & 1;
        let q_u = rows_u - 1 - (rem_u >> 1);
        let prefix_u = arg_u64(args_s, PP_PREFIX) as u32;
        let n_pos_u = prefix_u + q_u + 1;
        let use_sparse_u: u32 = if sp_s != 0 && (n_pos_u >> 2) > 512 {
            1
        } else {
            0
        };
        let k_cnt_u: u32 = if use_sparse_u != 0 {
            let counts_all = arg_u64(args_s, PP_IDX_COUNTS) as *const i32;
            (*counts_all.add(q_u as usize)).max(0).min(512) as u32
        } else {
            0u32
        };
        // Wave-9 Rank 3: decouple the `k_cnt_u * 4` (`2048` = `64` exact `N_KV=32` TC tiles)
        // selected prefix from the `<= 3` unpooled causal tail tokens (`n_pos_u & 3`), merged
        // in Phase 3 without wasting a 65th 32-row TC tile.
        let kv_total_u = if use_sparse_u != 0 {
            k_cnt_u * 4
        } else {
            n_pos_u
        };
        let kv_per_u = if eff_chunks_u == 1 {
            kv_total_u
        } else {
            (kv_total_u + eff_chunks_u - 1) / eff_chunks_u
        };
        let kv_begin_u = (c_u * kv_per_u).min(kv_total_u);
        let kv_end_u = (kv_begin_u + kv_per_u).min(kv_total_u);
        // Pack (kvh: bit 0, use_sparse: bit 1, hybrid_fp8: bit 2) into 1 GPR.
        let mode_bits: u32 =
            kvh_u | (use_sparse_u << 1) | (if (pp_flags & 4) != 0 { 4u32 } else { 0u32 });

        // Online softmax state + 8 N-tiles x 4 f32 = 32 scalar O accumulators (`0` stack arrays!).
        let mut m0 = -1e30f32;
        let mut l0 = 0.0f32;
        let mut m1 = -1e30f32;
        let mut l1 = 0.0f32;
        let (mut o0_0, mut o0_1, mut o0_2, mut o0_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut o1_0, mut o1_1, mut o1_2, mut o1_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut o2_0, mut o2_1, mut o2_2, mut o2_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut o3_0, mut o3_1, mut o3_2, mut o3_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut o4_0, mut o4_1, mut o4_2, mut o4_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut o5_0, mut o5_1, mut o5_2, mut o5_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut o6_0, mut o6_1, mut o6_2, mut o6_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut o7_0, mut o7_1, mut o7_2, mut o7_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

        let mut tile_base = kv_begin_u;
        while tile_base < kv_end_u {
            // Sub-phase A: Resolve `phys_u` and stage K[32][256] into sh_kv.
            // Zero-instruction `ptx_asm!` on loop-local copies prevents LLVM LICM from
            // hoisting ~28 SMEM addresses and global K/V base pointers out of `while tile_base`.
            let phys_u: u32 = {
                let mut sh_a = sh_s;
                let mut dt_a = dt_s;
                let mut args_a = args_s;
                let mut tid_a = tid_s;
                ptx_asm!(
                    "",
                    inout("+l") sh_a,
                    inout("+l") dt_a,
                    inout("+l") args_a,
                    inout("+r") tid_a,
                );
                let tv = (tid_a >> 3) as usize;
                let chunk = (tid_a & 7) as usize;
                let kv_idx = tile_base + (tv as u32);
                let kv_valid = kv_idx < kv_end_u;
                let phys: u32 = if kv_valid {
                    let p: u32 = if (mode_bits & 2) == 0 {
                        kv_idx
                    } else {
                        // Prefix-only TC loop (`kv_idx < k_cnt_u * 4` strictly; zero tail branch).
                        let blk_row = (arg_u64(args_a, PP_IDX_BLOCK_IDS) as *const i32)
                            .add((q_u as usize) * 512);
                        let bid = *blk_row.add((kv_idx >> 2) as usize) as u32;
                        bid * 4 + (kv_idx & 3)
                    };
                    let pagetbl = arg_u64(args_a, PP_PAGETBL) as *const u32;
                    if pagetbl.is_null() {
                        p
                    } else {
                        let max_pages = arg_u64(args_a, PP_MAX_PAGES) as usize;
                        let si = arg_u64(args_a, PP_SI) as usize;
                        let pp = *pagetbl.add(si * max_pages + (p >> 9) as usize);
                        if pp == u32::MAX {
                            ptx_asm!("trap;");
                        }
                        pp * 512 + (p & 511)
                    }
                } else {
                    0u32
                };

                let sh_kv = (sh_a as *mut u8).add(8192);
                let kvh = (mode_bits & 1) as usize;
                if (mode_bits & 4) == 0 {
                    if kv_valid {
                        let qidx = ((l_s + 1) / 4 - 1) as usize;
                        let maxp = arg_u64(args_a, PP_MAXP) as usize;
                        let layer_cbase = if arg_u64(args_a, PP_PAGETBL) == 0 {
                            qidx * maxp + (arg_u64(args_a, PP_SICBASE) as usize)
                        } else {
                            qidx * maxp
                        };
                        let slot = layer_cbase + (phys as usize);
                        let dt = dt_a as *const u64;
                        if chunk == 0 {
                            let vp_pf = (mg_ptr(dt, super::qsa_kv::MG_D_VCODE as usize)
                                as *const u8)
                                .add(slot * 256 + kvh * 128);
                            let vs_pf = (mg_ptr(dt, super::qsa_kv::MG_D_VSCALE as usize)
                                as *const u8)
                                .add(slot * 32 + kvh * 16);
                            ptx_asm!("prefetch.global.L2 [%0];", in("l") vp_pf);
                            ptx_asm!("prefetch.global.L2 [%0];", in("l") vs_pf);
                        }
                        let kf = e8m0_to_f32(
                            *(mg_ptr(dt, super::qsa_kv::MG_D_KSCALE as usize) as *const u8)
                                .add(slot * 4 + kvh * 2 + (chunk >> 2)),
                        );
                        let kp = (mg_ptr(dt, super::qsa_kv::MG_D_KCODE as usize) as *const u8)
                            .add(slot * 512 + kvh * 256 + chunk * 32);
                        let (mut k0, mut k1, mut k2, mut k3): (u32, u32, u32, u32);
                        macro_rules! store_k_fp16_blk {
                            ($boff:expr, $w0:expr, $w1:expr) => {{
                                let swiz = (chunk * 4 + ($boff)) ^ (tv & 7);
                                let dp = sh_kv.add(tv * 512 + swiz * 16) as *mut u32;
                                let (a, b) = cvt_e4m3x2_f32_hw(($w0) & 0xFFFF);
                                *dp = cvt_rn_f16x2(a * kf, b * kf);
                                let (c, d) = cvt_e4m3x2_f32_hw(($w0) >> 16);
                                *dp.add(1) = cvt_rn_f16x2(c * kf, d * kf);
                                let (e, f) = cvt_e4m3x2_f32_hw(($w1) & 0xFFFF);
                                *dp.add(2) = cvt_rn_f16x2(e * kf, f * kf);
                                let (g, h) = cvt_e4m3x2_f32_hw(($w1) >> 16);
                                *dp.add(3) = cvt_rn_f16x2(g * kf, h * kf);
                            }};
                        }
                        ptx_asm!(
                            "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                            out("=r") k0,
                            out("=r") k1,
                            out("=r") k2,
                            out("=r") k3,
                            in("l") kp
                        );
                        store_k_fp16_blk!(0, k0, k1);
                        store_k_fp16_blk!(1, k2, k3);
                        ptx_asm!(
                            "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                            out("=r") k0,
                            out("=r") k1,
                            out("=r") k2,
                            out("=r") k3,
                            in("l") kp.add(16)
                        );
                        store_k_fp16_blk!(2, k0, k1);
                        store_k_fp16_blk!(3, k2, k3);
                    } else {
                        let mut bo = 0usize;
                        while bo < 4 {
                            let swiz = (chunk * 4 + bo) ^ (tv & 7);
                            let dp = sh_kv.add(tv * 512 + swiz * 16) as *mut u64;
                            *dp = 0;
                            *dp.add(1) = 0;
                            bo += 1;
                        }
                    }
                } else {
                    let k_sc = sh_kv.add(8192); // [2 halves][32 kv_rows] UE8M0
                    let swiz0 = (chunk * 2) ^ (tv & 7);
                    let swiz1 = (chunk * 2 + 1) ^ (tv & 7);
                    let dp0 = sh_kv.add(tv * 256 + swiz0 * 16);
                    let dp1 = sh_kv.add(tv * 256 + swiz1 * 16);
                    let mut slot_pf = 0usize;
                    if kv_valid {
                        let qidx = ((l_s + 1) / 4 - 1) as usize;
                        let maxp = arg_u64(args_a, PP_MAXP) as usize;
                        let layer_cbase = if arg_u64(args_a, PP_PAGETBL) == 0 {
                            qidx * maxp + (arg_u64(args_a, PP_SICBASE) as usize)
                        } else {
                            qidx * maxp
                        };
                        let slot = layer_cbase + (phys as usize);
                        slot_pf = slot;
                        let dt = dt_a as *const u64;
                        let kp = (mg_ptr(dt, super::qsa_kv::MG_D_KCODE as usize) as *const u8)
                            .add(slot * 512 + kvh * 256 + chunk * 32);
                        cp_async16(dp0, kp);
                        cp_async16(dp1, kp.add(16));
                    } else {
                        *(dp0 as *mut u64) = 0;
                        *((dp0 as *mut u64).add(1)) = 0;
                        *(dp1 as *mut u64) = 0;
                        *((dp1 as *mut u64).add(1)) = 0;
                        if (chunk & 3) == 0 {
                            *k_sc.add((chunk >> 2) * 32 + tv) = 0x7Fu8;
                        }
                    }
                    cp_commit();
                    if kv_valid {
                        let dt = dt_a as *const u64;
                        if (chunk & 3) == 0 {
                            let half = chunk >> 2;
                            *k_sc.add(half * 32 + tv) =
                                *(mg_ptr(dt, super::qsa_kv::MG_D_KSCALE as usize) as *const u8)
                                    .add(slot_pf * 4 + kvh * 2 + half);
                            if (mode_bits & 2) == 0
                                && kv_idx + 32 < kv_end_u
                                && (kv_idx & 511) + 32 < 512
                            {
                                let kc_nxt = (mg_ptr(dt, super::qsa_kv::MG_D_KCODE as usize)
                                    as *const u8)
                                    .add((slot_pf + 32) * 512 + kvh * 256 + half * 128);
                                ptx_asm!("prefetch.global.L2 [%0];", in("l") kc_nxt);
                            }
                        }
                        if chunk == 0 {
                            let vp_pf = (mg_ptr(dt, super::qsa_kv::MG_D_VCODE as usize)
                                as *const u8)
                                .add(slot_pf * 256 + kvh * 128);
                            let vs_pf = (mg_ptr(dt, super::qsa_kv::MG_D_VSCALE as usize)
                                as *const u8)
                                .add(slot_pf * 32 + kvh * 16);
                            ptx_asm!("prefetch.global.L2 [%0];", in("l") vp_pf);
                            ptx_asm!("prefetch.global.L2 [%0];", in("l") vs_pf);
                        }
                    }
                    cp_wait(0);
                }
                phys
            };
            thread::sync_threads();

            // Sub-phase B: QK^T Tensor Core MMA over warp's 64 D-dims (d_w*64..+64).
            let (mut s0_0, mut s0_1, mut s0_2, mut s0_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut s1_0, mut s1_1, mut s1_2, mut s1_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            {
                let mut sh_b = sh_s;
                let mut tid_b = tid_s;
                ptx_asm!("", inout("+l") sh_b, inout("+r") tid_b);
                let sh_bytes_b = sh_b as *mut u8;
                let sh_kv_b = sh_bytes_b.add(8192);
                let warp_id_b = (tid_b >> 5) as usize;
                let lane_b = (tid_b & 31) as usize;
                let seq_w_b = warp_id_b >> 2;
                let d_w_b = warp_id_b & 3;
                let a_mat = lane_b >> 3;
                let a_r_in = (lane_b & 7) + ((a_mat & 1) << 3);
                let a_half = a_mat >> 1;
                let b_mat = (lane_b >> 3) & 1;
                let b_lane_r = lane_b & 7;

                if (mode_bits & 4) == 0 {
                    let mut k_step = 0u32;
                    while k_step < 4 {
                        ptx_asm!("", inout("+r") k_step);
                        let blk_base = d_w_b * 8 + (k_step as usize) * 2;
                        let a_blk = (blk_base + a_half) ^ (a_r_in & 7);
                        let a_addr = shared::cvta_generic_to_shared_u32(
                            sh_bytes_b.add(a_r_in * 512 + a_blk * 16),
                        );
                        let (a0, a1, a2, a3): (u32, u32, u32, u32);
                        ptx_asm!(
                            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                            out("=r") a0,
                            out("=r") a1,
                            out("=r") a2,
                            out("=r") a3,
                            in("r") a_addr,
                        );
                        let br0 = seq_w_b * 16 + b_lane_r;
                        let b_blk0 = (blk_base + b_mat) ^ (br0 & 7);
                        let b_addr0 = shared::cvta_generic_to_shared_u32(
                            sh_kv_b.add(br0 * 512 + b_blk0 * 16),
                        );
                        let (b00, b01): (u32, u32);
                        ptx_asm!(
                            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                            out("=r") b00,
                            out("=r") b01,
                            in("r") b_addr0,
                        );
                        mma_m16n8k16_f16(
                            &mut s0_0, &mut s0_1, &mut s0_2, &mut s0_3, a0, a1, a2, a3, b00, b01,
                        );

                        let br1 = br0 + 8;
                        let b_blk1 = (blk_base + b_mat) ^ (br1 & 7);
                        let b_addr1 = shared::cvta_generic_to_shared_u32(
                            sh_kv_b.add(br1 * 512 + b_blk1 * 16),
                        );
                        let (b10, b11): (u32, u32);
                        ptx_asm!(
                            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                            out("=r") b10,
                            out("=r") b11,
                            in("r") b_addr1,
                        );
                        mma_m16n8k16_f16(
                            &mut s1_0, &mut s1_1, &mut s1_2, &mut s1_3, a0, a1, a2, a3, b10, b11,
                        );
                        k_step += 1;
                    }
                } else {
                    let q_sc = sh_bytes_b.add(4096);
                    let k_sc = sh_kv_b.add(8192);
                    let b_sf_lane = lane_b >> 2;
                    let sfa_rr = ((lane_b & 1) << 3) | (lane_b >> 2);
                    let half = d_w_b >> 1;
                    let sfb0 = *k_sc.add(half * 32 + seq_w_b * 16 + b_sf_lane) as u32;
                    let sfb1 = *k_sc.add(half * 32 + seq_w_b * 16 + 8 + b_sf_lane) as u32;
                    let mut k_step = 0u32;
                    while k_step < 2 {
                        ptx_asm!("", inout("+r") k_step);
                        let ks_z = k_step as usize;
                        let kg = d_w_b * 2 + ks_z;
                        let blk_base = d_w_b * 4 + ks_z * 2;
                        let a_blk = (blk_base + a_half) ^ (a_r_in & 7);
                        let a_addr = shared::cvta_generic_to_shared_u32(
                            sh_bytes_b.add(a_r_in * 256 + a_blk * 16),
                        );
                        let (a0, a1, a2, a3): (u32, u32, u32, u32);
                        ptx_asm!(
                            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                            out("=r") a0,
                            out("=r") a1,
                            out("=r") a2,
                            out("=r") a3,
                            in("r") a_addr,
                        );
                        let q_fa = q_sc.add(kg * 24);
                        let sfa =
                            (*q_fa.add(sfa_rr) as u32) | ((*q_fa.add(sfa_rr + 4) as u32) << 8);

                        let br0 = seq_w_b * 16 + b_lane_r;
                        let b_blk0 = (blk_base + b_mat) ^ (br0 & 7);
                        let b_addr0 = shared::cvta_generic_to_shared_u32(
                            sh_kv_b.add(br0 * 256 + b_blk0 * 16),
                        );
                        let (b00, b01): (u32, u32);
                        ptx_asm!(
                            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                            out("=r") b00,
                            out("=r") b01,
                            in("r") b_addr0,
                        );
                        mma_m16n8k32_e4m3(
                            &mut s0_0, &mut s0_1, &mut s0_2, &mut s0_3, a0, a1, a2, a3, b00, b01,
                            sfa, sfb0,
                        );

                        let br1 = br0 + 8;
                        let b_blk1 = (blk_base + b_mat) ^ (br1 & 7);
                        let b_addr1 = shared::cvta_generic_to_shared_u32(
                            sh_kv_b.add(br1 * 256 + b_blk1 * 16),
                        );
                        let (b10, b11): (u32, u32);
                        ptx_asm!(
                            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                            out("=r") b10,
                            out("=r") b11,
                            in("r") b_addr1,
                        );
                        mma_m16n8k32_e4m3(
                            &mut s1_0, &mut s1_1, &mut s1_2, &mut s1_3, a0, a1, a2, a3, b10, b11,
                            sfa, sfb1,
                        );
                        k_step += 1;
                    }
                }
            }
            thread::sync_threads();

            // Sub-phase C: Reduce S across d_w=0..4 in S_exch (zero bank conflicts) + exact online softmax.
            let (p_a0, p_a1, p_a2, p_a3): (u32, u32, u32, u32) = {
                let mut sh_c = sh_s;
                let mut tid_c = tid_s;
                ptx_asm!("", inout("+l") sh_c, inout("+r") tid_c);
                let s_exch = (sh_c as *mut f32).add(2048); // [8 warps][8 slots][32 lanes] = 8,192 B
                let warp_id_c = (tid_c >> 5) as usize;
                let lane_c = (tid_c & 31) as usize;
                let seq_w_c = warp_id_c >> 2;
                let d_w_c = warp_id_c & 3;
                let c0_u = ((lane_c & 3) * 2) as u32;

                let se_my = (seq_w_c * 4 + d_w_c) * 256 + lane_c;
                *s_exch.add(se_my + 0 * 32) = s0_0;
                *s_exch.add(se_my + 1 * 32) = s0_1;
                *s_exch.add(se_my + 2 * 32) = s0_2;
                *s_exch.add(se_my + 3 * 32) = s0_3;
                *s_exch.add(se_my + 4 * 32) = s1_0;
                *s_exch.add(se_my + 5 * 32) = s1_1;
                *s_exch.add(se_my + 6 * 32) = s1_2;
                *s_exch.add(se_my + 7 * 32) = s1_3;
                thread::sync_threads();

                let kbase = tile_base + (seq_w_c as u32) * 16;
                if kbase < kv_end_u {
                    let sb0 = seq_w_c * 1024 + lane_c;
                    macro_rules! sum4_s {
                        ($slot:expr) => {{
                            let o = sb0 + ($slot) * 32;
                            (*s_exch.add(o)
                                + *s_exch.add(o + 256)
                                + *s_exch.add(o + 512)
                                + *s_exch.add(o + 768))
                                * 0.0625f32
                        }};
                    }
                    let v_c0 = kbase + c0_u < kv_end_u;
                    let v_c1 = kbase + c0_u + 1 < kv_end_u;
                    let v_c8 = kbase + c0_u + 8 < kv_end_u;
                    let v_c9 = kbase + c0_u + 9 < kv_end_u;

                    let r0_0 = if v_c0 { sum4_s!(0) } else { -1e30f32 };
                    let r0_1 = if v_c1 { sum4_s!(1) } else { -1e30f32 };
                    let r0_2 = if v_c8 { sum4_s!(4) } else { -1e30f32 };
                    let r0_3 = if v_c9 { sum4_s!(5) } else { -1e30f32 };

                    let m0a = if r0_0 > r0_1 { r0_0 } else { r0_1 };
                    let m0b = if r0_2 > r0_3 { r0_2 } else { r0_3 };
                    let mut rm0 = if m0a > m0b { m0a } else { m0b };
                    let rm0_x1 = warp::shuffle_xor_f32(rm0, 1);
                    if rm0_x1 > rm0 {
                        rm0 = rm0_x1;
                    }
                    let rm0_x2 = warp::shuffle_xor_f32(rm0, 2);
                    if rm0_x2 > rm0 {
                        rm0 = rm0_x2;
                    }
                    let mn0 = if rm0 > m0 { rm0 } else { m0 };
                    let alpha0 = (m0 - mn0).exp();
                    let p00 = if v_c0 { (r0_0 - mn0).exp() } else { 0.0f32 };
                    let p01 = if v_c1 { (r0_1 - mn0).exp() } else { 0.0f32 };
                    let p02 = if v_c8 { (r0_2 - mn0).exp() } else { 0.0f32 };
                    let p03 = if v_c9 { (r0_3 - mn0).exp() } else { 0.0f32 };
                    let mut ls0 = p00 + p01 + p02 + p03;
                    ls0 += warp::shuffle_xor_f32(ls0, 1);
                    ls0 += warp::shuffle_xor_f32(ls0, 2);
                    m0 = mn0;
                    l0 = l0 * alpha0 + ls0;

                    let r1_0 = if v_c0 { sum4_s!(2) } else { -1e30f32 };
                    let r1_1 = if v_c1 { sum4_s!(3) } else { -1e30f32 };
                    let r1_2 = if v_c8 { sum4_s!(6) } else { -1e30f32 };
                    let r1_3 = if v_c9 { sum4_s!(7) } else { -1e30f32 };

                    let m1a = if r1_0 > r1_1 { r1_0 } else { r1_1 };
                    let m1b = if r1_2 > r1_3 { r1_2 } else { r1_3 };
                    let mut rm1 = if m1a > m1b { m1a } else { m1b };
                    let rm1_x1 = warp::shuffle_xor_f32(rm1, 1);
                    if rm1_x1 > rm1 {
                        rm1 = rm1_x1;
                    }
                    let rm1_x2 = warp::shuffle_xor_f32(rm1, 2);
                    if rm1_x2 > rm1 {
                        rm1 = rm1_x2;
                    }
                    let mn1 = if rm1 > m1 { rm1 } else { m1 };
                    let alpha1 = (m1 - mn1).exp();
                    let p10 = if v_c0 { (r1_0 - mn1).exp() } else { 0.0f32 };
                    let p11 = if v_c1 { (r1_1 - mn1).exp() } else { 0.0f32 };
                    let p12 = if v_c8 { (r1_2 - mn1).exp() } else { 0.0f32 };
                    let p13 = if v_c9 { (r1_3 - mn1).exp() } else { 0.0f32 };
                    let mut ls1 = p10 + p11 + p12 + p13;
                    ls1 += warp::shuffle_xor_f32(ls1, 1);
                    ls1 += warp::shuffle_xor_f32(ls1, 2);
                    m1 = mn1;
                    l1 = l1 * alpha1 + ls1;

                    macro_rules! rescale_o {
                        ($a:expr, $b:expr, $c:expr, $d:expr) => {{
                            $a *= alpha0;
                            $b *= alpha0;
                            $c *= alpha1;
                            $d *= alpha1;
                        }};
                    }
                    rescale_o!(o0_0, o0_1, o0_2, o0_3);
                    rescale_o!(o1_0, o1_1, o1_2, o1_3);
                    rescale_o!(o2_0, o2_1, o2_2, o2_3);
                    rescale_o!(o3_0, o3_1, o3_2, o3_3);
                    rescale_o!(o4_0, o4_1, o4_2, o4_3);
                    rescale_o!(o5_0, o5_1, o5_2, o5_3);
                    rescale_o!(o6_0, o6_1, o6_2, o6_3);
                    rescale_o!(o7_0, o7_1, o7_2, o7_3);

                    (
                        cvt_rn_f16x2(p00, p01),
                        cvt_rn_f16x2(p10, p11),
                        cvt_rn_f16x2(p02, p03),
                        cvt_rn_f16x2(p12, p13),
                    )
                } else {
                    (0u32, 0u32, 0u32, 0u32)
                }
            };
            thread::sync_threads();

            // Sub-phase D: Stage V[32][256] FP16 into sh_kv (16,384 B, 16B XOR swizzle).
            {
                let mut sh_d = sh_s;
                let mut dt_d = dt_s;
                let mut args_d = args_s;
                let mut tid_d = tid_s;
                ptx_asm!(
                    "",
                    inout("+l") sh_d,
                    inout("+l") dt_d,
                    inout("+l") args_d,
                    inout("+r") tid_d,
                );
                let sh_kv = (sh_d as *mut u8).add(8192);
                let tv = (tid_d >> 3) as usize;
                let chunk = (tid_d & 7) as usize;
                if tile_base + (tv as u32) < kv_end_u {
                    let qidx = ((l_s + 1) / 4 - 1) as usize;
                    let maxp = arg_u64(args_d, PP_MAXP) as usize;
                    let layer_cbase = if arg_u64(args_d, PP_PAGETBL) == 0 {
                        qidx * maxp + (arg_u64(args_d, PP_SICBASE) as usize)
                    } else {
                        qidx * maxp
                    };
                    let slot = layer_cbase + (phys_u as usize);
                    let kvh = (mode_bits & 1) as usize;
                    let dt = dt_d as *const u64;
                    let vp_ptr = (mg_ptr(dt, super::qsa_kv::MG_D_VCODE as usize) as *const u8)
                        .add(slot * 256 + kvh * 128 + chunk * 16);
                    let vs_ptr = (mg_ptr(dt, super::qsa_kv::MG_D_VSCALE as usize) as *const u8)
                        .add(slot * 32 + kvh * 16 + chunk * 2);
                    let (v0, v1, v2, v3): (u32, u32, u32, u32);
                    ptx_asm!(
                        "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                        out("=r") v0,
                        out("=r") v1,
                        out("=r") v2,
                        out("=r") v3,
                        in("l") vp_ptr
                    );
                    let vs0 = cvt_e4m3_f32_hw(*vs_ptr);
                    let vs1 = cvt_e4m3_f32_hw(*vs_ptr.add(1));
                    let vs0_h2 = cvt_rn_f16x2(vs0, vs0);
                    let vs1_h2 = cvt_rn_f16x2(vs1, vs1);
                    macro_rules! store_v_fp16_blk {
                        ($boff:expr, $vp:expr, $vsc_h2:expr) => {{
                            let swiz = (chunk * 4 + ($boff)) ^ (tv & 7);
                            let dp = sh_kv.add(tv * 512 + swiz * 16) as *mut u32;
                            let s_h2 = $vsc_h2;
                            let w = $vp;
                            *dp = cvt_e2m1x2_f16x2_scaled_s01(w, s_h2);
                            *dp.add(1) = cvt_e2m1x2_f16x2_scaled_s01(w >> 8, s_h2);
                            *dp.add(2) = cvt_e2m1x2_f16x2_scaled_s01(w >> 16, s_h2);
                            *dp.add(3) = cvt_e2m1x2_f16x2_scaled_s01(w >> 24, s_h2);
                        }};
                    }
                    store_v_fp16_blk!(0, v0, vs0_h2);
                    store_v_fp16_blk!(1, v1, vs0_h2);
                    store_v_fp16_blk!(2, v2, vs1_h2);
                    store_v_fp16_blk!(3, v3, vs1_h2);
                } else {
                    let mut bo = 0usize;
                    while bo < 4 {
                        let swiz = (chunk * 4 + bo) ^ (tv & 7);
                        let dp = sh_kv.add(tv * 512 + swiz * 16) as *mut u64;
                        *dp = 0;
                        *dp.add(1) = 0;
                        bo += 1;
                    }
                }
            }
            thread::sync_threads();

            // Sub-phase E: PV Tensor Core MMA (`8` N-tiles x `8` output dims = `64` dims/warp).
            {
                let mut sh_e = sh_s;
                let mut tid_e = tid_s;
                ptx_asm!("", inout("+l") sh_e, inout("+r") tid_e);
                let warp_id_e = (tid_e >> 5) as usize;
                let lane_e = (tid_e & 31) as usize;
                let seq_w_e = warp_id_e >> 2;
                let d_w_e = warp_id_e & 3;
                let b_mat_e = (lane_e >> 3) & 1;
                let b_lane_r_e = lane_e & 7;
                let kv_trans_r = seq_w_e * 16 + b_lane_r_e + b_mat_e * 8;
                macro_rules! pv_mma_nt {
                    ($sh_ptr:expr, $nt:expr, $o0:expr, $o1:expr, $o2:expr, $o3:expr) => {{
                        let swiz = (d_w_e * 8 + ($nt)) ^ (kv_trans_r & 7);
                        let v_addr = shared::cvta_generic_to_shared_u32(
                            ($sh_ptr as *mut u8).add(8192 + kv_trans_r * 512 + swiz * 16),
                        );
                        let (vb0, vb1): (u32, u32);
                        ptx_asm!(
                            "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];",
                            out("=r") vb0,
                            out("=r") vb1,
                            in("r") v_addr,
                        );
                        mma_m16n8k16_f16(
                            &mut $o0, &mut $o1, &mut $o2, &mut $o3, p_a0, p_a1, p_a2, p_a3, vb0,
                            vb1,
                        );
                    }};
                }
                if tile_base + (seq_w_e as u32) * 16 < kv_end_u {
                    pv_mma_nt!(sh_e, 0, o0_0, o0_1, o0_2, o0_3);
                    pv_mma_nt!(sh_e, 1, o1_0, o1_1, o1_2, o1_3);
                    pv_mma_nt!(sh_e, 2, o2_0, o2_1, o2_2, o2_3);
                    pv_mma_nt!(sh_e, 3, o3_0, o3_1, o3_2, o3_3);
                    ptx_asm!("", inout("+l") sh_e);
                    pv_mma_nt!(sh_e, 4, o4_0, o4_1, o4_2, o4_3);
                    pv_mma_nt!(sh_e, 5, o5_0, o5_1, o5_2, o5_3);
                    pv_mma_nt!(sh_e, 6, o6_0, o6_1, o6_2, o6_3);
                    pv_mma_nt!(sh_e, 7, o7_0, o7_1, o7_2, o7_3);
                }
            }
            thread::sync_threads();

            tile_base += 32;
        }

        // Phase 3: Epilogue lifetime fence — KV loop bounds die here; epilogue pointers
        // (`part`/`partm`/`partl`/`qfull_base`/`out_e4m3`/`out_sc`/`qrow_out`) are loaded
        // strictly inside their respective storeback branches so they never overlap the KV loop.
        ptx_asm!(
            "",
            inout("+l") dt_s,
            inout("+l") args_s,
            inout("+l") sh_s,
            inout("+r") vb,
            inout("+r") nv,
            inout("+r") tid_s,
            inout("+r") l_s,
            inout("+r") sp_s,
            clobber("memory"),
        );
        {
            let tid = tid_s as usize;
            let warp_id = tid >> 5;
            let lane = tid & 31;
            let seq_w = warp_id >> 2;
            let d_w = warp_id & 3;
            let c0_lane = (lane & 3) * 2;
            let r0_lane = lane >> 2;
            let r1_lane = r0_lane + 8;

            // Epilogue: merge `seq_w = 0` & `seq_w = 1` in 2 batches of 6 heads (`18,560 B`) +
            // decoupled `<= 3` unpooled causal tail (`K_tail[3][256]` FP32 `3,072 B` +
            // `V_tail[3][256]` FP16 `1,536 B` -> total `23,168 B <= 24,576 B`).
            const SH_TAIL_K_OFF: usize = 4640; // [3][256] f32 = 768 words (3,072 B)
            const SH_TAIL_V_OFF: usize = 5408; // [3][256] f16 = 384 u32 words (1,536 B)
            const _: () = assert!(SH_TAIL_V_OFF + 384 <= WIDE_SH_F32);
            let sh_o = sh_s as *mut f32; // [2][6][256] = 3,072 words
            let sh_ml = sh_o.add(3072); // [2][6][2] = 24 words
            let sh_norm = sh_o.add(3104); // [6][256] = 1,536 words
            let sh_tail_k = sh_o.add(SH_TAIL_K_OFF);
            let sh_tail_v = sh_o.add(SH_TAIL_V_OFF) as *mut u16;

            // Cooperatively dequantize the `<= 3` unpooled causal tail tokens ONCE across all
            // 256 threads (0 extra CTA barriers: the `sync_threads()` after `scatter_o_nt!`
            // publishes `sh_tail_k`/`sh_tail_v` before `warp_id < 6` reads them).
            let tail_len_ep: usize = {
                let rows_t = arg_u64(args_s, PP_ROWS) as u32;
                let c_t = vb / (rows_t * 2);
                let rem_t = vb % (rows_t * 2);
                let kvh_t = (rem_t & 1) as usize;
                let q_t = rows_t - 1 - (rem_t >> 1);
                let n_pos_t = (arg_u64(args_s, PP_PREFIX) as u32) + q_t + 1;
                let tl = if sp_s != 0 && (n_pos_t >> 2) > 512 && c_t == 0 {
                    (n_pos_t & 3) as usize
                } else {
                    0usize
                };
                if tl > 0 {
                    let qidx = ((l_s + 1) / 4 - 1) as usize;
                    let maxp = arg_u64(args_s, PP_MAXP) as usize;
                    let pagetbl = arg_u64(args_s, PP_PAGETBL) as *const u32;
                    let layer_cbase = if pagetbl.is_null() {
                        qidx * maxp + (arg_u64(args_s, PP_SICBASE) as usize)
                    } else {
                        qidx * maxp
                    };
                    let max_pages = arg_u64(args_s, PP_MAX_PAGES) as usize;
                    let si = arg_u64(args_s, PP_SI) as usize;
                    let dt = dt_s as *const u64;
                    let kc_base = mg_ptr(dt, super::qsa_kv::MG_D_KCODE as usize) as *const u8;
                    let ks_base = mg_ptr(dt, super::qsa_kv::MG_D_KSCALE as usize) as *const u8;
                    let vc_base = mg_ptr(dt, super::qsa_kv::MG_D_VCODE as usize) as *const u8;
                    let vs_base = mg_ptr(dt, super::qsa_kv::MG_D_VSCALE as usize) as *const u8;
                    let tail_p0 = (n_pos_t & !3u32) as usize;
                    let mut tt = 0usize;
                    while tt < tl {
                        let p = tail_p0 + tt;
                        let phys = if pagetbl.is_null() {
                            p
                        } else {
                            let pp = *pagetbl.add(si * max_pages + (p >> 9));
                            if pp == u32::MAX {
                                ptx_asm!("trap;");
                            }
                            (pp as usize) * 512 + (p & 511)
                        };
                        let slot = layer_cbase + phys;
                        let kf = e8m0_to_f32(*ks_base.add(slot * 4 + kvh_t * 2 + (tid >> 7)));
                        let kb = *kc_base.add(slot * 512 + kvh_t * 256 + tid);
                        *sh_tail_k.add(tt * 256 + tid) = cvt_e4m3_f32_hw(kb) * kf;
                        if tid < 128 {
                            let vb_b = *vc_base.add(slot * 256 + kvh_t * 128 + tid) as u32;
                            let vs_f = cvt_e4m3_f32_hw(
                                *vs_base.add(slot * 32 + kvh_t * 16 + (tid >> 3)),
                            );
                            let vs_h2 = cvt_rn_f16x2(vs_f, vs_f);
                            *(sh_tail_v.add(tt * 256 + (tid << 1)) as *mut u32) =
                                cvt_e2m1x2_f16x2_scaled_s01(vb_b, vs_h2);
                        }
                        tt += 1;
                    }
                }
                tl
            };

            let mut hb = 0u32;
            while hb < 2 {
                ptx_asm!("", inout("+r") hb);
                let h_lo = (hb as usize) * 6;
                let h_hi = h_lo + 6;
                let in_r0 = r0_lane >= h_lo && r0_lane < h_hi;
                let in_r1 = r1_lane >= h_lo && r1_lane < h_hi;
                macro_rules! scatter_o_nt {
                    ($nt:expr, $o0:expr, $o1:expr, $o2:expr, $o3:expr) => {{
                        let d = d_w * 64 + ($nt) * 8 + c0_lane;
                        if in_r0 {
                            let base = (seq_w * 6 + (r0_lane - h_lo)) * 256 + d;
                            *sh_o.add(base) = $o0;
                            *sh_o.add(base + 1) = $o1;
                        }
                        if in_r1 {
                            let base = (seq_w * 6 + (r1_lane - h_lo)) * 256 + d;
                            *sh_o.add(base) = $o2;
                            *sh_o.add(base + 1) = $o3;
                        }
                    }};
                }
                scatter_o_nt!(0, o0_0, o0_1, o0_2, o0_3);
                scatter_o_nt!(1, o1_0, o1_1, o1_2, o1_3);
                scatter_o_nt!(2, o2_0, o2_1, o2_2, o2_3);
                scatter_o_nt!(3, o3_0, o3_1, o3_2, o3_3);
                scatter_o_nt!(4, o4_0, o4_1, o4_2, o4_3);
                scatter_o_nt!(5, o5_0, o5_1, o5_2, o5_3);
                scatter_o_nt!(6, o6_0, o6_1, o6_2, o6_3);
                scatter_o_nt!(7, o7_0, o7_1, o7_2, o7_3);
                if d_w == 0 && (lane & 3) == 0 {
                    if in_r0 {
                        let mb = (seq_w * 6 + (r0_lane - h_lo)) * 2;
                        *sh_ml.add(mb) = m0;
                        *sh_ml.add(mb + 1) = l0;
                    }
                    if in_r1 {
                        let mb = (seq_w * 6 + (r1_lane - h_lo)) * 2;
                        *sh_ml.add(mb) = m1;
                        *sh_ml.add(mb + 1) = l1;
                    }
                }
                thread::sync_threads();

                if warp_id < 6 {
                    let rows_ep = arg_u64(args_s, PP_ROWS) as u32;
                    let fused_ep = (arg_u64(args_s, PP_FLAGS) & 2) != 0;
                    let eff_chunks = if fused_ep {
                        1usize
                    } else {
                        arg_u64(args_s, PP_CHUNKS) as usize
                    };
                    let c = (vb / (rows_ep * 2)) as usize;
                    let rem = vb % (rows_ep * 2);
                    let kvh = (rem & 1) as usize;
                    let q = (rows_ep - 1 - (rem >> 1)) as usize;
                    let j = warp_id;
                    let h = kvh * 12 + h_lo + j;
                    let ma = *sh_ml.add(j * 2);
                    let la = *sh_ml.add(j * 2 + 1);
                    let mb = *sh_ml.add(12 + j * 2);
                    let lb = *sh_ml.add(12 + j * 2 + 1);
                    let mut gm = if ma > mb { ma } else { mb };
                    let wa = (ma - gm).exp();
                    let wb = (mb - gm).exp();
                    let mut gl = la * wa + lb * wb;
                    let dst_norm = sh_norm.add(j * 256);

                    // Stage unnormalized prefix numerator into `dst_norm[0..256]`.
                    let mut k = 0usize;
                    while k < 8 {
                        let d = k * 32 + lane;
                        *dst_norm.add(d) =
                            *sh_o.add(j * 256 + d) * wa + *sh_o.add((6 + j) * 256 + d) * wb;
                        k += 1;
                    }

                    // Decoupled `<= 3` unpooled causal tail: exact 1-warp online softmax merge
                    // (zero 32-row TC tiles wasted, zero extra register arrays).
                    if tail_len_ep > 0 {
                        let qbase_t = arg_u64(args_s, PP_QROWS);
                        let qstride_t = arg_u64(args_s, PP_QSTRIDE) * 4;
                        let qh_ptr =
                            ((qbase_t + (q as u64) * qstride_t) as *const f32).add(h * 256);
                        let mut tt = 0usize;
                        while tt < tail_len_ep {
                            let kt_ptr = sh_tail_k.add(tt * 256);
                            let mut dot = 0.0f32;
                            let mut kd = 0usize;
                            while kd < 8 {
                                let d = kd * 32 + lane;
                                dot = (*qh_ptr.add(d)).mul_add(*kt_ptr.add(d), dot);
                                kd += 1;
                            }
                            dot += warp::shuffle_xor_f32(dot, 16);
                            dot += warp::shuffle_xor_f32(dot, 8);
                            dot += warp::shuffle_xor_f32(dot, 4);
                            dot += warp::shuffle_xor_f32(dot, 2);
                            dot += warp::shuffle_xor_f32(dot, 1);
                            let score = dot * 0.0625f32;
                            let new_m = if score > gm { score } else { gm };
                            let corr = (gm - new_m).exp();
                            let w_t = (score - new_m).exp();
                            gl = gl * corr + w_t;
                            gm = new_m;
                            let vt_ptr = sh_tail_v.add(tt * 256);
                            let mut kd = 0usize;
                            while kd < 8 {
                                let d = kd * 32 + lane;
                                let vv = topk_f16_bits_to_f32(*vt_ptr.add(d));
                                *dst_norm.add(d) = (*dst_norm.add(d)) * corr + w_t * vv;
                                kd += 1;
                            }
                            tt += 1;
                        }
                    }

                    if !fused_ep {
                        let dt = dt_s as *const u64;
                        let part = mg_ptr(dt, MG_D_ATTN_PART) as *mut f32;
                        let partm = mg_ptr(dt, MG_D_ATTN_PARTM) as *mut f32;
                        let partl = mg_ptr(dt, MG_D_ATTN_PARTL) as *mut f32;
                        let idx = (q * 24 + h) * eff_chunks + c;
                        let mut k = 0usize;
                        while k < 8 {
                            let d = k * 32 + lane;
                            *part.add(idx * 256 + d) = *dst_norm.add(d);
                            k += 1;
                        }
                        if lane == 0 {
                            *partm.add(idx) = gm;
                            *partl.add(idx) = gl;
                        }
                    } else {
                        let inv_l = if gl > 0.0f32 { 1.0f32 / gl } else { 0.0f32 };
                        let mut k = 0usize;
                        while k < 8 {
                            let d = k * 32 + lane;
                            *dst_norm.add(d) *= inv_l;
                            k += 1;
                        }
                        ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
                        super::fused_st_attn_merge::hadamard256_sh(dst_norm, dst_norm, lane);
                        ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));

                        let qbase = arg_u64(args_s, PP_QROWS);
                        let qstride_b = arg_u64(args_s, PP_QSTRIDE) * 4;
                        let qrow_out = (qbase + (q as u64) * qstride_b) as *mut f32;
                        let qfull_base = arg_u64(args_s, PP_QFULL_GATE);
                        let qfull_row = (qfull_base + (q as u64) * (24 * 512 * 4)) as *const f32;
                        let out_e4m3 = arg_u64(args_s, PP_OUT_E4M3) as *mut u8;
                        let out_sc = arg_u64(args_s, PP_OUT_SC) as *mut u8;
                        let emit_fp8 = !out_e4m3.is_null() && !out_sc.is_null();
                        let mut k = 0usize;
                        while k < 8 {
                            let d = k * 32 + lane;
                            let gate = *qfull_row.add(h * 512 + 256 + d);
                            let y = *dst_norm.add(d) * sigmoid(gate);
                            *qrow_out.add(h * 256 + d) = y;
                            if emit_fp8 {
                                let mut amax = y.abs();
                                let mut off = 16u32;
                                while off > 0 {
                                    let ov = warp::shuffle_xor_f32(amax, off);
                                    if ov > amax {
                                        amax = ov;
                                    }
                                    off >>= 1;
                                }
                                let sb = super::prompt_mma::pm_ue8m0_for_e4m3(amax);
                                let qsc = super::prompt_mma::pm_ue8m0_inv(sb);
                                let qv = y * qsc;
                                let qv_odd = warp::shuffle_xor_f32(qv, 1);
                                if (lane & 1) == 0 {
                                    *(out_e4m3.add(q * 6144 + h * 256 + d) as *mut u16) =
                                        super::prompt_mma::pm_cvt_e4m3x2(qv, qv_odd);
                                }
                                if lane == 0 {
                                    *out_sc.add(q * 192 + h * 8 + k) = sb;
                                }
                            }
                            k += 1;
                        }
                    }
                }
                thread::sync_threads();
                hb += 1;
            }
        }
        vb += FUSED_CTAS as u32;
    }
    ptx_asm!("", clobber("memory"));
}

/// Warp-per-position coalesced vector staging (`0` div/102, `0` divergence,
/// `0` duplicate `ks` reads):
///   - `lane < 16`: `K` (`16 B/lane` = `256 B`)
///   - `lane in 16..24`: `V` (`16 B/lane` = `128 B`)
///   - `lane == 24`: `VS` (`16 B`)
///   - `lane == 25`: `KS` (`2 B`)
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pre_stage(
    tile: *mut u8,
    kc: *const u8,
    ks: *const u8,
    vc: *const u8,
    vs: *const u8,
    begin: u32,
    tp: u32,
    tid: usize,
    cslot: u32,
    is_seg: bool,
    lp0: u32,
    pbase0: u32,
    pbase1: u32,
) {
    let warp_id = (tid >> 5) as u32;
    let lane = tid & 31;
    let mut pi = warp_id;
    while pi < tp {
        let p = begin + pi;
        let d = if is_seg {
            (if p < cslot { p } else { 0 }) as usize
        } else {
            ((if (p >> 9) == lp0 { pbase0 } else { pbase1 }) + (p & 511)) as usize
        };
        let dst = tile.add((pi as usize) * PRE_TILE_BYTES);
        if lane < 16 {
            let k0: u32;
            let k1: u32;
            let k2: u32;
            let k3: u32;
            ptx_asm!(
                "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                out("=r") k0,
                out("=r") k1,
                out("=r") k2,
                out("=r") k3,
                in("l") kc.add(d * 512 + lane * 16)
            );
            let dp = dst.add(lane * 16) as *mut u32;
            *dp = k0;
            *dp.add(1) = k1;
            *dp.add(2) = k2;
            *dp.add(3) = k3;
        } else if lane < 24 {
            let vl = lane - 16;
            let v0: u32;
            let v1: u32;
            let v2: u32;
            let v3: u32;
            ptx_asm!(
                "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                out("=r") v0,
                out("=r") v1,
                out("=r") v2,
                out("=r") v3,
                in("l") vc.add(d * 256 + vl * 16)
            );
            let dp = dst.add(256 + vl * 16) as *mut u32;
            *dp = v0;
            *dp.add(1) = v1;
            *dp.add(2) = v2;
            *dp.add(3) = v3;
        } else if lane == 24 {
            let s0: u32;
            let s1: u32;
            let s2: u32;
            let s3: u32;
            ptx_asm!(
                "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                out("=r") s0,
                out("=r") s1,
                out("=r") s2,
                out("=r") s3,
                in("l") vs.add(d * 32)
            );
            let dp = dst.add(384) as *mut u32;
            *dp = s0;
            *dp.add(1) = s1;
            *dp.add(2) = s2;
            *dp.add(3) = s3;
        } else if lane == 25 {
            let ksw: u32;
            ptx_asm!(
                "ld.global.u16 %0, [%1];",
                out("=r") ksw,
                in("l") ks.add(d * 4)
            );
            *(dst.add(400) as *mut u16) = ksw as u16;
        }
        pi += (BLOCK / 32) as u32;
    }
}

/// Sweeps BOTH heads (`h0`, `h0 + 1`) of the warp's shared row `rg` in ONE pass
/// over `tile[0..valid_tp]`, reading and dequantizing `K/V/ks/vs` ONCE per
/// position. Zero `[T; PRE_PW]` stack arrays -> `0 B` `__local_depot`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pre_sweep_h1(
    tile: *const u8,
    p0: usize,
    tp: usize,
    end: usize,
    qp: *const f32,
    m_acc: &mut f32,
    l_acc: &mut f32,
    a0: &mut f32,
    a1: &mut f32,
    a2: &mut f32,
    a3: &mut f32,
    a4: &mut f32,
    a5: &mut f32,
    a6: &mut f32,
    a7: &mut f32,
    lane: usize,
) {
    let q0 = *qp;
    let q1 = *qp.add(1);
    let q2 = *qp.add(2);
    let q3 = *qp.add(3);
    let q4 = *qp.add(4);
    let q5 = *qp.add(5);
    let q6 = *qp.add(6);
    let q7 = *qp.add(7);
    let d0 = lane * 8;
    let kg = lane >> 4;
    let vg = lane >> 1;
    let valid_tp = if end > p0 { (end - p0).min(tp) } else { 0 };
    let mut i = 0usize;
    while i < valid_tp {
        let base = tile.add(i * PRE_TILE_BYTES);
        let k0w = *(base.add(d0) as *const u32);
        let k1w = *(base.add(d0 + 4) as *const u32);
        let kf = e8m0_to_f32(*base.add(400 + kg));
        let mut dot = {
            let (k0, k1, k2, k3) = cvt_e4m3x4_f32x4_hw(k0w);
            let (k4, k5, k6, k7) = cvt_e4m3x4_f32x4_hw(k1w);
            ((q0 * k0 + q1 * k1)
                + (q2 * k2 + q3 * k3)
                + ((q4 * k4 + q5 * k5) + (q6 * k6 + q7 * k7)))
                * kf
        };
        let mut off = 16u32;
        while off > 0 {
            dot += warp::shuffle_xor_f32(dot, off);
            off >>= 1;
        }
        let sc = dot * 0.0625;
        let mn = if sc > *m_acc { sc } else { *m_acc };
        let c = (*m_acc - mn).exp();
        let w = (sc - mn).exp();
        *m_acc = mn;
        *l_acc = *l_acc * c + w;

        let vp = *(base.add(256 + lane * 4) as *const u32);
        let vsc = cvt_e4m3_f32_hw(*base.add(384 + vg));
        let wv = w * vsc;
        let (v0, v1) = cvt_e2m1x2_f32_s01(vp);
        *a0 = *a0 * c + wv * v0;
        *a1 = *a1 * c + wv * v1;
        let (v2, v3) = cvt_e2m1x2_f32_s01(vp >> 8);
        *a2 = *a2 * c + wv * v2;
        *a3 = *a3 * c + wv * v3;
        let (v4, v5) = cvt_e2m1x2_f32_s01(vp >> 16);
        *a4 = *a4 * c + wv * v4;
        *a5 = *a5 * c + wv * v5;
        let (v6, v7) = cvt_e2m1x2_f32_s01(vp >> 24);
        *a6 = *a6 * c + wv * v6;
        *a7 = *a7 * c + wv * v7;
        i += 1;
    }
}

/// w-row prefill/verify twin of `run`. Accepts `width in 1..=PRE_W_MAX` (`1..=2048`):
/// - `(width == PRE_W || width == VERIFY_W)` with `(PP_FLAGS & 7) == 0` stays verbatim on
///   the proven `pre_stage`/`pre_sweep_h1` path.
/// - Wide-`W` (`width > 16`) or flagged calls (`PP_FLAGS & 7 != 0`) run Stage Q3 (QSA Lightning
///   Indexer, skipped with `0` sub-barriers for `prefix + rows <= 2051`) + Stage Q4 (Dual-Mode
///   K8V4 Tensor Core Attention with optional fused single-pass H256 + `sigmoid(gate)` + E4M3).
#[inline(always)]
pub unsafe fn run_pre(cx: &Ctx, l: u32) {
    if (l as usize + 1) % 4 != 0 || cx.is_barrier_walk() {
        return;
    }
    let dt = cx.dt as *const u64;
    if dt.is_null() {
        zero_triggered(cx);
        return;
    }
    let qbase = cx.a64(PP_QROWS);
    let qstride = cx.a64(PP_QSTRIDE) as usize;
    let maxp = cx.a64(PP_MAXP) as usize;
    let prefix = cx.a64(PP_PREFIX) as usize;
    let rows = cx.a64(PP_ROWS) as usize;
    let width = cx.a64(PP_WIDTH) as usize;
    let chunks = cx.a64(PP_CHUNKS) as usize;
    let si_cbase = cx.a64(PP_SICBASE) as usize;
    let cslot = cx.a64(PP_CSLOT) as usize;
    let pagetbl = cx.ap::<u32>(PP_PAGETBL) as *const u32;
    let max_pages = cx.a64(PP_MAX_PAGES) as usize;
    let si = cx.a64(PP_SI) as usize;
    let agents = cx.a64(PP_AGENTS) as usize;
    let paged_ok =
        !pagetbl.is_null() && max_pages > 0 && cslot <= max_pages * 512 && maxp % 512 == 0;
    let seg_ok = pagetbl.is_null() && si_cbase == si * cslot && si_cbase + prefix + rows <= maxp;
    if qbase == 0
        || qstride < 24 * 256
        || maxp == 0
        || width == 0
        || width > PRE_W_MAX
        || rows == 0
        || rows > width
        || chunks == 0
        || ((cx.a64(PP_FLAGS) & 2) == 0
            && (chunks > PART_SLOTS || chunks * (width * 24) > PART_SLOTS))
        || agents == 0
        || si >= agents
        || cslot == 0
        || prefix + rows > cslot
        || (!paged_ok && !seg_ok)
    {
        zero_triggered(cx);
        return;
    }
    if mg_ptr(dt, super::qsa_kv::MG_D_KCODE as usize) == 0
        || mg_ptr(dt, super::qsa_kv::MG_D_KSCALE as usize) == 0
        || mg_ptr(dt, super::qsa_kv::MG_D_VCODE as usize) == 0
        || mg_ptr(dt, super::qsa_kv::MG_D_VSCALE as usize) == 0
        || mg_ptr(dt, MG_D_ATTN_PART) == 0
        || mg_ptr(dt, MG_D_ATTN_PARTM) == 0
        || mg_ptr(dt, MG_D_ATTN_PARTL) == 0
    {
        zero_triggered(cx);
        return;
    }

    // Sever prologue validation values (`prefix + rows`, `width`, `chunks`, `pp_flags`)
    // from the wide-TC dispatch check so `0` `u64`s span `zero_triggered` / `refuse_trap()`.
    let mut a2 = cx.args;
    ptx_asm!("", inout("+l") a2, clobber("memory"));
    let width = arg_u64(a2, PP_WIDTH) as usize;
    let chunks = arg_u64(a2, PP_CHUNKS) as usize;
    let pp_flags = arg_u64(a2, PP_FLAGS);
    let use_wide_tc = (width != PRE_W && width != VERIFY_W) || (pp_flags & 7) != 0;
    if use_wide_tc {
        if (pp_flags & 2) != 0 && (arg_u64(a2, PP_QFULL_GATE) == 0 || chunks != 1) {
            zero_triggered(cx);
            return;
        }
        let total_seq = arg_u64(a2, PP_PREFIX) as usize + arg_u64(a2, PP_ROWS) as usize;
        let sparse_active = (pp_flags & 1) != 0
            && total_seq > 2051
            && arg_u64(a2, PP_IDX_KCACHE) != 0
            && arg_u64(a2, PP_IDX_Q_FP8) != 0
            && arg_u64(a2, PP_IDX_SCORES) != 0
            && arg_u64(a2, PP_IDX_BLOCK_IDS) != 0
            && arg_u64(a2, PP_IDX_COUNTS) != 0;
        if sparse_active {
            let total_blocks = total_seq >> 2;
            if arg_u64(a2, PP_SUB_DONE) == 0
                || arg_u64(a2, PP_SUB_GRP) == 0
                || total_blocks == 0
                || total_blocks > IDX_MAX_SCORES_F32
            {
                zero_triggered(cx);
                return;
            }
        }
        // Sever prologue validation values from Q3 Indexer & Q4 TC Attention live ranges.
        let mut dt_w = cx.dt;
        let mut args_w = cx.args;
        let mut sh_w = cx.sh_f32(0) as u64;
        let mut bx_w = cx.bx as u32;
        let mut tid_w = cx.tid as u32;
        let mut l_w = l;
        let mut sp_w = if sparse_active { 1u32 } else { 0u32 };
        ptx_asm!(
            "",
            inout("+l") dt_w,
            inout("+l") args_w,
            inout("+l") sh_w,
            inout("+r") bx_w,
            inout("+r") tid_w,
            inout("+r") l_w,
            inout("+r") sp_w,
            clobber("memory"),
        );
        if sp_w != 0 {
            qsa_idx_run_pre(args_w, sh_w, bx_w, tid_w, l_w);
            ptx_asm!(
                "",
                inout("+l") dt_w,
                inout("+l") args_w,
                inout("+l") sh_w,
                inout("+r") bx_w,
                inout("+r") tid_w,
                inout("+r") l_w,
                inout("+r") sp_w,
                clobber("memory"),
            );
        }
        qsa_k8v4_tc_attn(dt_w, args_w, sh_w, bx_w, tid_w, l_w, sp_w != 0);
        return;
    }
    let mut args_u = cx.args;
    let mut dt_u = cx.dt;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut l_u = l;
    ptx_asm!(
        "",
        inout("+l") args_u,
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
        wt: 1,
        args: args_u,
        aux: 0,
    };
    let width = cx.a64(PP_WIDTH) as u32;
    let chunks = cx.a64(PP_CHUNKS) as u32;
    let nbands = width / (PRE_R as u32);
    let nv = (PRE_KGRP as u32) * nbands * 2 * chunks;

    let mut vb = bx_u;
    while vb < nv {
        let cx = Ctx {
            bx: vb as usize,
            tid: tid_u as usize,
            dt: dt_u,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let tile = cx.sh_f32(0) as *mut u8;
        let qstride = cx.a64(PP_QSTRIDE) as u32;
        let maxp = cx.a64(PP_MAXP) as u32;
        let prefix = cx.a64(PP_PREFIX) as u32;
        let rows = cx.a64(PP_ROWS) as u32;
        let chunks = cx.a64(PP_CHUNKS) as u32;
        let width = cx.a64(PP_WIDTH) as u32;
        let nbands = width / (PRE_R as u32);
        let max_scan = prefix + rows;
        let per = (max_scan + chunks - 1) / chunks;
        let qidx = (l_u + 1) / 4 - 1;
        let warp_id = tid_u >> 5;
        let lane = (tid_u & 31) as usize;

        let kg = vb % (PRE_KGRP as u32);
        let r1 = vb / (PRE_KGRP as u32);
        let rb = r1 % nbands;
        let r2 = r1 / nbands;
        let kvh = r2 % 2;
        let c = r2 / 2;
        let layer_cbase = if cx.a64(PP_PAGETBL) == 0 {
            (qidx as usize) * (maxp as usize) + (cx.a64(PP_SICBASE) as usize)
        } else {
            (qidx as usize) * (maxp as usize)
        };
        let dt = dt_u as *const u64;
        let kc = (mg_ptr(dt, super::qsa_kv::MG_D_KCODE as usize) as *const u8)
            .add(layer_cbase * 512 + (kvh as usize) * 256);
        let ks = (mg_ptr(dt, super::qsa_kv::MG_D_KSCALE as usize) as *const u8)
            .add(layer_cbase * 4 + (kvh as usize) * 2);
        let vc = (mg_ptr(dt, super::qsa_kv::MG_D_VCODE as usize) as *const u8)
            .add(layer_cbase * 256 + (kvh as usize) * 128);
        let vs = (mg_ptr(dt, super::qsa_kv::MG_D_VSCALE as usize) as *const u8)
            .add(layer_cbase * 32 + (kvh as usize) * 16);
        let begin = c * per;

        // Both pairs of a warp share the SAME row rg and causal bound pend:
        //   r = (warp_id * 2 + k) / 4 = warp_id >> 1
        //   h0 = kvh * 12 + kg * 4 + (warp_id & 1) * 2, h1 = h0 + 1
        let rg = rb * (PRE_R as u32) + (warp_id >> 1);
        let h0 = kvh * 12 + kg * (PRE_HB as u32) + (warp_id & 1) * 2;
        let e = if rg < rows { prefix + rg + 1 } else { 0 };
        let pend = if e < begin + per { e } else { begin + per };
        let qr = if rg < rows { rg } else { 0 };
        let qrow_ptr = cx.ap_row::<f32>(PP_QROWS, qr, (qstride as u64) * 4) as *const f32;
        let qp0 = qrow_ptr.add((h0 as usize) * 256 + lane * 8);

        let mut m0 = -1e30f32;
        let mut l0 = 0.0f32;
        let (mut a0_0, mut a0_1, mut a0_2, mut a0_3, mut a0_4, mut a0_5, mut a0_6, mut a0_7) = (
            0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32,
        );
        let mut m1 = -1e30f32;
        let mut l1 = 0.0f32;
        let (mut a1_0, mut a1_1, mut a1_2, mut a1_3, mut a1_4, mut a1_5, mut a1_6, mut a1_7) = (
            0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32,
        );

        // W4 causal diagonal skip: band `rb` covers query rows `[rb*PRE_R .. min((rb+1)*PRE_R, rows))`,
        // so its maximum causal KV position is strictly `< band_max_end`; clamp `scan` BEFORE
        // issuing `pre_stage` global K8V4 loads (skips strictly above-diagonal tiles & tail bands).
        let band_r0 = rb * (PRE_R as u32);
        let band_max_end = if band_r0 < rows {
            prefix + (band_r0 + (PRE_R as u32)).min(rows)
        } else {
            0u32
        };
        let scan_end = (begin + per).min(band_max_end);
        let scan = if begin >= scan_end {
            0u32
        } else {
            scan_end - begin
        };
        let strip = (scan + (PRE_TP as u32) - 1) / (PRE_TP as u32);
        let mut t = 0u32;
        while t < strip {
            let p0 = begin + t * (PRE_TP as u32);
            let tp = if t * (PRE_TP as u32) + (PRE_TP as u32) <= scan {
                PRE_TP as u32
            } else {
                scan - t * (PRE_TP as u32)
            };
            let cslot_u = cx.a64(PP_CSLOT) as u32;
            let pagetbl = cx.ap::<u32>(PP_PAGETBL) as *const u32;
            let is_seg = pagetbl.is_null();
            let (lp0, pbase0, pbase1) = if is_seg {
                (0u32, 0u32, 0u32)
            } else {
                let si = cx.a64(PP_SI) as usize;
                let max_pages = cx.a64(PP_MAX_PAGES) as usize;
                let pagetbl_si = pagetbl.add(si * max_pages);
                let lp0 = p0 >> 9;
                let lp1 = (p0 + tp - 1) >> 9;
                let pp0 = *pagetbl_si.add(lp0 as usize);
                let pp1 = if lp1 == lp0 {
                    pp0
                } else {
                    *pagetbl_si.add(lp1 as usize)
                };
                if pp0 == u32::MAX || pp1 == u32::MAX {
                    ptx_asm!("trap;");
                }
                (lp0, pp0 * 512, pp1 * 512)
            };
            pre_stage(
                tile,
                kc,
                ks,
                vc,
                vs,
                p0,
                tp,
                tid_u as usize,
                cslot_u,
                is_seg,
                lp0,
                pbase0,
                pbase1,
            );
            thread::sync_threads();
            pre_sweep_h1(
                tile,
                p0 as usize,
                tp as usize,
                pend as usize,
                qp0,
                &mut m0,
                &mut l0,
                &mut a0_0,
                &mut a0_1,
                &mut a0_2,
                &mut a0_3,
                &mut a0_4,
                &mut a0_5,
                &mut a0_6,
                &mut a0_7,
                lane,
            );
            pre_sweep_h1(
                tile,
                p0 as usize,
                tp as usize,
                pend as usize,
                qp0.add(256),
                &mut m1,
                &mut l1,
                &mut a1_0,
                &mut a1_1,
                &mut a1_2,
                &mut a1_3,
                &mut a1_4,
                &mut a1_5,
                &mut a1_6,
                &mut a1_7,
                lane,
            );
            thread::sync_threads();
            t += 1;
        }

        ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+l") dt_u,
            inout("+r") vb,
            inout("+r") tid_u,
            inout("+r") l_u,
            clobber("memory"),
        );
        let dt = dt_u as *const u64;
        let part = mg_ptr(dt, MG_D_ATTN_PART) as *mut f32;
        let partm = mg_ptr(dt, MG_D_ATTN_PARTM) as *mut f32;
        let partl = mg_ptr(dt, MG_D_ATTN_PARTL) as *mut f32;
        let width = *((args_u + PP_WIDTH as u64 * 8) as *const u64) as u32;
        let chunks = *((args_u + PP_CHUNKS as u64 * 8) as *const u64) as u32;
        let nbands = width / (PRE_R as u32);
        let warp_id = tid_u >> 5;
        let lane = (tid_u & 31) as usize;
        let kg = vb % (PRE_KGRP as u32);
        let r1 = vb / (PRE_KGRP as u32);
        let rb = r1 % nbands;
        let r2 = r1 / nbands;
        let kvh = r2 % 2;
        let c = r2 / 2;
        let rg = rb * (PRE_R as u32) + (warp_id >> 1);
        let h0 = kvh * 12 + kg * (PRE_HB as u32) + (warp_id & 1) * 2;
        let h1 = h0 + 1;
        let idx0 = ((rg as usize) * 24 + (h0 as usize)) * (chunks as usize) + (c as usize);
        let idx1 = ((rg as usize) * 24 + (h1 as usize)) * (chunks as usize) + (c as usize);
        *part.add(idx0 * 256 + 8 * lane + 0) = a0_0;
        *part.add(idx0 * 256 + 8 * lane + 1) = a0_1;
        *part.add(idx0 * 256 + 8 * lane + 2) = a0_2;
        *part.add(idx0 * 256 + 8 * lane + 3) = a0_3;
        *part.add(idx0 * 256 + 8 * lane + 4) = a0_4;
        *part.add(idx0 * 256 + 8 * lane + 5) = a0_5;
        *part.add(idx0 * 256 + 8 * lane + 6) = a0_6;
        *part.add(idx0 * 256 + 8 * lane + 7) = a0_7;

        *part.add(idx1 * 256 + 8 * lane + 0) = a1_0;
        *part.add(idx1 * 256 + 8 * lane + 1) = a1_1;
        *part.add(idx1 * 256 + 8 * lane + 2) = a1_2;
        *part.add(idx1 * 256 + 8 * lane + 3) = a1_3;
        *part.add(idx1 * 256 + 8 * lane + 4) = a1_4;
        *part.add(idx1 * 256 + 8 * lane + 5) = a1_5;
        *part.add(idx1 * 256 + 8 * lane + 6) = a1_6;
        *part.add(idx1 * 256 + 8 * lane + 7) = a1_7;

        if lane == 0 {
            *partm.add(idx0) = m0;
            *partl.add(idx0) = l0;
            *partm.add(idx1) = m1;
            *partl.add(idx1) = l1;
        }
        vb += FUSED_CTAS as u32;
    }
}

#[inline(always)]
unsafe fn part_merge_head_local(
    red: *mut f32,
    tid: usize,
    warp_id: usize,
    lane: usize,
    mv: f32,
    lv: f32,
    a0: f32,
    a1: f32,
    a2: f32,
    a3: f32,
    a4: f32,
    a5: f32,
    a6: f32,
    a7: f32,
) -> (f32, f32, f32) {
    let base = warp_id * 256;
    *red.add(base + lane) = a0;
    *red.add(base + 32 + (lane ^ 4)) = a1;
    *red.add(base + 64 + (lane ^ 8)) = a2;
    *red.add(base + 96 + (lane ^ 12)) = a3;
    *red.add(base + 128 + (lane ^ 16)) = a4;
    *red.add(base + 160 + (lane ^ 20)) = a5;
    *red.add(base + 192 + (lane ^ 24)) = a6;
    *red.add(base + 224 + (lane ^ 28)) = a7;
    if lane == 0 {
        *red.add(2048 + warp_id) = mv;
        *red.add(2056 + warp_id) = lv;
    }
    thread::sync_threads();

    let mut gm = -1e30f32;
    for w in 0..8 {
        let mw = *red.add(2048 + w);
        if mw > gm {
            gm = mw;
        }
    }
    let tr = tid & 7;
    let tl_lane = tid >> 3;
    let red_off = tr * 32 + (tl_lane ^ (tr * 4));
    let mut gl = 0.0f32;
    let mut gacc = 0.0f32;
    for w in 0..8 {
        let f = (*red.add(2048 + w) - gm).exp();
        gl += *red.add(2056 + w) * f;
        gacc += *red.add(w * 256 + red_off) * f;
    }
    thread::sync_threads();
    (gm, gl, gacc)
}

/// K-only pass computing global logit maxes `(g0, g1)` across `[0, n_pos)` for a
/// `(row, head_pair)` CTA into `sh_f32(3088..3090)` and zeroing `sh_f32(3090..3092)`
/// + `sh_f32(512..1024)`. Bit-identical to `max_c(gm_c)` in `run` + `attn_merge::run`.
/// Inlined (`#[inline(always)]`) with an opaque `ptx_asm!` register fence (`0 B`
/// `call.uni` ABI stack frame, `0` spills).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn verify_k_max_pass(
    qsm: *mut f32,
    red: *mut f32,
    kc: *const u8,
    ks: *const u8,
    args_u: u64,
    n_pos: u32,
    prefix: u32,
    row_tm: u32,
    tid: u32,
    warp_id: u32,
    lane: u32,
) {
    let pagetbl = *((args_u + PP_PAGETBL as u64 * 8) as *const u64) as *const u32;
    let pagetbl_si = if pagetbl.is_null() {
        core::ptr::null()
    } else {
        let si = *((args_u + PP_SI as u64 * 8) as *const u64) as usize;
        let max_pages = *((args_u + PP_MAX_PAGES as u64 * 8) as *const u64) as usize;
        pagetbl.add(si * max_pages)
    };
    let mut qsm_v = qsm as u64;
    let mut red_v = red as u64;
    let mut kc_v = kc as u64;
    let mut ks_v = ks as u64;
    let mut pagetbl_v = pagetbl_si as u64;
    let mut n_pos_v = n_pos;
    let mut prefix_v = prefix;
    let mut row_tm_v = row_tm;
    let mut tid_v = tid;
    let mut warp_id_v = warp_id;
    let mut lane_v = lane;
    ptx_asm!(
        "",
        inout("+l") qsm_v,
        inout("+l") red_v,
        inout("+l") kc_v,
        inout("+l") ks_v,
        inout("+l") pagetbl_v,
        inout("+r") n_pos_v,
        inout("+r") prefix_v,
        inout("+r") row_tm_v,
        inout("+r") tid_v,
        inout("+r") warp_id_v,
        inout("+r") lane_v,
        clobber("memory"),
    );
    let qsm = qsm_v as *mut f32;
    let red = red_v as *mut f32;
    let kc = kc_v as *const u8;
    let ks = ks_v as *const u8;
    let pagetbl_si = pagetbl_v as *const u32;
    let tid = tid_v as usize;
    let warp_id = warp_id_v as usize;
    let lane = lane_v as usize;

    let d0 = lane * 8;
    let kg = lane >> 4;
    let mut mg0 = -1e30f32;
    let mut mg1 = -1e30f32;
    let mut p = warp_id_v;
    while p < n_pos_v {
        if row_tm_v != 0 && p >= prefix_v {
            let s = p - prefix_v;
            if s >= 8 || ((row_tm_v >> s) & 1) == 0 {
                p += 8;
                continue;
            }
        }
        let dp = kv_phys_slot(p as usize, pagetbl_si);
        let kptr = kc.add(dp * 512 + d0) as *const u32;
        let kword0: u32;
        let kword1: u32;
        unsafe {
            ptx_asm!("ld.global.v2.u32 {%0,%1}, [%2];",
                out("=r") kword0, out("=r") kword1, in("l") kptr);
        }
        let (k0, k1) = cvt_e4m3x2_f32(kword0 & 0xFFFF);
        let (k2, k3) = cvt_e4m3x2_f32(kword0 >> 16);
        let (k4, k5) = cvt_e4m3x2_f32(kword1 & 0xFFFF);
        let (k6, k7) = cvt_e4m3x2_f32(kword1 >> 16);
        let kf = e8m0_to_f32(*ks.add(dp * 4 + kg));

        let mut dot0 = ((*qsm.add(lane) * k0 + *qsm.add(32 + (lane ^ 4)) * k1)
            + (*qsm.add(64 + (lane ^ 8)) * k2 + *qsm.add(96 + (lane ^ 12)) * k3)
            + ((*qsm.add(128 + (lane ^ 16)) * k4 + *qsm.add(160 + (lane ^ 20)) * k5)
                + (*qsm.add(192 + (lane ^ 24)) * k6 + *qsm.add(224 + (lane ^ 28)) * k7)))
            * kf;
        let mut dot1 = ((*qsm.add(256 + lane) * k0 + *qsm.add(288 + (lane ^ 4)) * k1)
            + (*qsm.add(320 + (lane ^ 8)) * k2 + *qsm.add(352 + (lane ^ 12)) * k3)
            + ((*qsm.add(384 + (lane ^ 16)) * k4 + *qsm.add(416 + (lane ^ 20)) * k5)
                + (*qsm.add(448 + (lane ^ 24)) * k6 + *qsm.add(480 + (lane ^ 28)) * k7)))
            * kf;

        let mut off = 16u32;
        while off > 0 {
            dot0 += warp::shuffle_xor_f32(dot0, off);
            dot1 += warp::shuffle_xor_f32(dot1, off);
            off >>= 1;
        }
        let sc0 = dot0 * 0.0625;
        if sc0 > mg0 {
            mg0 = sc0;
        }
        let sc1 = dot1 * 0.0625;
        if sc1 > mg1 {
            mg1 = sc1;
        }
        p += 8;
    }
    if lane == 0 {
        *red.add(2048 + warp_id) = mg0;
        *red.add(2056 + warp_id) = mg1;
    }
    thread::sync_threads();
    if tid == 0 {
        let mut g0 = -1e30f32;
        let mut g1 = -1e30f32;
        for w in 0..8 {
            let v0 = *red.add(2048 + w);
            if v0 > g0 {
                g0 = v0;
            }
            let v1 = *red.add(2056 + w);
            if v1 > g1 {
                g1 = v1;
            }
        }
        *qsm.add(3088) = g0;
        *qsm.add(3089) = g1;
        *qsm.add(3090) = 0.0f32;
        *qsm.add(3091) = 0.0f32;
    }
    *qsm.add(512 + tid) = 0.0f32;
    *qsm.add(768 + tid) = 0.0f32;
    thread::sync_threads();
}

/// One chunk `[begin, end)` of `run`'s 8-warp stride-8 KV sweep + `part_merge_head_local`
/// for ONE head (`head` in `0..2`) of a `(row, head_pair)` CTA. Inlined (`#[inline(always)]`)
/// with an opaque `ptx_asm!` register fence (`0 B` `call.uni` ABI stack frame) and `10`
/// accumulators (`m, l, a0..a7`), writing directly to SMEM `qsm[512 + head*256..)` /
/// `qsm[3088 + head]` / `qsm[3090 + head]`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn verify_sweep_chunk_h1(
    qsm: *mut f32,
    kc: *const u8,
    ks: *const u8,
    vc: *const u8,
    vs: *const u8,
    args_u: u64,
    begin: u32,
    end: u32,
    prefix: u32,
    row_tm: u32,
    tid: u32,
    single_chunk: u32,
    head: u32,
) {
    let pagetbl = *((args_u + PP_PAGETBL as u64 * 8) as *const u64) as *const u32;
    let pagetbl_si = if pagetbl.is_null() {
        core::ptr::null()
    } else {
        let si = *((args_u + PP_SI as u64 * 8) as *const u64) as usize;
        let max_pages = *((args_u + PP_MAX_PAGES as u64 * 8) as *const u64) as usize;
        pagetbl.add(si * max_pages)
    };
    let mut qsm_v = qsm as u64;
    let mut kc_v = kc as u64;
    let mut ks_v = ks as u64;
    let mut vc_v = vc as u64;
    let mut vs_v = vs as u64;
    let mut pagetbl_v = pagetbl_si as u64;
    let mut begin_v = begin;
    let mut end_v = end;
    let mut prefix_v = prefix;
    let mut row_tm_v = row_tm;
    let mut tid_v = tid;
    let mut single_v = single_chunk;
    let mut head_v = head;
    ptx_asm!(
        "",
        inout("+l") qsm_v,
        inout("+l") kc_v,
        inout("+l") ks_v,
        inout("+l") vc_v,
        inout("+l") vs_v,
        inout("+l") pagetbl_v,
        clobber("memory"),
    );
    ptx_asm!(
        "",
        inout("+r") begin_v,
        inout("+r") end_v,
        inout("+r") prefix_v,
        inout("+r") row_tm_v,
        inout("+r") tid_v,
        inout("+r") single_v,
        inout("+r") head_v,
        clobber("memory"),
    );
    let qsm = qsm_v as *mut f32;
    let red = qsm.add(1024);
    let kc = kc_v as *const u8;
    let ks = ks_v as *const u8;
    let vc = vc_v as *const u8;
    let vs = vs_v as *const u8;
    let pagetbl_si = pagetbl_v as *const u32;
    let warp_id_u = tid_v >> 5;
    let tid = tid_v as usize;
    let warp_id = warp_id_u as usize;
    let lane = (tid_v & 31) as usize;
    let single_chunk = single_v;
    let q_off = (head_v as usize) * 256;
    let out_off = 512 + q_off;
    let m_off = 3088 + (head_v as usize);
    let l_off = 3090 + (head_v as usize);

    let d0 = lane * 8;
    let kg = lane >> 4;
    let vg = lane >> 1;

    let mut m = -1e30f32;
    let mut l = 0.0f32;
    let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7) = (
        0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32,
    );

    let mut p = begin_v + warp_id_u;
    while p < end_v {
        if row_tm_v != 0 && p >= prefix_v {
            let s = p - prefix_v;
            if s >= 8 || ((row_tm_v >> s) & 1) == 0 {
                p += 8;
                continue;
            }
        }
        let dp = kv_phys_slot(p as usize, pagetbl_si);
        let kptr = kc.add(dp * 512 + d0) as *const u32;
        let vp = *(vc.add(dp * 256 + lane * 4) as *const u32);
        let vsb = *vs.add(dp * 32 + vg);
        let kword0: u32;
        let kword1: u32;
        unsafe {
            ptx_asm!("ld.global.v2.u32 {%0,%1}, [%2];",
                out("=r") kword0, out("=r") kword1, in("l") kptr);
        }
        let (k0, k1) = cvt_e4m3x2_f32(kword0 & 0xFFFF);
        let (k2, k3) = cvt_e4m3x2_f32(kword0 >> 16);
        let (k4, k5) = cvt_e4m3x2_f32(kword1 & 0xFFFF);
        let (k6, k7) = cvt_e4m3x2_f32(kword1 >> 16);
        let kf = e8m0_to_f32(*ks.add(dp * 4 + kg));

        let mut dot = ((*qsm.add(q_off + lane) * k0 + *qsm.add(q_off + 32 + (lane ^ 4)) * k1)
            + (*qsm.add(q_off + 64 + (lane ^ 8)) * k2 + *qsm.add(q_off + 96 + (lane ^ 12)) * k3)
            + ((*qsm.add(q_off + 128 + (lane ^ 16)) * k4
                + *qsm.add(q_off + 160 + (lane ^ 20)) * k5)
                + (*qsm.add(q_off + 192 + (lane ^ 24)) * k6
                    + *qsm.add(q_off + 224 + (lane ^ 28)) * k7)))
            * kf;

        let mut off = 16u32;
        while off > 0 {
            dot += warp::shuffle_xor_f32(dot, off);
            off >>= 1;
        }

        let sc = dot * 0.0625;
        let mn = if sc > m { sc } else { m };
        let c = (m - mn).exp();
        let w = (sc - mn).exp();
        m = mn;
        l = l * c + w;

        let vsc = cvt_e4m3_f32_hw(vsb);
        let (e0, e1) = cvt_e2m1x2_f32_s01(vp);
        a0 = a0 * c + w * (vsc * e0);
        a1 = a1 * c + w * (vsc * e1);
        let (e2, e3) = cvt_e2m1x2_f32_s01(vp >> 8);
        a2 = a2 * c + w * (vsc * e2);
        a3 = a3 * c + w * (vsc * e3);
        let (e4, e5) = cvt_e2m1x2_f32_s01(vp >> 16);
        a4 = a4 * c + w * (vsc * e4);
        a5 = a5 * c + w * (vsc * e5);
        let (e6, e7) = cvt_e2m1x2_f32_s01(vp >> 24);
        a6 = a6 * c + w * (vsc * e6);
        a7 = a7 * c + w * (vsc * e7);

        p += 8;
    }

    let (gm, gl, gacc) = part_merge_head_local(
        red, tid, warp_id, lane, m, l, a0, a1, a2, a3, a4, a5, a6, a7,
    );
    if single_chunk != 0 {
        *qsm.add(out_off + tid) = gacc;
        if tid == 0 {
            *qsm.add(m_off) = gm;
            *qsm.add(l_off) = gl;
        }
    } else {
        let w = (gm - *qsm.add(m_off)).exp();
        *qsm.add(out_off + tid) += gacc * w;
        if tid == 0 {
            *qsm.add(l_off) += gl * w;
        }
    }
}

/// Phase 2 `VERIFY_W = 8` entry: bit-identical to `run` + `attn_merge::run` chunk
/// split (`decode_attn_chunks(n_pos)`) and 8-warp stride-8 tree for
/// every live row `r in 0..live_rows` at causal position `n_pos = prefix + r + 1`.
/// Uses `1` wave (`<= 96 <= 376` CTAs) and writes one pre-merged slot `r * 24 + h`
/// per `(row, head)` into `d_attn_part{,m,l}`, keeping `n_bound_verify == 976`.
#[inline(always)]
pub unsafe fn run_verify(cx: &Ctx, l: u32, live_rows: u32) {
    const HB: usize = 2;
    const NG: usize = 12 / HB;
    const _: () = assert!(VERIFY_W * 24 <= PART_SLOTS);
    const _: () = assert!(3092 <= SH_F32);
    if (l as usize + 1) % 4 != 0 || cx.is_barrier_walk() {
        return;
    }
    let dt = cx.dt as *const u64;
    if dt.is_null() {
        zero_triggered(cx);
        return;
    }
    let qbase = cx.a64(PP_QROWS);
    let qstride = cx.a64(PP_QSTRIDE) as usize;
    let maxp = cx.a64(PP_MAXP) as usize;
    let prefix = cx.a64(PP_PREFIX) as usize;
    let rows = cx.a64(PP_ROWS) as usize;
    let width = cx.a64(PP_WIDTH) as usize;
    let chunks_pre = cx.a64(PP_CHUNKS) as usize;
    let si_cbase = cx.a64(PP_SICBASE) as usize;
    let cslot = cx.a64(PP_CSLOT) as usize;
    let pagetbl = cx.ap::<u32>(PP_PAGETBL) as *const u32;
    let max_pages = cx.a64(PP_MAX_PAGES) as usize;
    let si = cx.a64(PP_SI) as usize;
    let agents = cx.a64(PP_AGENTS) as usize;
    let n_rows = if (live_rows as usize) < rows {
        live_rows as usize
    } else {
        rows
    };
    let paged_ok =
        !pagetbl.is_null() && max_pages > 0 && cslot <= max_pages * 512 && maxp % 512 == 0;
    let seg_ok = pagetbl.is_null() && si_cbase == si * cslot && si_cbase + prefix + n_rows <= maxp;
    if qbase == 0
        || qstride < 24 * 256
        || maxp == 0
        || width != VERIFY_W
        || rows == 0
        || rows > width
        || n_rows == 0
        || chunks_pre == 0
        || agents == 0
        || si >= agents
        || cslot == 0
        || prefix + n_rows > cslot
        || (!paged_ok && !seg_ok)
    {
        zero_triggered(cx);
        return;
    }
    if mg_ptr(dt, super::qsa_kv::MG_D_KCODE as usize) == 0
        || mg_ptr(dt, super::qsa_kv::MG_D_KSCALE as usize) == 0
        || mg_ptr(dt, super::qsa_kv::MG_D_VCODE as usize) == 0
        || mg_ptr(dt, super::qsa_kv::MG_D_VSCALE as usize) == 0
        || mg_ptr(dt, MG_D_ATTN_PART) == 0
        || mg_ptr(dt, MG_D_ATTN_PARTM) == 0
        || mg_ptr(dt, MG_D_ATTN_PARTL) == 0
    {
        zero_triggered(cx);
        return;
    }

    let mut args_u = cx.args;
    let mut dt_u = cx.dt;
    let mut vb = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut l_u = l;
    let mut nv = (n_rows as u32) * 2 * (NG as u32);
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") dt_u,
        inout("+r") vb,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") nv,
        clobber("memory"),
    );

    while vb < nv {
        let cx = Ctx {
            bx: vb as usize,
            tid: tid_u as usize,
            dt: dt_u,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let g = vb % (NG as u32);
        let r1 = vb / (NG as u32);
        let kvh = r1 % 2;
        let r = r1 / 2;
        let h0 = kvh * 12 + g * (HB as u32);
        let prefix = cx.a64(PP_PREFIX) as u32;
        let qstride = cx.a64(PP_QSTRIDE) as u32;
        let n_pos = prefix + r + 1;
        let chunks = decode_attn_chunks(n_pos as usize) as u32;

        let tid = tid_u as usize;
        let q_r = tid & 7;
        let q_l = tid >> 3;
        let q_col = q_l ^ (q_r * 4);
        let qsm = cx.sh_f32(0);
        let qrow_ptr = cx.ap_row::<f32>(PP_QROWS, r, (qstride as u64) * 4) as *const f32;
        for j in 0..HB {
            *qsm.add(j * 256 + q_r * 32 + q_col) = *qrow_ptr.add(((h0 as usize) + j) * 256 + tid);
        }
        thread::sync_threads();

        if chunks > 1 {
            let maxp = cx.a64(PP_MAXP) as usize;
            let layer_cbase = if cx.a64(PP_PAGETBL) == 0 {
                ((l_u + 1) / 4 - 1) as usize * maxp + (cx.a64(PP_SICBASE) as usize)
            } else {
                ((l_u + 1) / 4 - 1) as usize * maxp
            };
            let dt = dt_u as *const u64;
            let red = qsm.add(1024);
            let kc = (mg_ptr(dt, super::qsa_kv::MG_D_KCODE as usize) as *const u8)
                .add(layer_cbase * 512 + (kvh as usize) * 256);
            let ks = (mg_ptr(dt, super::qsa_kv::MG_D_KSCALE as usize) as *const u8)
                .add(layer_cbase * 4 + (kvh as usize) * 2);
            let row_tm_k = super::fused_st_qsa_prep::tree2_row_mask(args_u, r);
            verify_k_max_pass(
                qsm,
                red,
                kc,
                ks,
                args_u,
                n_pos,
                prefix,
                row_tm_k,
                tid_u,
                tid_u >> 5,
                tid_u & 31,
            );
        }

        ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+l") dt_u,
            inout("+r") vb,
            inout("+r") tid_u,
            inout("+r") l_u,
            clobber("memory"),
        );

        let cxi = Ctx {
            bx: 0,
            tid: 0,
            dt: dt_u,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let r1 = vb / (NG as u32);
        let kvh = r1 % 2;
        let r = r1 / 2;
        let prefix = cxi.a64(PP_PREFIX) as u32;
        let maxp = cxi.a64(PP_MAXP) as u32;
        let n_pos = prefix + r + 1;
        let chunks = decode_attn_chunks(n_pos as usize) as u32;
        let single_chunk = if chunks == 1 { 1u32 } else { 0u32 };
        let per = if single_chunk != 0 {
            n_pos
        } else {
            (n_pos + chunks - 1) / chunks
        };
        let qidx = (l_u + 1) / 4 - 1;
        let layer_cbase = if cxi.a64(PP_PAGETBL) == 0 {
            (qidx as usize) * (maxp as usize) + (cxi.a64(PP_SICBASE) as usize)
        } else {
            (qidx as usize) * (maxp as usize)
        };
        let dt = dt_u as *const u64;
        let qsm = cxi.sh_f32(0);
        let kc = (mg_ptr(dt, super::qsa_kv::MG_D_KCODE as usize) as *const u8)
            .add(layer_cbase * 512 + (kvh as usize) * 256);
        let ks = (mg_ptr(dt, super::qsa_kv::MG_D_KSCALE as usize) as *const u8)
            .add(layer_cbase * 4 + (kvh as usize) * 2);
        let vc = (mg_ptr(dt, super::qsa_kv::MG_D_VCODE as usize) as *const u8)
            .add(layer_cbase * 256 + (kvh as usize) * 128);
        let vs = (mg_ptr(dt, super::qsa_kv::MG_D_VSCALE as usize) as *const u8)
            .add(layer_cbase * 32 + (kvh as usize) * 16);

        let row_tm_s = super::fused_st_qsa_prep::tree2_row_mask(args_u, r);
        let mut c = 0u32;
        while c < chunks {
            let begin = c * per;
            let end = if begin + per < n_pos {
                begin + per
            } else {
                n_pos
            };
            verify_sweep_chunk_h1(
                qsm,
                kc,
                ks,
                vc,
                vs,
                args_u,
                begin,
                end,
                prefix,
                row_tm_s,
                tid_u,
                single_chunk,
                0,
            );
            verify_sweep_chunk_h1(
                qsm,
                kc,
                ks,
                vc,
                vs,
                args_u,
                begin,
                end,
                prefix,
                row_tm_s,
                tid_u,
                single_chunk,
                1,
            );
            c += 1;
        }

        ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+l") dt_u,
            inout("+r") vb,
            inout("+r") tid_u,
            inout("+r") l_u,
            clobber("memory"),
        );

        let g = vb % (NG as u32);
        let r1 = vb / (NG as u32);
        let kvh = r1 % 2;
        let r = r1 / 2;
        let h0 = kvh * 12 + g * (HB as u32);
        let idx0 = (r as usize) * 24 + (h0 as usize);
        let idx1 = idx0 + 1;
        let tid = tid_u as usize;
        let dt = dt_u as *const u64;
        let qsm = (Ctx {
            bx: 0,
            tid: 0,
            dt: dt_u,
            wt: 0,
            args: args_u,
            aux: 0,
        })
        .sh_f32(0);
        let part = mg_ptr(dt, MG_D_ATTN_PART) as *mut f32;
        let partm = mg_ptr(dt, MG_D_ATTN_PARTM) as *mut f32;
        let partl = mg_ptr(dt, MG_D_ATTN_PARTL) as *mut f32;
        *part.add(idx0 * 256 + tid) = *qsm.add(512 + tid);
        *part.add(idx1 * 256 + tid) = *qsm.add(768 + tid);
        if tid == 0 {
            *partm.add(idx0) = *qsm.add(3088);
            *partl.add(idx0) = *qsm.add(3090);
            *partm.add(idx1) = *qsm.add(3089);
            *partl.add(idx1) = *qsm.add(3091);
        }
        thread::sync_threads();
        vb += FUSED_CTAS as u32;
    }
}

// ===========================================================================
// Team 2 Multi-Agent Batched Decode (`fused_batch_decode`, M = 1..=16) +
// Stage 4A Full-GQA `HB = 12` (`NG = 1`, `1.0x` KV reads) `1M` Paged-KV Scan
// ===========================================================================
const HB12_STEP: usize = 24;
const HB12_BUF_BYTES: usize = HB12_STEP * PRE_TILE_BYTES; // 24 * 416 = 9,984 B
const HB12_SMEM_WORDS: usize = (2 * HB12_BUF_BYTES) / 4; // 4,992 words = 19,968 B <= 24,576 B

const _: () = assert!(
    HB12_STEP <= 32 && HB12_BUF_BYTES % 16 == 0 && HB12_SMEM_WORDS <= WIDE_SH_F32,
    "HB=12 double-buffered KV tile (HB12_STEP=24, 19,968 B) escaped WIDE_SH_F32 or 16B/32-lane contract"
);

/// L3-B2 Producer helper for Stage 4A `HB = 12`: warps `6..7` (`pw in 0..2`) stream `tp <= 24`
/// contiguous positions from ONE physical KV page (`phys_page_base`) into `tile`:
///   - `kc` (256 B/pos) & `vc` (128 B/pos) via `16 B` `cp.async.cg.shared.global` (L1-bypass)
///   - `vs` (16 B/pos) coalesced across warp `pw == 0` (`lane < tp`) via `cp.async.cg.shared.global`
///   - `ks` (2 B/pos) coalesced across warp `pw == 1` (`lane < tp`, `<= 3` 32B sectors) overlapped
///     behind the committed `cp.async.cg` group before `cp_wait(0)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn batched_hb12_stage_tile<const PF_STEP1: bool>(
    tile: *mut u8,
    kc: *const u8,
    ks: *const u8,
    vc: *const u8,
    vs: *const u8,
    phys_page_base: usize,
    page_off0: usize,
    tp: usize,
    rem_in_page: usize,
    pw: usize,
    lane: usize,
) {
    let d0: usize = phys_page_base + page_off0;
    let mut pi = pw;
    while pi < tp {
        let d: usize = d0 + pi;
        let dst = tile.add(pi * PRE_TILE_BYTES);
        if lane < 16 {
            cp_async16(dst.add(lane * 16), kc.add(d * 512 + lane * 16));
        } else if lane < 24 {
            let vl = lane - 16;
            cp_async16(dst.add(256 + vl * 16), vc.add(d * 256 + vl * 16));
        }
        pi += 2;
    }
    if pw == 0 && lane < tp {
        cp_async16(
            tile.add(lane * PRE_TILE_BYTES + 384),
            vs.add((d0 + lane) * 32),
        );
    }
    cp_commit();
    if pw == 1 && lane < tp {
        *(tile.add(lane * PRE_TILE_BYTES + 400) as *mut u16) =
            ld_global_cs_u16(ks.add((d0 + lane) * 4));
    }
    // W4 deep L2 lookahead (+1/+2 tiles on prologue, +2 tiles in steady state) hidden inside
    // the `cp_wait(0)` drain window strictly within the current physical page (`rem_in_page`),
    // adding `+0` live GPRs on consumer warps `0..5`.
    if lane == 0 || lane == 8 || lane == 16 || lane == 24 || lane == 25 {
        let pf_off = if PF_STEP1 { HB12_STEP } else { HB12_STEP * 2 };
        if pf_off < rem_in_page {
            let pf_tp = (rem_in_page - pf_off).min(HB12_STEP);
            let d_pf0 = d0 + pf_off;
            let mut pfi = pw;
            while pfi < pf_tp {
                let d = d_pf0 + pfi;
                let p_addr = if lane == 0 {
                    kc.add(d * 512)
                } else if lane == 8 {
                    kc.add(d * 512 + 128)
                } else if lane == 16 {
                    vc.add(d * 256)
                } else if lane == 24 {
                    vs.add(d * 32)
                } else {
                    ks.add(d * 4)
                };
                ptx_asm!("prefetch.global.L2 [%0];", in("l") p_addr);
                pfi += 2;
            }
        }
        if PF_STEP1 && HB12_STEP * 2 < rem_in_page {
            let pf_tp2 = (rem_in_page - HB12_STEP * 2).min(HB12_STEP);
            let d_pf2 = d0 + HB12_STEP * 2;
            let mut pfi = pw;
            while pfi < pf_tp2 {
                let d = d_pf2 + pfi;
                let p_addr = if lane == 0 {
                    kc.add(d * 512)
                } else if lane == 8 {
                    kc.add(d * 512 + 128)
                } else if lane == 16 {
                    vc.add(d * 256)
                } else if lane == 24 {
                    vs.add(d * 32)
                } else {
                    ks.add(d * 4)
                };
                ptx_asm!("prefetch.global.L2 [%0];", in("l") p_addr);
                pfi += 2;
            }
        }
    }
    cp_wait(0);
}

/// Consumer helper for Stage 4A `HB = 12`: each of the `6` consumer warps (`warp_id in 0..6`)
/// sweeps BOTH of its assigned Q-heads (`h0`, `h1`) over `tile[0..tp]`, reading and
/// dequantizing `K`/`V`/`ks`/`vs` ONCE per position with exact `0`-ULP FP32 online softmax.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn batched_hb12_sweep_h2(
    tile: *const u8,
    tp: usize,
    lane: usize,
    q0_0: f32,
    q0_1: f32,
    q0_2: f32,
    q0_3: f32,
    q0_4: f32,
    q0_5: f32,
    q0_6: f32,
    q0_7: f32,
    q1_0: f32,
    q1_1: f32,
    q1_2: f32,
    q1_3: f32,
    q1_4: f32,
    q1_5: f32,
    q1_6: f32,
    q1_7: f32,
    m0: &mut f32,
    l0: &mut f32,
    a0_0: &mut f32,
    a0_1: &mut f32,
    a0_2: &mut f32,
    a0_3: &mut f32,
    a0_4: &mut f32,
    a0_5: &mut f32,
    a0_6: &mut f32,
    a0_7: &mut f32,
    m1: &mut f32,
    l1: &mut f32,
    a1_0: &mut f32,
    a1_1: &mut f32,
    a1_2: &mut f32,
    a1_3: &mut f32,
    a1_4: &mut f32,
    a1_5: &mut f32,
    a1_6: &mut f32,
    a1_7: &mut f32,
) {
    let d0 = lane * 8;
    let kg = lane >> 4;
    let vg = lane >> 1;
    let mut i = 0usize;
    while i < tp {
        let base = tile.add(i * PRE_TILE_BYTES);
        let k0w = *(base.add(d0) as *const u32);
        let k1w = *(base.add(d0 + 4) as *const u32);
        let kf = e8m0_to_f32(*base.add(400 + kg));
        let (k0, k1, k2, k3) = cvt_e4m3x4_f32x4_hw(k0w);
        let (k4, k5, k6, k7) = cvt_e4m3x4_f32x4_hw(k1w);

        let mut dot0 = ((q0_0 * k0 + q0_1 * k1)
            + (q0_2 * k2 + q0_3 * k3)
            + ((q0_4 * k4 + q0_5 * k5) + (q0_6 * k6 + q0_7 * k7)))
            * kf;
        let mut dot1 = ((q1_0 * k0 + q1_1 * k1)
            + (q1_2 * k2 + q1_3 * k3)
            + ((q1_4 * k4 + q1_5 * k5) + (q1_6 * k6 + q1_7 * k7)))
            * kf;
        let mut off = 16u32;
        while off > 0 {
            dot0 += warp::shuffle_xor_f32(dot0, off);
            dot1 += warp::shuffle_xor_f32(dot1, off);
            off >>= 1;
        }

        let sc0 = dot0 * 0.0625f32;
        let mn0 = if sc0 > *m0 { sc0 } else { *m0 };
        let c0 = (*m0 - mn0).exp();
        let w0 = (sc0 - mn0).exp();
        *m0 = mn0;
        *l0 = *l0 * c0 + w0;

        let sc1 = dot1 * 0.0625f32;
        let mn1 = if sc1 > *m1 { sc1 } else { *m1 };
        let c1 = (*m1 - mn1).exp();
        let w1 = (sc1 - mn1).exp();
        *m1 = mn1;
        *l1 = *l1 * c1 + w1;

        let vp = *(base.add(256 + lane * 4) as *const u32);
        let vsc = cvt_e4m3_f32_hw(*base.add(384 + vg));
        let wv0 = w0 * vsc;
        let wv1 = w1 * vsc;

        // L1-A5: hardware `cvt.rn.bf16x2.e2m1x2` + S01 `0x8 -> +0.0` mask, 1 byte at a time (`0`-ULP).
        let (v0, v1) = cvt_e2m1x2_f32_s01(vp);
        *a0_0 = *a0_0 * c0 + wv0 * v0;
        *a0_1 = *a0_1 * c0 + wv0 * v1;
        *a1_0 = *a1_0 * c1 + wv1 * v0;
        *a1_1 = *a1_1 * c1 + wv1 * v1;

        let (v2, v3) = cvt_e2m1x2_f32_s01(vp >> 8);
        *a0_2 = *a0_2 * c0 + wv0 * v2;
        *a0_3 = *a0_3 * c0 + wv0 * v3;
        *a1_2 = *a1_2 * c1 + wv1 * v2;
        *a1_3 = *a1_3 * c1 + wv1 * v3;

        let (v4, v5) = cvt_e2m1x2_f32_s01(vp >> 16);
        *a0_4 = *a0_4 * c0 + wv0 * v4;
        *a0_5 = *a0_5 * c0 + wv0 * v5;
        *a1_4 = *a1_4 * c1 + wv1 * v4;
        *a1_5 = *a1_5 * c1 + wv1 * v5;

        let (v6, v7) = cvt_e2m1x2_f32_s01(vp >> 24);
        *a0_6 = *a0_6 * c0 + wv0 * v6;
        *a0_7 = *a0_7 * c0 + wv0 * v7;
        *a1_6 = *a1_6 * c1 + wv1 * v6;
        *a1_7 = *a1_7 * c1 + wv1 * v7;

        i += 1;
    }
}

/// L3-B2: Map global chunk index `c_glob` in `[0, B_TOTAL_ATTN_CHUNKS)` to `(row r, local_c)`
/// via `BatchRowMeta[0..m_rows]` (`attn_part_off`, `attn_chunks`) using an exact 4-step
/// lower-bound binary search on monotonic `end[r] = attn_part_off + attn_chunks` (`m_rows <= 16`).
#[inline(always)]
unsafe fn find_batch_chunk_row(
    meta_ptr: *const super::fused::BatchRowMeta,
    m_rows: u32,
    c_glob: u32,
) -> (u32, u32) {
    const _: () = assert!(
        super::fused::BATCH_MAX_ROWS <= 16,
        "4-step binary search assumes BATCH_MAX_ROWS <= 16"
    );
    let mut lo = 0u32;
    let mut step = 8u32;
    while step > 0 {
        let mid = lo + step;
        if mid <= m_rows {
            let p = meta_ptr.add((mid - 1) as usize);
            let end_mid = ((*p).attn_part_off as u32) + ((*p).attn_chunks as u32);
            if end_mid <= c_glob {
                lo = mid;
            }
        }
        step >>= 1;
    }
    if lo < m_rows {
        let p = meta_ptr.add(lo as usize);
        let off = (*p).attn_part_off as u32;
        let ch = (*p).attn_chunks as u32;
        if c_glob >= off && c_glob < off + ch {
            return (lo, c_glob - off);
        }
    }
    (0u32, 0u32)
}

#[inline(always)]
unsafe fn find_batch_anchor_row(
    meta_ptr: *const super::fused::BatchRowMeta,
    r: u32,
) -> u32 {
    let cur = *meta_ptr.add(r as usize);
    let si_r = cur.session_idx;
    let mut cur_pos = cur.pos;
    let mut ra = r;
    while ra > 0 {
        let pm = *meta_ptr.add((ra - 1) as usize);
        if (pm.flags & super::fused::BATCH_ROW_LIVE) != 0
            && pm.session_idx == si_r
            && pm.pos + 1 == cur_pos
        {
            ra -= 1;
            cur_pos = pm.pos;
        } else {
            break;
        }
    }
    ra
}

/// Stage 4A Full-GQA `HB = 12` (`NG = 1`, `1.0x` KV DRAM reads) warp-specialized chunk:
///   - Warps `0..5` (6 consumer warps): own all `12` Q-heads (`2` heads/warp in registers)
///   - Warps `6..7` (2 producer warps): page-granular outer loop (dense `n_pos <= 2051`) OR
///     Top-512 + unpooled tail sparse stream (`anchor_pos + 1 > 2051` when `sparse_allowed != 0`)
///     double-buffered into `KV_tile[2][24][416 B]` (`19,968 B <= 24,576 B`)
///   - Writes directly to `d_attn_part[(c_glob * 24 + h) * 256 + ..]` with zero cross-warp merge.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn batched_hb12_chunk(
    dt_u: u64,
    args_u: u64,
    sh_u: u64,
    tid_u: u32,
    l_u: u32,
    m_rows_u: u32,
    c_glob: u32,
    kvh: u32,
    sparse_allowed: u32,
) {
    let mut dt_s = dt_u;
    let mut args_s = args_u;
    let mut sh_s = sh_u;
    let mut tid_s = tid_u;
    let mut l_s = l_u;
    let mut m_rows_s = m_rows_u;
    let mut c_glob_s = c_glob;
    let mut kvh_s = kvh;
    let mut sp_allow_s = sparse_allowed;
    ptx_asm!(
        "",
        inout("+l") dt_s,
        inout("+l") args_s,
        inout("+l") sh_s,
        inout("+r") tid_s,
        inout("+r") l_s,
        inout("+r") m_rows_s,
        inout("+r") c_glob_s,
        inout("+r") kvh_s,
        inout("+r") sp_allow_s,
        clobber("memory"),
    );

    let tid = tid_s as usize;
    let warp_id = tid >> 5;
    let lane = tid & 31;
    let meta_ptr =
        arg_u64(args_s, super::fused::B_ROW_META_PTR) as *const super::fused::BatchRowMeta;
    let (r, local_c) = find_batch_chunk_row(meta_ptr, m_rows_s, c_glob_s);
    let meta = *meta_ptr.add(r as usize);
    let live = (meta.flags & super::fused::BATCH_ROW_LIVE) != 0;
    let chunks_r = (meta.attn_chunks as u32).max(1);
    let n_pos: u32 = if live { (meta.pos as u32) + 1 } else { 0u32 };

    let r_anchor = if sp_allow_s != 0 && live {
        find_batch_anchor_row(meta_ptr, r)
    } else {
        r
    };
    let anchor_pos = if sp_allow_s != 0 && live {
        (*meta_ptr.add(r_anchor as usize)).pos
    } else {
        meta.pos
    };
    let use_sparse_row = sp_allow_s != 0 && live && (anchor_pos as usize + 1) >= SPARSE_DECODE_MIN_NPOS;
    let (begin, end, sel_toks, tail_start, block_ids) = if use_sparse_row {
        let counts = arg_u64(args_s, super::fused_st_qsa_prep::AP_IDX_COUNTS) as *const i32;
        let k_raw = *counts.add(r_anchor as usize);
        let k_cnt: u32 = if k_raw <= 0 {
            0
        } else if (k_raw as u32) > IDX_TOP_K {
            IDX_TOP_K
        } else {
            k_raw as u32
        };
        let st = k_cnt << 2;
        let ts = anchor_pos & !3u32;
        let eff_n = st + (n_pos - ts);
        let per = (eff_n + chunks_r - 1) / chunks_r;
        let b = local_c * per;
        let e = (b + per).min(eff_n);
        let bids = (arg_u64(args_s, super::fused_st_qsa_prep::AP_IDX_BLOCK_IDS) as *const i32)
            .add((r_anchor as usize) * 512);
        (b, e, st, ts, bids)
    } else {
        let per: u32 = (n_pos + chunks_r - 1) / chunks_r;
        let b: u32 = local_c * per;
        let e: u32 = (b + per).min(n_pos);
        (b, e, 0u32, 0u32, core::ptr::null())
    };

    // W4 empty/causal-beyond-pos chunk fast-skip (CTA-uniform): skip Q loads, SMEM
    // staging/syncs, and 2 KB `d_attn_part` stores (`merge_batched_meta_pair2` skips
    // chunks with `partl == 0.0`).
    if begin >= end {
        if warp_id < 6 && lane == 0 {
            let dt = dt_s as *const u64;
            let h0 = (kvh_s as usize) * 12 + warp_id * 2;
            let idx0 = (c_glob_s as usize) * 24 + h0;
            let partm = mg_ptr(dt, MG_D_ATTN_PARTM) as *mut f32;
            let partl = mg_ptr(dt, MG_D_ATTN_PARTL) as *mut f32;
            *partm.add(idx0) = -1e30f32;
            *partl.add(idx0) = 0.0f32;
            *partm.add(idx0 + 1) = -1e30f32;
            *partl.add(idx0 + 1) = 0.0f32;
        }
        return;
    }

    if warp_id >= 6 {
        // Producer warps 6..7: never hold Q/O accumulators live.
        {
            let dt = dt_s as *const u64;
            let maxp = arg_u64(args_s, PP_MAXP) as usize;
            let cslot = arg_u64(args_s, PP_CSLOT) as usize;
            let pagetbl_si = meta.kv_page_table_ptr as *const u32;
            let qidx = ((l_s + 1) / 4 - 1) as usize;
            let layer_cbase = if pagetbl_si.is_null() {
                qidx * maxp + (meta.session_idx as usize) * cslot
            } else {
                qidx * maxp
            };
            let kc = (mg_ptr(dt, super::qsa_kv::MG_D_KCODE as usize) as *const u8)
                .add(layer_cbase * 512 + (kvh_s as usize) * 256);
            let ks = (mg_ptr(dt, super::qsa_kv::MG_D_KSCALE as usize) as *const u8)
                .add(layer_cbase * 4 + (kvh_s as usize) * 2);
            let vc = (mg_ptr(dt, super::qsa_kv::MG_D_VCODE as usize) as *const u8)
                .add(layer_cbase * 256 + (kvh_s as usize) * 128);
            let vs = (mg_ptr(dt, super::qsa_kv::MG_D_VSCALE as usize) as *const u8)
                .add(layer_cbase * 32 + (kvh_s as usize) * 16);

            let tile0 = sh_s as *mut u8;
            let tile1 = tile0.add(HB12_BUF_BYTES);
            let pw = warp_id - 6;

            if use_sparse_row {
                let tp0 = (end - begin).min(HB12_STEP as u32);
                s7e_sparse_stage_tile_2w::<true>(
                    tile0, kc, ks, vc, vs, pagetbl_si, block_ids, sel_toks, tail_start, n_pos,
                    begin, end, HB12_STEP as u32, tp0 as usize, pw, lane,
                );
                thread::sync_threads();

                let mut v_next = begin + tp0;
                let mut buf = 0u32;
                while v_next < end {
                    let tp_nxt = (end - v_next).min(HB12_STEP as u32);
                    let nxt_tile = if buf == 0 { tile1 } else { tile0 };
                    s7e_sparse_stage_tile_2w::<false>(
                        nxt_tile, kc, ks, vc, vs, pagetbl_si, block_ids, sel_toks, tail_start,
                        n_pos, v_next, end, HB12_STEP as u32, tp_nxt as usize, pw, lane,
                    );
                    thread::sync_threads();
                    buf ^= 1;
                    v_next += tp_nxt;
                }
            } else {
                let lp0 = begin >> 9;
                let pe0 = ((lp0 + 1) << 9).min(end);
                let rem0 = (pe0 - begin) as usize;
                let tp0 = (pe0 - begin).min(HB12_STEP as u32);
                let mut cached_lp = lp0;
                let mut cached_phys_base: usize = if pagetbl_si.is_null() {
                    (lp0 as usize) << 9
                } else {
                    let pp = *pagetbl_si.add(lp0 as usize);
                    if pp == u32::MAX {
                        ptx_asm!("trap;");
                    }
                    (pp as usize) * 512
                };
                batched_hb12_stage_tile::<true>(
                    tile0,
                    kc,
                    ks,
                    vc,
                    vs,
                    cached_phys_base,
                    (begin & 511) as usize,
                    tp0 as usize,
                    rem0,
                    pw,
                    lane,
                );
                thread::sync_threads();

                let mut p_next = begin + tp0;
                let mut buf = 0u32;
                while p_next < end {
                    let lp_nxt = p_next >> 9;
                    let pe_nxt = ((lp_nxt + 1) << 9).min(end);
                    let rem_nxt = (pe_nxt - p_next) as usize;
                    let tp_nxt = (pe_nxt - p_next).min(HB12_STEP as u32);
                    let nxt_tile = if buf == 0 { tile1 } else { tile0 };
                    if lp_nxt != cached_lp {
                        cached_lp = lp_nxt;
                        cached_phys_base = if pagetbl_si.is_null() {
                            (lp_nxt as usize) << 9
                        } else {
                            let pp = *pagetbl_si.add(lp_nxt as usize);
                            if pp == u32::MAX {
                                ptx_asm!("trap;");
                            }
                            (pp as usize) * 512
                        };
                    }
                    batched_hb12_stage_tile::<false>(
                        nxt_tile,
                        kc,
                        ks,
                        vc,
                        vs,
                        cached_phys_base,
                        (p_next & 511) as usize,
                        tp_nxt as usize,
                        rem_nxt,
                        pw,
                        lane,
                    );
                    thread::sync_threads();
                    buf ^= 1;
                    p_next += tp_nxt;
                }
            }
        }
    } else {
        // Consumer warps 0..5: never hold `kc`/`ks`/`vc`/`vs`/`pagetbl_si` live.
        let mut m0 = -1e30f32;
        let mut l0 = 0.0f32;
        let (mut a0_0, mut a0_1, mut a0_2, mut a0_3, mut a0_4, mut a0_5, mut a0_6, mut a0_7) = (
            0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32,
        );
        let mut m1 = -1e30f32;
        let mut l1 = 0.0f32;
        let (mut a1_0, mut a1_1, mut a1_2, mut a1_3, mut a1_4, mut a1_5, mut a1_6, mut a1_7) = (
            0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32,
        );

        {
            let dt = dt_s as *const u64;
            let qbase = arg_u64(args_s, PP_QROWS);
            let qrow_ptr = if qbase != 0 {
                let qstride_b = arg_u64(args_s, PP_QSTRIDE) * 4;
                (qbase + (r as u64) * qstride_b) as *const f32
            } else {
                (mg_ptr(dt, MG_D_QSA_ATTN) as *const f32).add((r as usize) * 24 * 256)
            };
            let h0 = (kvh_s as usize) * 12 + warp_id * 2;
            let qp0 = qrow_ptr.add(h0 * 256 + lane * 8);
            let (q0_0, q0_1, q0_2, q0_3, q0_4, q0_5, q0_6, q0_7) = (
                *qp0,
                *qp0.add(1),
                *qp0.add(2),
                *qp0.add(3),
                *qp0.add(4),
                *qp0.add(5),
                *qp0.add(6),
                *qp0.add(7),
            );
            let qp1 = qp0.add(256);
            let (q1_0, q1_1, q1_2, q1_3, q1_4, q1_5, q1_6, q1_7) = (
                *qp1,
                *qp1.add(1),
                *qp1.add(2),
                *qp1.add(3),
                *qp1.add(4),
                *qp1.add(5),
                *qp1.add(6),
                *qp1.add(7),
            );

            let tile0 = sh_s as *mut u8;
            let tile1 = tile0.add(HB12_BUF_BYTES);
            let mut tp_cur = if use_sparse_row {
                (end - begin).min(HB12_STEP as u32)
            } else {
                let lp0 = begin >> 9;
                let pe0 = ((lp0 + 1) << 9).min(end);
                (pe0 - begin).min(HB12_STEP as u32)
            };
            let mut p_next = begin + tp_cur;

            // Wait for producer prologue tile 0.
            thread::sync_threads();

            let mut buf = 0u32;
            while p_next < end {
                let tp_nxt = if use_sparse_row {
                    (end - p_next).min(HB12_STEP as u32)
                } else {
                    let lp_nxt = p_next >> 9;
                    let pe_nxt = ((lp_nxt + 1) << 9).min(end);
                    (pe_nxt - p_next).min(HB12_STEP as u32)
                };
                let cur_tile = if buf == 0 { tile0 } else { tile1 };
                batched_hb12_sweep_h2(
                    cur_tile,
                    tp_cur as usize,
                    lane,
                    q0_0,
                    q0_1,
                    q0_2,
                    q0_3,
                    q0_4,
                    q0_5,
                    q0_6,
                    q0_7,
                    q1_0,
                    q1_1,
                    q1_2,
                    q1_3,
                    q1_4,
                    q1_5,
                    q1_6,
                    q1_7,
                    &mut m0,
                    &mut l0,
                    &mut a0_0,
                    &mut a0_1,
                    &mut a0_2,
                    &mut a0_3,
                    &mut a0_4,
                    &mut a0_5,
                    &mut a0_6,
                    &mut a0_7,
                    &mut m1,
                    &mut l1,
                    &mut a1_0,
                    &mut a1_1,
                    &mut a1_2,
                    &mut a1_3,
                    &mut a1_4,
                    &mut a1_5,
                    &mut a1_6,
                    &mut a1_7,
                );
                thread::sync_threads();
                buf ^= 1;
                tp_cur = tp_nxt;
                p_next += tp_nxt;
            }

            // Epilogue: sweep the final staged tile.
            let cur_tile = if buf == 0 { tile0 } else { tile1 };
            batched_hb12_sweep_h2(
                cur_tile,
                tp_cur as usize,
                lane,
                q0_0,
                q0_1,
                q0_2,
                q0_3,
                q0_4,
                q0_5,
                q0_6,
                q0_7,
                q1_0,
                q1_1,
                q1_2,
                q1_3,
                q1_4,
                q1_5,
                q1_6,
                q1_7,
                &mut m0,
                &mut l0,
                &mut a0_0,
                &mut a0_1,
                &mut a0_2,
                &mut a0_3,
                &mut a0_4,
                &mut a0_5,
                &mut a0_6,
                &mut a0_7,
                &mut m1,
                &mut l1,
                &mut a1_0,
                &mut a1_1,
                &mut a1_2,
                &mut a1_3,
                &mut a1_4,
                &mut a1_5,
                &mut a1_6,
                &mut a1_7,
            );
        }

        // Direct store to `(c_glob * 24 + h)` (zero cross-warp merge!); fence prevents
        // hoisting `part`/`partm`/`partl`/`h0` above the sweep loop.
        ptx_asm!(
            "",
            inout("+l") dt_s,
            inout("+r") tid_s,
            inout("+r") c_glob_s,
            inout("+r") kvh_s,
            clobber("memory"),
        );
        let warp_e = (tid_s >> 5) as usize;
        let lane_e = (tid_s & 31) as usize;
        let dt = dt_s as *const u64;
        let h0 = (kvh_s as usize) * 12 + warp_e * 2;
        let idx0 = (c_glob_s as usize) * 24 + h0;
        let idx1 = idx0 + 1;
        let part = mg_ptr(dt, MG_D_ATTN_PART) as *mut f32;
        let partm = mg_ptr(dt, MG_D_ATTN_PARTM) as *mut f32;
        let partl = mg_ptr(dt, MG_D_ATTN_PARTL) as *mut f32;
        let p0 = part.add(idx0 * 256 + lane_e * 8);
        s7e_st_v4_f32(p0, a0_0, a0_1, a0_2, a0_3);
        s7e_st_v4_f32(p0.add(4), a0_4, a0_5, a0_6, a0_7);
        let p1 = part.add(idx1 * 256 + lane_e * 8);
        s7e_st_v4_f32(p1, a1_0, a1_1, a1_2, a1_3);
        s7e_st_v4_f32(p1.add(4), a1_4, a1_5, a1_6, a1_7);
        if lane_e == 0 {
            *partm.add(idx0) = m0;
            *partl.add(idx0) = l0;
            *partm.add(idx1) = m1;
            *partl.add(idx1) = l1;
        }
    }
    thread::sync_threads();
}

/// Cross-warp 8-warp reduction helper for `batched_hb2_chunk`, writing directly to `idx`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn part_merge_head_idx(
    red: *mut f32,
    part: *mut f32,
    partm: *mut f32,
    partl: *mut f32,
    idx: usize,
    tid: usize,
    warp_id: usize,
    lane: usize,
    mv: f32,
    lv: f32,
    a0: f32,
    a1: f32,
    a2: f32,
    a3: f32,
    a4: f32,
    a5: f32,
    a6: f32,
    a7: f32,
) {
    let base = warp_id * 256;
    *red.add(base + lane * 8 + 0) = a0;
    *red.add(base + lane * 8 + 1) = a1;
    *red.add(base + lane * 8 + 2) = a2;
    *red.add(base + lane * 8 + 3) = a3;
    *red.add(base + lane * 8 + 4) = a4;
    *red.add(base + lane * 8 + 5) = a5;
    *red.add(base + lane * 8 + 6) = a6;
    *red.add(base + lane * 8 + 7) = a7;
    if lane == 0 {
        *red.add(2048 + warp_id) = mv;
        *red.add(2056 + warp_id) = lv;
    }
    thread::sync_threads();

    let mut gm = -1e30f32;
    for w in 0..8usize {
        let mw = *red.add(2048 + w);
        if mw > gm {
            gm = mw;
        }
    }
    let mut gl = 0.0f32;
    let mut gacc = 0.0f32;
    for w in 0..8usize {
        let f = (*red.add(2048 + w) - gm).exp();
        gl += *red.add(2056 + w) * f;
        gacc += *red.add(w * 256 + tid) * f;
    }
    *part.add(idx * 256 + tid) = gacc;
    if tid == 0 {
        *partm.add(idx) = gm;
        *partl.add(idx) = gl;
    }
    thread::sync_threads();
}

/// Fast L2-resident `HB = 2` (`NG = 6`) chunk for short-context batched decode
/// (`B_MODE_FLAGS & 2 == 0`): 8 warps stride `[begin, end)` by 8 and merge into
/// `idx = c_glob * 24 + h0/h1` (`8,256 B` SMEM <= `24,576 B`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn batched_hb2_chunk(
    dt_u: u64,
    args_u: u64,
    sh_u: u64,
    tid_u: u32,
    l_u: u32,
    m_rows_u: u32,
    c_glob: u32,
    kvh: u32,
    g: u32,
    sparse_allowed: u32,
) {
    let mut dt_s = dt_u;
    let mut args_s = args_u;
    let mut sh_s = sh_u;
    let mut tid_s = tid_u;
    let mut l_s = l_u;
    let mut m_rows_s = m_rows_u;
    let mut c_glob_s = c_glob;
    let mut kvh_s = kvh;
    let mut g_s = g;
    let mut sp_allow_s = sparse_allowed;
    ptx_asm!(
        "",
        inout("+l") dt_s,
        inout("+l") args_s,
        inout("+l") sh_s,
        inout("+r") tid_s,
        inout("+r") l_s,
        inout("+r") m_rows_s,
        inout("+r") c_glob_s,
        inout("+r") kvh_s,
        inout("+r") g_s,
        inout("+r") sp_allow_s,
        clobber("memory"),
    );

    let tid = tid_s as usize;
    let warp_id = tid >> 5;
    let lane = tid & 31;
    let meta_ptr =
        arg_u64(args_s, super::fused::B_ROW_META_PTR) as *const super::fused::BatchRowMeta;
    let (r, local_c) = find_batch_chunk_row(meta_ptr, m_rows_s, c_glob_s);
    let meta = *meta_ptr.add(r as usize);
    let live = (meta.flags & super::fused::BATCH_ROW_LIVE) != 0;
    let chunks_r = (meta.attn_chunks as usize).max(1);
    let n_pos = if live {
        (meta.pos as usize) + 1
    } else {
        0usize
    };
    let r_anchor = if sp_allow_s != 0 && live {
        find_batch_anchor_row(meta_ptr, r)
    } else {
        r
    };
    let anchor_pos = if sp_allow_s != 0 && live {
        (*meta_ptr.add(r_anchor as usize)).pos as usize
    } else {
        meta.pos as usize
    };
    let use_sparse_row = sp_allow_s != 0 && live && (anchor_pos + 1) >= SPARSE_DECODE_MIN_NPOS;
    let (begin, end, sel_toks, tail_start, block_ids) = if use_sparse_row {
        let counts = arg_u64(args_s, super::fused_st_qsa_prep::AP_IDX_COUNTS) as *const i32;
        let k_raw = *counts.add(r_anchor as usize);
        let k_cnt: usize = if k_raw <= 0 {
            0
        } else if (k_raw as usize) > IDX_TOP_K as usize {
            IDX_TOP_K as usize
        } else {
            k_raw as usize
        };
        let st = k_cnt << 2;
        let ts = anchor_pos & !3usize;
        let eff_n = st + (n_pos - ts);
        let per = (eff_n + chunks_r - 1) / chunks_r;
        let b = (local_c as usize) * per;
        let e = (b + per).min(eff_n);
        let bids = (arg_u64(args_s, super::fused_st_qsa_prep::AP_IDX_BLOCK_IDS) as *const i32)
            .add((r_anchor as usize) * 512);
        (b, e, st, ts, bids)
    } else {
        let per = (n_pos + chunks_r - 1) / chunks_r;
        let b = (local_c as usize) * per;
        let e = (b + per).min(n_pos);
        (b, e, 0usize, 0usize, core::ptr::null())
    };

    // W4 empty/causal-beyond-pos chunk fast-skip (CTA-uniform): skip Q loads, 8-warp
    // SMEM reduction (`2` barriers), and `d_attn_part` stores (`merge_batched_meta_pair2`
    // skips chunks with `partl == 0.0`).
    if begin >= end {
        if tid == 0 {
            let dt = dt_s as *const u64;
            let h0 = (kvh_s as usize) * 12 + (g_s as usize) * 2;
            let idx0 = (c_glob_s as usize) * 24 + h0;
            let partm = mg_ptr(dt, MG_D_ATTN_PARTM) as *mut f32;
            let partl = mg_ptr(dt, MG_D_ATTN_PARTL) as *mut f32;
            *partm.add(idx0) = -1e30f32;
            *partl.add(idx0) = 0.0f32;
            *partm.add(idx0 + 1) = -1e30f32;
            *partl.add(idx0 + 1) = 0.0f32;
        }
        return;
    }

    let mut m0 = -1e30f32;
    let mut l0 = 0.0f32;
    let (mut a0_0, mut a0_1, mut a0_2, mut a0_3, mut a0_4, mut a0_5, mut a0_6, mut a0_7) = (
        0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32,
    );
    let mut m1 = -1e30f32;
    let mut l1 = 0.0f32;
    let (mut a1_0, mut a1_1, mut a1_2, mut a1_3, mut a1_4, mut a1_5, mut a1_6, mut a1_7) = (
        0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32,
    );

    {
        let dt = dt_s as *const u64;
        let h0 = (kvh_s as usize) * 12 + (g_s as usize) * 2;
        let qbase = arg_u64(args_s, PP_QROWS);
        let qrow_ptr = if qbase != 0 {
            let qstride_b = arg_u64(args_s, PP_QSTRIDE) * 4;
            (qbase + (r as u64) * qstride_b) as *const f32
        } else {
            (mg_ptr(dt, MG_D_QSA_ATTN) as *const f32).add((r as usize) * 24 * 256)
        };
        let qp0 = qrow_ptr.add(h0 * 256 + lane * 8);
        let (q0_0, q0_1, q0_2, q0_3, q0_4, q0_5, q0_6, q0_7) = (
            *qp0,
            *qp0.add(1),
            *qp0.add(2),
            *qp0.add(3),
            *qp0.add(4),
            *qp0.add(5),
            *qp0.add(6),
            *qp0.add(7),
        );
        let qp1 = qp0.add(256);
        let (q1_0, q1_1, q1_2, q1_3, q1_4, q1_5, q1_6, q1_7) = (
            *qp1,
            *qp1.add(1),
            *qp1.add(2),
            *qp1.add(3),
            *qp1.add(4),
            *qp1.add(5),
            *qp1.add(6),
            *qp1.add(7),
        );

        let maxp = arg_u64(args_s, PP_MAXP) as usize;
        let cslot = arg_u64(args_s, PP_CSLOT) as usize;
        let pagetbl_si = meta.kv_page_table_ptr as *const u32;
        let qidx = ((l_s + 1) / 4 - 1) as usize;
        let layer_cbase = if pagetbl_si.is_null() {
            qidx * maxp + (meta.session_idx as usize) * cslot
        } else {
            qidx * maxp
        };
        let kc = (mg_ptr(dt, super::qsa_kv::MG_D_KCODE as usize) as *const u8)
            .add(layer_cbase * 512 + (kvh_s as usize) * 256);
        let ks = (mg_ptr(dt, super::qsa_kv::MG_D_KSCALE as usize) as *const u8)
            .add(layer_cbase * 4 + (kvh_s as usize) * 2);
        let vc = (mg_ptr(dt, super::qsa_kv::MG_D_VCODE as usize) as *const u8)
            .add(layer_cbase * 256 + (kvh_s as usize) * 128);
        let vs = (mg_ptr(dt, super::qsa_kv::MG_D_VSCALE as usize) as *const u8)
            .add(layer_cbase * 32 + (kvh_s as usize) * 16);

        let d0 = lane * 8;
        let kg = lane >> 4;
        let vg = lane >> 1;
        macro_rules! resolve_phys {
            ($pos:expr) => {{
                let pv: usize = $pos;
                let p_tok = if use_sparse_row {
                    let pt = if pv < sel_toks {
                        ((*block_ids.add(pv >> 2) as u32 as usize) << 2) | (pv & 3)
                    } else {
                        tail_start + (pv - sel_toks)
                    };
                    if pt >= n_pos {
                        ptx_asm!("trap;");
                    }
                    pt
                } else {
                    pv
                };
                kv_phys_slot(p_tok, pagetbl_si)
            }};
        }
        let mut p = begin + warp_id;
        if p < end {
            // W4 L2 `evict_normal` + `D=2` (`p + 8`) double-buffered K8V4 lookahead +
            // hardware `cvt_e4m3x4_f32x4_hw` (`0`-ULP, matches `run()`).
            let l2_pol = attn_l2_policy_evict_normal();
            let phys0 = resolve_phys!(p);
            let mut kw = attn_ld_l2norm_u64(kc.add(phys0 * 512 + d0), l2_pol);
            let mut vp = attn_ld_l2norm_u32(vc.add(phys0 * 256 + lane * 4), l2_pol);
            let mut vs_r = attn_ld_l2norm_u8(vs.add(phys0 * 32 + vg), l2_pol);
            let mut ks_r = attn_ld_l2norm_u8(ks.add(phys0 * 4 + kg), l2_pol);

            while p < end {
                let p_next = p + 8;
                let mut nkw = 0u64;
                let mut nvp = 0u32;
                let mut nvs = 0u32;
                let mut nks = 0u32;
                if p_next < end {
                    let physn = resolve_phys!(p_next);
                    nkw = attn_ld_l2norm_u64(kc.add(physn * 512 + d0), l2_pol);
                    nvp = attn_ld_l2norm_u32(vc.add(physn * 256 + lane * 4), l2_pol);
                    nvs = attn_ld_l2norm_u8(vs.add(physn * 32 + vg), l2_pol);
                    nks = attn_ld_l2norm_u8(ks.add(physn * 4 + kg), l2_pol);
                }

                let (k0, k1, k2, k3) = cvt_e4m3x4_f32x4_hw(kw as u32);
                let (k4, k5, k6, k7) = cvt_e4m3x4_f32x4_hw((kw >> 32) as u32);
                let kf = e8m0_to_f32(ks_r as u8);

                let mut dot0 = ((q0_0 * k0 + q0_1 * k1)
                    + (q0_2 * k2 + q0_3 * k3)
                    + ((q0_4 * k4 + q0_5 * k5) + (q0_6 * k6 + q0_7 * k7)))
                    * kf;
                let mut dot1 = ((q1_0 * k0 + q1_1 * k1)
                    + (q1_2 * k2 + q1_3 * k3)
                    + ((q1_4 * k4 + q1_5 * k5) + (q1_6 * k6 + q1_7 * k7)))
                    * kf;
                let mut off = 16u32;
                while off > 0 {
                    dot0 += warp::shuffle_xor_f32(dot0, off);
                    dot1 += warp::shuffle_xor_f32(dot1, off);
                    off >>= 1;
                }
                let sc0 = dot0 * 0.0625f32;
                let mn0 = if sc0 > m0 { sc0 } else { m0 };
                let c0 = (m0 - mn0).exp();
                let w0 = (sc0 - mn0).exp();
                m0 = mn0;
                l0 = l0 * c0 + w0;

                let sc1 = dot1 * 0.0625f32;
                let mn1 = if sc1 > m1 { sc1 } else { m1 };
                let c1 = (m1 - mn1).exp();
                let w1 = (sc1 - mn1).exp();
                m1 = mn1;
                l1 = l1 * c1 + w1;

                let vsc = cvt_e4m3_f32_hw(vs_r as u8);
                let wv0 = w0 * vsc;
                let wv1 = w1 * vsc;

                let (v0, v1) = cvt_e2m1x2_f32_s01(vp);
                a0_0 = a0_0 * c0 + wv0 * v0;
                a0_1 = a0_1 * c0 + wv0 * v1;
                a1_0 = a1_0 * c1 + wv1 * v0;
                a1_1 = a1_1 * c1 + wv1 * v1;

                let (v2, v3) = cvt_e2m1x2_f32_s01(vp >> 8);
                a0_2 = a0_2 * c0 + wv0 * v2;
                a0_3 = a0_3 * c0 + wv0 * v3;
                a1_2 = a1_2 * c1 + wv1 * v2;
                a1_3 = a1_3 * c1 + wv1 * v3;

                let (v4, v5) = cvt_e2m1x2_f32_s01(vp >> 16);
                a0_4 = a0_4 * c0 + wv0 * v4;
                a0_5 = a0_5 * c0 + wv0 * v5;
                a1_4 = a1_4 * c1 + wv1 * v4;
                a1_5 = a1_5 * c1 + wv1 * v5;

                let (v6, v7) = cvt_e2m1x2_f32_s01(vp >> 24);
                a0_6 = a0_6 * c0 + wv0 * v6;
                a0_7 = a0_7 * c0 + wv0 * v7;
                a1_6 = a1_6 * c1 + wv1 * v6;
                a1_7 = a1_7 * c1 + wv1 * v7;

                kw = nkw;
                vp = nvp;
                vs_r = nvs;
                ks_r = nks;
                p = p_next;
            }
        }
    }

    ptx_asm!(
        "",
        inout("+l") dt_s,
        inout("+l") sh_s,
        inout("+r") tid_s,
        inout("+r") c_glob_s,
        inout("+r") kvh_s,
        inout("+r") g_s,
        clobber("memory"),
    );
    let tid_e = tid_s as usize;
    let warp_e = tid_e >> 5;
    let lane_e = tid_e & 31;
    let dt = dt_s as *const u64;
    let red = sh_s as *mut f32;
    let part = mg_ptr(dt, MG_D_ATTN_PART) as *mut f32;
    let partm = mg_ptr(dt, MG_D_ATTN_PARTM) as *mut f32;
    let partl = mg_ptr(dt, MG_D_ATTN_PARTL) as *mut f32;
    let h0 = (kvh_s as usize) * 12 + (g_s as usize) * 2;
    let idx0 = (c_glob_s as usize) * 24 + h0;
    part_merge_head_idx(
        red, part, partm, partl, idx0, tid_e, warp_e, lane_e, m0, l0, a0_0, a0_1, a0_2, a0_3, a0_4,
        a0_5, a0_6, a0_7,
    );
    part_merge_head_idx(
        red,
        part,
        partm,
        partl,
        idx0 + 1,
        tid_e,
        warp_e,
        lane_e,
        m1,
        l1,
        a1_0,
        a1_1,
        a1_2,
        a1_3,
        a1_4,
        a1_5,
        a1_6,
        a1_7,
    );
}

/// Multi-Agent Batched Decode (`fused_batch_decode`, `M = 1..=16`,
/// `MULTISESS_BATCH_ABI_CONTRACT.md` §1.1 & §2.2): dispatches heterogeneous per-row
/// split-K chunks over `B_TOTAL_ATTN_CHUNKS <= 1024`, selecting Stage 4A Full-GQA
/// `HB = 12` (`NG = 1`, `1.0x` KV reads, page-granular `1M` scan) when
/// `(B_MODE_FLAGS & 2) != 0` and fast L2-resident `HB = 2` (`NG = 6`) otherwise.
#[inline(always)]
pub unsafe fn run_batched(cx: &Ctx, l: u32, m_rows: u32) {
    if (l as usize + 1) % 4 != 0 || cx.is_barrier_walk() {
        return;
    }
    let dt = cx.dt as *const u64;
    if dt.is_null() {
        zero_triggered(cx);
        return;
    }
    let meta_ptr = cx.a64(super::fused::B_ROW_META_PTR) as *const super::fused::BatchRowMeta;
    let total_chunks = cx.a64(super::fused::B_TOTAL_ATTN_CHUNKS) as u32;
    let maxp = cx.a64(PP_MAXP) as usize;
    let cslot = cx.a64(PP_CSLOT) as usize;
    let qbase = cx.a64(PP_QROWS);
    let qstride = cx.a64(PP_QSTRIDE) as usize;
    let q_ok = (qbase != 0 && qstride >= 24 * 256) || mg_ptr(dt, MG_D_QSA_ATTN) != 0;
    if meta_ptr.is_null()
        || m_rows == 0
        || m_rows > super::fused::BATCH_MAX_ROWS
        || total_chunks == 0
        || total_chunks > 1024
        || maxp == 0
        || cslot == 0
        || !q_ok
        || mg_ptr(dt, super::qsa_kv::MG_D_KCODE as usize) == 0
        || mg_ptr(dt, super::qsa_kv::MG_D_KSCALE as usize) == 0
        || mg_ptr(dt, super::qsa_kv::MG_D_VCODE as usize) == 0
        || mg_ptr(dt, super::qsa_kv::MG_D_VSCALE as usize) == 0
        || mg_ptr(dt, MG_D_ATTN_PART) == 0
        || mg_ptr(dt, MG_D_ATTN_PARTM) == 0
        || mg_ptr(dt, MG_D_ATTN_PARTL) == 0
    {
        zero_triggered(cx);
        return;
    }

    let mut dt_u = cx.dt;
    let mut args_u = cx.args;
    let mut sh_u = cx.sh_f32(0) as u64;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut l_u = l;
    let mut m_rows_u = m_rows;
    let mut total_c_u = total_chunks;
    let mut hb12_u = if (cx.a64(super::fused::B_MODE_FLAGS) & 2) != 0 {
        1u32
    } else {
        0u32
    };
    let ap_flags_b = cx.a64(super::fused_st_qsa_prep::AP_IDX_FLAGS);
    let qi_b = ((l + 1) / 4 - 1) as usize;
    let idx_kn_tab_b = cx.ap::<u64>(super::fused_st_qsa_prep::AP_IDX_KN_TAB) as *const u64;
    let idx_qn_tab_b = cx.ap::<u64>(super::fused_st_qsa_prep::AP_IDX_QN_TAB) as *const u64;
    let has_idx_k_b = (ap_flags_b & 2) != 0
        && (maxp & 3) == 0
        && (cslot & 3) == 0
        && !idx_kn_tab_b.is_null()
        && *idx_kn_tab_b.add(qi_b) != 0
        && cx.a64(super::fused_st_qsa_prep::AP_IDX_KCACHE) != 0
        && cx.a64(super::fused_st_qsa_prep::AP_IDX_TAIL) != 0
        && cx.a64(super::fused_st_qsa_prep::AP_IDX_K_RAW) != 0;
    let mut sp_allow_u: u32 = if has_idx_k_b
        && (ap_flags_b & 1) != 0
        && !idx_qn_tab_b.is_null()
        && *idx_qn_tab_b.add(qi_b) != 0
        && cx.a64(super::fused_st_qsa_prep::AP_IDX_Q_RAW) != 0
        && cx.a64(super::fused_st_qsa_prep::AP_IDX_SCORES) != 0
        && cx.a64(super::fused_st_qsa_prep::AP_IDX_CAND_A) != 0
        && cx.a64(super::fused_st_qsa_prep::AP_IDX_CAND_B) != 0
        && cx.a64(super::fused_st_qsa_prep::AP_IDX_BLOCK_IDS) != 0
        && cx.a64(super::fused_st_qsa_prep::AP_IDX_COUNTS) != 0
        && cx.a64(super::fused_st_qsa_prep::AP_IDX_SUB_DONE) != 0
        && cx.a64(super::fused_st_qsa_prep::AP_IDX_SUB_GRP) != 0
    {
        1u32
    } else {
        0u32
    };
    let mut has_idx_k_u: u32 = if has_idx_k_b { 1u32 } else { 0u32 };
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+l") sh_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") m_rows_u,
        inout("+r") total_c_u,
        inout("+r") hb12_u,
        inout("+r") sp_allow_u,
        inout("+r") has_idx_k_u,
        clobber("memory"),
    );

    // Step B1: Incremental `Idx_K` commit for each live session group (`b.idx_k_raw` already
    // globally published by `qsa_prep::run_batched` + `bb!(7, l, BATCH_QSA_KV_OFF + 1)`).
    if has_idx_k_u != 0 {
        if bx_u < m_rows_u && tid_u < 32 {
            let meta_p =
                arg_u64(args_u, super::fused::B_ROW_META_PTR) as *const super::fused::BatchRowMeta;
            let r_start = bx_u as usize;
            let mr = *meta_p.add(r_start);
            let live = (mr.flags & super::fused::BATCH_ROW_LIVE) != 0;
            let is_start = if !live {
                false
            } else if r_start == 0 {
                true
            } else {
                let pm = *meta_p.add(r_start - 1);
                (pm.flags & super::fused::BATCH_ROW_LIVE) == 0
                    || pm.session_idx != mr.session_idx
                    || pm.pos + 1 != mr.pos
            };
            if is_start {
                let mut glen = 1usize;
                while r_start + glen < (m_rows_u as usize) {
                    let nm = *meta_p.add(r_start + glen);
                    if (nm.flags & super::fused::BATCH_ROW_LIVE) != 0
                        && nm.session_idx == mr.session_idx
                        && nm.pos == mr.pos + (glen as u32)
                    {
                        glen += 1;
                    } else {
                        break;
                    }
                }
                let qi = ((l_u + 1) / 4 - 1) as usize;
                let agents_pp = arg_u64(args_u, PP_AGENTS) as usize;
                let agents = if agents_pp > 0 {
                    agents_pp
                } else {
                    arg_u64(args_u, A_AGENTS) as usize
                };
                let maxp = arg_u64(args_u, PP_MAXP) as usize;
                let cslot = arg_u64(args_u, PP_CSLOT) as usize;
                let si = mr.session_idx as usize;
                let pagetbl_si = mr.kv_page_table_ptr as *const u32;
                let kn_tab = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_KN_TAB) as *const u64;
                let kn = *kn_tab.add(qi) as *const u16;
                let k_raw = (arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_K_RAW) as *const f32)
                    .add(r_start * 128);
                let kcache = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_KCACHE) as *mut u8;
                let tail_buf = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_TAIL) as *mut u16;
                let stage_buf =
                    arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_VERIFY_STAGE) as *mut u16;
                let is_multi_spec = arg_u64(args_u, super::fused::B_SPEC_CTRL_PTR) != 0;
                if !kn.is_null() && agents > 0 && si < agents {
                    let tail_sess = tail_buf.add((qi * agents + si) * 3 * 128);
                    let stage_sess = if stage_buf.is_null() {
                        core::ptr::null_mut()
                    } else {
                        stage_buf.add(
                            (qi * agents + si)
                                * super::fused_st_qsa_prep::IDX_VERIFY_STAGE_U16_PER_ENTRY,
                        )
                    };
                    super::fused_st_qsa_prep::idx_commit_k_rows_warp(
                        k_raw,
                        kn,
                        kcache,
                        tail_sess,
                        stage_sess,
                        pagetbl_si,
                        si * cslot,
                        qi,
                        maxp >> 2,
                        mr.pos as usize,
                        glen,
                        is_multi_spec && glen > 1,
                        tid_u as usize,
                    );
                }
            }
        }
        thread::sync_threads();
    }

    // Step B2: Sparse Top-512 selection for each sparse group anchor row (`pos + 1 > 2051`).
    if sp_allow_u != 0 {
        let meta_p =
            arg_u64(args_u, super::fused::B_ROW_META_PTR) as *const super::fused::BatchRowMeta;
        let mut any_sparse = false;
        let mut rc = 0u32;
        while rc < m_rows_u {
            let mr = *meta_p.add(rc as usize);
            if (mr.flags & super::fused::BATCH_ROW_LIVE) != 0
                && (mr.pos as usize + 1) >= SPARSE_DECODE_MIN_NPOS
            {
                any_sparse = true;
            }
            rc += 1;
        }
        if any_sparse {
            let qi_u = (l_u + 1) / 4 - 1;
            let maxp = arg_u64(args_u, PP_MAXP);
            let cslot = arg_u64(args_u, PP_CSLOT);
            let q_raw_base = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_Q_RAW);
            let bids_base = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_BLOCK_IDS);
            let cnts_base = arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_COUNTS);

            let mut ra = 0u32;
            while ra < m_rows_u {
                let mr = *meta_p.add(ra as usize);
                let live = (mr.flags & super::fused::BATCH_ROW_LIVE) != 0;
                let is_anchor = if !live {
                    false
                } else if ra == 0 {
                    true
                } else {
                    let pm = *meta_p.add((ra - 1) as usize);
                    (pm.flags & super::fused::BATCH_ROW_LIVE) == 0
                        || pm.session_idx != mr.session_idx
                        || pm.pos + 1 != mr.pos
                };
                if is_anchor && (mr.pos as usize + 1) >= SPARSE_DECODE_MIN_NPOS {
                    let n_blocks_r = mr.pos >> 2;
                    if n_blocks_r > IDX_TOP_K {
                        idx_score_anchor_376::<false>(
                            args_u,
                            sh_u,
                            bx_u,
                            tid_u,
                            qi_u,
                            mr.pos,
                            n_blocks_r,
                            q_raw_base + (ra as u64) * 512 * 4,
                            maxp,
                            mr.kv_page_table_ptr,
                            (mr.session_idx as u64) * cslot,
                        );
                        let sub_done =
                            arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_SUB_DONE) as *mut u64;
                        let sub_grp =
                            arg_u64(args_u, super::fused_st_qsa_prep::AP_IDX_SUB_GRP) as *mut u64;
                        let mut dummy_t = 0u64;
                        super::fused::sub_bar_sync(
                            bx_u as usize,
                            tid_u as usize,
                            sub_done,
                            sub_grp,
                            &mut dummy_t,
                        );
                    }
                    idx_select_top512_376::<false>(
                        args_u,
                        sh_u,
                        bx_u,
                        tid_u,
                        n_blocks_r,
                        bids_base + (ra as u64) * 512 * 4,
                        cnts_base + (ra as u64) * 4,
                    );
                }
                ra += 1;
            }
        }
    }

    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+l") sh_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") m_rows_u,
        inout("+r") total_c_u,
        inout("+r") hb12_u,
        inout("+r") sp_allow_u,
        clobber("memory"),
    );

    if hb12_u != 0 {
        let nv = total_c_u * 2;
        let mut vb = bx_u;
        while vb < nv {
            let c_glob = vb >> 1;
            let kvh = vb & 1;
            batched_hb12_chunk(
                dt_u, args_u, sh_u, tid_u, l_u, m_rows_u, c_glob, kvh, sp_allow_u,
            );
            vb += FUSED_CTAS as u32;
        }
    } else {
        let nv = total_c_u * 12;
        let mut vb = bx_u;
        while vb < nv {
            let g = vb % 6;
            let t = vb / 6;
            let kvh = t & 1;
            let c_glob = t >> 1;
            batched_hb2_chunk(
                dt_u, args_u, sh_u, tid_u, l_u, m_rows_u, c_glob, kvh, g, sp_allow_u,
            );
            vb += FUSED_CTAS as u32;
        }
    }
    ptx_asm!("", clobber("memory"));
}

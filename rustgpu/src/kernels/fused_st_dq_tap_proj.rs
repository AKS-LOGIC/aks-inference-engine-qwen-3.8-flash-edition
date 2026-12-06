// Stage `dq_tap_proj` — DFlash2 drafter id 64 = `D_BASE + 0`, slots [4096, 4160).
// Contract: ../fused.rs.
//
// Blackwell native MXFP8 (`m16n8k32`) `tap_proj` (`2560 x 12800` + `hidden_norm` RMSNorm):
//   - `run` (`fused_draft_ctx`):
//     * `batch_meta == 0 && n_tokens >= 16` (`W <= 2048`): 376-CTA Blackwell `64x64` tiled MXFP8
//       GEMM (`TK = 128`, `16,896 B` SMEM) + 376-CTA parallel RMSNorm (`<= 1` token/warp).
//     * `n_tokens in 1..=16` (single-session & ABI-1 multi-agent indirect tap rows):
//       376-CTA weight-once MXFP8 half-MMA (`5 x 2560`-col for `<= 8`, `10 x 1280`-col `lo8+hi8`
//       for `9..=16`) + winning-CTA RMSNorm.
//   - `run_with_tap_fallback` (`fused_draft` / `fused_compose` / `fused_spec_round` / `fused_mixed`):
//     inlines uncaptured-tap fallback behind generation-free `D_CTR_TAP_FALLBACK`, then dispatches
//     `tap_proj_tc_small_meta` (`n_tokens in 1..=16`, zero Wide-`W` 64x64 codegen bloat).
//   - Self-contained UE8M0/E4M3 helpers (zero `prompt_mma` deps). Native MXFP8 pair
//     `W94_DRAFT_MXFP8_TBL[0..2]` mandatory; traps via `super::refuse_trap()` if missing/misaligned.

use super::dflash2::{DFLASH2_FEATURE_DIM, DFLASH2_HIDDEN_SIZE};
use super::fused::{Ctx, ARENA_W_DQ_TAP_PROJ, ARG_STRIDE, D_BASE, FUSED_CTAS};
use cuda_device::{thread, warp};

/// Drafter stage id of this stage: 64 (`fused::D_BASE + 0`).
pub const SID: usize = D_BASE as usize;
/// Slot window base: 64*64 = 4096 (window [4096, 4160)).
const BASE: usize = SID * ARG_STRIDE;
/// Arena window owned by RMSNorm epilogue: `WARP_SUMS` f32[32] at words [32, 64).
pub const SH_BASE: usize = ARENA_W_DQ_TAP_PROJ.0;
pub const SH_F32: usize = SH_BASE + ARENA_W_DQ_TAP_PROJ.1;

const _: () = assert!(
    SID == 64 && SH_BASE == 32 && SH_F32 == 64 && SH_F32 <= super::fused::SH_F32,
    "id 64 arena window must match fused::ARENA_W_DQ_TAP_PROJ [32, 64)"
);

const D_W: usize = 16;
const COLS: usize = 5;
const A_TAPS: usize = BASE + 0;
const A_EPS: usize = BASE + 1;
const A_OUT: usize = BASE + 3;
const A_N_TOKENS: usize = BASE + 4;
/// bf16 [2560] `hidden_norm.weight` — band column 1 (`T::HiddenNorm`), row 0.
const A_NORM_W: usize = BASE + D_W + COLS;

const _: () = assert!(
    A_TAPS == BASE + 0
        && A_EPS == BASE + 1
        && A_OUT == BASE + 3
        && A_N_TOKENS == BASE + 4
        && A_NORM_W == BASE + 21
        && A_NORM_W < BASE + ARG_STRIDE
);

/// Window 94 headroom (`6016`): monotone 376-CTA arrival counter.
const TAP_PROJ_ARR_CTR: usize = 6016;
/// Window 93 slot `5968`: optional `*const DraftBatchRowMeta` (`0` = single-session).
const B_DRAFT_BATCH_META_PTR: usize = super::fused::B_DRAFT_BATCH_META_PTR;

/// Stage-7C offset inside `d_ctr_base` (`dp + 7_405_568`) for uncaptured-tap fallback sync.
const D_CTR_TAP_FALLBACK_OFF: u64 = 128;
/// Window 94 fallback word when `d_ctr_base == 0`.
const TAP_FALLBACK_W94_WORD: usize = 6068;

/// Peak Bank-0 SMEM words of MXFP8 TC `tap_proj` (`23,168 B <= 24,576 B`).
const TAP_TC_SH_F32: usize = 5792;

const _: () = assert!(
    TAP_PROJ_ARR_CTR >= 6016
        && TAP_PROJ_ARR_CTR < 6080
        && TAP_FALLBACK_W94_WORD >= 6068
        && TAP_FALLBACK_W94_WORD < 6080
        && B_DRAFT_BATCH_META_PTR == 5968
        && TAP_TC_SH_F32 <= super::fused::SH_F32
        && TAP_TC_SH_F32 <= super::fused::ARENA_WIRED_MAX
        && FUSED_CTAS == 376
        && DFLASH2_FEATURE_DIM == 12800
        && DFLASH2_HIDDEN_SIZE == 2560
        && DFLASH2_HIDDEN_SIZE % 64 == 0
);

/// Compute UE8M0 biased exponent for a 32-element FP32 group targeting E4M3 (`max = 448.0`).
#[inline(always)]
fn tap_ue8m0_for_e4m3(amax: f32) -> u8 {
    if amax <= 0.0 {
        return 127;
    }
    let d = amax * (1.0f32 / 448.0f32);
    if d <= f32::from_bits(1u32 << 23) {
        return 1;
    }
    let exp = d.to_bits().wrapping_add(0x7F_FFFF) >> 23;
    if exp < 1 {
        1
    } else if exp > 254 {
        254
    } else {
        exp as u8
    }
}

/// Exact inverse of UE8M0 scale byte `sb`: `2^(-(sb - 127))`.
#[inline(always)]
fn tap_ue8m0_inv(sb: u8) -> f32 {
    if sb == 254 {
        f32::from_bits(1u32 << 22)
    } else {
        f32::from_bits((254u32 - sb as u32) << 23)
    }
}

/// Pack two FP32 values into two E4M3 bytes (`lo` in low byte, `hi` in high byte).
#[inline(always)]
unsafe fn tap_cvt_e4m3x2(lo: f32, hi: f32) -> u16 {
    let out: u16;
    cuda_device::ptx_asm!(
        "cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;",
        out("=h") out,
        in("f") lo,
        in("f") hi,
    );
    out
}

/// Coherent 16 B L1-pinned activation load (`NO .nc`: safe on mutable `d_taps`).
#[inline(always)]
unsafe fn ld_l1_el_v4_f32(p: *const f32) -> (f32, f32, f32, f32) {
    let (a, b, c, d): (f32, f32, f32, f32);
    cuda_device::ptx_asm!(
        "ld.global.L1::evict_last.v4.f32 {%0,%1,%2,%3}, [%4];",
        out("=f") a,
        out("=f") b,
        out("=f") c,
        out("=f") d,
        in("l") p,
    );
    (a, b, c, d)
}

#[inline(always)]
unsafe fn tap_cp_async16_s(saddr: u32, src: *const u8) {
    cuda_device::ptx_asm!(
        "cp.async.cg.shared.global [%0], [%1], 16;",
        in("r") saddr,
        in("l") src as u64,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn dq_read_f32x2(p: *const f32, i: usize) -> (f32, f32) {
    let bits = *(p.add(i) as *const u64);
    (
        f32::from_bits(bits as u32),
        f32::from_bits((bits >> 32) as u32),
    )
}

#[inline(always)]
unsafe fn dq_write_f32x2(p: *mut f32, i: usize, a: f32, b: f32) {
    let bits = (a.to_bits() as u64) | ((b.to_bits() as u64) << 32);
    *(p.add(i) as *mut u64) = bits;
}

/// Resolve source tap row index in `A_TAPS`:
/// - `meta_ptr == 0`: contiguous `tok`
/// - `meta_ptr != 0`: `DraftBatchRowMeta[tok].flags` (`0..16` source row in `d_batch_taps`)
#[inline(always)]
unsafe fn tap_src_row(meta_ptr: u64, tok: u32) -> usize {
    if meta_ptr != 0 {
        let m = (meta_ptr as *const super::fused::DraftBatchRowMeta).add(tok as usize);
        (*m).flags as usize
    } else {
        tok as usize
    }
}

/// Bit-exact 8x32 virtual-warp RMSNorm of one token row `tok` in `out_n`.
#[inline(always)]
unsafe fn tap_rmsnorm_token_warp(
    out_n: *mut f32,
    norm_w_n: *const u8,
    tok: usize,
    eps_n: f32,
    lane_p: usize,
) {
    let out_base = out_n.add(tok * DFLASH2_HIDDEN_SIZE);
    let (mut sq0, mut sq1, mut sq2, mut sq3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut sq4, mut sq5, mut sq6, mut sq7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut base = lane_p;
    while base < DFLASH2_HIDDEN_SIZE {
        let v0 = *out_base.add(base);
        let v1 = *out_base.add(base + 32);
        let v2 = *out_base.add(base + 64);
        let v3 = *out_base.add(base + 96);
        sq0 += v0 * v0;
        sq1 += v1 * v1;
        sq2 += v2 * v2;
        sq3 += v3 * v3;
        let v4 = *out_base.add(base + 128);
        let v5 = *out_base.add(base + 160);
        let v6 = *out_base.add(base + 192);
        let v7 = *out_base.add(base + 224);
        sq4 += v4 * v4;
        sq5 += v5 * v5;
        sq6 += v6 * v6;
        sq7 += v7 * v7;
        base += 256;
    }
    let mut off = 16u32;
    while off > 0 {
        sq0 += warp::shuffle_xor_f32(sq0, off);
        sq1 += warp::shuffle_xor_f32(sq1, off);
        sq2 += warp::shuffle_xor_f32(sq2, off);
        sq3 += warp::shuffle_xor_f32(sq3, off);
        sq4 += warp::shuffle_xor_f32(sq4, off);
        sq5 += warp::shuffle_xor_f32(sq5, off);
        sq6 += warp::shuffle_xor_f32(sq6, off);
        sq7 += warp::shuffle_xor_f32(sq7, off);
        off /= 2;
    }
    let inv0 = if lane_p == 0 {
        let t0 = sq0 + sq4;
        let t1 = sq1 + sq5;
        let t2 = sq2 + sq6;
        let t3 = sq3 + sq7;
        let tot = (t0 + t2) + (t1 + t3);
        let mean = tot / (DFLASH2_HIDDEN_SIZE as f32);
        1.0f32 / (mean + eps_n).sqrt()
    } else {
        0.0f32
    };
    let inv_rms = warp::shuffle_f32(inv0, 0);
    let mut j = lane_p * 2;
    while j < DFLASH2_HIDDEN_SIZE {
        let nbits = *(norm_w_n.add(j * 2) as *const u32);
        let nw0 = f32::from_bits((nbits & 0xFFFF) << 16);
        let nw1 = f32::from_bits(nbits & 0xFFFF_0000);
        let (unnorm0, unnorm1) = dq_read_f32x2(out_base, j);
        let r0 = unnorm0 * inv_rms * nw0;
        let r1 = unnorm1 * inv_rms * nw1;
        dq_write_f32x2(out_base, j, r0, r1);
        j += 64;
    }
}

/// Exact `+376` monotonic arrival on `TAP_PROJ_ARR_CTR` (`6016`) + bit-exact RMSNorm:
/// - `ALL_CTA_WIDE == false` (`n_toks <= 16`): 376th CTA winner runs RMSNorm.
/// - `ALL_CTA_WIDE == true` (`n_toks >= 16` Wide-`W` TC): all 376 CTAs sync on `(o/376 + 1)*376`
///   and normalize all `<= 2048` tokens in parallel (`<= 1` token/warp across 3,008 warps).
#[inline(always)]
unsafe fn tap_epilogue_sync_and_rmsnorm<const ALL_CTA_WIDE: bool>(
    args_u: u64,
    bx_u: u32,
    tid_u: u32,
) {
    thread::sync_threads();
    let mut post_args = args_u;
    let mut post_bx = bx_u;
    let mut post_tid = tid_u;
    cuda_device::ptx_asm!(
        "",
        inout("+l") post_args,
        inout("+r") post_bx,
        inout("+r") post_tid,
        clobber("memory"),
    );
    let post_cx = Ctx {
        bx: post_bx as usize,
        tid: post_tid as usize,
        dt: 0,
        wt: 1,
        args: post_args,
        aux: 0,
    };
    let ws = post_cx.sh_f32(SH_BASE);
    let tid_p = post_tid as usize;
    let warp_id_p = tid_p / 32;
    let lane_p = tid_p % 32;
    if ALL_CTA_WIDE {
        if tid_p == 0 {
            let ctr = (post_args as *mut u64).add(TAP_PROJ_ARR_CTR);
            let o: u64;
            cuda_device::ptx_asm!(
                "atom.release.gpu.global.add.u64 %0, [%1], 1;",
                out("=l") o,
                in("l") ctr,
                clobber("memory"),
            );
            let tgt = (o / (FUSED_CTAS as u64) + 1) * (FUSED_CTAS as u64);
            loop {
                let cur: u64;
                cuda_device::ptx_asm!(
                    "ld.relaxed.gpu.global.u64 %0, [%1];",
                    out("=l") cur,
                    in("l") ctr,
                );
                if cur >= tgt {
                    break;
                }
            }
        }
        thread::sync_threads();
        cuda_device::ptx_asm!("fence.acquire.gpu;", clobber("memory"));
        let out_n = super::arg_u64(post_args, A_OUT) as *mut f32;
        let norm_w_n = super::arg_u64(post_args, A_NORM_W) as *const u8;
        let n_toks_n = super::arg_u64(post_args, A_N_TOKENS) as usize;
        let eps_n = f32::from_bits(super::arg_u64(post_args, A_EPS) as u32);
        let mut tok = (post_bx as usize) * 8 + warp_id_p;
        while tok < n_toks_n {
            tap_rmsnorm_token_warp(out_n, norm_w_n, tok, eps_n, lane_p);
            tok += FUSED_CTAS * 8;
        }
    } else {
        if tid_p == 0 {
            let ctr = (post_args as *mut u64).add(TAP_PROJ_ARR_CTR);
            let o: u64;
            cuda_device::ptx_asm!(
                "atom.release.gpu.global.add.u64 %0, [%1], 1;",
                out("=l") o,
                in("l") ctr,
                clobber("memory"),
            );
            *(ws as *mut u32).add(8) = if (o % FUSED_CTAS as u64) == (FUSED_CTAS as u64 - 1) {
                1
            } else {
                0
            };
        }
        thread::sync_threads();
        if *(ws as *const u32).add(8) != 0 {
            cuda_device::ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            let out_n = super::arg_u64(post_args, A_OUT) as *mut f32;
            let norm_w_n = super::arg_u64(post_args, A_NORM_W) as *const u8;
            let n_toks_n = super::arg_u64(post_args, A_N_TOKENS) as usize;
            let eps_n = f32::from_bits(super::arg_u64(post_args, A_EPS) as u32);
            if n_toks_n == 1 {
                let out_base = out_n;
                let mut sq_sum = 0.0f32;
                let mut i = tid_p;
                while i < DFLASH2_HIDDEN_SIZE {
                    let v = *out_base.add(i);
                    sq_sum += v * v;
                    i += 256;
                }
                let mut off = 16u32;
                while off > 0 {
                    sq_sum += warp::shuffle_xor_f32(sq_sum, off);
                    off /= 2;
                }
                if lane_p == 0 {
                    *ws.add(warp_id_p) = sq_sum;
                }
                thread::sync_threads();
                if warp_id_p == 0 {
                    let mut tot = if lane_p < 8 { *ws.add(lane_p) } else { 0.0f32 };
                    let mut off = 4u32;
                    while off > 0 {
                        tot += warp::shuffle_xor_f32(tot, off);
                        off /= 2;
                    }
                    if lane_p == 0 {
                        let mean = tot / (DFLASH2_HIDDEN_SIZE as f32);
                        *ws.add(0) = 1.0f32 / (mean + eps_n).sqrt();
                    }
                }
                thread::sync_threads();
                let inv_rms = *ws.add(0);
                let mut j = tid_p * 2;
                while j < DFLASH2_HIDDEN_SIZE {
                    let nbits = *(norm_w_n.add(j * 2) as *const u32);
                    let nw0 = f32::from_bits((nbits & 0xFFFF) << 16);
                    let nw1 = f32::from_bits(nbits & 0xFFFF_0000);
                    let (unnorm0, unnorm1) = dq_read_f32x2(out_base, j);
                    let r0 = unnorm0 * inv_rms * nw0;
                    let r1 = unnorm1 * inv_rms * nw1;
                    dq_write_f32x2(out_base, j, r0, r1);
                    j += 512;
                }
            } else {
                let mut tok = warp_id_p;
                while tok < n_toks_n {
                    tap_rmsnorm_token_warp(out_n, norm_w_n, tok, eps_n, lane_p);
                    tok += 8;
                }
            }
        }
    }
}

/// Pre-quantize FP32 tap rows `[tok_off .. tok_off + cur_b]` (`cur_b <= 8`) into `m16n8k32`
/// B-fragment SMEM, resolving each row through `DraftBatchRowMeta[tok].flags` when `meta_ptr != 0`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn tap_tc_stage_x_e4m3_groups_meta<const N_GROUPS: u32>(
    taps_base: *const f32,
    meta_ptr: u64,
    tok_off: u32,
    k_start: u32,
    cur_b: u32,
    sh_x_s: u32,
    sh_xs_s: u32,
    tid: u32,
) {
    let wy = tid >> 5;
    let lane = tid & 31;
    let q = lane & 3;
    macro_rules! quant_one {
        ($g:expr, $tok:expr, $lane_dst:expr) => {{
            let active = ($g) < N_GROUPS && ($tok) < cur_b;
            let (x0, x1, x2, x3, x4, x5, x6, x7) = if active {
                let src_r = tap_src_row(meta_ptr, tok_off + ($tok));
                let xp = taps_base
                    .add(src_r * DFLASH2_FEATURE_DIM + (k_start + (($g) << 5) + (q << 2)) as usize);
                let (a0, a1, a2, a3) = ld_l1_el_v4_f32(xp);
                let (a4, a5, a6, a7) = ld_l1_el_v4_f32(xp.add(16));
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
                let sb = tap_ue8m0_for_e4m3(amax);
                let qsc = tap_ue8m0_inv(sb);
                let b0 = (tap_cvt_e4m3x2(
                    super::scale_finite(x0, qsc),
                    super::scale_finite(x1, qsc),
                ) as u32)
                    | ((tap_cvt_e4m3x2(
                        super::scale_finite(x2, qsc),
                        super::scale_finite(x3, qsc),
                    ) as u32)
                        << 16);
                let b1 = (tap_cvt_e4m3x2(
                    super::scale_finite(x4, qsc),
                    super::scale_finite(x5, qsc),
                ) as u32)
                    | ((tap_cvt_e4m3x2(
                        super::scale_finite(x6, qsc),
                        super::scale_finite(x7, qsc),
                    ) as u32)
                        << 16);
                let g_off = sh_x_s + (($g) << 8) + (($lane_dst) << 2);
                super::tc_sts_u32_s(g_off, b0);
                super::tc_sts_u32_s(g_off + 128, b1);
                if q == 0 {
                    super::tc_sts_u8_s(sh_xs_s + ($tok) * N_GROUPS + ($g), sb);
                }
            }
        }};
    }
    if cur_b <= 4 {
        let half = lane >> 4;
        let tok = (lane >> 2) & 3;
        let lane_dst = (tok << 2) | q;
        let mut g_base = wy << 1;
        while g_base < N_GROUPS {
            cuda_device::ptx_asm!("", inout("+r") g_base);
            let g = g_base + half;
            quant_one!(g, tok, lane_dst);
            g_base += 16;
        }
    } else {
        let tok = lane >> 2;
        let mut g = wy;
        while g < N_GROUPS {
            cuda_device::ptx_asm!("", inout("+r") g);
            quant_one!(g, tok, lane);
            g += 8;
        }
    }
}

/// All-376-CTA (`6..7` rows/CTA) Blackwell native MXFP8 `tap_proj` for `n_toks in 1..=16`
/// supporting BOTH single-session (`meta_ptr == 0`) AND ABI-1 multi-agent (`meta_ptr != 0`).
/// Streams `fc_mx` (`32.8 MB`) ONCE across all `1..=16` rows (`5 x 2560`-col with deep L2
/// lookahead for `<= 8`, weight-once `10 x 1280`-col `lo8 + hi8` for `9..=16`).
#[inline(always)]
unsafe fn tap_proj_tc_small_meta(
    args: u64,
    bx: u32,
    tid: u32,
    n_toks: u32,
    meta_ptr: u64,
) {
    let mut c_args = args;
    let mut c_bx = bx;
    let mut c_tid = tid;
    let mut c_nt = n_toks;
    let mut c_meta = meta_ptr;
    cuda_device::ptx_asm!(
        "",
        inout("+l") c_args,
        inout("+r") c_bx,
        inout("+r") c_tid,
        inout("+r") c_nt,
        inout("+l") c_meta,
        clobber("memory"),
    );
    let r_start = (c_bx * (DFLASH2_HIDDEN_SIZE as u32)) / (FUSED_CTAS as u32);
    let r_end = ((c_bx + 1) * (DFLASH2_HIDDEN_SIZE as u32)) / (FUSED_CTAS as u32);
    let n_rows = r_end - r_start; // 6 or 7
    let cx_sh = Ctx {
        bx: c_bx as usize,
        tid: c_tid as usize,
        dt: 0,
        wt: 1,
        args: c_args,
        aux: 0,
    };
    let sh_ptr = cx_sh.sh_f32(0);
    let sh_s = cuda_device::shared::cvta_generic_to_shared_u32(sh_ptr as *const u8);
    let warp_id = c_tid >> 5;
    let lane = c_tid & 31;
    let taps_p = super::arg_u64(c_args, A_TAPS) as *const f32;
    let (fcw_mx, fcs_mx) = super::fused_draft::draft_mxfp8_pair(c_args, 0);
    let sh_red = sh_ptr.add(5280);

    let fc_mx = fcw_mx as *const u8;
    let fc_sc = fcs_mx as *const u8;
    let rr = lane >> 2;
    let q = lane & 3;
    let row_live = rr < n_rows;
    let (sfa_lo, src_lane_hi) = super::tc_sfa_lane_info(lane);
    let sc_live = sfa_lo < n_rows;
    let r_w = if row_live { r_start + rr } else { r_start };
    let r_s = if sc_live { r_start + sfa_lo } else { r_start };
    let w_row_base = fc_mx.add((r_w as usize) * DFLASH2_FEATURE_DIM + ((q as usize) << 5));
    let sc_row_base = fc_sc.add((r_s as usize) * (DFLASH2_FEATURE_DIM / 32));

    let (mut d0, mut d1) = (0.0f32, 0.0f32);
    let (mut d0_hi, mut d1_hi) = (0.0f32, 0.0f32);
    if c_nt <= 8 {
        let sh_xs_s = sh_s + 20480;
        let tok_live = rr < c_nt;
        let lane_x_off = sh_s + (lane << 2);
        let tok_xs_off = sh_xs_s + rr * 80;

        // Zero-GPR initial L2 pre-warm of chunk-0 weights + all 400 B UE8M0 scales.
        {
            if row_live && q == 0 {
                let kn0 = ((warp_id * 20) >> 3) as usize;
                cuda_device::ptx_asm!(
                    "prefetch.global.L2 [%0];\n\tprefetch.global.L2 [%1];",
                    in("l") w_row_base.add(kn0 << 7),
                    in("l") w_row_base.add((kn0 + 1) << 7),
                );
            }
            if sc_live && warp_id == 0 {
                let sc_off0 = ((q as usize) >> 1) << 8;
                cuda_device::ptx_asm!(
                    "prefetch.global.L2 [%0];\n\tprefetch.global.L2 [%1];",
                    in("l") sc_row_base.add(sc_off0),
                    in("l") sc_row_base.add(sc_off0 + 128),
                );
            }
        }

        let mut ch = 0u32;
        while ch < 5 {
            let cy_c: u32;
            cuda_device::ptx_asm!("mov.u32 %0, %%ctaid.y;", out("=r") cy_c);
            ch = ch.wrapping_add(cy_c);
            let k_base = ch * 2560;
            tap_tc_stage_x_e4m3_groups_meta::<80>(
                taps_p, c_meta, 0, k_base, c_nt, sh_s, sh_xs_s, c_tid,
            );
            let w_eff = warp_id ^ (ch & 1);
            let k_lo = (w_eff * 20) >> 3;
            let k_hi = ((w_eff + 1) * 20) >> 3;
            let w_ch = w_row_base.add(k_base as usize);
            let sc_ch = sc_row_base.add((ch as usize) * 80);
            let mut cw0 = if row_live {
                super::w_ldg_v4_u64_l2ef(w_ch.add((k_lo as usize) << 7) as *const u32)
            } else {
                (0u64, 0u64, 0u64, 0u64)
            };
            let mut csc = if sc_live {
                super::tc_ld_nc_u32(sc_ch.add((k_lo as usize) << 2) as *const u32)
            } else {
                0x7F7F_7F7F
            };
            let k1 = k_lo + 1;
            let mut nw0 = if row_live {
                super::w_ldg_v4_u64_l2ef(w_ch.add((k1 as usize) << 7) as *const u32)
            } else {
                (0u64, 0u64, 0u64, 0u64)
            };
            let mut nsc = if sc_live {
                super::tc_ld_nc_u32(sc_ch.add((k1 as usize) << 2) as *const u32)
            } else {
                0x7F7F_7F7F
            };
            if row_live && q == 0 && k_lo + 2 < k_hi {
                cuda_device::ptx_asm!(
                    "prefetch.global.L2 [%0];",
                    in("l") w_ch.add(((k_lo + 2) as usize) << 7),
                );
            }
            cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            let mut c128 = k_lo;
            while c128 < k_hi {
                cuda_device::ptx_asm!("", inout("+r") c128);
                let g0 = c128 << 2;
                let sfb4 = if tok_live {
                    super::tc_lds_u32_s(tok_xs_off + g0)
                } else {
                    0x7F7F_7F7F
                };
                (d0, d1) = super::fused_draft::draft_mxfp8_half8_k128_step(
                    d0, d1, cw0, csc, src_lane_hi, lane_x_off + (g0 << 8), sfb4, tok_live, q,
                );
                cw0 = nw0;
                csc = nsc;
                let nc = c128 + 2;
                if nc < k_hi {
                    if row_live {
                        nw0 = super::w_ldg_v4_u64_l2ef(w_ch.add((nc as usize) << 7) as *const u32);
                    }
                    if sc_live {
                        nsc = super::tc_ld_nc_u32(sc_ch.add((nc as usize) << 2) as *const u32);
                    }
                }
                c128 += 1;
            }
            // Deepen K-chunk lookahead after QMMA (`cw0..nsc` dead -> `+0` GPRs across QMMA).
            if ch < 4 {
                if row_live {
                    if q < 3 {
                        let w_next = warp_id ^ ((ch + 1) & 1);
                        let kn = ((w_next * 20) >> 3) as usize;
                        let kn_hi = (((w_next + 1) * 20) >> 3) as usize;
                        if kn + (q as usize) < kn_hi {
                            cuda_device::ptx_asm!(
                                "prefetch.global.L2 [%0];",
                                in("l") w_ch.add(2560 + ((kn + (q as usize)) << 7)),
                            );
                        }
                    } else if ch < 3 {
                        let w_next2 = warp_id ^ ((ch + 2) & 1);
                        let kn2 = ((w_next2 * 20) >> 3) as usize;
                        cuda_device::ptx_asm!(
                            "prefetch.global.L2 [%0];",
                            in("l") w_ch.add(5120 + (kn2 << 7)),
                        );
                    }
                }
                if sc_live && warp_id == 0 && q == 0 {
                    cuda_device::ptx_asm!(
                        "prefetch.global.L2 [%0];\n\tprefetch.global.L2 [%1];",
                        in("l") sc_ch.add(80),
                        in("l") sc_ch.add(80 + 64),
                    );
                }
            }
            ch += 1;
            if ch < 5 {
                cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            }
        }
    } else {
        // Weight-once `lo8 + hi8` for `9..=16` rows: streams `fc_mx` (`32.8 MB`) ONCE.
        let sh_x_lo = sh_s;
        let sh_x_hi = sh_s + 10240;
        let sh_xs_lo = sh_s + 20480;
        let sh_xs_hi = sh_s + 20800;
        let n_hi = c_nt - 8;
        let tok_hi_live = rr < n_hi;
        let lane_x_lo = sh_x_lo + (lane << 2);
        let lane_x_hi = sh_x_hi + (lane << 2);
        let tok_xs_lo = sh_xs_lo + rr * 40;
        let tok_xs_hi = sh_xs_hi + rr * 40;
        let mut ch = 0u32;
        while ch < 10 {
            let cy_c: u32;
            cuda_device::ptx_asm!("mov.u32 %0, %%ctaid.y;", out("=r") cy_c);
            ch = ch.wrapping_add(cy_c);
            let k_base = ch * 1280;
            tap_tc_stage_x_e4m3_groups_meta::<40>(
                taps_p, c_meta, 0, k_base, 8, sh_x_lo, sh_xs_lo, c_tid,
            );
            tap_tc_stage_x_e4m3_groups_meta::<40>(
                taps_p, c_meta, 8, k_base, n_hi, sh_x_hi, sh_xs_hi, c_tid,
            );
            let w_eff = warp_id ^ (ch & 1);
            let k_lo = (w_eff * 10) >> 3;
            let k_hi = ((w_eff + 1) * 10) >> 3;
            let w_ch = w_row_base.add(k_base as usize);
            let sc_ch = sc_row_base.add((ch as usize) * 40);
            let mut cw0 = if row_live {
                super::w_ldg_v4_u64_l2ef(w_ch.add((k_lo as usize) << 7) as *const u32)
            } else {
                (0u64, 0u64, 0u64, 0u64)
            };
            let mut csc = if sc_live {
                super::tc_ld_nc_u32(sc_ch.add((k_lo as usize) << 2) as *const u32)
            } else {
                0x7F7F_7F7F
            };
            let k1 = k_lo + 1;
            let nw0 = if row_live && k1 < k_hi {
                super::w_ldg_v4_u64_l2ef(w_ch.add((k1 as usize) << 7) as *const u32)
            } else {
                (0u64, 0u64, 0u64, 0u64)
            };
            let nsc = if sc_live && k1 < k_hi {
                super::tc_ld_nc_u32(sc_ch.add((k1 as usize) << 2) as *const u32)
            } else {
                0x7F7F_7F7F
            };
            cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            let mut c128 = k_lo;
            while c128 < k_hi {
                cuda_device::ptx_asm!("", inout("+r") c128);
                let g0 = c128 << 2;
                let sfb4_lo = super::tc_lds_u32_s(tok_xs_lo + g0);
                (d0, d1) = super::fused_draft::draft_mxfp8_half8_k128_step(
                    d0, d1, cw0, csc, src_lane_hi, lane_x_lo + (g0 << 8), sfb4_lo, true, q,
                );
                let sfb4_hi = if tok_hi_live {
                    super::tc_lds_u32_s(tok_xs_hi + g0)
                } else {
                    0x7F7F_7F7F
                };
                (d0_hi, d1_hi) = super::fused_draft::draft_mxfp8_half8_k128_step(
                    d0_hi,
                    d1_hi,
                    cw0,
                    csc,
                    src_lane_hi,
                    lane_x_hi + (g0 << 8),
                    sfb4_hi,
                    tok_hi_live,
                    q,
                );
                cw0 = nw0;
                csc = nsc;
                c128 += 1;
            }
            if ch < 9 && row_live && q < 2 {
                let w_next = warp_id ^ ((ch + 1) & 1);
                let kn = ((w_next * 10) >> 3) as usize;
                let kn_hi = (((w_next + 1) * 10) >> 3) as usize;
                if kn + (q as usize) < kn_hi {
                    cuda_device::ptx_asm!(
                        "prefetch.global.L2 [%0];",
                        in("l") w_ch.add(1280 + ((kn + (q as usize)) << 7)),
                    );
                }
            }
            ch += 1;
            if ch < 10 {
                cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            }
        }
    }

    // Reduce & write lo8 (`0..min(c_nt, 8)`), and hi8 (`8..c_nt`) when `c_nt > 8`.
    let group_id = (lane >> 2) as usize;
    let col0 = ((lane & 3) as usize) << 1;
    let w_off = (warp_id as usize) * 64;
    let n_lo = c_nt.min(8);
    if group_id < (n_rows as usize) && (col0 as u32) < n_lo {
        *sh_red.add(w_off + group_id * 8 + col0) = d0;
        if (col0 as u32) + 1 < n_lo {
            *sh_red.add(w_off + group_id * 8 + col0 + 1) = d1;
        }
    }
    cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    if c_tid < (n_lo << 3) {
        let r_loc = c_tid & 7;
        let tok = c_tid >> 3;
        if r_loc < n_rows {
            let off = (r_loc as usize) * 8 + (tok as usize);
            let mut sum = 0.0f32;
            let mut ww = 0usize;
            while ww < 8 {
                sum += *sh_red.add(ww * 64 + off);
                ww += 1;
            }
            let out_p = super::arg_u64(c_args, A_OUT) as *mut f32;
            *out_p.add((tok as usize) * DFLASH2_HIDDEN_SIZE + (r_start + r_loc) as usize) = sum;
        }
    }
    if c_nt > 8 {
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        let n_hi = c_nt - 8;
        if group_id < (n_rows as usize) && (col0 as u32) < n_hi {
            *sh_red.add(w_off + group_id * 8 + col0) = d0_hi;
            if (col0 as u32) + 1 < n_hi {
                *sh_red.add(w_off + group_id * 8 + col0 + 1) = d1_hi;
            }
        }
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        if c_tid < (n_hi << 3) {
            let r_loc = c_tid & 7;
            let tok = c_tid >> 3;
            if r_loc < n_rows {
                let off = (r_loc as usize) * 8 + (tok as usize);
                let mut sum = 0.0f32;
                let mut ww = 0usize;
                while ww < 8 {
                    sum += *sh_red.add(ww * 64 + off);
                    ww += 1;
                }
                let out_p = super::arg_u64(c_args, A_OUT) as *mut f32;
                *out_p.add(
                    ((8 + tok) as usize) * DFLASH2_HIDDEN_SIZE + (r_start + r_loc) as usize,
                ) = sum;
            }
        }
    }

    tap_epilogue_sync_and_rmsnorm::<false>(c_args, c_bx, c_tid);
}

/// Wide-`W` (`n_toks in 16..=2048`, `batch_meta == 0`) Blackwell native MXFP8 `64x64` tiled GEMM
/// (`m16n8k32`, `TK = 128`, `16,896 B` SMEM) + 376-CTA parallel RMSNorm.
#[inline(always)]
unsafe fn tap_proj_wide_tc_64x64(args: u64, bx: u32, tid: u32, n_toks: u32) {
    let mut c_args = args;
    let mut c_bx = bx;
    let mut c_tid = tid;
    let mut c_nt = n_toks;
    cuda_device::ptx_asm!(
        "",
        inout("+l") c_args,
        inout("+r") c_bx,
        inout("+r") c_tid,
        inout("+r") c_nt,
        clobber("memory"),
    );
    let cx_sh = Ctx {
        bx: c_bx as usize,
        tid: c_tid as usize,
        dt: 0,
        wt: 1,
        args: c_args,
        aux: 0,
    };
    let sh_ptr = cx_sh.sh_f32(0);
    let sh_s = cuda_device::shared::cvta_generic_to_shared_u32(sh_ptr as *const u8);
    let n_mt: u32 = (DFLASH2_HIDDEN_SIZE / 64) as u32; // 40
    let n_nt: u32 = (c_nt + 63) >> 6;
    let nv: u32 = n_mt * n_nt;
    let (fcw_mx, fcs_mx) = super::fused_draft::draft_mxfp8_pair(c_args, 0);

    let mut vb = c_bx;
    while vb < nv {
        let m0 = (vb % n_mt) * 64;
        let n0 = (vb / n_mt) * 64;
        let n_rem = (c_nt - n0).min(64);
        let warp_id = c_tid >> 5;
        let lane = c_tid & 31;
        let warp_m = warp_id >> 1; // 0..4
        let warp_n = warp_id & 1; // 0..2

        let (mut c0_0, mut c0_1, mut c0_2, mut c0_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut c1_0, mut c1_1, mut c1_2, mut c1_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut c2_0, mut c2_1, mut c2_2, mut c2_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut c3_0, mut c3_1, mut c3_2, mut c3_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

        let a_mat = lane >> 3;
        let a_row = warp_m * 16 + (lane & 7) + ((a_mat & 1) << 3);
        let a_half = a_mat >> 1;
        let b_mat = (lane >> 3) & 1;
        let b_lane_r = lane & 7;

        let a_sh_s = sh_s;
        let b_sh_s = sh_s + 8192;
        let sfa_sh_s = sh_s + 16384;
        let sfb_sh_s = sh_s + 16640;
        let sfa_lo = ((lane & 1) << 3) | (lane >> 2);
        let sfa_hi = if sfa_lo + 4 < 16 { sfa_lo + 4 } else { sfa_lo };
        let b_sf_lane = lane >> 2;
        let mut k_base = 0u32;
        while k_base < DFLASH2_FEATURE_DIM as u32 {
            let cy_k: u32;
            cuda_device::ptx_asm!("mov.u32 %0, %%ctaid.y;", out("=r") cy_k);
            k_base = k_base.wrapping_add(cy_k);

            {
                let fc_mx = fcw_mx as *const u8;
                let fc_sc = fcs_mx as *const u8;
                let taps_p = super::arg_u64(c_args, A_TAPS) as *const f32;
                let mut vi = 0u32;
                while vi < 2 {
                    let vec = vi * 256 + c_tid;
                    let r = vec >> 3;
                    let v = vec & 7;
                    let swiz = v ^ (r & 7);
                    tap_cp_async16_s(
                        a_sh_s + r * 128 + swiz * 16,
                        fc_mx.add(
                            ((m0 + r) as usize) * DFLASH2_FEATURE_DIM + (k_base + v * 16) as usize,
                        ),
                    );
                    vi += 1;
                }
                cuda_device::ptx_asm!("cp.async.commit_group;", clobber("memory"));
                if c_tid < 64 {
                    let sc4 = super::tc_ld_nc_u32(
                        fc_sc.add(
                            ((m0 + c_tid) as usize) * (DFLASH2_FEATURE_DIM / 32)
                                + (k_base >> 5) as usize,
                        ) as *const u32,
                    );
                    super::tc_sts_u32_s(sfa_sh_s + c_tid * 4, sc4);
                }
                let q = lane & 3;
                let mut it = 0u32;
                while it < 4 {
                    let grp_idx = it * 64 + warp_id * 8 + (lane >> 2);
                    let tok = grp_idx >> 2;
                    let g = grp_idx & 3;
                    let active = tok < n_rem;
                    let (x0, x1, x2, x3, x4, x5, x6, x7) = if active {
                        let xp = taps_p.add(
                            ((n0 + tok) as usize) * DFLASH2_FEATURE_DIM
                                + (k_base + (g << 5) + (q << 2)) as usize,
                        );
                        let (a0, a1, a2, a3) = ld_l1_el_v4_f32(xp);
                        let (a4, a5, a6, a7) = ld_l1_el_v4_f32(xp.add(16));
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
                        let sb = tap_ue8m0_for_e4m3(amax);
                        let qsc = tap_ue8m0_inv(sb);
                        let p0 = (tap_cvt_e4m3x2(
                            super::scale_finite(x0, qsc),
                            super::scale_finite(x1, qsc),
                        ) as u32)
                            | ((tap_cvt_e4m3x2(
                                super::scale_finite(x2, qsc),
                                super::scale_finite(x3, qsc),
                            ) as u32)
                                << 16);
                        let p1 = (tap_cvt_e4m3x2(
                            super::scale_finite(x4, qsc),
                            super::scale_finite(x5, qsc),
                        ) as u32)
                            | ((tap_cvt_e4m3x2(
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
                cuda_device::ptx_asm!("cp.async.wait_group 0;", clobber("memory"));
            }
            cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));

            let sc4_lo = super::tc_lds_u32_s(sfa_sh_s + (warp_m * 16 + sfa_lo) * 4);
            let sc4_hi = super::tc_lds_u32_s(sfa_sh_s + (warp_m * 16 + sfa_hi) * 4);
            let sfb4_0 = super::tc_lds_u32_s(sfb_sh_s + (warp_n * 32 + b_sf_lane) * 4);
            let sfb4_1 = super::tc_lds_u32_s(sfb_sh_s + (warp_n * 32 + 8 + b_sf_lane) * 4);
            let sfb4_2 = super::tc_lds_u32_s(sfb_sh_s + (warp_n * 32 + 16 + b_sf_lane) * 4);
            let sfb4_3 = super::tc_lds_u32_s(sfb_sh_s + (warp_n * 32 + 24 + b_sf_lane) * 4);
            let mut k_step = 0u32;
            while k_step < 4 {
                cuda_device::ptx_asm!("", inout("+r") k_step);
                let av = (k_step * 2 + a_half) ^ (a_row & 7);
                let a_addr = a_sh_s + a_row * 128 + av * 16;
                let (a0, a1, a2, a3): (u32, u32, u32, u32);
                cuda_device::ptx_asm!(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                    out("=r") a0,
                    out("=r") a1,
                    out("=r") a2,
                    out("=r") a3,
                    in("r") a_addr,
                );
                let sh = k_step * 8;
                let sfa = ((sc4_lo >> sh) & 0xFF) | (((sc4_hi >> sh) & 0xFF) << 8);
                macro_rules! mx_nt {
                    ($nt:expr, $sfb4:expr, $d0:expr, $d1:expr, $d2:expr, $d3:expr) => {{
                        let br = warp_n * 32 + ($nt) * 8 + b_lane_r;
                        let bv = (k_step * 2 + b_mat) ^ (br & 7);
                        let b_addr = b_sh_s + br * 128 + bv * 16;
                        let (b0, b1): (u32, u32);
                        cuda_device::ptx_asm!(
                            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                            out("=r") b0,
                            out("=r") b1,
                            in("r") b_addr,
                        );
                        let sfb = ($sfb4 >> sh) & 0xFF;
                        super::mma_m16n8k32_e4m3(
                            &mut $d0, &mut $d1, &mut $d2, &mut $d3, a0, a1, a2, a3, b0, b1, sfa,
                            sfb,
                        );
                    }};
                }
                mx_nt!(0, sfb4_0, c0_0, c0_1, c0_2, c0_3);
                mx_nt!(1, sfb4_1, c1_0, c1_1, c1_2, c1_3);
                mx_nt!(2, sfb4_2, c2_0, c2_1, c2_2, c2_3);
                mx_nt!(3, sfb4_3, c3_0, c3_1, c3_2, c3_3);
                k_step += 1;
            }
            cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            k_base += 128;
        }

        // Coalesced `[64][65]` SMEM transpose -> contiguous 128 B cache-line stores to `A_OUT`.
        let r0 = (warp_m * 16 + (lane >> 2)) as usize;
        let r1 = r0 + 8;
        macro_rules! st_smem_nt {
            ($nt:expr, $d0:expr, $d1:expr, $d2:expr, $d3:expr) => {{
                let t0 = (warp_n * 32 + ($nt) * 8 + (lane & 3) * 2) as usize;
                let t1 = t0 + 1;
                *sh_ptr.add(t0 * 65 + r0) = $d0;
                *sh_ptr.add(t1 * 65 + r0) = $d1;
                *sh_ptr.add(t0 * 65 + r1) = $d2;
                *sh_ptr.add(t1 * 65 + r1) = $d3;
            }};
        }
        st_smem_nt!(0, c0_0, c0_1, c0_2, c0_3);
        st_smem_nt!(1, c1_0, c1_1, c1_2, c1_3);
        st_smem_nt!(2, c2_0, c2_1, c2_2, c2_3);
        st_smem_nt!(3, c3_0, c3_1, c3_2, c3_3);
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));

        let out_p = super::arg_u64(c_args, A_OUT) as *mut f32;
        let g = c_tid >> 6;
        let m_loc = c_tid & 63;
        let mut t_loc = g;
        while t_loc < n_rem {
            *out_p.add(((n0 + t_loc) as usize) * DFLASH2_HIDDEN_SIZE + (m0 + m_loc) as usize) =
                *sh_ptr.add((t_loc as usize) * 65 + (m_loc as usize));
            t_loc += 4;
        }
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));

        vb += FUSED_CTAS as u32;
    }

    tap_epilogue_sync_and_rmsnorm::<true>(c_args, c_bx, c_tid);
}

/// Prefill / standalone context-commit entry (`fused_draft_ctx`):
/// dispatches native MXFP8 `64x64` TC (`n_tokens >= 16, batch_meta == 0`) or MXFP8 half-MMA (`1..=16`).
#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, _l: u32) {
    let (n_tokens, batch_meta) = {
        let mut v_args = cx.args;
        cuda_device::ptx_asm!("", inout("+l") v_args, clobber("memory"));
        let taps = super::arg_u64(v_args, A_TAPS);
        let norm_w = super::arg_u64(v_args, A_NORM_W);
        let out = super::arg_u64(v_args, A_OUT);
        let n_tokens = super::arg_u64(v_args, A_N_TOKENS) as i32;
        let eps = f32::from_bits(super::arg_u64(v_args, A_EPS) as u32);
        let batch_meta = super::arg_u64(v_args, B_DRAFT_BATCH_META_PTR);
        let (fcw_mx, fcs_mx) = super::fused_draft::draft_mxfp8_pair(v_args, 0);

        if !cx.is_barrier_walk()
            && (taps == 0
                || (taps & 15) != 0
                || fcw_mx == 0
                || fcs_mx == 0
                || (fcw_mx & 31) != 0
                || (fcs_mx & 3) != 0
                || norm_w == 0
                || out == 0
                || !(eps > 0.0)
                || n_tokens < 0
                || (batch_meta != 0 && ((batch_meta & 63) != 0 || n_tokens > 16)))
        {
            super::refuse_trap();
        }
        (n_tokens, batch_meta)
    };
    if cx.is_barrier_walk() || n_tokens <= 0 || cx.bx >= FUSED_CTAS {
        return;
    }

    let n_u = n_tokens as u32;
    if batch_meta == 0 && n_u >= 16 {
        tap_proj_wide_tc_64x64(cx.args, cx.bx as u32, cx.tid as u32, n_u);
    } else {
        tap_proj_tc_small_meta(cx.args, cx.bx as u32, cx.tid as u32, n_u, batch_meta);
    }
}

/// Stage-7D prologue entry: inlines uncaptured-tap fallback (`A_TAPS_CAPTURED == 0`) behind
/// generation-free `D_CTR_TAP_FALLBACK`, then executes native MXFP8 `tap_proj_tc_small_meta`
/// (`n_tokens in 1..=16`, single-session & multi-agent, zero Wide-`W` 64x64 codegen bloat).
#[inline(always)]
pub(crate) unsafe fn run_with_tap_fallback(cx: &Ctx, d_ctr_base: u64) {
    let ran_taps = super::fused_st_dq_tap_hc_mean_batch::run_all_taps_if_uncaptured(cx);
    if ran_taps {
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        if cx.tid == 0 {
            let ctr = if d_ctr_base != 0 {
                (d_ctr_base + D_CTR_TAP_FALLBACK_OFF) as *mut u32
            } else {
                (cx.args as *mut u32).add(TAP_FALLBACK_W94_WORD * 2)
            };
            let old: u32;
            cuda_device::ptx_asm!(
                "atom.release.gpu.global.add.u32 %0, [%1], 1;",
                out("=r") old,
                in("l") ctr,
                clobber("memory"),
            );
            let tgt = (old / (FUSED_CTAS as u32) + 1).wrapping_mul(FUSED_CTAS as u32);
            loop {
                let cur: u32;
                cuda_device::ptx_asm!(
                    "ld.relaxed.gpu.global.u32 %0, [%1];",
                    out("=r") cur,
                    in("l") ctr,
                );
                if (cur.wrapping_sub(tgt) as i32) >= 0 {
                    break;
                }
            }
        }
        cuda_device::ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
    }

    let mut f_args = cx.args;
    let mut f_bx = cx.bx as u32;
    let mut f_tid = cx.tid as u32;
    cuda_device::ptx_asm!(
        "",
        inout("+l") f_args,
        inout("+r") f_bx,
        inout("+r") f_tid,
        clobber("memory"),
    );

    let (n_tokens, batch_meta) = {
        let taps = super::arg_u64(f_args, A_TAPS);
        let norm_w = super::arg_u64(f_args, A_NORM_W);
        let out = super::arg_u64(f_args, A_OUT);
        let n_tokens = super::arg_u64(f_args, A_N_TOKENS) as i32;
        let eps = f32::from_bits(super::arg_u64(f_args, A_EPS) as u32);
        let batch_meta = super::arg_u64(f_args, B_DRAFT_BATCH_META_PTR);
        let (fcw_mx, fcs_mx) = super::fused_draft::draft_mxfp8_pair(f_args, 0);

        if !cx.is_barrier_walk()
            && (taps == 0
                || (taps & 15) != 0
                || fcw_mx == 0
                || fcs_mx == 0
                || (fcw_mx & 31) != 0
                || (fcs_mx & 3) != 0
                || norm_w == 0
                || out == 0
                || !(eps > 0.0)
                || n_tokens < 0
                || n_tokens > 16
                || (batch_meta != 0 && (batch_meta & 63) != 0))
        {
            super::refuse_trap();
        }
        (n_tokens, batch_meta)
    };
    if cx.is_barrier_walk() || n_tokens <= 0 || f_bx >= FUSED_CTAS as u32 {
        return;
    }

    tap_proj_tc_small_meta(f_args, f_bx, f_tid, n_tokens as u32, batch_meta);
}

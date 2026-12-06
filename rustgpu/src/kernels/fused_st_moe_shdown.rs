// Stage `moe_shdown` (id S_MOE_SHDOWN = 26, twin P_MOE_SHDOWN = 63).
// Contract: ../fused.rs.
// Phase 3 SM120 GDDR7 saturation build:
//   - Cost-weighted 17:1 `coop_window` (heavy-WG exclusion) + zero-barrier / zero-SMEM
//     `coop_warp_batch(cx, l, ltid, first, count)` (`4` warps/WG) paired with `S_MOE_GU::run`,
//     plus `coop_batch_mxfp8` / `coop_pre_mxfp8`.
//   - Decode MXFP8 `warp_mxfp8_row_640` (`ld.global.nc.v4.u32` + `cvt.rn.f16x2.e4m3x2` +
//     branchless `mxfp8_scale_branchless`, 0 CTA barriers, 0 SMEM).
//   - Prefill & Verify (`rows in {PRE_W (16), VERIFY_W (8)}`) `m16n8k32` Tensor Core MMA
//     (`shdown_mma_tile_slice`) on `d_dense_part` (`MG_D_DENSE_PART`) with self-resetting
//     tile counters (`1_638_400..`), preserving `cx.ap_row` and `gemv_mxfp8_row4_pre` oracle
//     signature (`rustgpu/src/main.rs:10585`).

use super::fused::{ARG_STRIDE, Ctx, FUSED_CTAS};
use super::*;
use cuda_device::ptx_asm;

const SID: usize = super::fused::S_MOE_SHDOWN as usize;
const ARG_BASE: usize = SID * ARG_STRIDE; // 26 * 64 = 1664

const A_X: usize = ARG_BASE + 2;
const A_OUT: usize = ARG_BASE + 3;
const A_M: usize = ARG_BASE + 4;
const A_K: usize = ARG_BASE + 5;

pub const GRID: (u32, u32) = (2560, 1);
pub const BLOCK: usize = 128;
pub const SH_BASE: usize = 2080;

const SD_WIDE_BYTES: usize = 16;
const SD_XB_PER_BASE: usize = 2;
const SD_BYTES_PER_BASE: usize = SD_XB_PER_BASE * 4;
const SD_LANE_BASE: usize = 4;
const SD_TRIP_BASE: usize = 128;
const SD_WARPS: usize = BLOCK / 32;
const SD_LANE_BYTES: usize = SD_LANE_BASE * SD_BYTES_PER_BASE;
const SD_TRIP_BYTES: usize = SD_TRIP_BASE * SD_BYTES_PER_BASE;
const SD_PER_MOD: usize = SD_LANE_BYTES / SD_BYTES_PER_BASE;
const SD_K_MOD: usize = 2 * SD_WARPS * SD_PER_MOD;
const SD_K_SHIPPED: usize = 640;
const SD_ROW_FLOATS: usize = 2 * SD_WIDE_BYTES / 4;

const _: () = assert!(
    0.0f32.to_bits() == 0x0000_0000 && (-0.0f32).to_bits() == 0x8000_0000,
    "LUT[8] must seed as +0.0 on both the eager and the persistent path"
);
const _: () = assert!(
    SD_LANE_BYTES == 2 * SD_WIDE_BYTES
        && SD_TRIP_BYTES % SD_WIDE_BYTES == 0
        && SD_LANE_BYTES % SD_WIDE_BYTES == 0
);
const _: () = assert!(SD_WARPS == 4 && SD_PER_MOD == 4 && SD_K_MOD == 32 && SD_K_MOD % 8 == 0);
const _: () = assert!(
    SD_K_SHIPPED % SD_K_MOD == 0
        && SD_K_SHIPPED / 2 % 4 == 0
        && (SD_K_SHIPPED / 2 / SD_WARPS) % SD_PER_MOD == 0
);
const _: () =
    assert!(SD_ROW_FLOATS == SD_XB_PER_BASE * SD_PER_MOD && SD_K_SHIPPED % SD_ROW_FLOATS == 0);
const _: () =
    assert!(SID == 26 && ARG_BASE == 1664 && GRID.0 == 2560 && GRID.1 == 1 && BLOCK == 128);


/// Branchless UE8M0 block-32 scale decode (`2^(sb - 127)`), matching
/// `main.rs::e8m0_to_f32` for `0..=254` and clamping `0xFF` to `0.0`.
#[inline(always)]
fn mxfp8_scale_branchless(sb: u8) -> f32 {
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

#[inline(always)]
unsafe fn ld_wt_u8(p: *const u8) -> u8 {
    let r: u32;
    ptx_asm!("ld.global.cs.u8 %0, [%1];", out("=r") r, in("l") p);
    r as u8
}

#[inline(always)]
unsafe fn ld_wt_u32_nc(p: *const u32) -> u32 {
    let r: u32;
    ptx_asm!("ld.global.nc.L1::no_allocate.u32 %0, [%1];", out("=r") r, in("l") p);
    r
}

/// Hardware Blackwell E4M3x4 -> F32x4 unpack (`cvt.rn.f16x2.e4m3x2` + `cvt.f32.f16`),
/// matching `gdn_multi`/`qsa_q`/`out_proj` on pristine `<= 448.0` weights with zero SWAR clamp.
#[inline(always)]
unsafe fn shdown_e4m3x4_to_f32x4_hw(w_u32: u32) -> (f32, f32, f32, f32) {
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

/// Explicit-FMA 4-element FP32 dot product (`fma.rn.f32(f0, x0, f1*x1) + fma.rn.f32(f2, x2, f3*x3)`)
/// shared by Decode (`warp_mxfp8_row_640_v8_smem`/`warp_mxfp8_row_640`) and Verify
/// (`warp_mxfp8_row_640_batch8`) so NVPTX contraction is bit-identical (`0`-ULP).
#[inline(always)]
fn dot4_f32_exact(f0: f32, f1: f32, f2: f32, f3: f32, x0: f32, x1: f32, x2: f32, x3: f32) -> f32 {
    f0.mul_add(x0, f1 * x1) + f2.mul_add(x2, f3 * x3)
}

/// Stage-6 Depth-2 `LDG.256` issue helper (`lane < 20` x `32 B` = `640 B`, `lane < 5` x `4 B`
/// packed scale) separated from evaluation so back-to-back rows overlap DRAM RTT with zero stall.
#[inline(always)]
unsafe fn load_mxfp8_row_640_v8(
    w: *const u8,
    sc: *const u8,
    row: usize,
    lane: u32,
    w32_ok: bool,
    sc4_ok: bool,
) -> ((u32, u32, u32, u32, u32, u32, u32, u32), u32) {
    let wrow = w.add(row * 640);
    let srow = sc.add(row * 20);
    let sc_pack = if sc4_ok {
        if lane < 5 {
            ld_wt_u32_nc((srow as *const u32).add(lane as usize))
        } else {
            0u32
        }
    } else if lane < 20 {
        ld_wt_u8(srow.add(lane as usize)) as u32
    } else {
        0u32
    };
    let cw = if lane < 20 {
        let wp = wrow.add((lane * 32) as usize);
        if w32_ok {
            super::w_ldg_v8(wp as *const u32)
        } else {
            let (a0, a1, a2, a3) = super::w_ldg_v4(wp as *const u32);
            let (a4, a5, a6, a7) = super::w_ldg_v4(wp.add(16) as *const u32);
            (a0, a1, a2, a3, a4, a5, a6, a7)
        }
    } else {
        (0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32)
    };
    (cw, sc_pack)
}

/// Stage-6 exact `0`-ULP evaluation + warp reduction consuming pre-issued `(cw, sc_pack)` against
/// XOR-swizzled SMEM `x[640]`.
#[inline(always)]
unsafe fn eval_mxfp8_row_640_v8_smem(
    cw: (u32, u32, u32, u32, u32, u32, u32, u32),
    sc_pack: u32,
    x_sh_s: u32,
    out: *mut f32,
    row: usize,
    lane: u32,
    sc4_ok: bool,
) {
    let sb = if sc4_ok {
        let word = shfl_idx_u32(sc_pack, lane >> 2);
        ((word >> ((lane & 3) * 8)) & 0xFF) as u8
    } else {
        sc_pack as u8
    };

    let mut acc = 0.0f32;
    if lane < 20 {
        let scl = mxfp8_scale_branchless(sb);
        let v0 = lane << 3;
        let sx = lane & 7;
        macro_rules! dot4_sh {
            ($wu:expr, $q:expr) => {{
                let (x0, x1, x2, x3) = super::lds_v4_f32_s(x_sh_s + (((v0 + $q) ^ sx) << 4));
                let (f0, f1, f2, f3) = shdown_e4m3x4_to_f32x4_hw($wu);
                dot4_f32_exact(f0, f1, f2, f3, x0, x1, x2, x3)
            }};
        }
        let d_even =
            ((dot4_sh!(cw.0, 0) + dot4_sh!(cw.1, 1)) + dot4_sh!(cw.2, 2)) + dot4_sh!(cw.3, 3);
        let d_odd =
            ((dot4_sh!(cw.4, 4) + dot4_sh!(cw.5, 5)) + dot4_sh!(cw.6, 6)) + dot4_sh!(cw.7, 7);
        acc = (d_even + d_odd) * scl;
    }

    let t = warp::reduce_sum_f32(acc);
    if lane == 0 {
        *out.add(row) = t;
    }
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

/// 1-warp MXFP8 dot for a single `k = 640` row (`0` SMEM, `0` barriers), aligned to
/// `warp_mxfp8_row_640_v8_smem` (20 active lanes x `w_ldg_v8`, `dot4_f32_exact`,
/// `(d_even + d_odd) * scl`, `0`-ULP identical to both SMEM decode and `batch8` verify).
#[inline(always)]
unsafe fn warp_mxfp8_row_640(
    w: *const u8,
    sc: *const u8,
    x: *const f32,
    out: *mut f32,
    row: usize,
    lane: usize,
) {
    let lane_u = lane as u32;
    let wrow = w.add(row * 640);
    let srow = sc.add(row * 20);
    let w32_ok = ((w as usize) & 31) == 0;
    let sc4_ok = ((sc as usize) & 3) == 0;
    let sc_pack = if sc4_ok {
        if lane_u < 5 {
            ld_wt_u32_nc((srow as *const u32).add(lane))
        } else {
            0u32
        }
    } else if lane_u < 20 {
        ld_wt_u8(srow.add(lane)) as u32
    } else {
        0u32
    };
    let sb = if sc4_ok {
        let word = shfl_idx_u32(sc_pack, lane_u >> 2);
        ((word >> ((lane_u & 3) * 8)) & 0xFF) as u8
    } else {
        sc_pack as u8
    };

    let mut acc = 0.0f32;
    if lane_u < 20 {
        let c0 = lane * 32;
        let wp = wrow.add(c0);
        let cw = if w32_ok {
            super::w_ldg_v8(wp as *const u32)
        } else {
            let (a0, a1, a2, a3) = super::w_ldg_v4(wp as *const u32);
            let (a4, a5, a6, a7) = super::w_ldg_v4(wp.add(16) as *const u32);
            (a0, a1, a2, a3, a4, a5, a6, a7)
        };
        let scl = mxfp8_scale_branchless(sb);
        macro_rules! dot4_gl {
            ($wu:expr, $q:expr) => {{
                let xa = super::ld_v4_f32(x.add(c0 + ($q) * 4));
                let (f0, f1, f2, f3) = shdown_e4m3x4_to_f32x4_hw($wu);
                dot4_f32_exact(f0, f1, f2, f3, xa.0, xa.1, xa.2, xa.3)
            }};
        }
        let d_even =
            ((dot4_gl!(cw.0, 0) + dot4_gl!(cw.1, 1)) + dot4_gl!(cw.2, 2)) + dot4_gl!(cw.3, 3);
        let d_odd =
            ((dot4_gl!(cw.4, 4) + dot4_gl!(cw.5, 5)) + dot4_gl!(cw.6, 6)) + dot4_gl!(cw.7, 7);
        acc = (d_even + d_odd) * scl;
    }

    let t = warp::reduce_sum_f32(acc);
    if lane == 0 {
        *out.add(row) = t;
    }
}


/// Legacy NVFP4 body (`!trunk_mxfp8`), preserved verbatim.
pub const COOP_COSCHEDULE: bool = true;
pub const COOP_COOPERATE: bool = true;
pub const COOP_VERIFY_COSCHEDULE: bool = true;

/// Wave-2 `0`-ULP FP32-`x` verify cooperative window (`ELITE_DFLASH2_CONTRACT.md` §5):
/// water-fills `g = 320` 8-row bundles (`5,280 B/bundle` vs `46,080 B` per `moe_gu` tile = `8.73x`)
/// onto the `n_light = n_ctas - (nv % n_ctas)` light CTAs first (up to `LIGHT_CAP = 8` bundles
/// = `42,240 B <= 46,080 B` hidden behind the heavy CTAs' tail tile), then distributes any
/// remainder evenly across all `n_ctas`. Strict 1-to-1 contiguous bijection of `[0, g)` for every
/// `(nv, n_ctas, g)`, degenerating cleanly to uniform striping when `nv == 0` or `heavy == 0`.
#[inline(always)]
pub(crate) const fn coop_window_verify(
    cta: usize,
    n_ctas: usize,
    nv: usize,
    g: usize,
) -> (usize, usize) {
    const LIGHT_CAP: u32 = 8;
    let cta = cta as u32;
    let n_ctas = n_ctas as u32;
    let nv = nv as u32;
    let g = g as u32;
    if !COOP_VERIFY_COSCHEDULE || g == 0 || n_ctas == 0 || cta >= n_ctas {
        return (0, 0);
    }
    let heavy = nv % n_ctas;
    if heavy == 0 {
        let q = g / n_ctas;
        let r = g % n_ctas;
        let count = q + if cta < r { 1 } else { 0 };
        let first = cta * q + if cta < r { cta } else { r };
        return (first as usize, count as usize);
    }
    let n_light = n_ctas - heavy;
    let light_cap_total = n_light * LIGHT_CAP;
    if g <= light_cap_total {
        if cta < heavy {
            return (0, 0);
        }
        let lcta = cta - heavy;
        let q = g / n_light;
        let r = g % n_light;
        let count = q + if lcta < r { 1 } else { 0 };
        let first = lcta * q + if lcta < r { lcta } else { r };
        return (first as usize, count as usize);
    }
    let rem = g - light_cap_total;
    let q_rem = rem / n_ctas;
    let r_rem = rem % n_ctas;
    if cta < heavy {
        let count = q_rem + if cta < r_rem { 1 } else { 0 };
        let first = cta * q_rem + if cta < r_rem { cta } else { r_rem };
        return (first as usize, count as usize);
    }
    let lcta = cta - heavy;
    let base_light = heavy * q_rem + if heavy < r_rem { heavy } else { r_rem };
    let rem_light = if r_rem > heavy { r_rem - heavy } else { 0 };
    let q_l = LIGHT_CAP + q_rem;
    let count = q_l + if lcta < rem_light { 1 } else { 0 };
    let first = base_light + lcta * q_l + if lcta < rem_light { lcta } else { rem_light };
    (first as usize, count as usize)
}

/// Cost-weighted cooperative window (`16`-col GU item `2,880 B` vs `shdown` row `660 B`, ~`4.36 : 1`):
/// - When `nv = 6,400` (`heavy = 384`, `n_light = 368`) and `g = 2,560`, each heavy WG gets `1` row
///   (`25,920 + 660 = 26,580 B`) and the `368` light WGs split `2,176` rows (`5..6` rows =
///   `26,340..27,000 B`), yielding **`99.10%` wave efficiency** across all `752` WGs.
/// - Preserves light-only assignment when `g <= 4 * n_light` (or `g >= n_light` for small `nv`).
#[inline(always)]
pub(crate) const fn coop_window(cta: usize, n_ctas: usize, nv: usize, g: usize) -> (usize, usize) {
    let cta = cta as u32;
    let n_ctas = n_ctas as u32;
    let nv = nv as u32;
    let g = g as u32;
    if !COOP_COSCHEDULE || !COOP_COOPERATE || g == 0 || n_ctas == 0 || cta >= n_ctas {
        return (0, 0);
    }
    let heavy = nv % n_ctas;
    let n_light = n_ctas - heavy;
    if heavy != 0 && nv >= 6400 && g > heavy && g > n_light * 4 {
        if cta < heavy {
            return (cta as usize, 1);
        }
        let rem = g - heavy;
        let q_s = rem / n_light;
        let r_s = rem % n_light;
        let lcta = cta - heavy;
        let count = q_s + if lcta < r_s { 1 } else { 0 };
        let first = heavy + lcta * q_s + if lcta < r_s { lcta } else { r_s };
        return (first as usize, count as usize);
    }
    if heavy != 0 && g >= n_light {
        let q_s = g / n_light;
        if q_s <= 34 {
            if cta < heavy {
                return (0, 0);
            }
            let lcta = cta - heavy;
            let rem_s = g % n_light;
            let count = q_s + if lcta < rem_s { 1 } else { 0 };
            let first = lcta * q_s + if lcta < rem_s { lcta } else { rem_s };
            return (first as usize, count as usize);
        }
    }
    let q = nv / n_ctas;
    let total = nv + g;
    let lo = total / n_ctas;
    let rem = total % n_ctas;
    if heavy != 0 && lo <= q {
        return (cta as usize, if cta < g { 1 } else { 0 });
    }
    let routed = q + if cta < heavy { 1 } else { 0 };
    let spare = if cta + rem >= n_ctas { 1 } else { 0 };
    let count = lo + spare - routed;
    let pref_routed = cta * q + if cta < heavy { cta } else { heavy };
    let pref_spare = if cta + rem > n_ctas {
        cta + rem - n_ctas
    } else {
        0
    };
    (
        (cta * lo + pref_spare - pref_routed) as usize,
        count as usize,
    )
}

/// Stage-6 exact `1-to-1` bijection of `2,560` `shdown` rows onto the `560` light WGs of
/// `SPK = 8` `sm_balanced_wg_id` `moe_gu`: `192` heavy WGs (`25` GU atoms = `28,800 B`) receive
/// `0` rows; `240` light WGs (`192..432`) receive `4` rows (`25,680 B`); `320` light WGs
/// (`432..752`) receive `5` rows (`26,340 B`). Eliminates `+17.5%` SM wave-tail skew (`-> +2.4%`).
#[inline(always)]
pub(crate) const fn coop_window_spk8(wg_id: usize) -> (usize, usize) {
    if !COOP_COSCHEDULE || !COOP_COOPERATE || wg_id < 192 || wg_id >= 752 {
        return (0, 0);
    }
    if wg_id < 432 {
        ((wg_id - 192) * 4, 4)
    } else {
        (960 + (wg_id - 432) * 5, 5)
    }
}

/// Stage-3 zero-barrier, zero-re-stage 4-warp per-WG parallel shared-expert down consuming
/// CTA-pre-staged XOR-swizzled `x_sh_s` (`2,560 B` staged once per CTA in `moe_gu` prologue).
/// Assigns rows in reverse warp order (`idx = 3 - warp`) so on all `208` heavy WGs (`count <= 2`),
/// Warps `3, 2` execute `moe_shdown` concurrently while Warp `0` executes `dec_swiglu_epilogue_dual`.
#[inline(always)]
pub(crate) unsafe fn coop_warp_batch_xsh(
    cx: &Ctx,
    l: u32,
    ltid: u32,
    x_sh_s: u32,
    first: usize,
    count: usize,
) {
    if count == 0 || cx.is_barrier_walk() {
        return;
    }
    let mut args_u = cx.args;
    let mut wt_u = cx.wt;
    let mut l_u = l;
    let mut ltid_u = ltid;
    let mut ring_s = x_sh_s;
    let mut first_u = first as u32;
    let mut count_u = count as u32;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") wt_u,
        inout("+r") l_u,
        inout("+r") ltid_u,
        inout("+r") ring_s,
        inout("+r") first_u,
        inout("+r") count_u,
        clobber("memory"),
    );
    let local_cx = Ctx {
        bx: 0,
        tid: ltid_u as usize,
        dt: 0,
        wt: wt_u,
        args: args_u,
        aux: 0,
    };
    let wt = wt_u as *const u64;
    let wb = l_u as usize * super::MG_W_STRIDE;
    let w = *wt.add(wb + super::MG_W_SHD_W) as *const u8;
    let sc = *wt.add(wb + super::MG_W_SHD_S) as *const u8;
    let trunk_mxfp8 = *wt.add(wb + super::MG_W_TRUNK_MXFP8) != 0;
    let x = local_cx.ap::<f32>(A_X);
    let out = local_cx.ap::<f32>(A_OUT);
    let m = local_cx.a64(A_M) as i32;
    let k = local_cx.a64(A_K) as i32;
    if !trunk_mxfp8
        || x.is_null()
        || out.is_null()
        || w.is_null()
        || sc.is_null()
        || m as usize != GRID.0 as usize
        || k != 640
    {
        cuda_device::ptx_asm!("trap;");
    }
    let warp = ltid_u >> 5;
    let lane = ltid_u & 31;
    let gx = GRID.0;
    let idx = 3 - warp;
    let w32_ok = ((w as usize) & 31) == 0;
    let sc4_ok = ((sc as usize) & 3) == 0;
    if idx < count_u {
        let mut row_cur = (first_u + idx) % gx;
        let (mut cw_cur, mut sc_cur) =
            load_mxfp8_row_640_v8(w, sc, row_cur as usize, lane, w32_ok, sc4_ok);
        let mut next_idx = idx + 4;
        while next_idx < count_u {
            let row_nxt = (first_u + next_idx) % gx;
            let (cw_nxt, sc_nxt) =
                load_mxfp8_row_640_v8(w, sc, row_nxt as usize, lane, w32_ok, sc4_ok);
            eval_mxfp8_row_640_v8_smem(
                cw_cur,
                sc_cur,
                ring_s,
                out,
                row_cur as usize,
                lane,
                sc4_ok,
            );
            row_cur = row_nxt;
            cw_cur = cw_nxt;
            sc_cur = sc_nxt;
            next_idx += 4;
        }
        eval_mxfp8_row_640_v8_smem(
            cw_cur,
            sc_cur,
            ring_s,
            out,
            row_cur as usize,
            lane,
            sc4_ok,
        );
    }
}

/// 4-warp per-WG parallel shared-expert down (`ltid` in `0..128`, `warp = ltid >> 5`,
/// `0` SMEM, `0` barriers). Called by Dual-WG `fused_st_moe_gu::run` (`p3_stage_09`).
#[inline(always)]
pub(crate) unsafe fn coop_warp_batch(cx: &Ctx, l: u32, ltid: u32, first: usize, count: usize) {
    if count == 0 || cx.is_barrier_walk() {
        return;
    }
    let mut args_u = cx.args;
    let mut wt_u = cx.wt;
    let mut l_u = l;
    let mut ltid_u = ltid;
    let mut first_u = first as u32;
    let mut count_u = count as u32;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") wt_u,
        inout("+r") l_u,
        inout("+r") ltid_u,
        inout("+r") first_u,
        inout("+r") count_u,
        clobber("memory"),
    );
    let cx = Ctx {
        bx: 0,
        tid: ltid_u as usize,
        dt: 0,
        wt: wt_u,
        args: args_u,
        aux: 0,
    };
    let wt = wt_u as *const u64;
    let wb = l_u as usize * super::MG_W_STRIDE;
    let w = *wt.add(wb + super::MG_W_SHD_W) as *const u8;
    let sc = *wt.add(wb + super::MG_W_SHD_S) as *const u8;
    let trunk_mxfp8 = *wt.add(wb + super::MG_W_TRUNK_MXFP8) != 0;
    let x = cx.ap::<f32>(A_X);
    let out = cx.ap::<f32>(A_OUT);
    let m = cx.a64(A_M) as i32;
    let k = cx.a64(A_K) as i32;
    if !trunk_mxfp8
        || x.is_null()
        || out.is_null()
        || w.is_null()
        || sc.is_null()
        || m as usize != GRID.0 as usize
        || k != 640
    {
        cuda_device::ptx_asm!("trap;");
    }
    let warp = ltid_u >> 5;
    let lane = ltid_u & 31;
    let gx = GRID.0;
    let mut idx = warp;
    while idx < count_u {
        let row = (first_u + idx) % gx;
        warp_mxfp8_row_640(w, sc, x, out, row as usize, lane as usize);
        idx += 4;
    }
}

const S7_F5_GU_A_NCTR_SD: usize = super::fused::S_MOE_GU as usize * ARG_STRIDE + 11;
const S7_F5_KEY_SH_GEN_SD: usize = 515;
const S7_F5_KEY_TILE_ARR_SD: usize = 536;

#[inline(always)]
unsafe fn ld_cg_v4_f32_sd(p: *const f32) -> (f32, f32, f32, f32) {
    let a: f32;
    let b: f32;
    let c: f32;
    let d: f32;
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
unsafe fn ld_cg_f32_sd(p: *const f32) -> f32 {
    let v: f32;
    ptx_asm!("ld.global.cg.f32 %0, [%1];", out("=f") v, in("l") p);
    v
}

#[inline(always)]
unsafe fn st_cg_f32_sd(p: *mut f32, v: f32) {
    ptx_asm!("st.global.cg.f32 [%0], %1;", in("l") p, in("f") v, clobber("memory"));
}

#[inline(always)]
unsafe fn st_relaxed_gpu_u64_sd(p: *mut u64, v: u64) {
    ptx_asm!(
        "st.relaxed.gpu.global.u64 [%0], %1;",
        in("l") p,
        in("l") v,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn atom_release_u64_sd(p: *mut u64, v: u64) -> u64 {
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
unsafe fn st_shared_u32_sd(saddr: u32, v: u32) {
    ptx_asm!(
        "st.shared.b32 [%0], %1;",
        in("r") saddr,
        in("r") v,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn ld_shared_u32_sd(saddr: u32) -> u32 {
    let v: u32;
    ptx_asm!("ld.shared.b32 %0, [%1];", out("=r") v, in("r") saddr);
    v
}

#[inline(always)]
unsafe fn st_shared_u64_sd(saddr: u32, v: u64) {
    ptx_asm!(
        "st.shared.b64 [%0], %1;",
        in("r") saddr,
        in("l") v,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn ld_shared_u64_sd(saddr: u32) -> u64 {
    let v: u64;
    ptx_asm!("ld.shared.b64 %0, [%1];", out("=l") v, in("r") saddr);
    v
}

/// Coherent `st.global.cg.f32` twin of `eval_mxfp8_row_640_v8_smem` (`0`-ULP identical arithmetic)
/// so `finalize_tile40_s7_f5` observes `d_sh_out[row]` immediately across CTAs without a grid barrier.
#[inline(always)]
unsafe fn eval_mxfp8_row_640_v8_smem_cg(
    cw: (u32, u32, u32, u32, u32, u32, u32, u32),
    sc_pack: u32,
    x_sh_s: u32,
    out: *mut f32,
    row: usize,
    lane: u32,
    sc4_ok: bool,
) {
    let sb = if sc4_ok {
        let word = shfl_idx_u32(sc_pack, lane >> 2);
        ((word >> ((lane & 3) * 8)) & 0xFF) as u8
    } else {
        sc_pack as u8
    };

    let mut acc = 0.0f32;
    if lane < 20 {
        let scl = mxfp8_scale_branchless(sb);
        let v0 = lane << 3;
        let sx = lane & 7;
        macro_rules! dot4_sh_cg {
            ($wu:expr, $q:expr) => {{
                let (x0, x1, x2, x3) = super::lds_v4_f32_s(x_sh_s + (((v0 + $q) ^ sx) << 4));
                let (f0, f1, f2, f3) = shdown_e4m3x4_to_f32x4_hw($wu);
                dot4_f32_exact(f0, f1, f2, f3, x0, x1, x2, x3)
            }};
        }
        let d_even = ((dot4_sh_cg!(cw.0, 0) + dot4_sh_cg!(cw.1, 1)) + dot4_sh_cg!(cw.2, 2))
            + dot4_sh_cg!(cw.3, 3);
        let d_odd = ((dot4_sh_cg!(cw.4, 4) + dot4_sh_cg!(cw.5, 5)) + dot4_sh_cg!(cw.6, 6))
            + dot4_sh_cg!(cw.7, 7);
        acc = (d_even + d_odd) * scl;
    }

    let t = warp::reduce_sum_f32(acc);
    if lane == 0 {
        st_cg_f32_sd(out.add(row), t);
    }
}

/// Zero-GPR L2 cacheline prefetch for one `640 B` MXFP8 weight row (`5` x `128 B` lines) +
/// `20 B` scale line (`1` line) across `lane < 6` (`+0` GPRs, `0 B` spill).
#[inline(always)]
unsafe fn prefetch_mxfp8_row_640_l2(w: *const u8, sc: *const u8, row: usize, lane: u32) {
    if lane < 5 {
        let p = w.add(row * 640 + (lane as usize) * 128);
        ptx_asm!("prefetch.global.L2 [%0];", in("l") p);
    } else if lane == 5 {
        let p = sc.add(row * 20);
        ptx_asm!("prefetch.global.L2 [%0];", in("l") p);
    }
}

/// Stage-7E `S7-F5` dedicated `26`-CTA `moe_shdown` worker (`sd_cta in 0..26`, `12 x 3 + 14 x 2 = 64`
/// 40-row finalize tiles = `2,560` rows, max `79,200 B/CTA` matching `350` routed CTAs `80,640 B/CTA`
/// at `96.76%` balance vs `73.89%` at `16` CTAs):
/// - Pre-issues opening `load_mxfp8_row_640_v8` for `tile_0 * 40 + warp` BEFORE polling
///   `KEY_SH_GEN = 515` so weight DRAM RTT overlaps Track B shared-expert completion.
/// - Stages `d_sh_m[0..640]` into XOR-swizzled SMEM (`2,608 B <= 10,240 B`), runs Depth=2
///   `LDG.256` across `5` rows/warp per 40-row tile, and bumps `KEY_TILE_ARR + tile_t` by `+1`
///   (calling `finalize_tile40_s7_f5` if this CTA delivers the 51st arrival).
#[inline(always)]
pub(crate) unsafe fn run_s7_f5_shdown_16(cx: &Ctx, l: u32, sd_cta: u32, my_gen: u64) {
    const OFF_X: u32 = 0; // 2,560 B: [640] f32 XOR-swizzled d_sh_m
    const OFF_WEFF: u32 = 2560; // 40 B: [10] f32 w_eff for finalize_tile40_s7_f5
    const OFF_WIN: u32 = 2600; // 4 B: tile-finalize winner flag
    const _: () = assert!(
        OFF_WEFF >= OFF_X + 2560
            && OFF_WIN >= OFF_WEFF + 40
            && 15 + (OFF_WIN as usize) + 4 <= 10_240
            && 15 + (OFF_WIN as usize) + 4 <= super::fused::ARENA_WIRED_MAX * 4,
        "S7-F5 shdown SMEM exceeded 10,240 B budget"
    );

    let sm0_s = shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
    let mut sm_s = (sm0_s + 15) & !15;
    let mut args_u = cx.args;
    let mut wt_u = cx.wt;
    let mut l_u = l;
    let mut sd_u = sd_cta;
    let mut tid_u = cx.tid as u32;
    let mut gen_u = my_gen;
    ptx_asm!(
        "",
        inout("+r") sm_s,
        inout("+l") args_u,
        inout("+l") wt_u,
        inout("+r") l_u,
        inout("+r") sd_u,
        inout("+r") tid_u,
        inout("+l") gen_u,
        clobber("memory"),
    );

    let wt = wt_u as *const u64;
    let wb = (l_u as usize) * super::MG_W_STRIDE;
    let w = *wt.add(wb + super::MG_W_SHD_W) as *const u8;
    let sc = *wt.add(wb + super::MG_W_SHD_S) as *const u8;
    let x = super::arg_u64(args_u, A_X) as *const f32;
    let out = super::arg_u64(args_u, A_OUT) as *mut f32;
    let nctr = super::arg_u64(args_u, S7_F5_GU_A_NCTR_SD) as *mut u64;
    let w32_ok = ((w as usize) & 31) == 0;
    let sc4_ok = ((sc as usize) & 3) == 0;

    let warp = tid_u >> 5;
    let lane = tid_u & 31;
    let (tile_0, n_tiles) = if sd_u < 12 {
        (sd_u * 3, 3u32)
    } else {
        (36 + (sd_u - 12) * 2, 2u32)
    };

    // 1. Pre-issue opening weight load for tile 0 (`row = tile_0 * 40 + warp`) + zero-GPR L2
    //    prefetches for remaining Tile 0 (`k=1..5`) & Tile 1 (`k=0..5`) BEFORE waiting (`51.2 KB/CTA`
    //    = `102.4 KB/SM` in flight across Track-B wait, `+0` GPRs).
    let (cw_init, sc_init) =
        load_mxfp8_row_640_v8(w, sc, (tile_0 * 40 + warp) as usize, lane, w32_ok, sc4_ok);
    let mut pk0 = 1u32;
    while pk0 < 5 {
        prefetch_mxfp8_row_640_l2(w, sc, (tile_0 * 40 + (pk0 << 3) + warp) as usize, lane);
        pk0 += 1;
    }
    let mut pk1 = 0u32;
    while pk1 < 5 {
        prefetch_mxfp8_row_640_l2(
            w,
            sc,
            ((tile_0 + 1) * 40 + (pk1 << 3) + warp) as usize,
            lane,
        );
        pk1 += 1;
    }

    // 2. Wait for all 200 Track B CTAs to finish writing `d_sh_m[0..640]`.
    if tid_u == 0 {
        let sh_gen_p = nctr.add(S7_F5_KEY_SH_GEN_SD * 16);
        while super::ld_relaxed_gpu_u64(sh_gen_p as *const u64) != gen_u {}
    }
    thread::sync_threads();
    ptx_asm!("fence.acquire.gpu;", clobber("memory"));

    // 3. Stage `d_sh_m[0..640]` into XOR-swizzled SMEM (`2,560 B`).
    let x_sh_s = sm_s + OFF_X;
    let sh_weff_s = sm_s + OFF_WEFF;
    let sh_win_s = sm_s + OFF_WIN;
    if tid_u < 160 {
        let base = (tid_u << 2) as usize;
        let (a0, a1, a2, a3) = if ((x as usize) & 15) == 0 {
            ld_cg_v4_f32_sd(x.add(base))
        } else {
            (
                ld_cg_f32_sd(x.add(base)),
                ld_cg_f32_sd(x.add(base + 1)),
                ld_cg_f32_sd(x.add(base + 2)),
                ld_cg_f32_sd(x.add(base + 3)),
            )
        };
        let swz = tid_u ^ ((tid_u >> 3) & 7);
        super::sts_v4_f32_s(x_sh_s + (swz << 4), a0, a1, a2, a3);
    }
    thread::sync_threads();

    // 4. Process `n_tiles` (`2` or `3`) tiles (`40` rows/tile = `5` rows/warp across `8` warps) with Depth=2 `LDG.256`.
    let mut j = 0u32;
    while j < n_tiles {
        let tile_t = tile_0 + j;
        if j == 0 && n_tiles > 2 {
            let mut pk2 = 0u32;
            while pk2 < 5 {
                prefetch_mxfp8_row_640_l2(
                    w,
                    sc,
                    ((tile_0 + 2) * 40 + (pk2 << 3) + warp) as usize,
                    lane,
                );
                pk2 += 1;
            }
        }
        let row_base = tile_t * 40;
        let mut row_cur = (row_base + warp) as usize;
        let (mut cw_cur, mut sc_cur) = if j == 0 {
            (cw_init, sc_init)
        } else {
            load_mxfp8_row_640_v8(w, sc, row_cur, lane, w32_ok, sc4_ok)
        };
        let mut k = 1u32;
        while k < 5 {
            let row_nxt = (row_base + (k << 3) + warp) as usize;
            let (cw_nxt, sc_nxt) = load_mxfp8_row_640_v8(w, sc, row_nxt, lane, w32_ok, sc4_ok);
            eval_mxfp8_row_640_v8_smem_cg(cw_cur, sc_cur, x_sh_s, out, row_cur, lane, sc4_ok);
            row_cur = row_nxt;
            cw_cur = cw_nxt;
            sc_cur = sc_nxt;
            k += 1;
        }
        eval_mxfp8_row_640_v8_smem_cg(cw_cur, sc_cur, x_sh_s, out, row_cur, lane, sc4_ok);
        thread::sync_threads();

        if tid_u == 0 {
            let slot = nctr.add((S7_F5_KEY_TILE_ARR_SD + tile_t as usize) * 16);
            let old = atom_release_u64_sd(slot, 1);
            let win = if old + 1 == 51 {
                st_relaxed_gpu_u64_sd(slot, 0);
                1u32
            } else {
                0u32
            };
            st_shared_u32_sd(sh_win_s, win);
        }
        thread::sync_threads();
        if ld_shared_u32_sd(sh_win_s) != 0 {
            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            super::fused_st_moe_down::finalize_tile40_s7_f5(
                args_u, wt_u, l_u, tid_u, sh_weff_s, tile_t,
            );
        }
        j += 1;
    }
}

#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    let _ = (cx, l);
    // `COOP_COSCHEDULE == true`: `fused_st_moe_gu::run` executes all 2,560 rows
    // cooperatively via `coop_warp_batch`, and `fused.rs` already executed
    // `thread::sync_threads()` before this call.
}

const SB: usize = super::fused::P_MOE_SHDOWN as usize * ARG_STRIDE;
const _: () = assert!(
    SB == 63 * ARG_STRIDE && SB != ARG_BASE,
    "moe_shdown prefill: the window base collapsed onto the decode window"
);
const S_X: usize = SB + 0;
const S_OUT: usize = SB + 1;
const S_M: usize = SB + 2;
const S_K: usize = SB + 3;
const S_ROWS: usize = SB + 4;
const S_XROW: usize = SB + 5;
const S_OUTROW: usize = SB + 6;
/// Wide-`W` (`WIDE_W_ABI_CONTRACT.md` §2.2, SID 63 `+7..=9`):
/// pre-quantized `b.sh_e4m3`/`b.sh_sc` from `P_MOE_GATEUP` and `SD_FLAGS` (bit 0 = `wide_tc_sk1`).
const S_X_E4M3: usize = SB + 7;
const S_X_SC: usize = SB + 8;
const S_SD_FLAGS: usize = SB + 9;
const _: () = assert!(
    S_X == 4032
        && S_OUT == S_X + 1
        && S_M == S_X + 2
        && S_K == S_X + 3
        && S_ROWS == S_X + 4
        && S_XROW == S_X + 5
        && S_OUTROW == S_X + 6
        && S_SD_FLAGS == S_X + 9,
    "moe_shdown prefill: the read words must stay 4032..=4041"
);
const LEGACY_PRE_ROWS: usize = 16;
const WIDE_W_MAX: usize = 2048;
const SG_WORDS: usize = LEGACY_PRE_ROWS * SD_WARPS;
const _: () = assert!(
    LEGACY_PRE_ROWS == 16
        && SG_WORDS == 64
        && SH_BASE + 16 + SG_WORDS <= super::fused_st_moe_gu::SH_F32
);


#[inline(always)]
unsafe fn quant_k32_b_sh(
    xp_row: *const f32,
    tok_live: bool,
    k0: usize,
    crow: usize,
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

/// Executes one `m16`-tile x `k_slice` MMA pass for `moe_shdown` (`1x` weight read
/// across `rows <= 16`; direct write if `s_k == 1`, else `d_dense_part` atomic fold).
#[inline(always)]
unsafe fn shdown_mma_tile_slice(
    args_u: u64,
    dt_u: u64,
    w: *const u8,
    sc: *const u8,
    m_u: u32,
    kk_u: u32,
    xrow_u: u32,
    rows_u: u32,
    tile_u: u32,
    k_start: u32,
    k_slice: u32,
    s_u: u32,
    s_k_u: u32,
    lane: u32,
) {
    let mut args_u = args_u;
    let mut dt_u = dt_u;
    let mut m_u = m_u;
    let mut rows_u = rows_u;
    let mut tile_u = tile_u;
    let mut s_k_u = s_k_u;
    let mut lane = lane;
    let groups = kk_u / 32;
    let rr = lane >> 2;
    let q = lane & 3;
    let crow = q * 4;
    let row0 = tile_u * 16;
    let r0 = row0 + rr;
    let r1 = r0 + 8;

    let sfa_rr = ((lane & 1) << 3) | (lane >> 2);
    let sfa_lo = sfa_rr & 15;
    let sfa_hi = if sfa_lo + 4 < 16 { sfa_lo + 4 } else { sfa_lo };
    let r_sfa0 = row0 + sfa_lo;
    let r_sfa1 = row0 + sfa_hi;
    let xrow_bytes = (xrow_u as u64) * 4;

    {
        let mut tok_base = 0u32;
        while tok_base < rows_u {
            let tc = tok_base + rr;
            let live = tc < rows_u;
            let xp = if live {
                (*((args_u + S_X as u64 * 8) as *const u64) + tc as u64 * xrow_bytes) as *const f32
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
                let g = k_cur / 32;
                let (u0, u1, u2, u3) =
                    super::w_ldg_v4(w.add((r0 * kk_u + k_cur + q * 16) as usize) as *const u32);
                let (v0, v1, v2, v3) =
                    super::w_ldg_v4(w.add((r1 * kk_u + k_cur + q * 16) as usize) as *const u32);
                let (w0, w1, w2, w3) = quad_transpose_4x4(u0, u1, u2, u3, lane);
                let (z0, z1, z2, z3) = quad_transpose_4x4(v0, v1, v2, v3, lane);
                let sfa0 = (ld_wt_u8(sc.add((r_sfa0 * groups + g) as usize)) as u32)
                    | ((ld_wt_u8(sc.add((r_sfa1 * groups + g) as usize)) as u32) << 8);
                let (b0_a, b1_a, sfb_a) = quant_k32_b_sh(xp, live, k_cur as usize, crow as usize);
                super::mma_m16n8k32_e4m3(
                    &mut d0, &mut d1, &mut d2, &mut d3, w0, z0, w1, z1, b0_a, b1_a, sfa0, sfb_a,
                );
                let sfa1 = (ld_wt_u8(sc.add((r_sfa0 * groups + g + 1) as usize)) as u32)
                    | ((ld_wt_u8(sc.add((r_sfa1 * groups + g + 1) as usize)) as u32) << 8);
                let (b0_b, b1_b, sfb_b) =
                    quant_k32_b_sh(xp, live, (k_cur + 32) as usize, crow as usize);
                super::mma_m16n8k32_e4m3(
                    &mut d0, &mut d1, &mut d2, &mut d3, w2, z2, w3, z3, b0_b, b1_b, sfa1, sfb_b,
                );
                k_cur += 64;
            }
            ptx_asm!(
                "",
                inout("+l") args_u,
                inout("+l") dt_u,
                inout("+f") d0,
                inout("+f") d1,
                inout("+f") d2,
                inout("+f") d3,
                clobber("memory"),
            );
            let t0 = tok_base + q * 2;
            let t1 = t0 + 1;
            if s_k_u == 1 {
                let outrow_bytes = *((args_u + S_OUTROW as u64 * 8) as *const u64) * 4;
                if t0 < rows_u {
                    let out0 = (*((args_u + S_OUT as u64 * 8) as *const u64)
                        + t0 as u64 * outrow_bytes) as *mut f32;
                    *out0.add(r0 as usize) = d0;
                    *out0.add(r1 as usize) = d2;
                }
                if t1 < rows_u {
                    let out1 = (*((args_u + S_OUT as u64 * 8) as *const u64)
                        + t1 as u64 * outrow_bytes) as *mut f32;
                    *out1.add(r0 as usize) = d1;
                    *out1.add(r1 as usize) = d3;
                }
            } else {
                let part_base = *((dt_u as *const u64).add(super::MG_D_DENSE_PART)) as *mut f32;
                if t0 < rows_u {
                    ptx_asm!(
                        "st.global.f32 [%0], %1;",
                        in("l") part_base.add(((t0 * m_u + r0) * s_k_u + s_u) as usize),
                        in("f") d0
                    );
                    ptx_asm!(
                        "st.global.f32 [%0], %1;",
                        in("l") part_base.add(((t0 * m_u + r1) * s_k_u + s_u) as usize),
                        in("f") d2
                    );
                }
                if t1 < rows_u {
                    ptx_asm!(
                        "st.global.f32 [%0], %1;",
                        in("l") part_base.add(((t1 * m_u + r0) * s_k_u + s_u) as usize),
                        in("f") d1
                    );
                    ptx_asm!(
                        "st.global.f32 [%0], %1;",
                        in("l") part_base.add(((t1 * m_u + r1) * s_k_u + s_u) as usize),
                        in("f") d3
                    );
                }
            }
            tok_base += 8;
        }
        if s_k_u == 1 {
            return;
        }
    }

    // All-lane release fence before lane 0 bumps the tile counter, then acquire fence
    // on the winning warp before lanes 0..15 reduce `part_base`.
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") dt_u,
        inout("+r") m_u,
        inout("+r") rows_u,
        inout("+r") tile_u,
        inout("+r") s_k_u,
        inout("+r") lane,
        clobber("memory"),
    );
    let part_base = *((dt_u as *const u64).add(super::MG_D_DENSE_PART)) as *mut f32;
    let ctr_base = part_base.add(1_638_400) as *mut u32;
    ptx_asm!("fence.acq_rel.gpu;", clobber("memory"));
    let _ = shfl_idx_u32(0, 0);
    let c_ptr = ctr_base.add((tile_u * 16) as usize);
    let ticket_local = if lane == 0 {
        let old: u32;
        ptx_asm!(
            "atom.relaxed.gpu.global.add.u32 %0, [%1], 1;",
            out("=r") old, in("l") c_ptr, clobber("memory"),
        );
        old
    } else {
        0u32
    };
    let ticket = shfl_idx_u32(ticket_local, 0);
    if ticket == s_k_u - 1 {
        ptx_asm!("fence.acq_rel.gpu;", clobber("memory"));
        if lane == 0 {
            ptx_asm!("st.global.b32 [%0], 0;", in("l") c_ptr, clobber("memory"));
        }
        if lane < 16 {
            let row0 = tile_u * 16;
            let r = row0 + lane;
            let outrow_bytes = *((args_u + S_OUTROW as u64 * 8) as *const u64) * 4;
            let mut tok = 0u32;
            while tok < rows_u {
                let p = part_base.add(((tok * m_u + r) * s_k_u) as usize);
                let mut acc = 0.0f32;
                let mut sp = 0u32;
                while sp < s_k_u {
                    let v: f32;
                    ptx_asm!("ld.global.f32 %0, [%1];", out("=f") v, in("l") p.add(sp as usize));
                    acc += v;
                    sp += 1;
                }
                let out_tok = (*((args_u + S_OUT as u64 * 8) as *const u64)
                    + tok as u64 * outrow_bytes) as *mut f32;
                *out_tok.add(r as usize) = acc;
                tok += 1;
            }
        }
    }
}

/// Stage-4 weight-once `batch8` MXFP8 FP32-`x` kernel for `VERIFY_W = 8` (`rows <= 8`, `k == 640`):
/// aligned to Decode's exact 20-active-lane `w_ldg_v8` (`LDG.256`, `1` load vs `2` `w_ldg_v4`) +
/// packed `u32` scale + `dot4_f32_exact` + `(d_even + d_odd) * scl` (`warp_mxfp8_row_640_v8_smem`),
/// reusing each `w_ldg_v8` across `M <= 8` rows (`0` SMEM, `0` CTA barriers, `0`-ULP `Plain == Spec`).
#[inline(always)]
unsafe fn warp_mxfp8_row_640_batch8(
    args_u: u64,
    w: *const u8,
    sc: *const u8,
    xrow_u: u32,
    rows_u: u32,
    row_u: u32,
    lane_u: u32,
) {
    let wrow = w.add((row_u as usize) * 640);
    let srow = sc.add((row_u as usize) * 20);
    let w32_ok = ((w as usize) & 31) == 0;
    let sc4_ok = ((sc as usize) & 3) == 0;
    let sc_pack = if sc4_ok {
        if lane_u < 5 {
            ld_wt_u32_nc((srow as *const u32).add(lane_u as usize))
        } else {
            0u32
        }
    } else if lane_u < 20 {
        ld_wt_u8(srow.add(lane_u as usize)) as u32
    } else {
        0u32
    };
    let sb = if sc4_ok {
        let word = shfl_idx_u32(sc_pack, lane_u >> 2);
        ((word >> ((lane_u & 3) * 8)) & 0xFF) as u8
    } else {
        sc_pack as u8
    };

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let mut acc4 = 0.0f32;
    let mut acc5 = 0.0f32;
    let mut acc6 = 0.0f32;
    let mut acc7 = 0.0f32;
    let mut cw4 = 0u32;
    let mut cw5 = 0u32;
    let mut cw6 = 0u32;
    let mut cw7 = 0u32;
    let mut scl = 0.0f32;

    // Single `LDG.256` (`lane < 20` x `32 B` = `640 B`) + even half `d_even` (`cw.0..cw.3`).
    if lane_u < 20 {
        let c0 = (lane_u * 32) as usize;
        let wp = wrow.add(c0);
        let cw = if w32_ok {
            super::w_ldg_v8(wp as *const u32)
        } else {
            let (a0, a1, a2, a3) = super::w_ldg_v4(wp as *const u32);
            let (a4, a5, a6, a7) = super::w_ldg_v4(wp.add(16) as *const u32);
            (a0, a1, a2, a3, a4, a5, a6, a7)
        };
        cw4 = cw.4;
        cw5 = cw.5;
        cw6 = cw.6;
        cw7 = cw.7;
        scl = mxfp8_scale_branchless(sb);

        let xrow_bytes = (xrow_u as u64) * 4;
        let cx = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let (f0, f1, f2, f3) = shdown_e4m3x4_to_f32x4_hw(cw.0);
        let (f4, f5, f6, f7) = shdown_e4m3x4_to_f32x4_hw(cw.1);
        let (f8, f9, f10, f11) = shdown_e4m3x4_to_f32x4_hw(cw.2);
        let (f12, f13, f14, f15) = shdown_e4m3x4_to_f32x4_hw(cw.3);

        macro_rules! even_tok {
            ($acc:ident, $r:expr) => {{
                if ($r as u32) < rows_u {
                    let xr = cx.ap_row::<f32>(S_X, $r as u32, xrow_bytes) as *const f32;
                    let xa0 = super::ld_v4_f32(xr.add(c0));
                    let q0 = dot4_f32_exact(f0, f1, f2, f3, xa0.0, xa0.1, xa0.2, xa0.3);
                    let xa1 = super::ld_v4_f32(xr.add(c0 + 4));
                    let q1 = dot4_f32_exact(f4, f5, f6, f7, xa1.0, xa1.1, xa1.2, xa1.3);
                    let xa2 = super::ld_v4_f32(xr.add(c0 + 8));
                    let q2 = dot4_f32_exact(f8, f9, f10, f11, xa2.0, xa2.1, xa2.2, xa2.3);
                    let xa3 = super::ld_v4_f32(xr.add(c0 + 12));
                    let q3 = dot4_f32_exact(f12, f13, f14, f15, xa3.0, xa3.1, xa3.2, xa3.3);
                    $acc = ((q0 + q1) + q2) + q3;
                }
            }};
        }
        even_tok!(acc0, 0);
        even_tok!(acc1, 1);
        even_tok!(acc2, 2);
        even_tok!(acc3, 3);
        even_tok!(acc4, 4);
        even_tok!(acc5, 5);
        even_tok!(acc6, 6);
        even_tok!(acc7, 7);
    }

    let mut args_u = args_u;
    let mut xrow_u2 = xrow_u;
    let mut rows_u2 = rows_u;
    let mut row_u2 = row_u;
    let mut lane_u2 = lane_u;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") xrow_u2,
        inout("+r") rows_u2,
        inout("+r") row_u2,
        inout("+r") lane_u2,
        inout("+r") cw4,
        inout("+r") cw5,
        inout("+r") cw6,
        inout("+r") cw7,
        inout("+f") scl,
        inout("+f") acc0,
        inout("+f") acc1,
        inout("+f") acc2,
        inout("+f") acc3,
        inout("+f") acc4,
        inout("+f") acc5,
        inout("+f") acc6,
        inout("+f") acc7,
        clobber("memory"),
    );

    // Odd half `d_odd` (`cw4..cw7`) and final `(d_even + d_odd) * scl` (0 extra global weight loads).
    if lane_u2 < 20 {
        let cx1 = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let xrow_bytes1 = (xrow_u2 as u64) * 4;
        let c1 = (lane_u2 * 32 + 16) as usize;
        let (e0, e1, e2, e3) = shdown_e4m3x4_to_f32x4_hw(cw4);
        let (e4, e5, e6, e7) = shdown_e4m3x4_to_f32x4_hw(cw5);
        let (e8, e9, e10, e11) = shdown_e4m3x4_to_f32x4_hw(cw6);
        let (e12, e13, e14, e15) = shdown_e4m3x4_to_f32x4_hw(cw7);

        macro_rules! odd_tok {
            ($acc:ident, $r:expr) => {{
                if ($r as u32) < rows_u2 {
                    let xr = cx1.ap_row::<f32>(S_X, $r as u32, xrow_bytes1) as *const f32;
                    let xb0 = super::ld_v4_f32(xr.add(c1));
                    let p0 = dot4_f32_exact(e0, e1, e2, e3, xb0.0, xb0.1, xb0.2, xb0.3);
                    let xb1 = super::ld_v4_f32(xr.add(c1 + 4));
                    let p1 = dot4_f32_exact(e4, e5, e6, e7, xb1.0, xb1.1, xb1.2, xb1.3);
                    let xb2 = super::ld_v4_f32(xr.add(c1 + 8));
                    let p2 = dot4_f32_exact(e8, e9, e10, e11, xb2.0, xb2.1, xb2.2, xb2.3);
                    let xb3 = super::ld_v4_f32(xr.add(c1 + 12));
                    let p3 = dot4_f32_exact(e12, e13, e14, e15, xb3.0, xb3.1, xb3.2, xb3.3);
                    let d_odd = ((p0 + p1) + p2) + p3;
                    $acc = ($acc + d_odd) * scl;
                }
            }};
        }
        odd_tok!(acc0, 0);
        odd_tok!(acc1, 1);
        odd_tok!(acc2, 2);
        odd_tok!(acc3, 3);
        odd_tok!(acc4, 4);
        odd_tok!(acc5, 5);
        odd_tok!(acc6, 6);
        odd_tok!(acc7, 7);
    }

    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") rows_u2,
        inout("+r") row_u2,
        inout("+r") lane_u2,
        inout("+f") acc0,
        inout("+f") acc1,
        inout("+f") acc2,
        inout("+f") acc3,
        inout("+f") acc4,
        inout("+f") acc5,
        inout("+f") acc6,
        inout("+f") acc7,
        clobber("memory"),
    );

    let cx_out = Ctx {
        bx: 0,
        tid: 0,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    macro_rules! store_tok {
        ($acc:ident, $r:expr) => {{
            if ($r as u32) < rows_u2 {
                let t = warp::reduce_sum_f32($acc);
                if lane_u2 == 0 {
                    let outrow_bytes = cx_out.a64(S_OUTROW) * 4;
                    let out_tok = cx_out.ap_row::<f32>(S_OUT, $r as u32, outrow_bytes);
                    *out_tok.add(row_u2 as usize) = t;
                }
            }
        }};
    }
    store_tok!(acc0, 0);
    store_tok!(acc1, 1);
    store_tok!(acc2, 2);
    store_tok!(acc3, 3);
    store_tok!(acc4, 4);
    store_tok!(acc5, 5);
    store_tok!(acc6, 6);
    store_tok!(acc7, 7);
}

const R_NG_WORD: usize = super::fused::P_MOE_ROUTER as usize * ARG_STRIDE + 22;
const R_LIVE_ROWS_WORD: usize = super::fused::P_MOE_DOWN as usize * ARG_STRIDE + 14;
const B_ROW_META_PTR_WORD: usize = 93 * ARG_STRIDE;
const B_NUM_ROWS_WORD: usize = 93 * ARG_STRIDE + 1;
const V_LIVE_ROWS_DEV_WORD: usize = 94 * ARG_STRIDE + 42;
const SPEC_MODE_FLAGS_WORD: usize = 94 * ARG_STRIDE + 50;
const SPEC_FLAG_EVICT_ADAPTIVE_W: u64 = 1 << 0;
const VERIFY_GU_GX: usize = 40;

const _: () = assert!(
    R_NG_WORD == 3734
        && R_LIVE_ROWS_WORD == 3854
        && B_ROW_META_PTR_WORD == 5952
        && B_NUM_ROWS_WORD == 5953
        && V_LIVE_ROWS_DEV_WORD == 6058
        && SPEC_MODE_FLAGS_WORD == 6066
        && GRID.0 == 2560
        && GRID.0 % 8 == 0
);

/// Effective active row count for `shdown_batch8_verify` (`1..=rows_u`), matching
/// `fused_st_moe_router::eff_live_rows` and `moe_router_sh::moe_eff_live_rows_guarded`:
/// `B_NUM_ROWS` (`5953`) is ONLY honored while `B_ROW_META_PTR` (`5952`) != 0.
#[inline(always)]
unsafe fn shdown_eff_live_rows(args_u: u64, rows_u: u32) -> u32 {
    if *((args_u + B_ROW_META_PTR_WORD as u64 * 8) as *const u64) != 0 {
        let b_rows = *((args_u + B_NUM_ROWS_WORD as u64 * 8) as *const u64) as u32;
        if b_rows > 0 && b_rows <= rows_u {
            return b_rows;
        }
    }
    if rows_u <= super::fused::VERIFY_W as u32 {
        let r_live = *((args_u + R_LIVE_ROWS_WORD as u64 * 8) as *const u64) as u32;
        let spec_flags = *((args_u + SPEC_MODE_FLAGS_WORD as u64 * 8) as *const u64);
        if (spec_flags & SPEC_FLAG_EVICT_ADAPTIVE_W) != 0 {
            let mut v_rows = *((args_u + V_LIVE_ROWS_DEV_WORD as u64 * 8) as *const u64) as u32;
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
    }
    rows_u
}

#[inline(always)]
unsafe fn shdown_batch8_verify(
    args_u: u64,
    w: *const u8,
    sc: *const u8,
    m_u: u32,
    xrow_u: u32,
    rows_u: u32,
    bx_u: u32,
    tid_u: u32,
) {
    let mut args_u = args_u;
    let mut r_w = w as u64;
    let mut r_sc = sc as u64;
    let mut m_u = m_u;
    let mut xrow_u = xrow_u;
    let mut rows_u = rows_u;
    let mut bx_u = bx_u;
    let mut tid_u = tid_u;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") r_w,
        inout("+l") r_sc,
        inout("+r") m_u,
        inout("+r") xrow_u,
        inout("+r") rows_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    let w = r_w as *const u8;
    let sc = r_sc as *const u8;
    let warp = tid_u >> 5;
    let lane = tid_u & 31;
    if COOP_VERIFY_COSCHEDULE && m_u == GRID.0 {
        let ng_ptr = *((args_u + R_NG_WORD as u64 * 8) as *const u64) as *const i32;
        let nv_gu = if !ng_ptr.is_null() {
            let ng = *ng_ptr;
            if ng > 0 {
                (ng as usize) * VERIFY_GU_GX
            } else {
                0
            }
        } else {
            0
        };
        let (b0, bn) = coop_window_verify(bx_u as usize, FUSED_CTAS, nv_gu, (m_u as usize) >> 3);
        let bn_u = bn as u32;
        let mut pbi = 1u32;
        while pbi < 4 && pbi < bn_u {
            let prow = (b0 as u32 + pbi) * 8 + warp;
            prefetch_mxfp8_row_640_l2(w, sc, prow as usize, lane);
            pbi += 1;
        }
        let mut bi = 0u32;
        while bi < bn_u {
            if bi + 4 < bn_u {
                let prow = (b0 as u32 + bi + 4) * 8 + warp;
                prefetch_mxfp8_row_640_l2(w, sc, prow as usize, lane);
            }
            let row = (b0 as u32 + bi) * 8 + warp;
            warp_mxfp8_row_640_batch8(args_u, w, sc, xrow_u, rows_u, row, lane);
            bi += 1;
        }
        return;
    }
    let row_stride = (FUSED_CTAS as u32) * 8;
    let mut row = warp * (FUSED_CTAS as u32) + bx_u;
    while row < m_u {
        if row + row_stride < m_u {
            prefetch_mxfp8_row_640_l2(w, sc, (row + row_stride) as usize, lane);
        }
        warp_mxfp8_row_640_batch8(args_u, w, sc, xrow_u, rows_u, row, lane);
        row += row_stride;
    }
}

#[inline(always)]
unsafe fn sts_v2_u64_s_sd(saddr: u32, a: u64, b: u64) {
    ptx_asm!(
        "st.shared.v2.u64 [%0], {%1,%2};",
        in("r") saddr,
        in("l") a,
        in("l") b,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn st_shared_v4_u32_sd(saddr: u32, a: u32, b: u32, c: u32, d: u32) {
    ptx_asm!(
        "st.shared.v4.u32 [%0], {%1,%2,%3,%4};",
        in("r") saddr,
        in("r") a,
        in("r") b,
        in("r") c,
        in("r") d,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn ld_shared_f32_sd(saddr: u32) -> f32 {
    let v: f32;
    ptx_asm!("ld.shared.f32 %0, [%1];", out("=f") v, in("r") saddr);
    v
}

#[inline(always)]
unsafe fn prefetch_l2_sd(p: *const u8) {
    ptx_asm!("prefetch.global.L2 [%0];", in("l") p);
}

#[inline(always)]
unsafe fn prefetch_l2_evict_last_sd(p: *const u8) {
    ptx_asm!("prefetch.global.L2::evict_last [%0];", in("l") p);
}

#[inline(always)]
fn scale_finite_sd(v: f32, inv: f32) -> f32 {
    if v.is_finite() {
        let r = v * inv;
        if r.is_finite() { r } else { 0.0f32 }
    } else {
        0.0f32
    }
}

/// Native Blackwell Tensor Core (`QMMA.SF`) fallback twin of `shdown_batch8_verify_pre`
/// (`160` M16 tiles across `bx in 0..160`, `1x` SMEM MXFP8 quant of `S_X[0..live_u][0..640]`,
/// `5` warps x `2` `LDG.E.256` `k64` waves -> `4` `mma_m16n8k32_e4m3` ops/warp, `10,560 B` Bank 0 SMEM).
#[inline(always)]
unsafe fn shdown_batch8_verify_tc_pre(
    cx: &Ctx,
    args_u: u64,
    w: *const u8,
    sc: *const u8,
    live_u: u32,
    bx_u: u32,
    tid_u: u32,
) {
    if bx_u >= 160 {
        return;
    }
    const OFF_X_E4M3: u32 = 0; // 20 * 8 * 32 B = 5,120 B
    const OFF_X_SC: u32 = 5_120; // 20 * 8 * 1 B = 160 B
    const OFF_SFA: u32 = 5_280; // 5 warps * 32 B = 160 B
    const OFF_W: u32 = 5_440; // 5 warps * 1,024 B = 5,120 B
    const _: () = assert!(
        OFF_X_E4M3 % 16 == 0
            && OFF_W == 5_440
            && OFF_W % 16 == 0
            && 15 + (OFF_W as usize) + 5_120 <= 24_576
            && 15 + (OFF_W as usize) + 5_120 <= super::fused::ARENA_WIRED_MAX * 4
    );

    let sm_s = (shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8) + 15) & !15;
    let x_base = super::arg_u64(args_u, S_X) as *const f32;
    let out_base = super::arg_u64(args_u, S_OUT) as *mut f32;
    let wid = tid_u >> 5;
    let lane = tid_u & 31;
    let r0 = bx_u << 4;

    // 1. 1x MXFP8 quant of `S_X[0..live_u][0..640]` across all 8 warps.
    let h16 = lane >> 4;
    let in16 = lane & 12;
    let total_g = live_u * 20;
    let mut gi = wid;
    while gi < total_g {
        let tok = (gi * 3_277) >> 16; // gi / 20, exact for 0..160
        let g = gi - tok * 20;
        let v = *x_base.add((tok as usize) * 640 + (g as usize) * 32 + lane as usize);
        let av_bits = v.to_bits() & 0x7FFF_FFFF;
        let amax = f32::from_bits(super::redux_max_u32(if av_bits > 0x7F80_0000 {
            0u32
        } else {
            av_bits
        }));
        let sb = super::prompt_mma::pm_ue8m0_for_e4m3(amax);
        let sv = scale_finite_sd(v, super::prompt_mma::pm_ue8m0_inv(sb));
        let nb = warp::shuffle_xor_f32(sv, 1);
        let p2 = super::prompt_mma::pm_cvt_e4m3x2(sv, nb) as u32;
        let p2_hi = shfl_idx_u32(p2, lane ^ 2);
        let swz_h = h16 ^ ((tok >> 2) & 1);
        if (lane & 3) == 0 {
            st_shared_u32_sd(
                sm_s + OFF_X_E4M3 + (g << 8) + (tok << 5) + (swz_h << 4) + in16,
                p2 | (p2_hi << 16),
            );
        }
        if lane == 0 {
            st_shared_u8_sd(sm_s + OFF_X_SC + (g << 3) + tok, sb);
        }
        gi += 8;
    }
    if live_u < 8 {
        if ((tid_u >> 1) & 7) >= live_u {
            let z_off = sm_s + OFF_X_E4M3 + (tid_u << 4);
            st_shared_v4_u32_sd(z_off, 0u32, 0u32, 0u32, 0u32);
            if tid_u < 64 {
                st_shared_v4_u32_sd(z_off + 4_096, 0u32, 0u32, 0u32, 0u32);
            }
        }
        if tid_u < 160 && (tid_u & 7) >= live_u {
            st_shared_u8_sd(sm_s + OFF_X_SC + tid_u, 0u8);
        }
    }
    thread::sync_threads();

    // 2. Warps 0..5 each execute 2 `k64` `LDG.E.256` waves -> 4 `QMMA.SF` ops (`20` k32 groups total).
    let mut d0 = 0.0f32;
    let mut d1 = 0.0f32;
    let mut d2 = 0.0f32;
    let mut d3 = 0.0f32;
    if wid < 5 {
        let r_l = lane >> 1;
        let half_k = lane & 1;
        let g_base = wid << 2;
        let w_row = w.add(((r0 + r_l) as usize) * 640);
        let s_row = sc.add(((r0 + r_l) as usize) * 20);
        let cw0 = super::w_ldg_v4_u64(
            w_row.add(((g_base + half_k) as usize) << 5) as *const u32,
        );
        let sc0 = ld_wt_u8(s_row.add((g_base + half_k) as usize));
        let cw1 = super::w_ldg_v4_u64(
            w_row.add(((g_base + 2 + half_k) as usize) << 5) as *const u32,
        );
        let sc1 = ld_wt_u8(s_row.add((g_base + 2 + half_k) as usize));

        let warp_w_s = sm_s + OFF_W + (wid << 10);
        let warp_sfa_s = sm_s + OFF_SFA + (wid << 5);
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

        macro_rules! eval_sd_k64 {
            ($cw:expr, $scb:expr, $g0:expr) => {{
                let dst = warp_w_s + (half_k << 9) + (r_l << 5);
                sts_v2_u64_s_sd(dst + (w_swz0 << 4), $cw.0, $cw.1);
                sts_v2_u64_s_sd(dst + ((w_swz0 ^ 1) << 4), $cw.2, $cw.3);
                st_shared_u8_sd(warp_sfa_s + (half_k << 4) + r_l, $scb);
                ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
                {
                    let (a0, a1, a2, a3, b0, b1): (u32, u32, u32, u32, u32, u32);
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                        out("=r") a0, out("=r") a1, out("=r") a2, out("=r") a3,
                        in("r") (warp_w_s + a_ld_off),
                    );
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                        out("=r") b0, out("=r") b1,
                        in("r") (sm_s + OFF_X_E4M3 + (($g0) << 8) + b_ld_off),
                    );
                    let sfa = ld_shared_u8_sd(warp_sfa_s + sfa_lo)
                        | (ld_shared_u8_sd(warp_sfa_s + sfa_hi) << 8);
                    let sfb = ld_shared_u8_sd(sm_s + OFF_X_SC + (($g0) << 3) + rr);
                    super::mma_m16n8k32_e4m3(
                        &mut d0, &mut d1, &mut d2, &mut d3, a0, a1, a2, a3, b0, b1, sfa, sfb,
                    );
                }
                {
                    let (a0, a1, a2, a3, b0, b1): (u32, u32, u32, u32, u32, u32);
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                        out("=r") a0, out("=r") a1, out("=r") a2, out("=r") a3,
                        in("r") (warp_w_s + 512 + a_ld_off),
                    );
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                        out("=r") b0, out("=r") b1,
                        in("r") (sm_s + OFF_X_E4M3 + ((($g0) + 1) << 8) + b_ld_off),
                    );
                    let sfa = ld_shared_u8_sd(warp_sfa_s + 16 + sfa_lo)
                        | (ld_shared_u8_sd(warp_sfa_s + 16 + sfa_hi) << 8);
                    let sfb = ld_shared_u8_sd(sm_s + OFF_X_SC + ((($g0) + 1) << 3) + rr);
                    super::mma_m16n8k32_e4m3(
                        &mut d0, &mut d1, &mut d2, &mut d3, a0, a1, a2, a3, b0, b1, sfa, sfb,
                    );
                }
            }};
        }

        eval_sd_k64!(cw0, sc0, g_base);
        ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        eval_sd_k64!(cw1, sc1, g_base + 2);
    }
    thread::sync_threads();

    if wid < 5 {
        let rr = lane >> 2;
        let t0 = (lane & 3) << 1;
        let w_red = sm_s + (wid << 9);
        st_shared_f32_sd(w_red + (((t0 << 4) + rr) << 2), d0);
        st_shared_f32_sd(w_red + (((t0 << 4) + rr + 8) << 2), d2);
        st_shared_f32_sd(w_red + ((((t0 + 1) << 4) + rr) << 2), d1);
        st_shared_f32_sd(w_red + ((((t0 + 1) << 4) + rr + 8) << 2), d3);
    }
    thread::sync_threads();

    if tid_u < (live_u << 4) {
        let tok = tid_u >> 4;
        let row_l = tid_u & 15;
        let off = ((tok << 4) + row_l) << 2;
        let sum = (((ld_shared_f32_sd(sm_s + off)
            + ld_shared_f32_sd(sm_s + 512 + off))
            + ld_shared_f32_sd(sm_s + 1_024 + off))
            + ld_shared_f32_sd(sm_s + 1_536 + off))
            + ld_shared_f32_sd(sm_s + 2_048 + off);
        *out_base.add((tok as usize) * 2_560 + (r0 + row_l) as usize) = sum;
    }
}

#[inline(always)]
unsafe fn shdown_batch8_verify_pre(args_u: u64, wt_u: u64, bx_u: u32, tid_u: u32, l_u: u32) {
    let mut args_u = args_u;
    let mut wt_u = wt_u;
    let mut bx_u = bx_u;
    let mut tid_u = tid_u;
    let mut l_u = l_u;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") wt_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    let cx = Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt: 0,
        wt: wt_u,
        args: args_u,
        aux: 0,
    };
    let wt = wt_u as *const u64;
    let wb = l_u as usize * super::MG_W_STRIDE;
    let w = *wt.add(wb + super::MG_W_SHD_W) as *const u8;
    let sc = *wt.add(wb + super::MG_W_SHD_S) as *const u8;
    let m_u = cx.a64(S_M) as u32;
    let rows_u = shdown_eff_live_rows(args_u, cx.a64(S_ROWS) as u32);
    let xrow_u = cx.a64(S_XROW) as u32;
    let outrow_u = cx.a64(S_OUTROW) as u32;
    let simt_0ulp = (cx.a64(super::fused_st_moe_gateup::P_GU_FLAGS)
        & super::fused_st_moe_gateup::P_GU_FLAG_VERIFY_SIMT_0ULP)
        != 0;
    if !simt_0ulp && m_u == 2_560 && xrow_u == 640 && outrow_u == 2_560 && (((w as usize) & 31) == 0)
    {
        shdown_batch8_verify_tc_pre(&cx, args_u, w, sc, rows_u, bx_u, tid_u);
        return;
    }
    shdown_batch8_verify(args_u, w, sc, m_u, xrow_u, rows_u, bx_u, tid_u);
}

/// Stage-7C Verify MoE `d_moe_nctr` key layout (strictly inside `keys 640..760`):
/// - `641` word `+1`: `V_KEY_SH_GEN` (monotonic `v_gen`)
/// - `644..684`: `40` colblk arrival counters (`target = live_rows * 10 + 1`, self-resetting)
const S7C_V_NCTR_SLOT_SD: usize = super::fused::P_MOE_DOWN as usize * ARG_STRIDE + 9;
const S7C_V_KEY_SH_GEN_SD: usize = 641;
const S7C_V_KEY_TILE_ARR_SD: usize = 644;

const _: () = assert!(
    S7C_V_NCTR_SLOT_SD == 3849
        && S7C_V_KEY_SH_GEN_SD == 641
        && S7C_V_KEY_TILE_ARR_SD == 644
        && (S7C_V_KEY_TILE_ARR_SD + 40) == 684,
    "S7C Verify moe_shdown counter key map mismatch"
);

/// 4-token (`BASE_TOK..BASE_TOK+4`) half-pass of `eval_mxfp8_row_640_v8_smem_batch8_cg`
/// (`8` acc GPRs instead of `16`, exact `((p0+p1)+p2)+p3` + `((p4+p5)+p6)+p7` order = `0`-ULP).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn eval_mxfp8_row_640_quad4_cg<const BASE_TOK: u32, const BASE_OFF: u32>(
    c0: u32,
    c1: u32,
    c2: u32,
    c3: u32,
    c4: u32,
    c5: u32,
    c6: u32,
    c7: u32,
    scl: f32,
    x_sh_s: u32,
    out_base: *mut f32,
    row: usize,
    live_rows: u32,
    lane: u32,
) {
    let mut de0 = 0.0f32;
    let mut de1 = 0.0f32;
    let mut de2 = 0.0f32;
    let mut de3 = 0.0f32;
    let mut do0 = 0.0f32;
    let mut do1 = 0.0f32;
    let mut do2 = 0.0f32;
    let mut do3 = 0.0f32;
    if lane < 20 {
        let v0 = lane << 3;
        let sx = lane & 7;
        macro_rules! init4_q {
            ($wu:expr, $q:expr, $a0:ident, $a1:ident, $a2:ident, $a3:ident) => {{
                let (f0, f1, f2, f3) = shdown_e4m3x4_to_f32x4_hw($wu);
                let off_s = ((v0 + $q) ^ sx) << 4;
                let (x0, x1, x2, x3) = super::lds_v4_f32_s(x_sh_s + BASE_OFF + off_s);
                $a0 = dot4_f32_exact(f0, f1, f2, f3, x0, x1, x2, x3);
                if live_rows > BASE_TOK + 1 {
                    let (x0, x1, x2, x3) =
                        super::lds_v4_f32_s(x_sh_s + (BASE_OFF + 2_560) + off_s);
                    $a1 = dot4_f32_exact(f0, f1, f2, f3, x0, x1, x2, x3);
                }
                if live_rows > BASE_TOK + 2 {
                    let (x0, x1, x2, x3) =
                        super::lds_v4_f32_s(x_sh_s + (BASE_OFF + 5_120) + off_s);
                    $a2 = dot4_f32_exact(f0, f1, f2, f3, x0, x1, x2, x3);
                }
                if live_rows > BASE_TOK + 3 {
                    let (x0, x1, x2, x3) =
                        super::lds_v4_f32_s(x_sh_s + (BASE_OFF + 7_680) + off_s);
                    $a3 = dot4_f32_exact(f0, f1, f2, f3, x0, x1, x2, x3);
                }
            }};
        }
        macro_rules! add4_q {
            ($wu:expr, $q:expr, $a0:ident, $a1:ident, $a2:ident, $a3:ident) => {{
                let (f0, f1, f2, f3) = shdown_e4m3x4_to_f32x4_hw($wu);
                let off_s = ((v0 + $q) ^ sx) << 4;
                let (x0, x1, x2, x3) = super::lds_v4_f32_s(x_sh_s + BASE_OFF + off_s);
                $a0 = $a0 + dot4_f32_exact(f0, f1, f2, f3, x0, x1, x2, x3);
                if live_rows > BASE_TOK + 1 {
                    let (x0, x1, x2, x3) =
                        super::lds_v4_f32_s(x_sh_s + (BASE_OFF + 2_560) + off_s);
                    $a1 = $a1 + dot4_f32_exact(f0, f1, f2, f3, x0, x1, x2, x3);
                }
                if live_rows > BASE_TOK + 2 {
                    let (x0, x1, x2, x3) =
                        super::lds_v4_f32_s(x_sh_s + (BASE_OFF + 5_120) + off_s);
                    $a2 = $a2 + dot4_f32_exact(f0, f1, f2, f3, x0, x1, x2, x3);
                }
                if live_rows > BASE_TOK + 3 {
                    let (x0, x1, x2, x3) =
                        super::lds_v4_f32_s(x_sh_s + (BASE_OFF + 7_680) + off_s);
                    $a3 = $a3 + dot4_f32_exact(f0, f1, f2, f3, x0, x1, x2, x3);
                }
            }};
        }
        init4_q!(c0, 0, de0, de1, de2, de3);
        add4_q!(c1, 1, de0, de1, de2, de3);
        add4_q!(c2, 2, de0, de1, de2, de3);
        add4_q!(c3, 3, de0, de1, de2, de3);
        init4_q!(c4, 4, do0, do1, do2, do3);
        add4_q!(c5, 5, do0, do1, do2, do3);
        add4_q!(c6, 6, do0, do1, do2, do3);
        add4_q!(c7, 7, do0, do1, do2, do3);
    }
    macro_rules! red_store_q {
        ($de:ident, $do_:ident, $tok:expr) => {{
            if ($tok as u32) < live_rows {
                let acc = if lane < 20 { ($de + $do_) * scl } else { 0.0f32 };
                let t = warp::reduce_sum_f32(acc);
                if lane == 0 {
                    st_cg_f32_sd(out_base.add(($tok as usize) * 2_560 + row), t);
                }
            }
        }};
    }
    red_store_q!(de0, do0, BASE_TOK + 0);
    red_store_q!(de1, do1, BASE_TOK + 1);
    red_store_q!(de2, do2, BASE_TOK + 2);
    red_store_q!(de3, do3, BASE_TOK + 3);
}

/// Coherent `st.global.cg.f32` multi-row (`live_rows <= 8`) twin of `eval_mxfp8_row_640_v8_smem_cg`:
/// splits tokens into two register-disjoint 4-token passes (`0..4` then `4..8`, `8` acc GPRs
/// peak instead of `16`, `-8` GPRs -> `0 B` spill in `fused_spec_round` under `(256, 2)`) while
/// preserving exact `((p0+p1)+p2)+p3` + `((p4+p5)+p6)+p7` order = `0`-ULP `Plain == Spec`.
#[inline(always)]
unsafe fn eval_mxfp8_row_640_v8_smem_batch8_cg(
    cw: (u32, u32, u32, u32, u32, u32, u32, u32),
    sc_pack: u32,
    mut x_sh_s: u32,
    out_base: *mut f32,
    row: usize,
    mut live_rows: u32,
    mut lane: u32,
    sc4_ok: bool,
) {
    let (mut c0, mut c1, mut c2, mut c3, mut c4, mut c5, mut c6, mut c7) = cw;
    let sb = if sc4_ok {
        let word = shfl_idx_u32(sc_pack, lane >> 2);
        ((word >> ((lane & 3) * 8)) & 0xFF) as u8
    } else {
        sc_pack as u8
    };
    let mut scl = if lane < 20 {
        mxfp8_scale_branchless(sb)
    } else {
        0.0f32
    };
    eval_mxfp8_row_640_quad4_cg::<0, 0>(
        c0, c1, c2, c3, c4, c5, c6, c7, scl, x_sh_s, out_base, row, live_rows, lane,
    );
    if live_rows > 4 {
        let mut out_u = out_base as u64;
        let mut row_u = row as u32;
        ptx_asm!(
            "",
            inout("+r") c0,
            inout("+r") c1,
            inout("+r") c2,
            inout("+r") c3,
            inout("+r") c4,
            inout("+r") c5,
            inout("+r") c6,
            inout("+r") c7,
            inout("+f") scl,
            inout("+r") x_sh_s,
            inout("+l") out_u,
            inout("+r") row_u,
            inout("+r") live_rows,
            inout("+r") lane,
            clobber("memory"),
        );
        eval_mxfp8_row_640_quad4_cg::<4, 10_240>(
            c0,
            c1,
            c2,
            c3,
            c4,
            c5,
            c6,
            c7,
            scl,
            x_sh_s,
            out_u as *mut f32,
            row_u as usize,
            live_rows,
            lane,
        );
    }
}

/// Native Blackwell Tensor Core (`QMMA.SF`) 80-CTA twin of `run_s7c_verify_shdown_20` (default ON
/// when `P_GU_FLAGS & P_GU_FLAG_VERIFY_SIMT_0ULP == 0`, multi-row verify/batch `live_u in 1..=16`):
/// - `sd_half in 0..80` (`colblk = sd_half >> 1`, `half32 = sd_half & 1`, `32` rows = `2` M16
///   tiles/CTA over full `K=640`, `21,120 B/CTA` = `2x` faster Phase 2a, `0` cross-CTA partials).
/// - Pre-issues opening `LDG.E.256` `k64` wave (`g_q + 0,1`) + full 16-row L2 weight/scale
///   prefetches for tail K-groups `g_q + 2,3,4` BEFORE tight relaxed spin on `V_KEY_SH_GEN == v_gen`.
/// - Quantizes `S_X[0..live_u][0..640]` ONCE into Bank 0 SMEM (`<= 10,560 B`: `lo8` at `[0..5,120)`
///   and `hi8` at `[5,120..10,240)`).
/// - All `8` warps (`2` M16 tiles x `4` K-quarters = `5` `k32` groups/warp) load `w_shd` ONCE via
///   Depth=2 Bank-1 ping-pong (`16,384 B`) and `ldmatrix` ONCE per `k32`, issuing `mma_m16n8k32_e4m3`
///   for `lo8` (`0..8`) and (when `live_u > 8`) `hi8` (`8..live_u`) (`8` acc GPRs total).
/// - Sums the 4 K-quarters in Bank 0 (`<= 8,192 B`), writes `S_OUT[0..live_u][row_base..+32]` via
///   `.cg`, and bumps `V_KEY_TILE_ARR[colblk]` (`finalize_colblk64_s7c_verify` on `live_u * 10 + 2`).
#[inline(always)]
unsafe fn run_s7c_verify_shdown_20_tc<const MAX_M: u32>(
    cx: &Ctx,
    args_u: u64,
    wt_u: u64,
    l_u: u32,
    sd_half: u32,
    tid_u: u32,
    live_u: u32,
    gen_u: u64,
    sm_s: u32,
) {
    const OFF_X_E4M3: u32 = 0; // 2 halves * 20 * 8 * 32 B = 10,240 B (`lo8`: 0..5,120, `hi8`: 5,120..10,240)
    const OFF_X_SC: u32 = 10_240; // 2 halves * 20 * 8 * 1 B = 320 B (`lo8`: +0..160, `hi8`: +160..320)
    const OFF_SFA: u32 = 10_560; // 2 ping-pong * 8 warps * 32 B = 512 B
    const OFF_RED: u32 = 11_072; // 2 halves * 4 k_q * 8 tok * 32 rows * 4 B = 8,192 B
    const OFF_WIN: u32 = 20_480; // 4 B winner flag
    const _: () = assert!(
        OFF_X_E4M3 % 16 == 0
            && OFF_X_SC == 10_240
            && OFF_SFA == 10_560
            && OFF_RED == 11_072
            && OFF_RED % 16 == 0
            && OFF_RED + 8_192 <= OFF_WIN
            && 15 + (OFF_WIN as usize) + 4 <= 24_576
            && 15 + (OFF_WIN as usize) + 4 <= super::fused::ARENA_WIRED_MAX * 4
            && 2 * 8 * 1_024 <= 24_576,
        "S7C Verify TC shdown SMEM exceeded 24,576 B per-bank budget"
    );

    let ext_s = shared::cvta_generic_to_shared_u32(cx.sh_ext_u8(0) as *const u8);
    let wt = wt_u as *const u64;
    let wb = (l_u as usize) * super::MG_W_STRIDE;
    let w = *wt.add(wb + super::MG_W_SHD_W) as *const u8;
    let sc = *wt.add(wb + super::MG_W_SHD_S) as *const u8;

    let colblk = sd_half >> 1;
    let half32 = sd_half & 1;
    let row_base = (colblk << 6) + (half32 << 5);
    let wid = tid_u >> 5;
    let lane = tid_u & 31;
    let m_tile = wid & 1;
    let k_q = wid >> 1;
    let r0 = row_base + (m_tile << 4);
    let r_l = lane >> 1;
    let half_k = lane & 1;
    let g_q = k_q * 5;
    let w_row = w.add(((r0 + r_l) as usize) * 640);
    let s_row = sc.add(((r0 + r_l) as usize) * 20);

    // 1. Pre-issue opening `step = 0` (`LDG.E.256`, `g_q + 0,1`) + full 16-row L2 weight/scale
    //    prefetches for tail K-groups `g_q + 2, 3, 4` (`w_row` stride is `640 B`, so every `r_l`
    //    needs its own L2 prefetch line).
    let mut cw_cur = super::w_ldg_v4_u64_l2ef(
        w_row.add(((g_q + half_k) as usize) << 5) as *const u32,
    );
    let mut sc_cur = ld_wt_u8(s_row.add((g_q + half_k) as usize));
    {
        let pg1 = g_q + 2 + half_k;
        prefetch_l2_sd(w_row.add((pg1 as usize) << 5));
        prefetch_l2_sd(s_row.add(pg1 as usize));
        if half_k == 0 {
            let pg2 = g_q + 4;
            prefetch_l2_sd(w_row.add((pg2 as usize) << 5));
            prefetch_l2_sd(s_row.add(pg2 as usize));
        }
    }

    // 2. Wait for all Track-B CTAs (`V_KEY_SH_GEN == v_gen`), then CTA-wide acquire.
    //    Reload `nctr` locally inside `tid_u == 0` so it never occupies GPRs across Phase 1/4.
    if tid_u == 0 {
        let mut a_w = args_u;
        ptx_asm!("", inout("+l") a_w, clobber("memory"));
        let nctr_w = super::arg_u64(a_w, S7C_V_NCTR_SLOT_SD) as *const u64;
        let sh_gen_p = nctr_w.add(S7C_V_KEY_SH_GEN_SD * 16 + 1);
        while super::ld_relaxed_gpu_u64(sh_gen_p) != gen_u {}
    }
    ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));

    // 3. 1x MXFP8 quant of `S_X[0..live_u][0..640]` into Bank 0 SMEM (`<= 10,560 B`), skipping dead rows.
    {
        let x_base = super::arg_u64(args_u, S_X) as *const f32;
        let h16 = lane >> 4;
        let in16 = lane & 12;
        let total_g = live_u * 20;
        let mut gi = wid;
        while gi < total_g {
            let tok = (gi * 3_277) >> 16; // gi / 20, exact for 0..16,399 (>> 320)
            let g = gi - tok * 20;
            let ht = if MAX_M > 8 { tok >> 3 } else { 0u32 };
            let t8 = if MAX_M > 8 { tok & 7 } else { tok };
            let v = *x_base.add((tok as usize) * 640 + (g as usize) * 32 + lane as usize);
            let av_bits = v.to_bits() & 0x7FFF_FFFF;
            let amax = f32::from_bits(super::redux_max_u32(if av_bits > 0x7F80_0000 {
                0u32
            } else {
                av_bits
            }));
            let sb = super::prompt_mma::pm_ue8m0_for_e4m3(amax);
            let sv = scale_finite_sd(v, super::prompt_mma::pm_ue8m0_inv(sb));
            let nb = warp::shuffle_xor_f32(sv, 1);
            let p2 = super::prompt_mma::pm_cvt_e4m3x2(sv, nb) as u32;
            let p2_hi = shfl_idx_u32(p2, lane ^ 2);
            let swz_h = h16 ^ ((t8 >> 2) & 1);
            if (lane & 3) == 0 {
                st_shared_u32_sd(
                    sm_s + OFF_X_E4M3 + ht * 5_120 + (g << 8) + (t8 << 5) + (swz_h << 4) + in16,
                    p2 | (p2_hi << 16),
                );
            }
            if lane == 0 {
                st_shared_u8_sd(sm_s + OFF_X_SC + ht * 160 + (g << 3) + t8, sb);
            }
            gi += 8;
        }
    }
    if live_u < 8 {
        // Vectorized 16 B (`st.shared.v4.u32`) dead-row zeroing for `lo8`:
        if ((tid_u >> 1) & 7) >= live_u {
            let z_off = sm_s + OFF_X_E4M3 + (tid_u << 4);
            st_shared_v4_u32_sd(z_off, 0u32, 0u32, 0u32, 0u32);
            if tid_u < 64 {
                st_shared_v4_u32_sd(z_off + 4_096, 0u32, 0u32, 0u32, 0u32);
            }
        }
        if tid_u < 160 && (tid_u & 7) >= live_u {
            st_shared_u8_sd(sm_s + OFF_X_SC + tid_u, 0u8);
        }
    } else if MAX_M > 8 && live_u > 8 && live_u < 16 {
        // Vectorized 16 B dead-row zeroing for `hi8` (`t8 in (live_u - 8)..8`):
        let hi_live = live_u - 8;
        if ((tid_u >> 1) & 7) >= hi_live {
            let z_off = sm_s + OFF_X_E4M3 + 5_120 + (tid_u << 4);
            st_shared_v4_u32_sd(z_off, 0u32, 0u32, 0u32, 0u32);
            if tid_u < 64 {
                st_shared_v4_u32_sd(z_off + 4_096, 0u32, 0u32, 0u32, 0u32);
            }
        }
        if tid_u < 160 && (tid_u & 7) >= hi_live {
            st_shared_u8_sd(sm_s + OFF_X_SC + 160 + tid_u, 0u8);
        }
    }
    thread::sync_threads();

    // 4. Depth=2 software-pipelined 2 x `k64` + 1 x `k32` `LDG.E.256` -> weight-once `QMMA.SF`.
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

    let mut d0 = 0.0f32;
    let mut d1 = 0.0f32;
    let mut d2 = 0.0f32;
    let mut d3 = 0.0f32;
    let mut d4 = 0.0f32;
    let mut d5 = 0.0f32;
    let mut d6 = 0.0f32;
    let mut d7 = 0.0f32;

    macro_rules! eval_sd_k32 {
        ($w_addr:expr, $sfa_base:expr, $g_idx:expr) => {{
            let (a0, a1, a2, a3, b0, b1): (u32, u32, u32, u32, u32, u32);
            ptx_asm!(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                out("=r") a0, out("=r") a1, out("=r") a2, out("=r") a3,
                in("r") ($w_addr),
            );
            ptx_asm!(
                "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                out("=r") b0, out("=r") b1,
                in("r") (sm_s + OFF_X_E4M3 + (($g_idx) << 8) + b_ld_off),
            );
            let sfa = ld_shared_u8_sd(($sfa_base) + sfa_lo)
                | (ld_shared_u8_sd(($sfa_base) + sfa_hi) << 8);
            let sfb = ld_shared_u8_sd(sm_s + OFF_X_SC + (($g_idx) << 3) + rr);
            super::mma_m16n8k32_e4m3(
                &mut d0, &mut d1, &mut d2, &mut d3, a0, a1, a2, a3, b0, b1, sfa, sfb,
            );
            if MAX_M > 8 && live_u > 8 {
                let (bh0, bh1): (u32, u32);
                ptx_asm!(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                    out("=r") bh0, out("=r") bh1,
                    in("r") (sm_s + OFF_X_E4M3 + 5_120 + (($g_idx) << 8) + b_ld_off),
                );
                let sfb_hi = ld_shared_u8_sd(sm_s + OFF_X_SC + 160 + (($g_idx) << 3) + rr);
                super::mma_m16n8k32_e4m3(
                    &mut d4, &mut d5, &mut d6, &mut d7, a0, a1, a2, a3, bh0, bh1, sfa, sfb_hi,
                );
            }
        }};
    }

    let mut step = 0u32;
    while step < 2 {
        ptx_asm!("", inout("+r") step);
        let g0 = g_q + (step << 1);
        let ping = step & 1;
        let warp_w_s = ext_s + (ping << 13) + (wid << 10);
        let warp_sfa_s = sm_s + OFF_SFA + (ping << 8) + (wid << 5);

        let (cw_nxt, sc_nxt) = if step == 0 {
            let ng = g0 + 2 + half_k;
            (
                super::w_ldg_v4_u64_l2ef(w_row.add((ng as usize) << 5) as *const u32),
                ld_wt_u8(s_row.add(ng as usize)),
            )
        } else if half_k == 0 {
            let ng = g_q + 4;
            (
                super::w_ldg_v4_u64_l2ef(w_row.add((ng as usize) << 5) as *const u32),
                ld_wt_u8(s_row.add(ng as usize)),
            )
        } else {
            ((0u64, 0u64, 0u64, 0u64), 0u8)
        };

        let dst = warp_w_s + (half_k << 9) + (r_l << 5);
        sts_v2_u64_s_sd(dst + (w_swz0 << 4), cw_cur.0, cw_cur.1);
        sts_v2_u64_s_sd(dst + ((w_swz0 ^ 1) << 4), cw_cur.2, cw_cur.3);
        st_shared_u8_sd(warp_sfa_s + (half_k << 4) + r_l, sc_cur);
        ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));

        eval_sd_k32!(warp_w_s + a_ld_off, warp_sfa_s, g0);
        eval_sd_k32!(warp_w_s + 512 + a_ld_off, warp_sfa_s + 16, g0 + 1);

        cw_cur = cw_nxt;
        sc_cur = sc_nxt;
        step += 1;
    }

    // Final 5th `k32` group (`g4 = g_q + 4`) in freed `ping = 0` Bank-1 buffer.
    {
        let g4 = g_q + 4;
        let warp_w_s = ext_s + (wid << 10);
        let warp_sfa_s = sm_s + OFF_SFA + (wid << 5);
        if half_k == 0 {
            let dst = warp_w_s + (r_l << 5);
            sts_v2_u64_s_sd(dst + (w_swz0 << 4), cw_cur.0, cw_cur.1);
            sts_v2_u64_s_sd(dst + ((w_swz0 ^ 1) << 4), cw_cur.2, cw_cur.3);
            st_shared_u8_sd(warp_sfa_s + r_l, sc_cur);
        }
        ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        eval_sd_k32!(warp_w_s + a_ld_off, warp_sfa_s, g4);
    }

    // 5. Reduce 4 K-quarters in Bank 0 + coalesced `.cg` store for `0..live_u` + colblk arrival.
    let r_l0 = (m_tile << 4) + rr;
    let r_l1 = r_l0 + 8;
    let t0 = (lane & 3) << 1;
    let t1 = t0 + 1;
    let base_h = sm_s + OFF_RED + (k_q << 10);
    st_shared_f32_sd(base_h + (((t0 << 5) + r_l0) << 2), d0);
    st_shared_f32_sd(base_h + (((t0 << 5) + r_l1) << 2), d2);
    st_shared_f32_sd(base_h + (((t1 << 5) + r_l0) << 2), d1);
    st_shared_f32_sd(base_h + (((t1 << 5) + r_l1) << 2), d3);
    if MAX_M > 8 && live_u > 8 {
        let base_hi = sm_s + OFF_RED + 4_096 + (k_q << 10);
        st_shared_f32_sd(base_hi + (((t0 << 5) + r_l0) << 2), d4);
        st_shared_f32_sd(base_hi + (((t0 << 5) + r_l1) << 2), d6);
        st_shared_f32_sd(base_hi + (((t1 << 5) + r_l0) << 2), d5);
        st_shared_f32_sd(base_hi + (((t1 << 5) + r_l1) << 2), d7);
    }
    thread::sync_threads();

    {
        let out_base = super::arg_u64(args_u, S_OUT) as *mut f32;
        let mut i_out = tid_u;
        let n_out = live_u << 5;
        while i_out < n_out {
            let tok = i_out >> 5;
            let rl = i_out & 31;
            let ht = if MAX_M > 8 { tok >> 3 } else { 0u32 };
            let t8 = if MAX_M > 8 { tok & 7 } else { tok };
            let off = (ht << 12) + (((t8 << 5) + rl) << 2);
            let v = (ld_shared_f32_sd(sm_s + OFF_RED + off)
                + ld_shared_f32_sd(sm_s + OFF_RED + 1_024 + off))
                + (ld_shared_f32_sd(sm_s + OFF_RED + 2_048 + off)
                    + ld_shared_f32_sd(sm_s + OFF_RED + 3_072 + off));
            st_cg_f32_sd(out_base.add((tok as usize) * 2_560 + (row_base + rl) as usize), v);
            i_out += 256;
        }
    }
    thread::sync_threads();

    let sh_win_s = sm_s + OFF_WIN;
    if tid_u == 0 {
        let mut a_f = args_u;
        let mut live_t = live_u;
        ptx_asm!("", inout("+l") a_f, inout("+r") live_t, clobber("memory"));
        let nctr_f = super::arg_u64(a_f, S7C_V_NCTR_SLOT_SD) as *mut u64;
        let target_arr = (live_t as u64) * 10 + 2;
        let slot = nctr_f.add((S7C_V_KEY_TILE_ARR_SD + colblk as usize) * 16);
        let old = atom_release_u64_sd(slot, 1);
        let win = if old + 1 == target_arr {
            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            st_relaxed_gpu_u64_sd(slot, 0);
            1u32
        } else {
            0u32
        };
        st_shared_u32_sd(sh_win_s, win);
    }
    thread::sync_threads();
    if ld_shared_u32_sd(sh_win_s) != 0 {
        ptx_asm!("fence.acquire.gpu;", clobber("memory"));
        super::fused_st_moe_down::finalize_colblk64_s7c_verify::<MAX_M>(
            args_u, wt_u, cx.dt, l_u, tid_u, live_u, colblk,
        );
    }
}

#[inline(always)]
pub(crate) unsafe fn run_s7c_verify_shdown_20_cap<const MAX_M: u32>(
    cx: &Ctx,
    l: u32,
    sd_cta: u32,
    live_rows: u32,
    v_gen: u64,
) {
    const OFF_X: u32 = 0; // 8 * 640 * 4 B = 20,480 B XOR-swizzled S_X[0..live_rows]
    const OFF_WIN: u32 = 20_480; // 4 B colblk-finalize winner flag
    const OFF_HDR: u32 = 20_496; // 64 B cold scalar header parked across SIMT compute (`0 B` spill)
    const _: () = assert!(
        OFF_WIN == 20_480
            && OFF_HDR == 20_496
            && (OFF_HDR & 15) == 0
            && 15 + (OFF_HDR as usize) + 64 <= 24_576
            && 15 + (OFF_HDR as usize) + 64 <= super::fused::ARENA_WIRED_MAX * 4,
        "S7C Verify shdown SMEM exceeded 24,576 B budget"
    );

    let sm0_s = shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
    let mut sm_s = (sm0_s + 15) & !15;
    let mut args_u = cx.args;
    let mut wt_u = cx.wt;
    let mut l_u = l;
    let mut sd_half = sd_cta;
    let mut tid_u = cx.tid as u32;
    let mut live_u = live_rows;
    let mut gen_u = v_gen;
    ptx_asm!(
        "",
        inout("+r") sm_s,
        inout("+l") args_u,
        inout("+l") wt_u,
        inout("+r") l_u,
        inout("+r") sd_half,
        inout("+r") tid_u,
        inout("+r") live_u,
        inout("+l") gen_u,
        clobber("memory"),
    );

    let simt_0ulp = (super::arg_u64(args_u, super::fused_st_moe_gateup::P_GU_FLAGS)
        & super::fused_st_moe_gateup::P_GU_FLAG_VERIFY_SIMT_0ULP)
        != 0;
    if !simt_0ulp {
        run_s7c_verify_shdown_20_tc::<MAX_M>(
            cx, args_u, wt_u, l_u, sd_half, tid_u, live_u, gen_u, sm_s,
        );
        return;
    }

    // 1. Zero-GPR L2 prefetch for all 4 rows (`pk = 0..4`) BEFORE Track-B spin + park cold
    //    outer scalars into Bank-0 SMEM `[OFF_HDR..+56)` (`0` extra barriers via `sync_threads` below).
    {
        let wt = wt_u as *const u64;
        let wb = (l_u as usize) * super::MG_W_STRIDE;
        let w = *wt.add(wb + super::MG_W_SHD_W) as *const u8;
        let sc = *wt.add(wb + super::MG_W_SHD_S) as *const u8;
        let colblk = sd_half >> 1;
        let half32 = sd_half & 1;
        let warp = tid_u >> 5;
        let lane = tid_u & 31;
        let row_base = (colblk << 6) + (half32 << 5);
        let mut pk = 0u32;
        while pk < 4 {
            prefetch_mxfp8_row_640_l2(w, sc, (row_base + (pk << 3) + warp) as usize, lane);
            pk += 1;
        }
        if tid_u == 0 {
            let out_u = super::arg_u64(args_u, S_OUT);
            st_shared_u64_sd(sm_s + OFF_HDR + 0, args_u);
            st_shared_u64_sd(sm_s + OFF_HDR + 8, wt_u);
            st_shared_u64_sd(sm_s + OFF_HDR + 16, w as u64);
            st_shared_u64_sd(sm_s + OFF_HDR + 24, sc as u64);
            st_shared_u64_sd(sm_s + OFF_HDR + 32, out_u);
            st_shared_u32_sd(sm_s + OFF_HDR + 40, l_u);
            st_shared_u32_sd(sm_s + OFF_HDR + 44, colblk);
            st_shared_u32_sd(sm_s + OFF_HDR + 48, row_base);
            st_shared_u32_sd(sm_s + OFF_HDR + 52, live_u);
            st_shared_u64_sd(sm_s + OFF_HDR + 56, cx.dt);
        }
    }

    // 2. Wait for all 200 Track-B CTAs (`V_KEY_SH_GEN == v_gen`), then CTA-wide acquire.
    if tid_u == 0 {
        let mut a_w = args_u;
        ptx_asm!("", inout("+l") a_w, clobber("memory"));
        let nctr_w = super::arg_u64(a_w, S7C_V_NCTR_SLOT_SD) as *const u64;
        let sh_gen_p = nctr_w.add(S7C_V_KEY_SH_GEN_SD * 16 + 1);
        while super::ld_relaxed_gpu_u64(sh_gen_p) != gen_u {}
    }
    ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));

    // 3. Stage `S_X[0..live_u][0..640]` ONCE into XOR-swizzled Bank 0 (`0..8`, `<= 20,480 B`)
    //    and Bank 1 (`8..live_u`, `<= 20,480 B <= 24,576 B`) via async `cp.async.cg`.
    if tid_u < 160 {
        let x_sh_s = sm_s + OFF_X;
        let lo_cnt = if MAX_M <= 8 || live_u <= 8 { live_u } else { 8 };
        let x_base = super::arg_u64(args_u, S_X) as *const f32;
        let swz = tid_u ^ ((tid_u >> 3) & 7);
        let swz_b = swz << 4;
        let base_f = (tid_u << 2) as usize;
        let mut tok = 0u32;
        while tok < lo_cnt {
            let x_tok = x_base.add((tok as usize) * 640 + base_f) as *const u8;
            cp_async16_sd_s(x_sh_s + tok * 2_560 + swz_b, x_tok);
            tok += 1;
        }
        if MAX_M > 8 && live_u > 8 {
            let x_sh_hi_s = shared::cvta_generic_to_shared_u32(cx.sh_ext_u8(0) as *const u8);
            let mut hi = 0u32;
            let hi_cnt = live_u - 8;
            while hi < hi_cnt {
                let x_tok = x_base.add(((hi + 8) as usize) * 640 + base_f) as *const u8;
                cp_async16_sd_s(x_sh_hi_s + hi * 2_560 + swz_b, x_tok);
                hi += 1;
            }
        }
    }
    cp_commit_sd();
    cp_wait(0);
    thread::sync_threads();

    // Opaque Phase 3 -> Phase 4 fence: ONLY `(sm_s, tid_u)` (`2` GPRs!) enter the SIMT compute loop;
    // all outer descriptors/pointers live in `sm_s + OFF_HDR` (`-25+` GPRs -> `0 B` spill).
    ptx_asm!(
        "",
        inout("+r") sm_s,
        inout("+r") tid_u,
        clobber("memory"),
    );

    // 4. Process half of a `64`-col colblk (`4` rows/warp x `8` warps = `32` rows), reusing loaded
    //    weight `(cw_cur, sc_cur)` ONCE across register-disjoint `lo8` and `hi8` half-tiles.
    let mut k = 0u32;
    while k < 4 {
        ptx_asm!("", inout("+r") k, inout("+r") sm_s, inout("+r") tid_u, clobber("memory"));
        let w = ld_shared_u64_sd(sm_s + OFF_HDR + 16) as *const u8;
        let sc = ld_shared_u64_sd(sm_s + OFF_HDR + 24) as *const u8;
        let out_base = ld_shared_u64_sd(sm_s + OFF_HDR + 32) as *mut f32;
        let row_base = ld_shared_u32_sd(sm_s + OFF_HDR + 48);
        let live_cur = ld_shared_u32_sd(sm_s + OFF_HDR + 52);
        let lo_cnt = if MAX_M <= 8 || live_cur <= 8 { live_cur } else { 8 };
        let warp = tid_u >> 5;
        let lane = tid_u & 31;
        let row_cur = (row_base + (k << 3) + warp) as usize;
        let (cw_cur, sc_cur) = load_mxfp8_row_640_v8(w, sc, row_cur, lane, true, true);
        eval_mxfp8_row_640_v8_smem_batch8_cg(
            cw_cur,
            sc_cur,
            sm_s + OFF_X,
            out_base,
            row_cur,
            lo_cnt,
            lane,
            true,
        );
        if MAX_M > 8 && live_cur > 8 {
            ptx_asm!("", clobber("memory"));
            let x_sh_hi_s = shared::cvta_generic_to_shared_u32(cx.sh_ext_u8(0) as *const u8);
            eval_mxfp8_row_640_v8_smem_batch8_cg(
                cw_cur,
                sc_cur,
                x_sh_hi_s,
                out_base.add(8 * 2_560),
                row_cur,
                live_cur - 8,
                lane,
                true,
            );
        }
        k += 1;
    }
    thread::sync_threads();

    if tid_u == 0 {
        let a_f = ld_shared_u64_sd(sm_s + OFF_HDR + 0);
        let colblk_f = ld_shared_u32_sd(sm_s + OFF_HDR + 44);
        let live_t = ld_shared_u32_sd(sm_s + OFF_HDR + 52);
        let nctr_f = super::arg_u64(a_f, S7C_V_NCTR_SLOT_SD) as *mut u64;
        let target_arr = (live_t as u64) * 10 + 2;
        let slot = nctr_f.add((S7C_V_KEY_TILE_ARR_SD + colblk_f as usize) * 16);
        let old = atom_release_u64_sd(slot, 1);
        let win = if old + 1 == target_arr {
            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            st_relaxed_gpu_u64_sd(slot, 0);
            1u32
        } else {
            0u32
        };
        st_shared_u32_sd(sm_s + OFF_WIN, win);
    }
    thread::sync_threads();
    if ld_shared_u32_sd(sm_s + OFF_WIN) != 0 {
        ptx_asm!("fence.acquire.gpu;", clobber("memory"));
        let args_f = ld_shared_u64_sd(sm_s + OFF_HDR + 0);
        let wt_f = ld_shared_u64_sd(sm_s + OFF_HDR + 8);
        let l_f = ld_shared_u32_sd(sm_s + OFF_HDR + 40);
        let colblk_f = ld_shared_u32_sd(sm_s + OFF_HDR + 44);
        let live_f = ld_shared_u32_sd(sm_s + OFF_HDR + 52);
        let dt_f = ld_shared_u64_sd(sm_s + OFF_HDR + 56);
        super::fused_st_moe_down::finalize_colblk64_s7c_verify::<MAX_M>(
            args_f, wt_f, dt_f, l_f, tid_u, live_f, colblk_f,
        );
    }
}

#[inline(always)]
unsafe fn shdown_mma_pre(args_u: u64, wt_u: u64, dt_u: u64, bx_u: u32, tid_u: u32, l_u: u32) {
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
    let wb = l_u as usize * super::MG_W_STRIDE;
    let w = *wt.add(wb + super::MG_W_SHD_W) as *const u8;
    let sc = *wt.add(wb + super::MG_W_SHD_S) as *const u8;
    let m_u = cx.a64(S_M) as u32;
    let kk_u = cx.a64(S_K) as u32;
    let rows_u = cx.a64(S_ROWS) as u32;
    let xrow_u = cx.a64(S_XROW) as u32;
    let n_tiles = m_u / 16; // 160
    let s_k = if rows_u <= 32 { 10u32 } else { 5u32 };
    let k_slice = kk_u / s_k;
    let nv = n_tiles * s_k;
    let warp = tid_u >> 5;
    let lane = tid_u & 31;
    let mut item = warp * (FUSED_CTAS as u32) + bx_u;
    while item < nv {
        let tile = item / s_k;
        let s = item % s_k;
        shdown_mma_tile_slice(
            args_u,
            dt_u,
            w,
            sc,
            m_u,
            kk_u,
            xrow_u,
            rows_u,
            tile,
            s * k_slice,
            k_slice,
            s,
            s_k,
            lane,
        );
        item += (FUSED_CTAS as u32) * 8;
    }
}


#[inline(always)]
fn swizzle_shdown_along_m<const GROUP_N_LOG2: u32>(
    vb: u32,
    tm_tot: u32,
    tn_tot: u32,
) -> (u32, u32) {
    super::fused_st_gdn_multi::swizzle_tile_along_m::<GROUP_N_LOG2>(vb, tm_tot, tn_tot)
}

#[inline(always)]
unsafe fn cp_async16_sd_s(dst_s: u32, src: *const u8) {
    ptx_asm!(
        "cp.async.cg.shared.global [%0], [%1], 16;",
        in("r") dst_s,
        in("l") src,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn cp_commit_sd() {
    ptx_asm!("cp.async.commit_group;", clobber("memory"));
}

#[inline(always)]
unsafe fn st_shared_u8_sd(dst_s: u32, val: u8) {
    ptx_asm!(
        "st.shared.u8 [%0], %1;",
        in("r") dst_s,
        in("r") val as u32,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn ld_shared_u8_sd(src_s: u32) -> u32 {
    let v: u32;
    ptx_asm!(
        "ld.shared.u8 %0, [%1];",
        out("=r") v,
        in("r") src_s,
    );
    v
}

#[inline(always)]
unsafe fn st_shared_f32_sd(dst_s: u32, val: f32) {
    ptx_asm!(
        "st.shared.f32 [%0], %1;",
        in("r") dst_s,
        in("f") val,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn stage_wide_shdown_k32(
    p_main: *const u8,
    p_sc: *const u8,
    gtok_flags: u32,
    k_step: u32,
    tid_u: u32,
    st_s: u32,
) {
    let k_off = (k_step << 5) as usize;
    if tid_u < 128 {
        let r_l = tid_u >> 1;
        let h = tid_u & 1;
        let swz_h = h ^ ((r_l >> 2) & 1);
        cp_async16_sd_s(
            st_s + 2112 + (r_l << 5) + (swz_h << 4),
            p_main.add(k_off),
        );
        // Deeper +4-K-step (128 B = 1 cache line) L2::evict_last weight prefetch across tm_tot tiles.
        if h == 0 && k_step + 4 < 20 {
            prefetch_l2_evict_last_sd(p_main.add(((k_step + 4) << 5) as usize));
        }
    } else {
        let t2 = tid_u - 128;
        let t_l = t2 >> 1;
        let swz_h = (t2 & 1) ^ ((t_l >> 2) & 1);
        let dst_a = st_s + (t_l << 5) + (swz_h << 4);
        if (gtok_flags & 1) != 0 {
            cp_async16_sd_s(dst_a, p_main.add(k_off));
        } else {
            super::sts_v4_u32_s(dst_a, 0, 0, 0, 0);
        }
        if tid_u < 192 {
            st_shared_u8_sd(st_s + 4160 + t2, *p_sc.add(k_step as usize));
            if k_step == 0 && (t2 & 3) == 0 {
                prefetch_l2_evict_last_sd(p_sc);
            }
        } else {
            let sv = if (gtok_flags & 2) != 0 {
                *p_sc.add(k_step as usize)
            } else {
                0u8
            };
            st_shared_u8_sd(st_s + 2048 + (tid_u - 192), sv);
        }
    }
}

/// Wide-`W` (`s_k = 1`, `0 B` `d_dense_part`) SMEM-tiled MXFP8 `m16n8k32` `P_MOE_SHDOWN`
/// (`2560 x 640`, `BM_TOK = 64, BN_ROW = 64, BK = 32, NS = 3`, `12,672 B` strictly inside
/// `[SH_BASE = 2080, 5248)` <= `6,144`w `ARENA_WIRED_MAX`), with 1-bit XOR-swizzled `ldmatrix`,
/// division-free `swizzle_tile_along_m` (`0 B` spills via 9-GPR tile loop + 2 thread-private
/// streaming pointers + MMA->epilogue lifetime fence), and 2-pass `32x64` coalesced `st_v4_f32`
/// SMEM epilogue transpose.
#[inline(always)]
unsafe fn shdown_wide_tc_pre(
    mut args_u: u64,
    mut wt_u: u64,
    mut bx_u: u32,
    mut tid_u: u32,
    mut l_u: u32,
    mut sm_s: u32,
) {
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") wt_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") sm_s,
        clobber("memory"),
    );

    const NS_SD: u32 = 3;
    const STAGE_SD: u32 = 4224; // 2048 A + 64 SFA + 2048 W + 64 SFW
    const KK_SD: usize = 640;
    const GROUPS_SD: usize = 20;
    const K_STEPS_SD: u32 = 20;
    const TN_TOT_SD: u32 = 40;
    const _: () = assert!(
        SH_BASE * 4 + (NS_SD as usize) * (STAGE_SD as usize) <= super::fused::ARENA_WIRED_MAX * 4
            && SH_BASE * 4 + 32 * 64 * 4 <= super::fused::ARENA_WIRED_MAX * 4
            && (SH_BASE * 4) % 16 == 0
            && (STAGE_SD as usize) % 16 == 0
            && GRID.0 == TN_TOT_SD * 64
            && KK_SD == (K_STEPS_SD as usize) * 32
            && GROUPS_SD == K_STEPS_SD as usize
    );

    let mut tm_tot = ((*((args_u + (S_ROWS as u64) * 8) as *const u64) as u32) + 63) >> 6;
    let mut vb = bx_u;
    while vb < tm_tot * TN_TOT_SD {
        // Pin minimal 9-GPR outer loop state so 0 pointers or epilogue coords cross `swizzle_shdown_along_m`.
        ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+l") wt_u,
            inout("+r") l_u,
            inout("+r") vb,
            inout("+r") tm_tot,
            inout("+r") tid_u,
            inout("+r") sm_s,
            clobber("memory"),
        );
        let (tm, tn) = swizzle_shdown_along_m::<3>(vb, tm_tot, TN_TOT_SD);
        let tile_xy = (tm << 16) | tn;
        let tok_base = tm << 6;
        let row_base = tn << 6;

        // Materialize ONLY 2 thread-private streaming pointers (`p_main`, `p_sc`) + 6-bit `gtok_flags`
        // (bits 0..1: staging valid; bits 2..5: warp-uniform active `n8` MMA mask -> skips masked tail
        // warps/subtiles with ZERO extra GPRs across the 16-acc MMA K-loop!).
        let (p_main, p_sc, gtok_flags) = {
            let rows_u = *((args_u + (S_ROWS as u64) * 8) as *const u64) as u32;
            if tok_base >= rows_u {
                vb += FUSED_CTAS as u32;
                continue;
            }
            let t0_w_pre = (tid_u >> 7) << 5;
            let n8_mask = (u32::from(tok_base + t0_w_pre < rows_u) << 2)
                | (u32::from(tok_base + t0_w_pre + 8 < rows_u) << 3)
                | (u32::from(tok_base + t0_w_pre + 16 < rows_u) << 4)
                | (u32::from(tok_base + t0_w_pre + 24 < rows_u) << 5);
            let wt = wt_u as *const u64;
            let wb = l_u as usize * super::MG_W_STRIDE;
            if tid_u < 128 {
                let w = *wt.add(wb + super::MG_W_SHD_W) as *const u8;
                let r_l = tid_u >> 1;
                let h = tid_u & 1;
                (
                    w.add(((row_base + r_l) as usize) * KK_SD + (h as usize) * 16),
                    core::ptr::null(),
                    n8_mask,
                )
            } else {
                let x_e4m3 = *((args_u + (S_X_E4M3 as u64) * 8) as *const u64) as *const u8;
                let t2 = tid_u - 128;
                let t_l = t2 >> 1;
                let h = t2 & 1;
                let gtok_x = tok_base + t_l;
                let x_ok = gtok_x < rows_u;
                let pm = if x_ok {
                    x_e4m3.add((gtok_x as usize) * KK_SD + (h as usize) * 16)
                } else {
                    x_e4m3
                };
                let (ps, s_ok) = if tid_u < 192 {
                    let sc = *wt.add(wb + super::MG_W_SHD_S) as *const u8;
                    (sc.add(((row_base + t2) as usize) * GROUPS_SD), false)
                } else {
                    let x_sc = *((args_u + (S_X_SC as u64) * 8) as *const u64) as *const u8;
                    let gtok_s = tok_base + (tid_u - 192);
                    if gtok_s < rows_u {
                        (x_sc.add((gtok_s as usize) * GROUPS_SD), true)
                    } else {
                        (x_sc, false)
                    }
                };
                (pm, ps, n8_mask | (x_ok as u32) | ((s_ok as u32) << 1))
            }
        };

        let mut d00 = 0.0f32;
        let mut d01 = 0.0f32;
        let mut d02 = 0.0f32;
        let mut d03 = 0.0f32;
        let mut d10 = 0.0f32;
        let mut d11 = 0.0f32;
        let mut d12 = 0.0f32;
        let mut d13 = 0.0f32;
        let mut d20 = 0.0f32;
        let mut d21 = 0.0f32;
        let mut d22 = 0.0f32;
        let mut d23 = 0.0f32;
        let mut d30 = 0.0f32;
        let mut d31 = 0.0f32;
        let mut d32 = 0.0f32;
        let mut d33 = 0.0f32;

        let mut pf = 0u32;
        while pf < NS_SD - 1 {
            stage_wide_shdown_k32(p_main, p_sc, gtok_flags, pf, tid_u, sm_s + pf * STAGE_SD);
            cp_commit_sd();
            pf += 1;
        }

        let mut ks = 0u32;
        let mut idx = 0u32;
        while ks < K_STEPS_SD {
            cp_wait(1);
            thread::sync_threads();
            let pfk = ks + (NS_SD - 1);
            if pfk < K_STEPS_SD {
                let nxt = if idx + (NS_SD - 1) >= NS_SD {
                    idx + (NS_SD - 1) - NS_SD
                } else {
                    idx + (NS_SD - 1)
                };
                stage_wide_shdown_k32(p_main, p_sc, gtok_flags, pfk, tid_u, sm_s + nxt * STAGE_SD);
            }
            cp_commit_sd();

            if (gtok_flags & 0x3C) != 0 {
                let st_s = sm_s + idx * STAGE_SD;
                let wid = tid_u >> 5;
                let lane = tid_u & 31;
                let r0_w = (wid & 3) << 4;
                let t0_w = (wid >> 2) << 5;
                let rr = lane >> 2;
                let a_row_ld = lane & 15;
                let a_h_ld = (lane >> 4) ^ ((a_row_ld >> 2) & 1);
                let a_addr = st_s + 2112 + ((r0_w + a_row_ld) << 5) + (a_h_ld << 4);

                let a0: u32;
                let a1: u32;
                let a2: u32;
                let a3: u32;
                ptx_asm!(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                    out("=r") a0,
                    out("=r") a1,
                    out("=r") a2,
                    out("=r") a3,
                    in("r") a_addr,
                );
                let sfa_lo = (((lane & 1) << 3) | rr) & 15;
                let sfa_hi = if sfa_lo + 4 < 16 { sfa_lo + 4 } else { sfa_lo };
                let sfa = ld_shared_u8_sd(st_s + 4160 + r0_w + sfa_lo)
                    | (ld_shared_u8_sd(st_s + 4160 + r0_w + sfa_hi) << 8);

                let b_row_ld = lane & 7;
                let b_h_ld = ((lane >> 3) & 1) ^ ((b_row_ld >> 2) & 1);
                let b_ld_off_base = (b_row_ld << 5) + (b_h_ld << 4);
                macro_rules! mma_n8 {
                    ($ni:expr, $x0:ident, $x1:ident, $x2:ident, $x3:ident) => {{
                        if (gtok_flags & (1u32 << (2 + ($ni)))) != 0 {
                            let tb_base = t0_w + ($ni << 3);
                            let b0: u32;
                            let b1: u32;
                            let b_addr = st_s + (tb_base << 5) + b_ld_off_base;
                            ptx_asm!(
                                "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                                out("=r") b0,
                                out("=r") b1,
                                in("r") b_addr,
                            );
                            let sfb = ld_shared_u8_sd(st_s + 2048 + tb_base + rr);
                            super::mma_m16n8k32_e4m3(
                                &mut $x0, &mut $x1, &mut $x2, &mut $x3, a0, a1, a2, a3, b0, b1,
                                sfa, sfb,
                            );
                        }
                    }};
                }
                mma_n8!(0u32, d00, d01, d02, d03);
                mma_n8!(1u32, d10, d11, d12, d13);
                mma_n8!(2u32, d20, d21, d22, d23);
                mma_n8!(3u32, d30, d31, d32, d33);
            }

            ks += 1;
            idx += 1;
            if idx == NS_SD {
                idx = 0;
            }
        }
        cp_wait(0);
        thread::sync_threads();

        // Opaque MMA -> epilogue lifetime fence: drops `p_main`/`p_sc`/`gtok_flags`/`ks`/`idx`
        // before materializing `S_OUT`/`outrow_bytes` and epilogue coordinates.
        let mut ep_args = args_u;
        let mut ep_wt = wt_u;
        let mut ep_l = l_u;
        let mut ep_vb = vb;
        let mut ep_tm_tot = tm_tot;
        let mut ep_tid = tid_u;
        let mut ep_sm_s = sm_s;
        let mut ep_tile_xy = tile_xy;
        ptx_asm!(
            "",
            inout("+l") ep_args,
            inout("+l") ep_wt,
            inout("+r") ep_l,
            inout("+r") ep_vb,
            inout("+r") ep_tm_tot,
            inout("+r") ep_tid,
            inout("+r") ep_sm_s,
            inout("+r") ep_tile_xy,
            inout("+f") d00,
            inout("+f") d01,
            inout("+f") d02,
            inout("+f") d03,
            inout("+f") d10,
            inout("+f") d11,
            inout("+f") d12,
            inout("+f") d13,
            inout("+f") d20,
            inout("+f") d21,
            inout("+f") d22,
            inout("+f") d23,
            inout("+f") d30,
            inout("+f") d31,
            inout("+f") d32,
            inout("+f") d33,
            clobber("memory"),
        );

        // 2-pass 32x64 SMEM epilogue transpose (8,192 B reusing `ep_sm_s`) for 100% coalesced `st_v4_f32`.
        let ep_cx = Ctx {
            bx: 0,
            tid: ep_tid as usize,
            dt: 0,
            wt: 0,
            args: ep_args,
            aux: 0,
        };
        let rows_ep = ep_cx.a64(S_ROWS) as u32;
        let outrow_bytes = ep_cx.a64(S_OUTROW) * 4;
        let tok_base_ep = (ep_tile_xy >> 16) << 6;
        let row_base_ep = (ep_tile_xy & 0xFFFF) << 6;
        let wid_ep = ep_tid >> 5;
        let lane_ep = ep_tid & 31;
        let wn_ep = wid_ep >> 2;
        let rl0 = ((wid_ep & 3) << 4) + (lane_ep >> 2);
        let rl1 = rl0 + 8;
        let q_ep = lane_ep & 3;
        let mut pass = 0u32;
        while pass < 2 {
            if wn_ep == pass {
                macro_rules! stage_ep_n8 {
                    ($ni:expr, $x0:expr, $x1:expr, $x2:expr, $x3:expr) => {{
                        let tl0 = ($ni << 3) + (q_ep << 1);
                        let tl1 = tl0 + 1;
                        st_shared_f32_sd(ep_sm_s + (((tl0 << 6) + rl0) << 2), $x0);
                        st_shared_f32_sd(ep_sm_s + (((tl0 << 6) + rl1) << 2), $x2);
                        st_shared_f32_sd(ep_sm_s + (((tl1 << 6) + rl0) << 2), $x1);
                        st_shared_f32_sd(ep_sm_s + (((tl1 << 6) + rl1) << 2), $x3);
                    }};
                }
                stage_ep_n8!(0u32, d00, d01, d02, d03);
                stage_ep_n8!(1u32, d10, d11, d12, d13);
                stage_ep_n8!(2u32, d20, d21, d22, d23);
                stage_ep_n8!(3u32, d30, d31, d32, d33);
            }
            thread::sync_threads();

            let mut step = 0u32;
            while step < 2 {
                let v_idx = (step << 8) + ep_tid;
                let t_loc = v_idx >> 4;
                let r_v4 = (v_idx & 15) << 2;
                let gtok = tok_base_ep + (pass << 5) + t_loc;
                if gtok < rows_ep {
                    let (e0, e1, e2, e3) =
                        super::lds_v4_f32_s(ep_sm_s + (((t_loc << 6) + r_v4) << 2));
                    let o = ep_cx.ap_row::<f32>(S_OUT, gtok, outrow_bytes);
                    super::st_v4_f32(o.add((row_base_ep + r_v4) as usize), e0, e1, e2, e3);
                }
                step += 1;
            }
            thread::sync_threads();
            pass += 1;
        }

        args_u = ep_args;
        wt_u = ep_wt;
        l_u = ep_l;
        tm_tot = ep_tm_tot;
        tid_u = ep_tid;
        sm_s = ep_sm_s;
        vb = ep_vb + FUSED_CTAS as u32;
    }
}

#[inline(always)]
pub(crate) unsafe fn run_pre(cx: &Ctx, l: u32) {
    cp_wait(0);
    thread::sync_threads();
    if cx.is_barrier_walk() {
        return;
    }
    let (trunk_mxfp8, wide_tc, aligned_16) = {
        let wt = cx.wt as *const u64;
        let wb = l as usize * super::MG_W_STRIDE;
        let w = *wt.add(wb + super::MG_W_SHD_W) as *const u8;
        let sc = *wt.add(wb + super::MG_W_SHD_S) as *const u8;
        let x = cx.ap::<f32>(S_X);
        let m = cx.a64(S_M) as i32;
        let k = cx.a64(S_K) as i32;
        let rows = cx.a64(S_ROWS) as usize;
        let xrow = cx.a64(S_XROW) as usize;
        let outrow = cx.a64(S_OUTROW) as usize;
        let sd_flags = cx.a64(S_SD_FLAGS);
        let wide_tc = (sd_flags & 1) != 0 || rows > 16;

        if x.is_null()
            || cx.a64(S_OUT) == 0
            || w.is_null()
            || sc.is_null()
            || rows == 0
            || rows > WIDE_W_MAX
            || m as usize != GRID.0 as usize
            || k <= 0
            || k % (SD_K_MOD as i32) != 0
            || xrow < k as usize
            || xrow % SD_ROW_FLOATS != 0
            || outrow < m as usize
        {
            super::refuse_trap();
        }
        (
            *wt.add(wb + super::MG_W_TRUNK_MXFP8) != 0,
            wide_tc,
            (((w as usize) | (sc as usize)) & 15) == 0,
        )
    };

    let args_u = cx.args;
    let wt_u = cx.wt;
    let dt_u = cx.dt;
    let bx_u = cx.bx as u32;
    let tid_u = cx.tid as u32;
    let k640 = cx.a64(S_K) == 640;
    let rows_le_v = cx.a64(S_ROWS) <= super::fused::VERIFY_W as u64;

    if trunk_mxfp8 {
        if k640 && wide_tc {
            if cx.a64(S_X_E4M3) == 0 || cx.a64(S_X_SC) == 0 {
                if !cx.is_barrier_walk() {
                    super::refuse_trap();
                }
                return;
            }
            let sm_s = shared::cvta_generic_to_shared_u32(cx.sh_f32(SH_BASE) as *const u8);
            shdown_wide_tc_pre(args_u, wt_u, bx_u, tid_u, l, sm_s);
            return;
        }

        if k640 && rows_le_v {
            shdown_batch8_verify_pre(args_u, wt_u, bx_u, tid_u, l);
            return;
        }

        let has_dense = dt_u != 0 && *((dt_u as *const u64).add(super::MG_D_DENSE_PART)) != 0;
        if k640 && has_dense && aligned_16 {
            shdown_mma_pre(args_u, wt_u, dt_u, bx_u, tid_u, l);
            return;
        }

        if !cx.is_barrier_walk() {
            super::refuse_trap();
        }
        return;
    }

    if !cx.is_barrier_walk() {
        super::refuse_trap();
    }
}

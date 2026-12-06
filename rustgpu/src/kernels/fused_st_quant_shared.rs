// Stage `quant_shared` (id S_QUANT_SHARED = 36, twin P_QUANT_SHARED = 62).
// Contract: ../fused.rs.
// Phase 3 SM120 GDDR7 saturation build:
//   - Decode (`run`): distributes all `m_blocks * (k / 64)` (`400`) `(e, ck)` tiles across
//     all `FUSED_CTAS * 8` (`3,008`) warps in 1 wave across all 188 SMs (`0` barriers, `0` SMEM),
//     exchanging `word`/`sb32` via full-warp `shfl.sync.idx.b32` so all 32 lanes emit a single
//     coalesced `512 B` `st.global.v4.b32` per tile (`a4`) + `64 B` `st.global.v4.b32` (`asc`).
//   - Prefill & Verify (`run_pre`, `rows in {PRE_W (16), VERIFY_W (8)}`): keeps `cx.ap_row`
//     for `P_X`, `P_SC`, `P_A8`, coalesces `u32` `a8` stores, and upgrades `quant_pre_a4_compact`
//     (`rustgpu/src/main.rs:10601` oracle signature preserved verbatim) to full-warp parallel
//     `10`-selection `st.global.v4.b32` + `st.global.b32` writes.
//   - Zero `[T; N]` arrays anywhere (`q_e2m1_dev` fully unrolled).

use super::fused::Ctx;
use cuda_device::ptx_asm;

pub const GRID: (u32, u32) = (40, 1);
pub const BLOCK: usize = 4;
pub const GROUP: usize = 16;
pub const TILE_BYTES: usize = 512;

const BASE: usize = super::fused::S_QUANT_SHARED as usize * super::fused::ARG_STRIDE;
const A_X: usize = BASE + 0;
const A_A4: usize = BASE + 1;
const A_ASC: usize = BASE + 2;
const A_MBLOCKS: usize = BASE + 3;
const A_K: usize = BASE + 4;

const M_BLOCKS_DECODE: u32 = 10;
const K_DECODE: u32 = 2560;

const _: () = assert!(super::fused::ARG_STRIDE == 64, "64 words per stage id");
const _: () = assert!(
    BASE == super::fused::S_QUANT_SHARED as usize * 64,
    "sid 36 base"
);
const _: () = assert!(
    A_X == BASE
        && A_A4 == BASE + 1
        && A_ASC == BASE + 2
        && A_MBLOCKS == BASE + 3
        && A_K == BASE + 4,
    "five contiguous words in the eager launch's arg order"
);
const _: () = assert!(
    A_K < super::fused::BLOB_WORDS,
    "sid 36's window must live inside the one blob"
);
const _: () = assert!((GRID.0 as usize) < super::fused::FUSED_CTAS, "40 < 376");
const _: () = assert!(
    GRID.0 as usize * BLOCK * GROUP == K_DECODE as usize,
    "40 CTA x 4 lanes x 16 elements == k"
);
const _: () = assert!(TILE_BYTES == 16 * 32, "a4 tile stride is row*32");

#[inline(always)]
fn window_unfilled(x: u64, a4: u64, asc: u64, m_blocks: u64, k: u64) -> bool {
    x == 0
        || a4 == 0
        || asc == 0
        || (x & 15) != 0
        || (a4 & 7) != 0
        || (asc & 15) != 0
        || (m_blocks as u32) != M_BLOCKS_DECODE
        || (k as u32) != K_DECODE
}

#[repr(C)]
struct F32x4(f32, f32, f32, f32);

#[inline(always)]
unsafe fn ld_v4(x: *const f32) -> F32x4 {
    let (a, b, c, d) = super::ld_v4_u32(x as *const u32);
    F32x4(
        f32::from_bits(a),
        f32::from_bits(b),
        f32::from_bits(c),
        f32::from_bits(d),
    )
}

#[inline(always)]
unsafe fn st_v4_b32(p: *mut u32, a: u32, b: u32, c: u32, d: u32) {
    ptx_asm!(
        "st.global.v4.b32 [%4], {%0,%1,%2,%3};",
        in("r") a, in("r") b, in("r") c, in("r") d,
        in("l") p,
    );
}

#[inline(always)]
unsafe fn shfl_idx_u32_32(v: u32, src_lane: u32) -> u32 {
    let out: u32;
    ptx_asm!(
        "shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;",
        out("=r") out, in("r") v, in("r") src_lane,
    );
    out
}

#[inline(always)]
fn fold_abs_max(amax: f32, v: f32) -> f32 {
    let a = if v < 0.0 { -v } else { v };
    if a > amax { a } else { amax }
}

#[inline(always)]
pub(super) unsafe fn rcp_approx_ftz(v: f32) -> f32 {
    let out: f32;
    ptx_asm!("rcp.approx.ftz.f32 %0, %1;", out("=f") out, in("f") v);
    out
}

/// Hardware Blackwell `sm_120a` NVFP4 E2M1x2 quantizer (`cvt.rn.satfinite.e2m1x2.f32`):
/// `lo` -> bits 3:0, `hi` -> bits 7:4 (`router_gemm_nvfp4.cu` / `_triton/block_scaled.py`).
#[inline(always)]
pub(super) unsafe fn cvt_e2m1x2_f32_hw(lo: f32, hi: f32) -> u8 {
    let out: u32;
    ptx_asm!(
        "{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %1, %2; cvt.u32.u8 %0, q; }",
        out("=r") out,
        in("f") hi,
        in("f") lo,
    );
    out as u8
}

/// Single-element hardware NVFP4 E2M1 quantizer (`cvt.rn.satfinite.e2m1x2.f32 q, 0f00000000, v`).
#[inline(always)]
pub(super) unsafe fn cvt_e2m1_f32_hw(v: f32) -> u32 {
    let out: u32;
    ptx_asm!(
        "{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, 0f00000000, %1; cvt.u32.u8 %0, q; }",
        out("=r") out,
        in("f") v,
    );
    out
}

#[inline(always)]
pub(super) unsafe fn quant_pair4_inv_hw(m0: f32, m1: f32, m2: f32, m3: f32, sf: f32) -> u32 {
    let inv_sf = if sf == 0.0 { 0.0 } else { rcp_approx_ftz(sf) };
    let b0 = cvt_e2m1x2_f32_hw(m0 * inv_sf, m1 * inv_sf) as u32;
    let b1 = cvt_e2m1x2_f32_hw(m2 * inv_sf, m3 * inv_sf) as u32;
    b0 | (b1 << 8)
}

#[inline(always)]
pub(super) unsafe fn quant_nib_inv_hw(mv: f32, sf: f32) -> u32 {
    let inv_sf = if sf == 0.0 { 0.0 } else { rcp_approx_ftz(sf) };
    cvt_e2m1_f32_hw(mv * inv_sf) & 0xFu32
}

#[inline(always)]
unsafe fn pack_pair_inv(lo_v: f32, hi_v: f32, inv_sf: f32) -> u64 {
    cvt_e2m1x2_f32_hw(lo_v * inv_sf, hi_v * inv_sf) as u64
}

#[inline(always)]
fn enc_e4m3(v: f32) -> u8 {
    if v <= 0.0 {
        return 0;
    }
    let b = v.to_bits();
    let mut e = ((b >> 23) & 0xFF) as i32 - 127;
    let mant = (b & 0x7F_FFFF) as f32 / 8388608.0;
    let mut m3 = (mant * 8.0 + 0.5) as i32;
    if m3 >= 8 {
        e += 1;
        m3 = 0;
    }
    if e < -6 {
        return 0;
    }
    if e < -5 {
        let mm = (v * (1.0 / f32::from_bits(121u32 << 23)) * 8.0 + 0.5) as i32;
        return (if mm > 7 { 7 } else { mm }) as u8;
    }
    let ee = if e + 7 > 15 { 15 } else { e + 7 };
    let byte = ((ee as u32) << 3) | (m3 as u32 & 7);
    if byte >= 0x7F { 0x7E } else { byte as u8 }
}

/// Computes `word` (`u64` = 16 packed E2M1 codes) and `sb32` (E4M3 scale byte)
/// for one 16-element slice at `x_ptr` using the exact serial order.
#[inline(always)]
unsafe fn encode_16_nvfp4(x_ptr: *const f32) -> (u64, u32) {
    let q0 = ld_v4(x_ptr);
    let q1 = ld_v4(x_ptr.add(4));
    let q2 = ld_v4(x_ptr.add(8));
    let q3 = ld_v4(x_ptr.add(12));
    let mut amax = 0.0f32;
    amax = fold_abs_max(amax, q0.0);
    amax = fold_abs_max(amax, q0.1);
    amax = fold_abs_max(amax, q0.2);
    amax = fold_abs_max(amax, q0.3);
    amax = fold_abs_max(amax, q1.0);
    amax = fold_abs_max(amax, q1.1);
    amax = fold_abs_max(amax, q1.2);
    amax = fold_abs_max(amax, q1.3);
    amax = fold_abs_max(amax, q2.0);
    amax = fold_abs_max(amax, q2.1);
    amax = fold_abs_max(amax, q2.2);
    amax = fold_abs_max(amax, q2.3);
    amax = fold_abs_max(amax, q3.0);
    amax = fold_abs_max(amax, q3.1);
    amax = fold_abs_max(amax, q3.2);
    amax = fold_abs_max(amax, q3.3);
    let sd = if amax == 0.0 { 0.5 } else { amax / 6.0 };
    let sb = enc_e4m3(sd);
    let sf = super::e4m3_to_f32(sb);
    let inv_sf = if sf == 0.0 { 0.0 } else { rcp_approx_ftz(sf) };
    let word = pack_pair_inv(q0.0, q0.1, inv_sf)
        | (pack_pair_inv(q0.2, q0.3, inv_sf) << 8)
        | (pack_pair_inv(q1.0, q1.1, inv_sf) << 16)
        | (pack_pair_inv(q1.2, q1.3, inv_sf) << 24)
        | (pack_pair_inv(q2.0, q2.1, inv_sf) << 32)
        | (pack_pair_inv(q2.2, q2.3, inv_sf) << 40)
        | (pack_pair_inv(q3.0, q3.1, inv_sf) << 48)
        | (pack_pair_inv(q3.2, q3.3, inv_sf) << 56);
    (word, sb as u32)
}

#[inline(always)]
unsafe fn ld_v2_f32(p: *const f32) -> (f32, f32) {
    let a: f32;
    let b: f32;
    ptx_asm!(
        "ld.global.v2.f32 {%0,%1}, [%2];",
        out("=f") a,
        out("=f") b,
        in("l") p,
    );
    (a, b)
}

#[inline(always)]
unsafe fn shfl_bfly_f32_32(v: f32, mask: u32) -> f32 {
    let out: f32;
    ptx_asm!(
        "shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;",
        out("=f") out,
        in("f") v,
        in("r") mask,
    );
    out
}

#[inline(always)]
unsafe fn lds_v2_f32_s(saddr: u32) -> (f32, f32) {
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

#[inline(always)]
pub(crate) unsafe fn validate_decode_window(cx: &Ctx) {
    let x = cx.a64(A_X);
    let a4 = cx.a64(A_A4);
    let asc = cx.a64(A_ASC);
    let m_blocks = cx.a64(A_MBLOCKS);
    let k = cx.a64(A_K);
    if !cx.is_barrier_walk() && window_unfilled(x, a4, asc, m_blocks, k) {
        super::refuse_trap();
    }
}

#[inline(always)]
unsafe fn encode_tile_32lane(
    x0: f32,
    x1: f32,
    a4p: *mut u8,
    ascp: *mut u8,
    tile: usize,
    lane: usize,
    a4_v4_ok: bool,
) {
    let a0 = if x0 < 0.0 { -x0 } else { x0 };
    let a1 = if x1 < 0.0 { -x1 } else { x1 };
    let mut amax = if a0 > a1 { a0 } else { a1 };
    let m1 = shfl_bfly_f32_32(amax, 1);
    if m1 > amax {
        amax = m1;
    }
    let m2 = shfl_bfly_f32_32(amax, 2);
    if m2 > amax {
        amax = m2;
    }
    let m4 = shfl_bfly_f32_32(amax, 4);
    if m4 > amax {
        amax = m4;
    }
    let sd = if amax == 0.0 { 0.5 } else { amax / 6.0 };
    let sb = enc_e4m3(sd);
    let sf = super::e4m3_to_f32(sb);
    let inv_sf = if sf == 0.0 { 0.0 } else { rcp_approx_ftz(sf) };
    let byte = cvt_e2m1x2_f32_hw(x0 * inv_sf, x1 * inv_sf) as u32;

    let qbase = (lane & !3) as u32;
    let u32_word = shfl_idx_u32_32(byte, qbase)
        | (shfl_idx_u32_32(byte, qbase | 1) << 8)
        | (shfl_idx_u32_32(byte, qbase | 2) << 16)
        | (shfl_idx_u32_32(byte, qbase | 3) << 24);

    let half = lane & 1;
    let row = lane >> 1;
    let base_l = (half * 16) as u32;
    let v0 = shfl_idx_u32_32(u32_word, base_l);
    let v1 = shfl_idx_u32_32(u32_word, base_l + 4);
    let v2 = shfl_idx_u32_32(u32_word, base_l + 8);
    let v3 = shfl_idx_u32_32(u32_word, base_l + 12);

    let sb32 = sb as u32;
    let quad = shfl_idx_u32_32(sb32, 0)
        | (shfl_idx_u32_32(sb32, 8) << 8)
        | (shfl_idx_u32_32(sb32, 16) << 16)
        | (shfl_idx_u32_32(sb32, 24) << 24);

    let dst = a4p.add(tile * 512 + row * 32 + half * 16);
    if a4_v4_ok {
        st_v4_b32(dst as *mut u32, v0, v1, v2, v3);
    } else {
        *(dst as *mut u64) = (v0 as u64) | ((v1 as u64) << 32);
        *(dst.add(8) as *mut u64) = (v2 as u64) | ((v3 as u64) << 32);
    }
    if lane < 4 {
        st_v4_b32(
            ascp.add(tile * 64 + lane * 16) as *mut u32,
            quad,
            quad,
            quad,
            quad,
        );
    }
}

/// Stage-5 F5 fused `quant_shared` epilogue across all `376` CTAs (`bx in 0..376`), reading `d_cur`
/// directly from pre-staged XOR-swizzled SMEM `sh_x_s` (`0` global `d_cur` reads, `0` bank
/// conflicts), overlapped with Wave-1 MXFP8 DRAM RTT: `warp == 0` encodes `tile = bx` (`0..376`)
/// on all `376` CTAs and `warp == 1` on `24` lighter `30`-slice CTAs (`bx in 0..24`) encodes
/// `tile = 376 + bx` (`376..400`) in 1 wave (`376 + 24 = 400` tiles, `0` barriers, `0` SMEM writes).
#[inline(always)]
pub(crate) unsafe fn run_fused_from_smem(
    mut args_u: u64,
    mut sh_x_s: u32,
    mut x_gateup: u64,
    mut bx_u: u32,
    mut tid_u: u32,
) {
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") sh_x_s,
        inout("+l") x_gateup,
        inout("+r") bx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    if bx_u >= 376 {
        return;
    }
    let warp_id = tid_u >> 5;
    let tile = if warp_id == 0 {
        bx_u as usize
    } else if warp_id == 1 && bx_u < 24 {
        (376 + bx_u) as usize
    } else {
        return;
    };
    let cx = Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    let x = cx.a64(A_X);
    let a4 = cx.a64(A_A4);
    let asc = cx.a64(A_ASC);
    let lane = (tid_u & 31) as usize;
    const KI_DEC: usize = K_DECODE as usize / 64; // 40
    let ck = tile % KI_DEC;
    let (x0, x1) = if x == x_gateup && sh_x_s != 0 {
        let v = ((ck << 4) + (lane >> 1)) as u32;
        let dst_v = v ^ ((v >> 3) & 7);
        let byte_off = (dst_v << 4) + (((lane & 1) as u32) << 3);
        lds_v2_f32_s(sh_x_s + byte_off)
    } else {
        ld_v2_f32((x as *const f32).add(ck * 64 + lane * 2))
    };
    encode_tile_32lane(
        x0,
        x1,
        a4 as *mut u8,
        asc as *mut u8,
        tile,
        lane,
        (a4 & 15) == 0,
    );
}

/// One decode step's NVFP4 activation quant of `d_cur` -> `d_a4`/`d_asc`.
/// Stage-2: distributes all `m_blocks * (k / 64)` (`400`) `(e, ck)` tiles across
/// `400` warps on all `376` CTAs (`1` tile = `576 B` store/warp, 1 wave across all 188 SMs)
/// and engages all `32` warp lanes (`2` elems/lane, `2` `div.rn.f32`/lane vs `17`,
/// branchless `q_e2m1_fast`, `0` barriers, `0` SMEM).
#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    let _ = l;

    let x = cx.a64(A_X);
    let a4 = cx.a64(A_A4);
    let asc = cx.a64(A_ASC);
    let m_blocks = cx.a64(A_MBLOCKS);
    let k = cx.a64(A_K);

    if !cx.is_barrier_walk() && window_unfilled(x, a4, asc, m_blocks, k) {
        super::refuse_trap();
    }
    if cx.is_barrier_walk() && window_unfilled(x, a4, asc, m_blocks, k) {
        return;
    }

    let warp_id = cx.tid >> 5;
    if warp_id >= 8 {
        return;
    }
    let lane = cx.tid & 31;
    let xp = x as *const f32;
    let a4p = a4 as *mut u8;
    let ascp = asc as *mut u8;
    const KI_DEC: usize = K_DECODE as usize / 64; // 40
    const TOTAL_TILES: usize = M_BLOCKS_DECODE as usize * KI_DEC; // 400
    let a4_v4_ok = (a4 & 15) == 0;
    let stride = super::fused::FUSED_CTAS * 8;
    let mut tile = cx.bx + warp_id * super::fused::FUSED_CTAS;

    while tile < TOTAL_TILES {
        let ck = tile % KI_DEC;
        let (x0, x1) = ld_v2_f32(xp.add(ck * 64 + lane * 2));
        encode_tile_32lane(x0, x1, a4p, ascp, tile, lane, a4_v4_ok);
        tile += stride;
    }
}

const PBASE: usize = 62 * super::fused::ARG_STRIDE;
const P_X: usize = PBASE + 0;
const P_K: usize = PBASE + 1;
const P_X_STRIDE: usize = PBASE + 2;
const P_A8: usize = PBASE + 3;
const P_A8_STRIDE: usize = PBASE + 4;
const P_SC: usize = PBASE + 5;
const P_SC_STRIDE: usize = PBASE + 6;
const P_ROWS: usize = PBASE + 7;
/// Wide-`W` (`WIDE_W_ABI_CONTRACT.md` §2.2, SID 62 `+8..=10`):
/// `QS_A4_1X` (`b.a4` `[W, 40, 32 B]`), `QS_ASC_1X` (`b.asc` `[W, 40, 4 B]`),
/// `QS_FLAGS` (bit 0 = `tok1x_nvfp4_only`, skip redundant `dense_a8` write).
const P_A4_1X: usize = PBASE + 8;
const P_ASC_1X: usize = PBASE + 9;
const P_QS_FLAGS: usize = PBASE + 10;
const P_GU_WIN: usize = 59;
const P_A4: usize = P_GU_WIN * super::fused::ARG_STRIDE + 4;
const P_ASC: usize = P_GU_WIN * super::fused::ARG_STRIDE + 5;
const P_GU_WIDE_FLAGS: usize = P_GU_WIN * super::fused::ARG_STRIDE + 14;
const Q_LIVE_ROWS_WORD: usize = P_GU_WIN * super::fused::ARG_STRIDE + 13;
const R_LIVE_ROWS_WORD: usize = super::fused::P_MOE_DOWN as usize * super::fused::ARG_STRIDE + 14;
/// Team 2 Window `93` `B_NUM_ROWS` (`5953`; `0` outside `fused_batch_decode`).
const B_NUM_ROWS_WORD: usize = 93 * super::fused::ARG_STRIDE + 1;
const V_LIVE_ROWS_DEV_WORD: usize = 94 * super::fused::ARG_STRIDE + 42;
const SPEC_MODE_FLAGS_WORD: usize = 94 * super::fused::ARG_STRIDE + 50;
const SPEC_FLAG_EVICT_ADAPTIVE_W: u64 = 1 << 0;
const WIDE_W_MAX: i64 = 2048;

const _: () = assert!(
    PBASE == 3968
        && P_ROWS == 3975
        && P_QS_FLAGS == 3978
        && Q_LIVE_ROWS_WORD == 3789
        && R_LIVE_ROWS_WORD == 3854
        && B_NUM_ROWS_WORD == 5953
        && V_LIVE_ROWS_DEV_WORD == 6058
        && SPEC_MODE_FLAGS_WORD == 6066
);

/// Effective active row count for `quant_shared::run_pre` (`1..=rows`), strictly
/// matching `fused_st_moe_router::eff_live_rows` / `fused_st_moe_shdown::shdown_eff_live_rows`
/// so verify/batch fallback paths never quantize dead rows (`live_rows..rows`).
#[inline(always)]
unsafe fn qs_eff_live_rows(args_u: u64, rows: i64) -> i64 {
    let b_rows = *((args_u + B_NUM_ROWS_WORD as u64 * 8) as *const u64) as i64;
    if b_rows > 0 && b_rows <= rows {
        return b_rows;
    }
    if rows <= super::fused::VERIFY_W as i64 {
        let r_live = *((args_u + R_LIVE_ROWS_WORD as u64 * 8) as *const u64) as i64;
        let spec_flags = *((args_u + SPEC_MODE_FLAGS_WORD as u64 * 8) as *const u64);
        if (spec_flags & SPEC_FLAG_EVICT_ADAPTIVE_W) != 0 {
            let mut v_rows = *((args_u + V_LIVE_ROWS_DEV_WORD as u64 * 8) as *const u64) as u32;
            ptx_asm!("", inout("+r") v_rows);
            let v_i64 = v_rows as i64;
            if v_i64 > 0 && v_i64 <= rows && (r_live == 0 || r_live == v_i64) {
                return v_i64;
            }
        }
        if r_live > 0 && r_live <= rows {
            let mut lr = r_live as u32;
            ptx_asm!("", inout("+r") lr);
            return lr as i64;
        }
        let q_live = *((args_u + Q_LIVE_ROWS_WORD as u64 * 8) as *const u64) as i64;
        if q_live > 0 && q_live <= rows {
            let mut lr = q_live as u32;
            ptx_asm!("", inout("+r") lr);
            return lr as i64;
        }
    }
    rows
}
const _: () = assert!(
    PBASE >= super::fused::S_MAX as usize * super::fused::ARG_STRIDE
        && P_QS_FLAGS < super::fused::D_BASE as usize * super::fused::ARG_STRIDE,
    "P_QUANT_SHARED sits in the [S_MAX, D_BASE) headroom, not on a base id"
);
const _: () = assert!(
    super::fused::FUSED_TX == 32 && super::fused::FUSED_TY == 8,
    "run_pre spreads its work over a (32,8) block: 8 warps/CTA"
);
const _: () = assert!(
    super::fused::FUSED_THREADS == super::prompt_mma::PM_QUANT_THREADS as usize,
    "256 fused threads == PM_QUANT_THREADS"
);

/// Compact NVFP4 prefill/verify activation quantizer.
/// Signature preserved verbatim for `rustgpu/src/main.rs::oracle_quant_pre_a4_compact`
/// (`grid = (80, 1, 1)`, `block = (32, 8, 1)`).
#[inline(always)]
pub(crate) unsafe fn quant_pre_a4_compact(
    cx: &Ctx,
    x: *const f32,
    a4: *mut u8,
    asc: *mut u8,
    rows: usize,
    k: usize,
    x_f32_stride: usize,
) {
    let k_iters = k / 64;
    let total_tiles = rows * k_iters;
    let warp_id = cx.tid >> 5;
    if warp_id >= 8 {
        return;
    }
    let lane = cx.tid & 31;
    let a4_v4_ok = ((a4 as usize) & 15) == 0;
    let mut tile = cx.bx * 8 + warp_id;
    while tile < total_tiles {
        let tok = tile / k_iters;
        let ki = tile % k_iters;
        let (word, sb32) = if lane < 4 {
            encode_16_nvfp4(x.add(tok * x_f32_stride + ki * 64 + lane * 16))
        } else {
            (0u64, 0u32)
        };
        let w_lo = (word & 0xFFFF_FFFF) as u32;
        let w_hi = (word >> 32) as u32;
        let half = lane & 1;
        let src0 = (half * 2) as u32;
        let src1 = (half * 2 + 1) as u32;
        let v0 = shfl_idx_u32_32(w_lo, src0);
        let v1 = shfl_idx_u32_32(w_hi, src0);
        let v2 = shfl_idx_u32_32(w_lo, src1);
        let v3 = shfl_idx_u32_32(w_hi, src1);
        let quad = shfl_idx_u32_32(sb32, 0)
            | (shfl_idx_u32_32(sb32, 1) << 8)
            | (shfl_idx_u32_32(sb32, 2) << 16)
            | (shfl_idx_u32_32(sb32, 3) << 24);
        if lane < 20 {
            let sel = lane >> 1;
            let dkey = (tok * 10 + sel) * k_iters + ki;
            let dst = a4.add(dkey * 32 + half * 16);
            if a4_v4_ok {
                st_v4_b32(dst as *mut u32, v0, v1, v2, v3);
            } else {
                *(dst as *mut u64) = (v0 as u64) | ((v1 as u64) << 32);
                *(dst.add(8) as *mut u64) = (v2 as u64) | ((v3 as u64) << 32);
            }
        }
        if lane < 10 {
            let dkey = (tok * 10 + lane) * k_iters + ki;
            *(asc.add(dkey * 4) as *mut u32) = quad;
        }
        tile += super::fused::FUSED_CTAS * 8;
    }
}

/// Wide-`W` `1x` token-indexed NVFP4 activation quantizer (`a4[tok * k_iters + ki]` `32 B`,
/// `asc[tok * k_iters + ki]` `4 B`). All 8 quads per warp (`32/32` lanes active, `0 B` SMEM,
/// `0` barriers) quantize 8 `(tok, ki)` tiles per warp iteration in exact `encode_16_nvfp4` order.
#[inline(always)]
unsafe fn quant_pre_a4_tok1x(
    cx: &Ctx,
    x: *const f32,
    a4: *mut u8,
    asc: *mut u8,
    rows: usize,
    k: usize,
    x_f32_stride: usize,
) {
    let k_iters = k / 64;
    let total_tiles = rows * k_iters;
    let warp_id = cx.tid >> 5;
    if warp_id >= 8 {
        return;
    }
    let lane = cx.tid & 31;
    let quad = lane >> 2;
    let q_lane = lane & 3;
    let q_base = (lane & !3) as u32;
    let partner = (lane ^ 1) as u32;
    let a4_v4_ok = ((a4 as usize) & 15) == 0;
    let stride = super::fused::FUSED_CTAS * 8 * 8;
    let mut tile_base = (cx.bx * 8 + warp_id) * 8;
    while tile_base < total_tiles {
        let tile = tile_base + quad;
        let active = tile < total_tiles;
        let (word, sb32) = if active {
            let tok = tile / k_iters;
            let ki = tile % k_iters;
            encode_16_nvfp4(x.add(tok * x_f32_stride + ki * 64 + q_lane * 16))
        } else {
            (0u64, 0u32)
        };
        let w_lo = (word & 0xFFFF_FFFF) as u32;
        let w_hi = (word >> 32) as u32;
        let n_lo = shfl_idx_u32_32(w_lo, partner);
        let n_hi = shfl_idx_u32_32(w_hi, partner);
        let quad_sc = shfl_idx_u32_32(sb32, q_base)
            | (shfl_idx_u32_32(sb32, q_base + 1) << 8)
            | (shfl_idx_u32_32(sb32, q_base + 2) << 16)
            | (shfl_idx_u32_32(sb32, q_base + 3) << 24);
        if active {
            let tok = tile / k_iters;
            let ki = tile % k_iters;
            let dkey = tok * k_iters + ki;
            if (q_lane & 1) == 0 {
                let dst = a4.add(dkey * 32 + (q_lane >> 1) * 16);
                if a4_v4_ok {
                    st_v4_b32(dst as *mut u32, w_lo, w_hi, n_lo, n_hi);
                } else {
                    *(dst as *mut u64) = (w_lo as u64) | ((w_hi as u64) << 32);
                    *(dst.add(8) as *mut u64) = (n_lo as u64) | ((n_hi as u64) << 32);
                }
            }
            if q_lane == 0 {
                *(asc.add(dkey * 4) as *mut u32) = quad_sc;
            }
        }
        tile_base += stride;
    }
}

/// Stage-7C Verify `1x` token-indexed NVFP4 activation quantizer for ONE `(tok, ki)` tile
/// (`32/32` lanes active, `0 B` SMEM, `0` barriers, `0` `P_A8`/`P_SC` writes, `0` `10x` replication):
/// writes compact `32 B` codes at `P_A4[(tok * 40 + ki) * 32 .. +32]` and `4 B` scales at
/// `P_ASC[(tok * 40 + ki) * 4 .. +4]`, `0`-ULP bit-identical to `encode_tile_32lane` & `encode_16_nvfp4`.
#[inline(always)]
pub(crate) unsafe fn quant_verify_a4_tok1x_tile(
    mut args_u: u64,
    mut tok: u32,
    mut ki: u32,
    mut lane: u32,
) {
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") tok,
        inout("+r") ki,
        inout("+r") lane,
        clobber("memory"),
    );
    let cx = Ctx {
        bx: 0,
        tid: lane as usize,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    let x_base = cx.a64(P_X);
    let xs_bytes = cx.a64(P_X_STRIDE);
    let a4 = cx.a64(P_A4) as *mut u8;
    let asc = cx.a64(P_ASC) as *mut u8;
    let xp = (x_base + (tok as u64) * xs_bytes) as *const f32;
    let (x0, x1) = ld_v2_f32(xp.add(((ki << 6) + (lane << 1)) as usize));

    let a0 = if x0 < 0.0 { -x0 } else { x0 };
    let a1 = if x1 < 0.0 { -x1 } else { x1 };
    let mut amax = if a0 > a1 { a0 } else { a1 };
    let m1 = shfl_bfly_f32_32(amax, 1);
    if m1 > amax {
        amax = m1;
    }
    let m2 = shfl_bfly_f32_32(amax, 2);
    if m2 > amax {
        amax = m2;
    }
    let m4 = shfl_bfly_f32_32(amax, 4);
    if m4 > amax {
        amax = m4;
    }
    let sd = if amax == 0.0 { 0.5 } else { amax / 6.0 };
    let sb = enc_e4m3(sd);
    let sf = super::e4m3_to_f32(sb);
    let inv_sf = if sf == 0.0 { 0.0 } else { rcp_approx_ftz(sf) };
    let byte = cvt_e2m1x2_f32_hw(x0 * inv_sf, x1 * inv_sf) as u32;

    let qbase = lane & !3;
    let u32_word = shfl_idx_u32_32(byte, qbase)
        | (shfl_idx_u32_32(byte, qbase | 1) << 8)
        | (shfl_idx_u32_32(byte, qbase | 2) << 16)
        | (shfl_idx_u32_32(byte, qbase | 3) << 24);

    let half = lane & 1;
    let base_l = half << 4;
    let v0 = shfl_idx_u32_32(u32_word, base_l);
    let v1 = shfl_idx_u32_32(u32_word, base_l + 4);
    let v2 = shfl_idx_u32_32(u32_word, base_l + 8);
    let v3 = shfl_idx_u32_32(u32_word, base_l + 12);

    let sb32 = sb as u32;
    let quad = shfl_idx_u32_32(sb32, 0)
        | (shfl_idx_u32_32(sb32, 8) << 8)
        | (shfl_idx_u32_32(sb32, 16) << 16)
        | (shfl_idx_u32_32(sb32, 24) << 24);

    let dkey = (tok * 40 + ki) as usize;
    if lane < 2 {
        let dst = a4.add(dkey * 32 + (lane as usize) * 16);
        st_v4_b32(dst as *mut u32, v0, v1, v2, v3);
    }
    if lane == 0 {
        *(asc.add(dkey * 4) as *mut u32) = quad;
    }
}

#[inline(always)]
pub(crate) unsafe fn run_pre(cx: &Ctx, l: u32) {
    let _ = l;
    let k = cx.a64(P_K) as i64;
    let x = cx.a64(P_X);
    let a8 = cx.a64(P_A8);
    let sc = cx.a64(P_SC);
    let xs = cx.a64(P_X_STRIDE) as i64;
    let a8s = cx.a64(P_A8_STRIDE) as i64;
    let scs = cx.a64(P_SC_STRIDE) as i64;
    let rows = cx.a64(P_ROWS) as i64;
    let a4 = cx.a64(P_A4);
    let asc = cx.a64(P_ASC);
    let qs_flags = cx.a64(P_QS_FLAGS);
    let gu_wide_flags = cx.a64(P_GU_WIDE_FLAGS);
    let tok1x_only = (qs_flags & 1) != 0;
    let use_tok1x_a4 = tok1x_only
        || if gu_wide_flags != 0 {
            (gu_wide_flags & (1 << 2)) != 0
        } else {
            rows > 16
        };
    let a4_1x = cx.a64(P_A4_1X);
    let asc_1x = cx.a64(P_ASC_1X);
    let dst_a4 = if use_tok1x_a4 && a4_1x != 0 {
        a4_1x
    } else {
        a4
    };
    let dst_asc = if use_tok1x_a4 && asc_1x != 0 {
        asc_1x
    } else {
        asc
    };
    let groups = k / 32;

    let bad_a8 = !tok1x_only && (a8 == 0 || sc == 0 || a8s != k || scs != groups || (a8 & 1) != 0);
    let bad = x == 0
        || bad_a8
        || dst_a4 == 0
        || dst_asc == 0
        || rows <= 0
        || rows > WIDE_W_MAX
        || k <= 0
        || k % 32 != 0
        || xs != k * 4
        || (x & 15) != 0
        || (dst_a4 & 15) != 0
        || (dst_asc & 3) != 0;
    if bad && !cx.is_barrier_walk() {
        super::refuse_trap();
    }
    if cx.is_barrier_walk() {
        return;
    }

    let eff_rows = qs_eff_live_rows(cx.args, rows);

    if !tok1x_only {
        let total = (eff_rows as usize) * (groups as usize);
        let warp_id = cx.tid >> 5;
        if warp_id >= 8 {
            return;
        }
        let a8_u32_ok = (a8 & 3) == 0 && (a8s & 3) == 0;
        let stride = super::fused::FUSED_CTAS * 8;
        let mut i = cx.bx * 8 + warp_id;
        while i < total {
            let tok = i / groups as usize;
            let g = i % groups as usize;
            let lane = cx.tid & 31;
            let xp = cx
                .ap_row::<f32>(P_X, tok as u32, xs as u64)
                .add(g * 32 + lane);
            let v = *xp;
            let av_bits = v.to_bits() & 0x7FFF_FFFF;
            let amax = f32::from_bits(super::redux_max_u32(if av_bits > 0x7F80_0000 {
                0u32
            } else {
                av_bits
            }));
            let sb = super::prompt_mma::pm_ue8m0_for_e4m3(amax);
            if lane == 0 {
                *(cx.ap_row::<u8>(P_SC, tok as u32, scs as u64).add(g)) = sb;
            }
            let sv = v * super::prompt_mma::pm_ue8m0_inv(sb);
            let neighbor = cuda_device::warp::shuffle_xor_f32(sv, 1);
            let packed = super::prompt_mma::pm_cvt_e4m3x2(sv, neighbor) as u32;
            let packed_hi = shfl_idx_u32_32(packed, (lane ^ 2) as u32);
            let a8_ptr = cx
                .ap_row::<u8>(P_A8, tok as u32, a8s as u64)
                .add(g * 32 + lane);
            if a8_u32_ok {
                if (lane & 3) == 0 {
                    *(a8_ptr as *mut u32) = packed | (packed_hi << 16);
                }
            } else if (lane & 1) == 0 {
                *(a8_ptr as *mut u16) = packed as u16;
            }
            i += stride;
        }
    }
    if use_tok1x_a4 {
        quant_pre_a4_tok1x(
            cx,
            x as *const f32,
            dst_a4 as *mut u8,
            dst_asc as *mut u8,
            eff_rows as usize,
            k as usize,
            (xs as usize) / 4,
        );
    } else {
        quant_pre_a4_compact(
            cx,
            x as *const f32,
            a4 as *mut u8,
            asc as *mut u8,
            eff_rows as usize,
            k as usize,
            (xs as usize) / 4,
        );
    }
}

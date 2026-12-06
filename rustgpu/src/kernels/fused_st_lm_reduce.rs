// Stage `lm_reduce` (id S_LM_REDUCE = 31). Contract: ../fused.rs.
// Wave-8 Single-Path Native MXFP8 LM-Reduce + O(1) Per-CTA Top-32 Pigeonhole Merge:
//   1. `PART_CTA_TOP32` (Decode `M=1`, Verify `M<=8`, Batch `M<=8`): pops directly from each
//      CTA's descending-sorted Top-32 `(val, idx)` buffer (`256 B/CTA/row`) via 2 scalar
//      `ld.global.cg.u32` loads per pop and `2` packed 5-bit cursor GPRs (`cur_lo`, `cur_hi`),
//      eliminating `19 x 672` uncached serial vocab scans (`0`-ULP identical to full-vocab Top-K).
//   2. `PART_CONTIG_TILE16` (Batch `M = 9..=16`): exact tile-16 Pigeonhole scan fallback.
//   3. Native MXFP8-only: zero BF16 switches, zero sidecars, zero legacy BF16 partition arms.
use super::fused::Ctx;
use super::*;

#[inline(always)]
fn fold1(best: f32, bidx: i32, vbits: u32, ibits: u32) -> (f32, i32) {
    let v = f32::from_bits(vbits);
    let i = ibits as i32;
    if i >= 0 && !v.is_nan() && (bidx < 0 || v > best || (v == best && i < bidx)) {
        (v, i)
    } else {
        (best, bidx)
    }
}

/// Original launch grid: one CTA for the whole reduction.
pub const GRID: (u32, u32) = (1, 1);
/// Original block was (256,1,1) = the fused CTA, so all threads run.
pub const BLOCK: usize = 256;
/// SV[256] f32 at 0..256, SI[256] i32 at 256..512.
pub const SH_F32: usize = 512;

const _: () = assert!(GRID.0 == 1 && GRID.1 == 1);
const _: () = assert!(BLOCK == super::fused::FUSED_THREADS);
const _: () = assert!(SH_F32 == 2 * BLOCK);
const _: () = assert!(super::fused_st_sample::CTA_FOLD_SLOTS == super::fused::FUSED_CTAS);
const _: () = assert!(super::fused_st_sample::GRID.0 == 31040 && super::fused_st_sample::GRID.1 == 1);
const _: () = assert!(super::fused_st_sample::BLOCK / 32 == 8);
const _: () = assert!(super::fused_st_sample::SH_F32 == 64 + 2560);

const BASE: usize = super::fused::S_LM_REDUCE as usize * super::fused::ARG_STRIDE;
pub(crate) const A_VALS: usize = BASE + 0;
pub(crate) const A_IDX: usize = BASE + 1;
pub(crate) const A_OUT: usize = BASE + 2;
pub(crate) const A_N: usize = BASE + 3;

// Self-resetting device counters on `S_LM_REDUCE` unused tail cache line `[2032..2048)`.
pub(crate) const V_ARR_CTR: usize = BASE + 61; // 2045
pub(crate) const A_DYN_CTR: usize = BASE + 62; // 2046
pub(crate) const A_ARR_CTR: usize = BASE + 63; // 2047
const _: () = assert!(
    V_ARR_CTR == 2045
        && A_DYN_CTR == 2046
        && A_ARR_CTR == 2047
        && V_ARR_CTR - BASE >= 48
        && A_ARR_CTR - BASE < super::fused::ARG_STRIDE
);

// Verify-mode multi-row operand slots `[32..35)` inside `S_LM_REDUCE`.
pub(crate) const V_VALS: usize = BASE + 32;
pub(crate) const V_IDX: usize = BASE + 33;
pub(crate) const V_OUT: usize = BASE + 34;
const VERIFY_W: u32 = super::fused::VERIFY_ROWS_MAX;
const VERIFY_PROP_TOKS_SLOT: usize = 37 * super::fused::ARG_STRIDE + 1; // 2369 (`d_tok_bank`)
const BATCH_MAX_ROWS: u32 = 16;

// Window 93 Multi-Session Batch ABI.
const BATCH_META_SID: usize = 93;
const B_META_BASE: usize = BATCH_META_SID * super::fused::ARG_STRIDE;
const B_ROW_META_PTR: usize = B_META_BASE + 0; // 5952
const B_TOKENS_OUT_PTR: usize = B_META_BASE + 4; // 5956
const B_HEAD_MAXV_PTR: usize = B_META_BASE + 6; // 5958
const B_HEAD_MAXI_PTR: usize = B_META_BASE + 7; // 5959

// Window 94 8-node Distinct-Child Gumbel-Tree ABI (`SPEC_FLAG_TREE2_VERIFY`).
const W94_SPEC_MODE_FLAGS: usize = 94 * super::fused::ARG_STRIDE + 50; // 6066
const SPEC_FLAG_COPY_INDEX_BYPASS: u64 = 1u64 << 3; // 8
const SPEC_FLAG_TREE2_VERIFY: u64 = 1u64 << 8; // 256
const W94_TREE2_POS_DELTAS: usize = 94 * super::fused::ARG_STRIDE + 61; // 6077
const W94_TREE2_WIN_PATH_PTR: usize = 94 * super::fused::ARG_STRIDE + 62; // 6078
const TREE2_CANONICAL_DELTAS: u64 = 0x1040_2100_2121_3210;

// Wave-7 Fused In-Kernel Top-K (`<= 32`) + Top-P + Min-P + Coupled Gumbel-Max ABI.
const SAMPLE_BASE_S: usize = 20 * super::fused::ARG_STRIDE; // 1280
const S_VOCAB_SLOT: usize = SAMPLE_BASE_S + 5; // 1285
const S_STEP_SLOT: usize = SAMPLE_BASE_S + 7; // 1287
const S_LAST_SLOT: usize = SAMPLE_BASE_S + 8; // 1288
const S_SEED_SLOT: usize = SAMPLE_BASE_S + 9; // 1289
const S_TEMP_SLOT: usize = SAMPLE_BASE_S + 10; // 1290
const S_PENALTY_SLOT: usize = SAMPLE_BASE_S + 11; // 1291
const S_V_POSB_SLOT: usize = SAMPLE_BASE_S + 35; // 1315
const S_V_LOGITS_OUT_SLOT: usize = SAMPLE_BASE_S + 37; // 1317
const S_V_STEP_SLOT: usize = SAMPLE_BASE_S + 38; // 1318
const S_V_SEED_SLOT: usize = SAMPLE_BASE_S + 39; // 1319
const S_V_TEMP_SLOT: usize = SAMPLE_BASE_S + 40; // 1320
const S_LOGITS_SCRATCH_SLOT: usize = SAMPLE_BASE_S + 52; // 1332
const S_TOPK_SLOT: usize = SAMPLE_BASE_S + 53; // 1333
const S_TOPP_SLOT: usize = SAMPLE_BASE_S + 54; // 1334
const S_MINP_SLOT: usize = SAMPLE_BASE_S + 55; // 1335
const S_V_TOPK_SLOT: usize = SAMPLE_BASE_S + 56; // 1336
const S_V_TOPP_SLOT: usize = SAMPLE_BASE_S + 57; // 1337
const S_V_MINP_SLOT: usize = SAMPLE_BASE_S + 58; // 1338
const B_LOGITS_OUT_PTR_S: usize = B_META_BASE + 5; // 5957
const B_MIN_P_BITS_S: usize = B_META_BASE + 17; // 5969
const META_STRIDE_BYTES_S: u64 = 64;
const META_OFF_RNG_SEED_S: u64 = 0x2C;
const META_OFF_TEMP_BITS_S: u64 = 0x30;
const META_OFF_TOP_P_BF16_S: u64 = 0x34;
const META_OFF_TOP_K_S: u64 = 0x36;
const META_OFF_FLAGS_S: u64 = 0x3A;
const BATCH_ROW_DECODE_S: u16 = 1 << 1;
const BATCH_ROW_FINAL_PREFILL_S: u16 = 1 << 3;
const PART_CTA_TOP32: u32 = 0;
const PART_CONTIG_TILE16: u32 = 1;

const _: () = assert!(
    VERIFY_PROP_TOKS_SLOT == 2369
        && V_OUT - BASE < super::fused::ARG_STRIDE
        && B_ROW_META_PTR == 5952
        && B_TOKENS_OUT_PTR == 5956
        && B_LOGITS_OUT_PTR_S == 5957
        && B_HEAD_MAXV_PTR == 5958
        && B_HEAD_MAXI_PTR == 5959
        && B_MIN_P_BITS_S == 5969
        && W94_SPEC_MODE_FLAGS == 6066
        && SPEC_FLAG_COPY_INDEX_BYPASS == 8
        && SPEC_FLAG_TREE2_VERIFY == 256
        && W94_TREE2_POS_DELTAS == 6077
        && W94_TREE2_WIN_PATH_PTR == 6078
        && (BATCH_MAX_ROWS as usize) <= super::fused::FUSED_CTAS
        && S_VOCAB_SLOT == 1285
        && S_STEP_SLOT == 1287
        && S_LAST_SLOT == 1288
        && S_SEED_SLOT == 1289
        && S_TEMP_SLOT == 1290
        && S_PENALTY_SLOT == 1291
        && S_V_POSB_SLOT == 1315
        && S_V_LOGITS_OUT_SLOT == 1317
        && S_V_STEP_SLOT == 1318
        && S_V_SEED_SLOT == 1319
        && S_V_TEMP_SLOT == 1320
        && S_LOGITS_SCRATCH_SLOT == 1332
        && S_TOPK_SLOT == 1333
        && S_TOPP_SLOT == 1334
        && S_MINP_SLOT == 1335
        && S_V_TOPK_SLOT == 1336
        && S_V_TOPP_SLOT == 1337
        && S_V_MINP_SLOT == 1338
);

#[inline(always)]
fn fold_pair(best: f32, bidx: i32, v: f32, i: i32) -> (f32, i32) {
    if i >= 0 && !v.is_nan() && (bidx < 0 || v > best || (v == best && i < bidx)) {
        (v, i)
    } else {
        (best, bidx)
    }
}

#[inline(always)]
unsafe fn warp_argmax_5(mut best: f32, mut bidx: i32) -> (f32, i32) {
    let ov16 = warp::shuffle_xor_f32(best, 16);
    let oi16 = warp::shuffle_xor(bidx as u32, 16) as i32;
    (best, bidx) = fold_pair(best, bidx, ov16, oi16);
    let ov8 = warp::shuffle_xor_f32(best, 8);
    let oi8 = warp::shuffle_xor(bidx as u32, 8) as i32;
    (best, bidx) = fold_pair(best, bidx, ov8, oi8);
    let ov4 = warp::shuffle_xor_f32(best, 4);
    let oi4 = warp::shuffle_xor(bidx as u32, 4) as i32;
    (best, bidx) = fold_pair(best, bidx, ov4, oi4);
    let ov2 = warp::shuffle_xor_f32(best, 2);
    let oi2 = warp::shuffle_xor(bidx as u32, 2) as i32;
    (best, bidx) = fold_pair(best, bidx, ov2, oi2);
    let ov1 = warp::shuffle_xor_f32(best, 1);
    let oi1 = warp::shuffle_xor(bidx as u32, 1) as i32;
    fold_pair(best, bidx, ov1, oi1)
}

#[inline(always)]
unsafe fn warp_argmax_3(mut best: f32, mut bidx: i32) -> (f32, i32) {
    let ov4 = warp::shuffle_xor_f32(best, 4);
    let oi4 = warp::shuffle_xor(bidx as u32, 4) as i32;
    (best, bidx) = fold_pair(best, bidx, ov4, oi4);
    let ov2 = warp::shuffle_xor_f32(best, 2);
    let oi2 = warp::shuffle_xor(bidx as u32, 2) as i32;
    (best, bidx) = fold_pair(best, bidx, ov2, oi2);
    let ov1 = warp::shuffle_xor_f32(best, 1);
    let oi1 = warp::shuffle_xor(bidx as u32, 1) as i32;
    fold_pair(best, bidx, ov1, oi1)
}

#[inline(always)]
unsafe fn ld_v4_u32_ro(p: *const u32) -> (u32, u32, u32, u32) {
    let (a, b, c, d): (u32, u32, u32, u32);
    cuda_device::ptx_asm!(
        "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
        out("=r") a,
        out("=r") b,
        out("=r") c,
        out("=r") d,
        in("l") p,
    );
    (a, b, c, d)
}

#[inline(always)]
unsafe fn ld_cg_v4_u32_ro(p: *const u32) -> (u32, u32, u32, u32) {
    let (a, b, c, d): (u32, u32, u32, u32);
    cuda_device::ptx_asm!(
        "ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];",
        out("=r") a,
        out("=r") b,
        out("=r") c,
        out("=r") d,
        in("l") p,
    );
    (a, b, c, d)
}

#[inline(always)]
unsafe fn ld_cg_u32_ro(p: *const u32) -> u32 {
    let a: u32;
    cuda_device::ptx_asm!(
        "ld.global.cg.u32 %0, [%1];",
        out("=r") a,
        in("l") p,
    );
    a
}

#[inline(always)]
unsafe fn ld_cg_u32(p: *const u32) -> u32 {
    let a: u32;
    cuda_device::ptx_asm!(
        "ld.global.cg.u32 %0, [%1];",
        out("=r") a,
        in("l") p,
        clobber("memory"),
    );
    a
}

#[inline(always)]
unsafe fn ld_cg_f32(p: *const f32) -> f32 {
    let v: f32;
    cuda_device::ptx_asm!(
        "ld.global.cg.f32 %0, [%1];",
        out("=f") v,
        in("l") p,
    );
    v
}

#[inline(always)]
unsafe fn st_global_u32(p: *mut u32, v: u32) {
    cuda_device::ptx_asm!(
        "st.global.u32 [%0], %1;",
        in("l") p,
        in("r") v,
        clobber("memory"),
    );
}

#[inline(always)]
fn norm_top_k(raw: u64) -> u32 {
    if raw > 32 { 32u32 } else { raw as u32 }
}

#[inline(always)]
fn norm_top_p(bits: u32) -> f32 {
    if bits == 0 {
        return 1.0f32;
    }
    let p = f32::from_bits(bits);
    if p > 0.0f32 && p < 1.0f32 { p } else { 1.0f32 }
}

#[inline(always)]
fn norm_min_p(bits: u32) -> f32 {
    if bits == 0 {
        return 0.0f32;
    }
    let m = f32::from_bits(bits);
    if m > 0.0f32 && m < 1.0f32 { m } else { 0.0f32 }
}

#[inline(always)]
fn top_filter_active(temp: f32, logits_u: u64, top_k: u32, top_p: f32, min_p: f32) -> bool {
    temp > 0.0f32
        && logits_u != 0
        && (top_k > 0 || (top_p > 0.0f32 && top_p < 1.0f32) || (min_p > 0.0f32 && min_p < 1.0f32))
}

#[inline(always)]
fn lm_gumbel_noise_premixed(premixed_seed: u32, v: u32) -> f32 {
    let mut x = premixed_seed.wrapping_add(v.wrapping_mul(2654435761));
    x ^= x >> 16;
    x = x.wrapping_mul(2246822519);
    x ^= x >> 13;
    x = x.wrapping_mul(3266489917);
    x ^= x >> 16;
    let u = ((x >> 8) as f32) * (1.0 / 16777216.0);
    let u = if u > 1e-7 { u } else { 1e-7 };
    -((-u.ln()).ln())
}

#[inline(always)]
unsafe fn lm_load_decode_params(args_u: u64, dt_u: u64) -> (u32, u32, f32) {
    let w_step = arg_u64(args_u, S_STEP_SLOT) as u32;
    let w_last = arg_u64(args_u, S_LAST_SLOT) as u32;
    let w_seed = arg_u64(args_u, S_SEED_SLOT) as u32;
    let w_temp = arg_u64(args_u, S_TEMP_SLOT) as u32;
    let w_pen = arg_u64(args_u, S_PENALTY_SLOT) as u32;
    if (w_step | w_last | w_seed | w_temp | w_pen) == 0 {
        if dt_u != 0 {
            let su = mg_ptr(dt_u as *const u64, MG_D_SAMP_U32) as *const u32;
            let sf = mg_ptr(dt_u as *const u64, MG_D_SAMP_F32) as *const f32;
            (*su, *su.add(2), *sf)
        } else {
            (0u32, 0u32, 0.0f32)
        }
    } else {
        (w_step, w_seed, f32::from_bits(w_temp))
    }
}

#[inline(always)]
unsafe fn verify_row_premixed_seed(args_u: u64, row: u32) -> u32 {
    let v_seed = arg_u64(args_u, S_V_SEED_SLOT) as u32;
    let v_step = arg_u64(args_u, S_V_STEP_SLOT) as u32;
    let mode_flags = arg_u64(args_u, W94_SPEC_MODE_FLAGS);
    let tree2_on = arg_u64(args_u, B_ROW_META_PTR) == 0
        && (mode_flags & SPEC_FLAG_TREE2_VERIFY) != 0
        && (mode_flags & SPEC_FLAG_COPY_INDEX_BYPASS) == 0;
    let delta = if tree2_on {
        let raw_d = arg_u64(args_u, W94_TREE2_POS_DELTAS);
        let deltas = if raw_d != 0 {
            raw_d
        } else {
            TREE2_CANONICAL_DELTAS
        };
        ((deltas >> ((row as usize) * 4)) & 0xF) as u32
    } else {
        let posb = arg_u64(args_u, S_V_POSB_SLOT) as *const i32;
        if !posb.is_null() {
            (*posb.add(2 * (row as usize)) - *posb) as u32
        } else {
            row
        }
    };
    let step_key = v_step.wrapping_add(delta);
    v_seed
        .wrapping_mul(1664525)
        .wrapping_add(step_key.wrapping_mul(1013904223))
}

#[inline(always)]
fn sanitize_slot(vbits: u32, ibits: u32) -> (f32, i32) {
    let v = f32::from_bits(vbits);
    let i = ibits as i32;
    if i >= 0 && v > f32::NEG_INFINITY {
        (v, i)
    } else {
        (f32::NEG_INFINITY, -1i32)
    }
}

#[inline(always)]
fn fold_pair_cta(
    best: f32,
    bidx: i32,
    bcta: u32,
    v: f32,
    i: i32,
    c: u32,
) -> (f32, i32, u32) {
    if i >= 0 && v > f32::NEG_INFINITY && (bidx < 0 || v > best || (v == best && i < bidx)) {
        (v, i, c)
    } else {
        (best, bidx, bcta)
    }
}

#[inline(always)]
unsafe fn warp_argmax_cta_5(mut best: f32, mut bidx: i32, mut bcta: u32) -> (f32, i32, u32) {
    let ov16 = warp::shuffle_xor_f32(best, 16);
    let oi16 = warp::shuffle_xor(bidx as u32, 16) as i32;
    let oc16 = warp::shuffle_xor(bcta, 16);
    (best, bidx, bcta) = fold_pair_cta(best, bidx, bcta, ov16, oi16, oc16);
    let ov8 = warp::shuffle_xor_f32(best, 8);
    let oi8 = warp::shuffle_xor(bidx as u32, 8) as i32;
    let oc8 = warp::shuffle_xor(bcta, 8);
    (best, bidx, bcta) = fold_pair_cta(best, bidx, bcta, ov8, oi8, oc8);
    let ov4 = warp::shuffle_xor_f32(best, 4);
    let oi4 = warp::shuffle_xor(bidx as u32, 4) as i32;
    let oc4 = warp::shuffle_xor(bcta, 4);
    (best, bidx, bcta) = fold_pair_cta(best, bidx, bcta, ov4, oi4, oc4);
    let ov2 = warp::shuffle_xor_f32(best, 2);
    let oi2 = warp::shuffle_xor(bidx as u32, 2) as i32;
    let oc2 = warp::shuffle_xor(bcta, 2);
    (best, bidx, bcta) = fold_pair_cta(best, bidx, bcta, ov2, oi2, oc2);
    let ov1 = warp::shuffle_xor_f32(best, 1);
    let oi1 = warp::shuffle_xor(bidx as u32, 1) as i32;
    let oc1 = warp::shuffle_xor(bcta, 1);
    fold_pair_cta(best, bidx, bcta, ov1, oi1, oc1)
}

/// Cooperative 1-warp scan over CTA `win_cta`'s contiguous tile-16 slab (used ONLY by Batch `M > 8`).
#[inline(always)]
unsafe fn cta_next_best_tile16_cg(
    logits_row: *const f32,
    vocab_u: u32,
    win_cta: u32,
    win_v: f32,
    win_i: i32,
    lane: u32,
) -> (f32, i32) {
    let f_ctas = super::fused::FUSED_CTAS as u64;
    let total_tiles = ((vocab_u + 15) >> 4) as u64;
    let s_raw = (((win_cta as u64 * total_tiles) / f_ctas) as u32) << 4;
    let e_raw = ((((win_cta as u64 + 1) * total_tiles) / f_ctas) as u32) << 4;
    let v_s = if s_raw < vocab_u { s_raw } else { vocab_u };
    let v_e = if e_raw < vocab_u { e_raw } else { vocab_u };
    let mut next_v = f32::NEG_INFINITY;
    let mut next_i = -1i32;
    let mut v = v_s + lane;
    while v < v_e {
        let val = ld_cg_f32(logits_row.add(v as usize));
        let vi = v as i32;
        if val > f32::NEG_INFINITY
            && (val < win_v || (val == win_v && vi > win_i))
            && (next_i < 0 || val > next_v || (val == next_v && vi < next_i))
        {
            next_v = val;
            next_i = vi;
        }
        v += 32;
    }
    warp_argmax_5(next_v, next_i)
}

/// Shared 1-warp exact Pigeonhole Top-K (`<= 32`) + Top-P + Min-P + Restriction-Invariant Coupled
/// Gumbel-Max sampler (`0 B` SMEM, `0` CTA barriers, `0` `.local` arrays, `~52` peak GPRs << `128`):
/// - `PART_CTA_TOP32` (Decode `M=1`, Verify `M<=8`, Batch `M<=8`): O(1) pop via `2` scalar
///   `ld.global.cg.u32` loads on `owner_lane` + `2` packed 5-bit cursor GPRs (`cur_lo`, `cur_hi`).
/// - `PART_CONTIG_TILE16` (Batch `M = 9..=16`): exact tile-16 scan over `logits_row`.
#[inline(always)]
unsafe fn pigeonhole_sample_warp_cg(
    vq_u: u64,
    iq_u: u64,
    logits_row_u: u64,
    n_u: u32,
    vocab_u: u32,
    part_kind: u32,
    k_cap: u32,
    mut temp: f32,
    mut eff_top_p: f32,
    mut eff_min_p: f32,
    mut premixed_seed: u32,
    mut lane: u32,
) -> u32 {
    let vq = vq_u as *const u32;
    let iq = iq_u as *const u32;
    let e0 = lane << 2;
    let e1 = e0 + 128;
    let e2 = e0 + 256;

    let mut cv0: f32;
    let mut ci0: i32;
    let mut cv1: f32;
    let mut ci1: i32;
    let mut cv2: f32;
    let mut ci2: i32;
    let mut cv3: f32;
    let mut ci3: i32;
    let mut cv4: f32;
    let mut ci4: i32;
    let mut cv5: f32;
    let mut ci5: i32;
    let mut cv6: f32;
    let mut ci6: i32;
    let mut cv7: f32;
    let mut ci7: i32;
    let mut cv8 = f32::NEG_INFINITY;
    let mut ci8 = -1i32;
    let mut cv9 = f32::NEG_INFINITY;
    let mut ci9 = -1i32;
    let mut cv10 = f32::NEG_INFINITY;
    let mut ci10 = -1i32;
    let mut cv11 = f32::NEG_INFINITY;
    let mut ci11 = -1i32;
    // 12 x 5-bit per-CTA Top-32 cursors packed in 2 GPRs (`0` -> next index `1`, ..., `31` -> done).
    let mut cur_lo = 0u32;
    let mut cur_hi = 0u32;

    if n_u == super::fused::FUSED_CTAS as u32 && ((vq_u | iq_u) & 15) == 0 {
        let (v00, v01, v02, v03) = ld_cg_v4_u32_ro(vq.add(e0 as usize));
        let (i00, i01, i02, i03) = ld_cg_v4_u32_ro(iq.add(e0 as usize));
        let (v10, v11, v12, v13) = ld_cg_v4_u32_ro(vq.add(e1 as usize));
        let (i10, i11, i12, i13) = ld_cg_v4_u32_ro(iq.add(e1 as usize));
        (cv0, ci0) = sanitize_slot(v00, i00);
        (cv1, ci1) = sanitize_slot(v01, i01);
        (cv2, ci2) = sanitize_slot(v02, i02);
        (cv3, ci3) = sanitize_slot(v03, i03);
        (cv4, ci4) = sanitize_slot(v10, i10);
        (cv5, ci5) = sanitize_slot(v11, i11);
        (cv6, ci6) = sanitize_slot(v12, i12);
        (cv7, ci7) = sanitize_slot(v13, i13);
        if lane < 30 {
            let (v20, v21, v22, v23) = ld_cg_v4_u32_ro(vq.add(e2 as usize));
            let (i20, i21, i22, i23) = ld_cg_v4_u32_ro(iq.add(e2 as usize));
            (cv8, ci8) = sanitize_slot(v20, i20);
            (cv9, ci9) = sanitize_slot(v21, i21);
            (cv10, ci10) = sanitize_slot(v22, i22);
            (cv11, ci11) = sanitize_slot(v23, i23);
        }
    } else {
        macro_rules! ld_one_slot {
            ($idx:expr) => {{
                let c = $idx;
                if c < n_u {
                    sanitize_slot(ld_cg_u32(vq.add(c as usize)), ld_cg_u32(iq.add(c as usize)))
                } else {
                    (f32::NEG_INFINITY, -1i32)
                }
            }};
        }
        (cv0, ci0) = ld_one_slot!(e0);
        (cv1, ci1) = ld_one_slot!(e0 + 1);
        (cv2, ci2) = ld_one_slot!(e0 + 2);
        (cv3, ci3) = ld_one_slot!(e0 + 3);
        (cv4, ci4) = ld_one_slot!(e1);
        (cv5, ci5) = ld_one_slot!(e1 + 1);
        (cv6, ci6) = ld_one_slot!(e1 + 2);
        (cv7, ci7) = ld_one_slot!(e1 + 3);
        (cv8, ci8) = ld_one_slot!(e2);
        (cv9, ci9) = ld_one_slot!(e2 + 1);
        (cv10, ci10) = ld_one_slot!(e2 + 2);
        (cv11, ci11) = ld_one_slot!(e2 + 3);
    }

    let mut my_z = f32::NEG_INFINITY;
    let mut my_id = -1i32;
    let mut z0 = 0.0f32;
    let mut sum_w = 0.0f32;
    let mut s_last = 0u32;
    let mut found_any = false;
    let mut s = 0u32;
    while s < k_cap {
        cuda_device::ptx_asm!("", inout("+r") s);
        let mut bv = cv0;
        let mut bi = ci0;
        let mut bc = e0;
        (bv, bi, bc) = fold_pair_cta(bv, bi, bc, cv1, ci1, e0 + 1);
        (bv, bi, bc) = fold_pair_cta(bv, bi, bc, cv2, ci2, e0 + 2);
        (bv, bi, bc) = fold_pair_cta(bv, bi, bc, cv3, ci3, e0 + 3);
        (bv, bi, bc) = fold_pair_cta(bv, bi, bc, cv4, ci4, e1);
        (bv, bi, bc) = fold_pair_cta(bv, bi, bc, cv5, ci5, e1 + 1);
        (bv, bi, bc) = fold_pair_cta(bv, bi, bc, cv6, ci6, e1 + 2);
        (bv, bi, bc) = fold_pair_cta(bv, bi, bc, cv7, ci7, e1 + 3);
        (bv, bi, bc) = fold_pair_cta(bv, bi, bc, cv8, ci8, e2);
        (bv, bi, bc) = fold_pair_cta(bv, bi, bc, cv9, ci9, e2 + 1);
        (bv, bi, bc) = fold_pair_cta(bv, bi, bc, cv10, ci10, e2 + 2);
        (bv, bi, bc) = fold_pair_cta(bv, bi, bc, cv11, ci11, e2 + 3);

        let (win_v, win_i, win_cta) = warp_argmax_cta_5(bv, bi, bc);
        if win_i < 0 || !(win_v > f32::NEG_INFINITY) {
            break;
        }
        if lane == s {
            my_z = win_v;
            my_id = win_i;
        }
        if s == 0 {
            z0 = win_v;
        }
        let w_s = ((win_v - z0) / temp).exp();
        sum_w += w_s;
        s_last = s;
        found_any = true;

        if s + 1 == k_cap {
            break;
        }
        if s >= 1 {
            let min_p_done = eff_min_p > 0.0f32 && w_s < eff_min_p;
            let top_p_done = eff_top_p < 1.0f32
                && sum_w >= eff_top_p * (sum_w + ((k_cap - 1 - s) as f32) * w_s);
            if min_p_done || top_p_done {
                break;
            }
        }

        let owner_lane = (win_cta >> 2) & 31;
        let owner_slot = ((win_cta >> 7) << 2) | (win_cta & 3);
        let (next_v, next_i) = if part_kind == PART_CTA_TOP32 {
            if lane == owner_lane {
                let is_hi = owner_slot >= 6;
                let sh = (if is_hi { owner_slot - 6 } else { owner_slot }) * 5;
                let word = if is_hi { cur_hi } else { cur_lo };
                let raw = (word >> sh) & 31;
                if raw < 31 {
                    let c = raw + 1;
                    let new_word = (word & !(31u32 << sh)) | (c << sh);
                    if is_hi {
                        cur_hi = new_word;
                    } else {
                        cur_lo = new_word;
                    }
                    let base = (logits_row_u as *const u32).add((win_cta as usize) * 64);
                    let vb = ld_cg_u32_ro(base.add(c as usize));
                    let ib = ld_cg_u32_ro(base.add(32 + (c as usize)));
                    sanitize_slot(vb, ib)
                } else {
                    (f32::NEG_INFINITY, -1i32)
                }
            } else {
                (f32::NEG_INFINITY, -1i32)
            }
        } else {
            cta_next_best_tile16_cg(
                logits_row_u as *const f32,
                vocab_u,
                win_cta,
                win_v,
                win_i,
                lane,
            )
        };
        if lane == owner_lane {
            match owner_slot {
                0 => {
                    cv0 = next_v;
                    ci0 = next_i;
                }
                1 => {
                    cv1 = next_v;
                    ci1 = next_i;
                }
                2 => {
                    cv2 = next_v;
                    ci2 = next_i;
                }
                3 => {
                    cv3 = next_v;
                    ci3 = next_i;
                }
                4 => {
                    cv4 = next_v;
                    ci4 = next_i;
                }
                5 => {
                    cv5 = next_v;
                    ci5 = next_i;
                }
                6 => {
                    cv6 = next_v;
                    ci6 = next_i;
                }
                7 => {
                    cv7 = next_v;
                    ci7 = next_i;
                }
                8 => {
                    cv8 = next_v;
                    ci8 = next_i;
                }
                9 => {
                    cv9 = next_v;
                    ci9 = next_i;
                }
                10 => {
                    cv10 = next_v;
                    ci10 = next_i;
                }
                _ => {
                    cv11 = next_v;
                    ci11 = next_i;
                }
            }
        }
        s += 1;
    }

    if !found_any {
        return 0u32;
    }

    // Phase fence: release all 26 CTA-slot/cursor GPRs before prefix scan & Gumbel draw.
    cuda_device::ptx_asm!(
        "",
        inout("+f") my_z,
        inout("+r") my_id,
        inout("+f") z0,
        inout("+r") s_last,
        inout("+f") temp,
        inout("+f") eff_top_p,
        inout("+f") eff_min_p,
        inout("+r") premixed_seed,
        inout("+r") lane,
    );

    let active_lane = lane <= s_last && my_id >= 0;
    let w = if active_lane {
        ((my_z - z0) / temp).exp()
    } else {
        0.0f32
    };

    let mut incl_w = w;
    let u1 = warp::shuffle_up_f32(incl_w, 1);
    if lane >= 1 {
        incl_w += u1;
    }
    let u2 = warp::shuffle_up_f32(incl_w, 2);
    if lane >= 2 {
        incl_w += u2;
    }
    let u4 = warp::shuffle_up_f32(incl_w, 4);
    if lane >= 4 {
        incl_w += u4;
    }
    let u8 = warp::shuffle_up_f32(incl_w, 8);
    if lane >= 8 {
        incl_w += u8;
    }
    let u16 = warp::shuffle_up_f32(incl_w, 16);
    if lane >= 16 {
        incl_w += u16;
    }

    let z_tot = warp::shuffle_f32(incl_w, s_last);
    let excl_w = incl_w - w;
    let keep = (lane == 0 && my_id >= 0)
        || (active_lane
            && w >= eff_min_p
            && (eff_top_p >= 1.0f32 || excl_w < eff_top_p * z_tot));

    let (score, cand_id) = if keep {
        let g = lm_gumbel_noise_premixed(premixed_seed, my_id as u32);
        (my_z / temp + g, my_id)
    } else {
        (f32::NEG_INFINITY, -1i32)
    };
    let (_, win_tok) = warp_argmax_5(score, cand_id);
    if win_tok >= 0 { win_tok as u32 } else { 0u32 }
}

#[inline(always)]
unsafe fn reduce_one_row(cx: &Ctx, vals: *const f32, idx: *const i32, out: *mut u32, n: i32) {
    let sv = cx.sh_f32(0);
    let si = cx.sh_f32(256) as *mut i32;
    let tid = cx.tid;
    let warp = tid >> 5;
    let lane = tid & 31;

    let mut best = f32::NEG_INFINITY;
    let mut bidx = -1i32;

    let vq = vals as *const u32;
    let iq = idx as *const u32;
    if (n & 3) == 0 && (((vq as u64) | (iq as u64)) & 15) == 0 {
        let mut e = tid << 2;
        while e < n as usize {
            let (w0, w1, w2, w3) = ld_v4_u32_ro(vq.add(e));
            let (x0, x1, x2, x3) = ld_v4_u32_ro(iq.add(e));
            let r1 = fold1(best, bidx, w0, x0);
            let r2 = fold1(r1.0, r1.1, w1, x1);
            let r3 = fold1(r2.0, r2.1, w2, x2);
            let r4 = fold1(r3.0, r3.1, w3, x3);
            best = r4.0;
            bidx = r4.1;
            e += 256 << 2;
        }
    } else {
        let mut j = tid;
        while j < n as usize {
            let v = *vals.add(j);
            let i = *idx.add(j);
            (best, bidx) = fold_pair(best, bidx, v, i);
            j += 256;
        }
    }

    (best, bidx) = warp_argmax_5(best, bidx);
    if lane == 0 {
        *sv.add(warp) = best;
        *si.add(warp) = bidx;
    }
    cx.sync_n(BLOCK as u32);

    if tid < 32 {
        let (wv, wi) = if tid < 8 {
            (*sv.add(tid), *si.add(tid))
        } else {
            (f32::NEG_INFINITY, -1i32)
        };
        let (_, wi) = warp_argmax_3(wv, wi);
        if tid == 0 {
            *out = if wi >= 0 { wi as u32 } else { 0 };
        }
    }
}

/// Fused L2-coherent single-row reduce called directly by the winning last CTA inside
/// `fused_st_sample::run_fused_collapse_sample_reduce`.
#[inline(always)]
pub(crate) unsafe fn reduce_one_row_cg(
    cx: &Ctx,
    args_in: u64,
    dt_in: u64,
    vals: *const f32,
    idx: *const i32,
    out: *mut u32,
    n: i32,
) {
    let mut vq_u = vals as u64;
    let mut iq_u = idx as u64;
    let mut out_u = out as u64;
    let mut args_u = args_in;
    let mut dt_u = dt_in;
    let tid_u: u32;
    cuda_device::ptx_asm!(
        "{ .reg .u32 %%tx, %%ty; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %5, %%ty, 32, %%tx; }",
        inout("+l") vq_u,
        inout("+l") iq_u,
        inout("+l") out_u,
        inout("+l") args_u,
        inout("+l") dt_u,
        out("=r") tid_u,
        clobber("memory"),
    );

    let n_u = if n > 0 { n as u32 } else { 0u32 };

    let a_logits_u = if args_u != 0 && n_u <= 384 {
        arg_u64(args_u, S_LOGITS_SCRATCH_SLOT)
    } else {
        0u64
    };
    if a_logits_u != 0 {
        let (step, seed, temp) = lm_load_decode_params(args_u, dt_u);
        let top_k = norm_top_k(arg_u64(args_u, S_TOPK_SLOT));
        let top_p = norm_top_p(arg_u64(args_u, S_TOPP_SLOT) as u32);
        let min_p = norm_min_p(arg_u64(args_u, S_MINP_SLOT) as u32);
        if top_filter_active(temp, a_logits_u, top_k, top_p, min_p) {
            if tid_u < 32 {
                let mut f_args = args_u;
                let mut f_vq = vq_u;
                let mut f_iq = iq_u;
                let mut f_out = out_u;
                let mut f_logits = a_logits_u;
                let mut f_n = n_u;
                let mut f_lane = tid_u;
                let mut f_temp = temp;
                let mut f_topk = top_k;
                let mut f_topp = top_p;
                let mut f_minp = min_p;
                let mut f_premixed = seed
                    .wrapping_mul(1664525)
                    .wrapping_add(step.wrapping_mul(1013904223));
                cuda_device::ptx_asm!(
                    "",
                    inout("+l") f_args,
                    inout("+l") f_vq,
                    inout("+l") f_iq,
                    inout("+l") f_out,
                    inout("+l") f_logits,
                    inout("+r") f_n,
                    inout("+r") f_lane,
                    inout("+f") f_temp,
                    inout("+r") f_topk,
                    inout("+f") f_topp,
                    inout("+f") f_minp,
                    inout("+r") f_premixed,
                    clobber("memory"),
                );
                let vocab_u = arg_u64(f_args, S_VOCAB_SLOT) as u32;
                let k_cap = if f_topk > 0 { f_topk } else { 32u32 };
                let tok = pigeonhole_sample_warp_cg(
                    f_vq,
                    f_iq,
                    f_logits,
                    f_n,
                    vocab_u,
                    PART_CTA_TOP32,
                    k_cap,
                    f_temp,
                    f_topp,
                    f_minp,
                    f_premixed,
                    f_lane,
                );
                if f_lane == 0 {
                    st_global_u32(f_out as *mut u32, tok);
                }
            }
            cuda_device::ptx_asm!("", clobber("memory"));
            return;
        }
    }

    let mut best = f32::NEG_INFINITY;
    let mut bidx = -1i32;

    if (n_u & 3) == 0 && ((vq_u | iq_u) & 15) == 0 {
        let vq = vq_u as *const u32;
        let iq = iq_u as *const u32;
        let mut e = tid_u << 2;
        while e < n_u {
            let (w0, w1, w2, w3) = ld_cg_v4_u32_ro(vq.add(e as usize));
            let (x0, x1, x2, x3) = ld_cg_v4_u32_ro(iq.add(e as usize));
            let r1 = fold1(best, bidx, w0, x0);
            let r2 = fold1(r1.0, r1.1, w1, x1);
            let r3 = fold1(r2.0, r2.1, w2, x2);
            let r4 = fold1(r3.0, r3.1, w3, x3);
            best = r4.0;
            bidx = r4.1;
            e += 256 << 2;
        }
    } else {
        let vq = vq_u as *const u32;
        let iq = iq_u as *const u32;
        let mut j = tid_u;
        while j < n_u {
            let vb = ld_cg_u32(vq.add(j as usize));
            let ib = ld_cg_u32(iq.add(j as usize));
            let r = fold1(best, bidx, vb, ib);
            best = r.0;
            bidx = r.1;
            j += 256;
        }
    }

    cuda_device::ptx_asm!("", clobber("memory"));
    let sv = cx.sh_f32(0);
    let si = cx.sh_f32(256) as *mut i32;
    let warp = (tid_u >> 5) as usize;
    let lane = tid_u & 31;

    (best, bidx) = warp_argmax_5(best, bidx);
    if lane == 0 {
        *sv.add(warp) = best;
        *si.add(warp) = bidx;
    }
    cx.sync_n(BLOCK as u32);

    if tid_u < 32 {
        let (wv, wi) = if tid_u < 8 {
            (*sv.add(tid_u as usize), *si.add(tid_u as usize))
        } else {
            (f32::NEG_INFINITY, -1i32)
        };
        let (_, wi) = warp_argmax_3(wv, wi);
        if tid_u == 0 {
            let out_val = if wi >= 0 { wi as u32 } else { 0 };
            st_global_u32(out_u as *mut u32, out_val);
        }
    }
    cuda_device::ptx_asm!("", clobber("memory"));
}

/// Parallel 8-warp L2-coherent verify row reduce (`1` warp/row across `live_rows <= 8`,
/// O(1) `PART_CTA_TOP32` Pigeonhole merge on Wave-7 `top_filter_active`).
#[inline(always)]
pub(crate) unsafe fn reduce_verify_rows_cg_8warp(
    cx: &Ctx,
    args_in: u64,
    vals_base: *const f32,
    idx_base: *const i32,
    out_base: *mut u32,
    sh_tgt: *mut u32,
    live_rows: u32,
) {
    let _ = cx;
    let mut args_u = args_in;
    let mut vq_base_u = vals_base as u64;
    let mut iq_base_u = idx_base as u64;
    let mut out_base_u = out_base as u64;
    let mut sh_tgt_u = sh_tgt as u64;
    let mut lr_u = live_rows;
    let tid_u: u32;
    cuda_device::ptx_asm!(
        "{ .reg .u32 %%tx, %%ty; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %6, %%ty, 32, %%tx; }",
        inout("+l") args_u,
        inout("+l") vq_base_u,
        inout("+l") iq_base_u,
        inout("+l") out_base_u,
        inout("+l") sh_tgt_u,
        inout("+r") lr_u,
        out("=r") tid_u,
        clobber("memory"),
    );

    let row = tid_u >> 5;
    if row < lr_u {
        const N_SLOTS: u32 = super::fused::FUSED_CTAS as u32;
        const _: () = assert!(super::fused::FUSED_CTAS == 376);
        let lane = tid_u & 31;
        let row_off = (row as usize) * (N_SLOTS as usize);
        let vq = (vq_base_u as *const u32).add(row_off);
        let iq = (iq_base_u as *const u32).add(row_off);

        let v_logits_base = if args_u != 0 {
            arg_u64(args_u, S_V_LOGITS_OUT_SLOT)
        } else {
            0u64
        };
        let v_filt = if v_logits_base != 0 {
            let v_temp = f32::from_bits(arg_u64(args_u, S_V_TEMP_SLOT) as u32);
            let v_topk = norm_top_k(arg_u64(args_u, S_V_TOPK_SLOT));
            let v_topp = norm_top_p(arg_u64(args_u, S_V_TOPP_SLOT) as u32);
            let v_minp = norm_min_p(arg_u64(args_u, S_V_MINP_SLOT) as u32);
            top_filter_active(v_temp, v_logits_base, v_topk, v_topp, v_minp)
        } else {
            false
        };

        let tok = if v_filt {
            let mut f_args = args_u;
            let mut f_vq = vq as u64;
            let mut f_iq = iq as u64;
            let mut f_row = row;
            let mut f_lane = lane;
            cuda_device::ptx_asm!(
                "",
                inout("+l") f_args,
                inout("+l") f_vq,
                inout("+l") f_iq,
                inout("+r") f_row,
                inout("+r") f_lane,
                clobber("memory"),
            );
            let v_temp = f32::from_bits(arg_u64(f_args, S_V_TEMP_SLOT) as u32);
            let v_topk = norm_top_k(arg_u64(f_args, S_V_TOPK_SLOT));
            let v_topp = norm_top_p(arg_u64(f_args, S_V_TOPP_SLOT) as u32);
            let v_minp = norm_min_p(arg_u64(f_args, S_V_MINP_SLOT) as u32);
            let vocab_u = arg_u64(f_args, S_VOCAB_SLOT) as u32;
            let logits_row_u =
                arg_u64(f_args, S_V_LOGITS_OUT_SLOT) + (f_row as u64) * (vocab_u as u64) * 4;
            let premixed = verify_row_premixed_seed(f_args, f_row);
            let k_cap = if v_topk > 0 { v_topk } else { 32u32 };
            pigeonhole_sample_warp_cg(
                f_vq,
                f_iq,
                logits_row_u,
                N_SLOTS,
                vocab_u,
                PART_CTA_TOP32,
                k_cap,
                v_temp,
                v_topp,
                v_minp,
                premixed,
                f_lane,
            )
        } else {
            let mut best = f32::NEG_INFINITY;
            let mut bidx = -1i32;

            if ((vq_base_u | iq_base_u) & 15) == 0 {
                let e0 = (lane << 2) as usize;
                let has2 = lane < 30;
                let (v00, v01, v02, v03) = ld_cg_v4_u32_ro(vq.add(e0));
                let (i00, i01, i02, i03) = ld_cg_v4_u32_ro(iq.add(e0));
                let (v10, v11, v12, v13) = ld_cg_v4_u32_ro(vq.add(e0 + 128));
                let (i10, i11, i12, i13) = ld_cg_v4_u32_ro(iq.add(e0 + 128));
                let (v20, v21, v22, v23, i20, i21, i22, i23) = if has2 {
                    let (a, b, c, d) = ld_cg_v4_u32_ro(vq.add(e0 + 256));
                    let (e, f, g, h) = ld_cg_v4_u32_ro(iq.add(e0 + 256));
                    (a, b, c, d, e, f, g, h)
                } else {
                    (0, 0, 0, 0, 0, 0, 0, 0)
                };

                (best, bidx) = fold1(best, bidx, v00, i00);
                (best, bidx) = fold1(best, bidx, v01, i01);
                (best, bidx) = fold1(best, bidx, v02, i02);
                (best, bidx) = fold1(best, bidx, v03, i03);
                (best, bidx) = fold1(best, bidx, v10, i10);
                (best, bidx) = fold1(best, bidx, v11, i11);
                (best, bidx) = fold1(best, bidx, v12, i12);
                (best, bidx) = fold1(best, bidx, v13, i13);
                if has2 {
                    (best, bidx) = fold1(best, bidx, v20, i20);
                    (best, bidx) = fold1(best, bidx, v21, i21);
                    (best, bidx) = fold1(best, bidx, v22, i22);
                    (best, bidx) = fold1(best, bidx, v23, i23);
                }
            } else {
                let mut j = lane;
                while j < N_SLOTS {
                    let vb = ld_cg_u32(vq.add(j as usize));
                    let ib = ld_cg_u32(iq.add(j as usize));
                    (best, bidx) = fold1(best, bidx, vb, ib);
                    j += 32;
                }
            }

            let (_, wi) = warp_argmax_5(best, bidx);
            if wi >= 0 { wi as u32 } else { 0u32 }
        };
        if lane == 0 {
            let out_row = (out_base_u as *mut u32).add(row as usize);
            st_global_u32(out_row, tok);
            if sh_tgt_u != 0 {
                *(sh_tgt_u as *mut u32).add(row as usize) = tok;
            }
        }
    }
    cuda_device::ptx_asm!("", clobber("memory"));
}

/// Winning-CTA 1-warp O(1) linear-chain / Tree-2 accept walk.
#[inline(always)]
pub(crate) unsafe fn verify_accept_walk_warp0(
    mut args_u: u64,
    mut aux_u: u64,
    mut tid_u: u32,
    sh_tgt: *const u32,
    mut live_rows: u32,
) {
    if tid_u >= 32 {
        return;
    }
    let mut sh_tgt_u = sh_tgt as u64;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") aux_u,
        inout("+r") tid_u,
        inout("+l") sh_tgt_u,
        inout("+r") live_rows,
        clobber("memory"),
    );
    let prop = arg_u64(args_u, VERIFY_PROP_TOKS_SLOT) as *mut u32;
    let meta = arg_u64(args_u, super::fused::VGDN_ACCEPT_META) as *mut u32;
    let tgt = sh_tgt_u as *const u32;
    if prop.is_null()
        || meta.is_null()
        || tgt.is_null()
        || live_rows == 0
        || live_rows > VERIFY_W
    {
        cuda_device::ptx_asm!("trap;");
    }
    let lane = tid_u as usize;
    let mode_flags = arg_u64(args_u, W94_SPEC_MODE_FLAGS);
    let tree2_on = arg_u64(args_u, B_ROW_META_PTR) == 0
        && (mode_flags & SPEC_FLAG_TREE2_VERIFY) != 0
        && (mode_flags & SPEC_FLAG_COPY_INDEX_BYPASS) == 0;
    if !tree2_on {
        let cols = live_rows as usize;
        let active = (lane + 1) < cols;
        let mismatch = if active {
            *prop.add(lane + 1) != *tgt.add(lane)
        } else {
            true
        };
        let miss_mask = warp::ballot(mismatch);
        if lane == 0 {
            let depth = if ((aux_u >> 4) & 1) != 0 {
                0u32
            } else {
                miss_mask.trailing_zeros()
            };
            let correction = *tgt.add(depth as usize);
            if ((meta as u64) & 7) == 0 {
                cuda_device::ptx_asm!(
                    "st.global.v2.u32 [%0], {%1, %2};",
                    in("l") meta,
                    in("r") depth,
                    in("r") correction,
                    clobber("memory"),
                );
            } else {
                *meta.add(0) = depth;
                *meta.add(1) = correction;
            }
        }
        return;
    }

    let in_tree = (lane as u32) < live_rows;
    let my_prop = if in_tree { *prop.add(lane) } else { 0u32 };
    let raw_deltas = arg_u64(args_u, W94_TREE2_POS_DELTAS);
    let deltas_w = if raw_deltas != 0 {
        raw_deltas
    } else {
        TREE2_CANONICAL_DELTAS
    };
    let my_parent = if lane >= 1 && in_tree {
        ((deltas_w >> (32 + lane * 4)) & 0xF) as u32
    } else {
        0xFFFF_FFFFu32
    };
    let my_delta = if in_tree {
        ((deltas_w >> (lane * 4)) & 0xF) as u32
    } else {
        0xFFFF_FFFFu32
    };

    let force_miss = ((aux_u >> 4) & 1) != 0;
    let mut u = 0u32;
    let mut depth = 0u32;
    let mut active = !force_miss;
    let mut win_r1 = 0u32;
    let mut win_r2 = 0u32;
    let mut win_r3 = 0u32;
    let mut tok_1 = 0u32;
    let mut tok_2 = 0u32;
    let mut tok_3 = 0u32;

    let mut step = 0u32;
    while step < 3 {
        let want = *tgt.add(u as usize);
        let is_match = active
            && (lane >= 1)
            && in_tree
            && (my_parent == u)
            && (my_delta == depth + 1)
            && (my_prop == want);
        let m_mask = warp::ballot(is_match);
        if m_mask != 0 {
            let c = m_mask.trailing_zeros();
            if depth == 0 {
                win_r1 = c;
                tok_1 = want;
            } else if depth == 1 {
                win_r2 = c;
                tok_2 = want;
            } else {
                win_r3 = c;
                tok_3 = want;
            }
            u = c;
            depth += 1;
        } else {
            active = false;
        }
        step += 1;
    }

    cuda_device::ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
    if lane == 0 {
        let correction = *tgt.add(u as usize);
        if ((meta as u64) & 7) == 0 {
            cuda_device::ptx_asm!(
                "st.global.v2.u32 [%0], {%1, %2};",
                in("l") meta,
                in("r") depth,
                in("r") correction,
                clobber("memory"),
            );
        } else {
            *meta.add(0) = depth;
            *meta.add(1) = correction;
        }
        let win_path_u = arg_u64(args_u, W94_TREE2_WIN_PATH_PTR);
        if win_path_u != 0 {
            if (win_path_u & 15) == 0 {
                cuda_device::ptx_asm!(
                    "st.global.v4.u32 [%0], {%1, %2, %3, %4};",
                    in("l") win_path_u,
                    in("r") u,
                    in("r") win_r1,
                    in("r") win_r2,
                    in("r") win_r3,
                    clobber("memory"),
                );
            } else {
                let wp = win_path_u as *mut u32;
                st_global_u32(wp.add(0), u);
                st_global_u32(wp.add(1), win_r1);
                st_global_u32(wp.add(2), win_r2);
                st_global_u32(wp.add(3), win_r3);
            }
        }
        if depth >= 1 {
            st_global_u32(prop.add(1), tok_1);
        }
        if depth >= 2 {
            st_global_u32(prop.add(2), tok_2);
        }
        if depth >= 3 {
            st_global_u32(prop.add(3), tok_3);
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    let _ = l;
    if cx.bx != 0 {
        return;
    }
    let vals = cx.ap::<f32>(A_VALS) as *const f32;
    let idx = cx.ap::<i32>(A_IDX) as *const i32;
    let out = cx.ap::<u32>(A_OUT);
    let n = cx.a64(A_N) as i32;
    if !cx.is_barrier_walk() && (vals.is_null() || idx.is_null() || out.is_null() || n <= 0) {
        super::refuse_trap();
    }
    if cx.is_barrier_walk() || n <= 0 {
        return;
    }
    let a_logits_u = if (n as u32) <= 384 {
        cx.a64(S_LOGITS_SCRATCH_SLOT)
    } else {
        0u64
    };
    if a_logits_u != 0 {
        let (step, seed, temp) = lm_load_decode_params(cx.args, cx.dt);
        let top_k = norm_top_k(cx.a64(S_TOPK_SLOT));
        let top_p = norm_top_p(cx.a64(S_TOPP_SLOT) as u32);
        let min_p = norm_min_p(cx.a64(S_MINP_SLOT) as u32);
        if top_filter_active(temp, a_logits_u, top_k, top_p, min_p) {
            if cx.tid < 32 {
                let mut f_args = cx.args;
                let mut f_vq = vals as u64;
                let mut f_iq = idx as u64;
                let mut f_out = out as u64;
                let mut f_logits = a_logits_u;
                let mut f_n = n as u32;
                let mut f_lane = cx.tid as u32;
                let mut f_temp = temp;
                let mut f_topk = top_k;
                let mut f_topp = top_p;
                let mut f_minp = min_p;
                let mut f_premixed = seed
                    .wrapping_mul(1664525)
                    .wrapping_add(step.wrapping_mul(1013904223));
                cuda_device::ptx_asm!(
                    "",
                    inout("+l") f_args,
                    inout("+l") f_vq,
                    inout("+l") f_iq,
                    inout("+l") f_out,
                    inout("+l") f_logits,
                    inout("+r") f_n,
                    inout("+r") f_lane,
                    inout("+f") f_temp,
                    inout("+r") f_topk,
                    inout("+f") f_topp,
                    inout("+f") f_minp,
                    inout("+r") f_premixed,
                    clobber("memory"),
                );
                let vocab_u = arg_u64(f_args, S_VOCAB_SLOT) as u32;
                let k_cap = if f_topk > 0 { f_topk } else { 32u32 };
                let tok = pigeonhole_sample_warp_cg(
                    f_vq,
                    f_iq,
                    f_logits,
                    f_n,
                    vocab_u,
                    PART_CTA_TOP32,
                    k_cap,
                    f_temp,
                    f_topp,
                    f_minp,
                    f_premixed,
                    f_lane,
                );
                if f_lane == 0 {
                    st_global_u32(f_out as *mut u32, tok);
                }
            }
            return;
        }
    }
    reduce_one_row(cx, vals, idx, out, n);
}

/// Multi-row verify standalone reduce (`CTAs 0..live_rows`).
#[inline(always)]
pub(crate) unsafe fn run_verify(cx: &Ctx, live_rows: u32) {
    let n = cx.a64(A_N) as i32;
    if !cx.is_barrier_walk()
        && (live_rows == 0
            || live_rows > VERIFY_W
            || cx.a64(V_VALS) == 0
            || cx.a64(V_IDX) == 0
            || cx.a64(V_OUT) == 0
            || n <= 0)
    {
        super::refuse_trap();
    }
    if cx.is_barrier_walk() || live_rows == 0 || n <= 0 {
        return;
    }
    if cx.bx >= live_rows as usize {
        return;
    }
    let row = cx.bx as u32;
    let row_bytes = (n as u64) * 4;
    let vals = cx.ap_row::<f32>(V_VALS, row, row_bytes) as *const f32;
    let idx = cx.ap_row::<i32>(V_IDX, row, row_bytes) as *const i32;
    let out = cx.ap_row::<u32>(V_OUT, row, 4);
    let v_logits_base = if (n as u32) <= 384 {
        cx.a64(S_V_LOGITS_OUT_SLOT)
    } else {
        0u64
    };
    if v_logits_base != 0 {
        let v_temp = f32::from_bits(cx.a64(S_V_TEMP_SLOT) as u32);
        let v_topk = norm_top_k(cx.a64(S_V_TOPK_SLOT));
        let v_topp = norm_top_p(cx.a64(S_V_TOPP_SLOT) as u32);
        let v_minp = norm_min_p(cx.a64(S_V_MINP_SLOT) as u32);
        if top_filter_active(v_temp, v_logits_base, v_topk, v_topp, v_minp) {
            if cx.tid < 32 {
                let mut f_args = cx.args;
                let mut f_vq = vals as u64;
                let mut f_iq = idx as u64;
                let mut f_out = out as u64;
                let mut f_row = row;
                let mut f_n = n as u32;
                let mut f_lane = cx.tid as u32;
                cuda_device::ptx_asm!(
                    "",
                    inout("+l") f_args,
                    inout("+l") f_vq,
                    inout("+l") f_iq,
                    inout("+l") f_out,
                    inout("+r") f_row,
                    inout("+r") f_n,
                    inout("+r") f_lane,
                    clobber("memory"),
                );
                let r_temp = f32::from_bits(arg_u64(f_args, S_V_TEMP_SLOT) as u32);
                let r_topk = norm_top_k(arg_u64(f_args, S_V_TOPK_SLOT));
                let r_topp = norm_top_p(arg_u64(f_args, S_V_TOPP_SLOT) as u32);
                let r_minp = norm_min_p(arg_u64(f_args, S_V_MINP_SLOT) as u32);
                let vocab_u = arg_u64(f_args, S_VOCAB_SLOT) as u32;
                let logits_row_u =
                    arg_u64(f_args, S_V_LOGITS_OUT_SLOT) + (f_row as u64) * (vocab_u as u64) * 4;
                let premixed = verify_row_premixed_seed(f_args, f_row);
                let k_cap = if r_topk > 0 { r_topk } else { 32u32 };
                let tok = pigeonhole_sample_warp_cg(
                    f_vq,
                    f_iq,
                    logits_row_u,
                    f_n,
                    vocab_u,
                    PART_CTA_TOP32,
                    k_cap,
                    r_temp,
                    r_topp,
                    r_minp,
                    premixed,
                    f_lane,
                );
                if f_lane == 0 {
                    st_global_u32(f_out as *mut u32, tok);
                }
            }
            return;
        }
    }
    reduce_one_row(cx, vals, idx, out, n);
}

/// Multi-agent batched decode LM reduce (`m_dec in 1..=16`).
#[inline(always)]
pub unsafe fn run_batched(cx: &Ctx, m_dec: u32) {
    let n = cx.a64(A_N) as i32;
    if !cx.is_barrier_walk()
        && (m_dec == 0
            || m_dec > BATCH_MAX_ROWS
            || cx.a64(B_HEAD_MAXV_PTR) == 0
            || cx.a64(B_HEAD_MAXI_PTR) == 0
            || cx.a64(B_TOKENS_OUT_PTR) == 0
            || n <= 0)
    {
        super::refuse_trap();
    }
    if cx.is_barrier_walk() || m_dec == 0 || n <= 0 {
        return;
    }
    if cx.bx >= m_dec as usize {
        return;
    }
    let row = cx.bx as u32;
    let row_bytes = (n as u64) * 4;
    let vals = cx.ap_row::<f32>(B_HEAD_MAXV_PTR, row, row_bytes) as *const f32;
    let idx = cx.ap_row::<i32>(B_HEAD_MAXI_PTR, row, row_bytes) as *const i32;
    let out = cx.ap_row::<u32>(B_TOKENS_OUT_PTR, row, 4);
    let b_logits_base = if (n as u32) <= 384 {
        cx.a64(B_LOGITS_OUT_PTR_S)
    } else {
        0u64
    };
    let meta_base = if b_logits_base != 0 {
        cx.a64(B_ROW_META_PTR)
    } else {
        0u64
    };
    if b_logits_base != 0 && meta_base != 0 {
        let rm = meta_base + (row as u64) * META_STRIDE_BYTES_S;
        let flags = *((rm + META_OFF_FLAGS_S) as *const u16);
        let row_emit = (flags & (BATCH_ROW_DECODE_S | BATCH_ROW_FINAL_PREFILL_S)) != 0;
        let row_temp = f32::from_bits(*((rm + META_OFF_TEMP_BITS_S) as *const u32));
        let row_topp = norm_top_p((*((rm + META_OFF_TOP_P_BF16_S) as *const u16) as u32) << 16);
        let row_topk = norm_top_k(*((rm + META_OFF_TOP_K_S) as *const u16) as u64);
        let b_minp = norm_min_p(cx.a64(B_MIN_P_BITS_S) as u32);
        if row_emit && top_filter_active(row_temp, b_logits_base, row_topk, row_topp, b_minp) {
            if cx.tid < 32 {
                let mut f_args = cx.args;
                let mut f_vq = vals as u64;
                let mut f_iq = idx as u64;
                let mut f_out = out as u64;
                let mut f_row = row;
                let mut f_n = n as u32;
                let mut f_lane = cx.tid as u32;
                let mut f_temp = row_temp;
                let mut f_topk = row_topk;
                let mut f_topp = row_topp;
                let mut f_minp = b_minp;
                let mut f_premixed = *((rm + META_OFF_RNG_SEED_S) as *const u32);
                let mut f_part = if m_dec <= 8 {
                    PART_CTA_TOP32
                } else {
                    PART_CONTIG_TILE16
                };
                cuda_device::ptx_asm!(
                    "",
                    inout("+l") f_args,
                    inout("+l") f_vq,
                    inout("+l") f_iq,
                    inout("+l") f_out,
                    inout("+r") f_row,
                    inout("+r") f_n,
                    inout("+r") f_lane,
                    inout("+f") f_temp,
                    inout("+r") f_topk,
                    inout("+f") f_topp,
                    inout("+f") f_minp,
                    inout("+r") f_premixed,
                    inout("+r") f_part,
                    clobber("memory"),
                );
                let vocab_u = arg_u64(f_args, S_VOCAB_SLOT) as u32;
                let logits_row_u =
                    arg_u64(f_args, B_LOGITS_OUT_PTR_S) + (f_row as u64) * (vocab_u as u64) * 4;
                let k_cap = if f_topk > 0 { f_topk } else { 32u32 };
                let tok = pigeonhole_sample_warp_cg(
                    f_vq,
                    f_iq,
                    logits_row_u,
                    f_n,
                    vocab_u,
                    f_part,
                    k_cap,
                    f_temp,
                    f_topp,
                    f_minp,
                    f_premixed,
                    f_lane,
                );
                if f_lane == 0 {
                    st_global_u32(f_out as *mut u32, tok);
                }
            }
            return;
        }
    }
    reduce_one_row(cx, vals, idx, out, n);
}

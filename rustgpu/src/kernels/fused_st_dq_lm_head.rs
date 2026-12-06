// Stage `dq_lm_head` — DFlash2 draft round HEAD TAIL (SIDs 90 & 91).
// Contract: ../fused.rs.
//
// Blackwell Stage-7D native MXFP8 (`m16n8k32`) fused draft epilogue (`final_norm + lm_head +
// reduce + logit-margin telemetry + GPU draft->verify bridge`):
//   - Native MXFP8 sliced target `lm_head` (`W94_DRAFT_MXFP8_TBL[2..4]`) mandatory (ZERO BF16
//     duplicate); traps via `super::refuse_trap()` if missing or misaligned.
//   - Phase 1: CTAs `0..8` wait `D_CTR_MLP_DONE[4]` -> `dq_final_norm::run_s7c_release`;
//     CTAs `8..375` pre-warm Wave-0 MXFP8 `lm_head` weights + UE8M0 scales; all 376 CTAs acquire `D_CTR_FNORM`.
//   - Phase 2: `head_draft_m8_mxfp8_tc_s7c` sweeps vocab in `<= 8`-row chunks (`nt <= 16`) using
//     strictly Bank-0 `22,720 B <= 24,576 B` SMEM (`0 B` spills) + Coupled Gumbel-Max.
//   - Phase 3: Last-CTA-wins arrival on `D_CTR_LM_ARR` -> parallel `nt`-warp reduction (including
//     solo `top_k/top_p/min_p` coupled filter and canonical 8-node TREE2 distinct children where
//     `row 1`'s runner-up `d2` populates BOTH `out_tokens[4]=b2` and `out_tokens[6]=d2` at exact
//     RoPE `pos + 2` + `step_key = base_step + 1`) -> margin telemetry -> GPU `draft -> verify` bridge.

use super::fused::{Ctx, ARG_STRIDE, FUSED_CTAS};
use cuda_device::{thread, warp};

pub const D_ID_HEAD_PART: u32 = 64 + 26;
pub const D_ID_REDUCE: u32 = 64 + 27;

const BASE90: usize = D_ID_HEAD_PART as usize * ARG_STRIDE;
const BASE91: usize = D_ID_REDUCE as usize * ARG_STRIDE;

// ---- id 90: MXFP8 logits + CTA partial scratch ----
const A_L_X: usize = BASE90 + 2;
const A_L_LOGITS: usize = BASE90 + 3;
const A_L_VOCAB: usize = BASE90 + 4;
const A_L_DIM: usize = BASE90 + 5;
const A_L_NT: usize = BASE90 + 6;
const A_L_NB: usize = BASE90 + 7;
// ---- id 91: local-to-global map + output tokens ----
const A_M_L2G: usize = BASE91 + 2;
const A_M_OUT: usize = BASE91 + 3;
const A_M_NROWS: usize = BASE91 + 4;

const SPEC_MODE_FLAGS_WORD: usize = 94 * ARG_STRIDE + 50; // 6066
const SPEC_COPY_TOKS_PTR_WORD: usize = 94 * ARG_STRIDE + 51; // 6067
const SPEC_FLAG_COPY_INDEX_BYPASS: u64 = 1 << 3;
const SPEC_FLAG_GPU_DRAFT_VERIFY_BRIDGE: u64 = 1 << 5;
const SPEC_FLAG_TREE2_VERIFY_BIT: u64 = 1 << 8;
const W94_TREE2_POS_DELTAS_WORD: usize = 94 * ARG_STRIDE + 61; // 6077

const S7C_D_CTR_BASE_OFF_BYTES: u64 = 7_340_032 + 65_536; // 7_405_568
const S7C_D_CTR_FNORM_OFF: u64 = 9_216;
const S7C_D_CTR_LM_ARR_OFF: u64 = 9_344;
const S7C_D_CTR_MLP_DONE_LAST_OFF: u64 =
    10_752 + (super::dflash2::DFLASH2_NUM_LAYERS as u64 - 1) * 128; // 11_264

// Numeric cross-window slots for `stage_draft_to_verify_warp0` (`0` new blob slots).
const BRIDGE_TOK_BANK_WORD: usize = 37 * ARG_STRIDE + 1; // 2369 (`P_EMBED + 1`)
const BRIDGE_POS_BANK_WORD: usize = 20 * ARG_STRIDE + 35; // 1315 (`S_SAMPLE + V_POSB`)
const BRIDGE_PREV_TOKS_WORD: usize = 20 * ARG_STRIDE + 36; // 1316 (`S_SAMPLE + V_PREV_TOKS`)
const BRIDGE_LAST_TOK_WORD: usize = 20 * ARG_STRIDE + 8; // 1288 (`S_SAMPLE + A_LAST`)
const BRIDGE_DRAFT_META_WORD: usize = 75 * ARG_STRIDE + 9; // 4809 (`D_QKV_PREP_DEV + A_META`)
const BRIDGE_K88_TOKS_WORD: usize = 88 * ARG_STRIDE + 1; // 5633 (`D_EMBED_BATCH + A_TOKS`)
const W94_SPEC_EVICT_CFG_PTR_WORD: usize = 94 * ARG_STRIDE + 44; // 6060 (`EvictCalibParams`)
const W94_DRAFT_MARGIN_MIN_WORD: usize = 94 * ARG_STRIDE + 58; // 6074 (`AKS_DRAFT_MARGIN_MIN`)
const W94_DRAFT_MARGIN_TELEM_PTR_WORD: usize = 94 * ARG_STRIDE + 59; // 6075 (`DraftMarginTelemetry`)

/// Peak Bank-0 SMEM layout of `head_draft_m8_mxfp8_tc_s7c`:
/// - `[0 .. 5120)`: MXFP8 `x` E4M3 (`80 * 256 = 20,480 B`)
/// - `[5120 .. 5280)`: MXFP8 `xs` UE8M0 scales (`8 * 80 = 640 B`)
/// - `[5280 .. 5664)`: `8` warps x `8` toks x `6` f32 stats (`384` words = `1,536 B`)
/// - `[5664]`: `sh_win` last-CTA winner flag (`1` u32)
/// - `[5668 .. 5682)`: MXFP8 zero-spill header + selector SMEM parking (`14` u32s)
/// Total = `5,682` words = `22,728 B <= 24,576 B` (`ARENA_WIRED_MAX = 6,144`).
const S7C_LM_SH_STATS: usize = 5280;
const S7C_LM_SH_WIN: usize = 5664;
const S7C_LM_SH_HDR: usize = 5668;
const S7C_LM_SH_WORDS: usize = 5682;

const DQ_V_STEP_WORD: usize = 20 * ARG_STRIDE + 38; // 1318 (`S_SAMPLE::V_STEP`)
const DQ_V_SEED_WORD: usize = 20 * ARG_STRIDE + 39; // 1319 (`S_SAMPLE::V_SEED`)
const DQ_V_TEMP_WORD: usize = 20 * ARG_STRIDE + 40; // 1320 (`S_SAMPLE::V_TEMP`)
const DQ_V_TOPK_WORD: usize = 20 * ARG_STRIDE + 56; // 1336 (`S_SAMPLE::V_TOPK`)
const DQ_V_TOPP_WORD: usize = 20 * ARG_STRIDE + 57; // 1337 (`S_SAMPLE::V_TOPP`)
const DQ_V_MINP_WORD: usize = 20 * ARG_STRIDE + 58; // 1338 (`S_SAMPLE::V_MINP`)

// CandidateSelector + Sparse DraftTreeQ ABI constants (mirrors `spec_proposal.rs`).
const FUSED_DRAFT_OUT_SLOT_WORD: usize = 95 * ARG_STRIDE; // 6080 (`d_fused_draft_out`)
const K81_HP_WORD: usize = 81 * ARG_STRIDE + 1; // 5185 (`candidate_hidden_proj` gate)
const K81_OUT_WORD: usize = 81 * ARG_STRIDE + 2; // 5186 (`d_selector_proj`, 102400 f32s)
const FUSED_DRAFT_MAX_STEPS: usize = 7;
const FUSED_DRAFT_TOP_K: usize = 16;
const FUSED_DRAFT_RANK: usize = 256;
const FUSED_DRAFT_VOCAB: usize = 248_320;
const FUSED_DRAFT_CAND_WORD0: usize = 8;
const FUSED_DRAFT_UNARY_WORD0: usize = 120;
const FUSED_DRAFT_TRANS_WORD0: usize = 232;
const FUSED_DRAFT_RANK_WORD0: usize = 1768;
const FUSED_DRAFT_SELECTOR_STATS_OFF: usize = 128;
const FUSED_DRAFT_SELECTOR_TOPK_OFF: usize = 16_384;

const B_DRAFT_BATCH_META_PTR_WORD: usize = 5968;
const DRAFT_BATCH_META_STRIDE: usize = 128;
const DBM_OFF_RNG_SEED: usize = 0x70;
const DBM_OFF_STEP_IDX: usize = 0x74;
const DBM_OFF_TEMP_BITS: usize = 0x78;

const _: () = assert!(
    FUSED_CTAS == 376
        && S7C_LM_SH_WORDS <= super::fused::SH_F32
        && S7C_LM_SH_WORDS <= super::fused::ARENA_WIRED_MAX
        && S7C_D_CTR_BASE_OFF_BYTES == 7_405_568
        && S7C_D_CTR_MLP_DONE_LAST_OFF == 11_264
        && SPEC_MODE_FLAGS_WORD == 6066
        && SPEC_COPY_TOKS_PTR_WORD == 6067
        && SPEC_FLAG_TREE2_VERIFY_BIT == super::fused_draft::SPEC_FLAG_TREE2_VERIFY
        && W94_TREE2_POS_DELTAS_WORD == super::fused_draft::W94_TREE2_POS_DELTAS
        && W94_TREE2_POS_DELTAS_WORD == 6077
        && BRIDGE_TOK_BANK_WORD == 2369
        && BRIDGE_POS_BANK_WORD == 1315
        && BRIDGE_PREV_TOKS_WORD == 1316
        && BRIDGE_LAST_TOK_WORD == 1288
        && BRIDGE_DRAFT_META_WORD == 4809
        && BRIDGE_K88_TOKS_WORD == 5633
        && W94_SPEC_EVICT_CFG_PTR_WORD == 6060
        && W94_DRAFT_MARGIN_MIN_WORD == 6074
        && W94_DRAFT_MARGIN_TELEM_PTR_WORD == 6075
        && DQ_V_STEP_WORD == 1318
        && DQ_V_SEED_WORD == 1319
        && DQ_V_TEMP_WORD == 1320
        && DQ_V_TOPK_WORD == 1336
        && DQ_V_TOPP_WORD == 1337
        && DQ_V_MINP_WORD == 1338
        && B_DRAFT_BATCH_META_PTR_WORD == 5968
        && DRAFT_BATCH_META_STRIDE == 128
        && DBM_OFF_RNG_SEED == 0x70
        && DBM_OFF_STEP_IDX == 0x74
        && DBM_OFF_TEMP_BITS == 0x78
        && super::fused::B_ROW_META_PTR == 5952
        && super::fused::B_SPEC_CTRL_PTR == 5966
        && FUSED_DRAFT_OUT_SLOT_WORD == 6080
        && K81_HP_WORD == 5185
        && K81_OUT_WORD == 5186
        && FUSED_DRAFT_CAND_WORD0 + FUSED_DRAFT_MAX_STEPS * FUSED_DRAFT_TOP_K
            == FUSED_DRAFT_UNARY_WORD0
        && FUSED_DRAFT_UNARY_WORD0 + FUSED_DRAFT_MAX_STEPS * FUSED_DRAFT_TOP_K
            == FUSED_DRAFT_TRANS_WORD0
        && FUSED_DRAFT_TRANS_WORD0
            + (FUSED_DRAFT_MAX_STEPS - 1) * FUSED_DRAFT_TOP_K * FUSED_DRAFT_TOP_K
            == FUSED_DRAFT_RANK_WORD0
);

#[inline(always)]
unsafe fn refuse_if_served(cx: &Ctx, bad: bool) {
    if bad && !cx.is_barrier_walk() {
        super::refuse_trap();
    }
}

#[inline(always)]
unsafe fn dq_ex2_approx(x: f32) -> f32 {
    let out: f32;
    cuda_device::ptx_asm!("ex2.approx.f32 %0, %1;", out("=f") out, in("f") x);
    out
}

#[inline(always)]
unsafe fn dq_lg2_approx(x: f32) -> f32 {
    let out: f32;
    cuda_device::ptx_asm!("lg2.approx.f32 %0, %1;", out("=f") out, in("f") x);
    out
}

#[inline(always)]
unsafe fn lm_ld_relaxed_gpu_u32(p: *const u32) -> u32 {
    let v: u32;
    cuda_device::ptx_asm!(
        "ld.relaxed.gpu.global.u32 %0, [%1];",
        out("=r") v,
        in("l") p as u64,
    );
    v
}

#[inline(always)]
unsafe fn lm_atom_release_gpu_add_u32(p: *mut u32) -> u32 {
    let old: u32;
    cuda_device::ptx_asm!(
        "atom.release.gpu.global.add.u32 %0, [%1], 1;",
        out("=r") old,
        in("l") p as u64,
        clobber("memory"),
    );
    old
}

#[inline(always)]
unsafe fn lm_lds_f32(saddr: u32) -> f32 {
    let v: f32;
    cuda_device::ptx_asm!("ld.shared.f32 %0, [%1];", out("=f") v, in("r") saddr);
    v
}

/// Validates native MXFP8 sliced target `lm_head` (`W94_DRAFT_MXFP8_TBL[2..4]`), `dim == 2560`,
/// aligned `x` & `logits` scratch, and `vocab >= 5 * 376 + 64 + 256`.
#[inline(always)]
unsafe fn is_fast_tc_head(cx: &Ctx) -> bool {
    let (mx_w, mx_s) = super::fused_draft::draft_mxfp8_pair(cx.args, 2);
    let x = cx.a64(A_L_X);
    let logits = cx.a64(A_L_LOGITS);
    let vocab = cx.a64(A_L_VOCAB) as i32;
    let dim = cx.a64(A_L_DIM) as i32;
    let nt = cx.a64(A_L_NT) as i32;
    mx_w != 0
        && mx_s != 0
        && (mx_w & 31) == 0
        && (mx_s & 3) == 0
        && x != 0
        && logits != 0
        && (x & 15) == 0
        && (logits & 15) == 0
        && vocab >= (FUSED_CTAS as i32) * 5 + 64 + 256
        && dim == 2560
        && nt > 0
        && nt <= 16
}

#[inline(always)]
unsafe fn is_copy_index_bypass_active(cx: &Ctx) -> bool {
    (cx.a64(SPEC_MODE_FLAGS_WORD) & SPEC_FLAG_COPY_INDEX_BYPASS) != 0
        && cx.a64(SPEC_COPY_TOKS_PTR_WORD) != 0
}

#[inline(always)]
unsafe fn lm_online_update(
    acc: f32,
    vi: i32,
    best_v: &mut f32,
    best_i: &mut i32,
    second_v: &mut f32,
    second_i: &mut i32,
    lse_m: &mut f32,
    lse_sum: &mut f32,
) {
    const LOG2E: f32 = 1.4426950408889634f32;
    if acc.is_nan() {
        return;
    }
    if *best_i < 0 {
        *best_v = acc;
        *best_i = vi;
        *lse_m = acc;
        *lse_sum = 1.0f32;
    } else {
        if acc > *best_v || (acc == *best_v && vi < *best_i) {
            *second_v = *best_v;
            *second_i = *best_i;
            *best_v = acc;
            *best_i = vi;
        } else if *second_i < 0 || acc > *second_v || (acc == *second_v && vi < *second_i) {
            *second_v = acc;
            *second_i = vi;
        }
        let nm = if acc > *lse_m { acc } else { *lse_m };
        *lse_sum = *lse_sum * dq_ex2_approx((*lse_m - nm) * LOG2E)
            + dq_ex2_approx((acc - nm) * LOG2E);
        *lse_m = nm;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn lm_stats_merge(
    best_v: &mut f32,
    best_i: &mut i32,
    second_v: &mut f32,
    second_i: &mut i32,
    lse_m: &mut f32,
    lse_sum: &mut f32,
    ov: f32,
    oi: i32,
    os2: f32,
    os2i: i32,
    om: f32,
    ols: f32,
) {
    const LOG2E: f32 = 1.4426950408889634f32;
    if oi < 0 || ov.is_nan() {
        return;
    }
    if *best_i < 0 || ov > *best_v || (ov == *best_v && oi < *best_i) {
        if *best_i >= 0 && (os2i < 0 || *best_v > os2 || (*best_v == os2 && *best_i < os2i)) {
            *second_v = *best_v;
            *second_i = *best_i;
        } else {
            *second_v = os2;
            *second_i = os2i;
        }
        *best_v = ov;
        *best_i = oi;
    } else {
        if *second_i < 0 || ov > *second_v || (ov == *second_v && oi < *second_i) {
            *second_v = ov;
            *second_i = oi;
        }
        if os2i >= 0
            && (*second_i < 0 || os2 > *second_v || (os2 == *second_v && os2i < *second_i))
        {
            *second_v = os2;
            *second_i = os2i;
        }
    }
    if *lse_sum <= 0.0 {
        *lse_m = om;
        *lse_sum = ols;
    } else if ols > 0.0 {
        let nm = if om > *lse_m { om } else { *lse_m };
        *lse_sum = *lse_sum * dq_ex2_approx((*lse_m - nm) * LOG2E)
            + ols * dq_ex2_approx((om - nm) * LOG2E);
        *lse_m = nm;
    }
}

#[inline(always)]
fn dq_gumbel_noise(seed: u32, step: u32, v: u32) -> f32 {
    let mut x = seed
        .wrapping_mul(1664525)
        .wrapping_add(step.wrapping_mul(1013904223))
        .wrapping_add(v.wrapping_mul(2654435761));
    x ^= x >> 16;
    x = x.wrapping_mul(2246822519);
    x ^= x >> 13;
    x = x.wrapping_mul(3266489917);
    x ^= x >> 16;
    let u = ((x >> 8) as f32) * (1.0 / 16777216.0);
    let u = if u > 1e-7 { u } else { 1e-7 };
    -((-u.ln()).ln())
}

/// Solo-draft Gumbel `step_key` aligned 1:1 with target `verify_row_gumbel_key` and
/// `stage_draft_to_verify_warp0` / `run_s7c_epilogue_fused`:
/// activates Tree-2 pos-delta lookup ONLY when `!copy_bypass && TREE2_VERIFY && nt >= 7`.
#[inline(always)]
unsafe fn dq_solo_row_step_key(args_u: u64, base_step: u32, row: u32) -> u32 {
    let flags = super::arg_u64(args_u, SPEC_MODE_FLAGS_WORD);
    let copy_bypass = (flags & SPEC_FLAG_COPY_INDEX_BYPASS) != 0
        && super::arg_u64(args_u, SPEC_COPY_TOKS_PTR_WORD) != 0;
    let nt = super::arg_u64(args_u, A_L_NT);
    let tree2_on = !copy_bypass && (flags & SPEC_FLAG_TREE2_VERIFY_BIT) != 0 && nt >= 7;
    if tree2_on && row < 8 {
        let raw = super::arg_u64(args_u, W94_TREE2_POS_DELTAS_WORD);
        let deltas = if raw != 0 {
            raw
        } else {
            super::fused_draft::TREE2_CANONICAL_DELTAS
        };
        let delta = ((deltas >> (row * 4)) & 0xF) as u32;
        base_step.wrapping_add(delta)
    } else {
        base_step.wrapping_add(row)
    }
}

/// Wave-7 solo coupled top-filter (`top_k` / `top_p` / `min_p`) activation and normalized params.
#[inline(always)]
unsafe fn dq_solo_top_filter_params(args_u: u64, batch_meta_u: u64) -> (bool, u32, f32, f32) {
    if batch_meta_u != 0 {
        return (false, 0u32, 1.0f32, 0.0f32);
    }
    let tf = f32::from_bits(super::arg_u64(args_u, DQ_V_TEMP_WORD) as u32);
    if !(tf > 0.0 && tf.is_finite()) {
        return (false, 0u32, 1.0f32, 0.0f32);
    }
    let raw_k = super::arg_u64(args_u, DQ_V_TOPK_WORD);
    let top_k = if raw_k > 32 { 32u32 } else { raw_k as u32 };
    let raw_p = super::arg_u64(args_u, DQ_V_TOPP_WORD) as u32;
    let p_f = f32::from_bits(raw_p);
    let p_on = raw_p != 0 && p_f > 0.0 && p_f < 1.0;
    let eff_top_p = if p_on { p_f } else { 1.0f32 };
    let raw_m = super::arg_u64(args_u, DQ_V_MINP_WORD) as u32;
    let m_f = f32::from_bits(raw_m);
    let m_on = raw_m != 0 && m_f > 0.0 && m_f < 1.0;
    let eff_min_p = if m_on { m_f } else { 0.0f32 };
    let active = top_k > 0 || p_on || m_on;
    (active, top_k, eff_top_p, eff_min_p)
}

/// Depth-2 `w_ldg_v4_u64` + `tc_ld_nc_u32` + `tc_m16n8k32_k128_step` over all `K = 2560` (`20`
/// `k128` steps) for ONE `16 x 8` draft LM-head vocab tile against Bank-0 staged MXFP8 `x`.
#[inline(always)]
unsafe fn lm_mxfp8_tile_k2560_pipe_hdr(sh_hdr_s: u32, tile: u32) -> (f32, f32, f32, f32) {
    let lane: u32;
    let cy0: u32;
    cuda_device::ptx_asm!(
        "mov.u32 %0, %%tid.x;\n\tmov.u32 %1, %%ctaid.y;",
        out("=r") lane,
        out("=r") cy0,
    );
    let hdr_s = sh_hdr_s.wrapping_add(cy0);
    let mw_lo = super::tc_lds_u32_s(hdr_s + 8) as u64;
    let mw_hi = super::tc_lds_u32_s(hdr_s + 12) as u64;
    let ms_lo = super::tc_lds_u32_s(hdr_s + 16) as u64;
    let ms_hi = super::tc_lds_u32_s(hdr_s + 20) as u64;
    let head_w = (mw_lo | (mw_hi << 32)) as *const u8;
    let head_s = (ms_lo | (ms_hi << 32)) as *const u8;
    let nv_u = super::tc_lds_u32_s(hdr_s + 28);
    let nt_u32 = super::tc_lds_u32_s(hdr_s + 32);
    let sh_x_s = super::tc_lds_u32_s(hdr_s + 44);
    let sh_xs_s = sh_x_s + 20480;

    let rr = lane >> 2;
    let q = lane & 3;
    let tok_live = rr < nt_u32;
    let (sfa_lo, src_lane_hi) = super::tc_sfa_lane_info(lane);
    let r_last = nv_u - 1;
    let r0 = (tile * 16 + rr).min(r_last);
    let r1 = (tile * 16 + 8 + rr).min(r_last);
    let rs = (tile * 16 + sfa_lo).min(r_last);

    let w_row0 = head_w.add((r0 as usize) * 2560 + ((q as usize) << 5));
    let w_row1 = head_w.add((r1 as usize) * 2560 + ((q as usize) << 5));
    let sc_row = head_s.add((rs as usize) * 80);
    let lane_x_off = sh_x_s + (lane << 2);
    let tok_xs_off = sh_xs_s + rr * 80;

    let mut cw0 = super::w_ldg_v4_u64_l2ef(w_row0 as *const u32);
    let mut cw1 = super::w_ldg_v4_u64_l2ef(w_row1 as *const u32);
    let mut csc = super::tc_ld_nc_u32(sc_row as *const u32);
    let mut nw0 = super::w_ldg_v4_u64_l2ef(w_row0.add(128) as *const u32);
    let mut nw1 = super::w_ldg_v4_u64_l2ef(w_row1.add(128) as *const u32);
    let mut nsc = super::tc_ld_nc_u32(sc_row.add(4) as *const u32);
    if q == 0 {
        cuda_device::ptx_asm!(
            "prefetch.global.L2 [%0];\n\tprefetch.global.L2 [%1];\n\tprefetch.global.L2 [%2];\n\tprefetch.global.L2 [%3];",
            in("l") w_row0.add(256),
            in("l") w_row1.add(256),
            in("l") w_row0.add(384),
            in("l") w_row1.add(384),
        );
    }

    let (mut d0, mut d1, mut d2, mut d3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut c128 = cy0;
    while c128 < 20 {
        let g0 = c128 << 2;
        let sfb4 = if tok_live {
            super::tc_lds_u32_s(tok_xs_off + g0)
        } else {
            0x7F7F_7F7F
        };
        (d0, d1, d2, d3) = super::tc_m16n8k32_k128_step(
            d0,
            d1,
            d2,
            d3,
            cw0,
            cw1,
            csc,
            src_lane_hi,
            lane_x_off + (g0 << 8),
            sfb4,
            tok_live,
            q,
        );
        cw0 = nw0;
        cw1 = nw1;
        csc = nsc;
        let nc = c128 + 2;
        if nc < 20 {
            let nk_b = (nc as usize) << 7;
            nw0 = super::w_ldg_v4_u64_l2ef(w_row0.add(nk_b) as *const u32);
            nw1 = super::w_ldg_v4_u64_l2ef(w_row1.add(nk_b) as *const u32);
            nsc = super::tc_ld_nc_u32(sc_row.add((nc as usize) << 2) as *const u32);
            if q == 0 && nc + 2 < 20 {
                cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") w_row0.add(nk_b + 256));
                cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") w_row1.add(nk_b + 256));
            }
        } else if c128 == 18 && q == 0 {
            let p_lane: u32;
            let cy_p: u32;
            cuda_device::ptx_asm!(
                "mov.u32 %0, %%tid.x;\n\tmov.u32 %1, %%ctaid.y;",
                out("=r") p_lane,
                out("=r") cy_p,
            );
            let phdr = sh_hdr_s.wrapping_add(cy_p);
            let next_tile = tile + 8;
            let t_end = super::tc_lds_u32_s(phdr + 40);
            if next_tile < t_end {
                let pmw = (super::tc_lds_u32_s(phdr + 8) as u64)
                    | ((super::tc_lds_u32_s(phdr + 12) as u64) << 32);
                let p_r_last = super::tc_lds_u32_s(phdr + 28) - 1;
                let p_rr = p_lane >> 2;
                let nr0 = (next_tile * 16 + p_rr).min(p_r_last);
                let nr1 = (next_tile * 16 + 8 + p_rr).min(p_r_last);
                let p_head_w = pmw as *const u8;
                let nw_r0 = p_head_w.add((nr0 as usize) * 2560);
                let nw_r1 = p_head_w.add((nr1 as usize) * 2560);
                cuda_device::ptx_asm!(
                    "prefetch.global.L2 [%0];\n\tprefetch.global.L2 [%1];\n\tprefetch.global.L2 [%2];\n\tprefetch.global.L2 [%3];",
                    in("l") nw_r0,
                    in("l") nw_r1,
                    in("l") nw_r0.add(128),
                    in("l") nw_r1.add(128),
                );
                let pms = (super::tc_lds_u32_s(phdr + 16) as u64)
                    | ((super::tc_lds_u32_s(phdr + 20) as u64) << 32);
                let p_head_s = pms as *const u8;
                cuda_device::ptx_asm!(
                    "prefetch.global.L2 [%0];\n\tprefetch.global.L2 [%1];",
                    in("l") p_head_s.add((nr0 as usize) * 80),
                    in("l") p_head_s.add((nr1 as usize) * 80),
                );
            }
        }
        c128 += 1;
    }
    (d0, d1, d2, d3)
}

/// Blackwell `m16n8k32` native MXFP8 Tensor Core Stage-7D draft LM head (`K = 2560`, strictly
/// Bank-0 `22,720 B <= 24,576 B` SMEM, `0 B` spills).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn head_draft_m8_mxfp8_tc_s7c<const USE_EXT_SMEM: bool>(
    args_u: u64,
    mx_w_u: u64,
    mx_s_u: u64,
    bx_u: u32,
    tid_u: u32,
    sh_base_ptr: *mut f32,
    sh_ext_s_in: u32,
    vocab: i32,
    cur_nt: u32,
    row_base_u: u32,
) {
    const LN2: f32 = 0.6931471805599453f32;

    let (mut tile, mut sh_hdr_s) = {
        let mut a_u = args_u;
        let mut mw_u = mx_w_u;
        let mut ms_u = mx_s_u;
        let mut b_u = bx_u;
        let mut t_u = tid_u;
        let mut r_base = row_base_u;
        let mut sh_s = cuda_device::shared::cvta_generic_to_shared_u32(sh_base_ptr as *const u8);
        let mut sh_ext_s = sh_ext_s_in;
        cuda_device::ptx_asm!(
            "",
            inout("+l") a_u,
            inout("+l") mw_u,
            inout("+l") ms_u,
            inout("+r") b_u,
            inout("+r") t_u,
            inout("+r") r_base,
            inout("+r") sh_s,
            inout("+r") sh_ext_s,
            clobber("memory"),
        );

        let nv_u = vocab as u32;
        let nt_u32 = cur_nt;
        let total_m16 = (nv_u + 15) >> 4;
        let t_start = ((b_u as u64 * total_m16 as u64) / FUSED_CTAS as u64) as u32;
        let t_end = (((b_u + 1) as u64 * total_m16 as u64) / FUSED_CTAS as u64) as u32;
        let hdr_s = sh_s + (S7C_LM_SH_HDR as u32) * 4;

        if t_u == 0 {
            let sel_on = selector_active_s7c(a_u, nt_u32 as usize, nv_u as i32) && r_base == 0;
            let seg_stride = (t_end - t_start) << 4;
            let use_sh_ext = USE_EXT_SMEM
                && sel_on
                && (nt_u32 as usize).saturating_mul(seg_stride as usize)
                    <= super::fused::SH_VERIFY_EXT_F32;
            let sel_flags = (sel_on as u32) | ((use_sh_ext as u32) << 1);
            super::tc_sts_u32_s(hdr_s + 0, a_u as u32);
            super::tc_sts_u32_s(hdr_s + 4, (a_u >> 32) as u32);
            super::tc_sts_u32_s(hdr_s + 8, mw_u as u32);
            super::tc_sts_u32_s(hdr_s + 12, (mw_u >> 32) as u32);
            super::tc_sts_u32_s(hdr_s + 16, ms_u as u32);
            super::tc_sts_u32_s(hdr_s + 20, (ms_u >> 32) as u32);
            super::tc_sts_u32_s(hdr_s + 24, r_base);
            super::tc_sts_u32_s(hdr_s + 28, nv_u);
            super::tc_sts_u32_s(hdr_s + 32, nt_u32);
            super::tc_sts_u32_s(hdr_s + 36, t_start);
            super::tc_sts_u32_s(hdr_s + 40, t_end);
            super::tc_sts_u32_s(hdr_s + 44, sh_s);
            super::tc_sts_u32_s(hdr_s + 48, sel_flags);
            super::tc_sts_u32_s(hdr_s + 52, sh_ext_s);
        }
        if t_u < 64 {
            let st_s = sh_s + (S7C_LM_SH_STATS as u32) * 4 + t_u * 24;
            let neg_inf = f32::NEG_INFINITY.to_bits();
            let neg_one = (-1i32) as u32;
            super::tc_sts_u32_s(st_s + 0, neg_inf);
            super::tc_sts_u32_s(st_s + 4, neg_one);
            super::tc_sts_u32_s(st_s + 8, neg_inf);
            super::tc_sts_u32_s(st_s + 12, neg_one);
            super::tc_sts_u32_s(st_s + 16, neg_inf);
            super::tc_sts_u32_s(st_s + 20, 0u32);
        }

        let x_base = (super::arg_u64(a_u, A_L_X) as *const f32).add((r_base as usize) * 2560);
        super::tc_stage_x_e4m3_groups::<80>(x_base, 2560, 0, nt_u32, sh_s, sh_s + 20480, t_u);
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        (t_start + (t_u >> 5), hdr_s)
    };

    loop {
        let cy_l: u32;
        cuda_device::ptx_asm!("mov.u32 %0, %%ctaid.y;", out("=r") cy_l);
        tile = tile.wrapping_add(cy_l);
        sh_hdr_s = sh_hdr_s.wrapping_add(cy_l);
        let t_end = super::tc_lds_u32_s(sh_hdr_s + 40);
        if tile >= t_end {
            break;
        }

        let (mut d0, mut d1, mut d2, mut d3) = lm_mxfp8_tile_k2560_pipe_hdr(sh_hdr_s, tile);

        cuda_device::ptx_asm!(
            "",
            inout("+r") tile,
            inout("+r") sh_hdr_s,
            inout("+f") d0,
            inout("+f") d1,
            inout("+f") d2,
            inout("+f") d3,
            clobber("memory"),
        );

        let w: u32;
        let lane: u32;
        cuda_device::ptx_asm!(
            "mov.u32 %0, %%tid.y;\n\tmov.u32 %1, %%tid.x;",
            out("=r") w,
            out("=r") lane,
        );
        let a_lo = super::tc_lds_u32_s(sh_hdr_s + 0) as u64;
        let a_hi = super::tc_lds_u32_s(sh_hdr_s + 4) as u64;
        let f_a = a_lo | (a_hi << 32);
        let f_rb = super::tc_lds_u32_s(sh_hdr_s + 24);
        let nv_u = super::tc_lds_u32_s(sh_hdr_s + 28);
        let nt_u32 = super::tc_lds_u32_s(sh_hdr_s + 32);
        let t_start = super::tc_lds_u32_s(sh_hdr_s + 36);
        let sh_s = super::tc_lds_u32_s(sh_hdr_s + 44);

        let mut bv0 = f32::NEG_INFINITY;
        let mut bi0 = -1i32;
        let mut s2v0 = f32::NEG_INFINITY;
        let mut s2i0 = -1i32;
        let mut lm0 = f32::NEG_INFINITY;
        let mut ls0 = 0.0f32;

        let mut bv1 = f32::NEG_INFINITY;
        let mut bi1 = -1i32;
        let mut s2v1 = f32::NEG_INFINITY;
        let mut s2i1 = -1i32;
        let mut lm1 = f32::NEG_INFINITY;
        let mut ls1 = 0.0f32;

        let group_id_u = lane >> 2;
        let c0_u = (lane & 3) << 1;
        let c1_u = c0_u + 1;

        {
            let sel_flags = super::tc_lds_u32_s(sh_hdr_s + 48);
            if sel_flags != 0 {
                let r0 = tile * 16 + group_id_u;
                let r1 = r0 + 8;
                if (sel_flags & 2) != 0 {
                    let sh_ext_s = super::tc_lds_u32_s(sh_hdr_s + 52);
                    let t_end_l = super::tc_lds_u32_s(sh_hdr_s + 40);
                    let seg_lo = t_start << 4;
                    let seg_stride = (t_end_l - t_start) << 4;
                    if c0_u < nt_u32 {
                        if r0 < nv_u {
                            super::tc_sts_f32_s(
                                sh_ext_s + ((c0_u * seg_stride + (r0 - seg_lo)) << 2),
                                d0,
                            );
                        }
                        if r1 < nv_u {
                            super::tc_sts_f32_s(
                                sh_ext_s + ((c0_u * seg_stride + (r1 - seg_lo)) << 2),
                                d2,
                            );
                        }
                    }
                    if c1_u < nt_u32 {
                        if r0 < nv_u {
                            super::tc_sts_f32_s(
                                sh_ext_s + ((c1_u * seg_stride + (r0 - seg_lo)) << 2),
                                d1,
                            );
                        }
                        if r1 < nv_u {
                            super::tc_sts_f32_s(
                                sh_ext_s + ((c1_u * seg_stride + (r1 - seg_lo)) << 2),
                                d3,
                            );
                        }
                    }
                } else {
                    let raw_logits_ptr = super::arg_u64(f_a, A_L_LOGITS) as *mut f32;
                    if c0_u < nt_u32 {
                        if r0 < nv_u {
                            *raw_logits_ptr.add((c0_u as usize) * (nv_u as usize) + (r0 as usize)) =
                                d0;
                        }
                        if r1 < nv_u {
                            *raw_logits_ptr.add((c0_u as usize) * (nv_u as usize) + (r1 as usize)) =
                                d2;
                        }
                    }
                    if c1_u < nt_u32 {
                        if r0 < nv_u {
                            *raw_logits_ptr.add((c1_u as usize) * (nv_u as usize) + (r0 as usize)) =
                                d1;
                        }
                        if r1 < nv_u {
                            *raw_logits_ptr.add((c1_u as usize) * (nv_u as usize) + (r1 as usize)) =
                                d3;
                        }
                    }
                }
            }
        }

        let batch_meta_u = super::arg_u64(f_a, B_DRAFT_BATCH_META_PTR_WORD);
        let (temp0, seed0, step0, temp1, seed1, step1) = if batch_meta_u != 0 {
            let bm = batch_meta_u as *const u8;
            let (t0v, sd0, st0) = if c0_u < nt_u32 {
                let rm0 = bm.add(((f_rb + c0_u) as usize) * DRAFT_BATCH_META_STRIDE);
                let tf = f32::from_bits(*(rm0.add(DBM_OFF_TEMP_BITS) as *const u32));
                if tf > 0.0 {
                    (
                        tf,
                        *(rm0.add(DBM_OFF_RNG_SEED) as *const u32),
                        *(rm0.add(DBM_OFF_STEP_IDX) as *const u32),
                    )
                } else {
                    (0.0f32, 0u32, 0u32)
                }
            } else {
                (0.0f32, 0u32, 0u32)
            };
            let (t1v, sd1, st1) = if c1_u < nt_u32 {
                let rm1 = bm.add(((f_rb + c1_u) as usize) * DRAFT_BATCH_META_STRIDE);
                let tf = f32::from_bits(*(rm1.add(DBM_OFF_TEMP_BITS) as *const u32));
                if tf > 0.0 {
                    (
                        tf,
                        *(rm1.add(DBM_OFF_RNG_SEED) as *const u32),
                        *(rm1.add(DBM_OFF_STEP_IDX) as *const u32),
                    )
                } else {
                    (0.0f32, 0u32, 0u32)
                }
            } else {
                (0.0f32, 0u32, 0u32)
            };
            (t0v, sd0, st0, t1v, sd1, st1)
        } else {
            let tf = f32::from_bits(super::arg_u64(f_a, DQ_V_TEMP_WORD) as u32);
            if tf > 0.0 {
                let (top_filter_on, _, _, _) = dq_solo_top_filter_params(f_a, 0);
                if !top_filter_on {
                    let sd = super::arg_u64(f_a, DQ_V_SEED_WORD) as u32;
                    let st = super::arg_u64(f_a, DQ_V_STEP_WORD) as u32;
                    (
                        tf,
                        sd,
                        dq_solo_row_step_key(f_a, st, f_rb + c0_u),
                        tf,
                        sd,
                        dq_solo_row_step_key(f_a, st, f_rb + c1_u),
                    )
                } else {
                    (0.0f32, 0u32, 0u32, 0.0f32, 0u32, 0u32)
                }
            } else {
                (0.0f32, 0u32, 0u32, 0.0f32, 0u32, 0u32)
            }
        };
        let stoch0 = temp0 > 0.0;
        let stoch1 = temp1 > 0.0;
        let stoch_any = stoch0 || stoch1;
        let g_l2g = if stoch_any {
            super::arg_u64(f_a, A_M_L2G) as *const u32
        } else {
            core::ptr::null()
        };

        let r0 = tile * 16 + group_id_u;
        let r1 = r0 + 8;
        let gid0 = if stoch_any && r0 < nv_u {
            if !g_l2g.is_null() {
                *g_l2g.add(r0 as usize)
            } else {
                r0
            }
        } else {
            0
        };
        let gid1 = if stoch_any && r1 < nv_u {
            if !g_l2g.is_null() {
                *g_l2g.add(r1 as usize)
            } else {
                r1
            }
        } else {
            0
        };
        if c0_u < nt_u32 {
            if r0 < nv_u {
                let s_a = if stoch0 {
                    d0 / temp0 + dq_gumbel_noise(seed0, step0, gid0)
                } else {
                    d0
                };
                lm_online_update(
                    s_a, r0 as i32, &mut bv0, &mut bi0, &mut s2v0, &mut s2i0, &mut lm0, &mut ls0,
                );
            }
            if r1 < nv_u {
                let s_c = if stoch0 {
                    d2 / temp0 + dq_gumbel_noise(seed0, step0, gid1)
                } else {
                    d2
                };
                lm_online_update(
                    s_c, r1 as i32, &mut bv0, &mut bi0, &mut s2v0, &mut s2i0, &mut lm0, &mut ls0,
                );
            }
        }
        if c1_u < nt_u32 {
            if r0 < nv_u {
                let s_b = if stoch1 {
                    d1 / temp1 + dq_gumbel_noise(seed1, step1, gid0)
                } else {
                    d1
                };
                lm_online_update(
                    s_b, r0 as i32, &mut bv1, &mut bi1, &mut s2v1, &mut s2i1, &mut lm1, &mut ls1,
                );
            }
            if r1 < nv_u {
                let s_d = if stoch1 {
                    d3 / temp1 + dq_gumbel_noise(seed1, step1, gid1)
                } else {
                    d3
                };
                lm_online_update(
                    s_d, r1 as i32, &mut bv1, &mut bi1, &mut s2v1, &mut s2i1, &mut lm1, &mut ls1,
                );
            }
        }

        let mut mask = 16u32;
        while mask >= 4 {
            let ov0 = warp::shuffle_xor_f32(bv0, mask);
            let oi0 = warp::shuffle_xor(bi0 as u32, mask) as i32;
            let os20 = warp::shuffle_xor_f32(s2v0, mask);
            let os2i0 = warp::shuffle_xor(s2i0 as u32, mask) as i32;
            let om0 = warp::shuffle_xor_f32(lm0, mask);
            let ols0 = warp::shuffle_xor_f32(ls0, mask);
            lm_stats_merge(
                &mut bv0, &mut bi0, &mut s2v0, &mut s2i0, &mut lm0, &mut ls0, ov0, oi0, os20,
                os2i0, om0, ols0,
            );
            let ov1 = warp::shuffle_xor_f32(bv1, mask);
            let oi1 = warp::shuffle_xor(bi1 as u32, mask) as i32;
            let os21 = warp::shuffle_xor_f32(s2v1, mask);
            let os2i1 = warp::shuffle_xor(s2i1 as u32, mask) as i32;
            let om1 = warp::shuffle_xor_f32(lm1, mask);
            let ols1 = warp::shuffle_xor_f32(ls1, mask);
            lm_stats_merge(
                &mut bv1, &mut bi1, &mut s2v1, &mut s2i1, &mut lm1, &mut ls1, ov1, oi1, os21,
                os2i1, om1, ols1,
            );
            mask >>= 1;
        }

        if group_id_u == 0 {
            let stats_base_s = sh_s + (S7C_LM_SH_STATS as u32) * 4 + w * 192;
            let not_first = tile >= t_start + 8;
            if c0_u < nt_u32 {
                let p0 = stats_base_s + c0_u * 24;
                if not_first {
                    let ov = lm_lds_f32(p0 + 0);
                    let oi = super::tc_lds_u32_s(p0 + 4) as i32;
                    let os2 = lm_lds_f32(p0 + 8);
                    let os2i = super::tc_lds_u32_s(p0 + 12) as i32;
                    let om = lm_lds_f32(p0 + 16);
                    let ols = lm_lds_f32(p0 + 20);
                    lm_stats_merge(
                        &mut bv0, &mut bi0, &mut s2v0, &mut s2i0, &mut lm0, &mut ls0, ov, oi, os2,
                        os2i, om, ols,
                    );
                }
                super::tc_sts_f32_s(p0 + 0, bv0);
                super::tc_sts_u32_s(p0 + 4, bi0 as u32);
                super::tc_sts_f32_s(p0 + 8, s2v0);
                super::tc_sts_u32_s(p0 + 12, s2i0 as u32);
                super::tc_sts_f32_s(p0 + 16, lm0);
                super::tc_sts_f32_s(p0 + 20, ls0);
            }
            if c1_u < nt_u32 {
                let p1 = stats_base_s + c1_u * 24;
                if not_first {
                    let ov = lm_lds_f32(p1 + 0);
                    let oi = super::tc_lds_u32_s(p1 + 4) as i32;
                    let os2 = lm_lds_f32(p1 + 8);
                    let os2i = super::tc_lds_u32_s(p1 + 12) as i32;
                    let om = lm_lds_f32(p1 + 16);
                    let ols = lm_lds_f32(p1 + 20);
                    lm_stats_merge(
                        &mut bv1, &mut bi1, &mut s2v1, &mut s2i1, &mut lm1, &mut ls1, ov, oi, os2,
                        os2i, om, ols,
                    );
                }
                super::tc_sts_f32_s(p1 + 0, bv1);
                super::tc_sts_u32_s(p1 + 4, bi1 as u32);
                super::tc_sts_f32_s(p1 + 8, s2v1);
                super::tc_sts_u32_s(p1 + 12, s2i1 as u32);
                super::tc_sts_f32_s(p1 + 16, lm1);
                super::tc_sts_f32_s(p1 + 20, ls1);
            }
        }

        tile += 8;
    }

    // Final 8-warp `stats_sh` merge into `A_L_LOGITS` (all inputs reloaded from `sh_hdr_s`).
    cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    let m_bx: u32;
    let m_tid: u32;
    cuda_device::ptx_asm!(
        "{ .reg .u32 %%tx, %%ty; mov.u32 %1, %%ctaid.x; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %2, %%ty, 32, %%tx; }",
        inout("+r") sh_hdr_s,
        out("=r") m_bx,
        out("=r") m_tid,
        clobber("memory"),
    );
    let m_args =
        (super::tc_lds_u32_s(sh_hdr_s + 0) as u64) | ((super::tc_lds_u32_s(sh_hdr_s + 4) as u64) << 32);
    let m_rb = super::tc_lds_u32_s(sh_hdr_s + 24);
    let m_sh_s = super::tc_lds_u32_s(sh_hdr_s + 44);
    let nt_m = super::arg_u64(m_args, A_L_NT) as usize;
    let tok_w = (m_tid >> 5) as usize;
    let tok_abs = (m_rb as usize) + tok_w;
    let m_lane = m_tid & 31;
    if tok_w < 8 && tok_abs < nt_m {
        let mut bv = f32::NEG_INFINITY;
        let mut bi = -1i32;
        let mut s2v = f32::NEG_INFINITY;
        let mut s2i = -1i32;
        let mut lm = f32::NEG_INFINITY;
        let mut ls = 0.0f32;
        if m_lane < 8 {
            let p_s = m_sh_s + ((S7C_LM_SH_STATS as u32 + m_lane * 48 + (tok_w as u32) * 6) << 2);
            bv = lm_lds_f32(p_s);
            bi = lm_lds_f32(p_s + 4).to_bits() as i32;
            s2v = lm_lds_f32(p_s + 8);
            s2i = lm_lds_f32(p_s + 12).to_bits() as i32;
            lm = lm_lds_f32(p_s + 16);
            ls = lm_lds_f32(p_s + 20);
        }
        let mut mask = 4u32;
        while mask >= 1 {
            let ov = warp::shuffle_xor_f32(bv, mask);
            let oi = warp::shuffle_xor(bi as u32, mask) as i32;
            let os2 = warp::shuffle_xor_f32(s2v, mask);
            let os2i = warp::shuffle_xor(s2i as u32, mask) as i32;
            let om = warp::shuffle_xor_f32(lm, mask);
            let ols = warp::shuffle_xor_f32(ls, mask);
            lm_stats_merge(
                &mut bv, &mut bi, &mut s2v, &mut s2i, &mut lm, &mut ls, ov, oi, os2, os2i, om,
                ols,
            );
            mask >>= 1;
        }
        if m_lane == 0 {
            let mut w_args = m_args;
            cuda_device::ptx_asm!("", inout("+l") w_args, clobber("memory"));
            let scratch =
                lm_stats_scratch_ptr(w_args, nt_m, super::arg_u64(w_args, A_L_VOCAB) as i32);
            let stride = nt_m * FUSED_CTAS;
            let cell = tok_abs * FUSED_CTAS + (m_bx as usize);
            let cta_lse = if ls > 0.0 {
                lm + dq_lg2_approx(ls) * LN2
            } else {
                f32::NEG_INFINITY
            };
            *scratch.add(cell) = bv;
            *scratch.add(stride + cell) = f32::from_bits(bi as u32);
            *scratch.add(2 * stride + cell) = s2v;
            *scratch.add(3 * stride + cell) = f32::from_bits(s2i as u32);
            *scratch.add(4 * stride + cell) = cta_lse;
        }
    }
}

#[inline(always)]
fn sel_ue8m0_to_f32(sb: u8) -> f32 {
    if sb == 0 {
        f32::from_bits(0x0040_0000)
    } else {
        f32::from_bits((sb as u32) << 23)
    }
}

#[inline(always)]
unsafe fn sel_e4m3x4_to_f32x4(w_u32: u32) -> (f32, f32, f32, f32) {
    let (fa, fb, fc, fd): (f32, f32, f32, f32);
    cuda_device::ptx_asm!(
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

#[inline(always)]
unsafe fn sel_ld_nc_u32(addr: u64) -> u32 {
    let v: u32;
    cuda_device::ptx_asm!("ld.global.nc.u32 %0, [%1];", out("=r") v, in("l") addr);
    v
}

#[inline(always)]
unsafe fn sel_ld_nc_u8(addr: u64) -> u8 {
    let v: u32;
    cuda_device::ptx_asm!("ld.global.nc.u8 %0, [%1];", out("=r") v, in("l") addr);
    v as u8
}

/// Returns `true` iff native MXFP8 `CandidateSelector` (`W94_DRAFT_MXFP8_TBL[54..60]`,
/// `d_fused_draft_out` at 6080, `d_selector_proj` at 5186) is active on this solo draft round.
#[inline(always)]
unsafe fn selector_active_s7c(args_u: u64, nt: usize, vocab: i32) -> bool {
    if super::arg_u64(args_u, B_DRAFT_BATCH_META_PTR_WORD) != 0
        || nt == 0
        || nt > FUSED_DRAFT_MAX_STEPS
        || vocab < (FUSED_DRAFT_TOP_K as i32)
    {
        return false;
    }
    if super::arg_u64(args_u, K81_HP_WORD) == 0
        || super::arg_u64(args_u, K81_OUT_WORD) == 0
        || super::arg_u64(args_u, FUSED_DRAFT_OUT_SLOT_WORD) == 0
    {
        return false;
    }
    let (hp_w, hp_s) = super::fused_draft::draft_mxfp8_pair(args_u, 54);
    let (pr_w, pr_s) = super::fused_draft::draft_mxfp8_pair(args_u, 56);
    let (su_w, su_s) = super::fused_draft::draft_mxfp8_pair(args_u, 58);
    hp_w != 0
        && hp_s != 0
        && pr_w != 0
        && pr_s != 0
        && su_w != 0
        && su_s != 0
        && (hp_w & 3) == 0
        && (pr_w & 3) == 0
        && (su_w & 3) == 0
}

/// Phase-2 CTA stats scratch base: `d_selector_proj + 128` when `CandidateSelector` owns `d_logits`
/// for raw unary logits, or `A_L_LOGITS` otherwise.
#[inline(always)]
unsafe fn lm_stats_scratch_ptr(args_u: u64, nt: usize, vocab: i32) -> *mut f32 {
    if selector_active_s7c(args_u, nt, vocab) {
        (super::arg_u64(args_u, K81_OUT_WORD) as *mut f32).add(FUSED_DRAFT_SELECTOR_STATS_OFF)
    } else {
        super::arg_u64(args_u, A_L_LOGITS) as *mut f32
    }
}

/// Phase-2 Step 2A: computes `h_proj[l, r] = dot(d_h_norm[1+l, :], hidden_projection[r, :])`
/// (`nt <= 7`, `RANK = 256`, native MXFP8 `[256, 2560]`) on CTAs `0..256` into
/// `d_fused_draft_out[FUSED_DRAFT_RANK_WORD0..]`.
#[inline(always)]
unsafe fn compute_candidate_hidden_proj_s7c(
    args_u: u64,
    bx_u: u32,
    tid_u: u32,
    sh_base_ptr: *mut f32,
    nt_u: usize,
) {
    if bx_u >= FUSED_DRAFT_RANK as u32 {
        return;
    }
    let mut a_u = args_u;
    let mut r_u = bx_u;
    let mut t_u = tid_u;
    let mut nt_r = nt_u as u32;
    cuda_device::ptx_asm!(
        "",
        inout("+l") a_u,
        inout("+r") r_u,
        inout("+r") t_u,
        inout("+r") nt_r,
        clobber("memory"),
    );
    let (hp_w, hp_s) = super::fused_draft::draft_mxfp8_pair(a_u, 54);
    let x_base = super::arg_u64(a_u, A_L_X) as *const f32;
    let draft_out = super::arg_u64(a_u, FUSED_DRAFT_OUT_SLOT_WORD) as *mut u32;
    let r = r_u as usize;
    let nt = nt_r as usize;
    let warp = (t_u >> 5) as usize;
    let lane = (t_u & 31) as usize;

    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut a4 = 0.0f32;
    let mut a5 = 0.0f32;
    let mut a6 = 0.0f32;
    let mut p_idx = warp;
    while p_idx < 20 {
        let elem0 = p_idx * 128 + lane * 4;
        let blk = (p_idx << 2) + (lane >> 3);
        let s = sel_ue8m0_to_f32(sel_ld_nc_u8(hp_s + (r * 80 + blk) as u64));
        let (w0, w1, w2, w3) =
            sel_e4m3x4_to_f32x4(sel_ld_nc_u32(hp_w + (r * 2560 + elem0) as u64));
        let sw0 = w0 * s;
        let sw1 = w1 * s;
        let sw2 = w2 * s;
        let sw3 = w3 * s;
        if nt > 0 {
            let (x0, x1, x2, x3) = super::ld_v4_f32(x_base.add(elem0));
            a0 += x0 * sw0 + x1 * sw1 + x2 * sw2 + x3 * sw3;
        }
        if nt > 1 {
            let (x0, x1, x2, x3) = super::ld_v4_f32(x_base.add(2560 + elem0));
            a1 += x0 * sw0 + x1 * sw1 + x2 * sw2 + x3 * sw3;
        }
        if nt > 2 {
            let (x0, x1, x2, x3) = super::ld_v4_f32(x_base.add(2 * 2560 + elem0));
            a2 += x0 * sw0 + x1 * sw1 + x2 * sw2 + x3 * sw3;
        }
        if nt > 3 {
            let (x0, x1, x2, x3) = super::ld_v4_f32(x_base.add(3 * 2560 + elem0));
            a3 += x0 * sw0 + x1 * sw1 + x2 * sw2 + x3 * sw3;
        }
        if nt > 4 {
            let (x0, x1, x2, x3) = super::ld_v4_f32(x_base.add(4 * 2560 + elem0));
            a4 += x0 * sw0 + x1 * sw1 + x2 * sw2 + x3 * sw3;
        }
        if nt > 5 {
            let (x0, x1, x2, x3) = super::ld_v4_f32(x_base.add(5 * 2560 + elem0));
            a5 += x0 * sw0 + x1 * sw1 + x2 * sw2 + x3 * sw3;
        }
        if nt > 6 {
            let (x0, x1, x2, x3) = super::ld_v4_f32(x_base.add(6 * 2560 + elem0));
            a6 += x0 * sw0 + x1 * sw1 + x2 * sw2 + x3 * sw3;
        }
        p_idx += 8;
    }

    macro_rules! hp_warp_store {
        ($idx:expr, $val:ident) => {{
            if nt > $idx {
                $val += warp::shuffle_xor_f32($val, 16);
                $val += warp::shuffle_xor_f32($val, 8);
                $val += warp::shuffle_xor_f32($val, 4);
                $val += warp::shuffle_xor_f32($val, 2);
                $val += warp::shuffle_xor_f32($val, 1);
                if lane == 0 {
                    *sh_base_ptr.add($idx * 8 + warp) = $val;
                }
            }
        }};
    }
    hp_warp_store!(0, a0);
    hp_warp_store!(1, a1);
    hp_warp_store!(2, a2);
    hp_warp_store!(3, a3);
    hp_warp_store!(4, a4);
    hp_warp_store!(5, a5);
    hp_warp_store!(6, a6);
    cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    if (t_u as usize) < nt {
        let row = t_u as usize;
        let mut sum = 0.0f32;
        let mut w = 0usize;
        while w < 8 {
            sum += *sh_base_ptr.add(row * 8 + w);
            w += 1;
        }
        *draft_out.add(FUSED_DRAFT_RANK_WORD0 + row * FUSED_DRAFT_RANK + r) = sum.to_bits();
    }
    cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
}

/// Phase-2 Step 2C: each CTA `bx` (`0..376`) reduces its OWN contiguous vocab slice
/// `[t_start*16 .. min(t_end*16, vocab))` (strictly intra-CTA after `bar.sync 0, 256;`, ZERO
/// inter-CTA races!) with 1 warp per draft slot (`warp < nt_u`) into sorted descending Top-16
/// `(raw_unary_logit, local_idx)` pairs in `d_selector_proj[16384 + (row * 376 + bx) * 32..]`.
#[inline(always)]
unsafe fn collect_top16_part_s7c<const USE_EXT_SMEM: bool>(
    args_u: u64,
    bx_u: u32,
    tid_u: u32,
    sh_ext_s_in: u32,
    nt_u: usize,
    vocab: i32,
) {
    let mut a_u = args_u;
    let mut b_u = bx_u;
    let mut t_u = tid_u;
    let mut sh_ext_s = sh_ext_s_in;
    let mut nt_r = nt_u as u32;
    let mut nv_u = vocab as u32;
    cuda_device::ptx_asm!(
        "",
        inout("+l") a_u,
        inout("+r") b_u,
        inout("+r") t_u,
        inout("+r") sh_ext_s,
        inout("+r") nt_r,
        inout("+r") nv_u,
        clobber("memory"),
    );
    let warp = (t_u >> 5) as usize;
    if warp >= nt_r as usize {
        return;
    }
    let lane = (t_u & 31) as usize;
    let nv = nv_u as usize;
    let total_m16 = (nv_u + 15) >> 4;
    let t_start = ((b_u as u64 * total_m16 as u64) / FUSED_CTAS as u64) as usize;
    let t_end = (((b_u + 1) as u64 * total_m16 as u64) / FUSED_CTAS as u64) as usize;
    let seg_lo = t_start * 16;
    let seg_hi = (t_end * 16).min(nv);
    let seg_stride = (t_end - t_start) * 16;
    let use_sh_ext = USE_EXT_SMEM
        && (nt_r as usize).saturating_mul(seg_stride) <= super::fused::SH_VERIFY_EXT_F32;
    let row_logits = (super::arg_u64(a_u, A_L_LOGITS) as *const f32).add(warp * nv);
    let part_out = (super::arg_u64(a_u, K81_OUT_WORD) as *mut f32)
        .add(FUSED_DRAFT_SELECTOR_TOPK_OFF + (warp * FUSED_CTAS + b_u as usize) * 32);

    let mut ceil_v = f32::INFINITY;
    let mut ceil_i = -1i32;
    let mut k = 0usize;
    while k < FUSED_DRAFT_TOP_K {
        let mut bv = f32::NEG_INFINITY;
        let mut bi = -1i32;
        let mut i = seg_lo + lane;
        while i < seg_hi {
            let v = if use_sh_ext {
                lm_lds_f32(sh_ext_s + (((warp * seg_stride + (i - seg_lo)) as u32) << 2))
            } else {
                *row_logits.add(i)
            };
            let idx = i as i32;
            if !v.is_nan()
                && (ceil_i < 0 || v < ceil_v || (v == ceil_v && idx > ceil_i))
                && (bi < 0 || v > bv || (v == bv && idx < bi))
            {
                bv = v;
                bi = idx;
            }
            i += 32;
        }
        let (wv, wi) = dq_warp_argmax_5(bv, bi);
        if wi < 0 {
            if lane == 0 {
                let mut f = k;
                while f < FUSED_DRAFT_TOP_K {
                    *part_out.add(f * 2) = f32::NEG_INFINITY;
                    *part_out.add(f * 2 + 1) = f32::from_bits((-1i32) as u32);
                    f += 1;
                }
            }
            break;
        }
        if lane == 0 {
            *part_out.add(k * 2) = wv;
            *part_out.add(k * 2 + 1) = f32::from_bits(wi as u32);
        }
        ceil_v = wv;
        ceil_i = wi;
        k += 1;
    }
}

/// Single-row Top-16 selector pick + sparse `DraftTreeQ` (`16` floats) write on `tid == 0`.
/// Masks out excluded sibling token IDs (`excl0`/`excl1`) from softmax normalization, enforces
/// `top_k` / `top_p` / `min_p` when `temp > 0`, and writes exact normalized `q_out[0..16]`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn sel_pick_lane_and_write_q(
    scores: *const f32,
    cands: *const u32,
    temp: f32,
    seed: u32,
    step_k: u32,
    excl0: u32,
    excl1: u32,
    top_filter_on: bool,
    top_k: u32,
    eff_top_p: f32,
    eff_min_p: f32,
    q_out: *mut f32,
) -> usize {
    const LOG2E: f32 = 1.4426950408889634f32;
    let mut best_c = 0usize;
    let mut first_valid = 0usize;
    let mut has_valid = false;
    let mut c = 0usize;
    while c < FUSED_DRAFT_TOP_K {
        let gid = *cands.add(c);
        if gid != excl0 && gid != excl1 {
            first_valid = c;
            has_valid = true;
            break;
        }
        c += 1;
    }

    if temp > 0.0 && has_valid {
        let mut max_s = f32::NEG_INFINITY;
        let mut c = 0usize;
        while c < FUSED_DRAFT_TOP_K {
            let gid = *cands.add(c);
            if gid != excl0 && gid != excl1 {
                let s = *scores.add(c);
                if s > max_s {
                    max_s = s;
                }
            }
            c += 1;
        }
        let inv_t = 1.0f32 / temp;
        let mut sum_w = 0.0f32;
        let mut c = 0usize;
        while c < FUSED_DRAFT_TOP_K {
            let gid = *cands.add(c);
            let w = if gid != excl0 && gid != excl1 {
                let s = *scores.add(c);
                if s > f32::NEG_INFINITY {
                    dq_ex2_approx(((s - max_s) * inv_t) * LOG2E)
                } else {
                    0.0f32
                }
            } else {
                0.0f32
            };
            *q_out.add(c) = w;
            sum_w += w;
            c += 1;
        }
        let inv_sum = if sum_w > 0.0 { 1.0f32 / sum_w } else { 0.0f32 };
        let mut p_max = 0.0f32;
        let mut valid_mask = 0u32;
        let mut c = 0usize;
        while c < FUSED_DRAFT_TOP_K {
            let gid = *cands.add(c);
            let p = *q_out.add(c) * inv_sum;
            *q_out.add(c) = p;
            if gid != excl0 && gid != excl1 {
                valid_mask |= 1u32 << c;
                if p > p_max {
                    p_max = p;
                }
            }
            c += 1;
        }

        let keep_mask = if top_filter_on {
            let k_lim = if top_k > 0 {
                (top_k as usize).min(FUSED_DRAFT_TOP_K)
            } else {
                FUSED_DRAFT_TOP_K
            };
            let min_p_thresh = if eff_min_p > 0.0 {
                eff_min_p * p_max
            } else {
                0.0f32
            };
            let mut visited = 0u32;
            let mut keep = 0u32;
            let mut cum_p = 0.0f32;
            let mut kept = 0usize;
            let mut r = 0usize;
            while r < k_lim {
                let mut hi_s = f32::NEG_INFINITY;
                let mut hi_c = 0usize;
                let mut hi_found = false;
                let mut j = 0usize;
                while j < FUSED_DRAFT_TOP_K {
                    let bit = 1u32 << j;
                    if (valid_mask & bit) != 0 && (visited & bit) == 0 {
                        let s = *scores.add(j);
                        if !hi_found || s > hi_s {
                            hi_s = s;
                            hi_c = j;
                            hi_found = true;
                        }
                    }
                    j += 1;
                }
                if !hi_found {
                    break;
                }
                let bit = 1u32 << hi_c;
                visited |= bit;
                let p_i = *q_out.add(hi_c);
                if kept > 0 && eff_min_p > 0.0 && p_i < min_p_thresh {
                    break;
                }
                keep |= bit;
                kept += 1;
                cum_p += p_i;
                if eff_top_p < 1.0 && cum_p >= eff_top_p {
                    break;
                }
                r += 1;
            }
            if keep != 0 { keep } else { valid_mask }
        } else {
            valid_mask
        };

        let mut sum_kept = 0.0f32;
        let mut c = 0usize;
        while c < FUSED_DRAFT_TOP_K {
            if (keep_mask & (1u32 << c)) != 0 {
                sum_kept += *q_out.add(c);
            } else {
                *q_out.add(c) = 0.0f32;
            }
            c += 1;
        }
        let inv_kept = if sum_kept > 0.0 {
            1.0f32 / sum_kept
        } else {
            0.0f32
        };
        let mut best_g = f32::NEG_INFINITY;
        let mut found = false;
        let mut c = 0usize;
        while c < FUSED_DRAFT_TOP_K {
            if (keep_mask & (1u32 << c)) != 0 {
                *q_out.add(c) *= inv_kept;
                let gid = *cands.add(c);
                let g = (*scores.add(c)) * inv_t + dq_gumbel_noise(seed, step_k, gid);
                if !found || g > best_g {
                    best_g = g;
                    best_c = c;
                    found = true;
                }
            }
            c += 1;
        }
        if !found {
            best_c = first_valid;
        }
        if !(sum_kept > 0.0) {
            let mut c = 0usize;
            while c < FUSED_DRAFT_TOP_K {
                *q_out.add(c) = if c == best_c { 1.0f32 } else { 0.0f32 };
                c += 1;
            }
        }
    } else {
        let mut best_s = f32::NEG_INFINITY;
        let mut found = false;
        let mut c = 0usize;
        while c < FUSED_DRAFT_TOP_K {
            let gid = *cands.add(c);
            if gid != excl0 && gid != excl1 {
                let s = *scores.add(c);
                if !found || s > best_s {
                    best_s = s;
                    best_c = c;
                    found = true;
                }
            }
            c += 1;
        }
        if !found {
            best_c = first_valid;
        }
        let mut c = 0usize;
        while c < FUSED_DRAFT_TOP_K {
            *q_out.add(c) = if c == best_c { 1.0f32 } else { 0.0f32 };
            c += 1;
        }
    }
    best_c
}

/// Phase-3 `CandidateSelector` Bilinear Lattice (`unary + pred[p] * (h_proj[l] * succ[c])`)
/// + Optimal Linear-8 Chain / Tree-2 Branch Selection + Sparse `DraftTreeQ` (`7 x 16` floats).
/// Strictly inside Bank-0 SMEM (`<= 4,960` words = `19,840 B <= 22,720 B`, preserving `sh_win`).
#[inline(always)]
unsafe fn candidate_selector_score_and_select_s7c(
    args_u: u64,
    tid_u: u32,
    sh_base_ptr: *mut f32,
    nt_u: usize,
    tree2_on: bool,
) {
    let mut a_u = args_u;
    let mut t_u = tid_u;
    let mut nt_r = nt_u as u32;
    cuda_device::ptx_asm!(
        "",
        inout("+l") a_u,
        inout("+r") t_u,
        inout("+r") nt_r,
        clobber("memory"),
    );
    let nt = nt_r as usize;
    let warp = (t_u >> 5) as usize;
    let lane = (t_u & 31) as usize;
    let draft_out = super::arg_u64(a_u, FUSED_DRAFT_OUT_SLOT_WORD) as *mut u32;
    let sel_proj = super::arg_u64(a_u, K81_OUT_WORD) as *mut f32;
    let l2g = super::arg_u64(a_u, A_M_L2G) as *const u32;

    let hs_sh = sh_base_ptr; // [0..4096): 16 x 256 f32
    let hp_sh = sh_base_ptr.add(4096); // [4096..4352): 256 f32
    let scores_0_sh = sh_base_ptr.add(4608); // [4608..4624): 16 f32
    let cand_sh = sh_base_ptr.add(4624) as *mut u32; // [4624..4736): 7 x 16 u32
    let unary_sh = sh_base_ptr.add(4736); // [4736..4848): 7 x 16 f32

    // 1. Merge 376 sorted per-CTA Top-16 lists per draft slot (1 warp per slot; since each CTA's
    // list is strictly descending, breaking on the first entry below `(ceil_v, ceil_i)` checks
    // only `k <= s` and finds the exact global Top-16 across all `376 * 16` candidates).
    if warp < nt {
        let part_row =
            sel_proj.add(FUSED_DRAFT_SELECTOR_TOPK_OFF + warp * FUSED_CTAS * 32) as *const f32;
        let mut ceil_v = f32::INFINITY;
        let mut ceil_i = -1i32;
        let mut s = 0usize;
        while s < FUSED_DRAFT_TOP_K {
            let mut bv = f32::NEG_INFINITY;
            let mut bi = -1i32;
            let mut cta = lane;
            while cta < FUSED_CTAS {
                let cta_base = part_row.add(cta * 32);
                let mut k = 0usize;
                while k <= s {
                    let cv = *cta_base.add(k * 2);
                    let ci = (*cta_base.add(k * 2 + 1)).to_bits() as i32;
                    if ci < 0 || cv.is_nan() {
                        break;
                    }
                    if ceil_i < 0 || cv < ceil_v || (cv == ceil_v && ci > ceil_i) {
                        if bi < 0 || cv > bv || (cv == bv && ci < bi) {
                            bv = cv;
                            bi = ci;
                        }
                        break;
                    }
                    k += 1;
                }
                cta += 32;
            }
            let (wv, wi) = dq_warp_argmax_5(bv, bi);
            if lane == 0 {
                let gid = if wi >= 0 {
                    tree2_map_l2g(l2g, wi)
                } else {
                    0u32
                };
                *cand_sh.add(warp * FUSED_DRAFT_TOP_K + s) = gid;
                *unary_sh.add(warp * FUSED_DRAFT_TOP_K + s) = wv;
                *draft_out.add(FUSED_DRAFT_CAND_WORD0 + warp * FUSED_DRAFT_TOP_K + s) = gid;
                *draft_out.add(FUSED_DRAFT_UNARY_WORD0 + warp * FUSED_DRAFT_TOP_K + s) =
                    wv.to_bits();
            }
            ceil_v = wv;
            ceil_i = wi;
            s += 1;
        }
    }
    cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));

    // 2. Score bilinear edges `unary[l, c] + pred[p] * (h_proj[l] * succ[c])` across 8 warps.
    let (pr_w, pr_s) = super::fused_draft::draft_mxfp8_pair(a_u, 56);
    let (su_w, su_s) = super::fused_draft::draft_mxfp8_pair(a_u, 58);
    let k88_toks = super::arg_u64(a_u, BRIDGE_K88_TOKS_WORD) as *const u32;
    let out_toks_ro = super::arg_u64(a_u, A_M_OUT) as *const u32;
    let anchor_tok = if !k88_toks.is_null() {
        *k88_toks
    } else if !out_toks_ro.is_null() {
        *out_toks_ro.sub(1)
    } else {
        0u32
    };
    let e0 = lane * 4;
    let e1 = 128 + e0;
    let blk0 = lane >> 3;
    let blk1 = 4 + blk0;

    let mut l = 0usize;
    while l < nt {
        *hp_sh.add(t_u as usize) =
            f32::from_bits(*draft_out.add(FUSED_DRAFT_RANK_WORD0 + l * FUSED_DRAFT_RANK + (t_u as usize)));
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));

        let mut c = warp;
        while c < FUSED_DRAFT_TOP_K {
            let gid_c = *cand_sh.add(l * FUSED_DRAFT_TOP_K + c) as usize;
            let dst = hs_sh.add(c * FUSED_DRAFT_RANK);
            if gid_c < FUSED_DRAFT_VOCAB {
                let s0 = sel_ue8m0_to_f32(sel_ld_nc_u8(su_s + (gid_c * 8 + blk0) as u64));
                let (a0, a1, a2, a3) =
                    sel_e4m3x4_to_f32x4(sel_ld_nc_u32(su_w + (gid_c * 256 + e0) as u64));
                *dst.add(e0) = a0 * s0 * *hp_sh.add(e0);
                *dst.add(e0 + 1) = a1 * s0 * *hp_sh.add(e0 + 1);
                *dst.add(e0 + 2) = a2 * s0 * *hp_sh.add(e0 + 2);
                *dst.add(e0 + 3) = a3 * s0 * *hp_sh.add(e0 + 3);

                let s1 = sel_ue8m0_to_f32(sel_ld_nc_u8(su_s + (gid_c * 8 + blk1) as u64));
                let (b0, b1, b2, b3) =
                    sel_e4m3x4_to_f32x4(sel_ld_nc_u32(su_w + (gid_c * 256 + e1) as u64));
                *dst.add(e1) = b0 * s1 * *hp_sh.add(e1);
                *dst.add(e1 + 1) = b1 * s1 * *hp_sh.add(e1 + 1);
                *dst.add(e1 + 2) = b2 * s1 * *hp_sh.add(e1 + 2);
                *dst.add(e1 + 3) = b3 * s1 * *hp_sh.add(e1 + 3);
            } else {
                *dst.add(e0) = 0.0f32;
                *dst.add(e0 + 1) = 0.0f32;
                *dst.add(e0 + 2) = 0.0f32;
                *dst.add(e0 + 3) = 0.0f32;
                *dst.add(e1) = 0.0f32;
                *dst.add(e1 + 1) = 0.0f32;
                *dst.add(e1 + 2) = 0.0f32;
                *dst.add(e1 + 3) = 0.0f32;
            }
            c += 8;
        }
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));

        let n_p = if l == 0 { 1usize } else { FUSED_DRAFT_TOP_K };
        let mut p = warp;
        while p < n_p {
            let pred_tok = if l == 0 {
                anchor_tok as usize
            } else {
                *cand_sh.add((l - 1) * FUSED_DRAFT_TOP_K + p) as usize
            };
            let (p0, p1, p2, p3, p4, p5, p6, p7) = if pred_tok < FUSED_DRAFT_VOCAB {
                let s0 = sel_ue8m0_to_f32(sel_ld_nc_u8(pr_s + (pred_tok * 8 + blk0) as u64));
                let (x0, x1, x2, x3) =
                    sel_e4m3x4_to_f32x4(sel_ld_nc_u32(pr_w + (pred_tok * 256 + e0) as u64));
                let s1 = sel_ue8m0_to_f32(sel_ld_nc_u8(pr_s + (pred_tok * 8 + blk1) as u64));
                let (y0, y1, y2, y3) =
                    sel_e4m3x4_to_f32x4(sel_ld_nc_u32(pr_w + (pred_tok * 256 + e1) as u64));
                (
                    x0 * s0,
                    x1 * s0,
                    x2 * s0,
                    x3 * s0,
                    y0 * s1,
                    y1 * s1,
                    y2 * s1,
                    y3 * s1,
                )
            } else {
                (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32)
            };
            let mut c = 0usize;
            while c < FUSED_DRAFT_TOP_K {
                let h_row = hs_sh.add(c * FUSED_DRAFT_RANK);
                let mut dot = p0 * *h_row.add(e0)
                    + p1 * *h_row.add(e0 + 1)
                    + p2 * *h_row.add(e0 + 2)
                    + p3 * *h_row.add(e0 + 3)
                    + p4 * *h_row.add(e1)
                    + p5 * *h_row.add(e1 + 1)
                    + p6 * *h_row.add(e1 + 2)
                    + p7 * *h_row.add(e1 + 3);
                dot += warp::shuffle_xor_f32(dot, 16);
                dot += warp::shuffle_xor_f32(dot, 8);
                dot += warp::shuffle_xor_f32(dot, 4);
                dot += warp::shuffle_xor_f32(dot, 2);
                dot += warp::shuffle_xor_f32(dot, 1);
                if lane == 0 {
                    let sc = *unary_sh.add(l * FUSED_DRAFT_TOP_K + c) + dot;
                    if l == 0 {
                        *scores_0_sh.add(c) = sc;
                    } else {
                        *draft_out.add(
                            FUSED_DRAFT_TRANS_WORD0 + (l - 1) * 256 + p * FUSED_DRAFT_TOP_K + c,
                        ) = sc.to_bits();
                    }
                }
                c += 1;
            }
            p += 8;
        }
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        l += 1;
    }

    // 3. Path / Tree-2 branch selection + sparse `DraftTreeQ` (`7 x 16` floats) on thread 0.
    if t_u == 0 {
        let out_tokens = super::arg_u64(a_u, A_M_OUT) as *mut u32;
        let tf_raw = f32::from_bits(super::arg_u64(a_u, DQ_V_TEMP_WORD) as u32);
        let (top_filter_on, top_k, eff_top_p, eff_min_p) = dq_solo_top_filter_params(a_u, 0);
        let temp = if tf_raw > 0.0 && tf_raw.is_finite() && top_k != 1 {
            tf_raw
        } else {
            0.0f32
        };
        let seed = super::arg_u64(a_u, DQ_V_SEED_WORD) as u32;
        let base_step = super::arg_u64(a_u, DQ_V_STEP_WORD) as u32;
        let row_sc = sh_base_ptr.add(256); // scratch [16] f32 inside dead hs_sh

        if tree2_on && nt >= 7 {
            let step0 = dq_solo_row_step_key(a_u, base_step, 0);
            let step1 = dq_solo_row_step_key(a_u, base_step, 1);
            let step2 = dq_solo_row_step_key(a_u, base_step, 2);

            let c0_ptr = cand_sh;
            let a1_c = sel_pick_lane_and_write_q(
                scores_0_sh,
                c0_ptr,
                temp,
                seed,
                step0,
                u32::MAX,
                u32::MAX,
                top_filter_on,
                top_k,
                eff_top_p,
                eff_min_p,
                sel_proj,
            );
            let a1_g = *c0_ptr.add(a1_c);
            let b1_c = sel_pick_lane_and_write_q(
                scores_0_sh,
                c0_ptr,
                temp,
                seed,
                step0,
                a1_g,
                u32::MAX,
                top_filter_on,
                top_k,
                eff_top_p,
                eff_min_p,
                sel_proj.add(3 * FUSED_DRAFT_TOP_K),
            );
            let b1_g = *c0_ptr.add(b1_c);
            let c1_c = sel_pick_lane_and_write_q(
                scores_0_sh,
                c0_ptr,
                temp,
                seed,
                step0,
                a1_g,
                b1_g,
                top_filter_on,
                top_k,
                eff_top_p,
                eff_min_p,
                sel_proj.add(5 * FUSED_DRAFT_TOP_K),
            );
            let c1_g = *c0_ptr.add(c1_c);

            // Step 1 conditioned on a1 -> (a2, d2)
            let c1_ptr = cand_sh.add(FUSED_DRAFT_TOP_K);
            let mut k = 0usize;
            while k < FUSED_DRAFT_TOP_K {
                *row_sc.add(k) = f32::from_bits(
                    *draft_out.add(FUSED_DRAFT_TRANS_WORD0 + a1_c * FUSED_DRAFT_TOP_K + k),
                );
                k += 1;
            }
            let a2_c = sel_pick_lane_and_write_q(
                row_sc,
                c1_ptr,
                temp,
                seed,
                step1,
                u32::MAX,
                u32::MAX,
                top_filter_on,
                top_k,
                eff_top_p,
                eff_min_p,
                sel_proj.add(FUSED_DRAFT_TOP_K),
            );
            let a2_g = *c1_ptr.add(a2_c);
            let d2_c = sel_pick_lane_and_write_q(
                row_sc,
                c1_ptr,
                temp,
                seed,
                step1,
                a2_g,
                u32::MAX,
                top_filter_on,
                top_k,
                eff_top_p,
                eff_min_p,
                sel_proj.add(6 * FUSED_DRAFT_TOP_K),
            );
            let d2_g = *c1_ptr.add(d2_c);

            // Step 1 conditioned on b1 -> b2 (distinct bilinear conditioning!)
            let mut k = 0usize;
            while k < FUSED_DRAFT_TOP_K {
                *row_sc.add(k) = f32::from_bits(
                    *draft_out.add(FUSED_DRAFT_TRANS_WORD0 + b1_c * FUSED_DRAFT_TOP_K + k),
                );
                k += 1;
            }
            let b2_c = sel_pick_lane_and_write_q(
                row_sc,
                c1_ptr,
                temp,
                seed,
                step1,
                u32::MAX,
                u32::MAX,
                top_filter_on,
                top_k,
                eff_top_p,
                eff_min_p,
                sel_proj.add(4 * FUSED_DRAFT_TOP_K),
            );
            let b2_g = *c1_ptr.add(b2_c);

            // Step 2 conditioned on a2 -> a3
            let c2_ptr = cand_sh.add(2 * FUSED_DRAFT_TOP_K);
            let mut k = 0usize;
            while k < FUSED_DRAFT_TOP_K {
                *row_sc.add(k) = f32::from_bits(
                    *draft_out.add(FUSED_DRAFT_TRANS_WORD0 + 256 + a2_c * FUSED_DRAFT_TOP_K + k),
                );
                k += 1;
            }
            let a3_c = sel_pick_lane_and_write_q(
                row_sc,
                c2_ptr,
                temp,
                seed,
                step2,
                u32::MAX,
                u32::MAX,
                top_filter_on,
                top_k,
                eff_top_p,
                eff_min_p,
                sel_proj.add(2 * FUSED_DRAFT_TOP_K),
            );
            let a3_g = *c2_ptr.add(a3_c);

            // Align `draft_out[CAND/UNARY]` slots `3, 5` (step 0) and `4, 6` (step 1) 1:1 with
            // node-indexed `DraftTreeQ` `q_probs` rows `[a1, a2, a3, b1, b2, c1, d2]`.
            let mut k = 0usize;
            while k < FUSED_DRAFT_TOP_K {
                let g0 = *cand_sh.add(k);
                let u0 = (*unary_sh.add(k)).to_bits();
                *draft_out.add(FUSED_DRAFT_CAND_WORD0 + 3 * FUSED_DRAFT_TOP_K + k) = g0;
                *draft_out.add(FUSED_DRAFT_CAND_WORD0 + 5 * FUSED_DRAFT_TOP_K + k) = g0;
                *draft_out.add(FUSED_DRAFT_UNARY_WORD0 + 3 * FUSED_DRAFT_TOP_K + k) = u0;
                *draft_out.add(FUSED_DRAFT_UNARY_WORD0 + 5 * FUSED_DRAFT_TOP_K + k) = u0;
                let g1 = *cand_sh.add(FUSED_DRAFT_TOP_K + k);
                let u1 = (*unary_sh.add(FUSED_DRAFT_TOP_K + k)).to_bits();
                *draft_out.add(FUSED_DRAFT_CAND_WORD0 + 4 * FUSED_DRAFT_TOP_K + k) = g1;
                *draft_out.add(FUSED_DRAFT_CAND_WORD0 + 6 * FUSED_DRAFT_TOP_K + k) = g1;
                *draft_out.add(FUSED_DRAFT_UNARY_WORD0 + 4 * FUSED_DRAFT_TOP_K + k) = u1;
                *draft_out.add(FUSED_DRAFT_UNARY_WORD0 + 6 * FUSED_DRAFT_TOP_K + k) = u1;
                k += 1;
            }

            *out_tokens.add(0) = a1_g;
            *out_tokens.add(1) = a2_g;
            *out_tokens.add(2) = a3_g;
            *out_tokens.add(3) = b1_g;
            *out_tokens.add(4) = b2_g;
            *out_tokens.add(5) = c1_g;
            *out_tokens.add(6) = d2_g;
        } else if temp <= 0.0 {
            // Greedy highest-joint-score Linear-8 chain via exact Viterbi DP over 7 x 16 lattice.
            let dp_sh = sh_base_ptr; // [0..112): 7 x 16 f32
            let bp_sh = sh_base_ptr.add(112) as *mut u32; // [112..224): 7 x 16 u32
            let mut c = 0usize;
            while c < FUSED_DRAFT_TOP_K {
                *dp_sh.add(c) = *scores_0_sh.add(c);
                *bp_sh.add(c) = 0;
                c += 1;
            }
            let mut step = 1usize;
            while step < nt {
                let mut c = 0usize;
                while c < FUSED_DRAFT_TOP_K {
                    let mut best_v = f32::NEG_INFINITY;
                    let mut best_p = 0u32;
                    let mut p = 0usize;
                    while p < FUSED_DRAFT_TOP_K {
                        let edge = f32::from_bits(
                            *draft_out.add(
                                FUSED_DRAFT_TRANS_WORD0
                                    + (step - 1) * 256
                                    + p * FUSED_DRAFT_TOP_K
                                    + c,
                            ),
                        );
                        let cand_v = *dp_sh.add((step - 1) * FUSED_DRAFT_TOP_K + p) + edge;
                        if p == 0 || cand_v > best_v {
                            best_v = cand_v;
                            best_p = p as u32;
                        }
                        p += 1;
                    }
                    *dp_sh.add(step * FUSED_DRAFT_TOP_K + c) = best_v;
                    *bp_sh.add(step * FUSED_DRAFT_TOP_K + c) = best_p;
                    c += 1;
                }
                step += 1;
            }
            let mut best_end = 0usize;
            let mut best_end_v = f32::NEG_INFINITY;
            let mut c = 0usize;
            while c < FUSED_DRAFT_TOP_K {
                let v = *dp_sh.add((nt - 1) * FUSED_DRAFT_TOP_K + c);
                if c == 0 || v > best_end_v {
                    best_end_v = v;
                    best_end = c;
                }
                c += 1;
            }
            let chain_sh = sh_base_ptr.add(224) as *mut u32;
            let mut cur = best_end;
            let mut s_rev = nt;
            while s_rev > 0 {
                s_rev -= 1;
                *chain_sh.add(s_rev) = cur as u32;
                cur = *bp_sh.add(s_rev * FUSED_DRAFT_TOP_K + cur) as usize;
            }
            let mut step = 0usize;
            while step < nt {
                let chosen = *chain_sh.add(step) as usize;
                *out_tokens.add(step) = *cand_sh.add(step * FUSED_DRAFT_TOP_K + chosen);
                let q_row = sel_proj.add(step * FUSED_DRAFT_TOP_K);
                let mut c = 0usize;
                while c < FUSED_DRAFT_TOP_K {
                    *q_row.add(c) = if c == chosen { 1.0f32 } else { 0.0f32 };
                    c += 1;
                }
                step += 1;
            }
        } else {
            // T > 0 sequential ancestral walk recording exact conditional DraftTreeQ (7 x 16).
            let mut prev_lane = 0usize;
            let mut step = 0usize;
            while step < nt {
                let sc_ptr = if step == 0 {
                    scores_0_sh as *const f32
                } else {
                    let mut k = 0usize;
                    while k < FUSED_DRAFT_TOP_K {
                        *row_sc.add(k) = f32::from_bits(
                            *draft_out.add(
                                FUSED_DRAFT_TRANS_WORD0
                                    + (step - 1) * 256
                                    + prev_lane * FUSED_DRAFT_TOP_K
                                    + k,
                            ),
                        );
                        k += 1;
                    }
                    row_sc as *const f32
                };
                let step_k = dq_solo_row_step_key(a_u, base_step, step as u32);
                let chosen = sel_pick_lane_and_write_q(
                    sc_ptr,
                    cand_sh.add(step * FUSED_DRAFT_TOP_K),
                    temp,
                    seed,
                    step_k,
                    u32::MAX,
                    u32::MAX,
                    top_filter_on,
                    top_k,
                    eff_top_p,
                    eff_min_p,
                    sel_proj.add(step * FUSED_DRAFT_TOP_K),
                );
                *out_tokens.add(step) = *cand_sh.add(step * FUSED_DRAFT_TOP_K + chosen);
                prev_lane = chosen;
                step += 1;
            }
        }

        // Mirror `[anchor, draft_1..nt]` into `d_fused_draft_out[TOKEN_WORD0..]`.
        *draft_out.add(0) = anchor_tok;
        let mut step = 0usize;
        while step < nt {
            *draft_out.add(1 + step) = *out_tokens.add(step);
            step += 1;
        }
    }
    cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
}

#[inline(always)]
unsafe fn tree2_map_l2g(l2g: *const u32, idx: i32) -> u32 {
    if !l2g.is_null() {
        *l2g.add(idx as usize)
    } else {
        idx as u32
    }
}

/// 1-warp zero-SMEM extraction of the highest-scoring candidate across the `376 * 2 = 752`
/// CTA partial planes distinct from `(excl_i0, excl_i1)` and `(excl_g0, excl_g1)`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn tree2_next_distinct_warp(
    scratch: *const f32,
    l2g: *const u32,
    row_off: usize,
    stride: usize,
    lane: usize,
    excl_i0: i32,
    excl_i1: i32,
    excl_g0: u32,
    excl_g1: u32,
) -> (i32, u32) {
    let mut lv = f32::NEG_INFINITY;
    let mut li = -1i32;
    let mut j = lane;
    while j < FUSED_CTAS {
        let cell = row_off + j;
        let cv0 = *scratch.add(cell);
        let ci0 = (*scratch.add(stride + cell)).to_bits() as i32;
        if ci0 >= 0 && !cv0.is_nan() && ci0 != excl_i0 && ci0 != excl_i1 {
            if li < 0 || cv0 > lv || (cv0 == lv && ci0 < li) {
                let g0 = tree2_map_l2g(l2g, ci0);
                if g0 != excl_g0 && g0 != excl_g1 {
                    lv = cv0;
                    li = ci0;
                }
            }
        }
        let cv1 = *scratch.add(2 * stride + cell);
        let ci1 = (*scratch.add(3 * stride + cell)).to_bits() as i32;
        if ci1 >= 0 && !cv1.is_nan() && ci1 != excl_i0 && ci1 != excl_i1 {
            if li < 0 || cv1 > lv || (cv1 == lv && ci1 < li) {
                let g1 = tree2_map_l2g(l2g, ci1);
                if g1 != excl_g0 && g1 != excl_g1 {
                    lv = cv1;
                    li = ci1;
                }
            }
        }
        j += 32;
    }
    let mut m = 16u32;
    while m >= 1 {
        let ov = warp::shuffle_xor_f32(lv, m);
        let oi = warp::shuffle_xor(li as u32, m) as i32;
        if oi >= 0 && !ov.is_nan() && (li < 0 || ov > lv || (ov == lv && oi < li)) {
            lv = ov;
            li = oi;
        }
        m >>= 1;
    }
    let win_i = warp::shuffle(li as u32, 0) as i32;
    let win_g = if win_i >= 0 {
        tree2_map_l2g(l2g, win_i)
    } else if excl_g0 != 0 && excl_g1 != 0 {
        0u32
    } else if excl_g0 != 1 && excl_g1 != 1 {
        1u32
    } else {
        2u32
    };
    (win_i, win_g)
}

#[inline(always)]
fn dq_fold_pair(best_v: f32, best_i: i32, v: f32, i: i32) -> (f32, i32) {
    if i >= 0 && !v.is_nan() && (best_i < 0 || v > best_v || (v == best_v && i < best_i)) {
        (v, i)
    } else {
        (best_v, best_i)
    }
}

#[inline(always)]
unsafe fn dq_warp_argmax_5(mut best_v: f32, mut best_i: i32) -> (f32, i32) {
    let ov16 = warp::shuffle_xor_f32(best_v, 16);
    let oi16 = warp::shuffle_xor(best_i as u32, 16) as i32;
    (best_v, best_i) = dq_fold_pair(best_v, best_i, ov16, oi16);
    let ov8 = warp::shuffle_xor_f32(best_v, 8);
    let oi8 = warp::shuffle_xor(best_i as u32, 8) as i32;
    (best_v, best_i) = dq_fold_pair(best_v, best_i, ov8, oi8);
    let ov4 = warp::shuffle_xor_f32(best_v, 4);
    let oi4 = warp::shuffle_xor(best_i as u32, 4) as i32;
    (best_v, best_i) = dq_fold_pair(best_v, best_i, ov4, oi4);
    let ov2 = warp::shuffle_xor_f32(best_v, 2);
    let oi2 = warp::shuffle_xor(best_i as u32, 2) as i32;
    (best_v, best_i) = dq_fold_pair(best_v, best_i, ov2, oi2);
    let ov1 = warp::shuffle_xor_f32(best_v, 1);
    let oi1 = warp::shuffle_xor(best_i as u32, 1) as i32;
    dq_fold_pair(best_v, best_i, ov1, oi1)
}

/// 1-warp distinct Tree-2 sibling selector for `dq_top_filter_on`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn dq_tree2_pick_sibling_warp(
    scratch: *const f32,
    l2g: *const u32,
    row_off: usize,
    stride: usize,
    lane: usize,
    my_z: f32,
    my_local_idx: i32,
    my_gid: u32,
    keep: bool,
    g_score: f32,
    excl_i0: i32,
    excl_i1: i32,
    excl_g0: u32,
    excl_g1: u32,
) -> (i32, u32) {
    let avail_base = my_local_idx >= 0
        && my_local_idx != excl_i0
        && my_local_idx != excl_i1
        && my_gid != excl_g0
        && my_gid != excl_g1;
    let avail_keep = keep && avail_base;
    let (_, k_win_i) = dq_warp_argmax_5(
        if avail_keep { g_score } else { f32::NEG_INFINITY },
        if avail_keep { my_local_idx } else { -1 },
    );
    if k_win_i >= 0 {
        return (k_win_i, tree2_map_l2g(l2g, k_win_i));
    }
    let (_, z_win_i) = dq_warp_argmax_5(
        if avail_base { my_z } else { f32::NEG_INFINITY },
        if avail_base { my_local_idx } else { -1 },
    );
    if z_win_i >= 0 {
        return (z_win_i, tree2_map_l2g(l2g, z_win_i));
    }
    tree2_next_distinct_warp(
        scratch,
        l2g,
        row_off,
        stride,
        lane,
        excl_i0,
        excl_i1,
        excl_g0,
        excl_g1,
    )
}

/// 1-warp zero-SMEM coupled `top_k`/`top_p`/`min_p` truncation + Coupled Gumbel-Max draw
/// over the 752 unperturbed CTA top-2 draft candidates in `scratch` planes `(0,1)` & `(2,3)`.
/// Under canonical 8-node TREE2 (`[r0, a1, a2, a3, b1, b2, c1, d2]`):
/// - `row 0` writes `out_tokens[0]=a1, [3]=b1, [5]=c1` (pos +1).
/// - `row 1` writes `out_tokens[1]=a2, [4]=b2(=d2), [6]=d2` (exact RoPE pos +2 & step_key +1).
/// - `row 2` writes `out_tokens[2]=a3` (pos +3); `row >= 3` skips `out_tokens[row]` (`0` races).
#[inline(always)]
unsafe fn reduce_tc_row_top_filter_warp(
    cx: &Ctx,
    args_u: u64,
    row: usize,
    nt_u: usize,
    lane: usize,
    tree2_on: bool,
) {
    const LN2: f32 = 0.6931471805599453f32;

    let mut f_args = args_u;
    let mut f_row = row as u32;
    let mut f_nt = nt_u as u32;
    let mut f_lane = lane as u32;
    cuda_device::ptx_asm!(
        "",
        inout("+l") f_args,
        inout("+r") f_row,
        inout("+r") f_nt,
        inout("+r") f_lane,
        clobber("memory"),
    );

    let row_us = f_row as usize;
    let lane_us = f_lane as usize;
    let stride = (f_nt as usize) * FUSED_CTAS;
    let row_off = row_us * FUSED_CTAS;
    let scratch =
        lm_stats_scratch_ptr(f_args, f_nt as usize, super::arg_u64(f_args, A_L_VOCAB) as i32);

    let (_, top_k, eff_top_p, eff_min_p) = dq_solo_top_filter_params(f_args, 0);
    let tf = f32::from_bits(super::arg_u64(f_args, DQ_V_TEMP_WORD) as u32);
    let k_cap: u32 = if top_k > 0 { top_k.min(32) } else { 32 };

    let mut my_z = f32::NEG_INFINITY;
    let mut my_local_idx = -1i32;
    let mut ceil_v = f32::INFINITY;
    let mut ceil_i = -1i32;
    let mut z0 = f32::NEG_INFINITY;
    let mut sum_w = 0.0f32;
    let mut s_last = 0u32;
    let mut n_found = 0u32;

    let mut s = 0u32;
    while s < k_cap {
        let mut lv = f32::NEG_INFINITY;
        let mut li = -1i32;
        let mut j = lane_us;
        while j < FUSED_CTAS {
            let cell = row_off + j;
            let cv0 = *scratch.add(cell);
            let ci0 = (*scratch.add(stride + cell)).to_bits() as i32;
            if ci0 >= 0
                && !cv0.is_nan()
                && (ceil_i < 0 || cv0 < ceil_v || (cv0 == ceil_v && ci0 > ceil_i))
            {
                if li < 0 || cv0 > lv || (cv0 == lv && ci0 < li) {
                    lv = cv0;
                    li = ci0;
                }
            }
            let cv1 = *scratch.add(2 * stride + cell);
            let ci1 = (*scratch.add(3 * stride + cell)).to_bits() as i32;
            if ci1 >= 0
                && !cv1.is_nan()
                && (ceil_i < 0 || cv1 < ceil_v || (cv1 == ceil_v && ci1 > ceil_i))
            {
                if li < 0 || cv1 > lv || (cv1 == lv && ci1 < li) {
                    lv = cv1;
                    li = ci1;
                }
            }
            j += 32;
        }
        let (win_v, win_i) = dq_warp_argmax_5(lv, li);
        if win_i < 0 || (s > 0 && !(win_v > f32::NEG_INFINITY)) {
            break;
        }
        if f_lane == s {
            my_z = win_v;
            my_local_idx = win_i;
        }
        ceil_v = win_v;
        ceil_i = win_i;
        s_last = s;
        n_found = s + 1;
        if s == 0 {
            z0 = win_v;
        }
        let w_s = if s == 0 {
            1.0f32
        } else {
            ((win_v - z0) / tf).exp()
        };
        sum_w += w_s;
        let rem = (k_cap - 1 - s) as f32;
        let stop_min_p = eff_min_p > 0.0 && w_s < eff_min_p;
        let stop_top_p = eff_top_p < 1.0 && sum_w >= eff_top_p * (sum_w + rem * w_s);
        if s >= 3 && (stop_min_p || stop_top_p) {
            break;
        }
        s += 1;
    }

    if n_found == 0 {
        if f_lane == 0 {
            refuse_if_served(cx, true);
        }
        return;
    }

    let w = if f_lane <= s_last && my_local_idx >= 0 {
        if f_lane == 0 {
            1.0f32
        } else {
            ((my_z - z0) / tf).exp()
        }
    } else {
        0.0f32
    };

    let mut incl_w = w;
    let u1 = warp::shuffle_f32(incl_w, if f_lane >= 1 { f_lane - 1 } else { 0 });
    if f_lane >= 1 {
        incl_w += u1;
    }
    let u2 = warp::shuffle_f32(incl_w, if f_lane >= 2 { f_lane - 2 } else { 0 });
    if f_lane >= 2 {
        incl_w += u2;
    }
    let u4 = warp::shuffle_f32(incl_w, if f_lane >= 4 { f_lane - 4 } else { 0 });
    if f_lane >= 4 {
        incl_w += u4;
    }
    let u8 = warp::shuffle_f32(incl_w, if f_lane >= 8 { f_lane - 8 } else { 0 });
    if f_lane >= 8 {
        incl_w += u8;
    }
    let u16 = warp::shuffle_f32(incl_w, if f_lane >= 16 { f_lane - 16 } else { 0 });
    if f_lane >= 16 {
        incl_w += u16;
    }

    let z_tot = warp::shuffle_f32(incl_w, s_last);
    let excl_w = incl_w - w;
    let keep = (f_lane == 0 && my_local_idx >= 0)
        || (f_lane <= s_last
            && my_local_idx >= 0
            && w >= eff_min_p
            && (eff_top_p >= 1.0 || excl_w < eff_top_p * z_tot));

    let l2g = super::arg_u64(f_args, A_M_L2G) as *const u32;
    let out_tokens = super::arg_u64(f_args, A_M_OUT) as *mut u32;
    let seed = super::arg_u64(f_args, DQ_V_SEED_WORD) as u32;
    let base_step = super::arg_u64(f_args, DQ_V_STEP_WORD) as u32;
    let step_key = dq_solo_row_step_key(f_args, base_step, f_row);

    let my_gid = if my_local_idx >= 0 {
        tree2_map_l2g(l2g, my_local_idx)
    } else {
        0u32
    };
    let g_score = if keep {
        my_z / tf + dq_gumbel_noise(seed, step_key, my_gid)
    } else {
        f32::NEG_INFINITY
    };
    let (_, top1_i) = dq_warp_argmax_5(g_score, if keep { my_local_idx } else { -1 });
    let top1_gid = if top1_i >= 0 {
        tree2_map_l2g(l2g, top1_i)
    } else {
        0u32
    };
    let z1 = if n_found >= 2 {
        warp::shuffle_f32(my_z, 1)
    } else {
        f32::NEG_INFINITY
    };

    if f_lane == 0 {
        if top1_i < 0 {
            refuse_if_served(cx, true);
        } else {
            if !tree2_on || row_us < 3 {
                *out_tokens.add(row_us) = top1_gid;
            }
            let global_lse = if z_tot > 0.0 && z_tot.is_finite() {
                z0 + tf * dq_lg2_approx(z_tot) * LN2
            } else {
                z0
            };
            let raw_margin = if z1 > f32::NEG_INFINITY {
                z0 - z1
            } else {
                0.0f32
            };
            let margin = if raw_margin.is_finite() && raw_margin > 0.0 {
                raw_margin
            } else {
                0.0f32
            };
            let top1_mass = if z_tot > 0.0 && z_tot.is_finite() {
                let m = 1.0f32 / z_tot;
                if m > 1.0 {
                    1.0f32
                } else if m < 0.0 {
                    0.0f32
                } else {
                    m
                }
            } else {
                1.0f32
            };
            let tbase = scratch.add(5 * stride + row_us * 8);
            *tbase.add(0) = z0;
            *tbase.add(1) = f32::from_bits(top1_i as u32);
            *tbase.add(2) = z1;
            *tbase.add(3) = global_lse;
            *tbase.add(4) = margin;
            *tbase.add(5) = top1_mass;
            *tbase.add(6) = 0.0f32;
            *tbase.add(7) = 0.0f32;
        }
    }

    if tree2_on && row_us == 0 {
        let (top2_i, b1) = dq_tree2_pick_sibling_warp(
            scratch as *const f32,
            l2g,
            row_off,
            stride,
            lane_us,
            my_z,
            my_local_idx,
            my_gid,
            keep,
            g_score,
            top1_i,
            top1_i,
            top1_gid,
            top1_gid,
        );
        let (_, c1) = dq_tree2_pick_sibling_warp(
            scratch as *const f32,
            l2g,
            row_off,
            stride,
            lane_us,
            my_z,
            my_local_idx,
            my_gid,
            keep,
            g_score,
            top1_i,
            top2_i,
            top1_gid,
            b1,
        );
        if f_lane == 0 {
            *out_tokens.add(3) = b1;
            *out_tokens.add(5) = c1;
        }
    } else if tree2_on && row_us == 1 {
        let (_, d2) = dq_tree2_pick_sibling_warp(
            scratch as *const f32,
            l2g,
            row_off,
            stride,
            lane_us,
            my_z,
            my_local_idx,
            my_gid,
            keep,
            g_score,
            top1_i,
            top1_i,
            top1_gid,
            top1_gid,
        );
        if f_lane == 0 {
            *out_tokens.add(4) = d2;
            *out_tokens.add(6) = d2;
        }
    }
}

/// Winning-CTA parallel 8-warp reduction (`nt <= 16`, striding `row += 8`, `0` internal `bar.sync`,
/// `0 B` SMEM) with canonical 8-node TREE2 distinct-child extraction.
#[inline(always)]
unsafe fn reduce_tc_all_rows_parallel_warps(
    cx: &Ctx,
    args_u: u64,
    tid_u: u32,
    nt_u: usize,
    tree2_on: bool,
    sel_on: bool,
) {
    const LOG2E: f32 = 1.4426950408889634f32;
    const LN2: f32 = 0.6931471805599453f32;

    let warp_id = (tid_u >> 5) as usize;
    let lane = (tid_u & 31) as usize;
    let scratch =
        lm_stats_scratch_ptr(args_u, nt_u, super::arg_u64(args_u, A_L_VOCAB) as i32);
    let l2g = super::arg_u64(args_u, A_M_L2G) as *const u32;
    let out_tokens = super::arg_u64(args_u, A_M_OUT) as *mut u32;
    let stride = nt_u * FUSED_CTAS;
    let batch_meta_u = super::arg_u64(args_u, B_DRAFT_BATCH_META_PTR_WORD);
    let (dq_top_filter_on, _, _, _) = dq_solo_top_filter_params(args_u, batch_meta_u);

    let mut row = warp_id;
    while row < nt_u {
        let row_off = row * FUSED_CTAS;

        if dq_top_filter_on && !sel_on {
            reduce_tc_row_top_filter_warp(cx, args_u, row, nt_u, lane, tree2_on);
        } else {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = -1i32;
            let mut second_v = f32::NEG_INFINITY;
            let mut lse_m = f32::NEG_INFINITY;
            let mut lse_sum = 0.0f32;

            let mut j = lane;
            while j < FUSED_CTAS {
                let cell = row_off + j;
                let cv = *scratch.add(cell);
                let ci = (*scratch.add(stride + cell)).to_bits() as i32;
                let cs2 = *scratch.add(2 * stride + cell);
                let clse = *scratch.add(4 * stride + cell);
                if ci >= 0 && !cv.is_nan() {
                    if best_i < 0 || cv > best_v || (cv == best_v && ci < best_i) {
                        second_v = if best_i >= 0 && best_v > cs2 { best_v } else { cs2 };
                        best_v = cv;
                        best_i = ci;
                    } else {
                        let c2 = if cv > second_v { cv } else { second_v };
                        second_v = if cs2 > c2 { cs2 } else { c2 };
                    }
                    if !clse.is_nan() && clse > f32::NEG_INFINITY {
                        if lse_sum <= 0.0 {
                            lse_m = clse;
                            lse_sum = 1.0f32;
                        } else {
                            let nm = if clse > lse_m { clse } else { lse_m };
                            lse_sum = lse_sum * dq_ex2_approx((lse_m - nm) * LOG2E)
                                + dq_ex2_approx((clse - nm) * LOG2E);
                            lse_m = nm;
                        }
                    }
                }
                j += 32;
            }

            let mut mask = 16u32;
            while mask >= 1 {
                let ov = warp::shuffle_xor_f32(best_v, mask);
                let oi = warp::shuffle_xor(best_i as u32, mask) as i32;
                let os2 = warp::shuffle_xor_f32(second_v, mask);
                let om = warp::shuffle_xor_f32(lse_m, mask);
                let ols = warp::shuffle_xor_f32(lse_sum, mask);
                if oi >= 0 && !ov.is_nan() {
                    if best_i < 0 || ov > best_v || (ov == best_v && oi < best_i) {
                        second_v = if best_i >= 0 && best_v > os2 { best_v } else { os2 };
                        best_v = ov;
                        best_i = oi;
                    } else {
                        let c2 = if ov > second_v { ov } else { second_v };
                        second_v = if os2 > c2 { os2 } else { c2 };
                    }
                    if lse_sum <= 0.0 {
                        lse_m = om;
                        lse_sum = ols;
                    } else if ols > 0.0 {
                        let nm = if om > lse_m { om } else { lse_m };
                        lse_sum = lse_sum * dq_ex2_approx((lse_m - nm) * LOG2E)
                            + ols * dq_ex2_approx((om - nm) * LOG2E);
                        lse_m = nm;
                    }
                }
                mask >>= 1;
            }

            if lane == 0 {
                if best_i < 0 {
                    refuse_if_served(cx, true);
                } else {
                    // Under canonical 8-node TREE2 (`[r0, a1, a2, a3, b1, b2, c1, d2]`):
                    // - Warp 0 (`row 0`) owns `out_tokens[0]=a1, [3]=b1, [5]=c1` (distinct top-3, pos +1).
                    // - Warp 1 (`row 1`) owns `out_tokens[1]=a2, [4]=b2(=d2), [6]=d2` (distinct top-2, pos +2).
                    // - Warp 2 (`row 2`) owns `out_tokens[2]=a3` (pos +3).
                    // Warps >= 3 skip `out_tokens[row]` so every slot has a unique writer (`0` races).
                    if !tree2_on || row < 3 {
                        *out_tokens.add(row) = tree2_map_l2g(l2g, best_i);
                    }
                    let global_lse = if lse_sum > 0.0 {
                        lse_m + dq_lg2_approx(lse_sum) * LN2
                    } else {
                        best_v
                    };
                    let margin = if second_v > f32::NEG_INFINITY {
                        best_v - second_v
                    } else {
                        0.0f32
                    };
                    let top1_mass = dq_ex2_approx((best_v - global_lse) * LOG2E);
                    let tbase = scratch.add(5 * stride + row * 8);
                    *tbase.add(0) = best_v;
                    *tbase.add(1) = f32::from_bits(best_i as u32);
                    *tbase.add(2) = second_v;
                    *tbase.add(3) = global_lse;
                    *tbase.add(4) = margin;
                    *tbase.add(5) = top1_mass;
                    *tbase.add(6) = 0.0f32;
                    *tbase.add(7) = 0.0f32;
                }
            }

            if tree2_on && row == 0 {
                let top1_i = warp::shuffle(best_i as u32, 0) as i32;
                let a1 = if top1_i >= 0 {
                    tree2_map_l2g(l2g, top1_i)
                } else {
                    0u32
                };
                let (top2_i, b1) = tree2_next_distinct_warp(
                    scratch as *const f32,
                    l2g,
                    row_off,
                    stride,
                    lane,
                    top1_i,
                    top1_i,
                    a1,
                    a1,
                );
                let (_, c1) = tree2_next_distinct_warp(
                    scratch as *const f32,
                    l2g,
                    row_off,
                    stride,
                    lane,
                    top1_i,
                    top2_i,
                    a1,
                    b1,
                );
                if lane == 0 {
                    *out_tokens.add(3) = b1;
                    *out_tokens.add(5) = c1;
                }
            } else if tree2_on && row == 1 {
                let top1_i = warp::shuffle(best_i as u32, 0) as i32;
                let a2 = if top1_i >= 0 {
                    tree2_map_l2g(l2g, top1_i)
                } else {
                    0u32
                };
                let (_, d2) = tree2_next_distinct_warp(
                    scratch as *const f32,
                    l2g,
                    row_off,
                    stride,
                    lane,
                    top1_i,
                    top1_i,
                    a2,
                    a2,
                );
                if lane == 0 {
                    *out_tokens.add(4) = d2;
                    *out_tokens.add(6) = d2;
                }
            }
        }
        row += 8;
    }
}

/// 1-warp final-CTA logit-margin summary & adaptive-width recommendation.
#[inline(always)]
unsafe fn finalize_draft_margin_telemetry_warp0(args_u: u64, nt_u: usize) {
    const LOG2E: f32 = 1.4426950408889634f32;
    const LN2: f32 = 0.6931471805599453f32;

    if thread::threadIdx_y() != 0 {
        return;
    }
    let nt_eff = nt_u.min(8);
    if nt_eff == 0 {
        return;
    }
    let scratch =
        lm_stats_scratch_ptr(args_u, nt_u, super::arg_u64(args_u, A_L_VOCAB) as i32);
    if scratch.is_null() {
        return;
    }
    let lane = thread::threadIdx_x() as usize;
    let stride = nt_u * FUSED_CTAS;

    let (margin_l, mass_l) = if lane < nt_eff {
        let tbase = scratch.add(5 * stride + lane * 8);
        (*tbase.add(4), *tbase.add(5))
    } else {
        (f32::INFINITY, 1.0f32)
    };

    let mut pref_min = margin_l;
    let s1 = warp::shuffle_f32(pref_min, if lane >= 1 { (lane - 1) as u32 } else { 0 });
    if lane >= 1 && s1 < pref_min {
        pref_min = s1;
    }
    let s2 = warp::shuffle_f32(pref_min, if lane >= 2 { (lane - 2) as u32 } else { 0 });
    if lane >= 2 && s2 < pref_min {
        pref_min = s2;
    }
    let s4 = warp::shuffle_f32(pref_min, if lane >= 4 { (lane - 4) as u32 } else { 0 });
    if lane >= 4 && s4 < pref_min {
        pref_min = s4;
    }

    let margin_min_bits = super::arg_u64(args_u, W94_DRAFT_MARGIN_MIN_WORD) as u32;
    let margin_min = if margin_min_bits != 0 {
        let v = f32::from_bits(margin_min_bits);
        if v > 0.0 { v } else { 0.0f32 }
    } else {
        0.0f32
    };

    let pass_lane = lane < nt_eff && (margin_min <= 0.0 || margin_l >= margin_min);
    let pass_mask = warp::ballot(pass_lane);
    let valid_mask = (1u32 << (nt_eff as u32)) - 1u32;
    let fail_mask = valid_mask & !pass_mask;
    let conf_slots = if fail_mask == 0 {
        nt_eff as u32
    } else {
        fail_mask.trailing_zeros()
    };
    let conf_w = conf_slots + 1;

    let evict_ptr_u = super::arg_u64(args_u, W94_SPEC_EVICT_CFG_PTR_WORD);
    let rec_w = if evict_ptr_u != 0 {
        let p = evict_ptr_u as *const super::fused_draft::EvictCalibParams;
        let max_w = ((nt_eff as u32) + 1).min(8);
        let w_max = (*p).w_max.min(8).max(1).min(max_w);
        let w_min = (*p).w_min.min(8).max(1).min(w_max);
        let a_logit = (*p).a_logit;
        let b_margin = (*p).b_margin;
        let rho_ema = (*p).rho_ema;
        let c_draft_ms = (*p).c_draft_ms;
        let c_base_verify_ms = (*p).c_base_verify_ms;
        let c_per_grp_ms = (*p).c_per_grp_ms;
        let c_ovh_per_w_ms = (*p).c_ovh_per_w_ms;
        let mut surv = 1.0f32;
        let mut exp_acc = 1.0f32;
        let mut best_u = -1.0f32;
        let mut best_w = w_min;
        let mut pow_502_512 = (502.0f32 / 512.0f32) * (502.0f32 / 512.0f32);
        let n_eval = w_max.saturating_sub(1);
        let mut s = 0u32;
        while s < n_eval {
            let ms = warp::shuffle_f32(margin_l, s);
            let ps = warp::shuffle_f32(mass_l, s);
            let m_c = if ms < 0.0 {
                0.0f32
            } else if ms > 32.0 {
                32.0f32
            } else {
                ms
            };
            let p_c = if ps < 1e-4 {
                1e-4f32
            } else if ps > 0.9999 {
                0.9999f32
            } else {
                ps
            };
            let logit_m = dq_lg2_approx(p_c / (1.0f32 - p_c)) * LN2;
            let bias_s = *core::ptr::addr_of!((*p).bias).cast::<f32>().add((s.min(6)) as usize);
            let z = a_logit * logit_m + b_margin * m_c + bias_s;
            let p_i = 1.0f32 / (1.0f32 + dq_ex2_approx(-z * LOG2E));
            surv *= p_i;
            exp_acc += surv;
            let w_cand = s + 2;
            let n_uniq = 512.0f32 * (1.0f32 - pow_502_512);
            pow_502_512 *= 502.0f32 / 512.0f32;
            let n_grp = 10.0f32 + (1.0f32 - rho_ema) * (n_uniq - 10.0f32);
            let t_hat = c_draft_ms
                + c_base_verify_ms
                + n_grp * c_per_grp_ms
                + (w_cand as f32) * c_ovh_per_w_ms;
            if w_cand >= w_min {
                let denom = if t_hat > 0.1 { t_hat } else { 0.1f32 };
                let u = exp_acc / denom;
                if u >= best_u {
                    best_u = u;
                    best_w = w_cand;
                }
            }
            s += 1;
        }
        let ev_w = best_w.max(w_min).min(w_max);
        if margin_min > 0.0 {
            ev_w.min(conf_w.max(w_min).min(w_max))
        } else {
            ev_w
        }
    } else {
        conf_w
    };

    let clean_mask = pass_mask & valid_mask;
    let summary_bits = (rec_w & 0xFF) | ((conf_w & 0xFF) << 8) | ((clean_mask & 0xFFFF) << 16);
    if lane < nt_eff {
        let tbase = scratch.add(5 * stride + lane * 8);
        *tbase.add(6) = pref_min;
        *tbase.add(7) = f32::from_bits(summary_bits);
    }

    let telem_ptr_u = super::arg_u64(args_u, W94_DRAFT_MARGIN_TELEM_PTR_WORD);
    if telem_ptr_u != 0 {
        let mut m_sum = if lane < nt_eff { margin_l } else { 0.0f32 };
        m_sum += warp::shuffle_xor_f32(m_sum, 4);
        m_sum += warp::shuffle_xor_f32(m_sum, 2);
        m_sum += warp::shuffle_xor_f32(m_sum, 1);

        let mut p_min = if lane < nt_eff { mass_l } else { f32::INFINITY };
        let p4 = warp::shuffle_xor_f32(p_min, 4);
        if p4 < p_min {
            p_min = p4;
        }
        let p2 = warp::shuffle_xor_f32(p_min, 2);
        if p2 < p_min {
            p_min = p2;
        }
        let p1 = warp::shuffle_xor_f32(p_min, 1);
        if p1 < p_min {
            p_min = p1;
        }

        let min_margin = warp::shuffle_f32(pref_min, (nt_eff - 1) as u32);
        let out = telem_ptr_u as *mut super::fused_draft::DraftMarginTelemetry;
        if lane < 8 {
            *core::ptr::addr_of_mut!((*out).margins).cast::<f32>().add(lane) =
                if lane < nt_eff { margin_l } else { 0.0f32 };
        }
        if lane == 0 {
            (*out).nt = nt_eff as u32;
            (*out).conf_w = conf_w;
            (*out).rec_w = rec_w;
            (*out).pass_mask = clean_mask;
            (*out).min_margin = min_margin;
            (*out).mean_margin = m_sum / (nt_eff as f32);
            (*out).margin_min = margin_min;
            (*out).top1_mass_min = p_min;
        }
    }
}

/// 1-warp GPU `draft -> verify` staging bridge (single-session).
#[inline(always)]
unsafe fn stage_draft_to_verify_warp0(args_u: u64, _dt_u: u64, nt_u: usize) {
    if thread::threadIdx_y() != 0 {
        return;
    }
    let tok_bank = super::arg_u64(args_u, BRIDGE_TOK_BANK_WORD) as *mut i32;
    let pos_bank = super::arg_u64(args_u, BRIDGE_POS_BANK_WORD) as *mut i32;
    let prev_toks = super::arg_u64(args_u, BRIDGE_PREV_TOKS_WORD) as *mut u32;
    let draft_meta = super::arg_u64(args_u, BRIDGE_DRAFT_META_WORD) as *const i64;
    let draft_out = super::arg_u64(args_u, A_M_OUT) as *const u32;
    if tok_bank.is_null()
        || pos_bank.is_null()
        || prev_toks.is_null()
        || draft_meta.is_null()
        || draft_out.is_null()
    {
        return;
    }
    let lane = thread::threadIdx_x() as usize;
    let n = (nt_u + 1).min(8);
    let pos0 = (*draft_meta.add(2)) as i32;
    let k88_toks = super::arg_u64(args_u, BRIDGE_K88_TOKS_WORD) as *const u32;
    let anchor = if !k88_toks.is_null() {
        *k88_toks
    } else {
        *draft_out.sub(1)
    };
    let tok_lane = if lane == 0 {
        anchor
    } else if lane < n {
        *draft_out.add(lane - 1)
    } else {
        0u32
    };
    let mode_flags = super::arg_u64(args_u, SPEC_MODE_FLAGS_WORD);
    let copy_bypass = (mode_flags & SPEC_FLAG_COPY_INDEX_BYPASS) != 0
        && super::arg_u64(args_u, SPEC_COPY_TOKS_PTR_WORD) != 0;
    let tree2_on = !copy_bypass
        && (mode_flags & SPEC_FLAG_TREE2_VERIFY_BIT) != 0
        && super::arg_u64(args_u, B_DRAFT_BATCH_META_PTR_WORD) == 0
        && nt_u >= 7;
    let src_lane = if tree2_on {
        if lane > 0 && lane < 8 {
            let d_raw = super::arg_u64(args_u, W94_TREE2_POS_DELTAS_WORD);
            let deltas = if d_raw != 0 {
                d_raw
            } else {
                super::fused_draft::TREE2_CANONICAL_DELTAS
            };
            ((deltas >> (32 + (lane as u32) * 4)) & 0xF) as u32
        } else {
            0u32
        }
    } else if lane > 0 {
        (lane - 1) as u32
    } else {
        0u32
    };
    let prev_shuf = warp::shuffle(tok_lane, src_lane);

    if lane < 8 {
        let prev0 = if lane == 0 {
            super::arg_u64(args_u, BRIDGE_LAST_TOK_WORD) as u32
        } else {
            prev_shuf
        };
        *tok_bank.add(lane) = if lane < n { tok_lane as i32 } else { 0 };
        *pos_bank.add(lane * 2) = if lane < n { pos0 + (lane as i32) } else { 0 };
        *pos_bank.add(lane * 2 + 1) = if lane < n { pos0 + (lane as i32) + 1 } else { 0 };
        *prev_toks.add(lane) = if lane < n { prev0 } else { 0 };
    }
}

/// Multi-Agent 1-warp GPU `draft -> verify` staging bridge (winning CTA Warp 0).
#[inline(always)]
unsafe fn stage_multi_spec_draft_to_verify_warp0(args_u: u64, nt_u: usize) {
    if thread::threadIdx_y() != 0 {
        return;
    }
    if nt_u == 0 || nt_u > 16 {
        return;
    }
    let tok_bank = super::arg_u64(args_u, BRIDGE_TOK_BANK_WORD) as *mut u32;
    let out_tokens = super::arg_u64(args_u, A_M_OUT) as *const u32;
    let dmeta_base = super::arg_u64(args_u, B_DRAFT_BATCH_META_PTR_WORD)
        as *const super::fused::DraftBatchRowMeta;
    let vmeta_base =
        super::arg_u64(args_u, super::fused::B_ROW_META_PTR) as *mut super::fused::BatchRowMeta;
    let ctrl =
        super::arg_u64(args_u, super::fused::B_SPEC_CTRL_PTR) as *mut super::fused::BatchSpecCtrl;
    if tok_bank.is_null()
        || out_tokens.is_null()
        || dmeta_base.is_null()
        || vmeta_base.is_null()
        || ctrl.is_null()
    {
        return;
    }
    let lane = thread::threadIdx_x();
    let active = lane < (nt_u as u32);
    let (tok, lt, glen) = if active {
        let dmp = dmeta_base.add(lane as usize);
        let flags = *core::ptr::addr_of!((*dmp).flags);
        let t = if (flags & 2) != 0 {
            let d_tok = *out_tokens.add(lane as usize);
            *tok_bank.add(lane as usize) = d_tok;
            d_tok
        } else {
            *tok_bank.add(lane as usize)
        };
        let lt_v = *core::ptr::addr_of!((*dmp).local_tok) as u32;
        let glen_v = *core::ptr::addr_of!((*dmp).group_len) as u32;
        (t, lt_v, glen_v)
    } else {
        (0u32, 0u32, 0u32)
    };
    let prev1: u32;
    cuda_device::ptx_asm!(
        "shfl.sync.up.b32 %0, %1, 1, 0x0, 0xffffffff;",
        out("=r") prev1,
        in("r") tok,
    );
    let prev2: u32;
    cuda_device::ptx_asm!(
        "shfl.sync.up.b32 %0, %1, 2, 0x0, 0xffffffff;",
        out("=r") prev2,
        in("r") tok,
    );
    let next1: u32;
    cuda_device::ptx_asm!(
        "shfl.sync.down.b32 %0, %1, 1, 0x1f, 0xffffffff;",
        out("=r") next1,
        in("r") tok,
    );
    if active {
        let vm = vmeta_base.add(lane as usize);
        if lt >= 1 {
            (*vm).prev_tok = prev1;
        }
        if lt >= 2 {
            (*vm).prev2_tok = prev2;
        }
        if lt + 1 < glen {
            *core::ptr::addr_of_mut!((*ctrl).draft_toks)
                .cast::<u32>()
                .add(lane as usize) = next1;
        }
    }
    cuda_device::ptx_asm!("membar.gl;", clobber("memory"));
}

/// Stage-7D native MXFP8 fused draft epilogue (`D_CTR_MLP_DONE[4]` -> `dq_final_norm` ->
/// MXFP8 `dq_lm_head` -> parallel reduce + margin telemetry + GPU `draft -> verify` bridge).
#[inline(always)]
pub(crate) unsafe fn run_s7c_epilogue_fused<const USE_EXT_SMEM: bool>(
    cx: &Ctx,
    d_ctr_base: u64,
    d_gen: u32,
) {
    if cx.is_barrier_walk() {
        return;
    }

    // CopyIndex bypass: touch ZERO counters (matching `fused_draft.rs` `D_S7_GEN` skip).
    if is_copy_index_bypass_active(cx) {
        let scx = super::fused::stage_cx(cx);
        let nt_u = scx.a64(A_M_NROWS) as usize;
        let out_tokens = scx.ap::<u32>(A_M_OUT);
        if out_tokens.is_null() || nt_u == 0 || nt_u > 16 {
            super::refuse_trap();
        }
        if scx.bx == 0 {
            if scx.tid < nt_u {
                let copy_src = scx.ap::<u32>(SPEC_COPY_TOKS_PTR_WORD) as *const u32;
                let tok = *copy_src.add(scx.tid);
                *out_tokens.add(scx.tid) = tok;
                if is_fast_tc_head(&scx) {
                    let scratch = scx.ap::<f32>(A_L_LOGITS);
                    let tbase = scratch.add(5 * nt_u * FUSED_CTAS + scx.tid * 8);
                    let nt_eff = nt_u.min(8) as u32;
                    let w_full = nt_eff + 1;
                    let full_mask = (1u32 << nt_eff) - 1u32;
                    let summary_bits = (w_full & 0xFF)
                        | ((w_full & 0xFF) << 8)
                        | ((full_mask & 0xFFFF) << 16);
                    *tbase.add(0) = 8.0f32;
                    *tbase.add(1) = f32::from_bits(tok);
                    *tbase.add(2) = 0.0f32;
                    *tbase.add(3) = 8.02f32;
                    *tbase.add(4) = 8.0f32;
                    *tbase.add(5) = 0.98f32;
                    *tbase.add(6) = 8.0f32;
                    *tbase.add(7) = f32::from_bits(summary_bits);
                }
            }
            cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            if scx.a64(B_DRAFT_BATCH_META_PTR_WORD) == 0 {
                if scx.a64(W94_DRAFT_MARGIN_TELEM_PTR_WORD) != 0 && scx.tid < 8 {
                    let out = scx.a64(W94_DRAFT_MARGIN_TELEM_PTR_WORD)
                        as *mut super::fused_draft::DraftMarginTelemetry;
                    let nt_eff = nt_u.min(8);
                    *core::ptr::addr_of_mut!((*out).margins).cast::<f32>().add(scx.tid) =
                        if scx.tid < nt_eff { 8.0f32 } else { 0.0f32 };
                    if scx.tid == 0 {
                        let w_full = (nt_eff as u32) + 1;
                        let full_mask = (1u32 << (nt_eff as u32)) - 1u32;
                        (*out).nt = nt_eff as u32;
                        (*out).conf_w = w_full;
                        (*out).rec_w = w_full;
                        (*out).pass_mask = full_mask;
                        (*out).min_margin = 8.0f32;
                        (*out).mean_margin = 8.0f32;
                        (*out).margin_min = 0.0f32;
                        (*out).top1_mass_min = 0.98f32;
                    }
                }
                if (scx.a64(SPEC_MODE_FLAGS_WORD) & SPEC_FLAG_GPU_DRAFT_VERIFY_BRIDGE) != 0 {
                    stage_draft_to_verify_warp0(scx.args, scx.dt, nt_u);
                }
            }
        }
        return;
    }

    // Served guard validation: native MXFP8 `sliced_head` (`W94_DRAFT_MXFP8_TBL[2..4]`) mandatory.
    {
        let out_tokens = cx.a64(A_M_OUT);
        let nb = cx.a64(A_L_NB) as usize;
        if out_tokens == 0 || nb == 0 || d_ctr_base == 0 || cx.dt == 0 || !is_fast_tc_head(cx) {
            super::refuse_trap();
        }
    }

    // Phase 1: CTAs `0..8` wait `D_CTR_MLP_DONE[4]` -> `dq_final_norm::run_s7c_release`;
    // CTAs `8..375` pre-warm Wave-0 MXFP8 `lm_head` weights + UE8M0 scales.
    {
        let mut p1_args = cx.args;
        let mut p1_dt = cx.dt;
        let mut p1_ctr = d_ctr_base;
        let mut p1_gen = d_gen;
        let p1_bx: u32;
        let p1_tid: u32;
        cuda_device::ptx_asm!(
            "{ .reg .u32 %%tx, %%ty; mov.u32 %4, %%ctaid.x; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %5, %%ty, 32, %%tx; }",
            inout("+l") p1_args,
            inout("+l") p1_dt,
            inout("+l") p1_ctr,
            inout("+r") p1_gen,
            out("=r") p1_bx,
            out("=r") p1_tid,
            clobber("memory"),
        );

        if p1_bx >= FUSED_CTAS as u32 {
            return;
        }

        if p1_bx < 8 {
            if p1_tid == 0 {
                let mlp_ctr = (p1_ctr + S7C_D_CTR_MLP_DONE_LAST_OFF) as *const u32;
                let mlp_tgt = p1_gen.wrapping_mul(FUSED_CTAS as u32);
                while (lm_ld_relaxed_gpu_u32(mlp_ctr).wrapping_sub(mlp_tgt) as i32) < 0 {}
            }
            cuda_device::ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
            let fn_cx = Ctx {
                bx: p1_bx as usize,
                tid: p1_tid as usize,
                dt: p1_dt,
                wt: 1,
                args: p1_args,
                aux: 0,
            };
            super::fused_st_dq_final_norm::run_s7c_release(&fn_cx, p1_ctr, p1_gen);
        } else if (p1_tid & 3) == 0 {
            let (mx_w, mx_s) = super::fused_draft::draft_mxfp8_pair(p1_args, 2);
            let nv_u = super::arg_u64(p1_args, A_L_VOCAB) as u32;
            let total_m16 = (nv_u + 15) >> 4;
            let t_start = ((p1_bx as u64 * total_m16 as u64) / FUSED_CTAS as u64) as u32;
            let t_end = (((p1_bx + 1) as u64 * total_m16 as u64) / FUSED_CTAS as u64) as u32;
            let tile = t_start + (p1_tid >> 5);
            if tile < t_end {
                let r_last = nv_u - 1;
                let rr = (p1_tid & 31) >> 2;
                let r0 = (tile * 16 + rr).min(r_last);
                let r1 = (tile * 16 + 8 + rr).min(r_last);
                let hw = mx_w as *const u8;
                let hs = mx_s as *const u8;
                let p0 = hw.add((r0 as usize) * 2560);
                let p1 = hw.add((r1 as usize) * 2560);
                cuda_device::ptx_asm!(
                    "prefetch.global.L2 [%0];\n\tprefetch.global.L2 [%1];\n\tprefetch.global.L2 [%2];\n\tprefetch.global.L2 [%3];",
                    in("l") p0,
                    in("l") p1,
                    in("l") p0.add(128),
                    in("l") p1.add(128),
                );
                cuda_device::ptx_asm!(
                    "prefetch.global.L2 [%0];\n\tprefetch.global.L2 [%1];\n\tprefetch.global.L2 [%2];\n\tprefetch.global.L2 [%3];",
                    in("l") p0.add(256),
                    in("l") p1.add(256),
                    in("l") hs.add((r0 as usize) * 80),
                    in("l") hs.add((r1 as usize) * 80),
                );
            }
        }

        if p1_tid == 0 {
            let fnorm_ctr = (p1_ctr + S7C_D_CTR_FNORM_OFF) as *const u32;
            let fnorm_tgt = p1_gen.wrapping_mul(8);
            while (lm_ld_relaxed_gpu_u32(fnorm_ctr).wrapping_sub(fnorm_tgt) as i32) < 0 {}
        }
        cuda_device::ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
    }

    // Phase 2: native MXFP8 TC LM-head sweep -> CTA partial planes in `A_L_LOGITS`.
    {
        let mut p2_args = cx.args;
        cuda_device::ptx_asm!(
            "",
            inout("+l") p2_args,
            clobber("memory"),
        );

        let mut row_base = 0u32;
        let sel_nt_u = super::arg_u64(p2_args, A_L_NT) as usize;
        let sel_vocab = super::arg_u64(p2_args, A_L_VOCAB) as i32;
        if selector_active_s7c(p2_args, sel_nt_u, sel_vocab) {
            let hp_bx: u32;
            let hp_tid: u32;
            cuda_device::ptx_asm!(
                "{ .reg .u32 %%tx, %%ty; mov.u32 %0, %%ctaid.x; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %1, %%ty, 32, %%tx; }",
                out("=r") hp_bx,
                out("=r") hp_tid,
            );
            compute_candidate_hidden_proj_s7c(p2_args, hp_bx, hp_tid, cx.sh_f32(0), sel_nt_u);
        }
        loop {
            let cy_p2: u32;
            cuda_device::ptx_asm!("mov.u32 %0, %%ctaid.y;", out("=r") cy_p2);
            row_base = row_base.wrapping_add(cy_p2);
            let nt_u32 = super::arg_u64(p2_args, A_L_NT) as u32;
            if row_base >= nt_u32 {
                break;
            }
            let cur_nt = (nt_u32 - row_base).min(8);
            let p2_bx: u32;
            let p2_tid: u32;
            cuda_device::ptx_asm!(
                "{ .reg .u32 %%tx, %%ty; mov.u32 %0, %%ctaid.x; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %1, %%ty, 32, %%tx; }",
                out("=r") p2_bx,
                out("=r") p2_tid,
            );
            let vocab = super::arg_u64(p2_args, A_L_VOCAB) as i32;
            let (mx_head_w, mx_head_s) = super::fused_draft::draft_mxfp8_pair(p2_args, 2);
            let sh_ext_s: u32 = if USE_EXT_SMEM {
                cuda_device::shared::cvta_generic_to_shared_u32(cx.sh_ext_f32(0) as *const u8)
            } else {
                0u32
            };
            head_draft_m8_mxfp8_tc_s7c::<USE_EXT_SMEM>(
                p2_args,
                mx_head_w,
                mx_head_s,
                p2_bx,
                p2_tid,
                cx.sh_f32(0),
                sh_ext_s,
                vocab,
                cur_nt,
                row_base,
            );
            row_base += 8;
            if row_base < super::arg_u64(p2_args, A_L_NT) as u32 {
                cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            }
        }
        if selector_active_s7c(p2_args, sel_nt_u, sel_vocab) {
            cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            let tk_bx: u32;
            let tk_tid: u32;
            cuda_device::ptx_asm!(
                "{ .reg .u32 %%tx, %%ty; mov.u32 %0, %%ctaid.x; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %1, %%ty, 32, %%tx; }",
                out("=r") tk_bx,
                out("=r") tk_tid,
            );
            let sh_ext_s: u32 = if USE_EXT_SMEM {
                cuda_device::shared::cvta_generic_to_shared_u32(cx.sh_ext_f32(0) as *const u8)
            } else {
                0u32
            };
            collect_top16_part_s7c::<USE_EXT_SMEM>(
                p2_args,
                tk_bx,
                tk_tid,
                sh_ext_s,
                sel_nt_u,
                sel_vocab,
            );
        }
    }

    // Phase 3: Last-CTA-wins arrival -> parallel `nt`-warp reduce -> margin telemetry -> bridge.
    {
        let mut p3_args = cx.args;
        let mut p3_dt = cx.dt;
        let p3_bx: u32;
        let p3_tid: u32;
        cuda_device::ptx_asm!(
            "{ .reg .u32 %%tx, %%ty; mov.u32 %2, %%ctaid.x; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %3, %%ty, 32, %%tx; }",
            inout("+l") p3_args,
            inout("+l") p3_dt,
            out("=r") p3_bx,
            out("=r") p3_tid,
            clobber("memory"),
        );

        let p3_cx = Ctx {
            bx: p3_bx as usize,
            tid: p3_tid as usize,
            dt: p3_dt,
            wt: 1,
            args: p3_args,
            aux: 0,
        };
        let batch_meta_p3 = super::arg_u64(p3_args, B_DRAFT_BATCH_META_PTR_WORD);
        let tree2_flag_p3 = batch_meta_p3 == 0
            && (super::arg_u64(p3_args, SPEC_MODE_FLAGS_WORD) & SPEC_FLAG_TREE2_VERIFY_BIT) != 0
            && (super::arg_u64(p3_args, A_M_NROWS) as usize) >= 7;

        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        let sh_win = p3_cx.sh_f32(S7C_LM_SH_WIN) as *mut u32;
        if p3_tid == 0 {
            let dp = *(p3_dt as *const u64).add(super::MG_D_DENSE_PART);
            let ctr_p3 = dp + S7C_D_CTR_BASE_OFF_BYTES;
            let gen_p3 = lm_ld_relaxed_gpu_u32(ctr_p3 as *const u32).wrapping_add(1);
            let arr_ctr = (ctr_p3 + S7C_D_CTR_LM_ARR_OFF) as *mut u32;
            let old = lm_atom_release_gpu_add_u32(arr_ctr);
            *sh_win = if old.wrapping_add(1) == gen_p3.wrapping_mul(FUSED_CTAS as u32) {
                1
            } else {
                0
            };
        }
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));

        if *sh_win != 0 {
            cuda_device::ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            let nt_u = super::arg_u64(p3_args, A_M_NROWS) as usize;
            if nt_u == 0 || nt_u > 16 {
                super::refuse_trap();
            }
            let tree2_on = tree2_flag_p3 && nt_u >= 7;
            let sel_on = selector_active_s7c(p3_args, nt_u, super::arg_u64(p3_args, A_L_VOCAB) as i32);
            reduce_tc_all_rows_parallel_warps(
                &p3_cx,
                p3_args,
                p3_tid,
                nt_u,
                tree2_on && !sel_on,
                sel_on,
            );
            cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            if sel_on {
                candidate_selector_score_and_select_s7c(
                    p3_args,
                    p3_tid,
                    p3_cx.sh_f32(0),
                    nt_u,
                    tree2_on,
                );
            }
            if batch_meta_p3 == 0 {
                finalize_draft_margin_telemetry_warp0(p3_args, nt_u);
                if (super::arg_u64(p3_args, SPEC_MODE_FLAGS_WORD)
                    & SPEC_FLAG_GPU_DRAFT_VERIFY_BRIDGE)
                    != 0
                {
                    stage_draft_to_verify_warp0(p3_args, p3_dt, nt_u);
                }
            } else if (super::arg_u64(p3_args, SPEC_MODE_FLAGS_WORD)
                & SPEC_FLAG_GPU_DRAFT_VERIFY_BRIDGE)
                != 0
            {
                stage_multi_spec_draft_to_verify_warp0(p3_args, nt_u);
            }
        }
    }
    cuda_device::ptx_asm!("", clobber("memory"));
}

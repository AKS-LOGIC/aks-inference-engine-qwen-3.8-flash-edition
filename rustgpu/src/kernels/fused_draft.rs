// =============================================================================
// fused_draft.rs — Stage-7D 2-barrier native-MXFP8 fused PTX entry for DFlash2.
// Contract: ../fused.rs.
//
// Launch shape: grid = (376, 1, 1), block = (32, 8, 1) = 256 threads.
//   - `fused_draft` / `draft_round_composed`: Stage-7D `2`-barrier round
//     (`1` prologue + `5` counter-chained MXFP8 backbone layers + `1` epilogue),
//     `n_bound_draft(5) == 2`, `DRAFT_BANK = 1`.
//   - `fused_draft_ctx` / `draft_ctx_round`: `11`-barrier prefill context-KV
//     commit (`5` tap_hc_mean_batch + `1` MXFP8 tap_proj + `5` BF16 kv_prep_bf16),
//     `n_bound_draft_ctx(5) == 11`, `DRAFT_BANK = 1`.
//   - Native MXFP8 drafter weights (`W94_DRAFT_MXFP8_TBL = 6073`, `u64[60]` incl. CandidateSelector)
//     for `fc`, `sliced_head`, and 5x`[q, o, gate, up, down]`; lossless BF16
//     retained strictly for `k_proj`, `v_proj`, `conv2`, and norms.
// =============================================================================

use super::fused::{Ctx, ARG_STRIDE, D_BASE, D_MAX, FUSED_CTAS, FUSED_INC, FUSED_TX, FUSED_TY, S_MAX};
use cuda_device::{kernel, launch_bounds, ptx_asm};

// ---- drafter program geometry ----------------------------------------------
/// `DFLASH2_NUM_LAYERS`: the host bakes this as `n_layers`.
pub const DRAFT_LAYERS: u32 = 5;
/// `DFLASH2_NUM_TAPS`: target-layer tap count.
pub const DRAFT_TAPS: u32 = 5;
/// `DFLASH2_TARGET_LAYERS`: tap slot `t` is the HC-mean of target layer `DRAFT_TARGET_LAYERS[t]`.
pub const DRAFT_TARGET_LAYERS: [u32; DRAFT_TAPS as usize] = [5, 15, 25, 35, 45];
/// Draft block width B (`DFLASH2_DEFAULT_BLOCK_SIZE`), hidden size, and HC stream count.
pub const DRAFT_BLOCK: usize = 8;
pub const DRAFT_HIDDEN: usize = 2560;
pub const DRAFT_HC_STREAMS: usize = 4;
/// Rows per weight column in the unified draft weight space.
pub const DRAFT_BAND_ROWS: u32 = 5;
/// Stage-7C fused DFlash2 draft round landed.
pub const STAGE7C_DRAFT_LANDED: bool = true;
/// Stage-7D chained barrier-free DFlash2 backbone (`2` grid barriers total).
pub const STAGE7D_DRAFT_2BAR_LANDED: bool = true;
/// Dedicated Stage-7D draft counter bank offset inside `8 MiB` `d_dense_part`
/// (`dt[MG_D_DENSE_PART] + 7_405_568` = `7 MiB + 64 KiB`).
pub const D_CTR_BASE_OFF_BYTES: u64 = 7_405_568;
/// Stage-7D chained inter-stage draft counter offsets off `d_ctr_base`:
///   - `D_CTR_QKV[0..5]` (`+9_472 + l*128`, `+376`/round: `qkv_prep_with_ctx_sig -> block_attn`)
///   - `D_CTR_OUT[0..5]` (`+10_112 + l*128`, `+376`/round: `out_proj_conv_add_sig -> rmsnorm_m`)
///   - `D_CTR_MLP_DONE[0..5]` (`+10_752 + l*128`, `+376`/round: `mlp_down_conv_add -> next layer / epilogue`)
///   - `D_CTR_COPY_KV_SYNC` (`+11_392`, generation-free `+376`/layer barrier for `CopyIndex`-bypassed `dq_kv_prep_bf16`)
pub const D_CTR_QKV_OFF: u64 = 9_472;
pub const D_CTR_OUT_OFF: u64 = 10_112;
pub const D_CTR_MLP_DONE_OFF: u64 = 10_752;
pub const D_CTR_COPY_KV_SYNC_OFF: u64 = 11_392;
pub const D_SUMSQ_A_OFF: u64 = 11_520; // 16 f32s for mlp_down[l-1] -> conv2_prep_a[l]
pub const D_SUMSQ_M_OFF: u64 = 11_648; // 16 f32s for out_proj[l] -> conv2_prep_m[l]
/// Dedicated `32 x u64` (`256 B`) `%globaltimer` stage-profiler accumulator inside `8 MiB`
/// `d_dense_part` (`7_424_000 .. 7_424_256`), gated by `SPEC_FLAG_STAGE_TIMER = 1 << 7`.
pub const STAGE_TIMER_OFF_BYTES: u64 = 7_424_000;
pub const STAGE_TIMER_WORDS: usize = 32;
const _: () = assert!(
    D_CTR_BASE_OFF_BYTES == 7 * 1024 * 1024 + 65_536
        && D_CTR_MLP_DONE_OFF + 5 * 128 <= D_CTR_COPY_KV_SYNC_OFF
        && D_CTR_COPY_KV_SYNC_OFF % 128 == 0
        && D_CTR_COPY_KV_SYNC_OFF + 128 <= D_SUMSQ_A_OFF
        && D_SUMSQ_A_OFF + 128 <= D_SUMSQ_M_OFF
        && D_SUMSQ_A_OFF % 128 == 0
        && D_SUMSQ_M_OFF % 128 == 0
        && D_CTR_BASE_OFF_BYTES + D_SUMSQ_M_OFF + 128 < STAGE_TIMER_OFF_BYTES
        && STAGE_TIMER_OFF_BYTES % 128 == 0
        && STAGE_TIMER_OFF_BYTES + (STAGE_TIMER_WORDS as u64) * 8 <= 8 * 1024 * 1024,
    "Stage-7D draft counter bank and Stage-7E timer bank must sit disjoint inside [7 MiB + 64 KiB .. 8 MiB)"
);

/// Inline single-layer Fusion-A check (`rmsnorm_{a,m}` -> `conv2_prep_{a,m}` without 8-CTA stall).
#[inline(always)]
pub(crate) unsafe fn dq_fused_rmsnorm_layer_ok(
    args: u64,
    dt: u64,
    sl: u32,
    is_mlp: bool,
) -> bool {
    if dt == 0 || sl >= DRAFT_LAYERS {
        return false;
    }
    let dp = *(dt as *const u64).add(super::MG_D_DENSE_PART);
    if dp == 0 {
        return false;
    }
    const RMS_B: usize = DQ_RMSNORM as usize * ARG_STRIDE; // 4288
    const CONV_B: usize = DQ_CONV2_STEP as usize * ARG_STRIDE; // 4416
    const VEC_B: usize = super::fused::D_VEC_ADD as usize * ARG_STRIDE; // 5696
    let x = super::arg_u64(args, RMS_B);
    let d_res = super::arg_u64(args, VEC_B);
    let n_toks = super::arg_u64(args, RMS_B + 56) as i32;
    let b_sz = super::arg_u64(args, CONV_B + 4) as i32;
    let eps = f32::from_bits(super::arg_u64(args, RMS_B + 49) as u32);
    let w_slot = (if is_mlp { RMS_B + 21 } else { RMS_B + 16 }) + sl as usize;
    let proj_slot = (if is_mlp { CONV_B + 32 } else { CONV_B + 16 }) + sl as usize;
    let nw = super::arg_u64(args, w_slot);
    let proj = super::arg_u64(args, proj_slot);
    x != 0
        && x == d_res
        && (x & 15) == 0
        && super::arg_u64(args, RMS_B + 48) == DRAFT_HIDDEN as u64
        && eps > 0.0
        && eps.is_finite()
        && n_toks > 0
        && n_toks <= 16
        && b_sz == n_toks
        && nw != 0
        && (nw & 7) == 0
        && proj != 0
        && (proj & 31) == 0
}

/// Barriers per drafter layer (`0` under Stage-7D).
pub const BPL_DRAFT: u32 = 0;
/// Non-per-layer intervals (`DRAFT_TAPS = 5` and `DRAFT_TAP_PROJ = 1` for `fused_draft_ctx`).
pub const DRAFT_TAP_PROJ: u32 = 1;
pub const DRAFT_PROLOGUE: u32 = 1;
pub const DRAFT_EPILOGUE: u32 = 1;
/// `done` / `grp` counter site standalone draft launches arrive on.
pub const DRAFT_BANK: usize = 1;

// ---- surviving drafter stage ids -------------------------------------------
pub const DQ_TAP_PROJ: u32 = D_BASE + 0; // 64
pub const DQ_RMSNORM: u32 = D_BASE + 3; // 67
pub const DQ_FINAL_NORM: u32 = D_BASE + 4; // 68
pub const DQ_CONV2_STEP: u32 = D_BASE + 5; // 69
pub const DQ_BLOCK_ATTN_DEV: u32 = D_BASE + 9; // 73
pub const DQ_QKV_PREP_DEV: u32 = D_BASE + 11; // 75
pub const DQ_OUT_PROJ: u32 = D_BASE + 13; // 77
pub const DQ_MLP_SWIGLU: u32 = D_BASE + 15; // 79
pub const DQ_TAP_HC_MEAN_BATCH: u32 = D_BASE + 19; // 83
pub const DQ_KV_PREP_BF16: u32 = D_BASE + 23; // 87
pub const DQ_EMBED_BATCH: u32 = super::fused_st_dq_embed_batch::SID; // 88
pub const DQ_LM_HEAD_PART: u32 = super::fused_st_dq_lm_head::D_ID_HEAD_PART; // 90
pub const DQ_LM_HEAD_REDUCE: u32 = super::fused_st_dq_lm_head::D_ID_REDUCE; // 91

const _: () = assert!(D_BASE >= S_MAX);
const _: () = assert!((DQ_LM_HEAD_REDUCE + 1) as usize <= D_MAX as usize);
const _: () = assert!(D_MAX as usize * ARG_STRIDE == 6144);
const _: () = assert!(DRAFT_TAPS as usize == DRAFT_TARGET_LAYERS.len());
const _: () = assert!(DRAFT_TARGET_LAYERS[0] == 5);
const _: () = assert!(DRAFT_TARGET_LAYERS[1] == 15);
const _: () = assert!(DRAFT_TARGET_LAYERS[2] == 25);
const _: () = assert!(DRAFT_TARGET_LAYERS[3] == 35);
const _: () = assert!(DRAFT_TARGET_LAYERS[4] == 45);
const _: () = assert!(
    DRAFT_TARGET_LAYERS[0] < DRAFT_TARGET_LAYERS[1]
        && DRAFT_TARGET_LAYERS[1] < DRAFT_TARGET_LAYERS[2]
        && DRAFT_TARGET_LAYERS[2] < DRAFT_TARGET_LAYERS[3]
        && DRAFT_TARGET_LAYERS[3] < DRAFT_TARGET_LAYERS[4]
        && DRAFT_TARGET_LAYERS[4] < 48
);
const _: () = assert!(DRAFT_BLOCK == 8);
const _: () = assert!(DRAFT_HIDDEN == 2560 && DRAFT_HC_STREAMS * DRAFT_HIDDEN == 10240);
const _: () = assert!(DQ_EMBED_BATCH == 88 && DQ_LM_HEAD_PART == 90 && DQ_LM_HEAD_REDUCE == 91);
const _: () = assert!(super::fused_st_dq_tap_hc_mean_batch::SID == DQ_TAP_HC_MEAN_BATCH);
const _: () = assert!(super::fused_st_dq_final_norm::SID == DQ_FINAL_NORM);
const _: () = assert!(super::fused_st_dq_block_attn_dev::SID == DQ_BLOCK_ATTN_DEV);
const _: () = assert!(super::fused_st_dq_tap_proj::SID == DQ_TAP_PROJ as usize);
const _: () = assert!(super::fused_st_dq_conv2_step::SID == DQ_CONV2_STEP);
const _: () = assert!(super::fused_st_dq_kv_prep_bf16::SID == DQ_KV_PREP_BF16);
const _: () = assert!(DQ_OUT_PROJ == super::fused::D_OUT_PROJ && DQ_MLP_SWIGLU == super::fused::D_MLP_SWIGLU);

/// One Stage-7D draft round as a callable device body (`DRAFT_BANK` standalone).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub unsafe fn draft_round(
    cx: &Ctx,
    n_layers: u32,
    n_bound: u64,
    done: *mut u64,
    grp: *mut u64,
    epoch: *mut u64,
    base: u64,
    k0: u64,
    bank: usize,
) -> u64 {
    draft_round_composed::<false>(cx, n_layers, 0, n_bound, done, grp, epoch, base, k0, bank)
}

/// Composed/mixed/spec-round draft leg entrypoint carrying raw kernel params `(base_nl, n_bound)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn draft_round_composed<const USE_EXT_SMEM: bool>(
    cx: &Ctx,
    n_layers: u32,
    base_nl: u32,
    n_bound: u64,
    done: *mut u64,
    grp: *mut u64,
    epoch: *mut u64,
    _base: u64,
    k0: u64,
    bank: usize,
) -> u64 {
    draft_round_s7d::<USE_EXT_SMEM>(
        cx.dt, cx.wt, cx.args, cx.aux, n_layers, base_nl, n_bound, done, grp, epoch, k0, bank,
    )
}

/// Zero-live-GPR lookup of the Stage-7D draft counter bank (`dt[MG_D_DENSE_PART] + 7_405_568`)
/// and active draft generation `d_gen = ld.relaxed.gpu(base + 0).wrapping_add(1)`.
#[inline(always)]
pub(crate) unsafe fn d_ctr_base_and_gen(dt: u64) -> (u64, u32) {
    if dt == 0 {
        return (0, 0);
    }
    let p = *(dt as *const u64).add(super::MG_D_DENSE_PART);
    if p == 0 {
        return (0, 0);
    }
    let base = p + D_CTR_BASE_OFF_BYTES;
    let cur: u32;
    ptx_asm!("ld.relaxed.gpu.global.u32 %0, [%1];", out("=r") cur, in("l") base);
    (base, cur.wrapping_add(1))
}

#[inline(always)]
unsafe fn draft_fresh_bx() -> u32 {
    let bx: u32;
    ptx_asm!("mov.u32 %0, %%ctaid.x;", out("=r") bx);
    bx
}

#[inline(always)]
unsafe fn draft_fresh_tid() -> u32 {
    let tid: u32;
    ptx_asm!(
        "{ .reg .u32 %%tx, %%ty; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %0, %%ty, 32, %%tx; }",
        out("=r") tid
    );
    tid
}

#[inline(always)]
unsafe fn draft_ro_u32(val: u32) -> u32 {
    let out: u32;
    ptx_asm!("mov.u32 %0, %1;", out("=r") out, in("r") val, clobber("memory"));
    out
}

/// Defeat `ptxas` Global CSE of `done + bank_off` across Draft Bar #1 -> 5-layer loop -> Bar #2.
#[inline(always)]
unsafe fn draft_done_bar1(done: *mut u64) -> *mut u64 {
    let out: u64;
    ptx_asm!(
        "{ .reg .u32 %%y; .reg .u64 %%y64; mov.u32 %%y, %%ctaid.y; cvt.u64.u32 %%y64, %%y; add.u64 %0, %1, %%y64; }",
        out("=l") out,
        in("l") done as u64,
        clobber("memory"),
    );
    out as *mut u64
}

#[inline(always)]
unsafe fn draft_done_bar2(done: *mut u64) -> *mut u64 {
    let out: u64;
    ptx_asm!(
        "{ .reg .u32 %%z; .reg .u64 %%z64; mov.u32 %%z, %%ctaid.z; cvt.u64.u32 %%z64, %%z; add.u64 %0, %1, %%z64; }",
        out("=l") out,
        in("l") done as u64,
        clobber("memory"),
    );
    out as *mut u64
}

/// Generation-free 376-CTA barrier on `D_CTR_COPY_KV_SYNC_OFF` (`+11_392` off `d_ctr_base`)
/// separating consecutive `dq_kv_prep_bf16::run_small_only(l)` layers on `CopyIndex`-bypassed rounds.
#[inline(always)]
unsafe fn draft_copy_kv_sync(dt: u64, args: u64) {
    ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    if draft_fresh_tid() == 0 {
        let (d_ctr_base, _) = d_ctr_base_and_gen(dt);
        let ctr = if d_ctr_base != 0 {
            (d_ctr_base + D_CTR_COPY_KV_SYNC_OFF) as *mut u32
        } else {
            (args as *mut u32).add(W94_COPY_KV_SYNC_FALLBACK * 2)
        };
        let old: u32;
        ptx_asm!(
            "atom.release.gpu.global.add.u32 %0, [%1], 1;",
            out("=r") old,
            in("l") ctr,
            clobber("memory"),
        );
        let tgt = (old / (FUSED_CTAS as u32) + 1).wrapping_mul(FUSED_CTAS as u32);
        loop {
            let cur: u32;
            ptx_asm!(
                "ld.relaxed.gpu.global.u32 %0, [%1];",
                out("=r") cur,
                in("l") ctr,
            );
            if (cur.wrapping_sub(tgt) as i32) >= 0 {
                break;
            }
        }
    }
    ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
}

/// Stage-7D 2-barrier native-MXFP8 DFlash2 draft round:
/// `1` prologue (MXFP8 `tap_proj` + `embed_direct_residual`) -> Bar #1 ->
/// `5` counter-chained backbone layers (0 grid barriers) ->
/// `1` epilogue (`final_norm` + MXFP8 `lm_head` + reduce + telemetry + bridge) -> Bar #2.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn draft_round_s7d<const USE_EXT_SMEM: bool>(
    dt: u64,
    wt: u64,
    args: u64,
    aux: u64,
    n_layers: u32,
    base_nl: u32,
    n_bound: u64,
    done: *mut u64,
    grp: *mut u64,
    epoch: *mut u64,
    k0: u64,
    bank: usize,
) -> u64 {
    let cx = Ctx {
        bx: 0,
        tid: 0,
        dt,
        wt,
        args,
        aux,
    };
    let k0_u = k0 as u32;

    macro_rules! b_s7d_pf {
        ($ord:expr, $is_last:expr, $bar2:expr, $pf:expr) => {{
            if bank == 0 {
                let d_bar = if $bar2 {
                    draft_done_bar2(done)
                } else {
                    draft_done_bar1(done)
                };
                super::stage_sync_draft_fast_ep(
                    d_bar,
                    grp,
                    epoch,
                    draft_ro_u32(n_bound as u32),
                    draft_ro_u32(base_nl),
                    k0_u,
                    0,
                    0,
                    $ord,
                );
            } else if bank == super::fused::MIXED_BANK {
                let d_bar = if $bar2 {
                    draft_done_bar2(done)
                } else {
                    draft_done_bar1(done)
                };
                super::stage_sync_draft_mixed_ep(
                    d_bar,
                    grp,
                    epoch,
                    draft_ro_u32(n_bound as u32),
                    draft_ro_u32(base_nl),
                    k0_u,
                    0,
                    0,
                    $ord,
                );
            } else if !$is_last && (bank == super::fused::SPEC_ROUND_BANK || bank == DRAFT_BANK) {
                let d_arr = if $bar2 {
                    draft_done_bar2(done)
                } else {
                    draft_done_bar1(done)
                };
                super::stage_arrive_verify(d_arr, grp, bank);
                $pf;
                ptx_asm!("", clobber("memory"));
                let d_wait = if $bar2 {
                    draft_done_bar2(done)
                } else {
                    draft_done_bar1(done)
                };
                let nb_eff = if draft_fresh_tid() == 0 {
                    let nb_raw = draft_ro_u32(n_bound as u32);
                    let nl_b = draft_ro_u32(base_nl);
                    if nb_raw != 0 {
                        nb_raw
                    } else if bank == super::fused::SPEC_ROUND_BANK {
                        super::fused::n_bound_spec_round(nl_b, DRAFT_LAYERS)
                    } else {
                        n_bound_draft(DRAFT_LAYERS)
                    }
                } else {
                    0u32
                };
                super::stage_wait_k_ep(d_wait, epoch, nb_eff, k0_u.wrapping_add($ord), bank);
            } else {
                let d_bar = if $bar2 {
                    draft_done_bar2(done)
                } else {
                    draft_done_bar1(done)
                };
                let nb_eff = if draft_fresh_tid() == 0 {
                    let nb_raw = draft_ro_u32(n_bound as u32);
                    let nl_b = draft_ro_u32(base_nl);
                    if nb_raw != 0 {
                        nb_raw
                    } else if bank == super::fused::SPEC_ROUND_BANK {
                        super::fused::n_bound_spec_round(nl_b, DRAFT_LAYERS)
                    } else {
                        n_bound_draft(DRAFT_LAYERS)
                    }
                } else {
                    0u32
                };
                super::stage_sync_draft_ep(
                    d_bar,
                    grp,
                    epoch,
                    nb_eff,
                    k0_u,
                    0,
                    0,
                    $ord,
                    bank,
                    $is_last,
                );
            }
        }};
    }

    // ---- 1: Stage-7D fused prologue (MXFP8 tap_proj w/ tap fallback + embed_direct_residual) ----
    {
        let scx = super::fused::stage_cx(&cx);
        if !scx.is_barrier_walk() {
            let (d_ctr_base, _) = d_ctr_base_and_gen(scx.dt);
            super::fused_st_dq_tap_proj::run_with_tap_fallback(&scx, d_ctr_base);
            ptx_asm!("", clobber("memory"));
            let scx2 = super::fused::stage_cx(&cx);
            if !spec_copy_bypass_active(&scx2) {
                super::fused_st_dq_embed_batch::run_direct_residual(&scx2);
            }
        }
    }
    ptx_asm!("", clobber("memory"));
    b_s7d_pf!(1, false, false, {
        let pfx = super::fused::stage_cx(&cx);
        if !pfx.is_barrier_walk() && !spec_copy_bypass_active(&pfx) {
            draft_prefetch_layer_qkv_l2(&pfx, 0);
        }
    });

    // ---- 5-layer Stage-7D barrier-free counter-chained MXFP8 backbone (0 grid barriers!) ----
    if !cx.is_barrier_walk() {
        if !spec_copy_bypass_active(&cx) {
            let mut l = 0u32;
            loop {
                let nl_end = if bank == DRAFT_BANK {
                    let nl_r = draft_ro_u32(n_layers);
                    if nl_r == 0 {
                        DRAFT_LAYERS
                    } else {
                        nl_r
                    }
                } else {
                    DRAFT_LAYERS
                };
                if l >= nl_end {
                    break;
                }
                // 1. rmsnorm_a: skip when sl > 0 and Fusion-A is active (conv2_prep_a normalizes on the fly).
                {
                    let (scx, sl) = super::fused::stage_enter(&cx, l);
                    if sl == 0 || !dq_fused_rmsnorm_layer_ok(scx.args, scx.dt, sl, false) {
                        let (d_ctr_base, d_gen) = d_ctr_base_and_gen(scx.dt);
                        let wait_ctr = if sl == 0 {
                            core::ptr::null()
                        } else {
                            (d_ctr_base + D_CTR_MLP_DONE_OFF + ((sl - 1) as u64) * 128) as *const u32
                        };
                        super::fused_st_dq_rmsnorm::run_s7c_signal_wait(
                            &scx,
                            sl,
                            wait_ctr,
                            d_gen.wrapping_mul(FUSED_CTAS as u32),
                            (d_ctr_base + 256 + (sl as u64) * 128) as *mut u32,
                        );
                    }
                }
                ptx_asm!("", clobber("memory"));
                draft_prefetch_layer_qkv_scales_l2(&cx, l);
                ptx_asm!("", clobber("memory"));
                // 2. conv2_prep_a: Fusion-A waits D_CTR_MLP_DONE[l - 1] (+376) for l > 0; fallback/l==0 waits D_CTR_RMS_A[l] (+8)
                {
                    let (scx, sl) = super::fused::stage_enter(&cx, l);
                    let (d_ctr_base, d_gen) = d_ctr_base_and_gen(scx.dt);
                    let use_fused = sl > 0 && dq_fused_rmsnorm_layer_ok(scx.args, scx.dt, sl, false);
                    let zero_next = true;
                    let wait_ctr = if use_fused {
                        (d_ctr_base + D_CTR_MLP_DONE_OFF + ((sl - 1) as u64) * 128) as *const u32
                    } else {
                        (d_ctr_base + 256 + (sl as u64) * 128) as *const u32
                    };
                    let wait_tgt = if use_fused {
                        d_gen.wrapping_mul(FUSED_CTAS as u32)
                    } else {
                        d_gen.wrapping_mul(8)
                    };
                    super::fused_st_dq_conv2_step::run_s7c_prep_ex(
                        &scx,
                        sl,
                        false,
                        wait_ctr,
                        wait_tgt,
                        (d_ctr_base + 896 + (sl as u64) * 128) as *mut u32,
                        false,
                        use_fused,
                        zero_next,
                    );
                }
                ptx_asm!("", clobber("memory"));
                // 3. qkv_prep_with_ctx_sig: waits D_CTR_CONV_A[l] (+160), signals D_CTR_QKV[l] (+376)
                {
                    let (scx, sl) = super::fused::stage_enter(&cx, l);
                    let (d_ctr_base, d_gen) = d_ctr_base_and_gen(scx.dt);
                    super::fused_st_dq_qkv_prep_dev::run_s7c_with_ctx_sig(
                        &scx,
                        sl,
                        (d_ctr_base + 896 + (sl as u64) * 128) as *const u32,
                        d_gen.wrapping_mul(160),
                        (d_ctr_base + D_CTR_QKV_OFF + (sl as u64) * 128) as *mut u32,
                    );
                }
                ptx_asm!("", clobber("memory"));
                // 4. block_attn_splitkv: waits D_CTR_QKV[l] (+376), signals D_CTR_ATTN[l] (+8)
                {
                    let (scx, sl) = super::fused::stage_enter(&cx, l);
                    let (d_ctr_base, d_gen) = d_ctr_base_and_gen(scx.dt);
                    super::fused_st_dq_block_attn_dev::run_s7c_signal_wait(
                        &scx, sl, d_ctr_base, d_gen,
                    );
                }
                ptx_asm!("", clobber("memory"));
                draft_prefetch_layer_out_scales_l2(&cx, l);
                ptx_asm!("", clobber("memory"));
                // 5. out_proj_conv_add_sig: waits D_CTR_ATTN[l] (+8), emits D_SUMSQ_M, signals D_CTR_OUT[l] (+376)
                {
                    let (scx, sl) = super::fused::stage_enter(&cx, l);
                    let (d_ctr_base, d_gen) = d_ctr_base_and_gen(scx.dt);
                    super::fused_st_dq_out_proj::run_s7c_fused_conv_add_sig(
                        &scx,
                        sl,
                        (d_ctr_base + 1536 + (sl as u64) * 128) as *const u32,
                        d_gen.wrapping_mul(8),
                        (d_ctr_base + D_CTR_OUT_OFF + (sl as u64) * 128) as *mut u32,
                    );
                }
                ptx_asm!("", clobber("memory"));
                // 6. rmsnorm_m: skip when Fusion-A is active (conv2_prep_m normalizes on the fly).
                {
                    let (scx, sl) = super::fused::stage_enter(&cx, l);
                    if !dq_fused_rmsnorm_layer_ok(scx.args, scx.dt, sl, true) {
                        let (d_ctr_base, d_gen) = d_ctr_base_and_gen(scx.dt);
                        super::fused_st_dq_rmsnorm::run_s7c_signal_wait(
                            &scx,
                            DRAFT_LAYERS + sl,
                            (d_ctr_base + D_CTR_OUT_OFF + (sl as u64) * 128) as *const u32,
                            d_gen.wrapping_mul(FUSED_CTAS as u32),
                            (d_ctr_base + 7296 + (sl as u64) * 128) as *mut u32,
                        );
                    }
                }
                ptx_asm!("", clobber("memory"));
                draft_prefetch_layer_mlp_scales_l2(&cx, l);
                ptx_asm!("", clobber("memory"));
                // 7. conv2_prep_m: Fusion-A waits D_CTR_OUT[l] (+376); fallback waits D_CTR_RMS_M[l] (+8), signals D_CTR_CONV_M[l] (+320)
                {
                    let (scx, sl) = super::fused::stage_enter(&cx, l);
                    let (d_ctr_base, d_gen) = d_ctr_base_and_gen(scx.dt);
                    let use_fused = dq_fused_rmsnorm_layer_ok(scx.args, scx.dt, sl, true);
                    let zero_next = true;
                    let wait_ctr = if use_fused {
                        (d_ctr_base + D_CTR_OUT_OFF + (sl as u64) * 128) as *const u32
                    } else {
                        (d_ctr_base + 7296 + (sl as u64) * 128) as *const u32
                    };
                    let wait_tgt = if use_fused {
                        d_gen.wrapping_mul(FUSED_CTAS as u32)
                    } else {
                        d_gen.wrapping_mul(8)
                    };
                    super::fused_st_dq_conv2_step::run_s7c_prep_ex(
                        &scx,
                        sl,
                        true,
                        wait_ctr,
                        wait_tgt,
                        (d_ctr_base + 7936 + (sl as u64) * 128) as *mut u32,
                        true,
                        use_fused,
                        zero_next,
                    );
                }
                ptx_asm!("", clobber("memory"));
                // 8. mlp_gu: waits D_CTR_CONV_M[l] (+320), signals D_CTR_MLP_GU[l] (+376)
                {
                    let (scx, sl) = super::fused::stage_enter(&cx, l);
                    super::fused_st_dq_mlp_swiglu::run_s7c_gu_release(&scx, sl);
                }
                ptx_asm!("", clobber("memory"));
                draft_prefetch_layer_down_scales_l2(&cx, l);
                ptx_asm!("", clobber("memory"));
                // 9. mlp_down_conv_add: waits D_CTR_MLP_GU[l] (+376), signals D_CTR_MLP_DONE[l] (+376)
                {
                    let (scx, sl) = super::fused::stage_enter(&cx, l);
                    let (d_ctr_base, d_gen) = d_ctr_base_and_gen(scx.dt);
                    super::fused_st_dq_mlp_swiglu::run_s7c_down_conv_add(
                        &scx, sl, d_ctr_base, d_gen,
                    );
                }
                ptx_asm!("", clobber("memory"));
                let next_l = l + 1;
                let nl_pf = if bank == DRAFT_BANK {
                    let nl_r = draft_ro_u32(n_layers);
                    if nl_r == 0 {
                        DRAFT_LAYERS
                    } else {
                        nl_r
                    }
                } else {
                    DRAFT_LAYERS
                };
                if next_l < nl_pf {
                    draft_prefetch_layer_qkv_l2(&cx, next_l);
                } else {
                    draft_prefetch_lm_head_wave0_l2(&cx);
                }
                ptx_asm!("", clobber("memory"));
                l = next_l;
            }
        } else {
            // `CopyIndex` bypass: skip 5L backbone + LM head while keeping DFlash2's 5-layer
            // sliding-window context KV rings coherent whenever accepted taps (`A_N > 0`) arrived.
            let n_ctx_commit = {
                let scx_n = super::fused::stage_cx(&cx);
                scx_n.a64(DQ_KV_PREP_BF16 as usize * ARG_STRIDE + 1) as i32
            };
            if n_ctx_commit > 0 {
                let mut l = 0u32;
                loop {
                    let nl_eff = if bank == DRAFT_BANK {
                        let nl_r = draft_ro_u32(n_layers);
                        if nl_r == 0 {
                            DRAFT_LAYERS
                        } else {
                            nl_r
                        }
                    } else {
                        DRAFT_LAYERS
                    };
                    if l >= nl_eff {
                        break;
                    }
                    {
                        let (scx, sl) = super::fused::stage_enter(&cx, l);
                        super::fused_st_dq_kv_prep_bf16::run_small_only(&scx, sl);
                    }
                    ptx_asm!("", clobber("memory"));
                    let next_l = l + 1;
                    if next_l < nl_eff {
                        let scx_s = super::fused::stage_cx(&cx);
                        draft_copy_kv_sync(scx_s.dt, scx_s.args);
                        ptx_asm!("", clobber("memory"));
                    }
                    l = next_l;
                }
            }
        }
    }
    ptx_asm!("", clobber("memory"));
    if bank == super::fused::SPEC_ROUND_BANK {
        let mut dt_t = dt;
        let mut wt_t = wt;
        let mut args_t = args;
        ptx_asm!(
            "",
            inout("+l") dt_t,
            inout("+l") wt_t,
            inout("+l") args_t,
            clobber("memory"),
        );
        super::fused::stimer_mark(dt_t, wt_t, args_t, 11);
    }

    // ---- 2: Stage-7D fused epilogue (waits D_CTR_MLP_DONE[4] -> final_norm -> MXFP8 lm_head -> bridge) ----
    {
        let scx = super::fused::stage_cx(&cx);
        if !scx.is_barrier_walk() {
            let (d_ctr_base, d_gen) = d_ctr_base_and_gen(scx.dt);
            super::fused_st_dq_lm_head::run_s7c_epilogue_fused::<USE_EXT_SMEM>(
                &scx, d_ctr_base, d_gen,
            );
        }
    }
    ptx_asm!("", clobber("memory"));
    b_s7d_pf!(2, bank == DRAFT_BANK, true, {
        if bank == super::fused::SPEC_ROUND_BANK && !cx.is_barrier_walk() {
            super::fused::prefetch_verify_hc_down(&cx, 0, super::MG_W_HCA_DOWN);
        }
    });
    if bank == super::fused::SPEC_ROUND_BANK {
        let mut dt_t = dt;
        let mut wt_t = wt;
        let mut args_t = args;
        ptx_asm!(
            "",
            inout("+l") dt_t,
            inout("+l") wt_t,
            inout("+l") args_t,
            clobber("memory"),
        );
        super::fused::stimer_mark(dt_t, wt_t, args_t, 12);
    }

    // Bump `D_S7_GEN` strictly AFTER barrier #2 (`k_rel = 2`).
    if !cx.is_barrier_walk() && draft_fresh_bx() == 0 && draft_fresh_tid() == 0 {
        let scx_g = super::fused::stage_cx(&cx);
        if !spec_copy_bypass_active(&scx_g) {
            let (d_ctr_base, _) = d_ctr_base_and_gen(scx_g.dt);
            if d_ctr_base != 0 {
                ptx_asm!(
                    "red.release.gpu.global.add.u32 [%0], 1;",
                    in("l") d_ctr_base,
                    clobber("memory"),
                );
            }
        }
    }
    ptx_asm!("", clobber("memory"));
    k0_u.wrapping_add(n_bound_draft(DRAFT_LAYERS)) as u64
}

/// Run one Stage-7D DFlash2 draft round as a single launch `(376, 1, 1) x (32, 8, 1)`.
#[kernel]
#[launch_bounds(256, 2)]
pub unsafe fn fused_draft(
    dt: u64,
    wt: u64,
    args: u64,
    aux: u64,
    n_layers: u32,
    n_bound: u32,
    done: *mut u64,
    grp: *mut u64,
    epoch: *mut u64,
) {
    let cx = Ctx {
        bx: 0,
        tid: 0,
        dt,
        wt,
        args,
        aux,
    };
    let _ = draft_round(&cx, n_layers, n_bound as u64, done, grp, epoch, 0, 0, DRAFT_BANK);
}

/// Boundaries executed by one Stage-7D `fused_draft` launch (`1` prologue + `1` epilogue = `2`).
pub const fn n_bound_draft(_n_layers: u32) -> u32 {
    DRAFT_PROLOGUE + DRAFT_EPILOGUE
}

/// Closed form of `n_bound_draft`.
pub const fn n_bound_draft_closed(n_layers: u32) -> u32 {
    DRAFT_PROLOGUE + BPL_DRAFT * n_layers + DRAFT_EPILOGUE
}

/// Launch shape: `(376, 1, 1) x (32, 8, 1)`.
pub const DRAFT_GRID: (u32, u32, u32) = (FUSED_CTAS as u32, 1, 1);
pub const DRAFT_THREADS: (u32, u32, u32) = (FUSED_TX, FUSED_TY, 1);

const _: () = assert!(n_bound_draft(DRAFT_LAYERS) == 2);
const _: () = {
    let mut n = 0u32;
    while n <= 16 {
        assert!(n_bound_draft(n) == n_bound_draft_closed(n));
        n += 1;
    }
};
const _: () = assert!(BPL_DRAFT == 0);
const _: () = assert!(DRAFT_TAP_PROJ == 1 && DRAFT_PROLOGUE == 1 && DRAFT_EPILOGUE == 1);
const _: () = assert!(DRAFT_PROLOGUE + DRAFT_EPILOGUE == 2);
const _: () = assert!(DRAFT_TAPS == DRAFT_LAYERS);
const _: () = assert!(DRAFT_BAND_ROWS == DRAFT_LAYERS);
const _: () = assert!(24 * DRAFT_BAND_ROWS == 120);
const _: () = assert!(16 + 8 * DRAFT_BAND_ROWS <= 56);

// =============================================================================
// DCTX2 — Prefill-time context-KV commit (`5` taps + `1` MXFP8 tap_proj + `5` BF16 kv_prep)
// =============================================================================

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub unsafe fn draft_ctx_round(
    cx: &Ctx,
    n_layers: u32,
    n_bound: u64,
    done: *mut u64,
    grp: *mut u64,
    epoch: *mut u64,
    diag: *mut u32,
    bank: usize,
) -> u64 {
    macro_rules! ctx_nl_nb_base {
        () => {{
            let nl_r = draft_ro_u32(n_layers);
            let nl_eff = if nl_r == 0 { DRAFT_LAYERS } else { nl_r };
            let nb_r = draft_ro_u32(n_bound as u32);
            let nb_eff = (if nb_r == 0 {
                n_bound_draft_ctx(nl_eff)
            } else {
                nb_r
            }) as u64;
            let base_cur = super::ld_relaxed_gpu_u64(epoch) * nb_eff;
            (nl_eff, nb_eff, base_cur)
        }};
    }
    macro_rules! b_ctx {
        ($k_val:expr) => {{
            let k64 = ($k_val) as u64;
            let (_, _, base_cur) = ctx_nl_nb_base!();
            let s: u64;
            ptx_asm!(
                "add.u64 %0, %1, %2;",
                out("=l") s,
                in("l") base_cur,
                in("l") k64,
                options(register_only, may_diverge),
            );
            super::stage_sync_k(done, grp, epoch, s * FUSED_INC, k64, bank, 0, false, diag);
        }};
    }
    macro_rules! b_ctx_pf {
        ($k_val:expr, $is_last:expr, $pf:block) => {{
            let k64 = ($k_val) as u64;
            let (_, nb_eff, base_cur) = ctx_nl_nb_base!();
            let last = ($is_last) && k64 == nb_eff;
            let s: u64;
            ptx_asm!(
                "add.u64 %0, %1, %2;",
                out("=l") s,
                in("l") base_cur,
                in("l") k64,
                options(register_only, may_diverge),
            );
            let tok =
                super::stage_arrive_diag(done, grp, epoch, s * FUSED_INC, k64, bank, 0, last, diag);
            if !last {
                $pf;
                ptx_asm!("", clobber("memory"));
            }
            super::stage_wait_diag(done, tok, bank, 0, diag);
        }};
    }

    let mut tap = 0u32;
    while tap < DRAFT_TAPS {
        {
            let (scx, st) = super::fused::stage_enter(cx, tap);
            if scx.a64(DQ_TAP_HC_MEAN_BATCH as usize * ARG_STRIDE + 3) == 0 {
                super::fused_st_dq_tap_hc_mean_batch::run(&scx, st);
            }
        }
        let k_cur = tap + 1;
        if tap + 1 == DRAFT_TAPS {
            b_ctx_pf!(k_cur, false, {
                draft_ctx_prefetch_tap_fc_l2(cx);
            });
        } else {
            b_ctx!(k_cur);
        }
        tap += 1;
    }

    {
        let scx = super::fused::stage_cx(cx);
        super::fused_st_dq_tap_proj::run(&scx, 0);
    }
    b_ctx_pf!(DRAFT_TAPS + 1, false, {
        let nl_r = draft_ro_u32(n_layers);
        let nl_eff = if nl_r == 0 { DRAFT_LAYERS } else { nl_r };
        if nl_eff > 0 {
            draft_ctx_prefetch_kv_layer_l2(cx, 0);
        }
    });

    let mut l = 0u32;
    loop {
        let nl_r = draft_ro_u32(n_layers);
        let nl_eff = if nl_r == 0 { DRAFT_LAYERS } else { nl_r };
        if l >= nl_eff {
            break;
        }
        {
            let (scx, sl) = super::fused::stage_enter(cx, l);
            super::fused_st_dq_kv_prep_bf16::run(&scx, sl);
        }
        let k_cur = DRAFT_TAPS + DRAFT_TAP_PROJ + l + 1;
        b_ctx_pf!(k_cur, true, {
            let nl_r2 = draft_ro_u32(n_layers);
            let nl_eff2 = if nl_r2 == 0 { DRAFT_LAYERS } else { nl_r2 };
            if l + 1 < nl_eff2 {
                draft_ctx_prefetch_kv_layer_l2(cx, l + 1);
            }
        });
        l += 1;
    }

    let nl_r = draft_ro_u32(n_layers);
    let nl_eff = if nl_r == 0 { DRAFT_LAYERS } else { nl_r };
    (DRAFT_TAPS + DRAFT_TAP_PROJ + nl_eff) as u64
}

/// Standalone prefill context-KV commit launch (`11` intervals at `DRAFT_LAYERS = 5`).
#[kernel]
#[launch_bounds(256, 2)]
pub unsafe fn fused_draft_ctx(
    dt: u64,
    wt: u64,
    args: u64,
    aux: u64,
    n_layers: u32,
    n_bound: u32,
    done: *mut u64,
    grp: *mut u64,
    epoch: *mut u64,
) {
    let cx = Ctx {
        bx: 0,
        tid: 0,
        dt,
        wt,
        args,
        aux,
    };
    let diag = aux as *mut u32;
    let _ = draft_ctx_round(
        &cx,
        n_layers,
        n_bound as u64,
        done,
        grp,
        epoch,
        diag,
        DRAFT_BANK,
    );
}

/// Boundaries executed by ONE `fused_draft_ctx` launch (`11` at `n_layers = 5`).
pub const fn n_bound_draft_ctx(n_layers: u32) -> u32 {
    DRAFT_TAPS + DRAFT_TAP_PROJ + n_layers
}

pub const DRAFT_CTX_EXPORT: &str = "fused_draft_ctx";
pub const DRAFT_CTX_GRID: (u32, u32, u32) = DRAFT_GRID;
pub const DRAFT_CTX_THREADS: (u32, u32, u32) = DRAFT_THREADS;

const _: () = assert!(n_bound_draft_ctx(DRAFT_LAYERS) == 11);
const _: () = assert!(n_bound_draft_ctx(DRAFT_LAYERS) != n_bound_draft(DRAFT_LAYERS));

// =============================================================================
// Window 94 (`[6016, 6080)`), `DeviceSpecRingCtl`, & Telemetry/Tree-2 ABI
// =============================================================================

pub const SPEC_W94_BASE: usize = 94 * ARG_STRIDE;
pub const W94_V_LIVE_ROWS_DEV: usize = SPEC_W94_BASE + 42;
pub const W94_SPEC_CTL_PTR: usize = SPEC_W94_BASE + 43;
pub const W94_SPEC_EVICT_CFG_PTR: usize = SPEC_W94_BASE + 44;
pub const W94_SPEC_HOT_BAND_PTR: usize = SPEC_W94_BASE + 48;
pub const W94_SPEC_HOT_BAND_ROWS: usize = SPEC_W94_BASE + 49;
pub const W94_SPEC_MODE_FLAGS: usize = SPEC_W94_BASE + 50;
pub const W94_SPEC_COPY_TOKS_PTR: usize = SPEC_W94_BASE + 51;
pub const W94_COPY_KV_SYNC_FALLBACK: usize = SPEC_W94_BASE + 53;

/// Device `u64[54]` table for DFlash2 native MXFP8 weights:
/// `[0..2] = (fc_w, fc_s)`, `[2..4] = (sliced_head_w, sliced_head_s)`,
/// `[4 + l*10 + 0..10] = [q_w, q_s, o_w, o_s, gate_w, gate_s, up_w, up_s, down_w, down_s]`.
pub const W94_DRAFT_MXFP8_TBL: usize = SPEC_W94_BASE + 57;
/// Optional `AKS_DRAFT_MARGIN_MIN` logit-margin threshold (`f32::to_bits()` in low 32 bits).
pub const W94_DRAFT_MARGIN_MIN: usize = SPEC_W94_BASE + 58;
/// Optional 64-byte aligned device pointer to [`DraftMarginTelemetry`].
pub const W94_DRAFT_MARGIN_TELEM_PTR: usize = SPEC_W94_BASE + 59;
/// Window-94 word `6076`: packed 8-node causal ancestor bitmask.
pub const W94_TREE2_PACKED_MASK: usize = SPEC_W94_BASE + 60;
/// Window-94 word `6077`: packed 8-node `(parent_row << 32) | pos_delta` nibbles.
pub const W94_TREE2_POS_DELTAS: usize = SPEC_W94_BASE + 61;
/// Window-94 word `6078`: device pointer to `[u32; 4]` winning-path scratch.
pub const W94_TREE2_WIN_PATH_PTR: usize = SPEC_W94_BASE + 62;

pub const SPEC_FLAG_COPY_INDEX_BYPASS: u64 = 1 << 3;
pub const SPEC_FLAG_STAGE_TIMER: u64 = 1 << 7;
pub const SPEC_FLAG_TREE2_VERIFY: u64 = 1 << 8;

/// Canonical 8-node TREE2 causal ancestor bitmask (`[r0, a1, a2, a3, b1, b2, c1, d2]`).
pub const TREE2_CANONICAL_MASK: u64 = 0x83_41_31_11_0F_07_03_01;
/// Canonical 8-node TREE2 packed `(parent_row << 32) | pos_delta` nibbles.
pub const TREE2_CANONICAL_DELTAS: u64 = 0x1040_2100_2121_3210;

pub const SPEC_RING_CAP: usize = 16;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct SpecRingSlot {
    pub _seq: u64,
    pub _accepted_drafts: u32,
    pub _correction: u32,
    pub _live_rows: u32,
    pub _pos0: u32,
    pub _ng_live_sum: u32,
    pub _pad: u32,
    pub _tokens: [u32; 8],
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct DeviceSpecRingCtl {
    pub _stop_flag: u32,
    pub _rem_budget: u32,
    pub _cslot: u32,
    pub w_min: u32,
    pub w_max: u32,
    pub _eos_tok0: u32,
    pub _eos_tok1: u32,
    pub _round_idx: u32,
    pub _pad: [u32; 8],
    pub _slots: [SpecRingSlot; SPEC_RING_CAP],
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct EvictCalibParams {
    pub a_logit: f32,
    pub b_margin: f32,
    pub rho_ema: f32,
    pub c_draft_ms: f32,
    pub c_base_verify_ms: f32,
    pub c_per_grp_ms: f32,
    pub c_ovh_per_w_ms: f32,
    pub w_min: u32,
    pub w_max: u32,
    pub bias: [f32; 7],
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct DraftMarginTelemetry {
    pub margins: [f32; 8],
    pub nt: u32,
    pub conf_w: u32,
    pub rec_w: u32,
    pub pass_mask: u32,
    pub min_margin: f32,
    pub mean_margin: f32,
    pub margin_min: f32,
    pub top1_mass_min: f32,
}

const _: () = assert!(
    SPEC_W94_BASE == 6016
        && W94_V_LIVE_ROWS_DEV == 6058
        && W94_SPEC_CTL_PTR == 6059
        && W94_SPEC_EVICT_CFG_PTR == 6060
        && W94_SPEC_HOT_BAND_PTR == 6064
        && W94_SPEC_HOT_BAND_ROWS == 6065
        && W94_SPEC_MODE_FLAGS == 6066
        && W94_SPEC_COPY_TOKS_PTR == 6067
        && W94_COPY_KV_SYNC_FALLBACK == 6069
        && W94_DRAFT_MXFP8_TBL == 6073
        && W94_DRAFT_MARGIN_MIN == 6074
        && W94_DRAFT_MARGIN_TELEM_PTR == 6075
        && W94_TREE2_PACKED_MASK == 6076
        && W94_TREE2_POS_DELTAS == 6077
        && W94_TREE2_WIN_PATH_PTR == 6078
        && W94_TREE2_WIN_PATH_PTR < 6080
        && SPEC_FLAG_TREE2_VERIFY == 256
        && (SPEC_FLAG_TREE2_VERIFY & 0xFF) == 0
        && TREE2_CANONICAL_MASK == 0x83_41_31_11_0F_07_03_01
        && TREE2_CANONICAL_DELTAS == 0x1040_2100_2121_3210
        && core::mem::size_of::<SpecRingSlot>() == 64
        && core::mem::align_of::<SpecRingSlot>() == 64
        && core::mem::size_of::<DeviceSpecRingCtl>() == 1088
        && core::mem::align_of::<DeviceSpecRingCtl>() == 64
        && core::mem::offset_of!(DeviceSpecRingCtl, w_min) == 12
        && core::mem::offset_of!(DeviceSpecRingCtl, w_max) == 16
        && core::mem::size_of::<EvictCalibParams>() == 64
        && core::mem::align_of::<EvictCalibParams>() == 64
        && core::mem::size_of::<DraftMarginTelemetry>() == 64
        && core::mem::align_of::<DraftMarginTelemetry>() == 64
);

#[inline(always)]
unsafe fn spec_copy_bypass_active(cx: &Ctx) -> bool {
    (cx.a64(W94_SPEC_MODE_FLAGS) & SPEC_FLAG_COPY_INDEX_BYPASS) != 0
        && cx.a64(W94_SPEC_COPY_TOKS_PTR) != 0
}

/// Read `(w_ptr, s_ptr)` from `W94_DRAFT_MXFP8_TBL` (`6073`) at `u64` index `slot`.
#[inline(always)]
pub(crate) unsafe fn draft_mxfp8_pair(args: u64, slot: usize) -> (u64, u64) {
    let tbl = super::arg_u64(args, W94_DRAFT_MXFP8_TBL);
    if tbl == 0 {
        return (0, 0);
    }
    let p = (tbl as *const u64).add(slot);
    let (w, s): (u64, u64);
    ptx_asm!(
        "ld.global.nc.u64 %0, [%2];\n\tld.global.nc.u64 %1, [%2+8];",
        out("=l") w,
        out("=l") s,
        in("l") p as u64,
    );
    (w, s)
}

/// Half-MMA (`8` top rows only: `a1 = 0, a3 = 0`) single `k128` (`4` groups = `128` E4M3 elems)
/// `m16n8k32` MXFP8 Tensor Core step for 376-CTA `6..7`-row drafter projections (`tap_proj`,
/// `out_proj`, `mlp_down`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn draft_mxfp8_half8_k128_step(
    mut d0: f32,
    mut d1: f32,
    w0: (u64, u64, u64, u64),
    sc4_lo: u32,
    src_lane_hi: u32,
    sh_x_g0_s: u32,
    sfb4: u32,
    tok_live: bool,
    q: u32,
) -> (f32, f32) {
    let sc4_hi = cuda_device::warp::shuffle(sc4_lo, src_lane_hi);
    let (a0_0, a0_1, a0_2, a0_3) = super::quad_transpose_4x4(
        w0.0 as u32,
        (w0.0 >> 32) as u32,
        w0.1 as u32,
        (w0.1 >> 32) as u32,
        q,
    );
    let (a2_0, a2_1, a2_2, a2_3) = super::quad_transpose_4x4(
        w0.2 as u32,
        (w0.2 >> 32) as u32,
        w0.3 as u32,
        (w0.3 >> 32) as u32,
        q,
    );
    let mut d2 = 0.0f32;
    let mut d3 = 0.0f32;
    macro_rules! grp_mma {
        ($j:literal, $a0:ident, $a2:ident) => {{
            let (b0, b1) = if tok_live {
                (
                    super::tc_lds_u32_s(sh_x_g0_s + ($j * 256)),
                    super::tc_lds_u32_s(sh_x_g0_s + ($j * 256 + 128)),
                )
            } else {
                (0u32, 0u32)
            };
            let sfa = ((sc4_lo >> ($j * 8)) & 0xFF) | (((sc4_hi >> ($j * 8)) & 0xFF) << 8);
            let sfb = (sfb4 >> ($j * 8)) & 0xFF;
            super::mma_m16n8k32_e4m3(
                &mut d0, &mut d1, &mut d2, &mut d3, $a0, 0u32, $a2, 0u32, b0, b1, sfa, sfb,
            );
        }};
    }
    grp_mma!(0, a0_0, a2_0);
    grp_mma!(1, a0_1, a2_1);
    grp_mma!(2, a0_2, a2_2);
    grp_mma!(3, a0_3, a2_3);
    let _ = (d2, d3);
    (d0, d1)
}

// =============================================================================
// Inter-Stage L2 Pre-Warm Helpers (MXFP8 Q/O/Gate/Up/Down/FC/Head + BF16 K/V/Conv2)
// =============================================================================

#[inline(always)]
unsafe fn draft_prefetch_l2(p: *const u8) {
    ptx_asm!("prefetch.global.L2 [%0];", in("l") p as u64);
}

#[inline(always)]
unsafe fn draft_prefetch_layer_qkv_l2(cx: &Ctx, l: u32) {
    let (scx, sl) = super::fused::stage_enter(cx, l);
    let tid_u = scx.tid as u32;
    let bx_u = scx.bx as u32;
    if scx.is_barrier_walk()
        || sl >= DRAFT_LAYERS
        || bx_u >= FUSED_CTAS as u32
        || (tid_u & 3) != 0
    {
        return;
    }
    let li = sl as usize;
    let warp_id = tid_u >> 5;
    let rr = (tid_u & 31) >> 2;
    let args_u = scx.args;

    if bx_u < 8 && warp_id == 0 {
        let rms_w = super::arg_u64(args_u, DQ_RMSNORM as usize * ARG_STRIDE + 16 + li);
        if rms_w != 0 {
            draft_prefetch_l2((rms_w as *const u8).add((rr as usize) * 128));
        }
    }
    if bx_u < 160 && warp_id == 0 {
        let conv_p = super::arg_u64(args_u, DQ_CONV2_STEP as usize * ARG_STRIDE + 16 + li);
        if conv_p != 0 {
            let r_conv = (bx_u as usize) * 2;
            draft_prefetch_l2((conv_p as *const u8).add(r_conv * 5120 + (rr as usize) * 128));
        }
    }

    let k_off = (((warp_id * 20) >> 3) as usize) << 7;
    if bx_u < 248 {
        let row_base = if bx_u < 8 { bx_u * 32 } else { 256 + (bx_u - 8) * 16 };
        let r0 = (row_base + rr) as usize;
        let r1 = r0 + 8;
        let (qw_mx, qs_mx) = draft_mxfp8_pair(args_u, 4 + li * 10);
        if qw_mx != 0 && qs_mx != 0 && (qw_mx & 31) == 0 && (qs_mx & 3) == 0 {
            let qp = qw_mx as *const u8;
            draft_prefetch_l2(qp.add(r0 * DRAFT_HIDDEN + k_off));
            draft_prefetch_l2(qp.add(r1 * DRAFT_HIDDEN + k_off));
            if warp_id == 0 {
                let sp = qs_mx as *const u8;
                draft_prefetch_l2(sp.add(r0 * 80));
                draft_prefetch_l2(sp.add(r1 * 80));
            }
        }
    } else if bx_u < 312 {
        let kw_bf = super::arg_u64(args_u, DQ_QKV_PREP_DEV as usize * ARG_STRIDE + 21 + li);
        if kw_bf != 0 {
            let r0 = ((bx_u - 248) * 16 + rr) as usize;
            let kp = kw_bf as *const u8;
            draft_prefetch_l2(kp.add(r0 * 5120 + k_off));
            draft_prefetch_l2(kp.add((r0 + 8) * 5120 + k_off));
        }
    } else {
        let vw_bf = super::arg_u64(args_u, DQ_QKV_PREP_DEV as usize * ARG_STRIDE + 26 + li);
        if vw_bf != 0 {
            let r0 = ((bx_u - 312) * 16 + rr) as usize;
            let vp = vw_bf as *const u8;
            draft_prefetch_l2(vp.add(r0 * 5120 + k_off));
            draft_prefetch_l2(vp.add((r0 + 8) * 5120 + k_off));
        }
    }
}

#[inline(always)]
unsafe fn draft_prefetch_layer_qkv_scales_l2(cx: &Ctx, l: u32) {
    let (scx, sl) = super::fused::stage_enter(cx, l);
    let bx_u = scx.bx as u32;
    let tid_u = scx.tid as u32;
    if scx.is_barrier_walk()
        || sl >= DRAFT_LAYERS
        || bx_u < 8
        || bx_u >= FUSED_CTAS as u32
        || (tid_u & 3) != 0
    {
        return;
    }
    let li = sl as usize;
    let warp_id = tid_u >> 5;
    let rr = (tid_u & 31) >> 2;
    let args_u = scx.args;

    if bx_u < 160 {
        if warp_id == 0 {
            let conv_p = super::arg_u64(args_u, DQ_CONV2_STEP as usize * ARG_STRIDE + 16 + li);
            if conv_p != 0 {
                let r_conv = (bx_u as usize) * 2 + 1;
                draft_prefetch_l2((conv_p as *const u8).add(r_conv * 5120 + (rr as usize) * 128));
            }
        }
    } else if bx_u < 248 {
        if warp_id == 0 {
            let (_, qs_mx) = draft_mxfp8_pair(args_u, 4 + li * 10);
            if qs_mx != 0 && (qs_mx & 3) == 0 {
                let r0 = (256 + (bx_u - 8) * 16 + rr) as usize;
                let sp = qs_mx as *const u8;
                draft_prefetch_l2(sp.add(r0 * 80));
                draft_prefetch_l2(sp.add((r0 + 8) * 80));
            }
        }
    } else if bx_u < 312 {
        let kw_bf = super::arg_u64(args_u, DQ_QKV_PREP_DEV as usize * ARG_STRIDE + 21 + li);
        if kw_bf != 0 {
            let r0 = ((bx_u - 248) * 16 + rr) as usize;
            let k_off = (((warp_id * 20) >> 3) as usize) << 7;
            let kp = kw_bf as *const u8;
            draft_prefetch_l2(kp.add(r0 * 5120 + k_off + 256));
            draft_prefetch_l2(kp.add((r0 + 8) * 5120 + k_off + 256));
        }
    } else {
        let vw_bf = super::arg_u64(args_u, DQ_QKV_PREP_DEV as usize * ARG_STRIDE + 26 + li);
        if vw_bf != 0 {
            let r0 = ((bx_u - 312) * 16 + rr) as usize;
            let k_off = (((warp_id * 20) >> 3) as usize) << 7;
            let vp = vw_bf as *const u8;
            draft_prefetch_l2(vp.add(r0 * 5120 + k_off + 256));
            draft_prefetch_l2(vp.add((r0 + 8) * 5120 + k_off + 256));
        }
    }
}

#[inline(always)]
unsafe fn draft_prefetch_layer_out_scales_l2(cx: &Ctx, l: u32) {
    let (scx, sl) = super::fused::stage_enter(cx, l);
    let bx_u = scx.bx as u32;
    let tid_u = scx.tid as u32;
    if scx.is_barrier_walk() || sl >= DRAFT_LAYERS || bx_u >= FUSED_CTAS as u32 || tid_u >= 8 {
        return;
    }
    let (_, os_mx) = draft_mxfp8_pair(scx.args, 4 + (sl as usize) * 10 + 2);
    if os_mx != 0 && (os_mx & 3) == 0 {
        let r_start = (bx_u * (DRAFT_HIDDEN as u32)) / (FUSED_CTAS as u32);
        let r_end = ((bx_u + 1) * (DRAFT_HIDDEN as u32)) / (FUSED_CTAS as u32);
        let r = r_start + tid_u;
        if r < r_end {
            draft_prefetch_l2((os_mx as *const u8).add((r as usize) * 128));
        }
    }
}

#[inline(always)]
unsafe fn draft_prefetch_layer_mlp_scales_l2(cx: &Ctx, l: u32) {
    let (scx, sl) = super::fused::stage_enter(cx, l);
    let bx_u = scx.bx as u32;
    let tid_u = scx.tid as u32;
    if scx.is_barrier_walk()
        || sl >= DRAFT_LAYERS
        || bx_u < 8
        || bx_u >= FUSED_CTAS as u32
        || tid_u >= 32
    {
        return;
    }
    let li = sl as usize;
    let args_u = scx.args;
    if bx_u < 320 && tid_u < 8 {
        let conv_p = super::arg_u64(args_u, DQ_CONV2_STEP as usize * ARG_STRIDE + 32 + li);
        if conv_p != 0 {
            draft_prefetch_l2(
                (conv_p as *const u8).add((bx_u as usize) * 5120 + (tid_u as usize) * 128),
            );
        }
    }
    let (_, gs_mx) = draft_mxfp8_pair(args_u, 4 + li * 10 + 4);
    let (_, us_mx) = draft_mxfp8_pair(args_u, 4 + li * 10 + 6);
    if gs_mx != 0 && us_mx != 0 && ((gs_mx | us_mx) & 3) == 0 {
        let t0 = (bx_u * 960) / (FUSED_CTAS as u32);
        let t1 = ((bx_u + 1) * 960) / (FUSED_CTAS as u32);
        let r = t0 * 8 + tid_u;
        if r < t1 * 8 && r < 7680 {
            draft_prefetch_l2((gs_mx as *const u8).add((r as usize) * 80));
            draft_prefetch_l2((us_mx as *const u8).add((r as usize) * 80));
        }
    }
}

#[inline(always)]
unsafe fn draft_prefetch_layer_down_scales_l2(cx: &Ctx, l: u32) {
    let (scx, sl) = super::fused::stage_enter(cx, l);
    let bx_u = scx.bx as u32;
    let tid_u = scx.tid as u32;
    if scx.is_barrier_walk() || sl >= DRAFT_LAYERS || bx_u >= FUSED_CTAS as u32 || tid_u >= 8 {
        return;
    }
    let (_, ds_mx) = draft_mxfp8_pair(scx.args, 4 + (sl as usize) * 10 + 8);
    if ds_mx != 0 && (ds_mx & 3) == 0 {
        let r_start = (bx_u * (DRAFT_HIDDEN as u32)) / (FUSED_CTAS as u32);
        let r_end = ((bx_u + 1) * (DRAFT_HIDDEN as u32)) / (FUSED_CTAS as u32);
        let r = r_start + tid_u;
        if r < r_end {
            let p = (ds_mx as *const u8).add((r as usize) * 240);
            draft_prefetch_l2(p);
            draft_prefetch_l2(p.add(128));
        }
    }
}

#[inline(always)]
unsafe fn draft_prefetch_lm_head_wave0_l2(cx: &Ctx) {
    let scx = super::fused::stage_cx(cx);
    let bx_u = scx.bx as u32;
    let tid_u = scx.tid as u32;
    if scx.is_barrier_walk() || bx_u >= FUSED_CTAS as u32 || (tid_u & 3) != 0 {
        return;
    }
    let args_u = scx.args;
    if bx_u < 8 {
        if tid_u < 32 {
            let fn_w = super::arg_u64(args_u, DQ_FINAL_NORM as usize * ARG_STRIDE + 1);
            if fn_w != 0 {
                let rr = (tid_u >> 2) as usize;
                draft_prefetch_l2((fn_w as *const u8).add(rr * 128));
            }
        }
        return;
    }
    let (_, mx_s) = draft_mxfp8_pair(args_u, 2);
    if mx_s != 0 && (mx_s & 3) == 0 {
        let nv_u = super::arg_u64(args_u, DQ_LM_HEAD_PART as usize * ARG_STRIDE + 4) as u32;
        if nv_u > 0 {
            let total_m16 = (nv_u + 15) >> 4;
            let t_start = ((bx_u as u64 * total_m16 as u64) / FUSED_CTAS as u64) as u32;
            let t_end = (((bx_u + 1) as u64 * total_m16 as u64) / FUSED_CTAS as u64) as u32;
            let tile = t_start + (tid_u >> 5);
            if tile < t_end {
                let r_last = nv_u - 1;
                let rr = (tid_u & 31) >> 2;
                let r0 = (tile * 16 + rr).min(r_last) as usize;
                let r1 = (tile * 16 + 8 + rr).min(r_last) as usize;
                let sp = mx_s as *const u8;
                draft_prefetch_l2(sp.add(r0 * 80));
                draft_prefetch_l2(sp.add(r1 * 80));
            }
        }
    }
}

#[inline(always)]
unsafe fn draft_ctx_prefetch_tap_fc_l2(cx: &Ctx) {
    let scx = super::fused::stage_cx(cx);
    let bx_u = scx.bx as u32;
    let tid_u = scx.tid as u32;
    if scx.is_barrier_walk() || bx_u >= FUSED_CTAS as u32 || (tid_u & 3) != 0 {
        return;
    }
    let args_u = scx.args;
    if (super::arg_u64(args_u, DQ_TAP_PROJ as usize * ARG_STRIDE + 4) as i32) <= 0 {
        return;
    }
    let r_start = (bx_u * (DRAFT_HIDDEN as u32)) / (FUSED_CTAS as u32);
    let r_end = ((bx_u + 1) * (DRAFT_HIDDEN as u32)) / (FUSED_CTAS as u32);
    let warp_id = tid_u >> 5;
    let rr = (tid_u & 31) >> 2;
    let r = r_start + rr;
    if r >= r_end {
        return;
    }
    let (fcw_mx, fcs_mx) = draft_mxfp8_pair(args_u, 0);
    if fcw_mx != 0 && fcs_mx != 0 && (fcw_mx & 31) == 0 && (fcs_mx & 3) == 0 {
        let k_off = (((warp_id * 20) >> 3) as usize) << 7;
        draft_prefetch_l2((fcw_mx as *const u8).add((r as usize) * 12800 + k_off));
        if warp_id == 0 {
            let sp = (fcs_mx as *const u8).add((r as usize) * 400);
            draft_prefetch_l2(sp);
            draft_prefetch_l2(sp.add(128));
            draft_prefetch_l2(sp.add(256));
        }
    }
    if bx_u == 0 && warp_id == 0 && rr < 4 {
        let nw = super::arg_u64(args_u, DQ_TAP_PROJ as usize * ARG_STRIDE + 21);
        if nw != 0 {
            draft_prefetch_l2((nw as *const u8).add((rr as usize) * 128));
        }
    }
}

#[inline(always)]
unsafe fn draft_ctx_prefetch_kv_layer_l2(cx: &Ctx, next_l: u32) {
    let (scx, sl) = super::fused::stage_enter(cx, next_l);
    let bx_u = scx.bx as u32;
    let tid_u = scx.tid as u32;
    if scx.is_barrier_walk()
        || sl >= DRAFT_LAYERS
        || bx_u >= FUSED_CTAS as u32
        || (tid_u & 3) != 0
    {
        return;
    }
    let args_u = scx.args;
    if (super::arg_u64(args_u, DQ_KV_PREP_BF16 as usize * ARG_STRIDE + 1) as i32) <= 0 {
        return;
    }
    let li = sl as usize;
    let warp_id = tid_u >> 5;
    let rr = (tid_u & 31) >> 2;
    let half = (FUSED_CTAS / 2) as u32; // 188
    let (arm_bx, w_slot) = if bx_u < half {
        (bx_u, DQ_KV_PREP_BF16 as usize * ARG_STRIDE + 5 + li)
    } else {
        (bx_u - half, DQ_KV_PREP_BF16 as usize * ARG_STRIDE + 10 + li)
    };
    let w_ptr = super::arg_u64(args_u, w_slot);
    if w_ptr != 0 {
        let base_r = 1024u32 / half;
        let rem_r = 1024u32 % half;
        let r_start = arm_bx * base_r + arm_bx.min(rem_r);
        let r_end = r_start + base_r + if arm_bx < rem_r { 1 } else { 0 };
        let r = r_start + rr;
        if r < r_end {
            draft_prefetch_l2(
                (w_ptr as *const u8).add((r as usize) * 5120 + (warp_id as usize) * 128),
            );
        }
    }
    if bx_u == 0 && warp_id == 0 && rr < 2 {
        let kn = super::arg_u64(args_u, DQ_KV_PREP_BF16 as usize * ARG_STRIDE + 15 + li);
        if kn != 0 {
            draft_prefetch_l2((kn as *const u8).add((rr as usize) * 128));
        }
    }
}

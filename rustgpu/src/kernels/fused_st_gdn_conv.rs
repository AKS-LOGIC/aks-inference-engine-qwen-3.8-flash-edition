// Stage `gdn_conv` -> `conv_hist_l2` (id S_GDN_CONV = 6, prefill id P_GDN_CONV = 44).
// Contract: ../fused.rs.
//
// Phase 3 `p3_12` 1-interval fusion of `gdn_conv + gdn_hist + gdn_l2` (-72 grid
// boundaries/pass across 36 GDN layers), layered cleanly on Phase 2 Window 92:
//   * Exact geometric identity: CHANNELS = 10,240 = 80 heads x 128 dims/head.
//     GRID = (40, 1), BLOCK = 256 -> CTA `ox in 0..40` owns two contiguous
//     128-channel heads:
//       - Half 0 (`tid < 128`):  head `2 * ox`
//       - Half 1 (`tid >= 128`): head `2 * ox + 1`
//     Therefore CTAs `ox < 16` (`32` half-CTAs) are EXACTLY the `32` Q+K heads
//     (`16 Q + 16 K`) that `gdn_l2` normalizes, while CTAs `16 <= ox < 40` (`48`
//     half-CTAs) are the `48` V heads that `gdn_l2` never touches!
//   * Absorbed `gdn_hist`: `(h0, h1, h2)` and `cur` are already in registers per
//     channel `ch`, so writing back `(h1, v2, x)` (decode) or `(h0, h1, h2)`
//     (prefill, gated by `VGDN_HIST_DEFER == 0` in `run_pre`) costs 0 extra
//     global reads and removes `S_GDN_HIST` / `P_GDN_HIST` from trunk dispatch.
//     During `fused_verify` (`VGDN_HIST_DEFER != 0`), `sess[si].hist` stays
//     untouched so `gdn_hist::run_commit_accepted` commits `[0..commit_len]`.
//   * Absorbed `gdn_l2`: CTAs `ox < 16` run the exact `64..1` FP32 tree on
//     `ss[0..128)` (`BarId<0>`) and `ss[128..256)` (`BarId<1>`) while `y` is in
//     registers, emitting 1 write to `out` (0-ULP bit-identical to `gdn_l2`).
//   * Multi-session `A_HIST = 384` (slot 0 of S_GDN_CONV): replaces `dt[17]`
//     (`sess[0].hist`) so `run` addresses per-session `sess[si].hist` (`p4_03`).
//   * Cache hint (`p3_17`): BF16 `w` loads via `ld.global.cs.b64` (`0` extra GPRs).
//     `hist` stays coherent standard `ld/st` because it is written in-launch.

use super::fused::{BarId, Ctx, FUSED_CTAS, LegalBarrierId};
use super::*;
use cuda_device::warp;

pub const GRID: (u32, u32) = (40, 1);
pub const BLOCK: usize = 256;
/// Two 128-f32 reduction scratch halves: `[0..128)` for Half 0 (`BarId<0>`),
/// `[128..256)` for Half 1 (`BarId<1>`). Matches `fused::ARENA_W_GDN_CONV`.
pub const SH_F32: usize = 256;

/// Original `channels` argument: `(2 * 16 + 48) * 128 = 10,240`.
const CHANNELS: usize = 10_240;
/// Elements per head (`l2norm_heads` reduction width).
const HEAD_DIM: usize = 128;
/// Q+K heads normalized by `gdn_l2` (16 Q + 16 K = 32 heads = CTAs `0..16`).
const QK_HEADS: usize = 32;
const QK_CTAS: usize = QK_HEADS / (BLOCK / HEAD_DIM); // 16
/// One layer's conv history is `[3][10240]` f32 (`native_engine.rs:8889`).
const HIST_STRIDE: usize = 3 * CHANNELS;

/// S_GDN_CONV (id 6) blob slot: word 0 of window `[384, 448)` holds `*mut f32`
/// `model.sess[si].hist` (`crates/engine/src/fused_args_gdn.rs`).
const A_HIST: usize = super::fused::S_GDN_CONV as usize * super::fused::ARG_STRIDE + 0;

/// H3 refuse region constants (anchored at `PART_VISIT_WORDS = 1056` so
/// `PART_OFF_REFUSE == 1184` stays pinned to `crates/engine/src/fused_args.rs`).
const ROUTER_SID: usize = super::fused::S_MOE_ROUTER as usize;
const A_DONE: usize = ROUTER_SID * super::fused::ARG_STRIDE;
const PART_BANK_LINES: usize = 2 * 16;
const PART_VISIT_WORDS: usize = 1056;
const PART_PORT_SLOTS: usize = super::fused::D_MAX as usize / 16 * 16;
const PART_OFF_REFUSE: usize = PART_BANK_LINES + PART_VISIT_WORDS + PART_PORT_SLOTS;

const _: () = assert!(A_HIST == 384, "S_GDN_CONV A_HIST moved off blob word 384");
const _: () = assert!(A_DONE == 1024, "the router window moved off blob word 1024");
const _: () = assert!(
    PART_OFF_REFUSE == 1184 && PART_PORT_SLOTS == 96,
    "H3 moved the refuse region out from under the ports that stamp it"
);
const _: () = assert!(
    BLOCK == 2 * HEAD_DIM && SH_F32 == BLOCK && SH_F32 <= super::fused::SH_F32,
    "conv_hist_l2 requires 2 x 128-lane halves inside the CTA smem arena"
);
const _: () = assert!(
    GRID.0 as usize * BLOCK == CHANNELS && QK_CTAS == 16 && QK_CTAS * 2 == QK_HEADS,
    "40 CTAs x 256 lanes must cover 10,240 channels with CTAs 0..16 owning all 32 Q+K heads"
);

use super::arg_u64 as slot_u64;

/// K07 L-WIDTH + `p3_17` `.cs` streaming hint: one aligned 8 B/lane read of
/// the 4 BF16 taps (`ld.global.cs.b64`), keeping 2.95 MB of 1-use conv weights
/// from evicting pinned hot activations out of SM120 L2.
#[inline(always)]
pub(crate) unsafe fn bf16x4_at_cs(p: *const u8, ch: usize) -> u64 {
    let w8: u64;
    let addr = p.add(ch * 8);
    cuda_device::ptx_asm!("ld.global.cs.b64 %0, [%1];", out("=l") w8, in("l") addr);
    w8
}

#[inline(always)]
pub(crate) fn bf16_tap(w8: u64, k: usize) -> f32 {
    f32::from_bits(((w8 >> (k * 16)) as u16 as u32) << 16)
}

#[inline(always)]
pub(crate) unsafe fn refuse_stamp_dec(cx: &Ctx) {
    let done = cx.a64(A_DONE) as *mut u64;
    if done.is_null() {
        if !cx.is_barrier_walk() {
            super::refuse_trap();
        }
        return;
    }
    if cx.bx == 0 && cx.tid == 0 {
        *done.add(PART_OFF_REFUSE + super::fused::S_GDN_CONV as usize) = 1;
    }
}

/// Bit-identical 128-lane L2-norm reduction (`st = 64, 32, 16, 8, 4, 2, 1`) on
/// half `HALF in {0, 1}` using `BarId<HALF>` (`count = 128`).
///
/// When `reuse_fence == true` (`run_pre` looping over `w_rows` rows), issues a
/// trailing `sync_n_id::<HALF>(128)` after every lane reads `*ss.add(0)` so the
/// next row iteration cannot overwrite `ss[0..128)` early.
#[inline(always)]
pub(crate) unsafe fn l2_norm_half_scale<const HALF: u32>(
    y: f32,
    ltid: u32,
    ss: *mut f32,
    cx: &Ctx,
    reuse_fence: bool,
) -> f32
where
    BarId<HALF>: LegalBarrierId,
{
    let ltid_sz = ltid as usize;
    *ss.add(ltid_sz) = y * y;
    cx.sync_n_id::<HALF>(HEAD_DIM as u32);
    let mut st = (HEAD_DIM / 2) as u32;
    while st > 0 {
        if ltid < st {
            *ss.add(ltid_sz) = *ss.add(ltid_sz) + *ss.add(ltid_sz + st as usize);
        }
        cx.sync_n_id::<HALF>(HEAD_DIM as u32);
        st /= 2;
    }
    let scale = 1.0f32 / (*ss.add(0) + 1e-6f32).sqrt();
    if reuse_fence {
        cx.sync_n_id::<HALF>(HEAD_DIM as u32);
    }
    scale
}

#[inline(always)]
unsafe fn gdn_conv_dec_validate(
    cx: &Ctx,
    dt_u: u64,
    wt_u: u64,
    args_u: u64,
    bx_u: u32,
    tid_u: u32,
    l_u: u32,
) -> bool {
    let hist = slot_u64(args_u, A_HIST);
    let cur = slot_u64(dt_u, super::MG_D_QKV);
    let out = slot_u64(dt_u, super::MG_D_GDN_TMP) as *mut f32;
    let w = slot_u64(
        wt_u,
        l_u as usize * super::MG_W_STRIDE + super::MG_W_GDN_CONV,
    );
    if hist == 0 || cur == 0 || out.is_null() || w == 0 {
        refuse_stamp_dec(cx);
        if !out.is_null() && bx_u == 0 && tid_u == 0 {
            *out = f32::NAN;
        }
        return false;
    }
    true
}

#[inline(always)]
unsafe fn gdn_conv_dec_body(
    cx: &Ctx,
    mut dt_u: u64,
    wt_u: u64,
    args_u: u64,
    bx_u: u32,
    mut tid_u: u32,
    l_u: u32,
) {
    let gg = l_u - (if l_u >= 3 { (l_u + 1) / 4 } else { 0 });
    let nv = GRID.0 * GRID.1;
    let mut vb = bx_u;
    while vb < nv {
        let ox = vb % GRID.0;
        let mut ch = ox * (BLOCK as u32) + tid_u;
        let mut y_out = 0.0f32;
        if ch < CHANNELS as u32 {
            let ch_u = ch as usize;
            let w = slot_u64(
                wt_u,
                l_u as usize * super::MG_W_STRIDE + super::MG_W_GDN_CONV,
            ) as *const u8;
            let w4 = bf16x4_at_cs(w, ch_u);
            let h0 = (slot_u64(args_u, A_HIST) as *mut f32).add(gg as usize * HIST_STRIDE + ch_u);
            let v0 = *h0;
            let v1 = *h0.add(CHANNELS);
            let v2 = *h0.add(2 * CHANNELS);
            let cur = slot_u64(dt_u, super::MG_D_QKV) as *const f32;
            let x = *cur.add(ch_u);
            let mut acc = 0.0f32;
            acc += bf16_tap(w4, 0) * v0;
            acc += bf16_tap(w4, 1) * v1;
            acc += bf16_tap(w4, 2) * v2;
            acc += bf16_tap(w4, 3) * x;
            y_out = acc * sigmoid(acc);

            // Absorbed `gdn_hist`: zero extra loads; channel-disjoint writeback.
            *h0 = v1;
            *h0.add(CHANNELS) = v2;
            *h0.add(2 * CHANNELS) = x;
        }

        // Fence `dt_u` + `ch` before L2 reduction so `out` cannot be hoisted
        // across `l2_norm_half_scale` or spilled during the barrier tree.
        cuda_device::ptx_asm!(
            "",
            inout("+l") dt_u,
            inout("+r") ch,
            inout("+r") tid_u,
            inout("+f") y_out,
            clobber("memory"),
        );

        // Absorbed `gdn_l2`: CTA-uniform `ox < QK_CTAS` (16 CTAs = 32 Q+K heads).
        let mut y_final = if ox < QK_CTAS as u32 {
            let scale = if tid_u < HEAD_DIM as u32 {
                l2_norm_half_scale::<0>(y_out, tid_u, cx.sh_f32(0), cx, false)
            } else {
                l2_norm_half_scale::<1>(
                    y_out,
                    tid_u - HEAD_DIM as u32,
                    cx.sh_f32(HEAD_DIM),
                    cx,
                    false,
                )
            };
            y_out * scale
        } else {
            y_out
        };

        cuda_device::ptx_asm!(
            "",
            inout("+l") dt_u,
            inout("+r") ch,
            inout("+f") y_final,
            clobber("memory"),
        );

        if ch < CHANNELS as u32 {
            let out = slot_u64(dt_u, super::MG_D_GDN_TMP) as *mut f32;
            *out.add(ch as usize) = y_final;
        }
        vb += FUSED_CTAS as u32;
    }
}

/// Decode (`M = 1`) 1-interval `conv + hist + l2`:
///   1. Computes causal conv1d + SiLU (`y = acc * sigmoid(acc)`) in exact tap order.
///   2. Writes rolled `(v1, v2, x)` back to per-session `sess[si].hist` (`A_HIST`).
///   3. In CTAs `ox < 16` (the 32 Q+K heads), normalizes `y` in registers via
///      dual-half `BarId<0>`/`BarId<1>` trees before storing `out` once.
#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    // Self-gate on GDN layers only (l % 4 != 3). Uniform across grid.
    if (l as usize + 1) % 4 == 0 {
        return;
    }
    let mut dt_u = cx.dt;
    let mut wt_u = cx.wt;
    if cx.is_barrier_walk() || dt_u == 0 || wt_u == 0 {
        return;
    }
    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut l_u = l;
    if !gdn_conv_dec_validate(cx, dt_u, wt_u, args_u, bx_u, tid_u, l_u) {
        return;
    }
    cuda_device::ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") wt_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    gdn_conv_dec_body(cx, dt_u, wt_u, args_u, bx_u, tid_u, l_u);
}

// ---- w-row prefill & verify twin (`run_pre`) --------------------------------

const PW_CUR: usize = 0; // qkv conv input, row-major [r][CHANNELS]
const PW_HIST: usize = 1; // halo pool BASE; adds gg * HIST_STRIDE
const PW_OUT: usize = 2; // conv+l2 output (b_conv / d_verify_conv), [r][CHANNELS]
const PW_L: usize = 3; // real chunk/verify row count, 1..=w_rows
const PW_OUT_BF16: usize = 4; // Wide-W PC_OUT_BF16: b.conv_bf16 [W][10240] bf16 (0 = FP32 only)
const PW_HIST_POOL: usize = 5; // Wide-W PC_HIST_POOL: sess[si].hist [36][3][10240] f32 (0 = use PW_HIST)

const PRE_W_LEGACY: u32 = 16;
const PRE_W_MAX: u32 = 2048;
/// P_GDN_STEP + 20 (`PS_WY_FLAGS`): bit 0 = `wy_enable`. Used ONLY when `b.conv_bf16` aliases `b.conv`
/// (`out_bf16 == out_f32`) so legacy FP32 `gdn_step` and WY BF16 `gdn_step` never observe mismatched dtypes.
const PS_WY_FLAGS_SLOT: usize = super::fused::P_GDN_STEP as usize * super::fused::ARG_STRIDE + 20;

// ---- Team 2 Multi-Agent Batched Decode Window 93 (`MULTISESS_BATCH_ABI_CONTRACT.md`) ----
const B_META_BASE: usize = 93 * super::fused::ARG_STRIDE; // 5952
const B_ROW_META_PTR: usize = B_META_BASE + 0; // 5952: *const BatchRowMeta ([16], 64 B/row)
const B_NUM_DECODE_ROWS: usize = B_META_BASE + 2; // 5954: M_dec in 1..=M
const B_MODE_FLAGS: usize = B_META_BASE + 10; // 5962: bit 0 = PACK_MIXED_ACTIVE, bit 3 = BATCH_MODE_MULTI_SPEC
const B_SPEC_CTRL_PTR: usize = B_META_BASE + 14; // 5966: *mut BatchSpecCtrl (256 B)
const BATCH_MODE_MULTI_SPEC: u64 = 1 << 3;
const BATCH_MAX_ROWS: u32 = 16;
const BATCH_META_STRIDE_B: u64 = 64;
const BATCH_META_OFF_GDN_HIST: u64 = 8; // BatchRowMeta.gdn_hist_ptr at byte offset 0x08
const CTRL_OFF_NGROUPS: u64 = 0x00;
const CTRL_OFF_ROW_START: u64 = 0x08;
const CTRL_OFF_ROW_LEN: u64 = 0x10;
const CTRL_MAX_GROUPS: u32 = 8;

const CONV_TAPS: usize = 4;
const HALO_ROWS: usize = CONV_TAPS - 1;
const _: () = assert!(
    HIST_STRIDE == HALO_ROWS * CHANNELS,
    "the prefill halo block and the m=1 hist block must be the same bytes"
);
const _: () = assert!(
    PW_CUR == 0
        && PW_HIST == 1
        && PW_OUT == 2
        && PW_L == 3
        && PW_OUT_BF16 == 4
        && PW_HIST_POOL == 5
        && super::fused::P_GDN_CONV == 44,
    "window 44 read-list drifted away from fused_args_gdn.rs's PC_* census"
);
const _: () = assert!(
    B_META_BASE == 5952
        && B_ROW_META_PTR == 5952
        && B_NUM_DECODE_ROWS == 5954
        && B_MODE_FLAGS == 5962
        && B_SPEC_CTRL_PTR == 5966
        && BATCH_MODE_MULTI_SPEC == 8,
    "Window 93 B_* batch decode slots drifted"
);
const _: () = assert!(
    HALO_ROWS == 3,
    "width-4 causal conv needs exactly a 3-row halo"
);

#[inline(always)]
unsafe fn st_v2_u32(p: *mut u32, a: u32, b: u32) {
    cuda_device::ptx_asm!(
        "st.global.v2.u32 [%0], {%1,%2};",
        in("l") p,
        in("r") a,
        in("r") b,
    );
}

#[inline(always)]
unsafe fn gdn_conv_pre_validate(cx: &Ctx, wt_u: u64, args_u: u64, l_u: u32) -> bool {
    let wbase = super::fused::P_GDN_CONV as usize * super::fused::ARG_STRIDE;
    let cur_raw = slot_u64(args_u, wbase + PW_CUR);
    let hist_raw = slot_u64(args_u, wbase + PW_HIST);
    let hist_pool_raw = slot_u64(args_u, wbase + PW_HIST_POOL);
    let out_raw = slot_u64(args_u, wbase + PW_OUT);
    let l_rows = slot_u64(args_u, wbase + PW_L) as u32;
    let qkv_stride = slot_u64(args_u, super::fused::VGDN_QKV_STRIDE);
    let conv_stride = slot_u64(args_u, super::fused::VGDN_CONV_STRIDE);
    let w_rows_max = if qkv_stride != 0 || conv_stride != 0 {
        super::fused::VERIFY_ROWS_MAX
    } else {
        PRE_W_MAX
    };
    let w = slot_u64(
        wt_u,
        l_u as usize * super::MG_W_STRIDE + super::MG_W_GDN_CONV,
    );
    let bad = cur_raw == 0
        || (hist_raw == 0 && hist_pool_raw == 0)
        || out_raw == 0
        || w == 0
        || l_rows == 0
        || l_rows > w_rows_max;
    if bad {
        // Reload cold-path descriptors after a memory-clobbering fence so
        // `out_raw`, `conv_stride`, and `w_rows_max` die before `if bad` and are
        // never held live / spilled across the branch into the cold trap path.
        let mut args_cold = cx.args;
        cuda_device::ptx_asm!("", inout("+l") args_cold, clobber("memory"));
        if slot_u64(args_cold, wbase + PW_OUT) != 0 {
            let qkv_s = slot_u64(args_cold, super::fused::VGDN_QKV_STRIDE);
            let conv_s = slot_u64(args_cold, super::fused::VGDN_CONV_STRIDE);
            let w_rows_cold = if qkv_s != 0 || conv_s != 0 {
                super::fused::VERIFY_ROWS_MAX
            } else {
                PRE_W_LEGACY
            };
            let gg = l_u - (if l_u >= 3 { (l_u + 1) / 4 } else { 0 });
            let out_p = ap_row::<f32>(args_cold, wbase + PW_OUT, gg, conv_s * 4);
            let nv = GRID.0 * GRID.1;
            let mut vb = cx.bx as u32;
            let tid_cold = cx.tid as u32;
            while vb < nv {
                let ch = (vb % GRID.0) * (BLOCK as u32) + tid_cold;
                if ch < CHANNELS as u32 {
                    let mut tt = 0u32;
                    while tt < w_rows_cold {
                        *out_p.add(tt as usize * CHANNELS + ch as usize) = f32::NAN;
                        tt += 1;
                    }
                }
                vb += FUSED_CTAS as u32;
            }
        }
        cuda_device::ptx_asm!("trap;");
        return false;
    }
    true
}

#[inline(always)]
unsafe fn gdn_conv_pre_load_halo(
    args_u: u64,
    gg: u32,
    ch: u32,
    active_ch: bool,
) -> (f32, f32, f32) {
    if !active_ch {
        return (0.0f32, 0.0f32, 0.0f32);
    }
    let wbase = super::fused::P_GDN_CONV as usize * super::fused::ARG_STRIDE;
    let hist = (slot_u64(args_u, wbase + PW_HIST) as *const f32)
        .add(gg as usize * HIST_STRIDE + ch as usize);
    (*hist, *hist.add(CHANNELS), *hist.add(2 * CHANNELS))
}

#[inline(always)]
unsafe fn gdn_conv_pre_store_halo(
    args_u: u64,
    gg: u32,
    ch: u32,
    active_ch: bool,
    h0: f32,
    h1: f32,
    h2: f32,
) {
    if !active_ch {
        return;
    }
    // Absorbed `gdn_hist::run_pre`: write back rolled halo in `fused_prefill`
    // (`!hist_defer`); skip in `fused_verify` (`hist_defer`) so
    // `gdn_hist::run_commit_accepted` commits only `[0..commit_len]`.
    if slot_u64(args_u, super::fused::VGDN_HIST_DEFER) == 0 {
        let wbase = super::fused::P_GDN_CONV as usize * super::fused::ARG_STRIDE;
        let hist = (slot_u64(args_u, wbase + PW_HIST) as *mut f32)
            .add(gg as usize * HIST_STRIDE + ch as usize);
        *hist = h0;
        *hist.add(CHANNELS) = h1;
        *hist.add(2 * CHANNELS) = h2;
    }
}

#[inline(always)]
unsafe fn gdn_conv_pre_step_row(
    cx: &Ctx,
    mut args_u: u64,
    mut gg: u32,
    mut ox: u32,
    mut ch: u32,
    mut tid_u: u32,
    mut tt: u32,
    live: bool,
    w4: u64,
    h0: &mut f32,
    h1: &mut f32,
    h2: &mut f32,
) {
    let wbase = super::fused::P_GDN_CONV as usize * super::fused::ARG_STRIDE;
    let active_ch = ch < CHANNELS as u32;
    let mut y_raw = 0.0f32;
    if active_ch {
        let x = if live {
            let qkv_stride = slot_u64(args_u, super::fused::VGDN_QKV_STRIDE);
            let cur = a64_row(args_u, wbase + PW_CUR, gg, qkv_stride * 4) as *const f32;
            *cur.add(tt as usize * CHANNELS + ch as usize)
        } else {
            0.0f32
        };
        let mut acc = 0.0f32;
        acc += bf16_tap(w4, 0) * *h0;
        acc += bf16_tap(w4, 1) * *h1;
        acc += bf16_tap(w4, 2) * *h2;
        acc += bf16_tap(w4, 3) * x;
        let y = acc * sigmoid(acc);
        if live {
            y_raw = y;
            *h0 = *h1;
            *h1 = *h2;
            *h2 = x;
        }
    }

    // Fence scalar descriptors before `l2_norm_half_scale` so `cur`/`qkv_stride`
    // die here and `out`/`conv_stride` are not hoisted across the barrier tree.
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") gg,
        inout("+r") ox,
        inout("+r") ch,
        inout("+r") tid_u,
        inout("+r") tt,
        inout("+f") y_raw,
        clobber("memory"),
    );

    let mut y_final = if ox < QK_CTAS as u32 {
        let scale = if tid_u < HEAD_DIM as u32 {
            l2_norm_half_scale::<0>(y_raw, tid_u, cx.sh_f32(0), cx, true)
        } else {
            l2_norm_half_scale::<1>(
                y_raw,
                tid_u - HEAD_DIM as u32,
                cx.sh_f32(HEAD_DIM),
                cx,
                true,
            )
        };
        if live { y_raw * scale } else { 0.0f32 }
    } else if live {
        y_raw
    } else {
        0.0f32
    };

    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") gg,
        inout("+r") ch,
        inout("+r") tt,
        inout("+f") y_final,
        clobber("memory"),
    );

    if ch < CHANNELS as u32 {
        let conv_stride = slot_u64(args_u, super::fused::VGDN_CONV_STRIDE);
        let out = ap_row::<f32>(args_u, wbase + PW_OUT, gg, conv_stride * 4);
        *out.add(tt as usize * CHANNELS + ch as usize) = y_final;
    }
}

#[inline(always)]
unsafe fn gdn_conv_pre_body(
    cx: &Ctx,
    mut wt_u: u64,
    mut args_u: u64,
    bx_u: u32,
    mut tid_u: u32,
    mut l_u: u32,
) {
    let wbase = super::fused::P_GDN_CONV as usize * super::fused::ARG_STRIDE;
    let mut gg = l_u - (if l_u >= 3 { (l_u + 1) / 4 } else { 0 });
    let nv = GRID.0 * GRID.1;
    let mut vb = bx_u;
    while vb < nv {
        let mut ox = vb % GRID.0;
        let mut ch = ox * (BLOCK as u32) + tid_u;
        let active_ch = ch < CHANNELS as u32;

        let mut w4 = if active_ch {
            let w = slot_u64(
                wt_u,
                l_u as usize * super::MG_W_STRIDE + super::MG_W_GDN_CONV,
            ) as *const u8;
            bf16x4_at_cs(w, ch as usize)
        } else {
            0u64
        };
        let (mut h0, mut h1, mut h2) = gdn_conv_pre_load_halo(args_u, gg, ch, active_ch);

        cuda_device::ptx_asm!(
            "",
            inout("+l") wt_u,
            inout("+l") args_u,
            inout("+r") vb,
            inout("+r") tid_u,
            inout("+r") l_u,
            inout("+r") gg,
            inout("+r") ox,
            inout("+r") ch,
            inout("+l") w4,
            inout("+f") h0,
            inout("+f") h1,
            inout("+f") h2,
            clobber("memory"),
        );

        let w_rows = if slot_u64(args_u, super::fused::VGDN_QKV_STRIDE) != 0
            || slot_u64(args_u, super::fused::VGDN_CONV_STRIDE) != 0
        {
            super::fused::VERIFY_ROWS_MAX
        } else {
            super::fused::PRE_W
        };
        let l_rows = slot_u64(args_u, wbase + PW_L) as u32;

        let mut tt = 0u32;
        while tt < w_rows {
            gdn_conv_pre_step_row(
                cx,
                args_u,
                gg,
                ox,
                ch,
                tid_u,
                tt,
                tt < l_rows,
                w4,
                &mut h0,
                &mut h1,
                &mut h2,
            );
            tt += 1;
        }

        cuda_device::ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+r") gg,
            inout("+r") ch,
            inout("+f") h0,
            inout("+f") h1,
            inout("+f") h2,
            clobber("memory"),
        );
        gdn_conv_pre_store_halo(args_u, gg, ch, ch < CHANNELS as u32, h0, h1, h2);
        vb += FUSED_CTAS as u32;
    }
}

/// Module D — Wide-`W` (`17..=1024`) 2D barrier-free parallel `gdn_conv + hist + l2`.
///
/// Grid: `(head_pair in 0..40, time_tile in 0..ceil(l_rows / 16))` across all `376` CTAs
/// (`0 B` static SMEM, `0` CTA barriers, `~44` GPRs, `0` spills):
///   * Each warp (`wid in 0..8`) owns 1 head (`h = 2*ox + (wid >> 2)`) x 4 contiguous
///     tokens (`t0 = time_tile*16 + (wid & 3)*4`), with 32 lanes x 4 contiguous channels
///     (`128` dims = 1 head, 16 B coalesced `ld/st.global.v4.f32`).
///   * Q+K heads (`h < 32`) L2-normalize via `warp::reduce_sum_f32` (`0` SMEM, `0` barriers).
///   * WAR-race-free halo writeback: ONLY `(time_tile == 0, w_in_h == 0)` ever reads the
///     incoming 3-row halo from `sess[si].hist`; after finishing its 4 tokens it writes the
///     outgoing 3-row halo (`cur[l_rows-3..l_rows]`) back to `sess[si].hist` (`0` barriers!).
///   * Aliasing-safe `b.conv_bf16` output: when `PC_OUT_BF16 == PW_OUT` (Slab B4 alias),
///     emits BF16 iff `l_rows >= 32 && (PS_WY_FLAGS & 1) != 0` and FP32 otherwise; when
///     non-aliased (`PC_OUT_BF16 != 0 && PC_OUT_BF16 != PW_OUT`), emits both.
#[inline(always)]
unsafe fn gdn_conv_pre_wide_2d(
    mut wt_u: u64,
    mut args_u: u64,
    mut bx_u: u32,
    mut tid_u: u32,
    mut l_u: u32,
) {
    let wbase = super::fused::P_GDN_CONV as usize * super::fused::ARG_STRIDE;
    let gg = l_u - (if l_u >= 3 { (l_u + 1) / 4 } else { 0 });
    let l_rows = slot_u64(args_u, wbase + PW_L) as u32;
    let n_time = (l_rows + 15) >> 4;
    let nv = GRID.0 * n_time;
    let wid = tid_u >> 5;
    let lane = tid_u & 31;
    let h_in_cta = wid >> 2; // 0 or 1
    let w_in_h = wid & 3; // 0..4 (each warp owns 4 contiguous tokens)

    let cur_base = slot_u64(args_u, wbase + PW_CUR) as *const f32;
    let out_f32_raw = slot_u64(args_u, wbase + PW_OUT);
    let out_bf16_raw = slot_u64(args_u, wbase + PW_OUT_BF16);
    let hist_pool_raw = slot_u64(args_u, wbase + PW_HIST_POOL);
    let hist_raw = if hist_pool_raw != 0 {
        hist_pool_raw
    } else {
        slot_u64(args_u, wbase + PW_HIST)
    };
    let hist_layer = (hist_raw as *mut f32).add(gg as usize * HIST_STRIDE);
    let hist_defer = slot_u64(args_u, super::fused::VGDN_HIST_DEFER) != 0;

    let wy_on = l_rows >= 32 && (slot_u64(args_u, PS_WY_FLAGS_SLOT) & 1) != 0;
    let write_bf16 = out_bf16_raw != 0 && (out_bf16_raw != out_f32_raw || wy_on);
    let write_f32 = out_bf16_raw != out_f32_raw || !write_bf16;
    let out_f32 = out_f32_raw as *mut f32;
    let out_bf16 = out_bf16_raw as *mut u16;
    let w_ptr = slot_u64(
        wt_u,
        l_u as usize * super::MG_W_STRIDE + super::MG_W_GDN_CONV,
    ) as *const u8;

    let mut vb = bx_u;
    while vb < nv {
        let ox = vb % GRID.0;
        let time_tile = vb / GRID.0;
        let h = ox * 2 + h_in_cta;
        let ch0 = (h * HEAD_DIM as u32 + lane * 4) as usize;
        let t0 = time_tile * 16 + w_in_h * 4;

        if t0 < l_rows {
            let w4_0 = bf16x4_at_cs(w_ptr, ch0);
            let w4_1 = bf16x4_at_cs(w_ptr, ch0 + 1);
            let w4_2 = bf16x4_at_cs(w_ptr, ch0 + 2);
            let w4_3 = bf16x4_at_cs(w_ptr, ch0 + 3);

            let (mut v0_0, mut v0_1, mut v0_2, mut v0_3) = if t0 == 0 {
                ld_v4_f32(hist_layer.add(ch0))
            } else {
                ld_v4_f32(cur_base.add((t0 - 3) as usize * CHANNELS + ch0))
            };
            let (mut v1_0, mut v1_1, mut v1_2, mut v1_3) = if t0 == 0 {
                ld_v4_f32(hist_layer.add(CHANNELS + ch0))
            } else {
                ld_v4_f32(cur_base.add((t0 - 2) as usize * CHANNELS + ch0))
            };
            let (mut v2_0, mut v2_1, mut v2_2, mut v2_3) = if t0 == 0 {
                ld_v4_f32(hist_layer.add(2 * CHANNELS + ch0))
            } else {
                ld_v4_f32(cur_base.add((t0 - 1) as usize * CHANNELS + ch0))
            };

            let is_qk = h < QK_HEADS as u32;
            let mut dt = 0u32;
            while dt < 4 {
                let t = t0 + dt;
                if t < l_rows {
                    let (x0, x1, x2, x3) = ld_v4_f32(cur_base.add(t as usize * CHANNELS + ch0));
                    let a0 = bf16_tap(w4_0, 0) * v0_0
                        + bf16_tap(w4_0, 1) * v1_0
                        + bf16_tap(w4_0, 2) * v2_0
                        + bf16_tap(w4_0, 3) * x0;
                    let a1 = bf16_tap(w4_1, 0) * v0_1
                        + bf16_tap(w4_1, 1) * v1_1
                        + bf16_tap(w4_1, 2) * v2_1
                        + bf16_tap(w4_1, 3) * x1;
                    let a2 = bf16_tap(w4_2, 0) * v0_2
                        + bf16_tap(w4_2, 1) * v1_2
                        + bf16_tap(w4_2, 2) * v2_2
                        + bf16_tap(w4_2, 3) * x2;
                    let a3 = bf16_tap(w4_3, 0) * v0_3
                        + bf16_tap(w4_3, 1) * v1_3
                        + bf16_tap(w4_3, 2) * v2_3
                        + bf16_tap(w4_3, 3) * x3;

                    let mut y0 = a0 * sigmoid(a0);
                    let mut y1 = a1 * sigmoid(a1);
                    let mut y2 = a2 * sigmoid(a2);
                    let mut y3 = a3 * sigmoid(a3);

                    v0_0 = v1_0;
                    v0_1 = v1_1;
                    v0_2 = v1_2;
                    v0_3 = v1_3;
                    v1_0 = v2_0;
                    v1_1 = v2_1;
                    v1_2 = v2_2;
                    v1_3 = v2_3;
                    v2_0 = x0;
                    v2_1 = x1;
                    v2_2 = x2;
                    v2_3 = x3;

                    if is_qk {
                        let sq = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3;
                        let sum_sq = warp::reduce_sum_f32(sq);
                        let scale = 1.0f32 / (sum_sq + 1e-6f32).sqrt();
                        y0 *= scale;
                        y1 *= scale;
                        y2 *= scale;
                        y3 *= scale;
                    }

                    let dst_off = t as usize * CHANNELS + ch0;
                    if write_f32 {
                        st_v4_f32(out_f32.add(dst_off), y0, y1, y2, y3);
                    }
                    if write_bf16 {
                        let p01 = cvt_rn_bf16x2(y0, y1);
                        let p23 = cvt_rn_bf16x2(y2, y3);
                        st_v2_u32(out_bf16.add(dst_off) as *mut u32, p01, p23);
                    }
                }
                dt += 1;
            }

            // WAR-race-free halo commit: ONLY `t0 == 0` (`time_tile == 0 && w_in_h == 0`)
            // read `hist_layer` for this head, so writing back after its 4-token loop is
            // 100% disjoint from every other warp and CTA on the GPU (`0` barriers).
            if t0 == 0 && !hist_defer {
                if l_rows >= 3 {
                    let b0 = (l_rows - 3) as usize * CHANNELS + ch0;
                    let (r0_0, r0_1, r0_2, r0_3) = ld_v4_f32(cur_base.add(b0));
                    let (r1_0, r1_1, r1_2, r1_3) = ld_v4_f32(cur_base.add(b0 + CHANNELS));
                    let (r2_0, r2_1, r2_2, r2_3) = ld_v4_f32(cur_base.add(b0 + 2 * CHANNELS));
                    st_v4_f32(hist_layer.add(ch0), r0_0, r0_1, r0_2, r0_3);
                    st_v4_f32(hist_layer.add(CHANNELS + ch0), r1_0, r1_1, r1_2, r1_3);
                    st_v4_f32(hist_layer.add(2 * CHANNELS + ch0), r2_0, r2_1, r2_2, r2_3);
                } else {
                    st_v4_f32(hist_layer.add(ch0), v0_0, v0_1, v0_2, v0_3);
                    st_v4_f32(hist_layer.add(CHANNELS + ch0), v1_0, v1_1, v1_2, v1_3);
                    st_v4_f32(hist_layer.add(2 * CHANNELS + ch0), v2_0, v2_1, v2_2, v2_3);
                }
            }
        }
        vb += FUSED_CTAS as u32;
    }
    cuda_device::ptx_asm!(
        "",
        inout("+l") wt_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        clobber("memory"),
    );
}

/// `PRE_W_MAX` (`1..=1024`) prefill & Phase 2 Window `92` (`VERIFY_ROWS_MAX = 8`) verify twin:
///   * For `VERIFY_ROWS_MAX = 8` (`VGDN_*_STRIDE != 0`) and `l_rows <= 16` (`AKS_CHUNK=16` parity),
///     runs the exact verbatim `gdn_conv_pre_body` (`0`-ULP parity).
///   * For Wide-`W` (`l_rows > 16`, non-verify), dispatches Module D `gdn_conv_pre_wide_2d`
///     (`40` head-pairs x `ceil(W/16)` time tiles, `0 B` SMEM, `0` CTA barriers, WAR-free halo).
#[inline(always)]
pub unsafe fn run_pre(cx: &Ctx, l: u32) {
    if (l as usize + 1) % 4 == 0 {
        return;
    }
    let dt_u = cx.dt;
    let mut wt_u = cx.wt;
    if cx.is_barrier_walk() || dt_u == 0 || wt_u == 0 {
        return;
    }
    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut l_u = l;
    if !gdn_conv_pre_validate(cx, wt_u, args_u, l_u) {
        return;
    }
    cuda_device::ptx_asm!(
        "",
        inout("+l") wt_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    let wbase = super::fused::P_GDN_CONV as usize * super::fused::ARG_STRIDE;
    let is_verify = slot_u64(args_u, super::fused::VGDN_QKV_STRIDE) != 0
        || slot_u64(args_u, super::fused::VGDN_CONV_STRIDE) != 0;
    let l_rows = slot_u64(args_u, wbase + PW_L) as u32;
    if !is_verify && l_rows > PRE_W_LEGACY {
        gdn_conv_pre_wide_2d(wt_u, args_u, bx_u, tid_u, l_u);
    } else {
        gdn_conv_pre_body(cx, wt_u, args_u, bx_u, tid_u, l_u);
    }
}

/// Non-contracting `mul.rn.f32` square so `l2_norm_warp_exact_scale` cannot FMA-contract
/// `y * y` across `shfl.sync.bfly.b32` (preserving `0`-ULP parity with `l2_norm_half_scale`).
#[inline(always)]
unsafe fn sq_nc_f32(y: f32) -> f32 {
    let out: f32;
    cuda_device::ptx_asm!("mul.rn.f32 %0, %1, %1;", out("=f") out, in("f") y);
    out
}

/// Zero-SMEM, zero-CTA-barrier warp-shuffle L2-norm scale for 1 head (`32` lanes x `4`
/// contiguous channels = `128` dims) with exact `0`-ULP `st = 64, 32, 16, 8, 4, 2, 1`
/// halving-tree parenthesization matching [`l2_norm_half_scale`].
#[inline(always)]
unsafe fn l2_norm_warp_exact_scale(y0: f32, y1: f32, y2: f32, y3: f32) -> f32 {
    let mut s0 = sq_nc_f32(y0);
    let mut s1 = sq_nc_f32(y1);
    let mut s2 = sq_nc_f32(y2);
    let mut s3 = sq_nc_f32(y3);
    macro_rules! xor4 {
        ($mask:expr) => {{
            s0 += warp::shuffle_xor_f32(s0, $mask);
            s1 += warp::shuffle_xor_f32(s1, $mask);
            s2 += warp::shuffle_xor_f32(s2, $mask);
            s3 += warp::shuffle_xor_f32(s3, $mask);
        }};
    }
    xor4!(16);
    xor4!(8);
    xor4!(4);
    xor4!(2);
    xor4!(1);
    let sum_sq = (s0 + s2) + (s1 + s3);
    1.0f32 / (sum_sq + 1e-6f32).sqrt()
}

/// Wave 4 Multi-Agent Batched Decode (`M = 1..=16`), Optional Packed Mixed, & Multi-Spec
/// (`fused_batch_decode`) — `16 B` vectorized (`ld_v4_f32`/`st_v4_f32`, `8` warps = `8` heads/CTA
/// -> `10` CTAs/group, `0 B` SMEM, `0` CTA barriers, `0`-ULP exact `l2_norm_warp_exact_scale`):
///   * `BATCH_MODE_MULTI_SPEC`: `10 * n_groups` CTAs; each warp owns 1 head over `[rs..rs+rl)`
///     sequentially in registers starting from `meta[rs].gdn_hist_ptr` WITHOUT mutating it.
///   * Independent decode rows `0..m_dec`: `10 * m_dec` CTAs (`<= 160 <= 376` -> 1 single wave!).
///   * Optional packed mixed prefill tail `[m_dec..m_u)`: `10` CTAs sharing `meta[m_dec].gdn_hist_ptr`.
#[inline(always)]
pub unsafe fn run_batched(cx: &Ctx, l: u32, m_rows: u32) {
    if (l as usize + 1) % 4 == 0 {
        return;
    }
    if cx.is_barrier_walk() || m_rows == 0 || cx.wt == 0 {
        return;
    }
    const BATCH_HEADS_PER_CTA: u32 = (BLOCK / 32) as u32; // 8
    const BATCH_CTAS_PER_PASS: u32 = (CHANNELS / (BLOCK * 4)) as u32; // 10
    const _: () = assert!(
        BATCH_HEADS_PER_CTA == 8
            && BATCH_CTAS_PER_PASS == 10
            && BATCH_CTAS_PER_PASS * BATCH_HEADS_PER_CTA * (HEAD_DIM as u32) == CHANNELS as u32
            && CHANNELS % 4 == 0
            && HIST_STRIDE % 4 == 0,
        "batched 16B vectorized gdn_conv geometry drifted"
    );

    let wbase = super::fused::P_GDN_CONV as usize * super::fused::ARG_STRIDE;
    let meta_base = slot_u64(cx.args, B_ROW_META_PTR);
    let cur_raw = slot_u64(cx.args, wbase + PW_CUR);
    let out_raw = slot_u64(cx.args, wbase + PW_OUT);
    let w_raw = slot_u64(
        cx.wt,
        l as usize * super::MG_W_STRIDE + super::MG_W_GDN_CONV,
    );
    if meta_base == 0 || cur_raw == 0 || out_raw == 0 || w_raw == 0 || m_rows > BATCH_MAX_ROWS {
        cuda_device::ptx_asm!("trap;");
        return;
    }

    let mut wt_u = cx.wt;
    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut l_u = l;
    let mut m_u = m_rows;
    cuda_device::ptx_asm!(
        "",
        inout("+l") wt_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") m_u,
        clobber("memory"),
    );

    let gg = l_u - (if l_u >= 3 { (l_u + 1) / 4 } else { 0 });
    let wid = tid_u >> 5;
    let lane = tid_u & 31;
    let w_ptr = slot_u64(
        wt_u,
        l_u as usize * super::MG_W_STRIDE + super::MG_W_GDN_CONV,
    ) as *const u8;
    let out_base = slot_u64(args_u, wbase + PW_OUT) as *mut f32;
    let mode_flags = slot_u64(args_u, B_MODE_FLAGS);

    if (mode_flags & BATCH_MODE_MULTI_SPEC) != 0 {
        let ctrl_ptr = slot_u64(args_u, B_SPEC_CTRL_PTR);
        let v_qkv_base = slot_u64(args_u, super::fused::VGDN_QKV_BASE);
        let v_qkv_stride = slot_u64(args_u, super::fused::VGDN_QKV_STRIDE);
        if ctrl_ptr == 0 || v_qkv_base == 0 || v_qkv_stride == 0 || (v_qkv_stride & 3) != 0 {
            cuda_device::ptx_asm!("trap;");
            return;
        }
        let n_groups = *((ctrl_ptr + CTRL_OFF_NGROUPS) as *const u32);
        if n_groups == 0 || n_groups > CTRL_MAX_GROUPS {
            cuda_device::ptx_asm!("trap;");
            return;
        }
        let vqkv_layer =
            (v_qkv_base as *const f32).add(gg as usize * (v_qkv_stride as usize));
        let meta_p = slot_u64(args_u, B_ROW_META_PTR);
        let nv_spec = n_groups * BATCH_CTAS_PER_PASS;
        let mut vb = bx_u;
        while vb < nv_spec {
            let g = vb / BATCH_CTAS_PER_PASS;
            let ox = vb - g * BATCH_CTAS_PER_PASS;
            let h = ox * BATCH_HEADS_PER_CTA + wid;
            let ch0 = (h * HEAD_DIM as u32 + lane * 4) as usize;
            let is_qk = h < QK_HEADS as u32;
            let rs = *((ctrl_ptr + CTRL_OFF_ROW_START + (g as u64)) as *const u8) as u32;
            let rl = *((ctrl_ptr + CTRL_OFF_ROW_LEN + (g as u64)) as *const u8) as u32;
            if rl == 0 || rs + rl > m_u {
                cuda_device::ptx_asm!("trap;");
                return;
            }
            let w4_0 = bf16x4_at_cs(w_ptr, ch0);
            let w4_1 = bf16x4_at_cs(w_ptr, ch0 + 1);
            let w4_2 = bf16x4_at_cs(w_ptr, ch0 + 2);
            let w4_3 = bf16x4_at_cs(w_ptr, ch0 + 3);
            let hist_base =
                *((meta_p + (rs as u64) * BATCH_META_STRIDE_B + BATCH_META_OFF_GDN_HIST)
                    as *const u64) as *const f32;
            let hp = hist_base.add(gg as usize * HIST_STRIDE + ch0);
            let (mut h0_0, mut h0_1, mut h0_2, mut h0_3) = ld_v4_f32(hp);
            let (mut h1_0, mut h1_1, mut h1_2, mut h1_3) = ld_v4_f32(hp.add(CHANNELS));
            let (mut h2_0, mut h2_1, mut h2_2, mut h2_3) = ld_v4_f32(hp.add(2 * CHANNELS));

            let mut tt = rs;
            let row_end = rs + rl;
            while tt < row_end {
                let off = tt as usize * CHANNELS + ch0;
                let (x0, x1, x2, x3) = ld_v4_f32(vqkv_layer.add(off));
                let a0 = bf16_tap(w4_0, 0) * h0_0
                    + bf16_tap(w4_0, 1) * h1_0
                    + bf16_tap(w4_0, 2) * h2_0
                    + bf16_tap(w4_0, 3) * x0;
                let a1 = bf16_tap(w4_1, 0) * h0_1
                    + bf16_tap(w4_1, 1) * h1_1
                    + bf16_tap(w4_1, 2) * h2_1
                    + bf16_tap(w4_1, 3) * x1;
                let a2 = bf16_tap(w4_2, 0) * h0_2
                    + bf16_tap(w4_2, 1) * h1_2
                    + bf16_tap(w4_2, 2) * h2_2
                    + bf16_tap(w4_2, 3) * x2;
                let a3 = bf16_tap(w4_3, 0) * h0_3
                    + bf16_tap(w4_3, 1) * h1_3
                    + bf16_tap(w4_3, 2) * h2_3
                    + bf16_tap(w4_3, 3) * x3;
                let mut y0 = a0 * sigmoid(a0);
                let mut y1 = a1 * sigmoid(a1);
                let mut y2 = a2 * sigmoid(a2);
                let mut y3 = a3 * sigmoid(a3);

                h0_0 = h1_0;
                h0_1 = h1_1;
                h0_2 = h1_2;
                h0_3 = h1_3;
                h1_0 = h2_0;
                h1_1 = h2_1;
                h1_2 = h2_2;
                h1_3 = h2_3;
                h2_0 = x0;
                h2_1 = x1;
                h2_2 = x2;
                h2_3 = x3;

                if is_qk {
                    let scale = l2_norm_warp_exact_scale(y0, y1, y2, y3);
                    y0 *= scale;
                    y1 *= scale;
                    y2 *= scale;
                    y3 *= scale;
                }
                st_v4_f32(out_base.add(off), y0, y1, y2, y3);
                tt += 1;
            }
            vb += FUSED_CTAS as u32;
        }
        return;
    }

    let pack_flag = (mode_flags & 1) != 0;
    let m_dec_raw = slot_u64(args_u, B_NUM_DECODE_ROWS) as u32;
    let m_dec = if m_dec_raw > m_u {
        m_u
    } else if m_dec_raw == 0 && !pack_flag {
        m_u
    } else {
        m_dec_raw
    };
    let pack_mixed = pack_flag && m_dec < m_u;
    let cur_base = slot_u64(args_u, wbase + PW_CUR) as *const f32;
    let meta_p = slot_u64(args_u, B_ROW_META_PTR);

    // 1. Parallel independent decode rows `r in 0..m_dec` (`nv = m_dec * 10 <= 160` -> 1 wave!).
    let nv = m_dec * BATCH_CTAS_PER_PASS;
    let mut vb = bx_u;
    while vb < nv {
        let row = vb / BATCH_CTAS_PER_PASS;
        let ox = vb - row * BATCH_CTAS_PER_PASS;
        let h = ox * BATCH_HEADS_PER_CTA + wid;
        let ch0 = (h * HEAD_DIM as u32 + lane * 4) as usize;
        let off = row as usize * CHANNELS + ch0;
        let w4_0 = bf16x4_at_cs(w_ptr, ch0);
        let w4_1 = bf16x4_at_cs(w_ptr, ch0 + 1);
        let w4_2 = bf16x4_at_cs(w_ptr, ch0 + 2);
        let w4_3 = bf16x4_at_cs(w_ptr, ch0 + 3);
        let hist_base = *((meta_p
            + (row as u64) * BATCH_META_STRIDE_B
            + BATCH_META_OFF_GDN_HIST) as *const u64) as *mut f32;
        let hp = hist_base.add(gg as usize * HIST_STRIDE + ch0);
        let (v0_0, v0_1, v0_2, v0_3) = ld_v4_f32(hp);
        let (v1_0, v1_1, v1_2, v1_3) = ld_v4_f32(hp.add(CHANNELS));
        let (v2_0, v2_1, v2_2, v2_3) = ld_v4_f32(hp.add(2 * CHANNELS));
        let (x0, x1, x2, x3) = ld_v4_f32(cur_base.add(off));

        let a0 = bf16_tap(w4_0, 0) * v0_0
            + bf16_tap(w4_0, 1) * v1_0
            + bf16_tap(w4_0, 2) * v2_0
            + bf16_tap(w4_0, 3) * x0;
        let a1 = bf16_tap(w4_1, 0) * v0_1
            + bf16_tap(w4_1, 1) * v1_1
            + bf16_tap(w4_1, 2) * v2_1
            + bf16_tap(w4_1, 3) * x1;
        let a2 = bf16_tap(w4_2, 0) * v0_2
            + bf16_tap(w4_2, 1) * v1_2
            + bf16_tap(w4_2, 2) * v2_2
            + bf16_tap(w4_2, 3) * x2;
        let a3 = bf16_tap(w4_3, 0) * v0_3
            + bf16_tap(w4_3, 1) * v1_3
            + bf16_tap(w4_3, 2) * v2_3
            + bf16_tap(w4_3, 3) * x3;
        let mut y0 = a0 * sigmoid(a0);
        let mut y1 = a1 * sigmoid(a1);
        let mut y2 = a2 * sigmoid(a2);
        let mut y3 = a3 * sigmoid(a3);

        st_v4_f32(hp, v1_0, v1_1, v1_2, v1_3);
        st_v4_f32(hp.add(CHANNELS), v2_0, v2_1, v2_2, v2_3);
        st_v4_f32(hp.add(2 * CHANNELS), x0, x1, x2, x3);

        if h < QK_HEADS as u32 {
            let scale = l2_norm_warp_exact_scale(y0, y1, y2, y3);
            y0 *= scale;
            y1 *= scale;
            y2 *= scale;
            y3 *= scale;
        }
        st_v4_f32(out_base.add(off), y0, y1, y2, y3);
        vb += FUSED_CTAS as u32;
    }

    // 2. Optional packed mixed prefill tail `[m_dec..m_u)` sharing `meta[m_dec].gdn_hist_ptr`.
    if pack_mixed {
        let mut vb_p = bx_u;
        while vb_p < BATCH_CTAS_PER_PASS {
            let h = vb_p * BATCH_HEADS_PER_CTA + wid;
            let ch0 = (h * HEAD_DIM as u32 + lane * 4) as usize;
            let is_qk = h < QK_HEADS as u32;
            let w4_0 = bf16x4_at_cs(w_ptr, ch0);
            let w4_1 = bf16x4_at_cs(w_ptr, ch0 + 1);
            let w4_2 = bf16x4_at_cs(w_ptr, ch0 + 2);
            let w4_3 = bf16x4_at_cs(w_ptr, ch0 + 3);
            let hist_base =
                *((meta_p + (m_dec as u64) * BATCH_META_STRIDE_B + BATCH_META_OFF_GDN_HIST)
                    as *const u64) as *mut f32;
            let hp = hist_base.add(gg as usize * HIST_STRIDE + ch0);
            let (mut h0_0, mut h0_1, mut h0_2, mut h0_3) = ld_v4_f32(hp);
            let (mut h1_0, mut h1_1, mut h1_2, mut h1_3) = ld_v4_f32(hp.add(CHANNELS));
            let (mut h2_0, mut h2_1, mut h2_2, mut h2_3) = ld_v4_f32(hp.add(2 * CHANNELS));

            let mut tt = m_dec;
            while tt < m_u {
                let off = tt as usize * CHANNELS + ch0;
                let (x0, x1, x2, x3) = ld_v4_f32(cur_base.add(off));
                let a0 = bf16_tap(w4_0, 0) * h0_0
                    + bf16_tap(w4_0, 1) * h1_0
                    + bf16_tap(w4_0, 2) * h2_0
                    + bf16_tap(w4_0, 3) * x0;
                let a1 = bf16_tap(w4_1, 0) * h0_1
                    + bf16_tap(w4_1, 1) * h1_1
                    + bf16_tap(w4_1, 2) * h2_1
                    + bf16_tap(w4_1, 3) * x1;
                let a2 = bf16_tap(w4_2, 0) * h0_2
                    + bf16_tap(w4_2, 1) * h1_2
                    + bf16_tap(w4_2, 2) * h2_2
                    + bf16_tap(w4_2, 3) * x2;
                let a3 = bf16_tap(w4_3, 0) * h0_3
                    + bf16_tap(w4_3, 1) * h1_3
                    + bf16_tap(w4_3, 2) * h2_3
                    + bf16_tap(w4_3, 3) * x3;
                let mut y0 = a0 * sigmoid(a0);
                let mut y1 = a1 * sigmoid(a1);
                let mut y2 = a2 * sigmoid(a2);
                let mut y3 = a3 * sigmoid(a3);

                h0_0 = h1_0;
                h0_1 = h1_1;
                h0_2 = h1_2;
                h0_3 = h1_3;
                h1_0 = h2_0;
                h1_1 = h2_1;
                h1_2 = h2_2;
                h1_3 = h2_3;
                h2_0 = x0;
                h2_1 = x1;
                h2_2 = x2;
                h2_3 = x3;

                if is_qk {
                    let scale = l2_norm_warp_exact_scale(y0, y1, y2, y3);
                    y0 *= scale;
                    y1 *= scale;
                    y2 *= scale;
                    y3 *= scale;
                }
                st_v4_f32(out_base.add(off), y0, y1, y2, y3);
                tt += 1;
            }
            st_v4_f32(hp, h0_0, h0_1, h0_2, h0_3);
            st_v4_f32(hp.add(CHANNELS), h1_0, h1_1, h1_2, h1_3);
            st_v4_f32(hp.add(2 * CHANNELS), h2_0, h2_1, h2_2, h2_3);
            vb_p += FUSED_CTAS as u32;
        }
    }
}

#[inline(always)]
unsafe fn a64_row(args: u64, slot: usize, row: u32, stride_bytes: u64) -> u64 {
    *((args + (slot as u64) * 8) as *const u64) + (row as u64) * stride_bytes
}

#[inline(always)]
unsafe fn ap_row<T>(args: u64, slot: usize, row: u32, stride_bytes: u64) -> *mut T {
    a64_row(args, slot, row, stride_bytes) as *mut T
}

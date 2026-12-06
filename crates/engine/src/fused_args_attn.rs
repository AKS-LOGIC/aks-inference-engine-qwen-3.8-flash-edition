//! fused_args_attn — host builder for the ATTENTION half of the fused decode
//! argument blob.
//!
//! Contract (read first): `rustgpu/src/kernels/fused.rs` + `record/fuse/CONTRACT.md`.
//! One launch replays a decode token; every stage reads its operands from ONE
//! host-built device blob of `u64` slots, stage `SID` owning the disjoint
//! window `[SID*ARG_STRIDE, SID*ARG_STRIDE + ARG_STRIDE)` with `ARG_STRIDE = 64`.
//! Per the frozen contract the base program has `S_QUANT_SHARED = 36` and
//! `S_MAX = 37` (base windows = `37*64 = 2368` words) and the orchestrator
//! allocates the full `D_MAX * ARG_STRIDE = 96*64 = 6144`-word blob once; the
//! drafter ids start at 64, so the base region is `[0, 4096)` words and every
//! write this module makes lives inside it (proved by
//! `tests::no_write_crosses_a_sid_boundary_or_the_base_region`).
//!
//! This file owns the attention-half stages
//! `S_QKV(5)`, `S_GDN_CONV(6)`, `S_GDN_HIST(7)`, `S_GDN_L2(8)`, `S_GDN_STEP(9)`,
//! `S_QSA_Q(10)`, `S_QSA_KV(11)`, `S_QSA_PREP(12)`, `S_ATTN_PART(13)`,
//! `S_ATTN_MERGE(14)`, `S_OUT_PROJ(15)`, but since wave 2 slice 11 it FILLS
//! only two of them. Per the lead's decision (PLAN-WAVE2 §2 row 11, "delegate
//! gdn/qsa") the window writes are handed to the modules that own those windows:
//!   * [`crate::fused_args_gdn::fill_fused_args_gdn`] -> SIDs 5,6,7,8,9 (25 + 0
//!     + 0 + 3 + 11 operands, the rest of the five windows cleared);
//!   * [`crate::fused_args_qsa::fill_fused_args_qsa`] -> SIDs 10,11,12,15.
//!
//! [`crate::fused_args_gdn`] and [`crate::fused_args_qsa`] do NOT own
//! `S_ATTN_PART`/`S_ATTN_MERGE` (their `OWNED`/`GDN_WINDOW_SIDS` lists say so),
//! so slots 832/833 and the whole 896..959 window stay inline here.
//!
//! The delegation is a pure transfer of ownership, not a rewrite: before the
//! inline fills were deleted they were compared word-by-word (all 6144 words of
//! a dirty blob, sentinel-filled) against the delegated output produced from the
//! same [`FusedAttnSources`] snapshot — zero differing words — and that mapping
//! is now pinned permanently by
//! `tests::delegated_windows_match_the_kernel_arg_plan`, which restates every
//! operand of the nine delegated windows from ABSOLUTE slot numbers taken from
//! the kernel ARG PLAN blocks and diffs it against what the fill writes. The
//! consequence the caller must know: because the two fill modules take the fixed
//! [`FULL_BLOB_WORDS`]-word array (`[u64; 6144]`), [`fill_fused_args_attn`]
//! now requires a blob at least that long — `BLOB_WORDS` (2368) is no longer
//! enough. The orchestrator's frozen allocation is 6144 words, so the only
//! production call site (`fused_args.rs:811`) is unaffected.
//!
//! The slot -> value mapping follows the `ARG PLAN` block at the top of each
//! `rustgpu/src/kernels/fused_st_<name>.rs` FILE (authoritative), not the older
//! `record/fuse/bind/*.md` docs. Where the two disagree this file follows the
//! kernel; the differences are listed in the "DOC CONTRADICTIONS" section of the
//! module notes below and in the report.
//!
//! Operand sources were verified against the wired mega paths in
//! `crates/engine/src/native_engine.rs`. That file is edited concurrently by
//! other lanes, so its line numbers move under this module (the mega block has
//! already shifted by about +350 once: `build_mega` 7877 -> 8228, `attn_stages`
//! 8305 -> 8656, `gdn_cert` 8527 -> 8878, `gdn_multi` 3571 -> 3617). The
//! numbers below were re-synced to the tree at the time of writing; the named
//! symbols, `dt[..]`/`wt[b+n]` indexes and operand expressions are the stable
//! anchors and say the same thing if the numbers drift again:
//!   * `attn_stages` — QSA branch `is_qsa = (l+1)%4 == 0`, `q_idx = (l+1)/4 - 1`;
//!     q GEMV `gemv_mx_auto(cm.qsa_q[q_idx], cm.qsa_q_s[q_idx], d_cur, d_qfull,
//!     12288, 2560)`, then (trunk_nvfp4) `gemv_nv_auto_ks(..., d_kv/d_vv, 512,
//!     2560, 20)` for k and v; the K8V4 prep trio `k_stage_d`/`kv_pack_d`/
//!     `q_prep_rot_d` over `d_kcode/d_kscale/d_vcode/d_vscale` sliced
//!     `q_idx*kv_pos*{512,4,256,32}` with `dpos = d_tokpos.slice(1..2)`;
//!     `go(3, 2*128*3, 256, kv_pos, 13)` + `go(4, 24, 256, 0, 14)` (kv8 arm) or
//!     `go(1, 24*128, ...)` + `go(2, 24, ...)` (f32 arm); out projection
//!     `gemv_mx_auto(cm.qsa_o[q_idx], cm.qsa_o_s[q_idx], d_qsa_attn, d_attn_out,
//!     2560, 6144)`.
//!   * `gdn_cert` — GDN ordinal `g = l - if l>=3 {(l+1)/4} else {0}`,
//!     `hist_off = g*3*10240`, `gdn_multi(model, g)`, `f_gdn_conv(h0,h1,h2,
//!     d_qkv, cm.gdn_conv[g], d_gdn_tmp, 10240)`, `f_gdn_hist_shift(sess[si].hist,
//!     d_qkv, hist_off, 10240)`, `f_l2norm(d_gdn_tmp.slice(0..4096), 32, 128)`,
//!     `s_off = g*48*128*128`, `f_gdn_step_fused(q_view,k_view,v_view, state,
//!     d_gdn_out, d_decay, d_beta_s, d_z, d_gdn_gamma[g], d_gdn_out,
//!     d_gdn_fused_ctr)`, then `cm.gdn_out[g]/gdn_out_s[g]` over
//!     `d_gdn_out -> d_attn_out, 2560, 6144`.
//!   * `gdn_multi` host helper — the exact 26-argument order stage 5's slots
//!     mirror (both arms, weight-stream and plain, same kernel and same order).
//!   * `build_mega` — `dt` (101 descriptors, `MG_D_*`) and `wt`
//!     (`u64[LAYERS*MG_W_STRIDE]`, `MG_W_STRIDE = 84`, per-layer rows filled
//!     with the `gdn_idx`/`qsa_idx` ordinals and uploaded with
//!     `alloc_zeros::<u64>` + `memcpy_htod`).
//!
//! LAYER-INDEX REMAP (verified in source, not inferred):
//!   * QSA layers are `l in {3,7,...,47}` (`(l+1)%4 == 0`, `attn_stages`'
//!     `is_qsa`, and the same test in `fused.rs`'s layer loop), 12 of them,
//!     `q_idx = (l+1)/4 - 1` in 0..11.
//!   * GDN layers are the other 36, `g = l - (l+1)/4` — `gdn_cert`'s
//!     `if l >= 3` guard is a no-op, because integer `(l+1)/4 == 0` for
//!     l = 0,1,2. So both spellings agree everywhere this stage runs; g in 0..35.
//!   * `build_mega`'s ordinals (`(0..l).filter(|x| (x+1)%4 != 0).count()` and
//!     the `== 0` twin) equal `g` on GDN layers and `q_idx` on QSA layers, so
//!     the wt row for `l` and the bank entry for `g`/`q_idx` name the same
//!     physical layer.
//!   * WHICH KEY EACH TABLE ACTUALLY USES (from the kernel bodies):
//!     - stage 5 slots 320..327 and stage 9 slot 584: indexed by **g**
//!       (`fused_st_gdn_multi.rs`'s `run`: `*w0p.add(g)` .. `*w3sp.add(g)`;
//!       `fused_st_gdn_step.rs`'s `*gtab.add(g)`).
//!     - stage 11 slots 704..707: indexed by **l** (`fused_st_qsa_kv.rs`'s
//!       `*kw_p.add(l as usize)` and siblings), so the table is 48 words with
//!       the 12 QSA rows holding `cm.qsa_*[q_idx]` and the GDN rows unused.
//!     - stage 12 slots 768,769,776..779: indexed by **q_idx**
//!       (`fused_st_qsa_prep.rs` computes `let q_idx = (l+1)/4 - 1` and then
//!       `*qn_tab.add(q_idx)` .. `*vs_tab.add(q_idx)`), 12 words.
//!     - stage 15 slots 960..962: indexed by **l**, ALL 48 rows read, because
//!       out_proj serves both layer kinds (`fused_st_out_proj.rs`'s
//!       `*w_p.add(l as usize)`; its `let qsa = (l+1)%4 == 0` only picks which
//!       bank the orchestrator must have written into that row).
//!     - stage 10 reads no table at all: weights come from `cx.wt[l*84 + 41/42]`
//!       (`fused_st_qsa_q.rs`'s `WT_QSA_Q`/`WT_QSA_Q_S`, `build_mega`'s
//!       `wt[b + 41] = cm.qsa_q[qsa_idx]`, `wt[b + 42] = ..._s[qsa_idx]`).
//!
//! TABLES THE ORCHESTRATOR MUST OWN: eight stage operands are device `u64[]`
//! pointer tables, not scalars. [`fused_attn_table_image`] returns the ONE
//! packed image of all [`ATTN_TABLE_COUNT`] tables ([`ATTN_TABLE_TOTAL_WORDS`]
//! words; per-table content [`fused_attn_table_words`], packed offset
//! [`fused_attn_table_offset`], destination args slot [`fused_attn_table_slot`]),
//! uploaded with the same mechanism `build_mega` uses for `wt`
//! (`graph_cache::alloc_zeros::<u64>` + `stream.memcpy_htod`, or the
//! orchestrator's wrapper `crate::fused_args::FusedArgs::add_device_table`,
//! which keeps the buffer alive for the captured replay), then
//! [`set_fused_attn_table_dev`] per table with `base + offset*8`.
//!
//! DOC CONTRADICTIONS (kernel FILE wins; the bind docs are older):
//!   1. `bind/qsa_q.md` still lists `640 A_W` / `641 A_S` pointer tables,
//!      `644 A_M`, `645 A_K` and a `646 A_FORMAT` selector, and argues the port
//!      is `gemv_mxfp8` needing a format switch. The rewritten
//!      `fused_st_qsa_q.rs` (`M_ROWS`/`K_DIM`/`WT_QSA_Q*` consts, `WT_STRIDE`
//!      arithmetic in `run`) resolves weights from `cx.wt`, bakes
//!      M=12288/K=2560 and retires 640/641/644/645; only 642/643 are read. No
//!      `A_FORMAT` slot exists (the checkpoint is NVFP4: the loader sets
//!      `trunk_nvfp4` from the `in_proj_qkv` dtype).
//!   2. `bind/qsa_kv.md` lists `714 A_PART` scratch for the two-phase form; the
//!      rewritten `fused_st_qsa_kv.rs` uses the serialized split-K form and reads
//!      `713 A_KSK = 20` (which the doc does list) plus 704..712 only.
//!      `PROGRAM-ORDER.md` §5 item 8 ("row4 cannot be bit-identical ... the port
//!      must add the ksplit body") is now satisfied by the file.
//!   3. RESOLVED SINCE THIS FILE WAS WRITTEN: an earlier `fused_st_gdn_multi.rs`
//!      header called the weight banks `device u64[48]` while the code indexes
//!      them by `g` in 0..35 and `bind/gdn_multi.md` §2 said `u64[36]`. The
//!      kernel's ARG PLAN now spells all eight banks `device u64[36]`, matching
//!      this file's 36-word tables (`GDN_TABLE_LEN`).
//!   4. `bind/qsa_prep.md`/`bind/attn_part.md`/`bind/attn_merge.md` ask for an
//!      `A_KV8` flag carrying both the f32 and the K8V4 bodies. The files are
//!      K8V4-only (`fused_st_qsa_prep.rs` = k_stage_d + kv_pack_d + q_prep_rot_d;
//!      `fused_st_attn_part.rs` = `s_qsa_attn_part_k8v4`, grid 768), and
//!      `fused.rs`'s layer loop calls that one body per branch with no flag, so
//!      the fused program is only correct with `model.kv8 == true`.
//!   5. `bind/gdn_multi.md` states the blob is `S_MAX*64 = 1664` words. With
//!      the frozen contract's `S_MAX = 37` (`S_QUANT_SHARED = 36`,
//!      `CONTRACT.md` "Stage ids and the blob") the base windows are 2368
//!      words, and the orchestrator's one allocation is the full
//!      `D_MAX*64 = 6144`-word blob.
//!   6. `bind/qsa_prep.md` offers `wt[l*84+49/50]` as an alternative for the q/k
//!      norms — and `build_mega` does fill `wt[b + 49/50]` with the f32
//!      `d_q_norm[qsa_idx]`/`d_k_norm[qsa_idx]` pointers — but the file reads the
//!      12-entry device tables at slots 768/769, so the wt route is unused here.
//!
//! WAVE-2 SLICE-39 DIVERGENCE (stage-5 bank width) — RESOLVED, KERNEL WINS:
//! `record/fuse/ARGS-SLOT-MAP.md` describes the eight S_QKV weight banks as
//! `device u64[48]`; `rustgpu/src/kernels/fused_st_gdn_multi.rs`'s ARG PLAN
//! spells all eight `device u64[36]` and indexes them with `g`, which never
//! exceeds 35. This file bakes [`GDN_TABLE_LEN`] = `GDN_LAYERS` = **36** (the
//! frozen const assert below pins it, and the tables it uploads are 36 words),
//! so it already agreed with the kernel; the `[48]` spelling is a doc defect for
//! slice 45 (`ARGS-SLOT-MAP.md`), not a code change here.
//!
//! WAVE-2 SLICE-41 HAZARDS — ENCODED HOST-SIDE (needs no kernel edit):
//!   A. SIDs 6 and 7 (`fused_st_gdn_conv.rs`, `fused_st_gdn_hist.rs`) have NO
//!      `(l+1)%4 == 0` self-gate — their own headers say the gate is the
//!      caller's. Route a QSA layer at them and `run` dereferences
//!      `wt[l*WT_STRIDE + WT_GDN_CONV_ROW]` (row 39), which `build_mega` leaves
//!      0 on QSA rows: a null weight pointer, not a no-op. This module cannot
//!      gate a launch, so it does two things: it keeps words 384..511 provably
//!      ALL ZERO (an operand-free window can enable nothing; asserted by
//!      `tests::the_ungated_gdn_windows_carry_no_operands`), and it exposes
//!      [`check_gdn_stage_layer_gate`] which refuses exactly the 12 QSA layers,
//!      for the lead to call at any per-layer launch site. The KERNEL-side fix
//!      (an early return in those two `run`s) belongs to slice 21/the lead.
//!   B. `dt[17]` pins `model.sess[0].hist` while the wired host addresses
//!      `sess[si]` (decode `si = 0`, the verify/MTP replay passes `si != 0`), and
//!      `dt[16]`/this blob's slot 579 follow the same session-0 pool. There is no
//!      blob word that can express `si`, so the fill refuses a non-zero session
//!      through [`FusedAttnHostCtx::session`] ([`set_fused_attn_host_ctx`],
//!      [`check_session_pin`]) instead of silently describing session 0 for every
//!      session. The kernel-side fix is a slot for the per-session hist base
//!      (slice 21 or the lead).

use anyhow::{Result, anyhow, ensure};

use crate::fused_args_gdn::{self, GdnFusedOperands};
use crate::fused_args_qsa::{self, QsaFusedOperands};
use crate::native_engine::NativeEngine;

// ---------------------------------------------------------------------------
// Blob geometry (mirror of rustgpu/src/kernels/fused.rs; the engine crate does
// not link the rustgpu crate, so the constants are duplicated deliberately).
// ---------------------------------------------------------------------------

/// U64 slots per stage (`fused.rs`'s `ARG_STRIDE`, `CONTRACT.md`).
pub(crate) const ARG_STRIDE: usize = 64;
/// Stage ids 0..S_MAX-1 (`CONTRACT.md`'s frozen `S_MAX = 37`, `S_QUANT_SHARED =
/// 36`; `fused.rs`'s `S_MAX` constant is slice 2's deliverable and moves to 37).
pub(crate) const S_MAX: usize = 37;
/// Words the base program's windows occupy: `S_MAX*ARG_STRIDE = 2368`. The
/// orchestrator allocates the frozen `D_MAX*ARG_STRIDE = 6144`-word blob
/// (`CONTRACT.md`); [`fill_fused_args_attn`] only requires the base size.
pub(crate) const BLOB_WORDS: usize = S_MAX * ARG_STRIDE;
/// First word owned by a drafter stage (`D_BASE*ARG_STRIDE`): every base write,
/// and every word this module can ever touch, is strictly below this.
pub(crate) const BASE_REGION_WORDS: usize = 64 * ARG_STRIDE; // 4096
/// Highest stage id the blob is sized for (`D_MAX`, CONTRACT.md): the drafter
/// windows start at `D_BASE = 64` and end at 96, which is why the orchestrator's
/// one allocation is [`FULL_BLOB_WORDS`] words and why both delegated fills take
/// `[u64; FULL_BLOB_WORDS]`.
pub(crate) const D_MAX: usize = 96;
/// Words in the frozen whole blob (`D_MAX*ARG_STRIDE = 6144`) — the minimum
/// length [`fill_fused_args_attn`] now requires, because the two delegated
/// modules are written against the whole blob, not the base region.
pub(crate) const FULL_BLOB_WORDS: usize = D_MAX * ARG_STRIDE;

/// `wt` row stride used by the GDN/QSA per-layer weight rows
/// (`build_mega`'s `MG_W_STRIDE`, mirrored by
/// [`crate::fused_args_qsa::WT_STRIDE`]).
pub(crate) const WT_STRIDE: usize = 84;
/// The `wt` row `fused_st_gdn_conv.rs` dereferences as its conv weight. On a
/// QSA layer `build_mega` leaves this cell 0, and stages 6/7 have no self-gate
/// (slice-41 hazard A) — see [`check_gdn_stage_layer_gate`].
pub(crate) const WT_GDN_CONV_ROW: usize = 39;

const _: () = assert!(S_MAX == 37 && ARG_STRIDE == 64);
const _: () = assert!(BLOB_WORDS == 2368 && FULL_BLOB_WORDS == 6144);
const _: () = assert!(BASE_REGION_WORDS == 4096 && BLOB_WORDS <= BASE_REGION_WORDS);
const _: () = assert!(D_MAX == 96 && WT_STRIDE == 84 && WT_GDN_CONV_ROW == 39);
// COMPOSITION GUARD (K02, compile-time): the attention half's top window
// (stage 15, slot 63) and the whole base window set (stage `S_MAX-1`) end
// strictly below the drafter region, so no lawful base write can address a
// draft window of the composed 6144-word blob.
const _: () = assert!((S_OUT_PROJ as usize + 1) * ARG_STRIDE <= BASE_REGION_WORDS);
const _: () = assert!(S_MAX * ARG_STRIDE <= BASE_REGION_WORDS);
/// Words the DRAFT leg owns in the composed blob:
/// `[BASE_REGION_WORDS, FULL_BLOB_WORDS)` = SIDs 64..96 = 2048 words. Both
/// delegated fills are written against the WHOLE frozen allocation, so this is
/// the region the W07 compose guard proves the base leg never touches, no
/// matter which leg bound it first.
pub(crate) const DRAFT_REGION_WORDS: usize = FULL_BLOB_WORDS - BASE_REGION_WORDS;
const _: () = assert!(
    DRAFT_REGION_WORDS == 2048
        && BASE_REGION_WORDS + DRAFT_REGION_WORDS == FULL_BLOB_WORDS
        // the boundary both halves must agree on: this module's `BASE_REGION_WORDS`
        // is exactly the first word `fused_args_draft`/`fused_args_qsa` call `D_BASE*ARG_STRIDE`
        && crate::fused_args_qsa::D_BASE as usize * ARG_STRIDE == BASE_REGION_WORDS
        && D_MAX == crate::fused_args_qsa::D_MAX
);
/// Slice 39's divergence, settled in the kernel's favour: the eight S_QKV banks
/// and the S_GDN_STEP gamma bank are `device u64[36]` (keyed by `g` in 0..=35),
/// NOT the `u64[48]` `record/fuse/ARGS-SLOT-MAP.md` still spells.
const _: () = assert!(GDN_TABLE_LEN == GDN_LAYERS && GDN_LAYERS == 36);
const _: () = assert!(LAYER_TABLE_LEN == LAYERS && LAYERS == 48);
const _: () = assert!(QSA_TABLE_LEN == QSA_LAYERS && QSA_LAYERS == 12);

/// `S_QKV` = 5 — `gdn_multi_gemv` (GDN layers; the QSA twin is stage 10/11).
pub(crate) const S_QKV: u32 = 5;
/// `S_GDN_CONV` = 6 — `gdn_conv_kernel`.
pub(crate) const S_GDN_CONV: u32 = 6;
/// `S_GDN_HIST` = 7 — `gdn_hist_shift`.
pub(crate) const S_GDN_HIST: u32 = 7;
/// `S_GDN_L2` = 8 — `l2norm_heads_kernel`.
pub(crate) const S_GDN_L2: u32 = 8;
/// `S_GDN_STEP` = 9 — `gdn_step_fused`.
pub(crate) const S_GDN_STEP: u32 = 9;
/// `S_QSA_Q` = 10 — `gemv_nvfp4` (q projection).
pub(crate) const S_QSA_Q: u32 = 10;
/// `S_QSA_KV` = 11 — `gemv_nvfp4_ksplit` + `gemv_reduce` (k, then v).
pub(crate) const S_QSA_KV: u32 = 11;
/// `S_QSA_PREP` = 12 — `qsa_k_stage_d` + `kv_pack_d` + `qsa_q_prep_rot_d`.
pub(crate) const S_QSA_PREP: u32 = 12;
/// `S_ATTN_PART` = 13 — `s_qsa_attn_part_k8v4`.
pub(crate) const S_ATTN_PART: u32 = 13;
/// `S_ATTN_MERGE` = 14 — `s_qsa_attn_merge_k8v4`.
pub(crate) const S_ATTN_MERGE: u32 = 14;
/// `S_OUT_PROJ` = 15 — attention out projection, TWO arms in one stage:
/// `gemv_nvfp4_row4` on GDN layers (grid 2560) and `gemv_nvfp4` on QSA layers
/// (grid 640), both reading the same six slots and the same n/k = 2560/6144.
pub(crate) const S_OUT_PROJ: u32 = 15;

/// Layer counts, mirroring `native_engine.rs`'s `LAYERS` (48), `GDN_LAYERS`
/// (36) and `QSA_LAYERS` (12).
pub(crate) const LAYERS: usize = 48;
pub(crate) const GDN_LAYERS: usize = 36;
pub(crate) const QSA_LAYERS: usize = 12;

/// `True` when layer `l` runs the QSA branch (`(l+1)%4 == 0`, :8670).
#[inline]
pub(crate) fn is_qsa_layer(l: usize) -> bool {
    (l + 1).is_multiple_of(4)
}

/// The QSA bank index of a QSA layer, `q_idx = (l+1)/4 - 1` (:8721).
/// Panics in debug for a non-QSA layer.
#[inline]
pub(crate) fn qsa_idx_of(l: usize) -> usize {
    debug_assert!(
        is_qsa_layer(l) && l < LAYERS,
        "q_idx asked for non-QSA layer {l}"
    );
    (l + 1) / 4 - 1
}

/// The GDN bank index of a GDN layer, `g = l - (l+1)/4` (:8887; the file's
/// `if l >= 3` guard is a no-op because `(l+1)/4 == 0` for l < 3).
/// Panics in debug for a QSA layer.
#[inline]
pub(crate) fn gdn_idx_of(l: usize) -> usize {
    debug_assert!(
        !is_qsa_layer(l) && l < LAYERS,
        "g asked for non-GDN layer {l}"
    );
    l - (l + 1) / 4
}

// ---------------------------------------------------------------------------
// Per-stage slot indexes (offset inside the stage's 64-slot window).
// ---------------------------------------------------------------------------

// S_QKV (base 320) — fused_st_gdn_multi.rs's ARG PLAN + A_* consts.
const QKV_W0: usize = 0; // device u64[36] by g: cm.gdn_qkv[g]     (u8 NVFP4)
const QKV_W0_S: usize = 1; // cm.gdn_qkv_s[g]
const QKV_W1: usize = 2; // cm.gdn_z[g]
const QKV_W1_S: usize = 3; // cm.gdn_z_s[g]
const QKV_W2: usize = 4; // cm.gdn_alpha[g]
const QKV_W2_S: usize = 5; // cm.gdn_alpha_s[g]
const QKV_W3: usize = 6; // cm.gdn_beta[g]
const QKV_W3_S: usize = 7; // cm.gdn_beta_s[g]

// S_GDN_L2 (base 512) — fused_st_gdn_l2.rs:47-49.

// S_GDN_STEP (base 576) — fused_st_gdn_step.rs's ARG PLAN + A_* consts.
const ST_GAMMA: usize = 8; // device u64[36] by g: d_gdn_gamma[g]

// S_QSA_Q (base 640) — fused_st_qsa_q.rs's `A_X`/`A_OUT` consts (slot +2/+3),
// `M_ROWS`/`K_DIM` and `WT_QSA_Q*`. 640/641 (former W/S tables)
// and 644/645 (former M/K) are RETIRED: weights come from cx.wt[l*84+41/42]
// and M=12288/K=2560 are baked in the kernel.

// S_QSA_KV (base 704) — fused_st_qsa_kv.rs's ARG PLAN + A_* consts.
const KV_KW: usize = 0; // device u64[48] by l: cm.qsa_k[q_idx(l)]
const KV_KS: usize = 1; // cm.qsa_k_s[q_idx(l)]
const KV_VW: usize = 2; // cm.qsa_v[q_idx(l)]
const KV_VS: usize = 3; // cm.qsa_v_s[q_idx(l)]

// S_QSA_PREP (base 768) — fused_st_qsa_prep.rs's ARG PLAN + A_* consts.
const PR_QN: usize = 0; // device u64[12] by q_idx: d_q_norm[i]  f32[256]
const PR_KN: usize = 1; // device u64[12] by q_idx: d_k_norm[i]  f32[256]
const PR_KC: usize = 8; // device u64[12] by q_idx: d_kcode + i*kv_pos*512
const PR_KSC: usize = 9; // device u64[12]: d_kscale + i*kv_pos*4
const PR_VC: usize = 10; // device u64[12]: d_vcode + i*kv_pos*256
const PR_VS: usize = 11; // device u64[12]: d_vscale + i*kv_pos*32

// S_ATTN_PART (base 832) — fused_st_attn_part.rs's `A_*` slots.
const AP_MAXP: usize = 0;      // 832: pool_pos (paged) or kv_pos = backing_cslot * agents (segmented)
const AP_CSLOT_HI: usize = 1;  // 833: stays 0 (retired device-side)
const AP_CSLOT: usize = 2;     // 834: per-session KV window stride/bound (backing_cslot)
const AP_PAGETBL: usize = 3;   // 835: u32* d_kv_page_table ([agents][AP_MAX_PAGES]), 0 = segmented
const AP_MAX_PAGES: usize = 4; // 836: u32 stride per session in d_kv_page_table (e.g. 2048), 0 = segmented
const AP_AGENTS: usize = 5;    // 837: model.agents (for device si < agents guard)
const AP_LAST: usize = AP_AGENTS;

// Boot-invariant QSA Lightning Indexer slot bounds inside `S_ATTN_PART` (words 838..=855),
// pinned for Kani ABI proofs (`crates/engine/src/kani_proofs.rs`).
pub(crate) const AP_IDX_QK_W_TAB: usize = 6;     // 838: u64[12] qsa_index_qk [640, 2560] E4M3
pub(crate) const AP_IDX_FLAGS: usize = 23;       // 855: bit 0 sparse_decode, bit 1 kcache_update
/// `u16` elements per `(qi, si)` entry in `d_idx_verify_stage`:
/// 8 `u16` (`16 B` header `[prev_p0: u32, prev_w: u32, 0, 0]`) + `8 * 128` BF16 `k_raw`.
pub(crate) const IDX_VERIFY_STAGE_U16_PER_ENTRY: usize = 1032;
const _: () = assert!(
    S_ATTN_PART as usize * ARG_STRIDE + AP_IDX_QK_W_TAB == 838
        && S_ATTN_PART as usize * ARG_STRIDE + AP_IDX_FLAGS == 855
        && AP_IDX_FLAGS < ARG_STRIDE
        && IDX_VERIFY_STAGE_U16_PER_ENTRY == 1032
);

// S_OUT_PROJ (base 960) — fused_st_out_proj.rs's ARG PLAN + A_* consts.
const OP_W: usize = 0; // device u64[48] by l: qsa_o[q_idx] / gdn_out[g]
const OP_S: usize = 1; // device u64[48] by l: qsa_o_s[q_idx] / gdn_out_s[g]
const OP_X: usize = 2; // device u64[48] by l: d_qsa_attn / d_gdn_out

// ---------------------------------------------------------------------------
// Device pointer tables: lengths the orchestrator must allocate.
// ---------------------------------------------------------------------------

/// Words in every GDN-ordinal-keyed table (stage 5 slots 320..327, stage 9 slot
/// 584): `g` never exceeds 35 (`gdn_idx_of`).
pub(crate) const GDN_TABLE_LEN: usize = GDN_LAYERS; // 36
/// Words in every layer-keyed table read with `.add(l)` (stage 11 slots
/// 704..707, stage 15 slots 960..962): one row per layer, `l` in 0..47.
pub(crate) const LAYER_TABLE_LEN: usize = LAYERS; // 48
/// Words in every `q_idx`-keyed table (stage 12 slots 768, 769, 776..779).
pub(crate) const QSA_TABLE_LEN: usize = QSA_LAYERS; // 12

/// Number of device `u64[]` tables this half needs. Table `i` is described by
/// [`fused_attn_table_name`] / [`fused_attn_table_slot`] /
/// [`fused_attn_table_words`] and lives at [`fused_attn_table_offset`] inside
/// the packed [`ATTN_TABLE_TOTAL_WORDS`]-word upload.
pub(crate) const ATTN_TABLE_COUNT: usize = 22;

// Table ids, in the packed-upload order (see `table_words`).
pub(crate) const T_GDN_QKV: usize = 0;
pub(crate) const T_GDN_QKV_S: usize = 1;
pub(crate) const T_GDN_Z: usize = 2;
pub(crate) const T_GDN_Z_S: usize = 3;
pub(crate) const T_GDN_ALPHA: usize = 4;
pub(crate) const T_GDN_ALPHA_S: usize = 5;
pub(crate) const T_GDN_BETA: usize = 6;
pub(crate) const T_GDN_BETA_S: usize = 7;
pub(crate) const T_GDN_GAMMA: usize = 8;
pub(crate) const T_QSA_K: usize = 9;
pub(crate) const T_QSA_K_S: usize = 10;
pub(crate) const T_QSA_V: usize = 11;
pub(crate) const T_QSA_V_S: usize = 12;
pub(crate) const T_Q_NORM: usize = 13;
pub(crate) const T_K_NORM: usize = 14;
pub(crate) const T_KCODE: usize = 15;
pub(crate) const T_KSCALE: usize = 16;
pub(crate) const T_VCODE: usize = 17;
pub(crate) const T_VSCALE: usize = 18;
pub(crate) const T_OP_W: usize = 19;
pub(crate) const T_OP_S: usize = 20;
pub(crate) const T_OP_X: usize = 21;

/// (name, stage, slot offset, length) for every table, indexed by table id.
const TABLE_META: [(&str, u32, usize, usize); ATTN_TABLE_COUNT] = [
    ("cm.gdn_qkv[g]", S_QKV, QKV_W0, GDN_TABLE_LEN),
    ("cm.gdn_qkv_s[g]", S_QKV, QKV_W0_S, GDN_TABLE_LEN),
    ("cm.gdn_z[g]", S_QKV, QKV_W1, GDN_TABLE_LEN),
    ("cm.gdn_z_s[g]", S_QKV, QKV_W1_S, GDN_TABLE_LEN),
    ("cm.gdn_alpha[g]", S_QKV, QKV_W2, GDN_TABLE_LEN),
    ("cm.gdn_alpha_s[g]", S_QKV, QKV_W2_S, GDN_TABLE_LEN),
    ("cm.gdn_beta[g]", S_QKV, QKV_W3, GDN_TABLE_LEN),
    ("cm.gdn_beta_s[g]", S_QKV, QKV_W3_S, GDN_TABLE_LEN),
    ("d_gdn_gamma[g]", S_GDN_STEP, ST_GAMMA, GDN_TABLE_LEN),
    ("cm.qsa_k[q_idx(l)] by l", S_QSA_KV, KV_KW, LAYER_TABLE_LEN),
    (
        "cm.qsa_k_s[q_idx(l)] by l",
        S_QSA_KV,
        KV_KS,
        LAYER_TABLE_LEN,
    ),
    ("cm.qsa_v[q_idx(l)] by l", S_QSA_KV, KV_VW, LAYER_TABLE_LEN),
    (
        "cm.qsa_v_s[q_idx(l)] by l",
        S_QSA_KV,
        KV_VS,
        LAYER_TABLE_LEN,
    ),
    ("d_q_norm[q_idx]", S_QSA_PREP, PR_QN, QSA_TABLE_LEN),
    ("d_k_norm[q_idx]", S_QSA_PREP, PR_KN, QSA_TABLE_LEN),
    ("d_kcode window[q_idx]", S_QSA_PREP, PR_KC, QSA_TABLE_LEN),
    ("d_kscale window[q_idx]", S_QSA_PREP, PR_KSC, QSA_TABLE_LEN),
    ("d_vcode window[q_idx]", S_QSA_PREP, PR_VC, QSA_TABLE_LEN),
    ("d_vscale window[q_idx]", S_QSA_PREP, PR_VS, QSA_TABLE_LEN),
    ("out_proj w by l", S_OUT_PROJ, OP_W, LAYER_TABLE_LEN),
    ("out_proj s by l", S_OUT_PROJ, OP_S, LAYER_TABLE_LEN),
    ("out_proj x by l", S_OUT_PROJ, OP_X, LAYER_TABLE_LEN),
];

/// Device words in the packed pointer-table upload,
/// `8*36 + 36 + 4*48 + 2*12 + 4*12 + 3*48`. The test suite re-derives this from
/// [`TABLE_META`] so a table length cannot drift.
pub(crate) const ATTN_TABLE_TOTAL_WORDS: usize = 732;

/// First [`u64`] word of table `i` inside the packed upload.
#[inline]
pub(crate) fn fused_attn_table_offset(i: usize) -> usize {
    assert!(i < ATTN_TABLE_COUNT, "attn table id {i} out of range");
    let mut n = 0usize;
    let mut k = 0usize;
    while k < i {
        n += TABLE_META[k].3;
        k += 1;
    }
    n
}

/// Human-readable operand of table `i` (for logs and asserts).
pub(crate) fn fused_attn_table_name(i: usize) -> &'static str {
    TABLE_META[i].0
}

/// The args slot that holds table `i`'s device base pointer.
pub(crate) fn fused_attn_table_slot(i: usize) -> usize {
    let (name, stage, off, len) = TABLE_META[i];
    let _ = (name, len);
    stage as usize * ARG_STRIDE + off
}

/// The whole packed pointer-table image: `[`ATTN_TABLE_COUNT`]` tables
/// concatenated in id order, [`ATTN_TABLE_TOTAL_WORDS`] words.
///
/// This is what the orchestrator uploads — ONE `alloc_zeros::<u64>` of
/// [`ATTN_TABLE_TOTAL_WORDS`] words plus ONE `memcpy_htod` (the `build_mega`
/// `wt` mechanism), then [`set_fused_attn_table_dev`] per table with
/// `base + fused_attn_table_offset(i) * 8`. Keeping it as one allocation is
/// deliberate: the pointer banks stay alive and contiguous for the captured
/// replay, and 22 separate 12-word allocations would cost 22 driver calls on
/// the setup path for no benefit.
///
/// Needs [`set_fused_attn_sources`] first: the content comes from the model's
/// own device addresses.
pub(crate) fn fused_attn_table_image() -> Result<Vec<u64>> {
    let src = installed()?;
    let mut image = Vec::with_capacity(ATTN_TABLE_TOTAL_WORDS);
    for (i, meta) in TABLE_META.iter().enumerate() {
        ensure!(
            image.len() == fused_attn_table_offset(i),
            "fused attn: packed offset of table {i} ({}) is {}, but the image \
             already holds {} words",
            fused_attn_table_name(i),
            fused_attn_table_offset(i),
            image.len(),
        );
        let words = src.table_words(i)?;
        ensure!(
            words.len() == meta.3,
            "fused attn: table {i} ({}) built {} words, expected {}",
            fused_attn_table_name(i),
            words.len(),
            meta.3,
        );
        image.extend_from_slice(&words);
    }
    ensure!(
        image.len() == ATTN_TABLE_TOTAL_WORDS,
        "fused attn: packed image is {} words, expected {ATTN_TABLE_TOTAL_WORDS}",
        image.len(),
    );
    Ok(image)
}

// ---------------------------------------------------------------------------
// Operand sources
// ---------------------------------------------------------------------------

/// Every host operand the attention half needs, already resolved to device
/// addresses (`x.device_ptr(&stream).0`, the same call `build_mega` makes at
/// :8269-8273). `NativeEngine` owns no model handle — `NativeModel` is built,
/// used and dropped inside the actor thread (`NativeModel::init` at :3040) — so the orchestrator
/// constructs this struct from the model it has in hand and installs it with
/// [`set_fused_attn_sources`].
///
/// The scalars are one-time device addresses and never change across layers or
/// tokens; the banks are the per-layer pointer lists in their NATURAL container
/// order (GDN banks by `g`, QSA banks by `q_idx`), so this file owns the remap
/// arithmetic and a wrong key cannot be smuggled in from the call site.
#[derive(Clone, Debug, Default)]
pub(crate) struct FusedAttnSources {
    // ---- stage 5 / 8 / 9 / 10 / 11 / 12 / 15 activation buffers -----------
    /// `model.d_cur.device_ptr()` — GEMV input, f32[2560] (`dt[2]`, :8276).
    pub(crate) d_cur: u64,
    /// `model.d_qkv.device_ptr()` — f32[10240] (`dt[18]`, :8292).
    pub(crate) d_qkv: u64,
    /// `model.d_z.device_ptr()` — f32[6144] (`dt[19]`, :8293).
    pub(crate) d_z: u64,
    /// `model.d_alpha.device_ptr()` — f32[48] (`dt[20]`, :8294).
    pub(crate) d_alpha: u64,
    /// `model.d_beta.device_ptr()` — f32[48] (`dt[21]`, :8295).
    pub(crate) d_beta: u64,
    /// `model.d_a_log.device_ptr()` — FLAT f32[GDN_LAYERS*48] (:1291, dt[85] :8343);
    /// stage 5 adds `g*48` itself (the host sliced `g*48..g*48+48` at :3619).
    pub(crate) d_a_log: u64,
    /// `model.d_dt_bias.device_ptr()` — FLAT f32[GDN_LAYERS*48] (:1292, dt[86] :8344).
    pub(crate) d_dt_bias: u64,
    /// `model.d_decay.device_ptr()` — f32[48] (`dt[22]`, :8296).
    pub(crate) d_decay: u64,
    /// `model.d_beta_s.device_ptr()` — f32[48] (field :1237, alloc :2264; not in
    /// `dt`. Host passes it at `gdn_multi` :3636 and `gdn_cert` :8913).
    pub(crate) d_beta_s: u64,
    /// `model.d_gdn_ctr.device_ptr()` — u32[1] arrival counter (:1343, :3637, alloc_zeros :2509).
    pub(crate) d_gdn_ctr: u64,
    /// `model.d_gdn_tmp.device_ptr()` — f32[10240] conv out (`dt[24]`, :8298).
    pub(crate) d_gdn_tmp: u64,
    /// `model.sess[si].gdn.device_ptr()` — recurrent POOL base for the session
    /// this launch advances (`dt[16]`, :8290); stage 9 adds `g*48*128*128`.
    pub(crate) d_gdn_state: u64,
    /// `model.d_gdn_out.device_ptr()` — f32[6144] (`dt[23]`, :8297).
    pub(crate) d_gdn_out: u64,
    /// `model.d_gdn_fused_ctr.device_ptr()` — u64[48], monotone, never reset
    /// (:1344, alloc_zeros at :2510, host arg at :8917).
    pub(crate) d_gdn_fused_ctr: u64,
    /// `model.sess[0].hist.device_ptr()` — conv history pool for `conv_hist_l2` (slot 384).
    pub(crate) d_gdn_hist: u64,
    /// `model.d_partials.device_ptr()` — shared Split-K scratch for QSA Q & KV.
    pub(crate) d_partials: u64,
    /// `model.d_qsa_ctr.device_ptr()` — [832 * 16] u32 arrival counters for QSA Q & KV.
    pub(crate) d_qsa_ctr: u64,
    /// `model.d_qfull.device_ptr()` — f32[12288] (`dt[9]`, :8283).
    pub(crate) d_qfull: u64,
    /// `model.d_qnormed.device_ptr()` — f32[12288] (`dt[10]`, :8284).
    pub(crate) d_qnormed: u64,
    /// `model.d_kv.device_ptr()` — f32[512] (`dt[11]`, :8285).
    pub(crate) d_kv: u64,
    /// `model.d_vv.device_ptr()` — f32[512] (`dt[12]`, :8286).
    pub(crate) d_vv: u64,
    /// `model.d_kstage.device_ptr()` — f32[PREFILL_CHUNK_MAX*512] (:1264,
    /// :2373); the host's `slice(0..512)` keeps this base (:8752).
    pub(crate) d_kstage: u64,
    /// `model.d_tokpos.device_ptr()` — i32[4] (`dt[0]`, :8274); stage 12 reads
    /// element 1, so the slot value is this + 4 bytes (:8753).
    pub(crate) d_tokpos: u64,
    /// `model.d_qsa_attn.device_ptr()` — f32[6144] (`dt[13]`, :8287).
    pub(crate) d_qsa_attn: u64,
    /// `model.d_attn_out.device_ptr()` — f32[2560] (`dt[6]`, :8280).
    pub(crate) d_attn_out: u64,
    /// `model.mega.kv_pos` (:8237-8243) — the per-layer KV window stride in
    /// positions; stage 13's maxp and stage 12's byte-cache window offsets.
    pub(crate) kv_pos: u64,

    // ---- K8V4 byte cache bases (dt[88..91], :8349-8352) -------------------
    /// `model.d_kcode.device_ptr()` — u8, window `i` starts at
    /// `base + i*kv_pos*512` bytes (:8748).
    pub(crate) d_kcode: u64,
    /// `model.d_kscale.device_ptr()` — u8, `base + i*kv_pos*4` (:8749).
    pub(crate) d_kscale: u64,
    /// `model.d_vcode.device_ptr()` — u8, `base + i*kv_pos*256` (:8750).
    pub(crate) d_vcode: u64,
    /// `model.d_vscale.device_ptr()` — u8, `base + i*kv_pos*32` (:8751).
    pub(crate) d_vscale: u64,

    // ---- per-layer weight banks, natural container order -----------------
    /// `cm.gdn_qkv[g]` for g in 0..36 (:3626, wt[b+29] :8406).
    pub(crate) gdn_qkv: Vec<u64>,
    pub(crate) gdn_qkv_s: Vec<u64>,
    /// `cm.gdn_z[g]` (:3628, wt[b+31]).
    pub(crate) gdn_z: Vec<u64>,
    pub(crate) gdn_z_s: Vec<u64>,
    /// `cm.gdn_alpha[g]` (:3630, wt[b+33]).
    pub(crate) gdn_alpha: Vec<u64>,
    pub(crate) gdn_alpha_s: Vec<u64>,
    /// `cm.gdn_beta[g]` (:3632, wt[b+35]).
    pub(crate) gdn_beta: Vec<u64>,
    pub(crate) gdn_beta_s: Vec<u64>,
    /// `model.d_gdn_gamma[g]` — per-GDN-layer f32[128] `Vec<CudaSlice>` (:1245,
    /// host arg :8915). Not contiguous, hence the table.
    pub(crate) d_gdn_gamma: Vec<u64>,
    /// `cm.qsa_k[q_idx]` for q_idx in 0..12 (:8726, wt[b+43]).
    pub(crate) qsa_k: Vec<u64>,
    pub(crate) qsa_k_s: Vec<u64>,
    /// `cm.qsa_v[q_idx]` (:8728, wt[b+45]).
    pub(crate) qsa_v: Vec<u64>,
    pub(crate) qsa_v_s: Vec<u64>,
    /// `cm.qsa_o[q_idx]` (:8805, wt[b+47]) — out_proj on QSA layers.
    pub(crate) qsa_o: Vec<u64>,
    pub(crate) qsa_o_s: Vec<u64>,
    /// `cm.gdn_out[g]` (`gdn_cert`'s tail :8921; wt[b+37] :8414) — out_proj on GDN
    /// layers.
    pub(crate) gdn_out: Vec<u64>,
    pub(crate) gdn_out_s: Vec<u64>,
    /// `model.d_q_norm[q_idx]` / `d_k_norm[q_idx]` — f32[256] conversions
    /// (:1254-1255, host args :8755/:8763; wt[b+49/50] :8432-8433).
    pub(crate) d_q_norm: Vec<u64>,
    pub(crate) d_k_norm: Vec<u64>,

    // ---- uploaded pointer tables ----------------------------------------
    /// Device base address of each table in [`TABLE_META`], in id order.
    /// Written by [`set_fused_attn_table_dev`] after the packed upload.
    pub(crate) table_dev: Vec<u64>,
}

impl FusedAttnSources {
    /// Everything [`check`](Self::check) verifies EXCEPT the uploaded pointer
    /// tables. This is the snapshot contract: it holds immediately after
    /// `build_mega`, before any table exists on the device.
    fn check_snapshot(&self) -> Result<()> {
        let gdn_banks: [(&str, &Vec<u64>); 11] = [
            ("cm.gdn_qkv[g]", &self.gdn_qkv),
            ("cm.gdn_qkv_s[g]", &self.gdn_qkv_s),
            ("cm.gdn_z[g]", &self.gdn_z),
            ("cm.gdn_z_s[g]", &self.gdn_z_s),
            ("cm.gdn_alpha[g]", &self.gdn_alpha),
            ("cm.gdn_alpha_s[g]", &self.gdn_alpha_s),
            ("cm.gdn_beta[g]", &self.gdn_beta),
            ("cm.gdn_beta_s[g]", &self.gdn_beta_s),
            ("d_gdn_gamma[g]", &self.d_gdn_gamma),
            ("cm.gdn_out[g]", &self.gdn_out),
            ("cm.gdn_out_s[g]", &self.gdn_out_s),
        ];
        for (name, bank) in gdn_banks.iter() {
            ensure!(
                bank.len() == GDN_TABLE_LEN,
                "fused attn: {name} has {} entries, expected {GDN_TABLE_LEN} GDN layers",
                bank.len()
            );
            ensure!(
                bank.iter().all(|p| *p != 0),
                "fused attn: {name} holds a null pointer entry"
            );
        }
        let qsa_banks: [(&str, &Vec<u64>); 8] = [
            ("cm.qsa_k[q_idx]", &self.qsa_k),
            ("cm.qsa_k_s[q_idx]", &self.qsa_k_s),
            ("cm.qsa_v[q_idx]", &self.qsa_v),
            ("cm.qsa_v_s[q_idx]", &self.qsa_v_s),
            ("cm.qsa_o[q_idx]", &self.qsa_o),
            ("cm.qsa_o_s[q_idx]", &self.qsa_o_s),
            ("d_q_norm[q_idx]", &self.d_q_norm),
            ("d_k_norm[q_idx]", &self.d_k_norm),
        ];
        for (name, bank) in qsa_banks.iter() {
            ensure!(
                bank.len() == QSA_TABLE_LEN,
                "fused attn: {name} has {} entries, expected {QSA_TABLE_LEN} QSA layers",
                bank.len()
            );
            ensure!(
                bank.iter().all(|p| *p != 0),
                "fused attn: {name} holds a null pointer entry"
            );
        }
        ensure!(
            self.kv_pos > 0,
            "fused attn: mega.kv_pos must be non-zero (S_ATTN_PART slot 832 and the S_QSA_PREP byte-cache windows both scale by it)"
        );
        let scalars: [(&str, u64); 29] = [
            ("d_cur", self.d_cur),
            ("d_qkv", self.d_qkv),
            ("d_z", self.d_z),
            ("d_alpha", self.d_alpha),
            ("d_beta", self.d_beta),
            ("d_a_log", self.d_a_log),
            ("d_dt_bias", self.d_dt_bias),
            ("d_decay", self.d_decay),
            ("d_beta_s", self.d_beta_s),
            ("d_gdn_ctr", self.d_gdn_ctr),
            ("d_gdn_tmp", self.d_gdn_tmp),
            ("d_gdn_state", self.d_gdn_state),
            ("d_gdn_out", self.d_gdn_out),
            ("d_gdn_fused_ctr", self.d_gdn_fused_ctr),
            ("d_qfull", self.d_qfull),
            ("d_qnormed", self.d_qnormed),
            ("d_kv", self.d_kv),
            ("d_vv", self.d_vv),
            ("d_kstage", self.d_kstage),
            ("d_tokpos", self.d_tokpos),
            ("d_qsa_attn", self.d_qsa_attn),
            ("d_attn_out", self.d_attn_out),
            ("d_kcode", self.d_kcode),
            ("d_kscale", self.d_kscale),
            ("d_vcode", self.d_vcode),
            ("d_vscale", self.d_vscale),
            ("d_gdn_hist", self.d_gdn_hist),
            ("d_partials", self.d_partials),
            ("d_qsa_ctr", self.d_qsa_ctr),
        ];
        for (name, p) in scalars.iter() {
            ensure!(*p != 0, "fused attn: {name} device pointer is null");
        }
        Ok(())
    }

    /// Full contract before any slot is written: the snapshot itself plus the
    /// [`ATTN_TABLE_COUNT`] registered table bases. Slot 0 is never a legal
    /// table address, so a registered-but-null entry (upload skipped) fails
    /// here, not at the kernel.
    fn check(&self) -> Result<()> {
        self.check_snapshot()?;
        ensure!(
            self.table_dev.len() == ATTN_TABLE_COUNT,
            "fused attn: {} table_dev entries, expected {ATTN_TABLE_COUNT}",
            self.table_dev.len()
        );
        for (i, p) in self.table_dev.iter().enumerate() {
            ensure!(
                *p != 0,
                "fused attn: device table {i} ({}) was never uploaded (null)",
                fused_attn_table_name(i)
            );
        }
        Ok(())
    }

    /// Host content of table `i` (what gets `memcpy_htod`-ed).
    ///
    /// COMPOSITION GUARD (K02, zero-triggered): every arm below indexes a bank
    /// by an ordinal derived from a layer count (`qsa_idx_of`, `gdn_idx_of`),
    /// so a short or half-installed snapshot reached `panic!`/`unreachable!`
    /// inside the actor thread instead of returning an `Err`. The snapshot
    /// contract is re-checked on every read of the global registry: it was
    /// already validated at install, so this cannot fire on a lawful snapshot.
    fn table_words(&self, i: usize) -> Result<Vec<u64>> {
        ensure!(
            i < ATTN_TABLE_COUNT,
            "fused attn: table id {i} is outside 0..{ATTN_TABLE_COUNT}"
        );
        self.check_snapshot()?;
        Ok(match i {
            T_GDN_QKV => self.gdn_qkv.clone(),
            T_GDN_QKV_S => self.gdn_qkv_s.clone(),
            T_GDN_Z => self.gdn_z.clone(),
            T_GDN_Z_S => self.gdn_z_s.clone(),
            T_GDN_ALPHA => self.gdn_alpha.clone(),
            T_GDN_ALPHA_S => self.gdn_alpha_s.clone(),
            T_GDN_BETA => self.gdn_beta.clone(),
            T_GDN_BETA_S => self.gdn_beta_s.clone(),
            T_GDN_GAMMA => self.d_gdn_gamma.clone(),
            T_QSA_K => Self::by_layer(&self.qsa_k),
            T_QSA_K_S => Self::by_layer(&self.qsa_k_s),
            T_QSA_V => Self::by_layer(&self.qsa_v),
            T_QSA_V_S => Self::by_layer(&self.qsa_v_s),
            T_Q_NORM => self.d_q_norm.clone(),
            T_K_NORM => self.d_k_norm.clone(),
            // Byte-cache windows: the host built these with `slice()`
            // (:8748-8751); the element type is u8, so a slice offset in
            // elements is a byte offset exactly.
            T_KCODE => self.window(self.d_kcode, self.kv_pos * 512),
            T_KSCALE => self.window(self.d_kscale, self.kv_pos * 4),
            T_VCODE => self.window(self.d_vcode, self.kv_pos * 256),
            T_VSCALE => self.window(self.d_vscale, self.kv_pos * 32),
            T_OP_W => Self::out_proj_bank(&self.qsa_o, &self.gdn_out),
            T_OP_S => Self::out_proj_bank(&self.qsa_o_s, &self.gdn_out_s),
            T_OP_X => {
                // f32[2560] input, layer kind selects the buffer (attn_stages
                // :8805 QSA / gdn_cert :8921 GDN).
                let one = vec![self.d_qsa_attn; QSA_TABLE_LEN];
                let other = vec![self.d_gdn_out; GDN_TABLE_LEN];
                Self::out_proj_bank(&one, &other)
            }
            _ => {
                return Err(anyhow!(
                    "fused attn: table id {i} lies inside 0..{ATTN_TABLE_COUNT} \
                     but has no content builder arm"
                ));
            }
        })
    }

    /// A `q_idx` bank expanded to a 48-word table keyed by `l`: entry `l` holds
    /// `bank[(l+1)/4 - 1]` on QSA layers and 0 elsewhere (never read — the
    /// stage returns early on GDN layers).
    fn by_layer(bank: &[u64]) -> Vec<u64> {
        let mut t = vec![0u64; LAYERS];
        for l in 0..LAYERS {
            if is_qsa_layer(l) {
                t[l] = bank[qsa_idx_of(l)];
            }
        }
        t
    }

    /// A table keyed by `l` that BOTH layer kinds read: the QSA row comes from
    /// the 12-entry bank, the GDN row from the 36-entry bank (`l % 4 == 3` is
    /// the same test as `(l+1) % 4 == 0`, as the out_proj ARG PLAN spells it).
    fn out_proj_bank(qsa: &[u64], gdn: &[u64]) -> Vec<u64> {
        let mut t = vec![0u64; LAYERS];
        for l in 0..LAYERS {
            t[l] = if is_qsa_layer(l) {
                qsa[qsa_idx_of(l)]
            } else {
                gdn[gdn_idx_of(l)]
            };
        }
        t
    }

    /// The 12 per-QSA-layer window bases `base + i*stride_bytes` (:8748-8751).
    fn window(&self, base: u64, stride: u64) -> Vec<u64> {
        (0..QSA_TABLE_LEN)
            .map(|i| base + i as u64 * stride)
            .collect()
    }

    /// The five GDN windows' operands, in the keying [`crate::fused_args_gdn`]
    /// expects: the nine `u64[36]` bank BASES (table ids 0..=8), which are slot
    /// values and therefore travel as device addresses, plus this snapshot's
    /// scalars. Only legal after [`FusedAttnSources::check`], which pins
    /// `table_dev` to [`ATTN_TABLE_COUNT`] non-null entries.
    pub(crate) fn gdn_ops(&self) -> GdnFusedOperands {
        GdnFusedOperands {
            gdn_qkv_table: self.table_dev[T_GDN_QKV],
            gdn_qkv_s_table: self.table_dev[T_GDN_QKV_S],
            gdn_z_table: self.table_dev[T_GDN_Z],
            gdn_z_s_table: self.table_dev[T_GDN_Z_S],
            gdn_alpha_table: self.table_dev[T_GDN_ALPHA],
            gdn_alpha_s_table: self.table_dev[T_GDN_ALPHA_S],
            gdn_beta_table: self.table_dev[T_GDN_BETA],
            gdn_beta_s_table: self.table_dev[T_GDN_BETA_S],
            d_qkv: self.d_qkv,
            d_z: self.d_z,
            d_alpha: self.d_alpha,
            d_beta: self.d_beta,
            d_cur: self.d_cur,
            d_a_log: self.d_a_log,
            d_dt_bias: self.d_dt_bias,
            d_decay: self.d_decay,
            d_beta_s: self.d_beta_s,
            d_gdn_ctr: self.d_gdn_ctr,
            d_gdn_tmp: self.d_gdn_tmp,
            d_gdn_state: self.d_gdn_state,
            d_gdn_out: self.d_gdn_out,
            d_gdn_gamma_table: self.table_dev[T_GDN_GAMMA],
            d_gdn_fused_ctr: self.d_gdn_fused_ctr,
            d_gdn_hist: self.d_gdn_hist,
        }
    }

    /// The four QSA windows' operands. Table ids are the same tables in the
    /// same order: my ids [`T_QSA_K`]..=[`T_OP_X`] (9..=21) map 1:1 onto
    /// `crate::fused_args_qsa`'s 0..=12, so the packed upload this module owns
    /// serves both and the slot values are the identical `table_dev` entries.
    pub(crate) fn qsa_ops(&self, ctx: FusedAttnHostCtx) -> QsaFusedOperands {
        let mut table_dev = [0u64; crate::fused_args_qsa::QSA_TABLE_COUNT];
        for (i, id) in (T_QSA_K..=T_OP_X).enumerate() {
            table_dev[i] = self.table_dev[id];
        }
        QsaFusedOperands {
            kv8: ctx.kv8,
            aks_qsa_kv: ctx.aks_qsa_kv,
            kv_pos: self.kv_pos,
            cslot: ctx.cslot as u64,
            pagetbl: ctx.pagetbl_dev,
            max_pages: ctx.max_pages_per_sess as u64,
            agents: ctx.agents as u64,
            d_cur: self.d_cur,
            d_qfull: self.d_qfull,
            d_kv: self.d_kv,
            d_vv: self.d_vv,
            d_kstage: self.d_kstage,
            d_qnormed: self.d_qnormed,
            d_tokpos: self.d_tokpos,
            d_qsa_attn: self.d_qsa_attn,
            d_attn_out: self.d_attn_out,
            d_kcode: self.d_kcode,
            d_kscale: self.d_kscale,
            d_vcode: self.d_vcode,
            d_vscale: self.d_vscale,
            qsa_k: self.qsa_k.clone(),
            qsa_k_s: self.qsa_k_s.clone(),
            qsa_v: self.qsa_v.clone(),
            qsa_v_s: self.qsa_v_s.clone(),
            q_norm: self.d_q_norm.clone(),
            k_norm: self.d_k_norm.clone(),
            qsa_o: self.qsa_o.clone(),
            qsa_o_s: self.qsa_o_s.clone(),
            gdn_out: self.gdn_out.clone(),
            gdn_out_s: self.gdn_out_s.clone(),
            d_gdn_out: self.d_gdn_out,
            d_partials: self.d_partials,
            d_qsa_ctr: self.d_qsa_ctr,
            table_dev,
        }
    }
}

// ---------------------------------------------------------------------------
// Global operand registry
//
// COMPOSITION GUARD (K02): both statics are process-global and the composed
// path reads them from several call sites per token (base 973 + draft 82
// boundaries in ONE process). Every access is now poison-tolerant
// (`unwrap_or_else(|e| e.into_inner())`) so a panic anywhere while holding the
// lock — including a panicking test — degrades to an `Err` from the ports below
// instead of a permanent panic cascade on the actor thread. This is safe only
// because each port re-validates what it reads: `set_fused_attn_sources` checks
// `check_snapshot` before storing, `fill_fused_args_attn` re-runs `check()`, and
// `fused_attn_host_ctx` re-runs `ctx.check()`, so a torn value can never reach a
// blob. The `#[cfg(test)] REGISTRY` mutex that isolates the registry tests is
// untouched.
// ---------------------------------------------------------------------------

static SOURCES: std::sync::Mutex<Option<FusedAttnSources>> = std::sync::Mutex::new(None);

/// Install (or replace) the attention-half operand snapshot. Takes NO engine or
/// model reference — the caller resolves every device address itself — so the
/// slice-1 orchestrator can build a [`FusedAttnSources`] from the model in hand
/// and call this immediately after `build_mega`, before the pointer tables
/// exist. The snapshot contract ([`FusedAttnSources::check_snapshot`]) is
/// validated here; `table_dev` is normalized to [`ATTN_TABLE_COUNT`] nulls and
/// filled later by [`set_fused_attn_table_dev`]. Only after all 22 registrations
/// does [`fill_fused_args_attn`] accept the snapshot.
pub(crate) fn set_fused_attn_sources(mut src: FusedAttnSources) -> Result<()> {
    src.check_snapshot()?;
    if src.table_dev.len() != ATTN_TABLE_COUNT {
        src.table_dev = vec![0u64; ATTN_TABLE_COUNT];
    }
    *SOURCES.lock().unwrap_or_else(|e| e.into_inner()) = Some(src);
    Ok(())
}

/// Record the device base address of table `id` after uploading it.
pub(crate) fn set_fused_attn_table_dev(id: usize, dev_ptr: u64) -> Result<()> {
    ensure!(id < ATTN_TABLE_COUNT, "attn table id {id} out of range");
    ensure!(
        dev_ptr != 0,
        "attn table {id} ({}) upload returned null",
        fused_attn_table_name(id)
    );
    let mut g = SOURCES.lock().unwrap_or_else(|e| e.into_inner());
    let src = g
        .as_mut()
        .ok_or_else(|| anyhow!("fused attn sources are not installed yet"))?;
    src.table_dev[id] = dev_ptr;
    Ok(())
}

/// The device base of table `id`, as recorded by [`set_fused_attn_table_dev`].
///
/// WAVE12B rows P-gdn, P-qsa and P-attn each filed the same NEEDS-LEAD: the
/// boot-uploaded `u64[ATTN_TABLE_COUNT]` bank's own base is reachable only as
/// the `attn_tables` local at `native_engine.rs:14170`, so a per-chunk producer
/// had no lawful way to name a table operand and left it 0. Reading it out of
/// the snapshot is the alternative to a second upload, which would be a second
/// source of truth for the same bank. A table that was never registered returns
/// `Err`, not 0: 0 is the carrier value that means "no producer" and the fills
/// refuse it, so a silent 0 here would move the refusal to the device instead
/// of naming the missing registration here.
pub(crate) fn fused_attn_table_dev(id: usize) -> Result<u64> {
    ensure!(id < ATTN_TABLE_COUNT, "attn table id {id} out of range");
    let g = SOURCES.lock().unwrap_or_else(|e| e.into_inner());
    let src = g
        .as_ref()
        .ok_or_else(|| anyhow!("fused attn sources are not installed yet"))?;
    let p = src.table_dev[id];
    ensure!(
        p != 0,
        "attn table {id} ({}) has no device base: `set_fused_attn_table_dev` never ran for it",
        fused_attn_table_name(id)
    );
    Ok(p)
}

/// The installed sources (clone), or an error explaining what the orchestrator
/// skipped.
fn installed() -> Result<FusedAttnSources> {
    SOURCES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .ok_or_else(|| anyhow!("fused args attn: no operand sources installed — the orchestrator must call set_fused_attn_sources() (and upload the {ATTN_TABLE_COUNT} pointer tables) before building the blob"))
}

// ---------------------------------------------------------------------------
// Host context the blob cannot describe (slice-41 hazard B + the QSA gate)
// ---------------------------------------------------------------------------

/// The pieces of host context [`fill_fused_args_attn`] must know but that a
/// [`FusedAttnSources`] field cannot carry: slice 15's
/// `native_engine.rs:8091` builds that struct with an exhaustive literal, so
/// adding a field there would be a compile error in a file this slice does not
/// own. There is no default profile here any more: `HOST_CTX` starts UNDECLARED
/// (see [`HOST_CTX_UNDECLARED`]), so a caller that never reaches
/// `set_fused_attn_host_ctx` is refused at boot by [`fused_attn_host_ctx`]
/// instead of silently inheriting the decode session `attn_stages`/`gdn_cert`
/// pass. A caller that is NOT in that profile must say so here and gets an error
/// either way — but now a caller that says nothing gets one too, rather than a
/// blob that quietly describes the wrong session / the un-ported f32 cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FusedAttnHostCtx {
    /// `model.kv8` — the K8V4 byte cache is installed. Slots 776..779 are byte
    /// cache windows and stage 12's ported trio is K8V4-only.
    pub(crate) kv8: bool,
    /// `env_qsa_kv()` — `AKS_QSA_KV=1`, i.e. the mega stage order.
    pub(crate) aks_qsa_kv: bool,
    /// Session slot index (`0..agents`) whose descriptors are described.
    pub(crate) session: usize,
    /// Total resident session slots (`model.agents >= 1`).
    pub(crate) agents: usize,
    /// Per-session KV window stride/bound (`model.backing_cslot`).
    pub(crate) cslot: usize,
    /// Device pointer to `d_kv_page_table: u32[agents][max_pages_per_sess]`, or `0` for segmented mode.
    pub(crate) pagetbl_dev: u64,
    /// Stride in `u32` elements per session in `d_kv_page_table` (e.g. `2048`), or `0` for segmented mode.
    pub(crate) max_pages_per_sess: usize,
}

impl FusedAttnHostCtx {
    /// Why this context cannot build the attention blob; `None` == admissible.
    pub(crate) const fn check(self) -> Option<&'static str> {
        if !crate::fused_args_qsa::kv8_mega_admitted(self.kv8, self.aks_qsa_kv) {
            return Some(
                "fused attn: the blob describes the K8V4 byte cache \
                 (model.kv8 && AKS_QSA_KV=1) and stage 12/13/14 have no f32-cache \
                 body; boot is refused by build_fused for any other profile",
            );
        }
        if self.agents == 0 || self.session >= self.agents {
            return Some(
                "fused attn: session index >= model.agents (or agents == 0) — \
                 cannot index d_kv_page_table or session KV window",
            );
        }
        if self.cslot == 0 {
            return Some("fused attn: per-session KV window cslot is 0");
        }
        if self.pagetbl_dev != 0
            && (self.max_pages_per_sess == 0 || self.max_pages_per_sess * 512 < self.cslot)
        {
            return Some(
                "fused attn: paged KV enabled (pagetbl_dev != 0) but max_pages_per_sess * 512 < cslot",
            );
        }
        None
    }
}

/// UNDECLARED — the boot sentinel that replaces the old baked decode literal.
/// `HOST_CTX` used to be initialised with `kv8: true, aks_qsa_kv: true`, i.e.
/// exactly the one profile `check()`'s `kv8_mega_admitted` arm admits, so on the
/// served path that profile refusal was unreachable: the attention blob
/// described a K8V4 + `AKS_QSA_KV=1` `sess[0]` decode session whether the real
/// `model.kv8` and the `AKS_QSA_KV` read agreed with it or not. Both flags now
/// start off — the value `check()` refuses — and [`fused_attn_host_ctx`] turns
/// that into a named boot refusal, so the flags must be carried in by a caller.
const HOST_CTX_UNDECLARED: FusedAttnHostCtx = FusedAttnHostCtx {
    kv8: false,
    aks_qsa_kv: false,
    session: 0,
    agents: 0,
    cslot: 0,
    pagetbl_dev: 0,
    max_pages_per_sess: 0,
};

static HOST_CTX: std::sync::Mutex<FusedAttnHostCtx> = std::sync::Mutex::new(HOST_CTX_UNDECLARED);

/// Declare the host context. Refuses (and changes nothing) when the profile is
/// not the one the ported stages can represent.
pub(crate) fn set_fused_attn_host_ctx(ctx: FusedAttnHostCtx) -> Result<()> {
    if let Some(reason) = ctx.check() {
        return Err(anyhow!(reason));
    }
    *HOST_CTX.lock().unwrap_or_else(|e| e.into_inner()) = ctx;
    Ok(())
}

/// The current host context, re-checked: a context set before some other code
/// invalidated it still refuses to build.
pub(crate) fn fused_attn_host_ctx() -> Result<FusedAttnHostCtx> {
    let ctx = *HOST_CTX.lock().unwrap_or_else(|e| e.into_inner());
    // LADDER GUARD tag=AKS_FUSED_HOST_CTX_BOOT site=fused_attn_host_ctx_undeclared
    // verdict=REFUSE arm=BOOT — the named refusal that replaces the deleted
    // baked-in HOST_CTX decode literal: an undeclared host context is no longer
    // indistinguishable from the served decode profile.
    ensure!(
        ctx != HOST_CTX_UNDECLARED,
        "AKS_FUSED=1 refuses BOOT: no fused attention host context has been \
         declared (HOST_CTX_UNDECLARED). The static default used to bake kv8=true \
         and aks_qsa_kv=true, which made the kv8_mega_admitted profile refusal in \
         FusedAttnHostCtx::check unreachable on the served path, because \
         `model.kv8` and the `AKS_QSA_KV` read were never carried here. Set them: \
         call set_fused_attn_host_ctx with the real profile (session 0). Missing \
         producer: that boot-time declaration — there is no unfused attn stage \
         left to keep, so an undeclared profile has no route to fall back to."
    );
    // An explicit declaration is still re-checked, never trusted.
    if let Some(reason) = ctx.check() {
        return Err(anyhow!(reason));
    }
    Ok(ctx)
}

/// Slice-41 hazard A, host-side: stages 6 and 7 (`fused_st_gdn_conv.rs`,
/// `fused_st_gdn_hist.rs`) have NO `(l+1)%4 == 0` self-gate — both headers say
/// the gate belongs to the caller. Calling either with a QSA layer would read
/// `wt[l*WT_STRIDE + WT_GDN_CONV_ROW]`, a cell `build_mega` only fills on GDN
/// rows, i.e. a null weight pointer. This module cannot gate a launch, so this
/// is the refusal for the lead to call at any per-layer launch site; the kernel
/// side needs the early return (slice 21).
pub(crate) fn check_gdn_stage_layer_gate(l: usize) -> Result<()> {
    ensure!(
        l < LAYERS,
        "fused attn: layer {l} is outside 0..{LAYERS}, so neither the wt row \
         nor the gdn ordinal can be resolved"
    );
    ensure!(
        !is_qsa_layer(l),
        "fused attn: layer {l} is a QSA layer ((l+1)%4 == 0, q_idx {}), which \
         has NO gdn ordinal and leaves wt[{l}*{WT_STRIDE}+{WT_GDN_CONV_ROW}] = 0 \
         — stages 6/7 do not self-gate, so they must not be launched for it",
        qsa_idx_of(l)
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Slot writes
// ---------------------------------------------------------------------------

/// Write `val` to `off` inside stage `sid`'s 64-slot window, REFUSING (in a
/// release build, not only under `debug_assertions`) any write that could leave
/// that window (`fused.rs:41`: no two stages may collide) or cross
/// [`BASE_REGION_WORDS`] into the drafter windows the composed blob carries.
///
/// COMPOSITION GUARD (K02, zero-triggered): the base program and the draft
/// program are one 6144-word blob, so a runaway base write is a silent
/// mis-argument for 82 draft boundaries, not a visible fault. The checks that
/// used to be `debug_assert!` — compiled out of exactly the release build the
/// served path runs — are now `ensure!`, and the write is fallible.
#[inline]
fn put(blob: &mut [u64], sid: u32, off: usize, val: u64) -> Result<()> {
    ensure!(
        (sid as usize) < S_MAX,
        "fused attn: stage id {sid} is outside 0..{S_MAX}"
    );
    ensure!(
        off < ARG_STRIDE,
        "fused attn: stage {sid}: slot offset {off} exceeds ARG_STRIDE {ARG_STRIDE}"
    );
    let i = sid as usize * ARG_STRIDE + off;
    ensure!(
        i >= sid as usize * ARG_STRIDE && i < (sid as usize + 1) * ARG_STRIDE,
        "fused attn: stage {sid} slot {off}: write leaves its window ({i})"
    );
    ensure!(
        i < blob.len(),
        "fused attn: stage {sid} slot {off}: write leaves the blob ({}/{} words)",
        i,
        blob.len()
    );
    blob[i] = val;
    Ok(())
}

// `put_table` is gone with the inline fills: writing table `id`'s base into
// `TABLE_META[id]`'s slot is now the delegates' job (`fused_args_gdn::set`,
// `fused_args_qsa::put_table`), driven by the `table_dev` values this module
// still registers. `fused_attn_table_slot` remains the map the orchestrator and
// the tests read.

/// Fill the attention-half windows of a host args blob. Pure: no CUDA call, no
/// allocation of device memory — `blob` must be at least [`FULL_BLOB_WORDS`]
/// words (both delegated fills are written against the frozen whole blob) and
/// is expected to be zero-initialized by the caller (the FFN-half agent owns
/// the other windows).
///
/// The nine windows owned by `fused_args_gdn` (5..=9) and `fused_args_qsa`
/// (10, 11, 12, 15) are handed over untouched; only `S_ATTN_PART` and
/// `S_ATTN_MERGE` are still written here, and the post-conditions re-check the
/// delegated words this module can still prove.
pub(crate) fn fill_fused_args_attn(src: &FusedAttnSources, blob: &mut [u64]) -> Result<()> {
    // 1. the snapshot contract: banks, scalars, kv_pos, all 22 table bases.
    src.check()?;
    // 2. slice-41 hazard B — the blob can only describe the session the `dt`
    //    banks pin (hazard A is re-checked in step 6, after the fill).
    let ctx = fused_attn_host_ctx()?;
    ensure!(
        blob.len() >= FULL_BLOB_WORDS,
        "fused args attn: blob is {} words, needs {FULL_BLOB_WORDS} \
         (D_MAX*ARG_STRIDE): the gdn and qsa fills take the whole frozen blob",
        blob.len(),
    );

    // 3. the operands, re-keyed for the two owners. Both are checked HERE, so
    //    neither delegate can reach its panic/debug-assert path:
    //    `fill_fused_args_gdn` debug-asserts `missing_operands` and
    //    `fill_fused_args_qsa` PANICS on a failed `check()`, and a release
    //    build must get an `Err` instead.
    let gdn = src.gdn_ops();
    let missing = gdn.missing_operands();
    ensure!(
        missing.is_empty(),
        "fused attn: refusing to delegate to fused_args_gdn, its operand(s) \
         {missing:?} are still zero"
    );
    let qsa = src.qsa_ops(ctx);
    if let Some(reason) = crate::fused_args_qsa::qsa_fused_operand_error(&qsa) {
        return Err(anyhow!(reason));
    }
    // COMPOSITION GATE (W07): K05's `qsa_ports_composable` was landed but never
    // called, because pre-merge the GDN half of the merged stage-15 rows is
    // legitimately absent. This IS the merge — the one call site that holds both
    // halves and hands them to the composed launch — so the compose-only
    // invariants (a bank row a kernel dereferences as null, two tables sharing
    // one packed-upload base, `gdn_out` not wired so slots 960..962 read 0 on 36
    // of 48 layers) are refused HERE rather than baked into the 1055-boundary
    // program. Zero-triggered on a lawful snapshot: `test_src()` passes it, and
    // the served install (`native_engine.rs`, `gdn_out: bank8(&model.cm.gdn_out)`
    // = 36 non-null rows, 22 tables from ONE packed upload at distinct offsets)
    // is the case the lead must confirm on the first composed boot.
    if let Some(reason) = crate::fused_args_qsa::qsa_ports_composable(&qsa) {
        return Err(anyhow!(
            "fused attn: refusing to compose the QSA ports at the merge — {reason}"
        ));
    }

    // 4. the delegated fills. `split_at_mut` + `try_into` is a VIEW of the
    //    caller's memory, not a copy, so what lands on the device is exactly
    //    what the owners write — and their own `set`/`put` helpers cannot leave
    //    a stage window (proved on a sentinel-filled blob by
    //    `tests::no_write_crosses_a_sid_boundary_or_the_base_region`).
    // COMPOSITION GUARD (W07, release-live): the composed launch shares ONE
    // 6144-word mirror, and `bind_fused_draft_windows` can bind the drafter
    // windows BEFORE the decode leg re-fills this half (native_engine.rs runs
    // the draft bind between `build` and the single `upload`, and again per
    // round). Both delegates take `[u64; FULL_BLOB_WORDS]`, i.e. they can
    // address words 4096..6144, so snapshot the drafter region here and
    // re-check it after they have run: a base write there silently
    // mis-arguments the 82 draft boundaries instead of faulting. Zero-triggered
    // on the lawful path, and it costs one 16 KiB host copy per fill.
    let mut draft_guard = [0u64; DRAFT_REGION_WORDS];
    draft_guard.copy_from_slice(&blob[BASE_REGION_WORDS..FULL_BLOB_WORDS]);
    let (full, _drafter) = blob.split_at_mut(FULL_BLOB_WORDS);
    let full: &mut [u64; FULL_BLOB_WORDS] = full
        .try_into()
        .map_err(|_| anyhow!("fused attn: {FULL_BLOB_WORDS}-word view failed"))?;
    fused_args_gdn::fill_fused_args_gdn(full, &gdn);
    fused_args_qsa::fill_fused_args_qsa(full, &qsa);

    // ---- S_ATTN_PART = 13, slots 832..837 ------------------------------
    // 832 = pool_pos (paged) or kv_pos = backing_cslot * agents (segmented).
    // 833 stays 0 (retired AP_CSLOT_HI).
    // 834..837 = AP_CSLOT, AP_PAGETBL, AP_MAX_PAGES, AP_AGENTS.
    // `si` travels per token via `d_tokpos[3]`, so the decode blob remains static
    // across all sessions 0..agents with zero re-upload or re-capture.
    if ctx.pagetbl_dev == 0 {
        ensure!(
            src.kv_pos >= (ctx.agents as u64).saturating_mul(ctx.cslot as u64),
            "fused attn: segmented kv_pos {} < agents ({}) * cslot ({})",
            src.kv_pos,
            ctx.agents,
            ctx.cslot
        );
    } else {
        ensure!(
            src.kv_pos.is_multiple_of(512),
            "fused attn: paged pool_pos {} must be a multiple of KV_PAGE_TOKENS (512)",
            src.kv_pos
        );
    }
    put(blob, S_ATTN_PART, AP_MAXP, src.kv_pos)?;
    put(blob, S_ATTN_PART, AP_CSLOT_HI, 0)?;
    put(blob, S_ATTN_PART, AP_CSLOT, ctx.cslot as u64)?;
    put(blob, S_ATTN_PART, AP_PAGETBL, ctx.pagetbl_dev)?;
    put(blob, S_ATTN_PART, AP_MAX_PAGES, ctx.max_pages_per_sess as u64)?;
    put(blob, S_ATTN_PART, AP_AGENTS, ctx.agents as u64)?;
    for o in (AP_LAST + 1)..ARG_STRIDE {
        put(blob, S_ATTN_PART, o, 0)?;
    }

    // ---- S_ATTN_MERGE = 14 (896..959): no operands ---------------------
    // Every buffer arrives through cx.dt (MG_D_TOKPOS, MG_D_QFULL, MG_D_QSA_ATTN,
    // MG_D_ATTN_PART/PARTM/PARTL = dt[80..82]); `l` is a gate only
    // (fused_st_attn_merge.rs's ARG PLAN: "slots 896..960 stay untouched").
    for o in 0..ARG_STRIDE {
        put(blob, S_ATTN_MERGE, o, 0)?;
    }

    // COMPOSITION GUARD (W07, release-live): neither this module nor either
    // delegate may have touched one drafter word, whichever leg bound them
    // first. `put` cannot reach SID >= {S_MAX} by construction, so a failure
    // here can only come from a delegate whose own window guard drifted.
    let first_draft_sid = BASE_REGION_WORDS / ARG_STRIDE;
    ensure!(
        draft_guard[..] == blob[BASE_REGION_WORDS..FULL_BLOB_WORDS],
        "fused attn: COMPOSITION GUARD W07 — the base leg wrote into the drafter \
         windows of the composed blob (region = SIDs {first_draft_sid}..{D_MAX} of \
         the frozen {FULL_BLOB_WORDS}-word mirror); the draft leg binds those words \
         and a silent overwrite mis-arguments the 82 draft boundaries",
    );

    // 6. post-conditions. Both S_GDN_CONV and S_GDN_HIST self-gate
    //    `(l + 1) % 4 == 0` and read slot 384/448 (`d_gdn_hist`); verify the
    //    host layer gate accepts all 36 GDN layers.
    for l in 0..LAYERS {
        if !is_qsa_layer(l) {
            check_gdn_stage_layer_gate(l)?;
        }
    }
    Ok(())
}

// SLICE-11 DELEGATION — the inline fills that used to live here (the five GDN
// windows 5..=9 and the four QSA windows 10/11/12/15, with their `put_table`
// loops) are DELETED. Immediately before the deletion they were run against
// the delegated path on the same snapshot and the same sentinel-dirty
// 6144-word blob: 6144 words compared, 0 differing words, and the delegated
// path wrote exactly the 704 words of stages 5..=15 (72 operands + 632 zeros).

impl NativeEngine {
    /// Build the ATTENTION half of the fused decode argument blob (base windows
    /// `S_MAX = 37` stages x 64 words = 2368; the orchestrator's blob is the
    /// frozen 6144-word allocation) — the operands of stages 5..15 as the
    /// ported kernels read them. `self` is intentionally unused: the builder
    /// reads only the installed snapshot, so no engine reference is needed at
    /// fill time.
    ///
    /// `unsafe` because the blob is a captured graph operand: the caller owns
    /// the device buffer it will be copied into and must not mutate these
    /// windows while a replay is in flight. The function itself only touches
    /// host memory.
    ///
    /// Preconditions, enforced by [`FusedAttnSources::check`] through
    /// [`fill_fused_args_attn`]:
    ///   * [`set_fused_attn_sources`] was called with the model's device
    ///     addresses and the natural-order weight banks;
    ///   * all [`ATTN_TABLE_COUNT`] pointer tables were uploaded — one
    ///     allocation of the [`fused_attn_table_image`] ([`ATTN_TABLE_TOTAL_WORDS`]
    ///     words) via `graph_cache::alloc_zeros::<u64>` + `stream.memcpy_htod`,
    ///     exactly like `build_mega`'s `wt` at :8437 — and each table's base
    ///     registered with [`set_fused_attn_table_dev`].
    ///
    /// Only the windows of stages 5,6,7,8,9,10,11,12,13,14,15 are written; the
    /// FFN/embed/head stages belong to the other builder.
    pub(crate) unsafe fn build_fused_args_attn(&self, blob: &mut [u64]) -> Result<()> {
        let src = installed()?;
        fill_fused_args_attn(&src, blob)
    }
}

// ---------------------------------------------------------------------------
// PF13 — the w-row PREFILL attention operands (BRIEF-P1 2.4 window table,
// `P_ATTN_PART = 51`, `P_ATTN_MERGE = 52`; the `run_pre` twins of
// `fused_st_attn_part.rs` / `fused_st_attn_merge.rs`).
//
// The prefill lane does not reuse the decode windows: `fill_fused_args_attn`
// above writes the m=1 operands into slots 832/833 and leaves 896..959 zero,
// and those words are read by the decode program's `run`. The prefill program
// is its own entry (`fused_prefill`, BRIEF-P1 2.2) on its own SID band, so it
// gets its own words here. Nothing in this block moves a decode word.
// ---------------------------------------------------------------------------

/// Lower / upper bound of the prefill SID band `[37, 64)` (BRIEF-P1 2.4).
/// `S_MAX = 37` and `D_BASE = 64` are frozen; these 27 windows are the
/// headroom `fused.rs:1052-1053` already documents as unallocated, and
/// `put_pre` is the ONLY writer allowed to address them (`put` refuses
/// `sid >= S_MAX` by construction, which is why a second bounds-checker
/// exists here rather than a relaxed flag on the first).
const P_BAND_LO: usize = 37;
const P_BAND_HI: usize = 64;
/// `super::fused::P_ATTN_PART` / `P_ATTN_MERGE` (BRIEF-P1 2.4). The engine
/// crate does not link rustgpu, so -- exactly as `S_ATTN_PART = 13` above --
/// the id is mirrored here and pinned by the two asserts in
/// [`tests::pf13_prefill_window_geometry_is_pinned_to_brief_2_4`].
pub(crate) const P_ATTN_PART: u32 = 51;
pub(crate) const P_ATTN_MERGE: u32 = 52;

/// Padded prefill width, mirroring `fused_st_attn_part::PRE_W`. A width the
/// device was not compiled for is a refusal, never a row loop, so the host
/// says so first.
pub(crate) const PRE_W: usize = 16;
/// Maximum Wide-`W` prefill chunk width (`WIDE_W_ABI_CONTRACT.md` §2.1).
pub(crate) const PRE_W_MAX: usize = 2048;
/// (head, chunk) slots in `d_attn_part` (`native_engine.rs` allocates
/// `24 * 1024 * 256` f32 = `24.00 MiB` per P406-F3 / CR-2).
pub(crate) const PART_HEAD_CHUNK_SLOTS: usize = 24 * 1024;
/// Maximum split-K count the partial bank can pay for at the compiled width:
/// `24 * 1024 / (PRE_W * 24)` = 64 at w=16 (16 at w=64, 8 at w=128).
pub(crate) const fn prefill_attn_chunks() -> usize {
    PART_HEAD_CHUNK_SLOTS / (PRE_W * 24)
}
/// Adaptive wave-balanced split-K count for `[0, prefix + rows)` (188 SMs x 2 = 376 CTAs;
/// `62 * 24 = 1,488` vCTAs = `98.9%` 4-wave fill at `PRE_W = 16`).
#[inline]
pub(crate) fn adaptive_prefill_attn_chunks(total_positions: u64) -> u64 {
    let max_chunks = prefill_attn_chunks() as u64;
    let wave_cap = if PRE_W == 16 { max_chunks.min(62) } else { max_chunks };
    total_positions.div_ceil(128).clamp(1, wave_cap.max(1))
}

// Window slot offsets. Both legs must agree on every one of them; the device
// consts are `PP_*` / `PM_*` in the two stage files.
pub(crate) const PP_ROWS_BASE: usize = 0;   // f32* prefill q rows (P_ATTN_PART: rotated b.qsa [T][24][256]; P_ATTN_MERGE: b.qfull [T][24][512] gate half)
pub(crate) const PP_QSTRIDE: usize = 1;     // floats per q row (P_ATTN_PART: 24*256 = 6144; P_ATTN_MERGE: 24*512 = 12288)
pub(crate) const PP_MAXP: usize = 2;        // pool_pos (paged) or kv_pos = backing_cslot * agents (segmented)
pub(crate) const PP_PREFIX: usize = 3;      // committed prefix positions before row 0
pub(crate) const PP_ROWS: usize = 4;        // real chunk length (tail rows masked)
pub(crate) const PP_WIDTH: usize = 5;       // PRE_W, the compiled padding
pub(crate) const PP_CHUNKS: usize = 6;      // chunks_pre
pub(crate) const PP_SICBASE: usize = 7;     // si * backing_cslot (positions; used in segmented mode)
pub(crate) const PP_CSLOT: usize = 8;       // per-session KV window (backing_cslot)
pub(crate) const PP_PAGETBL: usize = 9;     // u32* d_kv_page_table, 0 = segmented
pub(crate) const PP_MAX_PAGES: usize = 10;  // u32 stride per session in d_kv_page_table
pub(crate) const PP_SI: usize = 11;         // active session index si (0..agents)
pub(crate) const PP_AGENTS: usize = 12;     // model.agents
// Wide-W (`WIDE_W_ABI_CONTRACT.md` §2.2) P_ATTN_PART slots (+13..=26):
pub(crate) const PP_QFULL_GATE: usize = 13;
pub(crate) const PP_OUT_E4M3: usize = 14;
pub(crate) const PP_OUT_SC: usize = 15;
pub(crate) const PP_IDX_KCACHE: usize = 16;
pub(crate) const PP_IDX_Q_FP8: usize = 17;
pub(crate) const PP_IDX_SCORES: usize = 18;
pub(crate) const PP_IDX_CAND_A: usize = 19;
pub(crate) const PP_IDX_CAND_B: usize = 20;
pub(crate) const PP_IDX_BLOCK_IDS: usize = 21;
pub(crate) const PP_IDX_COUNTS: usize = 22;
pub(crate) const PP_IDX_KSCALE: usize = 23;
pub(crate) const PP_FLAGS: usize = 24;
pub(crate) const PP_SUB_DONE: usize = 25;
pub(crate) const PP_SUB_GRP: usize = 26;
pub(crate) const PM_OUT_BASE: usize = 2;    // f32* per-row attention out, [T][24][256]
pub(crate) const PM_OUT_STRIDE: usize = 3;  // floats per out row = 24*256 = 6144
pub(crate) const PM_FLAGS: usize = 7;       // Wide-W: bit 0=skip_when_part_fused
/// Words per q row (24 heads x (256 context + 256 gate)) and per out row.
pub(crate) const QFULL_ROW_FLOATS: u64 = 24 * 512;
pub(crate) const QSA_ATTN_ROW_FLOATS: u64 = 24 * 256;

// ---------------------------------------------------------------------------
// W12-E-attn — `P_OUT_PROJ = 53`, the prefill twin of the stage-15 out-proj,
// plus the read-list half of the contract for SIDs 51 / 52 / 53.
//
// `rustgpu/src/kernels/fused_st_out_proj.rs` keys its prefill window as
// `P_BASE = P_OUT_PROJ * ARG_STRIDE` = 53 x 64 = 3392 (the 64 words
// 3392..3456) and declares `P_W` +0, `P_S` +1, `P_X` +2, `P_O` +3, `P_N` +4,
// `P_K` +5, `P_ROWS` +6, `P_XSTRIDE` +7, `P_OSTRIDE` +8, `P_MODE` +9 with
// `P_MODE_NVFP4_NONPERSIST = 1`. Its own `const _: ()` asserts pin the same
// window twice over: `P_OUT_PROJ == 53 && P_BASE == 3392 && P_MODE == 3401`
// ("P_OUT_PROJ is SID 53 ... window 3392..3456") and `P_MODE < P_BASE +
// ARG_STRIDE && P_BASE % ARG_STRIDE == 0` ("the prefill out-proj window may
// not spill into SID 54 (P_HC_NORM)"), and a third pins the tail-masking law
// `PRE_W == 16 && PRE_BAND == 4 && PRE_BANDS == 4`. The mirrors below restate
// those so a HOST-side drift is caught at compile time too, and they are the
// reason this row needs no new device bytes: words 10..63 stay zero because no
// `run_pre` reads them.
// ---------------------------------------------------------------------------
pub(crate) const P_OUT_PROJ: u32 = 53;
pub(crate) const PO_W: usize = 0;       // device u64[48] by l: qsa_o / gdn_out code
pub(crate) const PO_S: usize = 1;       // device u64[48] by l: the matching scales
pub(crate) const PO_X: usize = 2;       // device u64[48] by l: the CHUNK TILE base
pub(crate) const PO_O: usize = 3;       // f32[PREFILL_CHUNK_MAX][2560] out tile
pub(crate) const PO_N: usize = 4;       // 2560 output rows (n)
pub(crate) const PO_K: usize = 5;       // 6144 reduction width (k)
pub(crate) const PO_ROWS: usize = 6;    // real rows in THIS chunk, 1..=PRE_W
pub(crate) const PO_XSTRIDE: usize = 7; // f32 elems per x row; 0 => derive P_K
pub(crate) const PO_OSTRIDE: usize = 8; // f32 elems per o row; 0 => derive P_N
pub(crate) const PO_MODE: usize = 9;    // kernel-family selector, the only ported one
// Wide-W (`WIDE_W_ABI_CONTRACT.md` §2.2) P_OUT_PROJ slots (+10..=11):
pub(crate) const PO_X_E4M3_BANK: usize = 10; // u64[48] dev table -> b.qsa_e4m3 / b.gdn_out_e4m3
pub(crate) const PO_X_SC_BANK: usize = 11;   // u64[48] dev table -> b.qsa_sc / b.gdn_out_sc
/// `fused_st_out_proj::P_MODE_NVFP4_NONPERSIST`. Anything else is a trap: the
/// gate compares the word against this constant, so 0 is not "unset" here.
pub(crate) const P_MODE_NVFP4_NONPERSIST: u64 = 1;
/// The GEMV shape `run_pre` pins (`n != 2560 || kk != 6144` is a refusal), and
/// the row widths it follows: the x tile is one `[PREFILL_CHUNK_MAX][6144]`
/// slab whose row stride is `P_K`, the out tile `[PREFILL_CHUNK_MAX][2560]`.
/// The device lets a stride of 0 mean "derive P_K / P_N" — that is a LEGAL
/// value, not a missing operand — but the row count and the strides travel per
/// chunk, so the explicit widths are installed (6144 % 16 == 0 and
/// 2560 % 4 == 0 are the device's own alignment law).
pub(crate) const OUT_PROJ_N: u64 = 2560;
pub(crate) const OUT_PROJ_K: u64 = 6144;
pub(crate) const PRE_X_STRIDE: u64 = OUT_PROJ_K;
pub(crate) const PRE_O_STRIDE: u64 = OUT_PROJ_N;
/// Depth of the prefill tiles word +2 and word +3 address, mirroring
/// `native_engine.rs`'s `PREFILL_CHUNK_MAX`. A program run is still `PRE_W`
/// rows with the tail MASKED (`PRE_W == 16` rows, real count in `P_ROWS`); the
/// extra depth is what makes a per-row stride lawful instead of an overrun.
pub(crate) const PREFILL_CHUNK_MAX: usize = 128;

const _: () = assert!(P_OUT_PROJ as usize * ARG_STRIDE == 3392);
const _: () = assert!((P_OUT_PROJ as usize + 1) * ARG_STRIDE == 3456);
const _: () = assert!(3392 + PO_MODE == 3401);
const _: () = assert!(PRE_W == 16 && PRE_W <= PREFILL_CHUNK_MAX);
const _: () = assert!(OUT_PROJ_K == 6144 && OUT_PROJ_N == 2560);
const _: () = assert!(PRE_X_STRIDE as usize >= OUT_PROJ_K as usize
    && PRE_O_STRIDE as usize >= OUT_PROJ_N as usize);
const _: () = assert!((PRE_X_STRIDE as usize).is_multiple_of(16) && (PRE_O_STRIDE as usize).is_multiple_of(4));
const _: () = assert!((P_OUT_PROJ as usize) > (P_ATTN_MERGE as usize)
    && (P_OUT_PROJ as usize) < P_BAND_HI);

/// The attention-half prefill operands. Deliberately a SEPARATE struct from
/// [`FusedAttnSources`]: that one is built by a single struct literal in
/// `native_engine.rs` and this row does not own that file, so extending it
/// would be a cross-owner edit. `FusedPrefillAttnOps` is filled by whoever
/// launches `fused_prefill` (PF03/PF04) and validated here, never defaulted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FusedPrefillAttnOps {
    /// `model.qfull.device_ptr()` — f32[PREFILL_CHUNK_MAX][12288], the w-row q
    /// + gate rows read by `P_ATTN_MERGE` (`52`) for the `+256` gate half
    ///
    /// (NOT `d_qfull`, which is the single m=1 row).
    pub(crate) q_rows: u64,
    /// `model.qsa.device_ptr()` (`b.qsa`) — f32[rows][6144]: written with
    /// Q-normed + RoPE-rotated Q rows by `P_QSA_PREP`, read by `P_ATTN_PART`
    /// (`51`) at stride `QSA_ATTN_ROW_FLOATS` (`24 * 256 = 6144`), and then
    /// overwritten with merged gated attention output by `P_ATTN_MERGE` (`52`)
    /// for `P_OUT_PROJ` (`53`), separated by whole-grid `bp!()` barriers in
    /// `prefill_round` (WAVE13-C2b closed).
    pub(crate) out_rows: u64,
    /// Committed prefix positions BEFORE the first row of this chunk: row `r`
    /// attends slots `[0, prefix + r]`, so the prefix is the causal origin and
    /// the only per-chunk-varying number here.
    pub(crate) prefix: u64,
    /// Real rows in this chunk (1..=PRE_W); rows above it run masked.
    pub(crate) rows: u64,
    /// `model.mega.kv_pos` — the per-layer KV window stride in positions, the
    /// same value slot 832 carries for the decode leg.
    pub(crate) kv_pos: u64,
    /// `fused_st_out_proj` word +0: the DEVICE u64[48] per-layer NVFP4
    /// weight-code bank, i.e. `table_dev[T_OP_W]` from the decode-side packed
    /// upload. The stage dereferences `*w_p.add(l)`, so the table base is the
    /// operand — the weights are row-invariant and prefill re-uses the bank
    /// whose entries follow the `l % 4 == 3 -> qsa_o[q_idx] else gdn_out[g]`
    /// mapping ([`FusedAttnSources::out_proj_bank`]).
    pub(crate) out_proj_w_bank: u64,
    /// Word +1: the paired scale bank (`table_dev[T_OP_S]`, same mapping).
    pub(crate) out_proj_s_bank: u64,
    /// Word +2: the DEVICE u64[48] bank of per-layer PREFILL x tile bases —
    /// the chunk tile (`PREFILL_CHUNK_MAX` rows x 6144 f32), NOT the m=1
    /// vectors. [`FusedAttnSources::table_dev`]`[T_OP_X]` is deliberately NOT
    /// reused: it holds `d_qsa_attn` / `d_gdn_out`, single f32[6144] rows, and
    /// pointing 16 rows of a chunk at them would read whatever follows the
    /// allocation. Build the image with [`attn_pre_out_proj_x_bank`] and upload
    /// it; the args layer allocates nothing.
    pub(crate) out_proj_x_bank: u64,
    /// Word +3: f32[PREFILL_CHUNK_MAX][2560] attention-out tile base — the
    /// prefill twin of the decode `d_attn_out` (f32[2560], one row).
    pub(crate) out_proj_o_rows: u64,
    /// `si * backing_cslot` (positions; segmented offset).
    pub(crate) si_cbase: u64,
    /// Per-session KV window (`backing_cslot`).
    pub(crate) cslot: u64,
    /// Device pointer to `d_kv_page_table`, or `0` for segmented mode.
    pub(crate) pagetbl: u64,
    /// Stride in `u32` entries per session in `d_kv_page_table`.
    pub(crate) max_pages: u64,
    /// Session slot index `si` (`0..agents`).
    pub(crate) si: u64,
    /// Resident session slot count `agents >= 1`.
    pub(crate) agents: u64,
    // ---- Wide-W (`WIDE_W_ABI_CONTRACT.md` §2.2, default 0 = legacy path) ---
    pub(crate) pp_qfull_gate: u64,
    pub(crate) pp_out_e4m3: u64,
    pub(crate) pp_out_sc: u64,
    pub(crate) pp_idx_kcache: u64,
    pub(crate) pp_idx_q_fp8: u64,
    pub(crate) pp_idx_scores: u64,
    pub(crate) pp_idx_cand_a: u64,
    pub(crate) pp_idx_cand_b: u64,
    pub(crate) pp_idx_block_ids: u64,
    pub(crate) pp_idx_counts: u64,
    pub(crate) pp_idx_kscale: u64,
    pub(crate) pp_flags: u64,
    pub(crate) pp_sub_done: u64,
    pub(crate) pp_sub_grp: u64,
    pub(crate) pm_flags: u64,
    pub(crate) po_x_e4m3_bank: u64,
    pub(crate) po_x_sc_bank: u64,
}

/// The plain-valued prefill builder (WAVE12 F4): every argument is a `u64`
/// device address or a row count, never a `&NativeModel` and never a CUDA
/// call, so the per-chunk seam in `native_engine.rs` can call it with what it
/// already holds and this file stays free of engine internals. One argument
/// per word the three windows read; the rest (q row width 12288, out row width
/// 6144, `PRE_W`, `chunks_pre`, n, k, the two strides and the mode) are laws
/// of the compiled program and are derived here, not passed in.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attn_pre_operands(
    q_rows: u64,
    out_rows: u64,
    prefix: u64,
    rows: u64,
    kv_pos: u64,
    out_proj_w_bank: u64,
    out_proj_s_bank: u64,
    out_proj_x_bank: u64,
    out_proj_o_rows: u64,
    si: usize,
    cslot: usize,
    agents: usize,
    pagetbl: u64,
    max_pages: usize,
) -> FusedPrefillAttnOps {
    FusedPrefillAttnOps {
        q_rows,
        out_rows,
        prefix,
        rows,
        kv_pos,
        out_proj_w_bank,
        out_proj_s_bank,
        out_proj_x_bank,
        out_proj_o_rows,
        si_cbase: (si.saturating_mul(cslot)) as u64,
        cslot: cslot as u64,
        pagetbl,
        max_pages: max_pages as u64,
        si: si as u64,
        agents: agents as u64,
        pp_qfull_gate: 0,
        pp_out_e4m3: 0,
        pp_out_sc: 0,
        pp_idx_kcache: 0,
        pp_idx_q_fp8: 0,
        pp_idx_scores: 0,
        pp_idx_cand_a: 0,
        pp_idx_cand_b: 0,
        pp_idx_block_ids: 0,
        pp_idx_counts: 0,
        pp_idx_kscale: 0,
        pp_flags: 0,
        pp_sub_done: 0,
        pp_sub_grp: 0,
        pm_flags: 0,
        po_x_e4m3_bank: 0,
        po_x_sc_bank: 0,
    }
}

/// Arm Wide-`W` (`WIDE_W_ABI_CONTRACT.md` §2.2) Lightning Indexer + fused split_k=1
/// epilogue + MXFP8 `P_OUT_PROJ` bank pointers on an existing `FusedPrefillAttnOps`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attn_pre_wide_operands(
    ops: FusedPrefillAttnOps,
    pp_qfull_gate: u64,
    pp_out_e4m3: u64,
    pp_out_sc: u64,
    pp_idx_kcache: u64,
    pp_idx_q_fp8: u64,
    pp_idx_scores: u64,
    pp_idx_cand_a: u64,
    pp_idx_cand_b: u64,
    pp_idx_block_ids: u64,
    pp_idx_counts: u64,
    pp_idx_kscale: u64,
    pp_flags: u64,
    pp_sub_done: u64,
    pp_sub_grp: u64,
    pm_flags: u64,
    po_x_e4m3_bank: u64,
    po_x_sc_bank: u64,
) -> FusedPrefillAttnOps {
    FusedPrefillAttnOps {
        pp_qfull_gate,
        pp_out_e4m3,
        pp_out_sc,
        pp_idx_kcache,
        pp_idx_q_fp8,
        pp_idx_scores,
        pp_idx_cand_a,
        pp_idx_cand_b,
        pp_idx_block_ids,
        pp_idx_counts,
        pp_idx_kscale,
        pp_flags,
        pp_sub_done,
        pp_sub_grp,
        pm_flags,
        po_x_e4m3_bank,
        po_x_sc_bank,
        ..ops
    }
}

/// The 48-entry IMAGE of the prefill x bank, keyed exactly the way
/// `fused_st_out_proj::run_pre` keys its three per-layer tables: layer `l`
/// takes the QSA chunk tile when `l % 4 == 3` (equivalently `(l+1) % 4 == 0`,
/// the predicate both the attn legs and the out-proj arm test) and the GDN
/// chunk tile otherwise. Pure host code; the caller owns the upload
/// (`graph_cache::alloc_zeros::<u64>` + `memcpy_htod`, the same mechanism as
/// [`fused_attn_table_image`]) and hands the base back as
/// [`FusedPrefillAttnOps::out_proj_x_bank`]. A null tile leaves null ENTRIES,
/// which is what the device's REFUSAL 2 traps on — it is never a silent 0 row.
pub(crate) fn attn_pre_out_proj_x_bank(qsa_tile: u64, gdn_tile: u64) -> Vec<u64> {
    let mut t = vec![0u64; LAYERS];
    for (l, slot) in t.iter_mut().enumerate() {
        *slot = if is_qsa_layer(l) { qsa_tile } else { gdn_tile };
    }
    t
}

/// Write `val` to `off` inside PREFILL window `sid`, refusing (release-live)
/// any id outside `[P_BAND_LO, P_BAND_HI)`, any offset past `ARG_STRIDE`, and
/// any word at or past `BASE_REGION_WORDS` — the drafter windows begin there
/// and the prefill band is by construction below it (`63*64+63 = 4095`).
#[inline]
fn put_pre(blob: &mut [u64], sid: u32, off: usize, val: u64) -> Result<()> {
    ensure!(
        (sid as usize) >= P_BAND_LO && (sid as usize) < P_BAND_HI,
        "fused attn prefill: stage id {sid} is outside the prefill band \
         [{P_BAND_LO}, {P_BAND_HI}) (BRIEF-P1 2.4) — D_BASE/S_MAX do not move"
    );
    ensure!(
        off < ARG_STRIDE,
        "fused attn prefill: stage {sid}: slot offset {off} exceeds ARG_STRIDE {ARG_STRIDE}"
    );
    let i = sid as usize * ARG_STRIDE + off;
    ensure!(
        i < blob.len() && i < BASE_REGION_WORDS,
        "fused attn prefill: stage {sid} slot {off}: word {i} leaves the base region \
         (blob is {} words, BASE_REGION_WORDS = {BASE_REGION_WORDS})",
        blob.len()
    );
    blob[i] = val;
    Ok(())
}

/// Install the two prefill attention windows. Pure, and the ONLY thing that
/// can write P_ATTN_PART / P_ATTN_MERGE. A zeroed operand is a REFUSAL here
/// (R7: name the missing composition, never install a zero the device would
/// read as a live window and retire as wired).
pub(crate) fn fill_fused_args_attn_pre(
    ops: &FusedPrefillAttnOps,
    blob: &mut [u64],
) -> Result<()> {
    ensure!(
        blob.len() >= FULL_BLOB_WORDS,
        "fused attn prefill: blob is {} words, needs {FULL_BLOB_WORDS}",
        blob.len()
    );
    ensure!(
        ops.q_rows != 0,
        "fused attn prefill: P_ATTN_PART slot {PP_ROWS_BASE} has no q-row base — \
         the w-row attention stage needs `model.qfull` (f32[T][12288]); the decode \
         `d_qfull` (f32[12288], dt[9]) cannot serve it and no per-row loop is a \
         substitute (P0-C2: 455 GB of prefix re-reads per 16-row chunk)"
    );
    ensure!(
        ops.out_rows != 0,
        "fused attn prefill: P_ATTN_MERGE slot {PM_OUT_BASE} has no out-row base — \
         the merged per-row attention rows are the prefill lane's `qsa` window \
         (f32[T][6144]); `d_qsa_attn` (dt[13], f32[6144]) is the m=1 single row"
    );
    ensure!(
        ops.kv_pos >= ops.rows,
        "fused attn prefill: kv_pos {} cannot hold a {}-row chunk",
        ops.kv_pos,
        ops.rows
    );
    ensure!(
        ops.rows >= 1 && ops.rows <= PRE_W_MAX as u64,
        "fused attn prefill: chunk rows {} is outside 1..={PRE_W_MAX}",
        ops.rows
    );
    ensure!(
        ops.agents > 0 && ops.si < ops.agents,
        "fused attn prefill: session {} >= agents {}",
        ops.si,
        ops.agents
    );
    ensure!(
        ops.cslot > 0 && ops.prefix + ops.rows <= ops.cslot,
        "fused attn prefill: prefix {} + rows {} exceeds session window cslot {}",
        ops.prefix,
        ops.rows,
        ops.cslot
    );
    if ops.pagetbl == 0 {
        ensure!(
            ops.si_cbase + ops.prefix + ops.rows <= ops.kv_pos,
            "fused attn prefill (segmented): si_cbase {} + prefix {} + rows {} exceeds kv_pos {}",
            ops.si_cbase,
            ops.prefix,
            ops.rows,
            ops.kv_pos
        );
    } else {
        ensure!(
            ops.kv_pos.is_multiple_of(512) && ops.max_pages > 0 && ops.cslot <= ops.max_pages * 512,
            "fused attn prefill (paged): kv_pos {} (% 512 == {}), max_pages {} * 512 vs cslot {}",
            ops.kv_pos,
            ops.kv_pos % 512,
            ops.max_pages,
            ops.cslot
        );
    }
    // ---- W12: the P_OUT_PROJ = 53 gates ------------------------------------
    // `fused_st_out_proj::run_pre` REFUSAL 1 traps on a null table or output
    // base, on `n != 2560 || kk != 6144`, on `nrows == 0 || nrows > PRE_W`, on
    // a mode that is not `P_MODE_NVFP4_NONPERSIST`, and on a stride narrower
    // than the vector it separates or mis-aligned (x % 16, o % 4). REFUSAL 2
    // traps when THIS layer's bank entry is null. The host refuses the same
    // shapes here, so a lawful install is the only thing that can reach the
    // device — and an unlawful one never writes a single word (F6).
    ensure!(
        ops.out_proj_w_bank != 0,
        "fused attn prefill: P_OUT_PROJ slot {PO_W} has no per-layer weight-code \
         bank — word +0 is dereferenced as `*w_p.add(l)`, so the operand is the \
         device u64[48] table (`table_dev[T_OP_W]`), not one layer's code pointer"
    );
    ensure!(
        ops.out_proj_s_bank != 0,
        "fused attn prefill: P_OUT_PROJ slot {PO_S} has no scale bank — the NVFP4 \
         nonpersistent GEMV reads `*s_p.add(l)` beside every weight row \
         (`table_dev[T_OP_S]`)"
    );
    ensure!(
        ops.out_proj_x_bank != 0,
        "fused attn prefill: P_OUT_PROJ slot {PO_X} has no CHUNK TILE bank — the \
         stage sweeps f32[PREFILL_CHUNK_MAX][6144] per layer, so the decode \
         `table_dev[T_OP_X]` (the m=1 `d_qsa_attn` / `d_gdn_out` rows, f32[6144]) \
         cannot be re-pointed here; rows 1..{PRE_W} would read past a single row \
         instead of refusing"
    );
    ensure!(
        ops.out_proj_o_rows != 0,
        "fused attn prefill: P_OUT_PROJ slot {PO_O} has no output tile base — \
         `d_attn_out` (f32[2560]) is the m=1 row; the chunk writes \
         f32[PREFILL_CHUNK_MAX][{OUT_PROJ_N}] with row stride {PRE_O_STRIDE}"
    );
    ensure!(
        OUT_PROJ_K >= QSA_ATTN_ROW_FLOATS && PRE_X_STRIDE.is_multiple_of(16)
            && PRE_O_STRIDE.is_multiple_of(4),
        "fused attn prefill: the out-proj stride law broke (k {OUT_PROJ_K}, x \
         {PRE_X_STRIDE}, o {PRE_O_STRIDE}) — the x rows ARE the merge leg's \
         {QSA_ATTN_ROW_FLOATS}-float attention rows, and a stride the device \
         cannot align to is a refusal, not a slower GEMV"
    );

    // P406-F3 + P406-F2 + Wide-W (`W = 1..=2048`):
    // `d_attn_part` holds `PART_HEAD_CHUNK_SLOTS = 24 * 1024` (head, chunk) slots.
    // Whenever `width_word * 24 > PART_HEAD_CHUNK_SLOTS` (`rows > 1024`, e.g. `W = 2048`),
    // fused split_k=1 epilogue (`pp_flags & 2 != 0`, `pm_flags & 1 != 0`, `pp_qfull_gate != 0`)
    // is mandatory so neither `P_ATTN_PART` nor `P_ATTN_MERGE` can overrun `d_attn_part` or
    // fire `zero_triggered`.
    let wide_fused_split1 = (ops.pp_flags & 2) != 0;
    let width_word = ops.rows.max(PRE_W as u64);
    if (width_word as usize) * 24 > PART_HEAD_CHUNK_SLOTS {
        ensure!(
            wide_fused_split1 && (ops.pm_flags & 1) != 0 && ops.pp_qfull_gate != 0,
            "fused attn prefill: width {} requires fused split_k=1 epilogue \
             (pp_flags & 2 != 0, pm_flags & 1 != 0, pp_qfull_gate != 0) because \
             width*24 = {} exceeds PART_HEAD_CHUNK_SLOTS ({PART_HEAD_CHUNK_SLOTS})",
            width_word,
            (width_word as usize) * 24
        );
    }
    if wide_fused_split1 {
        ensure!(
            (ops.pm_flags & 1) != 0 && ops.pp_qfull_gate != 0,
            "fused attn prefill: pp_flags & 2 (fused split_k=1 epilogue) requires \
             pm_flags & 1 != 0 and non-null pp_qfull_gate"
        );
    } else {
        ensure!(
            (ops.pm_flags & 1) == 0,
            "fused attn prefill: pm_flags & 1 (skip merge) cannot be set without pp_flags & 2"
        );
    }
    if (ops.pp_flags & 1) != 0 && ops.prefix + ops.rows > 2051 {
        ensure!(
            ops.pp_sub_done != 0
                && ops.pp_sub_grp != 0
                && ops.pp_idx_kcache != 0
                && ops.pp_idx_q_fp8 != 0
                && ops.pp_idx_scores != 0
                && ops.pp_idx_block_ids != 0
                && ops.pp_idx_counts != 0,
            "fused attn prefill: sparse indexer (pp_flags & 1, total_seq = {} > 2051) \
             requires non-null sub_done/sub_grp and indexer buffers",
            ops.prefix + ops.rows
        );
    }
    let chunks = if wide_fused_split1 {
        1u64
    } else if ops.rows <= PRE_W as u64 {
        let c = adaptive_prefill_attn_chunks(ops.prefix + ops.rows);
        ensure!(
            (PRE_W * 24 * c as usize) <= PART_HEAD_CHUNK_SLOTS,
            "fused attn prefill: rows*heads*chunks = {} exceeds the {} (head,chunk) slots \
             of d_attn_part",
            PRE_W * 24 * c as usize,
            PART_HEAD_CHUNK_SLOTS
        );
        c
    } else {
        let cap = (PART_HEAD_CHUNK_SLOTS / (width_word as usize * 24)) as u64;
        ensure!(
            cap >= 1,
            "fused attn prefill: width {} * 24 exceeds PART_HEAD_CHUNK_SLOTS ({PART_HEAD_CHUNK_SLOTS})",
            width_word
        );
        (ops.prefix + ops.rows).div_ceil(128).clamp(1, cap)
    };

    // ---- P_ATTN_PART = 51 (words 3264..3327) ----------------------------
    put_pre(blob, P_ATTN_PART, PP_ROWS_BASE, ops.out_rows)?;
    put_pre(blob, P_ATTN_PART, PP_QSTRIDE, QSA_ATTN_ROW_FLOATS)?;
    put_pre(blob, P_ATTN_PART, PP_MAXP, ops.kv_pos)?;
    put_pre(blob, P_ATTN_PART, PP_PREFIX, ops.prefix)?;
    put_pre(blob, P_ATTN_PART, PP_ROWS, ops.rows)?;
    put_pre(blob, P_ATTN_PART, PP_WIDTH, width_word)?;
    put_pre(blob, P_ATTN_PART, PP_CHUNKS, chunks)?;
    put_pre(blob, P_ATTN_PART, PP_SICBASE, ops.si_cbase)?;
    put_pre(blob, P_ATTN_PART, PP_CSLOT, ops.cslot)?;
    put_pre(blob, P_ATTN_PART, PP_PAGETBL, ops.pagetbl)?;
    put_pre(blob, P_ATTN_PART, PP_MAX_PAGES, ops.max_pages)?;
    put_pre(blob, P_ATTN_PART, PP_SI, ops.si)?;
    put_pre(blob, P_ATTN_PART, PP_AGENTS, ops.agents)?;
    put_pre(blob, P_ATTN_PART, PP_QFULL_GATE, ops.pp_qfull_gate)?;
    put_pre(blob, P_ATTN_PART, PP_OUT_E4M3, ops.pp_out_e4m3)?;
    put_pre(blob, P_ATTN_PART, PP_OUT_SC, ops.pp_out_sc)?;
    put_pre(blob, P_ATTN_PART, PP_IDX_KCACHE, ops.pp_idx_kcache)?;
    put_pre(blob, P_ATTN_PART, PP_IDX_Q_FP8, ops.pp_idx_q_fp8)?;
    put_pre(blob, P_ATTN_PART, PP_IDX_SCORES, ops.pp_idx_scores)?;
    put_pre(blob, P_ATTN_PART, PP_IDX_CAND_A, ops.pp_idx_cand_a)?;
    put_pre(blob, P_ATTN_PART, PP_IDX_CAND_B, ops.pp_idx_cand_b)?;
    put_pre(blob, P_ATTN_PART, PP_IDX_BLOCK_IDS, ops.pp_idx_block_ids)?;
    put_pre(blob, P_ATTN_PART, PP_IDX_COUNTS, ops.pp_idx_counts)?;
    put_pre(blob, P_ATTN_PART, PP_IDX_KSCALE, ops.pp_idx_kscale)?;
    put_pre(blob, P_ATTN_PART, PP_FLAGS, ops.pp_flags)?;
    put_pre(blob, P_ATTN_PART, PP_SUB_DONE, ops.pp_sub_done)?;
    put_pre(blob, P_ATTN_PART, PP_SUB_GRP, ops.pp_sub_grp)?;
    for o in 27..ARG_STRIDE {
        put_pre(blob, P_ATTN_PART, o, 0)?;
    }

    // ---- P_ATTN_MERGE = 52 (words 3328..3391) ---------------------------
    put_pre(blob, P_ATTN_MERGE, PP_ROWS_BASE, ops.q_rows)?;
    put_pre(blob, P_ATTN_MERGE, PP_QSTRIDE, QFULL_ROW_FLOATS)?;
    put_pre(blob, P_ATTN_MERGE, PM_OUT_BASE, ops.out_rows)?;
    put_pre(blob, P_ATTN_MERGE, PM_OUT_STRIDE, QSA_ATTN_ROW_FLOATS)?;
    put_pre(blob, P_ATTN_MERGE, PP_ROWS, ops.rows)?;
    put_pre(blob, P_ATTN_MERGE, PP_WIDTH, width_word)?;
    put_pre(blob, P_ATTN_MERGE, PP_CHUNKS, chunks)?;
    put_pre(blob, P_ATTN_MERGE, PM_FLAGS, ops.pm_flags)?;
    for o in 8..ARG_STRIDE {
        put_pre(blob, P_ATTN_MERGE, o, 0)?;
    }

    // ---- P_OUT_PROJ = 53 (words 3392..3456) --------------------------------
    put_pre(blob, P_OUT_PROJ, PO_W, ops.out_proj_w_bank)?;
    put_pre(blob, P_OUT_PROJ, PO_S, ops.out_proj_s_bank)?;
    put_pre(blob, P_OUT_PROJ, PO_X, ops.out_proj_x_bank)?;
    put_pre(blob, P_OUT_PROJ, PO_O, ops.out_proj_o_rows)?;
    put_pre(blob, P_OUT_PROJ, PO_N, OUT_PROJ_N)?;
    put_pre(blob, P_OUT_PROJ, PO_K, OUT_PROJ_K)?;
    put_pre(blob, P_OUT_PROJ, PO_ROWS, ops.rows)?;
    put_pre(blob, P_OUT_PROJ, PO_XSTRIDE, PRE_X_STRIDE)?;
    put_pre(blob, P_OUT_PROJ, PO_OSTRIDE, PRE_O_STRIDE)?;
    put_pre(blob, P_OUT_PROJ, PO_MODE, P_MODE_NVFP4_NONPERSIST)?;
    put_pre(blob, P_OUT_PROJ, PO_X_E4M3_BANK, ops.po_x_e4m3_bank)?;
    put_pre(blob, P_OUT_PROJ, PO_X_SC_BANK, ops.po_x_sc_bank)?;
    for o in 12..ARG_STRIDE {
        put_pre(blob, P_OUT_PROJ, o, 0)?;
    }
    Ok(())
}

//
// F10 static pricing addendum - GDN state as input replay, SC3#S11 ReplaySSM.
// Comment bytes only and appended at the very end of the file so that no line
// number below an insertion shifts: eight tracked sources and other rows read
// this file by line. No code path changes. Round key R2, wave plan11, gen4.
//
// Counted geometry behind REPLAY-PRICING.md in
// record/fuse/sat3/plan11/fleet/gen4/ledger/F10 -
// per GDN layer the state is 48 v-heads x 128 x 128 f32 = 786432 elements
// = 3145728 bytes, x GDN_LAYERS 36 = 113246208 bytes = 108.0000 MiB per
// stream and 566231040 bytes = 540.0000 MiB at five unreduced streams. The f32
// byte width is forced by that equality, 113246208 over 28311552 elements is
// exactly 4, so it is counted here and not assumed.
// A per-position replay record is 16480 f32 words per layer: the packed qkv row
// 10240 plus the gate row 6144 plus decay 48 plus beta_s 48, hence 65920 bytes
// per layer and 2373120 bytes per position per stream. Reconstructing state
// alone needs k 2048 plus v 6144 plus decay 48 plus beta_s 48 = 8288 words =
// 33152 bytes per layer, and that lean form replays state but not the token
// output, because the output leg reads q and z too.
// The trade is priced as bytes against element-ops and never as a per-token
// rate. At ring length 16 the decode leg drops 106168320 bytes of state writes
// per step, pays a 2373120 byte record write plus a 7077888 byte amortised
// flush, and nets 103795200 bytes saved per stream per step against
// 132710400 element-ops added, plus 37969920 bytes of residency the scheme
// adds rather than removes. Byte positivity needs the window below 47.72 for
// the full record and 94.89 for the lean one, so both served contexts, 262144
// and 1000000, sit far on the keep-state side.
// Leg asymmetry proved from the device bodies: the prefill twin holds the state
// tile in registers across the whole 16-row chunk and already pays one state
// store per chunk, while the decode arm loads and stores the slice globally
// every token. The write prize is therefore a decode-leg prize and on the
// prefill leg the ring is byte-negative. This engine has no bounded
// input-record window at all, only a 16-row state snapshot ring that the
// shipped path disarms. Nothing is removed by this row - the state stays FP32
// and stays resident per session.

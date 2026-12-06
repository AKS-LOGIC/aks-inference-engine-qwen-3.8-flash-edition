//! crates/engine/src/fused_args_draft.rs — host builder for the DRAFTER half of
//! the single-launch decode+draft argument blob.
//!
//! Contract (read first): `record/fuse/CONTRACT.md`. The blob is
//! `D_MAX * ARG_STRIDE = 96 * 64 = 6144` u64 words (48 KiB), allocated once;
//! stage SID owns `[SID*64, SID*64+64)`. Base ids `0..36` (windows `[0,2304)`,
//! sized to the frozen `[0,4096)` base region) belong to `fused_args*.rs`;
//! **drafter ids `64..91` own the windows `[4096,5888)`** — this file writes
//! ONLY those 28 windows and never touches the base region or the tail
//! `[5888,6144)`. Inside that tail, ids `92..94` are free headroom and id `95`
//! is NOT unused: it is the draft OUTPUT SLAB (`spec_proposal::FUSED_DRAFT_OUT_SID`,
//! mirrored device-side by `rustgpu/src/kernels/fused.rs:1498 D_DRAFT_OUT`), and
//! `native_engine.rs:8239-8245` (`FusedDraftSide::window_writes`, applied at
//! `:8341-8347`) stamps its words `6080..6084` — slab / `done` / `grp` /
//! `epoch` — once per build. "This file leaves `[5888,6144)` exactly as found"
//! is still true of `fill_fused_args_draft` and `stamp_draft_token` (their
//! `DRAFT_IDS` stops at 91; see `unwired_drafter_id_is_refused`), it is simply
//! no longer the same statement as "ids 92..95 stay zero for the life of the
//! blob", which the slab bind falsified.
//!
//! The 28 ids map 1:1 onto the `kernels/dflash2.rs` entries of PLAN.md §2C
//! (slices 17..40), i.e. the kernels `dflash2_forward.rs` launches around and
//! inside one DFlash2 draft round:
//!
//! | id | kernel | id | kernel |
//!|---|---|---|---|
//! | 64 | `dflash2_tap_proj` | 76 | `dflash2_qkv_prep_nvfp4_dev` |
//! | 65 | `dflash2_tap_proj_gemv` | 77 | `dflash2_out_proj` |
//! | 66 | `dflash2_tap_proj_nvfp4` | 78 | `dflash2_out_proj_nvfp4` |
//! | 67 | `dflash2_rmsnorm` | 79 | `dflash2_mlp_swiglu` |
//! | 68 | `dflash2_final_norm` | 80 | `dflash2_mlp_swiglu_nvfp4` |
//! | 69 | `dflash2_conv2_step` | 81 | `dflash2_candidate_proj` |
//! | 70 | `dflash2_conv2_step_nvfp4` | 82 | `dflash2_tap_hc_mean` |
//! | 71 | `dflash2_conv2_step_nvfp4_split` | 83 | `dflash2_tap_hc_mean_batch` |
//! | 72 | `dflash2_block_attn` | 84 | `dflash2_ctx_kv_append` |
//! | 73 | `dflash2_block_attn_dev` | 85 | `dflash2_extract_stream0` |
//! | 74 | `dflash2_qkv_prep` | 86 | `dflash2_kv_prep_nvfp4` |
//! | 75 | `dflash2_qkv_prep_dev` | 87 | `dflash2_kv_prep_bf16` |
//! | 88 | `dq_embed_batch` (port, wave-2) | 89 | `dq_vec_add` (port, wave-2) |
//! | 90 | `dq_lm_head_part` + `dq_lm_head_reduce`'s logits twin | 91 | `dq_lm_head_reduce` (mapped) |
//!
//! # API (mirrors the frozen base API in CONTRACT.md)
//!
//! * [`install_draft_sources`] — snapshot hook, takes NO engine ref, so
//!   `native_engine` can call it right after `build_mega` (slice 1's rule for
//!   `set_fused_attn_sources` / `install_ffn_operands`). Called once per
//!   process; values are static per token.
//! * [`draft_installed`] — predicate.
//! * [`fill_fused_args_draft`] — PURE: writes only the drafter SID windows of a
//!   host blob, no CUDA call, no allocation.
//! * [`stamp_draft_token`] — per-draft-round stamping of the position / round /
//!   length scalars (the graph-replay analogue of `stamp_token`). Idempotent
//!   per round and never resets counters: stamping round N after round N is a
//!   no-op, and a round number below the stamped one is refused. It is NOT a
//!   caller-must-remember hook: `FusedArgs::stamp_token` calls it every token,
//!   right after the head stamper and before the one blob upload, and the round
//!   it stamps comes off the engine ([`NativeModel::fused_draft_round_token`]).
//!
//! # Slot convention inside every drafter window
//!
//! ```text
//!   0..=15   this file's parameter mirror: operand device pointers, scalar
//!            table bases and — for the kernel-settled ids below — the
//!            per-round scalars the ported kernel reads down here (64@4,
//!            **71@4**, 74@9 +10, 75@10, 76@13, **77@3**, 84@12+13, 85@2,
//!            88@4, 89@2, 90@6+11+13, 91@4+5; id 73's block size is at 21,
//!            above the mirror, while ids 72 and 81 read NOTHING down here and
//!            take their round scalars off the canonical mirror alone). Slice
//!            12's own table calls exactly this range "Owned by slice 42".
//!  16..=55   slice 12's pointer band (`fused_args_draft_weights.rs`:
//!            `D_W = PARAM_SLOTS = 16`, `wslot(sid,col,layer) = 16 + col*5 +
//!            layer`, `D_W_COLS_MAX = 8`) plus the legacy constant region
//!            48..55. This file writes NOTHING there for ids 64/67 (asserted
//!            by `put`); the only exception is id 67, whose kernel really
//!            does read `dim`/`eps` at 48/49 and which uses just two band
//!            columns, so [16,41) stays free for slice 12.
//!  56..=62   canonical per-round stamps (block_len, round, blk_pos_base,
//!            n_ctx, ctx_pos_base|write_pos, ring_tail, draft_slots)
//!  63        stamp marker (last stamped round + 1; 0 = never stamped)
//! ```
//!
//! # Windows settled from the KERNEL side (this wave's contract)
//!
//! The ported bodies under `rustgpu/src/kernels/` are the ground truth: a word
//! the kernel does not read is a stale word, and a word it reads at another
//! offset is a silent misread. `fill_fused_args_draft` writes exactly the set
//! `{ (sid, off) : the body reads it }` for these ids (offsets are in-window):
//!
//! | id | kernel body | reads |
//! |---|---|---|
//! | 64 | `fused_st_dq_tap_proj.rs:127-142` | 0 taps, **1 eps bits** (slot 4097), 3 out, **4 n_tokens (stamp)**; weights at 16/21 = slice 12's band cols 0/1 |
//! | 67 | `fused_st_dq_rmsnorm.rs:149-172` | 0 x, **1 out**, **56 n_tokens (stamp)**, 48 dim, 49 eps; weights at 16/21 = band cols 0/1 |
//! | 71 | `fused_st_dq_conv2_split.rs:269..280,357..388` | 0 `d_h_norm` (stage-0 x), 1 `d_h_tmp` (stage-1 x), 2 `d_conv_coef`, 3 `d_h_conv` (out), **4 `block_size` (stamp; drives the replay extent)**, six conv weight banks at the slice-12 band columns `8 + col*8 + l` (attn base/proj/scale, mlp base/proj/scale — NOT blob words this file writes); NO splits slot (baked 8), NO geometry read (the old 48..53 mirror sat on the MLP-scale column) |
//! | 72 | `fused_st_dq_block_attn.rs:77-97` | 0 q, 1 k_blk, 2 v_blk, 3 out, 4..8 k_ctx **ring**, 9..13 v_ctx **ring**, 49 sliding_window (= `ring_cap`), and the five round words off the canonical mirror: **56 B**, **58 blk_pos**, **59 n_ctx**, **60 ctx_pos**, **61 ring_tail**; 14..18/19..23 are the eager arm's LINEAR pair, kept for the twin and unread (the port rotates the ring instead), 48/50..52 baked geometry the body does not read |
//! | 73 | `fused_st_dq_block_attn_dev.rs:153-165` | 0..4 k_ctx ring[l], 8..12 v_ctx ring[l], 16 q, 17 k_blk, 18 v_blk, 19 out, **20 `d_draft_meta` POINTER**, 21 block_size (stamp), 22 sliding_window/ring_cap |
//! | 74 | `fused_st_dq_qkv_prep.rs:241-252` (band-retargeted) | 0 h, five weight banks read `a64`-direct at the slice-12 band columns `16 + col*5 + l` (Q,K,V,QNorm,KNorm), 6..8 out q/k/v, **9 blk_pos_base (stamp)**, **10 block_size (stamp)**, 11 eps; slots 1..5 stay zero |
//! | 75 | `fused_st_dq_qkv_prep_dev.rs:239-250` (band-retargeted) | as 74 but **9 = `d_draft_meta` POINTER** (not 74's blk_pos count!), 10 block_size (stamp), 11 eps; slots 1..5 stay zero |
//! | 76 | `fused_st_dq_qkv_prep_nvfp4.rs:102-116` (band-retargeted) | 0 h, eight weight/scale banks `a64`-direct at `16 + col*5 + l` (q_w, q_sc, k_w, k_sc, v_w, v_sc, q_norm, k_norm — `STAGES` row 12 order), 9..11 out q/k/v, **12 `d_draft_meta` POINTER**, 13 block_size (stamp), 14 eps; slots 1..8 stay zero |
//! | 77 | `fused_st_dq_out_proj.rs:99-102,163-166` (band-retargeted) | 0 `d_attn_out`, 2 out `d_h_tmp`, **3 block_size (stamp)**, `o_proj` bank `a64`-direct at band column 0 `16 + l`; 1 and 4..15 zero, 48/49 unread mirror kept for the stamp sentinel |
//! | 81 | `fused_st_dq_candidate_proj.rs:68-96,144-150` | 0 `d_h_norm + hidden` (the anchor row excluded), 1 selector weight (0 = no selector: the body returns), 2 out `d_selector_proj`, **62 `num_slots` = the canonical `draft_slots` mirror**; 3 is DEAD on both sides (slice 12's ledger still lists it), 48/49 strides are baked in the body and unread |
//! | 84 | `fused_st_dq_ctx_kv_append.rs:91-99` | 0 k_blk, 1 v_blk, 2..6 k_ctx ring[l], 7..11 v_ctx ring[l], **12 n_accepted (stamp)**, **13 ctx_write_pos = `A_WPOS` (stamp)**, 14 win_cap |
//! | 85 | `fused_st_dq_extract_stream0.rs:90-93` | 0 embed_hc, 1 out, **2 block_size (stamp)**, 3 hidden |
//! | 86 | `fused_st_dq_kv_prep_nvfp4.rs:192-206` (reads at `:411-429`) | 0 `d_ctx_hidden`, **1 n_accepted (stamp)**, **2 commit cursor (stamp)**, 3 sliding_window, 4 eps, five weight/scale runs `a64`-direct at the band `5 + col*5 + l` (K, KSC, V, VSC, KNorm — words 5..29, NOT written here), **30..34 out_k = `ctx_k_ring[l]`**, **35..39 out_v = `ctx_v_ring[l]`** (the two runs slice 12's band stops above; `fill` owns them) |
//! | 87 | `fused_st_dq_kv_prep_bf16.rs:136-147` (reads at `:318-333`) | same head (0 h, 1 N, 2 POS, 3 win, 4 eps), three weight runs at `5 + col*5 + l` (K, V, KNorm — words 5..19), **20..24 out_k**, **25..29 out_v**. DORMANT on the served profile (`fused_draft.rs:636` under `DRAFT_PROFILE_ALL_ARMS`), filled anyway because the eager twin and the oracle both read it |
//!
//! Two consequences this file is built around:
//! 1. *the slot-number trap* (ids 73/75/76): the same slot number carries a
//!    count in the host twin and the `d_draft_meta` ADDRESS in the device arm
//!    (74@9 = blk_pos vs 75@9 = meta pointer). Only the pointer is ever
//!    written there — `put_meta` asserts a device address and
//!    [`stamp_draft_token`] refuses to stamp a count onto a meta slot.
//! 2. *device-side arms get no position stamps*: for 73/75/76 the quad
//!    `[n_ctx, ctx_pos_base, blk_pos_base, ring_tail]` is read from
//!    `d_draft_meta`, so canonical slots 58..61 stay zero (one copy, no stale
//!    mirror) — only block_len/round/draft_slots/marker are stamped.
//!
//! `A_WPOS` (id 84 slot 13) comes from the host `sess.pos` counter and is
//! re-stamped EVERY round, which is exactly what makes a CUDA-graph-captured
//! round correct only while the blob is re-uploaded per round; the capture
//! alternative is the device-resident `MG_D_TOKPOS` word (kernel header :50-58).
//!
//! # Host-side vs device-side scalars (from the launch sites in
//! `dflash2_forward.rs`, `launch_dflash2_draft_body` :2402-2995)
//!
//! * Per-round HOST scalars today: `b_i` = `bufs.draft_block` (:2410, changes
//!   with verify width → new graph key :1810), `blk_pos_base`/`n_ctx`/
//!   `ctx_pos_base` (:2525-2570 eager `HostScalars` arm), `total_elems_i`,
//!   `slots_i`, `hv_i`, `stage0/1`, `conv_splits` (:2458-2461). Under the
//!   captured graph (`DeviceMetaRing` arm :2572+) the position quad migrates to
//!   device-side `d_draft_meta` `[n_ctx, ctx_pos_base, blk_pos_base, ring_tail]`
//!   (:1660-1662, refreshed by one pinned H2D in `stage_round_inputs` :2175).
//!   The fused program keeps the same split, but at the offsets the bodies read:
//!   ids 73/75/76 take only the `d_draft_meta` POINTER (static, slots 20/9/12)
//!   plus a block-size stamp; ids 64, 67, 74, 84, 85, 88, 89, 90, 91 get their
//!   round scalars stamped by [`stamp_draft_token`], on top of the canonical
//!   56..62 mirror.
//! * Constants (`eps`, `hidden`, `sliding_window`, `head_vocab`) never move and
//!   live in 48..55.
//!
//! # Weight bindings (slice 43's job, `fused_args_draft_weights.rs`)
//!
//! Every weight bank in [`DraftSources`] arrives as `u64` device addresses the
//! caller resolved from `DFlash2ForwardWeights` / `DFlash2GpuWeights`
//! (`dflash2_runtime.rs`) and the target-side tap buffers
//! (`native_engine.rs`); this module cannot obtain any of them without editing
//! another file, so install fails loudly until the orchestrator supplies them.

use anyhow::{Result, ensure};

use crate::dflash2_forward::{
    dflash2_ctx_window_layout_valid, DFLASH2_CONV_GROUP_SIZE, DFLASH2_CONV_NUM_GROUPS,
    DFLASH2_CONV_PROJ_DIM, DFLASH2_CONV_STAGE_COEF_DIM, DFLASH2_HIDDEN_SIZE,
    DFLASH2_INTERMEDIATE_SIZE, DFLASH2_NUM_LAYERS, DFLASH2_Q_DIM, DFLASH2_SELECTOR_RANK,
    DFLASH2_SLIDING_WINDOW,
};
use crate::native_engine::NativeModel;

// ---------------------------------------------------------------------------
// Blob geometry (mirror of the frozen CONTRACT.md; rustgpu is a separate
// workspace, so the constants are duplicated and const-asserted, same rule as
// fused_args_attn.rs / fused_args_head.rs).
// ---------------------------------------------------------------------------

/// U64 slots per stage (CONTRACT.md "Blob", `fused.rs` `ARG_STRIDE`).
pub(crate) const ARG_STRIDE: usize = 64;
/// First drafter id (`D_BASE`).
pub(crate) const D_BASE: u32 = 64;
/// Last drafter id wired by PLAN.md §2C (inclusive) — `lm_head_reduce_batch_rows_mapped`.
/// Wave-2 raised this 87 → 89 when ids 88 (`dq_embed_batch`) and 89
/// (`dq_vec_add`) stopped being `fused_draft.rs` locals and became ports, then
/// 89 → 91 for the LM-head tail (`dq_lm_head`'s part/mapped intervals, ids
/// 90/91). The four windows are filled by [`fill_fused_args_draft`] and their
/// round scalars stamped by [`stamp_draft_token`].
pub(crate) const D_LAST_WIRED: u32 = 91;
/// Id count (`D_MAX`): the blob is sized for ids 0..D_MAX-1 (CONTRACT.md).
pub(crate) const D_MAX: usize = 96;
/// Full frozen blob in u64 words: 96 * 64 = 6144.
pub(crate) const BLOB_WORDS: usize = D_MAX * ARG_STRIDE;
/// First word of the drafter region: `D_BASE * ARG_STRIDE = 4096`.
pub(crate) const DRAFT_REGION_LO: usize = D_BASE as usize * ARG_STRIDE;
/// One past the last word any drafter stage may touch: `D_MAX * ARG_STRIDE`.
pub(crate) const DRAFT_REGION_HI: usize = D_MAX * ARG_STRIDE;
/// One past the last window this file writes: `(D_LAST_WIRED+1)*64 = 5888`.
pub(crate) const DRAFT_WRITTEN_HI: usize = (D_LAST_WIRED as usize + 1) * ARG_STRIDE;
/// The base program owns `[0, 4096)` (S_MAX 37 * 64 = 2368 sized up to D_BASE);
/// this file must never write below this word.
pub(crate) const BASE_REGION_HI: usize = DRAFT_REGION_LO;

const _: () = assert!(D_BASE as usize * ARG_STRIDE == 4096);
const _: () = assert!(D_MAX * ARG_STRIDE == 6144);
const _: () = assert!(BLOB_WORDS == 6144);
const _: () = assert!(DRAFT_WRITTEN_HI == 5888);
const _: () = assert!(DRAFT_REGION_LO >= 37 * ARG_STRIDE); // no overlap with base ids 0..36
const _: () = assert!(DRAFT_WRITTEN_HI <= DRAFT_REGION_HI);
const _: () = assert!(ARG_STRIDE == 64);

/// Layer-bank length: every per-layer drafter bank holds `DFLASH2_NUM_LAYERS`
/// (5) contiguous words, so the fused stage indexes it with its own `l`.
const NL: usize = DFLASH2_NUM_LAYERS;

// ---------------------------------------------------------------------------
// Boundary accounting and composed boundary derivation
// ---------------------------------------------------------------------------

/// Boundaries executed by the DFlash2 drafter round (mirrors `fused_profile::n_bound_draft`).
/// Derived from `crate::fused_profile::n_bound_draft(NL as u32)` = 12 + 14 * 5 = 82.
pub(crate) const DRAFT_N_BOUND: u32 = crate::fused_profile::n_bound_draft(NL as u32);

/// Composed boundary count for the served profile (48 decode layers, 5 draft layers).
/// DERIVED from `crate::fused_profile::n_bound_composed(crate::fused_profile::LAYERS, NL as u32)`.
pub(crate) const N_BOUND_COMPOSED_SERVED: u32 =
    crate::fused_profile::n_bound_composed(crate::fused_profile::LAYERS, NL as u32);

/// Composed total as u64 for launch odometer / done bank arithmetic.
pub(crate) const N_BOUND_TOTAL_COMPOSED: u64 = N_BOUND_COMPOSED_SERVED as u64;

/// Target consolidated composed boundary count when base decode consolidates to
/// `N_BOUND_TARGET_CONSOLIDATED` (253 boundaries) under 0.30 ms barrier overhead:
/// 253 base decode + 82 draft = 335 composed boundaries.
pub(crate) const N_BOUND_COMPOSED_TARGET_CONSOLIDATED: u32 =
    crate::fused_profile::N_BOUND_TARGET_CONSOLIDATED + DRAFT_N_BOUND;

const _: () = assert!(
    DRAFT_N_BOUND == crate::fused_profile::N_BOUND_DRAFT,
    "draft boundary count must match fused_profile::N_BOUND_DRAFT"
);
const _: () = assert!(
    DRAFT_N_BOUND == 2,
    "served Stage-7D draft round boundary count must be 2"
);
const _: () = assert!(
    N_BOUND_COMPOSED_SERVED == crate::fused_profile::N_BOUND_COMPOSED,
    "served composed boundary count must match fused_profile::N_BOUND_COMPOSED"
);
const _: () = assert!(
    N_BOUND_COMPOSED_SERVED == crate::fused_profile::N_BOUND_BASE + DRAFT_N_BOUND,
    "composed boundary count must equal base decode boundaries + draft boundaries"
);
const _: () = assert!(
    N_BOUND_COMPOSED_SERVED == 197
        || N_BOUND_COMPOSED_SERVED == 212
        || N_BOUND_COMPOSED_SERVED == 277
        || N_BOUND_COMPOSED_SERVED == 568
        || N_BOUND_COMPOSED_SERVED == 776
        || N_BOUND_COMPOSED_SERVED == 872
        || N_BOUND_COMPOSED_SERVED == 1055
        || N_BOUND_COMPOSED_SERVED == 335
        || N_BOUND_COMPOSED_SERVED == 270
        || N_BOUND_COMPOSED_SERVED == 255,
    "served composed total must be Stage-7D 197 (195 + 2), Stage-7C 212 (195 + 17), Stage-7 277 (195 + 82), Stage-3 568, M1 776, pre-M1 872, baseline 1055, or consolidated 255/270/335"
);
const _: () = assert!(
    N_BOUND_COMPOSED_TARGET_CONSOLIDATED == 255,
    "consolidated composed total must be 255 boundaries (253 base + 2 draft)"
);
const _: () = assert!(
    N_BOUND_TOTAL_COMPOSED == N_BOUND_COMPOSED_SERVED as u64,
    "odometer total u64 must match served composed total"
);

// ---------------------------------------------------------------------------
// Drafter stage ids (PLAN.md §2C table; frozen).
// ---------------------------------------------------------------------------

pub(crate) const D_TAP_PROJ: u32 = 64;
pub(crate) const D_RMSNORM: u32 = 67;
pub(crate) const D_FINAL_NORM: u32 = 68;
pub(crate) const D_CONV2_STEP: u32 = 69;
pub(crate) const D_BLOCK_ATTN_DEV: u32 = 73;
pub(crate) const D_QKV_PREP_DEV: u32 = 75;
pub(crate) const D_OUT_PROJ: u32 = 77;
pub(crate) const D_MLP_SWIGLU: u32 = 79;
pub(crate) const D_CANDIDATE_PROJ: u32 = 81;
pub(crate) const D_TAP_HC_MEAN_BATCH: u32 = 83;
pub(crate) const D_EXTRACT_STREAM0: u32 = 85;
pub(crate) const D_KV_PREP_BF16: u32 = 87;
/// id 88 `fused_st_dq_embed_batch` (`rustgpu/src/kernels/fused_st_dq_embed_batch.rs`,
/// `SID = D_BASE + 24`): the draft round's token-id → embedding gather out of
/// the TARGET's shared table.
pub(crate) const D_EMBED_BATCH: u32 = 88;
/// id 89 `fused_st_dq_vec_add` (`rustgpu/src/kernels/fused_st_dq_vec_add.rs`,
/// `SID = D_BASE + 25`): the in-place residual add, run twice per round
/// (attention leg `l = 0`, FFN leg `l = 1`) from the same three words.
pub(crate) const D_VEC_ADD: u32 = 89;
/// id 90 `fused_st_d_lm_head_part` (`fused_st_dq_lm_head.rs`, `D_ID_HEAD_PART`,
/// `D_BASE + 26`): the MXFP8 logits GEMV **plus** the top-`n_chunks` part pass,
/// two intervals on one id.
pub(crate) const D_LM_HEAD_PART: u32 = 90;
/// id 91 `fused_st_d_lm_head_reduce` (`D_ID_REDUCE`, `D_BASE + 27`): the mapped
/// reduce that writes the round's `d_draft_ids[1..B]` handoff.
pub(crate) const D_LM_HEAD_REDUCE: u32 = 91;

/// All 16 live native-BF16 drafter SIDs, in ascending order (1:1 with
/// `rustgpu/src/kernels/fused.rs` and `fused_args.rs::RG_WINDOW_ID_AUTHORITY`).
pub(crate) const DRAFT_IDS: [u32; 16] = [
    D_TAP_PROJ,
    D_RMSNORM,
    D_FINAL_NORM,
    D_CONV2_STEP,
    D_BLOCK_ATTN_DEV,
    D_QKV_PREP_DEV,
    D_OUT_PROJ,
    D_MLP_SWIGLU,
    D_CANDIDATE_PROJ,
    D_TAP_HC_MEAN_BATCH,
    D_EXTRACT_STREAM0,
    D_KV_PREP_BF16,
    D_EMBED_BATCH,
    D_VEC_ADD,
    D_LM_HEAD_PART,
    D_LM_HEAD_REDUCE,
];

/// Span of the drafter SID window range `64..=91` (`28` slots) used to index
/// direct-mapped compile-time lookup tables by `(sid - D_BASE) as usize`.
const DRAFT_SPAN: usize = (D_LAST_WIRED - D_BASE + 1) as usize;
const _: () = assert!(DRAFT_SPAN == 28);
const _: () = assert!(DRAFT_IDS.len() == 16);

/// True iff `sid` is one of the 16 live wired drafter SIDs.
#[inline(always)]
pub(crate) const fn is_wired_draft_sid(sid: u32) -> bool {
    matches!(
        sid,
        D_TAP_PROJ
            | D_RMSNORM
            | D_FINAL_NORM
            | D_CONV2_STEP
            | D_BLOCK_ATTN_DEV
            | D_QKV_PREP_DEV
            | D_OUT_PROJ
            | D_MLP_SWIGLU
            | D_CANDIDATE_PROJ
            | D_TAP_HC_MEAN_BATCH
            | D_EXTRACT_STREAM0
            | D_KV_PREP_BF16
            | D_EMBED_BATCH
            | D_VEC_ADD
            | D_LM_HEAD_PART
            | D_LM_HEAD_REDUCE
    )
}

// Window-internal conventions (see the header block).
const C_LO: usize = 48; // first constant slot
// The canonical mirror's range is quoted to `fused_args.rs`'s static-gate error
// message, so the two ends of it are visible outside this file; the six values
// in between stay this file's business.
//
// WHO ACTUALLY READS THE MIRROR — the complete device-side reader set, from
// `grep -rn "BASE *+ *5[6-9]\|BASE *+ *6[0-3]" rustgpu/src`, which returns
// exactly ten lines (`fused_st_dq_block_attn.rs:235,237,239,241,243`,
// `fused_st_dq_candidate_proj.rs:148,150`, `fused_st_dq_final_norm.rs:166`,
// `fused_st_dq_rmsnorm.rs:158`, `fused_st_dq_tap_proj_nvfp4.rs:177`) plus one
// unrelated `qsa_kv.rs:1266`. Every word below is still stamped for every
// window: dropping one would make the stamp census in
// `the_draft_stamp_moves_exactly_the_words_the_static_gate_admits` lie about
// the mirror's shape, and these six are per-ROUND values that a served stage
// must be able to read the moment its dispatch flips — which is the same rule
// that keeps the 13 unwired drafter ids bound (`fused_args_draft_weights.rs
// UNWIRED_DRAFT_IDS`). The annotations name the reader, or its absence.
pub(crate) const S_BLOCK_LEN: usize = 56; // draft_block B (2..=config.block_size)
const S_ROUND: usize = 57; // monotone draft-round counter
// NOT READ BY: any port at all — the grep above has no `BASE + 57`. The round
// number reaches the device out of band instead, as the entry's `aux` scalar
// (`dflash2_runtime.rs:2118`, `.arg(&aux)` at `:2134`) and as the monotone
// counters. It stays because it is the only in-blob proof of which round a
// dump came from.
const S_BLK_POS: usize = 58; // blk_pos_base (i64 bits)
const S_N_CTX: usize = 59; // n_ctx (i64 bits) — 84's row count is its own slot 12 (5388), not this mirror
const S_CTX_POS: usize = 60; // ctx_pos_base / ctx_write_pos (i64 bits)
const S_RING_TAIL: usize = 61; // ring_tail (i64 bits)
// NOT READ BY: any SERVED stage. All four words above are read only by
// `fused_st_dq_block_attn.rs:237,239,241,243` (id 72), which
// `fused_args_draft_weights.rs UNWIRED_DRAFT_IDS` lists as
// `Wired::Fallback` — the host-scalar attention arm behind
// `DRAFT_PROFILE_ALL_ARMS = false` (`fused_draft.rs:335`). The served attention
// arm is id 73, which reads the device-resident `d_draft_meta` quad through
// its pointer at slot 20 instead, which is why `device_meta_arm` skips these
// words for 73/75/76 (`stamp_draft_token`, and `K73_META`).
const S_SLOTS: usize = 62; // draft_slots = block_len - 1
// NOT READ BY: any SERVED stage — `fused_st_dq_candidate_proj.rs:148` (id 81),
// whose interval has no launch site in the served body
// (`fused_draft.rs:98,492`; the all-arms call sits at `:612`). Ids 90/91 read
// the same value at their own offsets instead (`SF_DRAFT_SLOTS`).
pub(crate) const S_MARKER: usize = 63; // last stamped round + 1 (0 = never)
// NOT READ BY: the device — `fused_st_dq_candidate_proj.rs:150`'s
// `SLOTS_USED = BASE + 63` is a declaration with no `a64`/`ap` reader (same
// grep), and the marker is host-side bookkeeping: it is what makes
// `stamp_draft_token` idempotent per round and what refuses a round rewind.

// ---------------------------------------------------------------------------
// Region ownership + the kernel-settled slot maps (offsets are in-window).
// ---------------------------------------------------------------------------

/// First word of slice 12's per-layer pointer band (`fused_args_draft_weights`
/// `PARAM_SLOTS = D_W = 16`, `wslot(sid,col,layer) = sid*64 + D_W + col*5 +
/// layer`). Everything below it is this file's parameter mirror.
pub(crate) const D_W: usize = 16;
/// One past the widest band slice 12 needs for ids 64/67 (2 columns each,
/// quoted at 5 columns so a third column cannot be smuggled into our writes).
const BAND_FREE_HI: usize = D_W + 5 * NL;
/// Lower bound for a plausible device address (CUDA allocations are at least
/// page-aligned), used by [`put_meta`] to refuse a count in a pointer slot.
const MIN_DEVICE_ADDR: u64 = 0x1_0000;

/// id 64 `fused_st_dq_tap_proj`: taps, eps bits, out, n_tokens (stamp).
const K64_TAPS: usize = 0;
const K64_EPS: usize = 1;
const K64_OUT: usize = 3;
const K64_N_TOKENS: usize = 4;
/// id 67 `fused_st_dq_rmsnorm`: x, out, n_tokens (stamp = S_BLOCK_LEN), dim, eps.
const K67_X: usize = 0;
const K67_OUT: usize = 1;
const K67_N_TOKENS: usize = S_BLOCK_LEN;
const K67_DIM: usize = C_LO;
const K67_EPS: usize = C_LO + 1;
/// id 69 `fused_st_dq_conv2_step`: coef@2, out@3, block_size@4 (stamp).
const K69_COEF: usize = 2;
const K69_OUT: usize = 3;
const K69_BSIZE: usize = 4;
/// id 77 `dq_out_proj`: `A_OUT` at 2, `A_B` COUNT at 3; `o_proj` bank at band col 0 (16..20).
const K77_OUT: usize = 2;
const K77_BSIZE: usize = 3;
/// id 73 `fused_st_dq_block_attn_dev`: ring banks at 0/8 (5 words each, `l`
/// indexed), activations 16..19, meta POINTER 20, block size (stamp) 21, window 22.
const K73_KCTX: usize = 0;
const K73_VCTX: usize = 8;
const K73_Q: usize = 16;
const K73_KBLK: usize = 17;
const K73_VBLK: usize = 18;
const K73_OUT: usize = 19;
const K73_META: usize = 20;
const K73_BSIZE: usize = 21;
const K73_WINDOW: usize = 22;
/// id 75 `fused_st_dq_qkv_prep_dev`: h@0, outs 6..8, meta POINTER 9,
/// block size 10, eps 11; 5 weight banks live at slice-12 band columns `16 + col*5 + l`.
const KQ_H: usize = 0;
const KQ_OQ: usize = 6;
const KQ_OK: usize = 7;
const KQ_OV: usize = 8;
const K75_META: usize = 9;
const K75_BSIZE: usize = 10;
const KQ_EPS: usize = 11;
/// id 81 `fused_st_dq_candidate_proj`: pred_slots_view @0, selector weight @1,
/// proposal output @2; slot count read from canonical `S_SLOTS` mirror (62).
const K81_SLOTS: usize = 0;
const K81_HP: usize = 1;
const K81_OUT: usize = 2;
const K81_NUM_SLOTS: usize = 3;
/// id 83 `fused_st_dq_tap_hc_mean_batch`: `A_NROWS = BASE + 1` (5313),
/// `A_TAP_CAP_ROWS = BASE + 4` (5316).
const K83_NROWS: usize = 1;
const K83_TAP_CAP_ROWS: usize = 4;
/// id 85 `fused_st_dq_extract_stream0`: embed_hc@0, out@1, block size@2 (stamp), hidden@3.
const K85_HC: usize = 0;
const K85_OUT: usize = 1;
const K85_BSIZE: usize = 2;
const K85_HIDDEN: usize = 3;
/// id 87 `fused_st_dq_kv_prep_bf16`: `A_N` @1 (5569), `A_POS` @2 (5570),
/// `A_OUTK` @20..24 (5588..5592), `A_OUTV` @25..29 (5593..5597).
const K87_N: usize = 1;
const K87_POS: usize = 2;
const K87_OUTK: usize = 20;
const K87_OUTV: usize = 25;
/// id 88 `fused_st_dq_embed_batch`: table@0, toks@1, out@2, hidden@3, B@4 (stamp).
const K88_TABLE: usize = 0;
const K88_TOKS: usize = 1;
const K88_OUT: usize = 2;
const K88_DIM: usize = 3;
const K88_T: usize = 4;
/// id 89 `fused_st_dq_vec_add`: x@0 (in-place), y@1, n@2 (`draft_block * hidden`, stamp).
const K89_X: usize = 0;
const K89_Y: usize = 1;
const K89_N: usize = 2;
/// id 90 `fused_st_d_lm_head_part` (MXFP8 logits GEMV 0..7 + part top-k 8..13).
const K90_HEADW: usize = 0;
const K90_HEADS: usize = 1;
const K90_X: usize = 2;
const K90_LOGITS: usize = 3;
const K90_VOCAB: usize = 4;
const K90_DIM: usize = 5;
const K90_NT: usize = 6;
const K90_NB: usize = 7;
const K90_P_VALS: usize = 8;
const K90_P_OUTV: usize = 9;
const K90_P_OUTI: usize = 10;
const K90_P_NROWS: usize = 11;
const K90_P_NELEMS: usize = 12;
const K90_P_NCHUNKS: usize = 13;
/// id 91 `fused_st_d_lm_head_reduce`: part vals@0, part idx@1, l2g@2, out@3, nrows@4, nelems@5.
const K91_VALS: usize = 0;
const K91_IDX: usize = 1;
const K91_L2G: usize = 2;
const K91_OUT: usize = 3;
const K91_NROWS: usize = 4;
const K91_NELEMS: usize = 5;
/// Element offset 1 of `d_draft_ids` (+4 bytes, row 0 is the anchor).
const DRAFT_IDS_ROW1_BYTES: u64 = 4;
/// The fused program's CTA count, mirrored from `rustgpu/src/kernels/fused.rs` (`FUSED_CTAS`).
const FUSED_CTAS: u64 = 376;

const _: () = assert!(K73_WINDOW + 1 == 23);
const _: () = assert!(K81_NUM_SLOTS + 1 == 4);
const _: () = assert!(!is_stamped_slot(D_CANDIDATE_PROJ, K81_NUM_SLOTS));
const _: () = assert!(K67_N_TOKENS == 56);
const _: () = assert!(D_W == 16 && BAND_FREE_HI == 41);
const _: () = assert!(K88_T == 4 && K89_N == 2);
const _: () = assert!(D_EMBED_BATCH as usize * ARG_STRIDE == 5632);
const _: () = assert!(D_VEC_ADD as usize * ARG_STRIDE == 5696);
const _: () = assert!((D_VEC_ADD as usize + 1) * ARG_STRIDE == 5760);
const _: () = assert!(D_LM_HEAD_PART as usize * ARG_STRIDE == 5760);
const _: () = assert!(D_LM_HEAD_REDUCE as usize * ARG_STRIDE == 5824);
const _: () = assert!((D_LM_HEAD_REDUCE as usize + 1) * ARG_STRIDE == DRAFT_WRITTEN_HI);
const _: () = assert!(K90_P_NCHUNKS + 1 == 14 && K91_NELEMS + 1 == 6);
const _: () = assert!(D_KV_PREP_BF16 as usize * ARG_STRIDE + K87_N == 5569);
const _: () = assert!(D_KV_PREP_BF16 as usize * ARG_STRIDE + K87_POS == 5570);
const _: () = assert!(D_TAP_HC_MEAN_BATCH as usize * ARG_STRIDE + K83_NROWS == 5313);
const _: () = assert!(D_TAP_HC_MEAN_BATCH as usize * ARG_STRIDE + K83_TAP_CAP_ROWS == 5316);
const _: () = assert!(!is_stamped_slot(D_TAP_HC_MEAN_BATCH, K83_TAP_CAP_ROWS));
const _: () = assert!(D_KV_PREP_BF16 as usize * ARG_STRIDE + K87_OUTK == 5588);
const _: () = assert!(D_KV_PREP_BF16 as usize * ARG_STRIDE + K87_OUTV == 5593);
const _: () = assert!(K87_OUTK + NL == K87_OUTV && K87_OUTV + NL == 30);
const _: () = assert!(!is_stamped_slot(D_KV_PREP_BF16, K87_OUTK));
const _: () = assert!(!is_stamped_slot(D_KV_PREP_BF16, K87_OUTV));

// ---------------------------------------------------------------------------
// Snapshot of every static operand the drafter windows need.
// ---------------------------------------------------------------------------

/// One-time snapshot of the DFlash2 buffers, weights and geometry, all already
/// resolved to device addresses. The orchestrator (`native_engine` after
/// `build_mega`, with the weight banks produced by slice 43's
/// `fused_args_draft_weights.rs`) builds this struct and calls
/// [`install_draft_sources`] once.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct DraftSources {
    // ---- geometry (static) -------------------------------------------------
    /// Configured maximum draft block (`DFlash2ForwardConfig::block_size`).
    pub block_size_max: u64,
    /// Sliding window / ring capacity (2048).
    pub sliding_window: u64,
    /// `rms_norm_eps` bits (f32).
    pub eps_bits: u64,
    /// RoPE theta bits (f32), `DFLASH2_ROPE_THETA`.
    pub theta_bits: u64,
    /// Target head vocab used by the draft head stages (`head_vocab`).
    pub head_vocab: u64,
    /// `y`-split count the conv split kernel launches with (`AKS_CONV_SPLIT`,
    /// 8 today; must divide `DFLASH2_CONV_NUM_GROUPS`).
    pub conv_splits: u64,
    /// `y`-split count the nvfp4 qkv_prep_dev kernel launches with (32 today).
    pub qkv_splits: u64,
    /// Chunk width `d_taps`/`d_ctx_hidden` were allocated for.
    pub max_chunk: u64,

    // ---- round buffers (DFlash2ForwardBuffers, allocated once) ------------
    pub d_taps: u64,
    pub d_ctx_hidden: u64,
    pub d_block_ids: u64,
    pub d_draft_ids: u64,
    pub d_embed_hc: u64,
    pub d_residual: u64,
    pub d_h_norm: u64,
    pub d_h_conv: u64,
    pub d_h_tmp: u64,
    pub d_conv_coef: u64,
    pub d_q_blk: u64,
    pub d_k_blk: u64,
    pub d_v_blk: u64,
    pub d_attn_out: u64,
    pub d_mlp_act: u64,
    /// Candidate-selector output & Phase-2 Top-16/stats scratch (`d_selector_proj`, `102,400` f32s).
    pub d_selector_proj: u64,
    pub d_logits: u64,
    pub d_draft_meta: u64,

    // ---- per-layer ring banks (len NL) -------------------------------------
    pub ctx_k_ring: Vec<u64>,
    pub ctx_v_ring: Vec<u64>,
    pub ctx_k_lin: Vec<u64>,
    pub ctx_v_lin: Vec<u64>,

    // ---- tap-capture sources (target side, one per DFLASH2_NUM_TAPS) -------
    /// `d_res_hc` view at each tap layer `[5,15,25,35,45]` (len NL). Owned by
    /// `native_engine`; not derivable from this crate.
    pub tap_res_hc: Vec<u64>,

    // ---- per-layer weight banks (len NL) ------------------------------------
    pub norm_input: Vec<u64>,
    pub norm_post: Vec<u64>,
    pub q_proj: Vec<u64>,
    pub k_proj: Vec<u64>,
    pub v_proj: Vec<u64>,
    pub q_norm: Vec<u64>,
    pub k_norm: Vec<u64>,
    pub o_proj: Vec<u64>,
    pub attn_conv_base: Vec<u64>,
    pub attn_conv_proj: Vec<u64>,
    pub mlp_conv_base: Vec<u64>,
    pub mlp_conv_proj: Vec<u64>,
    pub gate_proj: Vec<u64>,
    pub up_proj: Vec<u64>,
    pub down_proj: Vec<u64>,

    // ---- device weight-POINTER tables (slice 15 supplies at install) -------
    /// `u64[5]` device table of `q_proj[l]` addresses.
    pub q_proj_tbl: u64,
    /// `u64[5]` device table of `k_proj[l]` addresses.
    pub k_proj_tbl: u64,
    /// `u64[5]` device table of `v_proj[l]` addresses.
    pub v_proj_tbl: u64,
    /// `u64[5]` device table of `q_norm[l]` addresses.
    pub q_norm_tbl: u64,
    /// `u64[5]` device table of `k_norm[l]` addresses.
    pub k_norm_tbl: u64,

    // ---- global weights -----------------------------------------------------
    /// `dflash2` BF16 `fc.weight` for `dflash2_tap_proj`.
    pub tap_fc: u64,
    /// `fc_norm.weight` (BF16 [2560]) used by tap_proj's fused RMSNorm.
    pub tap_norm: u64,
    /// Final `norm.weight` (BF16 [2560]) for `dflash2_final_norm`.
    pub final_norm: u64,
    /// `candidate_selector.hidden_projection.weight` (BF16 [256,2560]); 0 when
    /// the checkpoint carries no candidate selector (eager skips the launch).
    pub cand_hidden_proj: u64,
}

impl DraftSources {
    /// Shape/null contract, checked before any slot is written.
    fn check(&self) -> Result<()> {
        let required_bufs: [(&str, u64); 20] = [
            ("d_taps", self.d_taps),
            ("d_ctx_hidden", self.d_ctx_hidden),
            ("d_block_ids", self.d_block_ids),
            ("d_draft_ids", self.d_draft_ids),
            ("d_embed_hc", self.d_embed_hc),
            ("d_residual", self.d_residual),
            ("d_h_norm", self.d_h_norm),
            ("d_h_conv", self.d_h_conv),
            ("d_h_tmp", self.d_h_tmp),
            ("d_conv_coef", self.d_conv_coef),
            ("d_q_blk", self.d_q_blk),
            ("d_k_blk", self.d_k_blk),
            ("d_v_blk", self.d_v_blk),
            ("d_attn_out", self.d_attn_out),
            ("d_mlp_act", self.d_mlp_act),
            ("d_selector_proj", self.d_selector_proj),
            ("d_logits", self.d_logits),
            ("d_draft_meta", self.d_draft_meta),
            ("tap_fc", self.tap_fc),
            ("tap_norm", self.tap_norm),
        ];
        for (name, p) in required_bufs {
            ensure!(p != 0, "fused draft: {name} device pointer is null");
        }
        ensure!(
            self.final_norm != 0,
            "fused draft: final norm weight is null (slice 43 must bind the drafter weights)"
        );
        // NOTE: id 88's target embedding table is NOT checked here — it enters
        // through [`install_draft_target_embed`], not through this struct, so
        // the orchestrator's `DraftSources` literal stays field-for-field
        // unchanged (see the TODO at the registry). Uninstalled is legal and
        // safe: the port refuses a null table (`fused_st_dq_embed_batch.rs:147`).
        let banks: [(&str, &Vec<u64>); 20] = [
            ("ctx_k_ring[l]", &self.ctx_k_ring),
            ("ctx_v_ring[l]", &self.ctx_v_ring),
            ("ctx_k_lin[l]", &self.ctx_k_lin),
            ("ctx_v_lin[l]", &self.ctx_v_lin),
            ("tap_res_hc[i]", &self.tap_res_hc),
            ("input_layernorm[l]", &self.norm_input),
            ("post_attention_layernorm[l]", &self.norm_post),
            ("q_proj[l]", &self.q_proj),
            ("k_proj[l]", &self.k_proj),
            ("v_proj[l]", &self.v_proj),
            ("q_norm[l]", &self.q_norm),
            ("k_norm[l]", &self.k_norm),
            ("o_proj[l]", &self.o_proj),
            ("attn_conv_base[l]", &self.attn_conv_base),
            ("attn_conv_proj[l]", &self.attn_conv_proj),
            ("mlp_conv_base[l]", &self.mlp_conv_base),
            ("mlp_conv_proj[l]", &self.mlp_conv_proj),
            ("gate_proj[l]", &self.gate_proj),
            ("up_proj[l]", &self.up_proj),
            ("down_proj[l]", &self.down_proj),
        ];
        for (name, b) in banks {
            ensure!(
                b.len() == NL,
                "fused draft: {name} has {} entries, expected {NL}",
                b.len()
            );
            ensure!(b.iter().all(|p| *p != 0), "fused draft: {name} has a null");
        }
        // Device weight-POINTER tables (5 native BF16 banks).
        let tables: [(&str, u64); 5] = [
            ("q_proj_tbl", self.q_proj_tbl),
            ("k_proj_tbl", self.k_proj_tbl),
            ("v_proj_tbl", self.v_proj_tbl),
            ("q_norm_tbl", self.q_norm_tbl),
            ("k_norm_tbl", self.k_norm_tbl),
        ];
        for (name, p) in tables {
            ensure!(
                p >= MIN_DEVICE_ADDR && p % 8 == 0,
                "fused draft: {name} = {p:#x} is not a device address (a 5-word u64 \
                 table is expected; slice 15 supplies it at install)"
            );
        }
        ensure!(self.theta_bits != 0, "fused draft: theta_bits is zero");
        // `d_draft_meta` is read as a POINTER by ids 73/75, so it must look
        // like an address and not like a token count.
        ensure!(
            self.d_draft_meta >= MIN_DEVICE_ADDR && self.d_draft_meta.is_multiple_of(8),
            "fused draft: d_draft_meta = {:#x} is not a device address (ids 73/75/76 \
             read the quad's address, never a count)",
            self.d_draft_meta
        );
        ensure!(
            self.sliding_window == DFLASH2_SLIDING_WINDOW as u64,
            "fused draft: sliding_window {} != the frozen DFLASH2_SLIDING_WINDOW",
            self.sliding_window
        );
        ensure!(
            self.block_size_max >= 2 && self.block_size_max <= 16,
            "fused draft: bad block_size_max {}",
            self.block_size_max
        );
        ensure!(
            self.max_chunk <= crate::prefill_plan::PREFILL_CHUNK_WIDE_MAX as u64,
            "fused draft: max_chunk {} exceeds PREFILL_CHUNK_WIDE_MAX ({})",
            self.max_chunk,
            crate::prefill_plan::PREFILL_CHUNK_WIDE_MAX
        );
        ensure!(
            self.conv_splits >= 1
                && (self.conv_splits == 1
                    || DFLASH2_CONV_NUM_GROUPS.is_multiple_of(self.conv_splits as usize)),
            "fused draft: conv_splits {} must divide DFLASH2_CONV_NUM_GROUPS",
            self.conv_splits
        );
        ensure!(
            DFLASH2_Q_DIM.is_multiple_of(self.qkv_splits.max(1) as usize),
            "fused draft: qkv_splits {} must divide DFLASH2_Q_DIM",
            self.qkv_splits
        );
        Ok(())
    }

}

// ---------------------------------------------------------------------------
// Global snapshot registry (same OnceLock discipline as fused_args_ffn)
// ---------------------------------------------------------------------------

static DRAFT_SOURCES: std::sync::OnceLock<DraftSources> = std::sync::OnceLock::new();

/// Install (exactly once) the drafter operand snapshot. `native_engine` calls
/// this right after `build_mega`, next to `set_fused_attn_sources` /
/// `install_ffn_operands`; it takes no engine ref by contract.
pub(crate) fn install_draft_sources(src: DraftSources) -> Result<()> {
    // WAVE11 B39 (CUT): the soft `src.check()?` route is deleted. It returned an Err WITHOUT
    // ever setting DRAFT_SOURCES, so `draft_installed()` stayed false, build step (4) skipped
    // `fill_fused_args_draft`, the drafter windows dropped out of the ONE fused program and
    // the boot carried on half-fused. The DRAFT arm has no fused twin to fall back to, so
    // this now refuses the boot by name instead of quietly uninstalling the operand set.
    if let Err(e) = src.check() {
        eprintln!(
            "[fused] LADDER GUARD tag=AKS_FUSED_BOOT_REFUSAL site=install_draft_sources \
             verdict=REFUSE arm=DRAFT: {e}"
        );
        return Err(anyhow::anyhow!(
            "AKS_FUSED=1 refuses arm=DRAFT at crates/engine/src/fused_args_draft.rs: the \
             drafter operand snapshot failed its shape check ({e}); refusing to serve a fused \
             program with the draft round windowed out of it. Missing producer: a native BF16 \
             DFlash 2 SafeTensors checkpoint passing DraftSources::check."
        ));
    }
    if DRAFT_SOURCES.set(src).is_err() {
        anyhow::bail!(
            "fused_args_draft: sources already installed (re-install needs a new process)"
        );
    }
    // K01 (PLAN-7 §4 row 1): the snapshot alone is only half the claim. Rows K02-K05 prove
    // the drafter SIDS are POPULATED and K12/K18 prove the windows are BOUND, but nothing on
    // disk ever recorded WHICH checkpoint file the operands came from: the resolution order
    // lived in one `eprintln!` that scrolls past the fused banner, so a boot that stopped at
    // order 1 (the engine's own weights dir) and one that fell through to order 2 (the
    // downloaded location) were indistinguishable in any record a later row read back.
    // Capture it once, here, by re-running the resolver the boot already ran:
    // `dflash2_runtime::resolve_weights_path` is pure `is_file()` over
    // `draft_checkpoint_candidates()` — no device, no allocator, no env mutation — so it
    // returns the same path the boot chose. `native_engine` is deliberately NOT plumbed for
    // it: the bands around the only production call site belong to K12/K13 and the draft
    // `DraftSources { .. }` literal is exhaustive (see the id-88 note below), so the draft
    // region derives its own provenance instead of editing the lead's file.
    let prov = draft_provenance_for(&crate::dflash2_runtime::resolve_weights_path());
    if DRAFT_PROVENANCE.set(prov.clone()).is_ok() {
        eprintln!("[dflash2] drafter snapshot: {prov}");
    }
    Ok(())
}

/// Which checkpoint file the installed drafter snapshot was built from, and by which rule.
///
/// This is the record PLAN-7 §1's "never silently ship without the drafter" law needs to be
/// checkable after the boot: `order` 1 or 2 says the resolution order was satisfied,
/// `exists` says the file was really there, `bytes` says which container it was (the shipped
/// NVFP4 `.aksie` is 508,288,926 B; the downloaded BF16 `model.safetensors` 1,206,140,008 B —
/// note PLAN-5/PLAN-7 and this brief's §1 print the latter as 1,206,140,088, a transposition;
/// the file and its own `DOWNLOAD-MANIFEST.json` agree on 1,206,140,008).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DraftProvenance {
    /// Absolute container path the resolver selected.
    pub path: String,
    /// `"nvfp4-aksie"`, `"bf16-safetensors"`, or `"unknown"` for an override it cannot name.
    pub precision: String,
    /// Which location family supplied it: `"engine weights dir"`, `"downloaded location"`,
    /// or `"outside the resolution table"` for an `AKS_DFLASH2_WEIGHTS` override.
    pub location: String,
    /// Resolution-order rule: 1 = engine weights dir, 2 = downloaded location, 0 = neither.
    pub order: u8,
    /// `len()` recorded at install; 0 when the path is absent (a refusal, not a silent 0).
    pub bytes: u64,
    /// True when `path` is one of `draft_checkpoint_candidates()` in either precision order.
    pub catalogued: bool,
    /// True when the selected file exists as a regular file at install time.
    pub exists: bool,
}

impl std::fmt::Display for DraftProvenance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "order {}, {}, {}, {} B{}",
            self.order,
            self.precision,
            self.location,
            self.bytes,
            if self.exists {
                String::new()
            } else {
                " [ABSENT — drafter refused]".to_string()
            }
        )?;
        if !self.catalogued {
            write!(f, " (outside the resolution table)")?;
        }
        write!(f, " -> {}", self.path)
    }
}

static DRAFT_PROVENANCE: std::sync::OnceLock<DraftProvenance> = std::sync::OnceLock::new();

/// Map a resolved checkpoint path onto its resolution-order row. Pure on purpose: no
/// `OnceLock`, no `std::env`, so a test can assert the mapping for paths this box does not
/// have. Both candidate tables are searched because the tables carry identical
/// precision/location/order per path and differ only in rank, which is irrelevant here.
pub(crate) fn draft_provenance_for(path: &std::path::Path) -> DraftProvenance {
    let s = path.to_string_lossy().into_owned();
    let cand = crate::dflash2_runtime::draft_checkpoint_candidates()
        .iter()
        .find(|c| c.path == s);
    let (precision, location, order, catalogued) = match cand {
        Some(c) => (
            c.precision.to_string(),
            c.location.to_string(),
            c.order,
            true,
        ),
        None => (
            if s.ends_with(".safetensors") {
                "bf16-safetensors".to_string()
            } else {
                "unknown".to_string()
            },
            "outside the resolution table".to_string(),
            0,
            false,
        ),
    };
    let md = std::fs::metadata(path).ok();
    let bytes = md.as_ref().map(|m| m.len()).unwrap_or(0);
    DraftProvenance {
        path: s,
        precision,
        location,
        order,
        bytes,
        catalogued,
        exists: md.as_ref().map(|m| m.is_file()).unwrap_or(false),
    }
}

/// Zero-copy borrowed reference to the installed `DraftSources` snapshot, avoiding
/// cloning all 29 per-layer `Vec<u64>` banks on every round in `fused_draft_round_token`
/// and `stamp_draft_token`.
#[inline(always)]
pub(crate) fn draft_sources_ref() -> Result<&'static DraftSources> {
    DRAFT_SOURCES.get().ok_or_else(|| {
        anyhow::anyhow!(
            "fused args draft: no snapshot installed — call install_draft_sources() after \
             build_mega (slice 43 binds the weight banks). It runs only once a DFlash 2 \
             checkpoint has loaded, so this Err means the drafter is absent: see the \
             `[dflash2] drafter source:` boot line and PLAN-7 §BATCH 1's resolution order: \
             1. the NVFP4 .aksie in the engine weights dir, 2. the checkpoint in the \
             downloaded location (see DOWNLOADED_DFLASH2_DIR), 3. neither → refuse the boot, \
             never ship base-only."
        )
    })
}

/// The installed snapshot, or an error naming what the orchestrator skipped — and since
/// K01 also the resolution order the boot had to satisfy first, because every historical
/// `Err` out of this function was a drafter that was never *loaded*, not a snapshot that
/// was forgotten: `install_draft_sources` has exactly one production caller
/// (`native_engine::install_fused_draft_side`), behind `model.dflash2_rt`.
pub(crate) fn draft_sources() -> Result<DraftSources> {
    draft_sources_ref().cloned()
}

// ---------------------------------------------------------------------------
// TARGET embedding table for id 88 (word 5632) — OPTIONAL side channel
// ---------------------------------------------------------------------------
//
// TODO(wave-2 lead, native_engine.rs): id 88's `A_TABLE` is the TARGET's own
// shared `embed_tokens` (BF16 `[vocab][2560]`), reachable only as
// `TargetSharedHead::embed_ptr()` (`dflash2_forward.rs:1683`, i.e.
// `model.cm.embed_tokens`). It is NOT in [`DraftSources`], and this slice may
// not add it there: `native_engine.rs`'s `draft::DraftSources { .. }` literal
// is exhaustive, so a new required field would break the lead's file (and the
// lead is editing it concurrently). It therefore arrives through this optional
// one-shot hook instead. The one-line change the lead owns is, right next to
// the existing `install_draft_sources(src)` call (`native_engine.rs:8435`):
//
//     draft::install_draft_target_embed(p8(&model.cm.embed_tokens));
//
// Until that runs, word 5632 stays 0 and the gather refuses to launch itself
// (`fused_st_dq_embed_batch.rs:147` bails on a null `A_TABLE`), so an
// uninstalled target table is a documented NO-OP, never a null dereference.
// [`target_embed_installed`] is the predicate the boot banner should print.

/// One-shot home for id 88's target embedding-table address (blob word 5632).
static DRAFT_TARGET_EMBED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();

/// Bind the TARGET embedding table for id 88. Idempotent (the first caller
/// wins, like [`install_draft_sources`]); a value that is not an address-shaped
/// u64 is refused so a count can never be parked in a pointer slot. Returns
/// whether this call installed it.
pub(crate) fn install_draft_target_embed(ptr: u64) -> bool {
    if ptr < MIN_DEVICE_ADDR || !ptr.is_multiple_of(8) {
        eprintln!(
            "[fused draft] refusing target embed_tokens {ptr:#x} (not an 8-aligned device \
             address): id 88 stays a no-op and the draft round loses its embedding gather."
        );
        return false;
    }
    DRAFT_TARGET_EMBED.set(ptr).is_ok()
}

/// Word 5632's value: the bound address, or 0 (= the port's own no-op guard).
pub(crate) fn draft_target_embed() -> u64 {
    DRAFT_TARGET_EMBED.get().copied().unwrap_or(0)
}

// ---------------------------------------------------------------------------
// TARGET LM-head + part scratch for ids 90/91 — OPTIONAL side channel
// ---------------------------------------------------------------------------
//
// TODO(wave-2 lead, native_engine.rs): five of id 90/91's static operands are
// reachable ONLY from the lead's files — the three target-head views
// (`TargetSharedHead::lm_head_ptr` / `lm_head_scale_ptr` /
// `local_to_global_ptr`, `dflash2_forward.rs:1687-1703`) and the two part
// scratch buffers (`bufs.d_head_part_vals` / `d_head_part_idx`,
// `dflash2_forward.rs:2013-2015`). Like the embedding table above they cannot
// become required `DraftSources` fields (the orchestrator's literal is
// exhaustive and the lead owns that file), so they arrive through this one-shot
// hook. The line the lead owns, next to `install_draft_sources(src)`
// (`native_engine.rs:8435`):
//
//     draft::install_draft_lm_head_side(draft::LmHeadSide {
//         lm_head: p8(&model.cm.lm_head),
//         lm_head_s: model.cm.lm_head_s.as_ref().map(p8).unwrap_or(0),
//         part_vals: pf(&bufs.d_head_part_vals),
//         part_idx: bufs.d_head_part_idx.device_ptr(stream).0,
//         // or `target_head.local_to_global_ptr(stream)` wherever a
//         // TargetSharedHead is in scope; 0 when the head is unsliced.
//         local_to_global: rt.sliced_head.as_ref()
//             .map(|s| s.d_local_to_global.device_ptr(stream).0).unwrap_or(0),
//     });
//
/// Until it runs the head tail has NO producer, and W13 H-FUSED_ARGS_DRAFT
/// turned that into a REFUSAL instead of the zero-fill it used to be:
/// [`stamp_draft_token`] aborts on `ctx.head_live == false` and
/// [`stamp_value`]'s `SF_DRAFT_SLOTS | SF_N_CHUNKS => 0` arm is gone. A 0 in
/// words 5766/5771/5773/5828/5829 is WAVE13-CORRECTIONS C4 verbatim: all three
/// head intervals are bounded by exactly those counts
/// (`fused_st_dq_lm_head.rs:375` `nb == 0 || ny == 0`, `:484`
/// `n_rows <= 0 || n_chunks <= 0`, `:575` `n_rows <= 0 || n_elems <= 0`), each
/// of which returns AHEAD of that port's own `refuse_if_served` null check at
/// `:488`, while the composed program still bills id 90's two boundaries and id
/// 91's one (`fused_draft.rs:596-598`) — so the round would "succeed"
/// writing nothing and hand last round's logits back as this round's proposals.
/// The two pointers this file DOES own (`d_logits` @5763/5768 and
/// `d_draft_ids + 4` @5827) are bound from the real snapshot either way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LmHeadSide {
    /// E4M3 u8 or BF16 u16 `[head_vocab][2560]` head weight — word 5760 / 5824's GEMV lhs.
    pub lm_head: u64,
    /// UE8M0 u8 `[head_vocab][80]` scale row; 0 when the target head is BF16,
    /// which `fused_st_dq_lm_head::run_logits` branches on to select `rc_head_logits_bf16_nt`.
    pub lm_head_s: u64,
    /// f32 `[draft_slots*64]` part scratch (`bufs.d_head_part_vals`).
    pub part_vals: u64,
    /// i32 `[draft_slots*64]` part scratch (`bufs.d_head_part_idx`).
    pub part_idx: u64,
    /// u32 `[head_vocab]` LUT; 0 when the head is unsliced, which the body
    /// reads as "the winner index IS the token" (`:436`).
    pub local_to_global: u64,
}

impl LmHeadSide {
    /// Native MXFP8 head contract: `lm_head`, `lm_head_s`, `part_vals`, and
    /// `part_idx` must all be 8-aligned device addresses (BF16 head fallback
    /// deleted; only `local_to_global` may be 0 for an unsliced head).
    pub(crate) fn is_bound(&self) -> bool {
        [self.lm_head, self.lm_head_s, self.part_vals, self.part_idx]
            .iter()
            .all(|p| *p >= MIN_DEVICE_ADDR && *p % 8 == 0)
    }
}

/// One-shot home for ids 90/91's target-side operands.
static DRAFT_LM_HEAD: std::sync::OnceLock<LmHeadSide> = std::sync::OnceLock::new();

/// Bind the native MXFP8 LM-head side of ids 90/91. First caller wins; any null
/// or misaligned weight/scale/scratch pointer is refused.
pub(crate) fn install_draft_lm_head_side(t: LmHeadSide) -> bool {
    if !t.is_bound() {
        eprintln!(
            "[fused draft] refusing the LM-head operand set {t:?}: native MXFP8 head weight, \
             UE8M0 scale bank, and both part scratch buffers must be 8-aligned device addresses."
        );
        return false;
    }
    DRAFT_LM_HEAD.set(t).is_ok()
}

/// Whether ids 90/91 can actually run this round (the banner predicate).
#[inline(always)]
pub(crate) fn lm_head_side_installed() -> bool {
    DRAFT_LM_HEAD.get().is_some()
}

/// The bound operands, or an all-zero set (the no-op configuration) when the
/// lead has not handed them over yet.
#[inline(always)]
pub(crate) fn draft_lm_head_side() -> LmHeadSide {
    DRAFT_LM_HEAD.get().copied().unwrap_or_default()
}

/// The eager `n_chunks` of the part/mapped pair, verbatim from
/// `dflash2_forward.rs:3291-3292`:
/// `((376 / draft_slots.max(1)).clamp(1, 64)).min(head_vocab).max(1)`.
#[inline(always)]
fn head_n_chunks(draft_slots: u64, head_vocab: u64) -> u64 {
    (FUSED_CTAS / draft_slots.max(1))
        .clamp(1, 64)
        .min(head_vocab)
        .max(1)
}

// ---------------------------------------------------------------------------
// Slot writes (window-guarded)
// ---------------------------------------------------------------------------

/// Absolute word index of slot `off` in drafter stage `sid`'s window. Every
/// assert here IS the `[SID*64, SID*64+64)` contract of CONTRACT.md spelled out
/// for the drafter region; a write that could leave the window (or graze the
/// base region) aborts in debug builds.
#[inline(always)]
fn slot_of(sid: u32, off: usize) -> usize {
    assert!(
        is_wired_draft_sid(sid),
        "drafter stage id {sid} is not one of the 16 live native-BF16 DRAFT_IDS"
    );
    assert!(
        off < ARG_STRIDE,
        "slot offset {off} past ARG_STRIDE {ARG_STRIDE}"
    );
    let i = sid as usize * ARG_STRIDE + off;
    assert!(
        (DRAFT_REGION_LO..DRAFT_WRITTEN_HI).contains(&i),
        "stage {sid} slot {off}: write leaves the drafter region [{DRAFT_REGION_LO},{DRAFT_WRITTEN_HI})"
    );
    i
}

/// True for windows whose kernel reads its weights from slice 12's band
/// (ids 64, 67, 77), leaving `[16, 41)` free for `bind_draft_weights`.
#[inline(always)]
const fn band_reserved_for_weights(sid: u32) -> bool {
    matches!(sid, D_TAP_PROJ | D_RMSNORM | D_OUT_PROJ)
}

/// True for the device-meta arms (73/75): they take the `d_draft_meta` pointer,
/// never canonical position stamps.
#[inline(always)]
const fn device_meta_arm(sid: u32) -> bool {
    matches!(sid, D_BLOCK_ATTN_DEV | D_QKV_PREP_DEV)
}

/// The in-window slot holding the `d_draft_meta` pointer for a device arm.
#[inline(always)]
const fn meta_slot(sid: u32) -> Option<usize> {
    match sid {
        D_BLOCK_ATTN_DEV => Some(K73_META),
        D_QKV_PREP_DEV => Some(K75_META),
        _ => None,
    }
}

/// Stamp field tags used by [`KERNEL_STAMPS`].
const SF_BLOCK_LEN: u8 = 0;
/// `draft_block * hidden` — id 89's element count `A_N` (5698).
const SF_N_ELEMS: u8 = 6;
/// `draft_block - 1` — LM-head intervals' row count (`A_L_NT`, `A_P_NROWS`, `A_M_NROWS`).
const SF_DRAFT_SLOTS: u8 = 8;
/// `n_chunks` — part/mapped pair's column count (5773 / 5829).
const SF_N_CHUNKS: u8 = 9;
/// Context-KV commit row count: id 64 `A_N_TOKENS` (4100), id 87 `A_N` (5569).
const SF_N_ACCEPTED: u8 = 10;
/// Absolute sequence position of the first committed row: id 87 `A_POS` (5570).
const SF_COMMIT_POS: u8 = 11;
/// Tap-capture row extent: id 83 `A_NROWS` (5313), structurally 1 for single-row decode tap.
const SF_TAP_ROWS: u8 = 12;

/// `(offset, tag)` pairs inside the pointer mirror where a live drafter kernel
/// reads a per-round scalar.
const KERNEL_STAMPS: &[(u32, &[(usize, u8)])] = &[
    (D_TAP_PROJ, &[(K64_N_TOKENS, SF_N_ACCEPTED)]),
    (D_CONV2_STEP, &[(K69_BSIZE, SF_BLOCK_LEN)]),
    (D_BLOCK_ATTN_DEV, &[(K73_BSIZE, SF_BLOCK_LEN)]),
    (D_QKV_PREP_DEV, &[(K75_BSIZE, SF_BLOCK_LEN)]),
    (D_OUT_PROJ, &[(K77_BSIZE, SF_BLOCK_LEN)]),
    (D_TAP_HC_MEAN_BATCH, &[(K83_NROWS, SF_TAP_ROWS)]),
    (
        D_KV_PREP_BF16,
        &[(K87_N, SF_N_ACCEPTED), (K87_POS, SF_COMMIT_POS)],
    ),
    (D_EXTRACT_STREAM0, &[(K85_BSIZE, SF_BLOCK_LEN)]),
    (D_EMBED_BATCH, &[(K88_T, SF_BLOCK_LEN)]),
    (D_VEC_ADD, &[(K89_N, SF_N_ELEMS)]),
    (
        D_LM_HEAD_PART,
        &[
            (K90_NT, SF_DRAFT_SLOTS),
            (K90_P_NROWS, SF_DRAFT_SLOTS),
            (K90_P_NCHUNKS, SF_N_CHUNKS),
        ],
    ),
    (
        D_LM_HEAD_REDUCE,
        &[(K91_NROWS, SF_DRAFT_SLOTS), (K91_NELEMS, SF_N_CHUNKS)],
    ),
];

/// Compile-time O(1) lookup table indexed by `sid - D_BASE` (`0..28`).
const KERNEL_STAMPS_BY_SID: [&[(usize, u8)]; DRAFT_SPAN] = {
    let mut tbl: [&[(usize, u8)]; DRAFT_SPAN] = [&[]; DRAFT_SPAN];
    let mut i = 0;
    while i < KERNEL_STAMPS.len() {
        let (sid, list) = KERNEL_STAMPS[i];
        tbl[(sid - D_BASE) as usize] = list;
        i += 1;
    }
    tbl
};

#[inline(always)]
pub(crate) fn kernel_stamps_for(sid: u32) -> &'static [(usize, u8)] {
    if is_wired_draft_sid(sid) {
        KERNEL_STAMPS_BY_SID[(sid - D_BASE) as usize]
    } else {
        &[]
    }
}

/// True when slot `off` of live stage `sid` is a per-round word (canonical
/// 56..63 mirror or kernel-positioned stamp).
#[inline(always)]
const fn is_stamped_slot(sid: u32, off: usize) -> bool {
    if !is_wired_draft_sid(sid) {
        return false;
    }
    if off >= S_BLOCK_LEN {
        return true;
    }
    let list = KERNEL_STAMPS_BY_SID[(sid - D_BASE) as usize];
    let mut k = 0;
    while k < list.len() {
        if list[k].0 == off {
            return true;
        }
        k += 1;
    }
    false
}

/// True for an absolute blob word that [`stamp_draft_token`] may rewrite.
#[inline(always)]
pub(crate) const fn is_draft_stamp_word(i: usize) -> bool {
    if i < DRAFT_REGION_LO || i >= DRAFT_WRITTEN_HI {
        return false;
    }
    let sid = i / ARG_STRIDE;
    is_stamped_slot(sid as u32, i - sid * ARG_STRIDE)
}

#[inline(always)]
fn put(blob: &mut [u64], sid: u32, off: usize, val: u64) {
    let i = slot_of(sid, off);
    debug_assert!(
        !(band_reserved_for_weights(sid) && (D_W..BAND_FREE_HI).contains(&off)),
        "stage {sid} slot {off}: write into slice 12's pointer band [{D_W},{BAND_FREE_HI})"
    );
    debug_assert!(
        i < blob.len(),
        "stage {sid} slot {off}: word {i} past the {}-word blob",
        blob.len()
    );
    blob[i] = val;
}

#[inline(always)]
fn get(blob: &[u64], sid: u32, off: usize) -> u64 {
    blob[slot_of(sid, off)]
}

/// Write a 5-word per-layer bank starting at `off`, asserting it stays in the
/// window (`off + NL <= 48`, the pointer region).
fn put_bank(blob: &mut [u64], sid: u32, off: usize, bank: &[u64]) {
    debug_assert!(bank.len() == NL, "bank for stage {sid} has wrong length");
    debug_assert!(
        off + NL <= C_LO,
        "bank at {off} would leave the pointer region"
    );
    for (i, &p) in bank.iter().enumerate() {
        put(blob, sid, off + i, p);
    }
}

/// Write a POINTER slot a device-arm kernel dereferences (`ap::<i64>(slot)`).
/// The word must hold the address of the `d_draft_meta` i64 quad, never one of
/// its entries: slice 21's slot-number trap is exactly that id 74's slot 9 is
/// the `blk_pos_base` COUNT while id 75's slot 9 is this POINTER, and that id
/// 73's slot 20 is the pointer while the same number in window 72 is
/// `ctx_v_lin[1]` — which is why id 72's port reads its counts off the
/// canonical mirror instead (ARGS-SLOT-MAP §9 row 72). Both the value shape
/// and the offset are asserted so a count can never be parked here.
#[inline]
fn put_meta(blob: &mut [u64], sid: u32, off: usize, ptr: u64) {
    debug_assert_eq!(
        meta_slot(sid),
        Some(off),
        "stage {sid}: the meta pointer belongs at {:?}, not {off}",
        meta_slot(sid),
    );
    debug_assert!(
        ptr >= MIN_DEVICE_ADDR && ptr.is_multiple_of(8),
        "stage {sid} slot {off}: meta pointer slot holds {ptr:#x} — that looks like a \
         count, not the address of the device [n_ctx, ctx_pos_base, blk_pos_base, ring_tail] quad"
    );
    put(blob, sid, off, ptr);
}

/// Per-session drafter device pointers bound into windows `64..=91` for
/// session `si` (`rt.bufs[si]`).
pub(crate) struct DraftSessionPtrs<'a> {
    pub d_taps: u64,
    pub d_ctx_hidden: u64,
    pub d_block_ids: u64,
    pub d_draft_ids: u64,
    pub d_embed_hc: u64,
    pub d_residual: u64,
    pub d_h_norm: u64,
    pub d_h_conv: u64,
    pub d_h_tmp: u64,
    pub d_conv_coef: u64,
    pub d_q_blk: u64,
    pub d_k_blk: u64,
    pub d_v_blk: u64,
    pub d_attn_out: u64,
    pub d_mlp_act: u64,
    /// Candidate-selector output & Phase-2 Top-16/stats scratch (`d_selector_proj`, `102,400` f32s).
    pub d_selector_proj: u64,
    pub d_logits: u64,
    pub d_draft_meta: u64,
    pub ctx_k_ring: &'a [u64],
    pub ctx_v_ring: &'a [u64],
    pub ctx_k_lin: &'a [u64],
    pub ctx_v_lin: &'a [u64],
    pub part_vals: u64,
    pub part_idx: u64,
}

/// True for every slot inside windows `64..=91` that holds a per-session
/// `DFlash2ForwardBuffers` pointer updated by [`rebind_draft_session`].
pub(crate) const fn is_per_session_draft_slot(i: usize) -> bool {
    if i < DRAFT_REGION_LO || i >= DRAFT_WRITTEN_HI {
        return false;
    }
    let sid = (i / ARG_STRIDE) as u32;
    let off = i % ARG_STRIDE;
    match sid {
        D_TAP_PROJ => off == K64_TAPS || off == K64_OUT,
        D_RMSNORM => off == K67_X || off == K67_OUT,
        D_FINAL_NORM => off == 0 || off == 2,
        D_CONV2_STEP => off <= 3,
        D_BLOCK_ATTN_DEV => {
            off < K73_KCTX + NL
                || (off >= K73_VCTX && off < K73_VCTX + NL)
                || matches!(off, K73_Q | K73_KBLK | K73_VBLK | K73_OUT | K73_META)
        }
        D_QKV_PREP_DEV => off == KQ_H || (off >= KQ_OQ && off <= KQ_OV) || off == K75_META,
        D_OUT_PROJ => off == 0 || off == K77_OUT,
        D_MLP_SWIGLU => off <= 2,
        D_CANDIDATE_PROJ => off == K81_SLOTS || off == K81_OUT,
        D_TAP_HC_MEAN_BATCH => off == 0 || off == K83_TAP_CAP_ROWS,
        D_EXTRACT_STREAM0 => off == K85_HC || off == K85_OUT,
        D_KV_PREP_BF16 => off == 0 || (off >= K87_OUTK && off < K87_OUTV + NL),
        D_EMBED_BATCH => off == K88_TOKS || off == K88_OUT,
        D_VEC_ADD => off == K89_X || off == K89_Y,
        D_LM_HEAD_PART => matches!(
            off,
            K90_X | K90_LOGITS | K90_P_VALS | K90_P_OUTV | K90_P_OUTI
        ),
        D_LM_HEAD_REDUCE => matches!(off, K91_VALS | K91_IDX | K91_OUT),
        _ => false,
    }
}

/// Write every per-session drafter buffer pointer in the 16 live windows from
/// `p`. Shared by [`fill_fused_args_draft`] and [`rebind_draft_session`].
fn write_draft_session_slots(blob: &mut [u64], p: &DraftSessionPtrs<'_>) {
    let pred_slots_view = p.d_h_norm + DFLASH2_HIDDEN_SIZE as u64 * 4;
    put(blob, D_TAP_PROJ, K64_TAPS, p.d_taps);
    put(blob, D_TAP_PROJ, K64_OUT, p.d_ctx_hidden);
    put(blob, D_RMSNORM, K67_X, p.d_residual);
    put(blob, D_RMSNORM, K67_OUT, p.d_h_norm);
    put(blob, D_FINAL_NORM, 0, p.d_residual);
    put(blob, D_FINAL_NORM, 2, p.d_h_norm);
    put(blob, D_CONV2_STEP, 0, p.d_h_norm);
    put(blob, D_CONV2_STEP, 1, p.d_h_tmp);
    put(blob, D_CONV2_STEP, K69_COEF, p.d_conv_coef);
    put(blob, D_CONV2_STEP, K69_OUT, p.d_h_conv);
    put_bank(blob, D_BLOCK_ATTN_DEV, K73_KCTX, p.ctx_k_ring);
    put_bank(blob, D_BLOCK_ATTN_DEV, K73_VCTX, p.ctx_v_ring);
    put(blob, D_BLOCK_ATTN_DEV, K73_Q, p.d_q_blk);
    put(blob, D_BLOCK_ATTN_DEV, K73_KBLK, p.d_k_blk);
    put(blob, D_BLOCK_ATTN_DEV, K73_VBLK, p.d_v_blk);
    put(blob, D_BLOCK_ATTN_DEV, K73_OUT, p.d_attn_out);
    put_meta(blob, D_BLOCK_ATTN_DEV, K73_META, p.d_draft_meta);
    put(blob, D_QKV_PREP_DEV, KQ_H, p.d_h_conv);
    put(blob, D_QKV_PREP_DEV, KQ_OQ, p.d_q_blk);
    put(blob, D_QKV_PREP_DEV, KQ_OK, p.d_k_blk);
    put(blob, D_QKV_PREP_DEV, KQ_OV, p.d_v_blk);
    put_meta(blob, D_QKV_PREP_DEV, K75_META, p.d_draft_meta);
    put(blob, D_OUT_PROJ, 0, p.d_attn_out);
    put(blob, D_OUT_PROJ, K77_OUT, p.d_h_tmp);
    put(blob, D_MLP_SWIGLU, 0, p.d_h_conv);
    put(blob, D_MLP_SWIGLU, 1, p.d_mlp_act);
    put(blob, D_MLP_SWIGLU, 2, p.d_h_tmp);
    put(blob, D_CANDIDATE_PROJ, K81_SLOTS, pred_slots_view);
    put(blob, D_CANDIDATE_PROJ, K81_OUT, p.d_selector_proj);
    put(blob, D_TAP_HC_MEAN_BATCH, 0, p.d_taps);
    put(blob, D_EXTRACT_STREAM0, K85_HC, p.d_embed_hc);
    put(blob, D_EXTRACT_STREAM0, K85_OUT, p.d_residual);
    put_bank(blob, D_KV_PREP_BF16, K87_OUTK, p.ctx_k_ring);
    put_bank(blob, D_KV_PREP_BF16, K87_OUTV, p.ctx_v_ring);
    put(blob, D_KV_PREP_BF16, 0, p.d_ctx_hidden);
    put(blob, D_EMBED_BATCH, K88_TOKS, p.d_block_ids);
    put(blob, D_EMBED_BATCH, K88_OUT, p.d_embed_hc);
    put(blob, D_VEC_ADD, K89_X, p.d_residual);
    put(blob, D_VEC_ADD, K89_Y, p.d_h_conv);
    put(blob, D_LM_HEAD_PART, K90_X, pred_slots_view);
    put(blob, D_LM_HEAD_PART, K90_LOGITS, p.d_logits);
    put(blob, D_LM_HEAD_PART, K90_P_VALS, p.d_logits);
    put(blob, D_LM_HEAD_PART, K90_P_OUTV, p.part_vals);
    put(blob, D_LM_HEAD_PART, K90_P_OUTI, p.part_idx);
    put(blob, D_LM_HEAD_REDUCE, K91_VALS, p.part_vals);
    put(blob, D_LM_HEAD_REDUCE, K91_IDX, p.part_idx);
    put(
        blob,
        D_LM_HEAD_REDUCE,
        K91_OUT,
        p.d_draft_ids + DRAFT_IDS_ROW1_BYTES,
    );
}

/// Rebind all per-session drafter buffer pointers in `blob` to session `si`
/// (`p` derived from `rt.bufs[si]`). Same-session consecutive steps write the
/// identical addresses so `changed_region_spans` pushes zero extra windows.
pub(crate) fn rebind_draft_session(blob: &mut [u64], p: &DraftSessionPtrs<'_>) -> Result<()> {
    ensure!(
        blob.len() == BLOB_WORDS,
        "rebind_draft_session: blob is {} words, expected {BLOB_WORDS}",
        blob.len(),
    );
    ensure!(
        p.ctx_k_ring.len() == NL
            && p.ctx_v_ring.len() == NL
            && p.ctx_k_lin.len() == NL
            && p.ctx_v_lin.len() == NL,
        "rebind_draft_session: ctx bank length mismatch (expected {NL})"
    );
    ensure!(
        p.d_taps != 0
            && p.d_ctx_hidden != 0
            && p.d_block_ids != 0
            && p.d_draft_ids != 0
            && p.d_residual != 0
            && p.d_draft_meta != 0
            && p.part_vals != 0
            && p.part_idx != 0,
        "rebind_draft_session: zero per-session pointer"
    );
    write_draft_session_slots(blob, p);
    Ok(())
}

/// Snapshot the 5 per-round draft LM-head count words (`K90_NT`, `K90_P_NROWS`,
/// `K90_P_NCHUNKS`, `K91_NROWS`, `K91_NELEMS`) before temporarily overriding them for
/// Wave 3C batched multi-agent drafting.
pub(crate) fn snapshot_draft_head_counts(blob: &[u64]) -> [u64; 5] {
    if blob.len() != BLOB_WORDS {
        return [0u64; 5];
    }
    [
        get(blob, D_LM_HEAD_PART, K90_NT),
        get(blob, D_LM_HEAD_PART, K90_P_NROWS),
        get(blob, D_LM_HEAD_PART, K90_P_NCHUNKS),
        get(blob, D_LM_HEAD_REDUCE, K91_NROWS),
        get(blob, D_LM_HEAD_REDUCE, K91_NELEMS),
    ]
}

/// Restore the 5 per-round draft LM-head count words captured by
/// [`snapshot_draft_head_counts`] (writing each non-zero word verbatim).
pub(crate) fn restore_draft_head_counts(blob: &mut [u64], counts: [u64; 5]) {
    if blob.len() != BLOB_WORDS {
        return;
    }
    if counts[0] != 0 {
        put(blob, D_LM_HEAD_PART, K90_NT, counts[0]);
    }
    if counts[1] != 0 {
        put(blob, D_LM_HEAD_PART, K90_P_NROWS, counts[1]);
    }
    if counts[2] != 0 {
        put(blob, D_LM_HEAD_PART, K90_P_NCHUNKS, counts[2]);
    }
    if counts[3] != 0 {
        put(blob, D_LM_HEAD_REDUCE, K91_NROWS, counts[3]);
    }
    if counts[4] != 0 {
        put(blob, D_LM_HEAD_REDUCE, K91_NELEMS, counts[4]);
    }
}

/// Device-side `P_EMBED + 1` (`d_tok_bank`) word read by `stage_multi_spec_draft_to_verify_warp0`.
pub(crate) const BRIDGE_TOK_BANK_WORD: usize = 37 * ARG_STRIDE + 1;
/// Device-side `W94_SPEC_MODE_FLAGS` word (`94 * 64 + 50 = 6066`).
pub(crate) const SPEC_MODE_FLAGS_WORD: usize = 94 * ARG_STRIDE + 50;
/// Bit 3 in `SPEC_MODE_FLAGS_WORD`: enable zero-alloc `CopyIndex` linear suffix drafter bypass.
pub(crate) const SPEC_FLAG_COPY_INDEX_BYPASS: u64 = 1 << 3;
/// Bit 5 in `SPEC_MODE_FLAGS_WORD`: enable on-GPU `draft -> verify` staging bridge.
pub(crate) const SPEC_FLAG_GPU_DRAFT_VERIFY_BRIDGE: u64 = 1 << 5;
/// Bit 6 in `SPEC_MODE_FLAGS_WORD`: enable on-GPU inter-round speculative advance.
pub(crate) const SPEC_FLAG_GPU_SPEC_ADVANCE: u64 = 1 << 6;
/// Bit 8 in `SPEC_MODE_FLAGS_WORD` (`256`): enable canonical 8-node distinct-child Gumbel-Tree (`TREE2`) verify.
pub(crate) const SPEC_FLAG_TREE2_VERIFY: u64 = 1 << 8;

/// First word of SID-95 draft output slab (`95 * 64 = 6080`, mirrors `spec_proposal::FUSED_DRAFT_OUT_SLOT`).
pub(crate) const D_DRAFT_OUT_START: usize = 95 * ARG_STRIDE;
/// Window-94 word `6076` carrying the 8-byte packed Tree-2 causal ancestor bitmask (`TREE2_CANONICAL_MASK`).
pub(crate) const W94_TREE2_PACKED_MASK_WORD: usize = 94 * ARG_STRIDE + 60;
/// Window-94 word `6077` carrying packed Tree-2 position deltas (low 32b) and parent indices (high 32b).
pub(crate) const W94_TREE2_POS_DELTAS_WORD: usize = 94 * ARG_STRIDE + 61;
/// Window-94 word `6078` carrying the 16-byte `[u32; 4]` winning-path device scratch pointer `[win_leaf_row, r1, r2, r3]`.
pub(crate) const W94_TREE2_WIN_PATH_PTR_WORD: usize = 94 * ARG_STRIDE + 62;

/// Canonical 8-node distinct-child Tree-2 causal ancestor mask (`byte r` = causal ancestor bitmask of node `r`,
/// nodes `[0: r0, 1: a1, 2: a2, 3: a3, 4: b1, 5: b2, 6: c1, 7: d2]`).
/// Mirrors `Wave6SpecBatchPrefill.tla`, `prove_wave6_arch.py`, `kani_proofs.rs`, and `rustgpu/src/kernels/fused_draft.rs`.
pub(crate) const TREE2_CANONICAL_MASK: u64 = 0x83_41_31_11_0F_07_03_01;
/// Canonical 8-node distinct-child Tree-2 packed deltas & parents:
/// low 32b nibbles = position deltas `[0, 1, 2, 3, 1, 2, 1, 2]`,
/// high 32b nibbles = parent indices `[0, 0, 1, 2, 0, 4, 0, 1]`.
pub(crate) const TREE2_CANONICAL_DELTAS: u64 = 0x1040_2100_2121_3210;
/// Canonical solo verify width (`TREE_W = 8` nodes) required when `SPEC_FLAG_TREE2_VERIFY` is armed.
pub(crate) const TREE2_VERIFY_WIDTH: usize = 8;

const _: () = assert!(
    BRIDGE_TOK_BANK_WORD == 2369
        && SPEC_MODE_FLAGS_WORD == 6066
        && D_DRAFT_OUT_START == 6080
        && D_DRAFT_OUT_START == crate::spec_proposal::FUSED_DRAFT_OUT_SLOT
        && D_DRAFT_OUT_START < BLOB_WORDS
        && SPEC_FLAG_TREE2_VERIFY == 256
        && (SPEC_FLAG_TREE2_VERIFY & 0xFF) == 0
        && (SPEC_FLAG_TREE2_VERIFY & SPEC_FLAG_COPY_INDEX_BYPASS) == 0
        && (SPEC_FLAG_TREE2_VERIFY & SPEC_FLAG_GPU_DRAFT_VERIFY_BRIDGE) == 0
        && (SPEC_FLAG_TREE2_VERIFY & SPEC_FLAG_GPU_SPEC_ADVANCE) == 0
        && W94_TREE2_PACKED_MASK_WORD == 6076
        && W94_TREE2_POS_DELTAS_WORD == 6077
        && W94_TREE2_WIN_PATH_PTR_WORD == 6078
        && W94_TREE2_PACKED_MASK_WORD > crate::dflash2_forward::W94_DRAFT_MARGIN_TELEM_PTR
        && W94_TREE2_PACKED_MASK_WORD < W94_TREE2_POS_DELTAS_WORD
        && W94_TREE2_POS_DELTAS_WORD < W94_TREE2_WIN_PATH_PTR_WORD
        && W94_TREE2_WIN_PATH_PTR_WORD < D_DRAFT_OUT_START
);

// Compile-time verification that `TREE2_CANONICAL_MASK` and `TREE2_CANONICAL_DELTAS` encode
// the exact canonical 8-node distinct-child tree (`prove_wave6_arch.py` / `Wave6SpecBatchPrefill.tla`).
const _: () = {
    const PARENTS: [u64; 8] = [0, 0, 1, 2, 0, 4, 0, 1];
    const DELTAS: [u64; 8] = [0, 1, 2, 3, 1, 2, 1, 2];
    let mut mask_acc = 0u64;
    let mut delta_acc = 0u64;
    let mut r = 0usize;
    while r < 8 {
        let mut m = 1u64 << r;
        let mut p = r;
        while p != 0 {
            p = PARENTS[p] as usize;
            m |= 1u64 << p;
        }
        mask_acc |= m << (r * 8);
        delta_acc |= DELTAS[r] << (r * 4);
        delta_acc |= PARENTS[r] << (32 + r * 4);
        r += 1;
    }
    assert!(mask_acc == TREE2_CANONICAL_MASK);
    assert!(delta_acc == TREE2_CANONICAL_DELTAS);
};

// Compile-time ABI lock for `#[repr(C, align(64))] DraftBatchRowMeta` matching raw-pointer
// field indexing in `rustgpu/src/kernels/fused_st_dq_kv_prep_bf16.rs` & `prove_wave6_arch.py`.
const _: () = {
    use crate::fused_args::DraftBatchRowMeta;
    assert!(core::mem::size_of::<DraftBatchRowMeta>() == 128);
    assert!(core::mem::align_of::<DraftBatchRowMeta>() == 64);
    assert!(core::mem::offset_of!(DraftBatchRowMeta, k_ctx_ptrs) == 0x00);
    assert!(core::mem::offset_of!(DraftBatchRowMeta, v_ctx_ptrs) == 0x28);
    assert!(core::mem::offset_of!(DraftBatchRowMeta, ctx_pos_base) == 0x50);
    assert!(core::mem::offset_of!(DraftBatchRowMeta, blk_pos_base) == 0x58);
    assert!(core::mem::offset_of!(DraftBatchRowMeta, n_ctx) == 0x60);
    assert!(core::mem::offset_of!(DraftBatchRowMeta, ring_tail) == 0x64);
    assert!(core::mem::offset_of!(DraftBatchRowMeta, group_start) == 0x68);
    assert!(core::mem::offset_of!(DraftBatchRowMeta, group_len) == 0x6A);
    assert!(core::mem::offset_of!(DraftBatchRowMeta, local_tok) == 0x6C);
    assert!(core::mem::offset_of!(DraftBatchRowMeta, session_idx) == 0x6E);
    assert!(core::mem::offset_of!(DraftBatchRowMeta, rng_seed) == 0x70);
    assert!(core::mem::offset_of!(DraftBatchRowMeta, step_idx) == 0x74);
    assert!(core::mem::offset_of!(DraftBatchRowMeta, temp_bits) == 0x78);
    assert!(core::mem::offset_of!(DraftBatchRowMeta, flags) == 0x7C);
};

/// Stamp Window-94 Wave-6 Tree-2 ABI words (`6076 = TREE2_CANONICAL_MASK`,
/// `6077 = TREE2_CANONICAL_DELTAS`, `6078 = win_path_ptr`) and toggle
/// `SPEC_FLAG_TREE2_VERIFY` (`1 << 8`) inside `blob[6066]` (`SPEC_MODE_FLAGS_WORD`)
/// while preserving all other flag bits (`0..7`).
///
/// When `enable` is `true`, `win_path_ptr` must be a non-zero 4-byte-aligned device
/// address for the 16-byte `[u32; 4]` winning-path scratch buffer (`[win_leaf_row, r1, r2, r3]`).
/// When `enable` is `false`, `win_path_ptr` may be `0` or a 4-byte-aligned persistent device
/// scratch pointer retained across linear/Tree-2 toggles.
pub(crate) fn arm_tree2_verify_blob(
    blob: &mut [u64],
    win_path_ptr: u64,
    enable: bool,
) -> Result<()> {
    ensure!(
        blob.len() == BLOB_WORDS,
        "arm_tree2_verify_blob: blob is {} words, expected {BLOB_WORDS}",
        blob.len(),
    );
    if enable {
        ensure!(
            win_path_ptr != 0 && (win_path_ptr & 3) == 0,
            "arm_tree2_verify_blob: win_path_ptr={win_path_ptr:#x} must be non-null and 4-byte aligned when enabling Tree-2"
        );
    } else if win_path_ptr != 0 {
        ensure!(
            (win_path_ptr & 3) == 0,
            "arm_tree2_verify_blob: win_path_ptr={win_path_ptr:#x} must be 4-byte aligned"
        );
    }
    blob[W94_TREE2_PACKED_MASK_WORD] = TREE2_CANONICAL_MASK;
    blob[W94_TREE2_POS_DELTAS_WORD] = TREE2_CANONICAL_DELTAS;
    blob[W94_TREE2_WIN_PATH_PTR_WORD] = win_path_ptr;
    if enable {
        blob[SPEC_MODE_FLAGS_WORD] |= SPEC_FLAG_TREE2_VERIFY;
    } else {
        blob[SPEC_MODE_FLAGS_WORD] &= !SPEC_FLAG_TREE2_VERIFY;
    }
    Ok(())
}

/// Wave 3C batched multi-agent speculative draft head configuration (`B <= 16`).
///
/// - When `batch_meta_ptr != 0`: rebinds `D_LM_HEAD_PART` / `D_LM_HEAD_REDUCE` to start at row `0`
///   of `d_h_norm` / `d_draft_ids` with `b_rows` (`2..=16`) rows and stamps
///   `blob[B_DRAFT_BATCH_META_PTR (5968)] = batch_meta_ptr`.
/// - When `batch_meta_ptr == 0`: restores the canonical single-session row-1 views
///   (`d_h_norm + 2560*4`, `d_draft_ids + 4`) and clears `blob[5968] = 0` without shrinking
///   the LM-head count words (callers pair this with [`restore_draft_head_counts`]).
pub(crate) fn configure_draft_batch_head(
    blob: &mut [u64],
    d_h_norm: u64,
    d_draft_ids: u64,
    b_rows: u64,
    batch_meta_ptr: u64,
) -> Result<()> {
    ensure!(
        blob.len() == BLOB_WORDS,
        "configure_draft_batch_head: blob is {} words, expected {BLOB_WORDS}",
        blob.len(),
    );
    ensure!(
        d_h_norm != 0 && d_draft_ids != 0,
        "configure_draft_batch_head: zero d_h_norm ({d_h_norm:#x}) or d_draft_ids ({d_draft_ids:#x})"
    );
    if batch_meta_ptr != 0 {
        ensure!(
            (2..=16).contains(&b_rows),
            "configure_draft_batch_head: b_rows={b_rows} outside 2..=16"
        );
        ensure!(
            (batch_meta_ptr & 63) == 0,
            "configure_draft_batch_head: batch_meta_ptr={batch_meta_ptr:#x} not 64-byte aligned"
        );
        put(blob, D_LM_HEAD_PART, K90_X, d_h_norm);
        put(blob, D_LM_HEAD_PART, K90_NT, b_rows);
        put(blob, D_LM_HEAD_PART, K90_P_NROWS, b_rows);
        put(blob, D_LM_HEAD_REDUCE, K91_NROWS, b_rows);
        put(blob, D_LM_HEAD_REDUCE, K91_OUT, d_draft_ids);
        blob[crate::fused_args::B_DRAFT_BATCH_META_PTR] = batch_meta_ptr;
    } else {
        let pred_slots_view = d_h_norm + DFLASH2_HIDDEN_SIZE as u64 * 4;
        put(blob, D_LM_HEAD_PART, K90_X, pred_slots_view);
        put(
            blob,
            D_LM_HEAD_REDUCE,
            K91_OUT,
            d_draft_ids + DRAFT_IDS_ROW1_BYTES,
        );
        blob[crate::fused_args::B_DRAFT_BATCH_META_PTR] = 0;
    }
    Ok(())
}

/// Wave 5 zero-bubble single-sync GPU-bridged multi-spec drafter stamp + configuration.
///
/// Mutates ONLY the drafter windows `[4096..5888)`, `B_DRAFT_BATCH_META_PTR (5968)`,
/// `SPEC_MODE_FLAGS_WORD (6066)`, and (if needed) `BRIDGE_TOK_BANK_WORD (2369)`,
/// never touching `[0..2368)` after a batch descriptor install (`stamp_token` is never called).
#[allow(clippy::too_many_arguments)]
pub(crate) fn stamp_and_configure_multi_spec_draft_bridge(
    blob: &mut [u64],
    ptrs0: &DraftSessionPtrs<'_>,
    max_chunk_0: u64,
    round: u64,
    total_b: usize,
    d_h_norm_0: u64,
    d_draft_ids_0: u64,
    draft_meta_ptr: u64,
    d_tok_bank_ptr: u64,
) -> Result<()> {
    ensure!(
        blob.len() == BLOB_WORDS,
        "stamp_and_configure_multi_spec_draft_bridge: blob is {} words, expected {BLOB_WORDS}",
        blob.len(),
    );
    ensure!(
        d_tok_bank_ptr != 0,
        "stamp_and_configure_multi_spec_draft_bridge: null d_tok_bank_ptr"
    );
    ensure!(
        draft_meta_ptr != 0,
        "stamp_and_configure_multi_spec_draft_bridge: null draft_meta_ptr"
    );
    rebind_draft_session(blob, ptrs0)?;
    blob[D_TAP_HC_MEAN_BATCH as usize * ARG_STRIDE + 4] = max_chunk_0;
    let tok = DraftRoundToken {
        round,
        block_len: total_b as u64,
        blk_pos_base: 0,
        n_ctx: 0,
        ctx_pos_base: 0,
        ring_tail: 0,
        n_accepted: 0,
    };
    stamp_draft_token(blob, &tok)?;
    configure_draft_batch_head(
        blob,
        d_h_norm_0,
        d_draft_ids_0,
        total_b as u64,
        draft_meta_ptr,
    )?;
    blob[SPEC_MODE_FLAGS_WORD] |= SPEC_FLAG_GPU_DRAFT_VERIFY_BRIDGE;
    blob[SPEC_MODE_FLAGS_WORD] &= !SPEC_FLAG_TREE2_VERIFY;
    if blob[BRIDGE_TOK_BANK_WORD] != d_tok_bank_ptr {
        blob[BRIDGE_TOK_BANK_WORD] = d_tok_bank_ptr;
    }
    Ok(())
}

/// Snapshot the 7 draft context-commit words mutated by
/// [`configure_draft_batch_ctx_commit`] so callers can restore the exact
/// single-session blob state after a single-launch multi-agent `fused_draft_ctx`.
pub(crate) fn snapshot_draft_ctx_words(blob: &[u64]) -> [u64; 7] {
    if blob.len() != BLOB_WORDS {
        return [0u64; 7];
    }
    [
        blob[64 * 64],
        blob[64 * 64 + 3],
        blob[64 * 64 + 4],
        blob[83 * 64 + 3],
        blob[87 * 64],
        blob[87 * 64 + 1],
        blob[crate::fused_args::B_DRAFT_BATCH_META_PTR],
    ]
}

/// Restore the 7 draft context-commit words captured by
/// [`snapshot_draft_ctx_words`] verbatim when `blob.len() == BLOB_WORDS`.
pub(crate) fn restore_draft_ctx_words(blob: &mut [u64], saved: [u64; 7]) {
    if blob.len() != BLOB_WORDS {
        return;
    }
    blob[64 * 64] = saved[0];
    blob[64 * 64 + 3] = saved[1];
    blob[64 * 64 + 4] = saved[2];
    blob[83 * 64 + 3] = saved[3];
    blob[87 * 64] = saved[4];
    blob[87 * 64 + 1] = saved[5];
    blob[crate::fused_args::B_DRAFT_BATCH_META_PTR] = saved[6];
}

/// Wave 4 ABI-1: configure a single-launch multi-agent `fused_draft_ctx` commit
/// (`total_rows in 1..=16`, zero `cuMemcpyDtoDAsync`):
/// - `D_TAP_PROJ` (`64`) reads per-row source indices `meta[t].flags` out of `d_batch_taps`
///   and writes contiguous projected context hidden rows into `d_ctx_hidden_0`.
/// - `D_TAP_HC_MEAN_BATCH` (`83`) skips tap-mean capture (`A_TAPS_CAPTURED = 1`).
/// - `D_KV_PREP_BF16` (`87`) projects `d_ctx_hidden_0` (`total_rows`) with weight-once loads
///   and scatter-stores K/V into each row's per-session `meta[t].{k,v}_ctx_ptrs[l]`.
pub(crate) fn configure_draft_batch_ctx_commit(
    blob: &mut [u64],
    d_batch_taps: u64,
    d_ctx_hidden_0: u64,
    total_rows: u64,
    batch_meta_ptr: u64,
) -> Result<()> {
    ensure!(
        blob.len() == BLOB_WORDS,
        "configure_draft_batch_ctx_commit: blob is {} words, expected {BLOB_WORDS}",
        blob.len(),
    );
    ensure!(
        (1..=16).contains(&total_rows),
        "configure_draft_batch_ctx_commit: total_rows={total_rows} outside 1..=16"
    );
    ensure!(
        d_batch_taps != 0 && d_ctx_hidden_0 != 0,
        "configure_draft_batch_ctx_commit: zero d_batch_taps ({d_batch_taps:#x}) or d_ctx_hidden_0 ({d_ctx_hidden_0:#x})"
    );
    ensure!(
        batch_meta_ptr != 0 && (batch_meta_ptr & 63) == 0,
        "configure_draft_batch_ctx_commit: batch_meta_ptr={batch_meta_ptr:#x} null or not 64-byte aligned"
    );
    blob[64 * 64] = d_batch_taps;
    blob[64 * 64 + 3] = d_ctx_hidden_0;
    blob[64 * 64 + 4] = total_rows;
    blob[83 * 64 + 3] = 1;
    blob[87 * 64] = d_ctx_hidden_0;
    blob[87 * 64 + 1] = total_rows;
    blob[crate::fused_args::B_DRAFT_BATCH_META_PTR] = batch_meta_ptr;
    Ok(())
}

// ---------------------------------------------------------------------------
// K02 — per-SID population ledger for the seven drafter windows 64..=70
// ---------------------------------------------------------------------------
//
// WE-F1's method (`record/fuse/sat3/WE-F1.md`, "Ledger" and verdict 3/5) asks
// three questions of every SID the boot warned about: which words actually
// reach the device, which ports refuse at a guard, and how many windows are
// BOTH zero AND live. The base half of the blob has a host gate that answers
// the third question for its own table words (`FusedArgs::check_frozen_map`,
// which asserts only `sid < S_MAX`, `fused_args.rs:4275`) and
// `report_producers` is explicitly "not a gate, a log line"
// (`fused_args.rs:4228`). The drafter half had no answer at all. This
// block is that answer for ids 64..=70; 71..=77, 78..=84 and 85..=91 belong to
// K03/K04/K05 and are deliberately out of scope here.
//
// RE-ANCHORED 2026-11-15 by the PLAN-9 AUDIT re-read of this row (verdict
// RESIDUAL: the fence and its call site landed; what had gone stale is the
// CENSUS it reports). `record/fuse/sat3/plan7/patches/K02/04-*.patch` attempted
// this retarget and was superseded by the W13/W16 generations, which also
// changed two of the answers themselves — see the guard and dispatch paragraphs
// below. Every `path:line` quoted here was re-read from disk on this tree; the
// offsets in `REQ_64_70` were re-checked against each port's own consts and
// against `BANDS`/`wslot`, and all of them are correct as they stand.
//
// `REQ_64_70` is the DEVICE side of the ledger: one row per word that a
// `fused_st_dq_*` port for these ids loads through `cx.ap` / `cx.a64`, with
// the port `file:line` quoted in `what`. Two shapes, and only two:
//
// * `ptr: true` — the port hands the word to `cx.ap::<T>()` and dereferences
//   it. WE-F1's question (b), "which ports refuse at a guard", no longer has
//   the answer this block was cut with ("none of the seven"). SIX of the seven
//   now refuse loudly, each behind `!cx.is_barrier_walk()` so the build's
//   body-free walk is exempt: 64 `fused_st_dq_tap_proj.rs:410-419`,
//   65 `fused_st_dq_tap_proj_gemv.rs:167-170` (unconditional — no body at all),
//   66 `fused_st_dq_tap_proj_nvfp4.rs:459-468`,
//   67 `fused_st_dq_rmsnorm.rs:351-356`,
//   68 `fused_st_dq_final_norm.rs:293-297`,
//   69 `fused_st_dq_conv2_step.rs:353-362` (`is_null` operands OR a row bound
//   outside the cfg domain), each feeding `ptx_asm!("trap;")`. So a zeroed
//   pointer word on those six is a device trap that kills the composed launch
//   mid-step, not the silent null dereference this note used to describe —
//   which is why a host-side refusal BEFORE the single `upload` stays the
//   better outcome, and why this fence is not made redundant by the guards.
//   ID 70 is the one exception, and the reason the shape check is still load-
//   bearing: `is_null` and `trap;` are BOTH zero hits in
//   `fused_st_dq_conv2_nvfp4.rs`, so a zero pointer word there faults with no
//   diagnostic at all. A non-zero value that is not address-shaped
//   (`>= MIN_DEVICE_ADDR && % 8 == 0`, the same test [`put_meta`] at :1659-1671
//   and `DraftSources::check` at :742 use) is a count parked in a pointer slot.
// * `ptr: false` — the port reads the word as a scalar: a row bound, a
//   dimension or `f32` bits. Every scalar these seven ids read fits in 32 bits
//   (block_len <= 128, hidden 2560, FEATURE_DIM 12800, CONV_PROJ_DIM 640, eps
//   bits < 2^32), so any value above `u32::MAX` in such a word is a device
//   pointer the fill parked in a scalar slot — which is exactly ids 69/70
//   word 4 today (`put_bank(blob, sid, 4, &src.attn_conv_base)` in this file's
//   conv-twin loop at :2171, read back as `A_BLOCK_SIZE` by
//   `fused_st_dq_conv2_step.rs:223` and `fused_st_dq_conv2_nvfp4.rs:238`).
//   Id 69 is now defended ON THE DEVICE: `MAX_ROWS = 16` at
//   `fused_st_dq_conv2_step.rs:237` bounds that word against the drafter cfg
//   domain and `:359-361` traps outside it, so a pointer there can no longer
//   turn the replay extent (`:372`, `nv = b`) into an out-of-bounds virtual-CTA
//   walk. Id 70 has no equivalent check: `b` is taken raw at
//   `fused_st_dq_conv2_nvfp4.rs:333` and feeds `nv = b * SPLITS` at `:364`, so
//   for THAT twin the unbounded walk is still the live failure mode, and the
//   `KERNEL_STAMPS` retarget for 69/70 word 4 (`record/fuse/sat3/PLAN7-K02.md`
//   §6 item 1) is still what removes it. Neither twin is dispatched today, so
//   both stay WARN lines rather than vetoes.
//
// `served` is the dispatch authority, not an opinion: with
// `DRAFT_PROFILE_ALL_ARMS = false` (`rustgpu/src/kernels/fused_draft.rs:340`)
// the only ids in this range that the served round launches are 66
// (`fused_draft.rs:950`, boundary 6, in `draft_ctx_round`), 67 (`:550`
// input norm and `:571` post-attention norm, two intervals per drafter
// layer) and 68 (`:589`, boundary 79). 64/65/69/70 are dispatched ONLY in the
// `if DRAFT_PROFILE_ALL_ARMS` block at `:626` — 64 at `:627`, 65 at `:628`,
// 69/70 at `:633`-`:640`. A broken word in an unlaunched window is therefore a
// WARNING and never a refusal — refusing on it would veto the compose for a
// port that cannot run. (Exception, by design: a word with NO producer is a
// refusal for an unlaunched arm too — see the `gap` paragraph below.)
//
// `producer` names WHO PUBLISHES the word when this check runs, and the
// vocabulary is now enforced by [`check_draft_windows_64_70`] instead of being
// a comment. The three LIVE classes are `fill` (this file), `weights` (slice
// 12's band: `wslot(sid,col,l) = sid*64 + base + col*stride + l` with
// `(base, stride)` per [`fused_args_draft_weights::BANDS`] at :1011 — 16/5 for
// ids 64/66/67, `One(1)` for 68, 8/8 for ids 69/70/71 (`:1035`-`:1037`);
// `wslot` :1109, column ORDER from `STAGES` :816 — id 69 binds FOUR columns
// (AttnConvBase 8, AttnConvProj 16, MlpConvBase 24, MlpConvProj 32) and id 70
// SIX (AttnConvBase 8, AttnConvProj 16, AttnConvProjScale 24, MlpConvBase 32,
// MlpConvProj 40, MlpConvProjScale 48), which is what the `what:` strings below
// are labelled against), and `stamp` ([`stamp_draft_token`], which by contract
// has NOT run yet at bind time, so stamp words are shape-checked only).
//
// The fourth class is `gap`: a word the port's read list requires and NO host
// builder publishes. WAVE13 F1 §0/F5 says such a word either gains a producer
// or makes the stage trap — a silent zero, a `#[allow(dead_code)]`, a
// commented-out call site or a `.unwrap_or(0)` are all FAIL, and so is a WARN
// line, because a warning is exactly what lets the next wave promote the arm
// over the zero. So a `gap` row (and any producer string outside the four,
// i.e. a table that lies about its producer) is a hard refusal here, for a
// launched arm AND for an unlaunched one: `served: false` only says the round
// cannot reach the word TODAY. The refusal does not zero-fill anything; it
// stops the single `FusedArgs::upload` from shipping a read list that would
// dereference an unowned word.

/// One required word of windows 64..=70, as read by the device port.
struct ReqWord {
    /// Drafter stage id whose window the word lives in.
    sid: u32,
    /// Offset inside that 64-word window (`0..ARG_STRIDE`).
    off: usize,
    /// How many consecutive words the port reads (5 for a per-layer bank).
    len: usize,
    /// `true`: the port dereferences it, so it must be a device address.
    /// `false`: the port reads it as a 32-bit scalar.
    ptr: bool,
    /// `true` when the served round launches this id (see the header).
    served: bool,
    /// Who publishes it: `fill` / `weights` / `stamp` (live) or `gap` (no
    /// producer — the ledger refuses; see the vocabulary block above).
    producer: &'static str,
    /// Word name + the port `file:line` it was read at.
    what: &'static str,
}

/// The required-word table for the 4 live native-BF16 windows in 64..=70 (64, 67, 68, 69).
static REQ_64_70: &[ReqWord] = &[
    // ---- 64 `fused_st_dq_tap_proj` — native BF16 served ---------------------
    ReqWord { sid: D_TAP_PROJ, off: K64_TAPS, len: 1, ptr: true, served: true, producer: "fill", what: "A_TAPS" },
    ReqWord { sid: D_TAP_PROJ, off: K64_EPS, len: 1, ptr: false, served: true, producer: "fill", what: "A_EPS bits" },
    ReqWord { sid: D_TAP_PROJ, off: K64_OUT, len: 1, ptr: true, served: true, producer: "fill", what: "A_OUT d_ctx_hidden" },
    ReqWord { sid: D_TAP_PROJ, off: K64_N_TOKENS, len: 1, ptr: false, served: true, producer: "stamp", what: "A_N_TOKENS row bound" },
    ReqWord { sid: D_TAP_PROJ, off: D_W, len: 1, ptr: true, served: true, producer: "weights", what: "A_FC_W band col 0 at 16" },
    ReqWord { sid: D_TAP_PROJ, off: D_W + NL, len: 1, ptr: true, served: true, producer: "weights", what: "A_NORM_W band col 1 at 21" },
    // ---- 67 `fused_st_dq_rmsnorm` — WIRED (2 intervals per layer) -----------
    ReqWord { sid: D_RMSNORM, off: K67_X, len: 1, ptr: true, served: true, producer: "fill", what: "A_X d_residual" },
    ReqWord { sid: D_RMSNORM, off: K67_OUT, len: 1, ptr: true, served: true, producer: "fill", what: "A_OUT d_h_norm" },
    ReqWord { sid: D_RMSNORM, off: D_W, len: NL, ptr: true, served: true, producer: "weights", what: "A_W_IN band col 0 rows 0..4" },
    ReqWord { sid: D_RMSNORM, off: D_W + NL, len: NL, ptr: true, served: true, producer: "weights", what: "A_W_POST band col 1 rows 0..4" },
    ReqWord { sid: D_RMSNORM, off: K67_DIM, len: 1, ptr: false, served: true, producer: "fill", what: "A_DIM" },
    ReqWord { sid: D_RMSNORM, off: K67_EPS, len: 1, ptr: false, served: true, producer: "fill", what: "A_EPS bits" },
    ReqWord { sid: D_RMSNORM, off: K67_N_TOKENS, len: 1, ptr: false, served: true, producer: "stamp", what: "A_N_TOKS row bound" },
    // ---- 68 `fused_st_dq_final_norm` — WIRED (tail) -------------------------
    ReqWord { sid: D_FINAL_NORM, off: 0, len: 1, ptr: true, served: true, producer: "fill", what: "A_X d_residual" },
    ReqWord { sid: D_FINAL_NORM, off: 1, len: 1, ptr: true, served: true, producer: "fill", what: "A_W norm.weight (Band::One(1))" },
    ReqWord { sid: D_FINAL_NORM, off: 2, len: 1, ptr: true, served: true, producer: "fill", what: "A_OUT d_h_norm" },
    ReqWord { sid: D_FINAL_NORM, off: C_LO + 1, len: 1, ptr: false, served: true, producer: "fill", what: "A_EPS bits" },
    ReqWord { sid: D_FINAL_NORM, off: S_BLOCK_LEN, len: 1, ptr: false, served: true, producer: "stamp", what: "A_N_TOKS row bound" },
    // ---- 69 `fused_st_dq_conv2_step` — native BF16 served -------------------
    ReqWord { sid: D_CONV2_STEP, off: 0, len: 1, ptr: true, served: true, producer: "fill", what: "A_X_NORM" },
    ReqWord { sid: D_CONV2_STEP, off: 1, len: 1, ptr: true, served: true, producer: "fill", what: "A_X_TMP" },
    ReqWord { sid: D_CONV2_STEP, off: K69_COEF, len: 1, ptr: true, served: true, producer: "fill", what: "A_COEF" },
    ReqWord { sid: D_CONV2_STEP, off: K69_OUT, len: 1, ptr: true, served: true, producer: "fill", what: "A_OUT" },
    ReqWord { sid: D_CONV2_STEP, off: K69_BSIZE, len: 1, ptr: false, served: true, producer: "stamp", what: "A_BLOCK_SIZE row bound" },
    ReqWord { sid: D_CONV2_STEP, off: 8, len: NL, ptr: true, served: true, producer: "weights", what: "A_ATTN_BASE band col 0 at 8..12" },
    ReqWord { sid: D_CONV2_STEP, off: 16, len: NL, ptr: true, served: true, producer: "weights", what: "A_ATTN_PROJ band col 1 at 16..20" },
    ReqWord { sid: D_CONV2_STEP, off: 24, len: NL, ptr: true, served: true, producer: "weights", what: "A_MLP_BASE band col 2 at 24..28" },
    ReqWord { sid: D_CONV2_STEP, off: 32, len: NL, ptr: true, served: true, producer: "weights", what: "A_MLP_PROJ band col 3 at 32..36" },
];

/// `true` when a blob word looks like a CUDA device address (8-aligned, above `MIN_DEVICE_ADDR`).
#[inline(always)]
fn address_shaped(v: u64) -> bool {
    v >= MIN_DEVICE_ADDR && v.is_multiple_of(8)
}

/// K02 per-SID population ledger for the 4 live native-BF16 drafter windows in `64..=70`
/// (`64, 67, 68, 69`). Call once per compose after `fill_fused_args_draft` and
/// `bind_draft_weights`, before the single upload.
pub(crate) fn check_draft_windows_64_70(blob: &[u64]) -> Result<()> {
    ensure!(
        blob.len() == BLOB_WORDS,
        "draft ledger: mirror is {} words, the frozen blob size is {BLOB_WORDS}",
        blob.len()
    );
    const SIDS: [u32; 4] = [D_TAP_PROJ, D_RMSNORM, D_FINAL_NORM, D_CONV2_STEP];
    let mut refusals: Vec<String> = Vec::new();
    let mut zero_and_live = 0usize;
    for sid in SIDS {
        let lo = sid as usize * ARG_STRIDE;
        let hi = lo + ARG_STRIDE;
        let nonzero = blob[lo..hi].iter().filter(|&&w| w != 0).count();
        let mut required = 0usize;
        let mut broken = 0usize;
        for r in REQ_64_70 {
            if r.sid != sid {
                continue;
            }
            required += r.len;
            if !matches!(r.producer, "fill" | "weights" | "stamp") {
                broken += r.len;
                refusals.push(format!(
                    "SID {sid} words {}..{} have unknown producer {:?}: {}",
                    lo + r.off,
                    lo + r.off + r.len,
                    r.producer,
                    r.what,
                ));
                continue;
            }
            for i in 0..r.len {
                let v = get(blob, sid, r.off + i);
                let bad = if r.ptr {
                    v == 0 || !address_shaped(v)
                } else {
                    v > u32::MAX as u64
                };
                if bad {
                    broken += 1;
                    refusals.push(format!(
                        "SID {sid} word {} is {} but {} reads it as {} (producer {})",
                        lo + r.off + i,
                        if v == 0 {
                            "zero".to_string()
                        } else {
                            format!("{v:#x}")
                        },
                        r.what,
                        if r.ptr {
                            "a device address"
                        } else {
                            "a 32-bit scalar"
                        },
                        r.producer,
                    ));
                }
            }
        }
        eprintln!(
            "fused draft ledger: SID {sid} window [{lo},{hi}) served=LAUNCHED \
             required_words={required} nonzero_words={nonzero}/{ARG_STRIDE} broken_required={broken}"
        );
        if broken > 0 {
            zero_and_live += 1;
        }
    }
    eprintln!(
        "fused draft ledger: zero-and-live SIDs in [64,70] = {zero_and_live} \
         (native-BF16 dispatched arms: 64/67/68/69)"
    );
    if !refusals.is_empty() {
        let joined = refusals.join("\n  ");
        return Err(anyhow::anyhow!(
            "refuse draft compose: {} required word(s) of a LAUNCHED drafter arm in [64,70] \
             read unusable values:\n  {joined}",
            refusals.len()
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Pure fill
// ---------------------------------------------------------------------------

/// Fill the 28 drafter windows `[4096,5888)` of a host args blob. PURE: no CUDA
/// call, no allocation; writes ONLY drafter SID windows (the base builder owns
/// `[0,4096)`; the reserved tail `[5888,6144)` is left exactly as found).
///
/// `blob` must be the full frozen [`BLOB_WORDS`]-word blob. Per-round stamp
/// slots are zeroed here (marker 0 = never stamped); [`stamp_draft_token`] owns
/// them afterwards.
pub(crate) fn fill_fused_args_draft(blob: &mut [u64], src: &DraftSources) -> Result<()> {
    src.check()?;
    ensure!(
        blob.len() == BLOB_WORDS,
        "fused args draft: blob is {} words, the frozen size is {BLOB_WORDS} (D_MAX*ARG_STRIDE = 96*64)",
        blob.len(),
    );

    // Deterministic zero of [4096, 5888), leaving all 12 retired SID windows zeroed.
    blob[DRAFT_REGION_LO..DRAFT_WRITTEN_HI].fill(0u64);

    let hidden = DFLASH2_HIDDEN_SIZE as u64;
    let eps = src.eps_bits;

    // ---- 64 dflash2_tap_proj (BF16) ----------------------------------------
    put(blob, D_TAP_PROJ, K64_TAPS, src.d_taps);
    put(blob, D_TAP_PROJ, K64_EPS, eps);
    put(blob, D_TAP_PROJ, K64_OUT, src.d_ctx_hidden);
    debug_assert_eq!(get(blob, D_TAP_PROJ, K64_N_TOKENS), 0);

    // ---- 67 dflash2_rmsnorm ------------------------------------------------
    put(blob, D_RMSNORM, K67_X, src.d_residual);
    put(blob, D_RMSNORM, K67_OUT, src.d_h_norm);
    put(blob, D_RMSNORM, K67_DIM, hidden);
    put(blob, D_RMSNORM, K67_EPS, eps);
    debug_assert_eq!(get(blob, D_RMSNORM, K67_N_TOKENS), 0);

    // ---- 68 dflash2_final_norm ---------------------------------------------
    put(blob, D_FINAL_NORM, 0, src.d_residual);
    put(blob, D_FINAL_NORM, 1, src.final_norm);
    put(blob, D_FINAL_NORM, 2, src.d_h_norm);
    put(blob, D_FINAL_NORM, C_LO, hidden);
    put(blob, D_FINAL_NORM, C_LO + 1, eps);

    // ---- 69 dflash2_conv2_step (BF16; band cols 8/16/24/32 via bind_draft_weights)
    put(blob, D_CONV2_STEP, 0, src.d_h_norm);
    put(blob, D_CONV2_STEP, 1, src.d_h_tmp);
    put(blob, D_CONV2_STEP, K69_COEF, src.d_conv_coef);
    put(blob, D_CONV2_STEP, K69_OUT, src.d_h_conv);
    debug_assert_eq!(get(blob, D_CONV2_STEP, K69_BSIZE), 0);
    put(blob, D_CONV2_STEP, C_LO, hidden);
    put(blob, D_CONV2_STEP, C_LO + 1, DFLASH2_CONV_PROJ_DIM as u64);
    put(blob, D_CONV2_STEP, C_LO + 2, DFLASH2_CONV_STAGE_COEF_DIM as u64);
    put(blob, D_CONV2_STEP, C_LO + 3, DFLASH2_CONV_NUM_GROUPS as u64);
    put(blob, D_CONV2_STEP, C_LO + 4, DFLASH2_CONV_GROUP_SIZE as u64);

    // ---- 73 dflash2_block_attn_dev -----------------------------------------
    put_bank(blob, D_BLOCK_ATTN_DEV, K73_KCTX, &src.ctx_k_ring);
    put_bank(blob, D_BLOCK_ATTN_DEV, K73_VCTX, &src.ctx_v_ring);
    put(blob, D_BLOCK_ATTN_DEV, K73_Q, src.d_q_blk);
    put(blob, D_BLOCK_ATTN_DEV, K73_KBLK, src.d_k_blk);
    put(blob, D_BLOCK_ATTN_DEV, K73_VBLK, src.d_v_blk);
    put(blob, D_BLOCK_ATTN_DEV, K73_OUT, src.d_attn_out);
    put_meta(blob, D_BLOCK_ATTN_DEV, K73_META, src.d_draft_meta);
    put(blob, D_BLOCK_ATTN_DEV, K73_WINDOW, src.sliding_window);
    debug_assert_eq!(get(blob, D_BLOCK_ATTN_DEV, K73_BSIZE), 0);

    // ---- 75 dflash2_qkv_prep_dev (BF16; 5 weight banks at band cols 16..36)
    put(blob, D_QKV_PREP_DEV, KQ_H, src.d_h_conv);
    put(blob, D_QKV_PREP_DEV, KQ_OQ, src.d_q_blk);
    put(blob, D_QKV_PREP_DEV, KQ_OK, src.d_k_blk);
    put(blob, D_QKV_PREP_DEV, KQ_OV, src.d_v_blk);
    put_meta(blob, D_QKV_PREP_DEV, K75_META, src.d_draft_meta);
    put(blob, D_QKV_PREP_DEV, KQ_EPS, eps);
    debug_assert_eq!(get(blob, D_QKV_PREP_DEV, K75_BSIZE), 0);

    // ---- 77 dflash2_out_proj (BF16; o_proj bank at band col 0 = 16..20) ----
    put(blob, D_OUT_PROJ, 0, src.d_attn_out);
    put(blob, D_OUT_PROJ, K77_OUT, src.d_h_tmp);
    debug_assert_eq!(get(blob, D_OUT_PROJ, K77_BSIZE), 0);
    put(blob, D_OUT_PROJ, C_LO, DFLASH2_Q_DIM as u64);
    put(blob, D_OUT_PROJ, C_LO + 1, hidden);

    // ---- 79 dflash2_mlp_swiglu (BF16) --------------------------------------
    put(blob, D_MLP_SWIGLU, 0, src.d_h_conv);
    put(blob, D_MLP_SWIGLU, 1, src.d_mlp_act);
    put(blob, D_MLP_SWIGLU, 2, src.d_h_tmp);
    put_bank(blob, D_MLP_SWIGLU, 3, &src.gate_proj);
    put_bank(blob, D_MLP_SWIGLU, 3 + NL, &src.up_proj);
    put_bank(blob, D_MLP_SWIGLU, 3 + 2 * NL, &src.down_proj);
    put(blob, D_MLP_SWIGLU, C_LO, DFLASH2_INTERMEDIATE_SIZE as u64);
    put(blob, D_MLP_SWIGLU, C_LO + 1, hidden);

    // ---- 81 dflash2_candidate_proj -----------------------------------------
    let pred_slots_view = src.d_h_norm + DFLASH2_HIDDEN_SIZE as u64 * 4;
    put(blob, D_CANDIDATE_PROJ, K81_SLOTS, pred_slots_view);
    put(blob, D_CANDIDATE_PROJ, K81_HP, src.cand_hidden_proj);
    put(blob, D_CANDIDATE_PROJ, K81_OUT, src.d_selector_proj);
    put(blob, D_CANDIDATE_PROJ, C_LO, hidden);
    put(
        blob,
        D_CANDIDATE_PROJ,
        C_LO + 1,
        DFLASH2_SELECTOR_RANK as u64,
    );
    debug_assert_eq!(get(blob, D_CANDIDATE_PROJ, K81_NUM_SLOTS), 0);
    debug_assert!(!is_stamped_slot(D_CANDIDATE_PROJ, K81_NUM_SLOTS));

    // ---- 83 dflash2_tap_hc_mean_batch --------------------------------------
    put(blob, D_TAP_HC_MEAN_BATCH, 0, src.d_taps);
    put(blob, D_TAP_HC_MEAN_BATCH, K83_NROWS, 0);
    put(blob, D_TAP_HC_MEAN_BATCH, 2, hidden);
    put(blob, D_TAP_HC_MEAN_BATCH, K83_TAP_CAP_ROWS, src.max_chunk);

    // ---- 85 dflash2_extract_stream0 ----------------------------------------
    put(blob, D_EXTRACT_STREAM0, K85_HC, src.d_embed_hc);
    put(blob, D_EXTRACT_STREAM0, K85_OUT, src.d_residual);
    put(blob, D_EXTRACT_STREAM0, K85_HIDDEN, hidden);
    debug_assert_eq!(get(blob, D_EXTRACT_STREAM0, K85_BSIZE), 0);

    // ---- 87 dflash2_kv_prep_bf16 (band cols 5/10/15 via bind_draft_weights)
    put_bank(blob, D_KV_PREP_BF16, K87_OUTK, &src.ctx_k_ring);
    put_bank(blob, D_KV_PREP_BF16, K87_OUTV, &src.ctx_v_ring);
    put(blob, D_KV_PREP_BF16, 0, src.d_ctx_hidden);
    put(blob, D_KV_PREP_BF16, 3, src.sliding_window);
    put(blob, D_KV_PREP_BF16, 4, eps);
    debug_assert_eq!(
        get(blob, D_KV_PREP_BF16, K87_N),
        0,
        "id 87 `A_N` (word 5569) must stay zero at the end of `fill_fused_args_draft`"
    );

    // ---- 88 dq_embed_batch -------------------------------------------------
    put(blob, D_EMBED_BATCH, K88_TABLE, draft_target_embed());
    put(blob, D_EMBED_BATCH, K88_TOKS, src.d_block_ids);
    put(blob, D_EMBED_BATCH, K88_OUT, src.d_embed_hc);
    put(blob, D_EMBED_BATCH, K88_DIM, hidden);
    debug_assert_eq!(get(blob, D_EMBED_BATCH, K88_T), 0);

    // ---- 89 dq_vec_add -----------------------------------------------------
    put(blob, D_VEC_ADD, K89_X, src.d_residual);
    put(blob, D_VEC_ADD, K89_Y, src.d_h_conv);
    debug_assert_eq!(get(blob, D_VEC_ADD, K89_N), 0);

    // ---- 90 dq_lm_head_part (MXFP8 logits GEMV + top-k part) ---------------
    let hs = draft_lm_head_side();
    let vocab = src.head_vocab;
    put(blob, D_LM_HEAD_PART, K90_HEADW, hs.lm_head);
    put(blob, D_LM_HEAD_PART, K90_HEADS, hs.lm_head_s);
    put(blob, D_LM_HEAD_PART, K90_X, pred_slots_view);
    put(blob, D_LM_HEAD_PART, K90_LOGITS, src.d_logits);
    put(blob, D_LM_HEAD_PART, K90_VOCAB, vocab);
    put(blob, D_LM_HEAD_PART, K90_DIM, hidden);
    put(blob, D_LM_HEAD_PART, K90_NB, vocab.div_ceil(8));
    put(blob, D_LM_HEAD_PART, K90_P_VALS, src.d_logits);
    put(blob, D_LM_HEAD_PART, K90_P_OUTV, hs.part_vals);
    put(blob, D_LM_HEAD_PART, K90_P_OUTI, hs.part_idx);
    put(blob, D_LM_HEAD_PART, K90_P_NELEMS, vocab);
    debug_assert_eq!(get(blob, D_LM_HEAD_PART, K90_NT), 0);
    debug_assert_eq!(get(blob, D_LM_HEAD_PART, K90_P_NROWS), 0);
    debug_assert_eq!(get(blob, D_LM_HEAD_PART, K90_P_NCHUNKS), 0);

    // ---- 91 dq_lm_head_reduce ----------------------------------------------
    put(blob, D_LM_HEAD_REDUCE, K91_VALS, hs.part_vals);
    put(blob, D_LM_HEAD_REDUCE, K91_IDX, hs.part_idx);
    put(blob, D_LM_HEAD_REDUCE, K91_L2G, hs.local_to_global);
    put(
        blob,
        D_LM_HEAD_REDUCE,
        K91_OUT,
        src.d_draft_ids + DRAFT_IDS_ROW1_BYTES,
    );
    debug_assert_eq!(get(blob, D_LM_HEAD_REDUCE, K91_NROWS), 0);
    debug_assert_eq!(get(blob, D_LM_HEAD_REDUCE, K91_NELEMS), 0);

    debug_assert_eq!(DRAFT_REGION_LO, BASE_REGION_HI);
    debug_assert!(
        DRAFT_IDS.iter().all(|&sid| {
            (0..D_W).all(|off| !is_stamped_slot(sid, off) || get(blob, sid, off) == 0)
        }),
        "fill wrote a per-round word inside the pointer mirror"
    );
    debug_assert!(
        DRAFT_IDS.iter().all(|&sid| !meta_collision(sid)),
        "a kernel stamp is parked on a d_draft_meta pointer slot"
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Per-draft-round stamping
// ---------------------------------------------------------------------------

/// The per-round scalars of one draft round, exactly the values eager passes as
/// host launch args today (`draft_block`, the `d_draft_meta` quad, the slot
/// count) — see the header's host/device split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DraftRoundToken {
    /// Monotone draft-round counter (never decreases; graph replay-safe).
    pub round: u64,
    /// `bufs.draft_block` for this round (2..=block_size_max).
    pub block_len: u64,
    /// Sequence position of the first block slot (`blk_pos_base`).
    pub blk_pos_base: i64,
    /// Context token count the block attends over (`d_draft_meta[0]`).
    pub n_ctx: i64,
    /// First context position in the window (`d_draft_meta[1]`; stage 84 reads
    /// this slot as `ctx_write_pos`).
    pub ctx_pos_base: i64,
    /// Ring write cursor (`d_draft_meta[3]`).
    pub ring_tail: i64,
    /// Rows the last verify committed and `append_ctx_hidden_to_kv_rings` put
    /// into `d_ctx_hidden` — ids 86/87 `A_N`. 0 until a commit happens, which
    /// is the value that keeps both kv_prep intervals no-ops.
    pub n_accepted: u64,
}

impl DraftRoundToken {
    fn check(&self, block_size_max: u64) -> Result<()> {
        ensure!(
            self.block_len >= 2 && self.block_len <= block_size_max,
            "fused draft stamp: block_len {} outside 2..={block_size_max}",
            self.block_len
        );
        ensure!(self.n_ctx >= 0, "fused draft stamp: negative n_ctx");
        ensure!(self.ring_tail >= 0, "fused draft stamp: negative ring_tail");
        Ok(())
    }
}

impl NativeModel {
    /// The round the drafter half of the blob describes RIGHT NOW, read off the
    /// engine state exactly the way `stamp_fused_args_head_token` reads
    /// `mega_step`/`mega_last`/`mega_seed`/`mega_temp`: no CUDA handle, no
    /// device read-back, nothing allocated, so `FusedArgs::stamp_token` can call
    /// it while it holds the pinned mirror and the values reach the device in
    /// the ONE upload that follows (`fused_args.rs` "Upload, and what it costs
    /// per token").
    ///
    /// `None` = there is nothing to stamp, which is a legal state, not an error:
    /// no DFlash 2 checkpoint (`dflash2_rt` is `None`), no fused draft round
    /// built over it (`install_fused_draft_side` returned `None`, so
    /// `stamp_draft_token` would refuse on an uninstalled snapshot anyway), or
    /// no drafter windows in this blob at all. The caller skips the draft half
    /// and the base stamp still runs — a base-only fused boot must keep
    /// serving.
    ///
    /// Where each field comes from, and the two values no buffer stores:
    /// * `round` is the fused draft program's own completed-launch count
    ///   (`DFlash2FusedDraft::launches`, via the runtime's accessor), NOT
    ///   `bufs.draft_rounds`: that counter only advances on the eager ladder
    ///   (`dflash2_forward.rs:3476-3477`), and a round number that does not move
    ///   would make `stamp_draft_token` take its idempotence branch
    ///   ("already stamped this round") and freeze the position words at the
    ///   first round's values forever.
    /// * `block_len` is `bufs.draft_block`, the same host field the eager launch
    ///   sites pass as the `block` argument (`dflash2_forward.rs:3407`,
    ///   `:3456`), and the session-0 buffers are the ones whose addresses
    ///   `install_fused_draft_side` bound into the windows.
    /// * the `[n_ctx, ctx_pos_base, ring_tail]` triple is derived from
    ///   `bufs.ctx_len` by `dflash2_ctx_window_layout` — the identical pure
    ///   function `build_draft_meta` uses to fill the device quad, so the blob
    ///   mirror and `d_draft_meta` cannot disagree about the window.
    /// * `blk_pos_base` is the sequence position the round's anchor sits at,
    ///   which the eager arm receives as a launch argument (`pos`,
    ///   `native_engine.rs:7002`) and no buffer of the model stores: it arrives
    ///   through `mega_draft_blk_pos`, the draft sibling of the `mega_*` sampler
    ///   scalars the head stamper reads.
    /// * `n_accepted` (ids 86/87 `A_N`) is the same class of value — the rows
    ///   the last verify committed, which the eager arm passed to
    ///   `launch_dflash2_append_accepted_kv` as an argument and no reachable
    ///   host state stored. The commit site now publishes it beside
    ///   `blk_pos_base`, as `model.mega_draft_n_accepted`, reset per request;
    ///   0 until a commit, which keeps the interval a no-op exactly as before.
    pub(crate) fn fused_draft_round_token(&self) -> Option<DraftRoundToken> {
        let (round, block_len, ctx_len, ctx_valid_from) = self
            .dflash2_rt
            .as_ref()?
            .fused_draft_round_host(self.mega_si)?;
        // The installed snapshot owns the ring capacity the windows were filled
        // with, so the derivation uses THAT number rather than re-reading the
        // config a different file froze.
        let src = draft_sources_ref().ok()?;
        let (ctx_pos_base, n_ctx, ring_tail) =
            dflash2_ctx_window_layout_valid(ctx_len, src.sliding_window as usize, ctx_valid_from);
        Some(DraftRoundToken {
            round,
            block_len: block_len as u64,
            blk_pos_base: self.mega_draft_blk_pos,
            n_ctx: n_ctx as i64,
            ctx_pos_base,
            ring_tail: ring_tail as i64,
            n_accepted: self.mega_draft_n_accepted,
        })
    }
}

/// True when a kernel-positioned stamp would land on the `d_draft_meta`
/// POINTER slot of a device arm — a table bug, never a legal write.
#[inline(always)]
fn meta_collision(sid: u32) -> bool {
    match meta_slot(sid) {
        Some(m) => kernel_stamps_for(sid).iter().any(|(o, _)| *o == m),
        None => false,
    }
}

/// Rewrite the per-round words of every drafter window: the canonical mirror
/// at 56..62 plus, for the ids settled from their kernel bodies, the scalars
/// those bodies actually read inside the pointer mirror (id 64 slot 4, id 67
/// slot 56, id 73 slot 21, id 74 slots 9+10, ids 75/76 slot 10/13, id 84 slots
/// 12+13, id 85 slot 2, ids 86/87 slot 1 = `A_N` + slot 2 = `A_POS`, id 88 slot
/// 4 = `A_T`, id 89 slot 2 = `A_N`).
/// Windows 72 and 81 get NO extra word: id 72's port reads its five round
/// scalars off the canonical mirror (56/58/59/60/61) and its `ring_cap` off the
/// static 49, and id 81's port reads its one round value — `num_slots`, i.e.
/// `draft_block - 1` — out of the `draft_slots`/62 copy this loop already writes
/// for it (`fused_st_dq_candidate_proj.rs:148,210`). Pure and
/// host-side only — the fused launch of round N reads these words after the
/// single blob upload, exactly like `stamp_token`
/// does for the base half.
///
/// # Who calls it
///
/// [`crate::fused_args::FusedArgs::stamp_token`], immediately after the head
/// stamper and before that single `upload` — it is the drafter half of the
/// per-token write, so the round scalars ride the same captured `memcpy` node
/// the sampler words do and a CUDA-graph replay needs no re-instantiation. The
/// blob it is handed is the pinned mirror, so every word this writes is a word
/// `FusedArgs`' debug static gate must classify as per-round:
/// [`is_draft_stamp_word`] is how the gate learns the set from THIS table
/// instead of from a hand-copied list.
///
/// Graph-replay discipline:
/// * idempotent per round: stamping round N twice writes identical values (both
///   the canonical and the kernel-positioned words are functions of the token
///   alone) and the second call changes nothing observable;
/// * counters never reset: stamping a round below the last stamped one is an
///   error, and a window whose marker already equals `round + 1` is skipped —
///   that skip is what makes `A_WPOS` (id 84 slot 13, from the host `sess.pos`
///   cursor) re-stamp on EVERY round instead of once;
/// * the device arms (73/75/76) get no position words at all: their quad lives
///   in `d_draft_meta`, which [`fill_fused_args_draft`] wrote as a POINTER, and
///   a count stamp would be a second, stale copy;
/// * static operand slots are untouched, so the stamp is safe while a captured
///   replay of the previous round is still draining only in the sense the base
///   contract already defines (upload serializes). A CAPTURED round needs
///   `A_WPOS` in a device-resident word instead (the `MG_D_TOKPOS` pattern,
///   `main.rs:7931`), which is slice 15's call, not this file's.
pub(crate) fn stamp_draft_token(blob: &mut [u64], tok: &DraftRoundToken) -> Result<()> {
    let src = draft_sources_ref()?;
    tok.check(src.block_size_max)?;
    // ids 86/87 `A_N` is a row count the two bodies use to bound a view over
    // `d_ctx_hidden`; this is the same ceiling the eager arm enforces before it
    // appends (`dflash2_forward.rs:2543` `n_accepted <= bufs.max_chunk`).
    ensure!(
        tok.n_accepted <= src.max_chunk,
        "fused draft stamp: n_accepted {} exceeds max_chunk {} (eager guard, \
         dflash2_forward.rs:2543)",
        tok.n_accepted,
        src.max_chunk,
    );
    ensure!(
        blob.len() == BLOB_WORDS,
        "fused draft stamp: blob is {} words, expected {BLOB_WORDS}",
        blob.len(),
    );
    ensure!(
        get(blob, D_RMSNORM, K67_DIM) == DFLASH2_HIDDEN_SIZE as u64
            && get(blob, D_OUT_PROJ, C_LO) == DFLASH2_Q_DIM as u64,
        "stamp_draft_token ran on an unbuilt blob: call fill_fused_args_draft first",
    );
    let marker = tok.round.saturating_add(1); // 0 stays reserved for "never"
    let slots = tok.block_len.saturating_sub(1);
    let head_live = lm_head_side_installed();
    // W13 H-FUSED_ARGS_DRAFT (F5 + WAVE13-CORRECTIONS C4): an unbound LM-head
    // side used to pin the five head counts at 0 and the round still billed 3
    // boundaries (`fused_draft.rs:596-598`; id 90 `boundaries: 2` + id 91
    // `boundaries: 1` in [`DRAFT_LEDGER_85_91`]). A zero here is not a guard,
    // it is last round's logits served as this round's proposals, so this is a
    // refusal - not a warning, not a zero, and not an eager ladder (F7).
    ensure!(
        head_live,
        "fused draft stamp: refuse round {} - ids 90/91 have no operand producer this boot \
         (`install_draft_lm_head_side`, native_engine.rs:13968, never ran or refused the \
         set), so SF_DRAFT_SLOTS / SF_N_CHUNKS would be stamped 0 into words \
         5766/5771/5773/5828/5829 and the three LM-head intervals would retire at \
         fused_st_dq_lm_head.rs:375/:484/:575 - every one of them ahead of the port's own \
         null refusal at :488 - while the composed program still bills their boundaries. \
         Serve an FP8 or BF16 target head (no eager or graph fallback is offered, F7).",
        tok.round,
    );
    // Hoist per-round derived scalars once outside the 28-window loop.
    let prefill_commit = if DRAFT_PREFILL_ROWS.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        None
    } else {
        for &sid in &DRAFT_IDS {
            let prev = get(blob, sid, S_MARKER);
            ensure!(
                prev <= marker,
                "fused draft stamp: round {} rewinds stage {sid} past stamped marker {prev} (counters are never reset)",
                tok.round,
            );
        }
        draft_prefill_commit(tok.round)
    };
    let n_accepted_eff = prefill_commit.map_or(tok.n_accepted, |(r, _)| r);
    let commit_pos_eff = match prefill_commit {
        Some((_, pos_base)) => pos_base as u64,
        None => (tok.blk_pos_base - tok.n_accepted as i64) as u64,
    };
    let n_elems = tok.block_len.saturating_mul(DFLASH2_HIDDEN_SIZE as u64);
    let n_chunks = head_n_chunks(slots, src.head_vocab);
    let blk_pos_u64 = tok.blk_pos_base as u64;
    let n_ctx_u64 = tok.n_ctx as u64;
    let ctx_pos_u64 = tok.ctx_pos_base as u64;
    let ring_tail_u64 = tok.ring_tail as u64;

    for &sid in &DRAFT_IDS {
        debug_assert!(
            !meta_collision(sid),
            "stage {sid}: KERNEL_STAMPS would overwrite its d_draft_meta pointer slot"
        );
        let prev = get(blob, sid, S_MARKER);
        ensure!(
            prev <= marker,
            "fused draft stamp: round {} rewinds stage {sid} past stamped marker {prev} (counters are never reset)",
            tok.round,
        );
        let same_round = prev == marker;
        put(blob, sid, S_BLOCK_LEN, tok.block_len);
        if !same_round {
            put(blob, sid, S_ROUND, tok.round);
        }
        if !device_meta_arm(sid) {
            put(blob, sid, S_BLK_POS, blk_pos_u64);
            put(blob, sid, S_N_CTX, n_ctx_u64);
            put(blob, sid, S_CTX_POS, ctx_pos_u64);
            put(blob, sid, S_RING_TAIL, ring_tail_u64);
        }
        put(blob, sid, S_SLOTS, slots);
        for &(off, tag) in kernel_stamps_for(sid) {
            let val = match tag {
                SF_BLOCK_LEN => tok.block_len,
                SF_COMMIT_POS => commit_pos_eff,
                SF_N_ACCEPTED => n_accepted_eff,
                SF_TAP_ROWS => 1,
                SF_N_ELEMS => n_elems,
                SF_DRAFT_SLOTS => slots,
                SF_N_CHUNKS => n_chunks,
                _ => unreachable!("unknown stamp tag {tag}"),
            };
            put(blob, sid, off, val);
        }
        if !same_round {
            put(blob, sid, S_MARKER, marker);
        }
    }
    // W55-40: D02's `A_N` producer must be PROVABLY in the blob before the
    // composed launch, and a round it does not reach must never be silent.
    // Runs before `assert_k03_windows_populated` because both grade the bytes
    // that go up in the one upload that follows this call.
    assert_draft_a_n_producer_landed(blob, tok, n_accepted_eff)?;
    // K03 (SIDs 71..77): the seven windows must be populated by the time the
    // round is stamped, not by the time they happen to be uploaded. This runs
    // after `fill_fused_args_draft` and `bind_draft_weights` have both written
    // the blob, so it grades exactly the bytes that go up in the upload.
    assert_k03_windows_populated(blob)?;
    // N05: the served `stamp` words of the K02 table, graded at the one point
    // where their value exists. `check_draft_windows_64_70` runs at bind, before
    // any round scalar is written, and its scalar leg is `v > u32::MAX` — the
    // never-stamped zero `fill` just wrote passes that leg, so these bounds reach
    // the device unchecked by every host gate that exists today.
    assert_served_draft_bounds_stamped(blob, tok, n_accepted_eff)?;
    // DCD1 (WAVE26-DCTX-R): the last word a composed launch can still be
    // refused on, and the only one whose device answer is a context-killing
    // trap with no name. Grades word 5313 AFTER the stamp loop wrote it.
    assert_tap_rows_within_tap_mean_bind(blob, tok)?;
    Ok(())
}

/// DCD1 — refuse the round BEFORE the composed launch when the tap-mean's row
/// extent (absolute word 5313 = `D_TAP_HC_MEAN_BATCH` window + [`K83_NROWS`],
/// produced by [`SF_TAP_ROWS`]) is stamped above the ONE row the base-side bind
/// carries.
///
/// Why the device is not enough. `fused_st_dq_tap_hc_mean_batch.rs:405-412`
/// refuses `n_rows as usize > 1` through [`refuse_unfilled_window`] →
/// `ptx_asm!("trap;")` at `:358`, because its input `X_RES_HC` is `S_HC_NORM`
/// word 0 — `HC_DIM = 10240` f32, exactly one `[4, 2560]` row (`:386-404`), so
/// row 1+ reads past the allocation the blob binds. That trap is the correct
/// backstop, but from the host it is only
/// `DriverError(CUDA_ERROR_LAUNCH_FAILED)`, indistinguishable from an illegal
/// address, and it kills the context for the request in flight — which is
/// exactly what `/tmp/preb1115T135004Z_boot.log:200` recorded.
///
/// The one route that wrote `> 1` today is the prefill commit window.
/// [`draft_prefill_commit`] is "good for exactly one round", but
/// [`set_draft_prefill_commit`] re-parks `DRAFT_PREFILL_OWNER = -1` on every
/// prompt chunk and the PREFILL arm never calls [`stamp_draft_token`] — only
/// `FusedArgs::stamp_token` (decode) does. So on the FIRST composed decode step
/// after a fused prefill the last chunk's extent is still unconsumed and
/// `SF_TAP_ROWS` hands the decode round a prompt row count (that boot: chunks
/// of 16/16/16/6 rows, `rings_left_zero=1` because the ctx commit launch is
/// gated OFF, then the 1055-boundary `fused_compose` launch faults). The fix
/// belongs to the install side; this gate converts the fault into a refusal
/// that names the word, its value and its producer, and leaves the trap alone.
fn assert_tap_rows_within_tap_mean_bind(blob: &[u64], tok: &DraftRoundToken) -> Result<()> {
    // The ceiling is the bind, not a preference: the port's own comment says
    // whoever stamps 5313 > 1 has to lift the arm in the SAME commit as the
    // base-side `[rows][4][2560]` bind (`fused_st_dq_tap_hc_mean_batch.rs:395-404`).
    const TAP_MEAN_ROW_CEILING: u64 = 1;
    let rows = get(blob, D_TAP_HC_MEAN_BATCH, K83_NROWS);
    if rows <= TAP_MEAN_ROW_CEILING {
        return Ok(());
    }
    let word = D_TAP_HC_MEAN_BATCH as usize * ARG_STRIDE + K83_NROWS;
    // Idempotent for this round: the stamp loop already claimed the extent, so
    // this re-read reports the same value it stamped rather than retiring it.
    let pending = draft_prefill_commit(tok.round);
    eprintln!(
        "[fused] LADDER GUARD tag=AKS_FUSED_DRAFT_TAP_ROWS site=stamp_draft_token arm=DRAFT \
         verdict=REFUSE word={word} sid={D_TAP_HC_MEAN_BATCH} rows={rows} \
         ceiling={TAP_MEAN_ROW_CEILING} round={} pending_prefill_commit={pending:?} \
         block_len={} -- `SF_TAP_ROWS` stamped a ctx-KV row count into the word the SERVED \
         tap-mean (boundaries 1..5 of the draft leg, `fused_draft.rs:526` \
         `draft_ctx_round`) reads through a one-row base-side bind. The device would answer \
         with `ptx_asm!(\"trap;\")` at rustgpu/src/kernels/fused_st_dq_tap_hc_mean_batch.rs:358 \
         and the host would see only CUDA_ERROR_LAUNCH_FAILED; this refusal keeps that trap as \
         the backstop. Producer to fix on the install side: `set_draft_prefill_commit` parks an \
         extent no PREFILL stamp consumes, so the first decode round inherits the last prompt \
         chunk.",
        tok.round, tok.block_len,
    );
    anyhow::bail!(
        "AKS_FUSED=1 refuses round {} of the composed draft leg at \
         crates/engine/src/fused_args_draft.rs: `A_NROWS` (word {word}) is {rows}, above the \
         {TAP_MEAN_ROW_CEILING} row `X_RES_HC` binds; launching would trap mid-kernel and \
         destroy the CUDA context instead of returning this error (tag=AKS_FUSED_DRAFT_TAP_ROWS). \
         No eager or graph fallback is offered (F7): the prefill commit extent must be consumed \
         by the leg that installed it.",
        tok.round,
    )
}

/// N05 — grade the `served: true` rows of [`REQ_64_70`] whose value only exists
/// after [`stamp_draft_token`] has run: the three `A_N_TOKS` row bounds, table
/// rows 66/56, 67/56 and 68/56.
///
/// Why no existing gate covers them. `check_draft_windows_64_70` runs from
/// `fill_fused_draft_windows` (`native_engine.rs:13653`), i.e. at bind, and its
/// own header records that a `stamp` word "by contract has NOT run yet at bind
/// time, so stamp words are shape-checked only" (:1722). The shape test for a
/// scalar is `v > u32::MAX` (:1940), which the deterministic zero
/// [`fill_fused_args_draft`] just wrote passes. K03 spans SIDs 71..77 only, and
/// the `upload` gate (K18, `fused_args.rs:4638`) measures only whether the wired
/// drafter band is alive at all — `draft_window_is_body_free` per sid plus the
/// draft-out slab — never the value of one operand word. What ships instead:
/// with the word left at `fill`'s zero, all three bodies do refuse — but through
/// their own `n_tokens <= 0` conjunct (`fused_st_dq_tap_proj_nvfp4.rs:465`,
/// `fused_st_dq_rmsnorm.rs:352`, `fused_st_dq_final_norm.rs:294`) ending in a
/// mid-launch `ptx_asm!("trap;")` (:467 / :355 / :296), which kills the CUDA
/// context while naming no window, no sid and no producer: F5's "loud" test
/// failed from the device side, and unrecoverable for the request in flight.
/// With the word holding a STALE but non-zero bound nothing on the device can
/// tell the difference — the bodies replay the previous round's row count,
/// complete, and the composed program bills their boundaries as if the round had
/// run.
///
/// The value test is equality with THIS round's token, not non-zero, because the
/// canonical mirror at [`S_BLOCK_LEN`] is written only on the `prev != marker`
/// branch of the loop above: a second stamp that shares a marker leaves the word
/// at the first stamp's value, so a bound that moved within a round is exactly
/// the stale case above, and no zero-test would see it.
///
/// Deliberately NOT re-graded here: the `ptr` rows. Their predicate
/// (`v == 0 || !address_shaped(v)`) is the bind ledger's own and runs at
/// `native_engine.rs:13653`, the last host point after BOTH drafter writers, and
/// a null pointer additionally trips each port's `is_null()` refuse branch.
/// Re-grading it inside the stamper would guard against a writer that does not
/// exist today — the band is bound once per boot through
/// `bind_fused_draft_windows` and nothing between that and a stamp rewrites
/// those words — while refusing every fixture that fills without
/// `bind_draft_weights`, which is the shape of this file's own tests
/// (`stamp_is_idempotent_and_never_resets`).
fn assert_served_draft_bounds_stamped(
    blob: &[u64],
    tok: &DraftRoundToken,
    n_tap_rows: u64,
) -> Result<()> {
    // Zero-allocation fast-path on the happy path (no `arms` or `bad` Vecs allocated).
    let mut graded: usize = 0;
    let mut any_bad = false;
    for r in REQ_64_70 {
        if !r.served || r.producer != "stamp" {
            continue;
        }
        let want = if r.sid == D_TAP_PROJ && r.off == K64_N_TOKENS {
            n_tap_rows
        } else {
            tok.block_len
        };
        for i in 0..r.len {
            graded += 1;
            if get(blob, r.sid, r.off + i) != want {
                any_bad = true;
            }
        }
    }
    if graded > 0 && !any_bad {
        return Ok(());
    }
    let mut bad: Vec<String> = Vec::new();
    let mut arms: Vec<u32> = Vec::new();
    for r in REQ_64_70 {
        if !r.served || r.producer != "stamp" {
            continue;
        }
        arms.push(r.sid);
        let want = if r.sid == D_TAP_PROJ && r.off == K64_N_TOKENS {
            n_tap_rows
        } else {
            tok.block_len
        };
        for i in 0..r.len {
            let off = r.off + i;
            let v = get(blob, r.sid, off);
            if v == want {
                continue;
            }
            bad.push(format!(
                "SID {sid} word {word} (offset {off}) holds {v:#x}, \
                 not round {}'s expected bound {want:#x}: producer {producer:?}, read as {what}",
                tok.round,
                sid = r.sid,
                word = slot_of(r.sid, off),
                producer = r.producer,
                what = r.what,
            ));
        }
    }
    arms.sort_unstable();
    arms.dedup();
    // The vacuous pass is the twin of the bug: if the table ever stops naming a
    // served `stamp` row, this gate grades nothing and reports success forever.
    ensure!(
        graded > 0,
        "fused draft stamp: no `served: true` row of REQ_64_70 has producer \"stamp\", so this \
         gate graded 0 of the `A_N_TOKS` / `A_BLOCK_SIZE` bounds (64/4, 66/56, 67/56, 68/56, \
         69/4) it exists to check. Either the dispatch pin flipped those arms off — then delete \
         this gate — or the table was edited under it.",
    );
    ensure!(
        bad.is_empty(),
        "fused draft stamp: {}/{graded} served drafter row bound(s) of arms {arms:?} do not hold \
         round {}'s expected bound, so the one upload that follows ships a read list whose \
         tap-proj, rmsnorm, final-norm and conv2_step bodies either trap mid-launch naming nothing \
         (a zero bound) or replay last round's rows and bill them as this round's (a stale \
         bound):\n  {}",
        bad.len(),
        tok.round,
        bad.join("\n  "),
    );
    Ok(())
}

/// Set once by [`assert_draft_a_n_producer_landed`] the first time a composed
/// draft round is stamped with `n_accepted == 0`, so the no-op prints once per
/// process instead of once per round (and never at all once a commit lands).
static DRAFT_A_N_NO_OP_REPORTED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// W55-40 (D02 follow-through) — the two halves of "`A_N` landed".
///
/// The producer chain, all re-anchored from disk at `2e84d31`: `a` published at
/// the verify commit (`native_engine.rs:10015`) and reset per request
/// (`native_engine.rs:9530`) → `NativeModel::mega_draft_n_accepted` →
/// `DraftRoundToken::n_accepted` (this file, `fused_draft_round_token`) → the
/// [`KERNEL_STAMPS`] rows `(K86_N, SF_N_ACCEPTED)` / `(K87_N, SF_N_ACCEPTED)` →
/// words 5505 / 5569. The served round's stamp + single 48 KiB upload happens at
/// `native_engine.rs:9648`, i.e. BEFORE the composed `launch_round` at
/// `native_engine.rs:9687`, so this is the last host-side point at which the
/// row count can be proved to be inside the bytes that are about to go up.
///
/// Two shapes, refused differently:
///
/// * **Drift** — the two words do not hold `tok.n_accepted`: a `KERNEL_STAMPS`
///   row lost, or a slot/name that no longer matches the device's
///   `A_N = BASE + 1` (`rustgpu/src/kernels/fused_st_dq_kv_prep_nvfp4.rs:199`,
///   read at `:417`). Refused with `ensure!`, because a row count the host did
///   not stamp is not an under-doing but a bound on a `d_ctx_hidden` view — the
///   same ceiling `stamp_draft_token` already checks against `src.max_chunk`.
/// * **Zero** — `tok.n_accepted == 0`: lawful (a fresh request has committed
///   nothing) and exactly the state that made the served draft round invisible,
///   because both bodies retire on `n <= 0`
///   (`rustgpu/src/kernels/fused_st_dq_kv_prep_nvfp4.rs:418`,
///   `fused_st_dq_kv_prep_bf16.rs:332`) while the served dispatch still bills
///   the 86 arm once per drafter layer (`rustgpu/src/kernels/fused_draft.rs:958,
///   loop `:956-959` in `draft_ctx_round`, which `draft_round` calls at its head),
///   i.e. `NL` of the round's 82 draft boundaries of `n_bound` 1055 (FANOUT55 §8).
///   Silence is the defect, so the zero is STAMPED: one loud line, once per process.
///
/// Adjacent patches this deliberately does not re-do:
/// `record/fuse/sat3/plan7/patches/K03/01-anbound-single-authority.patch`
/// adjudicates the TRUNK's `A_NBOUND` authority (lead subtotal 877 vs the 973
/// written last) in `fused_args_ffn.rs`/`fused_args_moe.rs`/`native_engine.rs` —
/// a different word in a different region;
/// `record/fuse/sat3/plan7/patches/K07/01-k07b-no-double-draft-launch.patch`
/// refuses a SECOND draft launch inside one round in `native_engine.rs` — this
/// function reads words and never launches, so the two refusals are disjoint.
fn assert_draft_a_n_producer_landed(
    blob: &[u64],
    tok: &DraftRoundToken,
    rows: u64,
) -> Result<()> {
    let bf16 = get(blob, D_KV_PREP_BF16, K87_N);
    ensure!(
        bf16 == rows,
        "fused draft stamp: D02's `A_N` producer did not land — id 87 word 5569 holds \
         {bf16}, but this round's `n_accepted` is {rows}; KERNEL_STAMPS is the only writer",
    );
    if rows == 0
        && !DRAFT_A_N_NO_OP_REPORTED.swap(true, std::sync::atomic::Ordering::Relaxed)
    {
        eprintln!(
            "[fused][draft] WARN round {}: `A_N` (id 87, word 5569) is 0, so the \
             {NL} kv_prep_bf16 intervals of this composed draft round retire on `n <= 0` \
             (lawful only before the first verify of a request publishes mega_draft_n_accepted).",
            tok.round
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// DCTX3: the prefill-time ctx-KV commit window (task #37 operand plumbing)
// ---------------------------------------------------------------------------

/// Rows of a ctx-KV commit that is pending but not yet stamped (0 = none).
static DRAFT_PREFILL_ROWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Absolute sequence position of that commit's first row.
static DRAFT_PREFILL_POS_BASE: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
/// The round that first READ the extent, or -1 while unconsumed: the extent is
/// good for exactly one round, so a later stamp retires it and a decode round
/// can never inherit a prompt chunk's row count or base position.
static DRAFT_PREFILL_OWNER: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(-1);

/// Install the operand window of the ctx-KV commit the NEXT draft stamp must
/// describe: `rows` contiguous prompt rows at absolute positions
/// `pos_base..pos_base + rows`. The fused prefill route (DCTX4—s
/// `launch_dflash2_prefill_context_hook`) calls it between that chunk's tap
/// capture and the round's stamp; [`stamp_draft_token`] consumes it.
///
/// This is the missing producer the boot-1 evidence points at. With no pending
/// extent, ids 84/86/87 take `A_N` from `n_accepted` and their cursor from
/// `blk_pos_base - n_accepted`, and both are 0 on a prompt chunk — the commit
/// is then a SILENT no-op behind the device's own `n <= 0` guard rather than a
/// refusal, which decision 2 forbids. Every WORD the window needs already exists
/// and already matches its port (84: rows @12, absolute cursor @13, ring bases
/// @2..6 / @7..11, ring stride `A_CAP` 2048 @14; 83: rows @1; 86/87: rows @1,
/// cursor @2), so what disagreed was the host PRODUCER behind two of them.
pub(crate) fn set_draft_prefill_commit(rows: u64, pos_base: i64) -> Result<()> {
    let src = draft_sources_ref()?;
    let cap = src
        .max_chunk
        .min(crate::prefill_plan::PREFILL_CHUNK_WIDE_MAX as u64);
    ensure!(
        rows >= 1 && rows <= cap,
        "fused draft prefill commit: {rows} rows outside 1..=max_chunk {cap} — the count \
         bounds the `d_ctx_hidden` / `d_k_blk` views ids 84/86/87 write through, so a \
         nonsense extent is refused here rather than stamped into the blob"
    );
    ensure!(
        pos_base >= 0,
        "fused draft prefill commit: negative first-row position {pos_base}"
    );
    DRAFT_PREFILL_ROWS.store(rows, std::sync::atomic::Ordering::Relaxed);
    DRAFT_PREFILL_POS_BASE.store(pos_base, std::sync::atomic::Ordering::Relaxed);
    DRAFT_PREFILL_OWNER.store(-1, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

/// Clear any pending prefill ctx-KV commit extent after `drain_draft_ctx_commit`
/// consumes it, so the first decode draft round (`tok.round == 0`) does not
/// inherit the last prompt chunk's `(rows, pos_base)`.
pub(crate) fn clear_draft_prefill_commit() {
    DRAFT_PREFILL_ROWS.store(0, std::sync::atomic::Ordering::Relaxed);
    DRAFT_PREFILL_POS_BASE.store(0, std::sync::atomic::Ordering::Relaxed);
    DRAFT_PREFILL_OWNER.store(-1, std::sync::atomic::Ordering::Relaxed);
}

/// The pending prefill extent for the round being stamped: `Some` while an
/// install is unconsumed or was claimed by THIS round, `None` once a strictly
/// later round has retired it. Idempotent within one round, which is what the
/// `prev == marker` branch of [`stamp_draft_token`] requires of every stamp.
#[inline]
fn draft_prefill_commit(round: u64) -> Option<(u64, i64)> {
    let rows = DRAFT_PREFILL_ROWS.load(std::sync::atomic::Ordering::Relaxed);
    if rows == 0 {
        return None;
    }
    let owner = DRAFT_PREFILL_OWNER.load(std::sync::atomic::Ordering::Relaxed);
    if owner < 0 {
        DRAFT_PREFILL_OWNER.store(
            round.min(i64::MAX as u64) as i64,
            std::sync::atomic::Ordering::Relaxed,
        );
    } else if (owner as u64) < round {
        DRAFT_PREFILL_ROWS.store(0, std::sync::atomic::Ordering::Relaxed);
        DRAFT_PREFILL_OWNER.store(-1, std::sync::atomic::Ordering::Relaxed);
        return None;
    }
    Some((
        rows,
        DRAFT_PREFILL_POS_BASE.load(std::sync::atomic::Ordering::Relaxed),
    ))
}

// ---------------------------------------------------------------------------
// K05 population ledger: SIDs 85..=91 (PLAN-SATURATION-7 batch 1)
// ---------------------------------------------------------------------------

/// Where a drafter window word's value is supposed to come from. The ledger
/// classifies every word a port reads by this, because the two kinds have
/// opposite boot-time meanings: a `Fill`/`Band`/`Hook` word is already final
/// when [`fill_fused_args_draft`] and `bind_draft_weights` return, so a zero
/// there is a MISSING OPERAND on this boot; a `Stamp` word is written later, by
/// [`stamp_draft_token`], so a zero at gate time is expected and the only live
/// question is whether the host state behind that stamp can ever be non-zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DraftWordSource {
    /// written by `fill_fused_args_draft` from the installed `DraftSources`.
    Fill,
    /// written by `fused_args_draft_weights::bind_draft_weights` (the band).
    Band,
    /// written by `fill` from [`draft_target_embed`] (the target's own table).
    EmbedHook,
    /// written by `fill` from [`draft_lm_head_side`] (target head + scratch).
    HeadHook,
    /// written per round by [`stamp_draft_token`]; `true` when the value is one
    /// of the two `head_live`-gated counts (SF_DRAFT_SLOTS / SF_N_CHUNKS), which
    /// [`stamp_value`] pins at 0 while the head side is uninstalled.
    Stamp(bool),
    /// read as a layout selector, not an address: `A_WIN == 0` would take the
    /// body's linear-write arm (`fused_st_dq_kv_prep_nvfp4.rs:332`). Since
    /// W13-D-DQ_KV_PREP_NVFP4 that arm is unreachable from a zero word — the
    /// same :471-482 refuse tests `win <= 0` — so a zero here is a trap and
    /// neither a fault nor a silent mis-layout. The class is kept so the ledger
    /// still refuses to call `A_WIN` an illegal address.
    Selector,
    /// the body BRANCHES on the word's nullity: it neither dereferences it when
    /// it is null nor refuses on it. `A_M_IDX` feeds `let has_idx =
    /// !idx.is_null();` (`fused_st_dq_lm_head.rs:518`) and `A_M_L2G` the
    /// `if !local_to_global.is_null()` remap at `:555`. A zero is a LAWFUL arm —
    /// the no-part / unsliced-head leg the port is wired to take (its own header
    /// `fused_st_dq_lm_head.rs:83` files word 5826 as "0 when the" unsliced
    /// head) — so the ledger files it in neither `missing` nor `faults`, and a
    /// gate that graded it a fault would be an unsatisfiable oracle.
    Branch,
}

/// One word a drafter port touches.
pub(crate) struct DraftWord {
    pub name: &'static str,
    /// in-window offset; the absolute blob word is `sid * ARG_STRIDE + off`.
    pub off: usize,
    pub src: DraftWordSource,
    /// true when the port tests this word for null / zero itself, so an absent
    /// value retires the interval instead of faulting on it.
    pub self_guarded: bool,
}

/// One drafter port as row K05 recorded it, straight off the port body: the
/// boundaries the SERVED dispatch bills for it, the words it tests before it
/// touches memory, and the words it reads after its last guard.
///
/// The distinction is the one WE-F1 drew for the PLE ports, and it is the whole
/// point here: a guard word of `0` makes the interval produce nothing while
/// still firing its `b!()` — `rustgpu/src/kernels/fused_draft.rs:613-615` bills
/// boundaries, not work — whereas an operand word of `0` past the last guard is
/// not a refusal at all: it is an illegal address inside a captured launch.
///
/// WAVE13's F5 pass narrowed the SILENT half of that sentence, and this table
/// is re-anchored on it. Six of the seven bodies now refuse a lost producer
/// LOUDLY — `refuse_unfilled_window` / `refuse_if_served` / a bare
/// `ptx_asm!("trap;")` at `fused_st_dq_extract_stream0.rs:106` and `:116`,
/// `fused_st_dq_kv_prep_nvfp4.rs:482`, `fused_st_dq_embed_batch.rs:183`,
/// `fused_st_dq_vec_add.rs:113`, `fused_st_dq_lm_head.rs:393`, `:400`, `:488`
/// and `:584`. What still retires quietly is the count gates only:
/// `fused_st_dq_kv_prep_nvfp4.rs:410` and `:418`, `fused_st_dq_lm_head.rs:375`,
/// `:484` and `:575`, and the dead id 87's `fused_st_dq_kv_prep_bf16.rs:332`.
/// `self_guarded` therefore answers exactly one question — is this word tested
/// before it is used — which is the fault/no-fault question; how LOUD the
/// refusal is stays the device's F5 business and is named in the `tested` cite.
pub(crate) struct DraftPortFacts {
    pub sid: u32,
    /// port file, for the log line.
    pub port: &'static str,
    /// `b!()` sites the served body runs for this id at
    /// `DRAFT_PROFILE_ALL_ARMS = false` (`fused_draft.rs:332`) with 5 layers.
    pub boundaries: u32,
    pub guards: &'static [DraftWord],
    pub operands: &'static [DraftWord],
}

/// SIDs 85..=91. Boundary counts are from the served body (re-anchored on
/// `fused_draft.rs` again for PLAN-SATURATION-9 row K05, on `4f8ec9b`):
/// 85 -> :544, 86 -> :528-531 (one per layer, call :529), 88 -> :542,
/// 89 -> :573 + :585 (two per layer), 90 -> :617-618 (logits then part),
/// 91 -> :619 (the round's LAST, the one that advances the draft epoch).
/// Id 87 is billed ZERO: its only call is :657,
/// inside `if DRAFT_PROFILE_ALL_ARMS`, pinned false, so its window is filled,
/// stamped every round, and never read.
const DRAFT_LEDGER_85_91: [DraftPortFacts; 6] = [
    DraftPortFacts {
        // `fused_st_dq_extract_stream0.rs:101` tests the two counts and WAVE13
        // F5 turned that door into a device trap (`refuse_unfilled_window`,
        // :106). The two pointers are tested as well, at `:115` before a byte
        // moves, so no word in this window is an unguarded dereference today.
        sid: D_EXTRACT_STREAM0,
        port: "fused_st_dq_extract_stream0",
        boundaries: 1,
        guards: &[DraftWord {
            name: "A_BLOCK",
            off: K85_BSIZE,
            src: DraftWordSource::Stamp(false),
            self_guarded: true,
        }],
        operands: &[
            DraftWord {
                name: "A_HIDDEN",
                off: K85_HIDDEN,
                src: DraftWordSource::Fill,
                self_guarded: true,
            },
            DraftWord {
                name: "A_HC",
                off: K85_HC,
                src: DraftWordSource::Fill,
                self_guarded: true,
            },
            DraftWord {
                name: "A_OUT",
                off: K85_OUT,
                src: DraftWordSource::Fill,
                self_guarded: true,
            },
        ],
    },
    DraftPortFacts {
        // Native-BF16 twin of id 86 (`fused_st_dq_kv_prep_bf16.rs:322-363`):
        // active (`NL` = 5 boundaries) when `!ctx.nvfp4`, dormant (`0`) when
        // `ctx.nvfp4`. Retires on `l >= NUM_LAYERS` (:323) and `n <= 0` (:338),
        // then traps outside `cx.is_barrier_walk()` on null `h`, `k_proj`,
        // `v_proj`, `k_norm`, `out_k`, `out_v`, or `win <= 0` (:353-363), leaving
        // only `pos` and `eps` untested (offset and f32 bits, not addresses).
        sid: D_KV_PREP_BF16,
        port: "fused_st_dq_kv_prep_bf16",
        boundaries: NL as u32,
        guards: &[DraftWord {
            name: "A_N",
            off: K87_N,
            src: DraftWordSource::Stamp(false),
            self_guarded: true,
        }],
        operands: &[
            DraftWord {
                name: "A_H",
                off: 0,
                src: DraftWordSource::Fill,
                self_guarded: true,
            },
            DraftWord {
                name: "A_POS",
                off: K87_POS,
                src: DraftWordSource::Stamp(false),
                self_guarded: false,
            },
            DraftWord {
                name: "A_WIN",
                off: 3,
                src: DraftWordSource::Selector,
                self_guarded: true,
            },
            DraftWord {
                name: "A_EPS",
                off: 4,
                src: DraftWordSource::Fill,
                self_guarded: false,
            },
            DraftWord {
                name: "A_KW[0]",
                off: 5,
                src: DraftWordSource::Band,
                self_guarded: true,
            },
            DraftWord {
                name: "A_VW[0]",
                off: 10,
                src: DraftWordSource::Band,
                self_guarded: true,
            },
            DraftWord {
                name: "A_KNORM[0]",
                off: 15,
                src: DraftWordSource::Band,
                self_guarded: true,
            },
            DraftWord {
                name: "A_OUTK[0]",
                off: K87_OUTK,
                src: DraftWordSource::Fill,
                self_guarded: true,
            },
            DraftWord {
                name: "A_OUTV[0]",
                off: K87_OUTV,
                src: DraftWordSource::Fill,
                self_guarded: true,
            },
        ],
    },
    DraftPortFacts {
        // `fused_st_dq_embed_batch.rs:180-183`: the one port of the seven that
        // has always refused on a NULL POINTER (`table.is_null()`), and since
        // wave 13 it refuses by TRAP (`refuse_unfilled_window`, :183) instead of
        // by return — an uninstalled target embedding table stops the launch
        // loudly rather than faulting in the replay or retiring silently.
        sid: D_EMBED_BATCH,
        port: "fused_st_dq_embed_batch",
        boundaries: 1,
        guards: &[
            DraftWord {
                name: "A_DIM",
                off: K88_DIM,
                src: DraftWordSource::Fill,
                self_guarded: true,
            },
            DraftWord {
                name: "A_T",
                off: K88_T,
                src: DraftWordSource::Stamp(false),
                self_guarded: true,
            },
        ],
        operands: &[
            DraftWord {
                name: "A_TABLE",
                off: K88_TABLE,
                src: DraftWordSource::EmbedHook,
                self_guarded: true,
            },
            DraftWord {
                name: "A_TOKS",
                off: K88_TOKS,
                src: DraftWordSource::Fill,
                self_guarded: true,
            },
            DraftWord {
                name: "A_OUT",
                off: K88_OUT,
                src: DraftWordSource::Fill,
                self_guarded: true,
            },
        ],
    },
    DraftPortFacts {
        // `fused_st_dq_vec_add.rs:112-113`: count and both pointers are tested
        // in one `!cx.is_barrier_walk()` arm whose body is now
        // `ptx_asm!("trap;")`, so an absent word here is a loud refusal — never
        // a fault and never a silent skip. Billed twice per layer, and the trap
        // is precisely what stops the accumulator's failure mode: a bare return
        // left every later layer reading a stale residual.
        sid: D_VEC_ADD,
        port: "fused_st_dq_vec_add",
        boundaries: 2 * NL as u32,
        guards: &[DraftWord {
            name: "A_N",
            off: K89_N,
            src: DraftWordSource::Stamp(false),
            self_guarded: true,
        }],
        operands: &[
            DraftWord {
                name: "A_X",
                off: K89_X,
                src: DraftWordSource::Fill,
                self_guarded: true,
            },
            DraftWord {
                name: "A_Y",
                off: K89_Y,
                src: DraftWordSource::Fill,
                self_guarded: true,
            },
        ],
    },
    DraftPortFacts {
        // `fused_st_dq_lm_head.rs:362-400` (logits) and `:476-488` (part):
        // `nb == 0 || ny == 0` (:375), then `head_s.is_null()` (:385) as the
        // FP8-only second door — which WAVE13 F5 made a trap for a served round
        // (`refuse_if_served(cx, nt > 0)`, :393) while the barrier walk and the
        // refused-BF16 boot still take the quiet return; the part interval
        // retires on `n_rows <= 0 || n_chunks <= 0` (:484). Both counts are
        // `head_live`-gated stamps, so an uninstalled head side retires BOTH
        // intervals silently — no fault, and no proposal either.
        // G-REFSTAMP (P1-KERNEL W4) filed the three words it read past every
        // gate; WAVE13 F5 has since put a test in front of one of them
        // (`refuse_if_served(cx, vals.is_null() || out_vals.is_null() ||
        // out_idx.is_null())`, :488) plus one in front of the logits trio
        // (`refuse_if_served(cx, head_w.is_null() || x.is_null() ||
        // logits.is_null())`, :400). What is STILL read ungated is `A_L_DIM`
        // (:369) and `A_P_NELEMS` (:482, loaded before the :484 gate it is often
        // mistaken for a part of) — the two extent words whose zero silently
        // shrinks the loop instead of refusing.
        sid: D_LM_HEAD_PART,
        port: "fused_st_dq_lm_head::run_logits+run",
        boundaries: 2,
        guards: &[
            DraftWord {
                name: "A_L_NB",
                off: K90_NB,
                src: DraftWordSource::Fill,
                self_guarded: true,
            },
            DraftWord {
                name: "A_L_NT",
                off: K90_NT,
                src: DraftWordSource::Stamp(true),
                self_guarded: true,
            },
            DraftWord {
                name: "A_L_HEADS",
                off: K90_HEADS,
                src: DraftWordSource::HeadHook,
                self_guarded: true,
            },
            DraftWord {
                name: "A_P_NROWS",
                off: K90_P_NROWS,
                src: DraftWordSource::Stamp(true),
                self_guarded: true,
            },
            DraftWord {
                name: "A_P_NCHUNKS",
                off: K90_P_NCHUNKS,
                src: DraftWordSource::Stamp(true),
                self_guarded: true,
            },
        ],
        operands: &[
            DraftWord {
                name: "A_L_HEADW",
                off: K90_HEADW,
                src: DraftWordSource::HeadHook,
                self_guarded: true,
            },
            DraftWord {
                name: "A_L_X",
                off: K90_X,
                src: DraftWordSource::Fill,
                self_guarded: true,
            },
            DraftWord {
                name: "A_L_LOGITS",
                off: K90_LOGITS,
                src: DraftWordSource::Fill,
                self_guarded: true,
            },
            DraftWord {
                name: "A_L_DIM",
                off: K90_DIM,
                src: DraftWordSource::Fill,
                self_guarded: true,
            },
            DraftWord {
                name: "A_L_VOCAB",
                off: K90_VOCAB,
                src: DraftWordSource::Fill,
                self_guarded: true,
            },
            DraftWord {
                // G-REFSTAMP: filed here, was unrecorded. WAVE13 F5 put it
                // behind `refuse_if_served(vals.is_null() || out_vals.is_null()
                // || out_idx.is_null())` at `:488`, after the `:484` count gate,
                // so the part pass's lhs/out pair is a refusal today.
                name: "A_P_VALS",
                off: K90_P_VALS,
                src: DraftWordSource::Fill,
                self_guarded: true,
            },
            DraftWord {
                name: "A_P_OUTV",
                off: K90_P_OUTV,
                src: DraftWordSource::HeadHook,
                self_guarded: true,
            },
            DraftWord {
                name: "A_P_OUTI",
                off: K90_P_OUTI,
                src: DraftWordSource::HeadHook,
                self_guarded: true,
            },
            DraftWord {
                name: "A_P_NELEMS",
                off: K90_P_NELEMS,
                src: DraftWordSource::Fill,
                self_guarded: true,
            },
        ],
    },
    DraftPortFacts {
        // `fused_st_dq_lm_head.rs:567-590`: VALS/IDX/L2G/OUT are all loaded at
        // `:569-:572`, BEFORE the single `n_rows <= 0 || n_elems <= 0` gate at
        // `:575`. WAVE13 F5 then added `refuse_if_served(cx, vals.is_null() ||
        // out_tokens.is_null())` at `:584`, so VALS and OUT — the handoff pair —
        // ARE tested now. IDX and L2G are deliberately NOT: the body's own
        // comment at `:578-583` says a zero there is the wired no-part /
        // unsliced-head leg, and `reduce_mapped` branches on it (`let has_idx =
        // !idx.is_null();`, `:518`; `if !local_to_global.is_null()`, `:555`).
        // G-REFSTAMP filed all four words — which is the correction this row
        // keeps — but graded IDX/L2G as illegal addresses; `Branch` is the class
        // that says a lawful zero is not a fault.
        // This is the round's LAST boundary, so it is also the only one of the
        // seven that advances the draft epoch — and the one whose output
        // (`d_draft_ids[1..B]`) the verify leg reads.
        sid: D_LM_HEAD_REDUCE,
        port: "fused_st_dq_lm_head::run_down",
        boundaries: 1,
        guards: &[
            DraftWord {
                name: "A_M_NROWS",
                off: K91_NROWS,
                src: DraftWordSource::Stamp(true),
                self_guarded: true,
            },
            DraftWord {
                name: "A_M_NELEMS",
                off: K91_NELEMS,
                src: DraftWordSource::Stamp(true),
                self_guarded: true,
            },
        ],
        operands: &[
            DraftWord {
                name: "A_M_VALS",
                off: K91_VALS,
                src: DraftWordSource::HeadHook,
                self_guarded: true,
            },
            DraftWord {
                // G-REFSTAMP (P1-KERNEL W4): filed here, was unrecorded. The
                // first-generation comment claimed idx/l2g were "tested inside
                // the body" — it was right about the test and wrong about its
                // kind: `:518`/`:555` BRANCH on nullity instead of dereferencing
                // or refusing, so a zero is the no-part / unsliced-head leg.
                name: "A_M_IDX",
                off: K91_IDX,
                src: DraftWordSource::Branch,
                self_guarded: true,
            },
            DraftWord {
                // G-REFSTAMP: filed here, was unrecorded; `:555`, same shape as
                // `A_M_IDX`. `fused_st_dq_lm_head.rs:83` files word 5826 as "0
                // when the" head is unsliced, and the wired config in `:193`
                // says it IS unsliced (head_vocab 248_320, l2g = 0) — grading it
                // a fault would red the shipped boot.
                name: "A_M_L2G",
                off: K91_L2G,
                src: DraftWordSource::Branch,
                self_guarded: true,
            },
            DraftWord {
                name: "A_M_OUT",
                off: K91_OUT,
                src: DraftWordSource::Fill,
                self_guarded: true,
            },
        ],
    },
];

/// The three host-side preconditions the ledger needs, so it can tell a stamp
/// that is merely early from a stamp that is structurally pinned at zero.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DraftLedgerContext {
    /// [`lm_head_side_installed`]: false means the MXFP8 head tail has no producer.
    pub head_live: bool,
}

/// One computed row of [`ledger_draft_windows_85_91`].
#[derive(Clone, Debug)]
pub(crate) struct DraftLedgerLine {
    pub sid: u32,
    pub port: &'static str,
    pub boundaries: u32,
    /// final-at-build words that are zero.
    pub missing: Vec<&'static str>,
    /// zero words read PAST the port's last guard: illegal address at the first
    /// draft round that clears its count guard.
    pub faults: Vec<&'static str>,
    /// guard words whose stamp can never be non-zero this boot: the billed
    /// boundaries of this port produce nothing, silently.
    pub dead_guards: Vec<&'static str>,
}

impl DraftLedgerLine {
    /// WE-F1's "zero-and-live": the dispatch bills boundaries for this port AND
    /// a word the port reads is missing. A faulting miss and a guarded miss are
    /// both counted; the difference is in `faults`.
    pub(crate) fn is_zero_and_live(&self) -> bool {
        self.boundaries > 0 && !self.missing.is_empty()
    }

    /// The silent-retirement half: boundaries billed, guards that cannot open.
    pub(crate) fn is_silent(&self) -> bool {
        self.boundaries > 0 && !self.dead_guards.is_empty()
    }
}

/// The K05 ledger as data, computed against the blob mirror BEFORE the single
/// upload. PURE: reads `blob`, calls no CUDA, writes nothing, allocates the
/// seven rows only.
///
/// `Err` only for a blob that is not the frozen 6144 words, where the window
/// arithmetic itself would be meaningless.
pub(crate) fn ledger_draft_windows_85_91(
    blob: &[u64],
    ctx: DraftLedgerContext,
) -> Result<Vec<DraftLedgerLine>> {
    ensure!(
        blob.len() == BLOB_WORDS,
        "draft ledger: blob is {} words, the frozen size is {BLOB_WORDS}",
        blob.len(),
    );
    let mut rows = Vec::with_capacity(DRAFT_LEDGER_85_91.len());
    for port in &DRAFT_LEDGER_85_91 {
        let mut line = DraftLedgerLine {
            sid: port.sid,
            port: port.port,
            boundaries: port.boundaries,
            missing: Vec::new(),
            faults: Vec::new(),
            dead_guards: Vec::new(),
        };
        for w in port.operands.iter().chain(port.guards.iter()) {
            if let DraftWordSource::Stamp(head_gated) = w.src {
                if head_gated && !ctx.head_live {
                    line.dead_guards.push(w.name);
                }
                continue;
            }
            if matches!(w.src, DraftWordSource::Branch) {
                continue;
            }
            let zero = get(blob, port.sid, w.off) == 0;
            if matches!(w.src, DraftWordSource::Selector) {
                if zero {
                    line.missing.push(w.name);
                }
                continue;
            }
            if !zero {
                continue;
            }
            line.missing.push(w.name);
            if !w.self_guarded {
                line.faults.push(w.name);
            }
        }
        rows.push(line);
    }
    Ok(rows)
}

/// The ledger as boot text: one line per SID plus the two numbers the batch
/// gate asks for. A row that could not be graded is never a silent zero — it
/// names itself DORMANT and keeps its boundaries at 0 in the sum.
pub(crate) fn format_draft_ledger_85_91(rows: &[DraftLedgerLine]) -> String {
    let billed: u32 = rows.iter().map(|r| r.boundaries).sum();
    let zero_and_live = rows.iter().filter(|r| r.is_zero_and_live()).count();
    let faulting = rows.iter().filter(|r| !r.faults.is_empty()).count();
    let silent = rows.iter().filter(|r| r.is_silent()).count();
    let mut out = String::new();
    for r in rows {
        let verdict = if r.boundaries == 0 {
            "DORMANT"
        } else if !r.faults.is_empty() {
            "ZERO-AND-LIVE-FAULTS"
        } else if !r.missing.is_empty() {
            "ZERO-AND-LIVE"
        } else if !r.dead_guards.is_empty() {
            "SILENT-NO-OP"
        } else {
            "POPULATED"
        };
        out.push_str(&format!(
            "  SID {:>2} {:<34} billed={:<2} {:<21} missing={:?} faults={:?} dead_guards={:?}\n",
            r.sid, r.port, r.boundaries, verdict, r.missing, r.faults, r.dead_guards,
        ));
    }
    out.push_str(&format!(
        "  draft ledger 85..=91: {billed} of the round's {DRAFT_N_BOUND} boundaries, \
         zero-and-live SID {zero_and_live} ({faulting} of them faulting), \
         silent SID {silent} (profile-inactive kv_prep twin bills 0)"
    ));
    // §2 records ride the same boot line, one per owed tag, so the lead's gate
    // parses them with the awk recipe in FANOUT-STACK-109 §2. `awk` reads field
    // 2 as the result: `PASS:`/`[PASS]` would both read as an absent tag.
    for leg in k05_verdict_lines_85_91(rows) {
        out.push('\n');
        out.push_str(&leg.line());
    }
    out
}

// ---------------------------------------------------------------------------
// K05 device cross-check (FANOUT-STACK-109): the landed table vs. the bodies
// ---------------------------------------------------------------------------
//
// `DRAFT_LEDGER_85_91` above is a set of CLAIMS about seven device bodies. The
// first generation wrote those claims from the port files as they then were and
// could not check them (no build, no device); this block re-read the bodies at
// `0178da8` and files what they DO, word by word, so the claims are graded
// instead of trusted. That is the device half of row K05: "words reaching the
// device, ports refusing at a null guard, zero-and-live count".
//
// PLAN-SATURATION-9 row K05 re-read it a second time on `4f8ec9b` + WAVE11-13.
// Every cite below is that reading, and it is not cosmetic: WAVE13 F5 and
// W13-D-DQ_KV_PREP_NVFP4 moved the guards AND put tests in front of words this
// table filed as raw reads, so its fault/no-fault answer was wrong on 19 of the
// 54 slots it files (the ledger's `self_guarded` column moved with them, 26
// false -> 6). `k05_device_crosscheck_tests` now checks these cites
// against the files they name, because a hand-copied table can otherwise keep
// printing confident prose about a body it no longer describes.
//
// Every `tested` string below is a `path:line` read in this run; cite-checkable
// from the report. An empty one is the interesting case: the port touches that
// word with NO test in front of it, so a zero there is an illegal address inside
// a captured launch rather than a refusal. A word the device reads that the
// table does not file at all is a hole in the ledger itself, and that is what
// the `*-GUARD-MAP` tags now FAIL on.

/// One slot of one drafter port window, as the DEVICE file defines it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DeviceWord {
    /// the port file's own `const A_*` name.
    pub name: &'static str,
    /// in-window offset, from that file's `const A_X: usize = BASE + k`.
    pub off: usize,
    /// `path:line` of the guard that tests this word; `""` when the body has no
    /// test for it at all.
    pub tested: &'static str,
    /// the host mirror of the slot (a `K8x_*` const above), or `None` where the
    /// host files the offset as a raw literal. `Some(k)` with `k != off` is a
    /// slot-map break: the host would be filling a word the device does not
    /// read (the tag 114 / wrong-window class W07 owns for the base ports).
    pub host: Option<usize>,
}

impl DeviceWord {
    /// a word the body reads with no test in front of it.
    const fn read(name: &'static str, off: usize, host: Option<usize>) -> Self {
        DeviceWord {
            name,
            off,
            tested: "",
            host,
        }
    }
    /// a word the body tests before it touches memory.
    const fn guard(
        name: &'static str,
        off: usize,
        tested: &'static str,
        host: Option<usize>,
    ) -> Self {
        DeviceWord {
            name,
            off,
            tested,
            host,
        }
    }
}

/// One drafter port body as the device defines it, plus the served `b!()` site
/// that bills it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DevicePortBody {
    pub sid: u32,
    pub port: &'static str,
    /// the served call in `rustgpu/src/kernels/fused_draft.rs`, or the ONLY call
    /// plus why it is dead when the served profile never reaches the port.
    pub dispatch: &'static str,
    /// boundaries the served body bills for this id.
    pub billed: u32,
    /// the two §2 tags this port owes. Both are emitted on every boot whatever
    /// the check finds: an ungradeable SID says MISS, never a quiet zero.
    pub map_tag: &'static str,
    pub pop_tag: &'static str,
    pub words: &'static [DeviceWord],
}

/// SIDs 85..=91 off the device, in SID order. Slot offsets are the port files'
/// own `const A_*` values; guard lines are the `if` that returns before any
/// load or store in that interval.
static DEVICE_BODIES_85_91: [DevicePortBody; 6] = [
    DevicePortBody {
        sid: D_EXTRACT_STREAM0,
        port: "fused_st_dq_extract_stream0",
        dispatch: "rustgpu/src/kernels/fused_draft.rs:1380 (BF16)",
        billed: 1,
        map_tag: "K05-SID85-GUARD-MAP",
        pop_tag: "K05-SID85-POPULATION",
        // `run()` tests BOTH counts (`block_size <= 0 || hidden_size <= 0`, :100)
        // and then BOTH pointers (`embed_hc.is_null() || out.is_null()`, :108);
        // WAVE13 F5 replaced each bare `return` with `refuse_unfilled_window(cx)`
        // (`super::refuse_trap()`), so no word in this window reaches the replay untested.
        words: &[
            DeviceWord::guard(
                "A_HC",
                0,
                "fused_st_dq_extract_stream0.rs:108",
                Some(K85_HC),
            ),
            DeviceWord::guard(
                "A_OUT",
                1,
                "fused_st_dq_extract_stream0.rs:108",
                Some(K85_OUT),
            ),
            DeviceWord::guard(
                "A_BLOCK",
                2,
                "fused_st_dq_extract_stream0.rs:100",
                Some(K85_BSIZE),
            ),
            DeviceWord::guard(
                "A_HIDDEN",
                3,
                "fused_st_dq_extract_stream0.rs:100",
                Some(K85_HIDDEN),
            ),
        ],
    },
    DevicePortBody {
        sid: D_KV_PREP_BF16,
        port: "fused_st_dq_kv_prep_bf16",
        dispatch: "rustgpu/src/kernels/fused_draft.rs:1749 (once per layer in `draft_ctx_round_bf16`)",
        billed: NL as u32,
        map_tag: "K05-SID87-GUARD-MAP",
        pop_tag: "K05-SID87-POPULATION",
        // `run()` tests `l >= NUM_LAYERS` and A_N (:486), then refuses outside
        // `cx.is_barrier_walk()` on null `h`, `k_proj`, `v_proj`, `k_norm`,
        // `out_k`, `out_v`, or `win <= 0` (:499-504).
        // `pos` and `eps` remain raw offset/bits reads.
        words: &[
            DeviceWord::guard("A_H", 0, "fused_st_dq_kv_prep_bf16.rs:499", None),
            DeviceWord::guard("A_N", 1, "fused_st_dq_kv_prep_bf16.rs:486", Some(K87_N)),
            DeviceWord::read("A_POS", 2, Some(K87_POS)),
            DeviceWord::guard("A_WIN", 3, "fused_st_dq_kv_prep_bf16.rs:504", None),
            DeviceWord::read("A_EPS", 4, None),
            DeviceWord::guard("A_KW[0]", 5, "fused_st_dq_kv_prep_bf16.rs:500", None),
            DeviceWord::guard("A_VW[0]", 10, "fused_st_dq_kv_prep_bf16.rs:501", None),
            DeviceWord::guard("A_KNORM[0]", 15, "fused_st_dq_kv_prep_bf16.rs:502", None),
            DeviceWord::guard("A_OUTK[0]", 20, "fused_st_dq_kv_prep_bf16.rs:503", Some(K87_OUTK)),
            DeviceWord::guard("A_OUTV[0]", 25, "fused_st_dq_kv_prep_bf16.rs:503", Some(K87_OUTV)),
        ],
    },
    DevicePortBody {
        sid: D_EMBED_BATCH,
        port: "fused_st_dq_embed_batch",
        dispatch: "rustgpu/src/kernels/fused_draft.rs:1379 (BF16)",
        billed: 1,
        map_tag: "K05-SID88-GUARD-MAP",
        pop_tag: "K05-SID88-POPULATION",
        // :276 tests `table.is_null() || toks.is_null() || out.is_null() || dim == 0
        // || t == 0` — five words, all five tested, trapping loudly via
        // `super::refuse_trap()`, so an uninstalled target embedding table is a LOUD
        // refusal, never a fault and never a silent no-op.
        words: &[
            DeviceWord::guard("A_TABLE", 0, "fused_st_dq_embed_batch.rs:276", Some(K88_TABLE)),
            DeviceWord::guard("A_TOKS", 1, "fused_st_dq_embed_batch.rs:276", Some(K88_TOKS)),
            DeviceWord::guard("A_OUT", 2, "fused_st_dq_embed_batch.rs:276", Some(K88_OUT)),
            DeviceWord::guard("A_DIM", 3, "fused_st_dq_embed_batch.rs:276", Some(K88_DIM)),
            DeviceWord::guard("A_T", 4, "fused_st_dq_embed_batch.rs:276", Some(K88_T)),
        ],
    },
    DevicePortBody {
        sid: D_VEC_ADD,
        port: "fused_st_dq_vec_add",
        dispatch: "rustgpu/src/kernels/fused_draft.rs:1394 + fused_draft.rs:1400 (BF16, both residual legs, per layer)",
        billed: 2 * NL as u32,
        map_tag: "K05-SID89-GUARD-MAP",
        pop_tag: "K05-SID89-POPULATION",
        // :122 `!cx.is_barrier_walk() && (n == 0 || x.is_null() || y.is_null())`
        // — the count AND both pointers — traps loudly via `super::refuse_trap()`,
        // so the 10 residual boundaries this port owns neither dereference address 0
        // nor skip the accumulate in silence.
        words: &[
            DeviceWord::guard("A_X", 0, "fused_st_dq_vec_add.rs:122", Some(K89_X)),
            DeviceWord::guard("A_Y", 1, "fused_st_dq_vec_add.rs:122", Some(K89_Y)),
            DeviceWord::guard("A_N", 2, "fused_st_dq_vec_add.rs:122", Some(K89_N)),
        ],
    },
    DevicePortBody {
        sid: D_LM_HEAD_PART,
        port: "fused_st_dq_lm_head::run_logits+run",
        dispatch: "rustgpu/src/kernels/fused_draft.rs:1408 (run_logits_tc_fused) + fused_draft.rs:1409 (run_part_tc_fused) (BF16)",
        billed: 2,
        map_tag: "K05-SID90-GUARD-MAP",
        pop_tag: "K05-SID90-POPULATION",
        // `run_logits`: :275-282 `refuse_if_served` tests `head_w`, `!head_s.is_null()`,
        // `x`, `logits`, `vocab <= 0`, `dim <= 0`, `nt <= 0`, `nb == 0`.
        // `run`: :413-418 `refuse_if_served` tests `vals`, `out_vals`,
        // `out_idx`, `n_rows <= 0`, `n_elems <= 0`, `n_chunks <= 0`.
        words: &[
            DeviceWord::guard("A_L_HEADW", 0, "fused_st_dq_lm_head.rs:275", Some(K90_HEADW)),
            DeviceWord::guard("A_L_HEADS", 1, "fused_st_dq_lm_head.rs:276", Some(K90_HEADS)),
            DeviceWord::guard("A_L_X", 2, "fused_st_dq_lm_head.rs:277", Some(K90_X)),
            DeviceWord::guard("A_L_LOGITS", 3, "fused_st_dq_lm_head.rs:278", Some(K90_LOGITS)),
            DeviceWord::guard("A_L_VOCAB", 4, "fused_st_dq_lm_head.rs:279", Some(K90_VOCAB)),
            DeviceWord::guard("A_L_DIM", 5, "fused_st_dq_lm_head.rs:280", Some(K90_DIM)),
            DeviceWord::guard("A_L_NT", 6, "fused_st_dq_lm_head.rs:281", Some(K90_NT)),
            DeviceWord::guard("A_L_NB", 7, "fused_st_dq_lm_head.rs:282", Some(K90_NB)),
            DeviceWord::guard("A_P_VALS", 8, "fused_st_dq_lm_head.rs:413", Some(K90_P_VALS)),
            DeviceWord::guard("A_P_OUTV", 9, "fused_st_dq_lm_head.rs:414", Some(K90_P_OUTV)),
            DeviceWord::guard("A_P_OUTI", 10, "fused_st_dq_lm_head.rs:415", Some(K90_P_OUTI)),
            DeviceWord::guard("A_P_NROWS", 11, "fused_st_dq_lm_head.rs:416", Some(K90_P_NROWS)),
            DeviceWord::guard("A_P_NELEMS", 12, "fused_st_dq_lm_head.rs:417", Some(K90_P_NELEMS)),
            DeviceWord::guard("A_P_NCHUNKS", 13, "fused_st_dq_lm_head.rs:418", Some(K90_P_NCHUNKS)),
        ],
    },
    DevicePortBody {
        sid: D_LM_HEAD_REDUCE,
        port: "fused_st_dq_lm_head::run_down",
        dispatch: "rustgpu/src/kernels/fused_draft.rs:1412 (BF16, the round's LAST b!)",
        billed: 1,
        map_tag: "K05-SID91-GUARD-MAP",
        pop_tag: "K05-SID91-POPULATION",
        // `run_down`: `refuse_if_served` tests `vals`, `out_tokens`, `n_rows <= 0`,
        // `n_elems <= 0` at :536 ahead of the quiet barrier-walk return.
        // `idx` and `l2g` remain `Branch` words (`:454`, `:515`).
        words: &[
            DeviceWord::guard("A_M_VALS", 0, "fused_st_dq_lm_head.rs:536", Some(K91_VALS)),
            DeviceWord::guard("A_M_IDX", 1, "fused_st_dq_lm_head.rs:454", Some(K91_IDX)),
            DeviceWord::guard("A_M_L2G", 2, "fused_st_dq_lm_head.rs:515", Some(K91_L2G)),
            DeviceWord::guard("A_M_OUT", 3, "fused_st_dq_lm_head.rs:536", Some(K91_OUT)),
            DeviceWord::guard("A_M_NROWS", 4, "fused_st_dq_lm_head.rs:536", Some(K91_NROWS)),
            DeviceWord::guard("A_M_NELEMS", 5, "fused_st_dq_lm_head.rs:536", Some(K91_NELEMS)),
        ],
    },
];

/// One §2 record: `TAG RESULT detail`, one per line, no colon after RESULT.
#[derive(Clone, Debug)]
pub(crate) struct K05Leg {
    pub tag: &'static str,
    pub result: &'static str,
    pub detail: String,
}

impl K05Leg {
    pub(crate) fn line(&self) -> String {
        format!("{} {} {}", self.tag, self.result, self.detail)
    }
}

/// Grade [`DRAFT_LEDGER_85_91`] against [`DEVICE_BODIES_85_91`], then grade the
/// boot-time population of the same seven windows from `rows` (the output of
/// [`ledger_draft_windows_85_91`], i.e. the words as they stand on the host
/// mirror BEFORE the single upload, which is what reaches the device).
///
/// PURE: no CUDA, no device call, no blob mutation — it reads the table and the
/// rows. Every SID owes both tags plus the two whole-row legs, so
/// `2 * 7 + 3 = 17` records come out of every boot; a SID that cannot be graded
/// says MISS out loud rather than leaving the gate to infer a zero (rule 8).
pub(crate) fn k05_verdict_lines_85_91(rows: &[DraftLedgerLine]) -> Vec<K05Leg> {
    let mut legs: Vec<K05Leg> = Vec::new();
    let mut breaks: Vec<String> = Vec::new();

    let table: &[DraftPortFacts] = &DRAFT_LEDGER_85_91;
    for body in DEVICE_BODIES_85_91.iter() {
        // ---- host-vs-device slot mirror, per word -------------------------
        for w in body.words.iter() {
            if let Some(k) = w.host
                && k != w.off
            {
                breaks.push(format!(
                    "id {} {} : host const {} != device offset {}",
                    body.sid, w.name, k, w.off
                ));
            }
        }

        let led = match table.iter().find(|p| p.sid == body.sid) {
            Some(p) => p,
            None => {
                legs.push(K05Leg {
                    tag: body.map_tag,
                    result: "MISS",
                    detail: format!("DRAFT_LEDGER_85_91 has no row for id {}", body.sid),
                });
                legs.push(K05Leg {
                    tag: body.pop_tag,
                    result: "MISS",
                    detail: format!("id {} has no ledger row to grade", body.sid),
                });
                continue;
            }
        };

        let active_billed = rows
            .iter()
            .find(|r| r.sid == body.sid)
            .map_or(body.billed, |r| r.boundaries);
        if active_billed == 0 {
            legs.push(K05Leg {
                tag: body.map_tag,
                result: "MISS",
                detail: format!(
                    "id {} ({}) bills 0 of the round's {DRAFT_N_BOUND} boundaries on this profile \
                     (dormant twin / `DRAFT_PROFILE_ALL_ARMS` {}): the served program never \
                     reaches it and the {} device slots are not a population question; the ledger \
                     files {} of them",
                    body.sid,
                    body.port,
                    "rustgpu/src/kernels/fused_draft.rs:725",
                    body.words.len(),
                    led.guards.len() + led.operands.len(),
                ),
            });
            legs.push(K05Leg {
                tag: body.pop_tag,
                result: "MISS",
                detail: format!(
                    "id {} never dispatched: zero-and-live cannot be observed for a window no \
                     launch reads (this is the DORMANT row, not a PASS)",
                    body.sid
                ),
            });
            continue;
        }

        // ---- leg 1: does the table describe what the body actually does? ---
        let mut unrecorded: Vec<&'static str> = Vec::new();
        let mut hidden: Vec<&'static str> = Vec::new();
        let mut overclaimed: Vec<&'static str> = Vec::new();
        for w in body.words.iter() {
            let filed = led.guards.iter().chain(led.operands.iter()).find(|e| e.off == w.off);
            match filed {
                None => unrecorded.push(w.name),
                Some(e) => {
                    // the body gates it but the ledger says it would fault:
                    // the zero-and-live count over-reports a refusal as a fault.
                    if !w.tested.is_empty() && !e.self_guarded {
                        hidden.push(w.name);
                    }
                    // the ledger calls it a guard and the body never tests it:
                    // the zero-and-live count under-reports a fault as a refusal.
                    if w.tested.is_empty() && e.self_guarded {
                        overclaimed.push(w.name);
                    }
                }
            }
        }
        let clean = unrecorded.is_empty() && hidden.is_empty() && overclaimed.is_empty();
        legs.push(K05Leg {
            tag: body.map_tag,
            result: if clean { "PASS" } else { "FAIL" },
            detail: format!(
                "{}: {} device slots graded against the ledger, served at {}; unrecorded={:?} \
                 body-gates-but-ledger-claims-fault={:?} ledger-claims-guard-but-body-does-not={:?}",
                body.port,
                body.words.len(),
                body.dispatch,
                unrecorded,
                hidden,
                overclaimed,
            ),
        });

        // ---- leg 2: the boot-time population of that same window -----------
        match rows.iter().find(|r| r.sid == body.sid) {
            None => legs.push(K05Leg {
                tag: body.pop_tag,
                result: "MISS",
                detail: format!(
                    "ledger_draft_windows_85_91 emitted no row for id {} (owed one per SID in \
                     85..=91)",
                    body.sid
                ),
            }),
            Some(r) if !r.faults.is_empty() => legs.push(K05Leg {
                tag: body.pop_tag,
                result: "FAIL",
                detail: format!(
                    "ZERO-AND-LIVE FAULTS: {:?} reach the launch at zero PAST the last guard on \
                     {} boundaries ({}); the first draft round that clears its count guard \
                     dereferences them; ALSO-MISSING: {:?} — this arm used to stop at the faults \
                     and hide the second hazard behind the first, which is how WAVE13 F5's \
                     `A_P_VALS` disappeared from a record that still owed its name",
                    r.faults,
                    r.boundaries,
                    body.dispatch,
                    r.missing,
                ),
            }),
            Some(r) if !r.missing.is_empty() => legs.push(K05Leg {
                tag: body.pop_tag,
                result: "FAIL",
                detail: format!(
                    "missing operands the port refuses on itself: {:?} across {} boundaries",
                    r.missing, r.boundaries
                ),
            }),
            Some(r) if !r.dead_guards.is_empty() => legs.push(K05Leg {
                tag: body.pop_tag,
                result: "FAIL",
                detail: format!(
                    "SILENT NO-OP: guard stamp(s) {:?} cannot be non-zero for the life of this \
                     boot (head side uninstalled), so the {} boundaries this port bills produce \
                     nothing and still fire",
                    r.dead_guards, r.boundaries
                ),
            }),
            Some(r) => legs.push(K05Leg {
                tag: body.pop_tag,
                result: "PASS",
                detail: format!(
                    "every fill/band/scale/selector operand the ledger files is non-zero on the \
                     mirror before the one upload (stamps and `Branch` words are not decidable \
                     here, and a head-gated stamp lands in the SILENT arm above); {} boundaries \
                     billed at {}",
                    led.guards.len() + led.operands.len(),
                    r.boundaries
                ),
            }),
        }
    }

    // ---- whole-row legs ---------------------------------------------------
    let device_billed: u32 = DEVICE_BODIES_85_91
        .iter()
        .map(|b| {
            rows.iter()
                .find(|r| r.sid == b.sid)
                .map_or(b.billed, |r| r.boundaries)
        })
        .sum();
    let ledger_billed: u32 = rows.iter().map(|r| r.boundaries).sum();
    // 85:1 + (86 or 87):NL + 88:1 + 89:2*NL + 90:2 + 91:1 -- derived from NL.
    let expected = 5 + 3 * NL as u32;
    // the draft round's own authority: derived from fused_profile, pinned at 82.
    let draft_total = DRAFT_N_BOUND;
    let bill_ok = device_billed == expected && ledger_billed == expected && draft_total == crate::fused_profile::N_BOUND_DRAFT;
    legs.push(K05Leg {
        tag: "K05-DRAFT-BILL-SUM",
        result: if bill_ok { "PASS" } else { "FAIL" },
        detail: format!(
            "device walk {} == ledger {} == 5 + 3*NL = {}; draft authority 12 + 14*{} = {} ({} is \
             the shipped n_bound_draft) and these seven windows own {} of them, {} belonging to \
             SIDs outside 85..=91; composed total = {}",
            device_billed, ledger_billed, expected, NL, draft_total, draft_total, device_billed,
            draft_total.saturating_sub(device_billed), N_BOUND_COMPOSED_SERVED,
        ),
    });
    let named: usize = DEVICE_BODIES_85_91
        .iter()
        .map(|b| b.words.iter().filter(|w| w.host.is_some()).count())
        .sum();
    legs.push(K05Leg {
        tag: "K05-DEVICE-SLOT-MIRROR",
        result: if breaks.is_empty() { "PASS" } else { "FAIL" },
        detail: if breaks.is_empty() {
            format!(
                "all {} named slots match: every host `K8x_*` const equals the `const A_*` offset \
                 in the port file it mirrors ({} slots across {} ports swept; the {} unnamed ones \
                 are the raw literals in the ledger, named in REMAINS)",
                named,
                DEVICE_BODIES_85_91.iter().map(|b| b.words.len()).sum::<usize>(),
                DEVICE_BODIES_85_91.len(),
                DEVICE_BODIES_85_91.iter().map(|b| b.words.len()).sum::<usize>() - named,
            )
        } else {
            breaks.join("; ")
        },
    });
    let owed = 2 * DEVICE_BODIES_85_91.len() + 3;
    legs.push(K05Leg {
        tag: "K05-TAG-COVERAGE",
        result: if legs.len() + 1 == owed { "PASS" } else { "FAIL" },
        detail: format!(
            "{}/{} records: 2 tags per SID across 85..=91 plus the bill, the slot mirror and this \
             coverage line; a leg that was skipped would read as a missing tag, which is a FAIL",
            legs.len() + 1,
            owed,
        ),
    });
    legs
}

// ---------------------------------------------------------------------------
// Tests (pure Rust: no CUDA, no device — `cargo test` style)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// K03: the population gate for drafter SIDs 71..77 (PLAN-SATURATION-7 batch 1,
// re-cut against the PLAN-SATURATION-9 tree by row K03 of the AUDIT lane).
// ---------------------------------------------------------------------------
//
// The executable form of the per-SID ledger in
// `record/fuse/sat3/plan7/patches/K03/report.md`. Every word below is one a
// `rustgpu/src/kernels/fused_st_dq_*` body loads for that stage through
// `cx.a64`/`cx.ap`, so a zero is never "an unused slot": the stage either
// returns at its own guard and the round becomes a silent no-op that still
// bills its boundaries (the WE-F1 failure mode), or it dereferences address 0
// inside a captured launch.
//
// Five classes. Every count is DERIVED - from the tables below and from slice
// 12's own port read list `PORT_WEIGHT_READS`
// (`fused_args_draft_weights.rs:1245`), never from a typed total:
// * OPERAND - a singleton operand the port loads as a pointer. 29 words.
//   Graded with `address_shaped`, the same predicate the ids 64..70 launch-side
//   ledger uses (`check_draft_windows_64_70`, this file): a non-zero word that
//   is not 8-aligned and above `MIN_DEVICE_ADDR` is not an operand, and the
//   body will still dereference it.
// * COLUMN - a per-layer column of NL words. Which columns exist is NOT typed
//   here: `k03_band_col` expands `PORT_WEIGHT_READS`, which for SIDs 71..77
//   publishes 6 + 5 + 5 + 8 + 1 = 25 band columns (ids 72 and 73 publish none).
//   The four remaining columns - id 72's `K72_KCTX`/`K72_VCTX` and id 73's
//   `K73_KCTX`/`K73_VCTX` - are written by this file's `put_bank` of the K/V
//   context rings (`:2194-2195`) and are typed in `K03_FILL_COLUMNS`, which is
//   exactly the complement: `k03_band_cols(D_BLOCK_ATTN) == 0` and
//   `k03_band_cols(D_BLOCK_ATTN_DEV) == 0` below tie the two sets to each other.
//   29 columns x NL = 145 words, every one of them a device read: the fill
//   columns as `cx.a64(col + li)` (`fused_st_dq_block_attn.rs:468-469`,
//   `fused_st_dq_block_attn_dev.rs:370-371`) and the band columns the same way
//   since the band retarget landed (`fused_st_dq_conv2_split.rs:274..279` per
//   the read list, `fused_st_dq_qkv_prep.rs:437-441`,
//   `fused_st_dq_qkv_prep_dev.rs:427`, `fused_st_dq_qkv_prep_nvfp4.rs:410`,
//   `fused_st_dq_out_proj.rs:204`). PLAN-7's ledger described the band as a
//   pointer-TABLE indirection and typed "30 columns, 150 words swept, 69 of
//   them device reads"; both the indirection and all three figures are wrong on
//   this tree.
// * COUNT - the round's block size at the offset each port actually loads,
//   where the body casts it `as i32` and bounds a virtual-CTA replay with it
//   (`fused_st_dq_conv2_split.rs:366`, `fused_st_dq_block_attn_dev.rs:376`,
//   `fused_st_dq_qkv_prep.rs:446`, `fused_st_dq_qkv_prep_dev.rs:435`,
//   `fused_st_dq_qkv_prep_nvfp4.rs:422`, `fused_st_dq_out_proj.rs:206`). 6
//   words. Each must EQUAL the same window's canonical mirror at slot 56, which
//   [`stamp_draft_token`] writes two lines above its `Ok(())`: a bare non-zero
//   test PASSES a device pointer parked in a block-size word (which is what id
//   71's slot 4 and id 77's slot 3 held before PLAN-7 batch 1), and a pointer
//   truncated `as i32` sizes the replay from its low 32 bits instead of from
//   the round.
// * MIRROR - slot 56 itself, for all SEVEN windows. Id 72 has no
//   kernel-positioned copy: it reads its block size straight off the mirror
//   (`fused_st_dq_block_attn.rs:474`), so this leg sweeps the ids rather than
//   the six that happen to have a COUNT word - PLAN-7 counted id 72's mirror in
//   its total and never tested it. Both sides are `>= 2` by
//   `DraftRoundToken::check`.
// * GEOMETRY - a frozen constant the body reads as a VALUE: the eps bits,
//   through `f32::from_bits(cx.a64(A_EPS) as u32)`
//   (`fused_st_dq_qkv_prep.rs:447`, `fused_st_dq_qkv_prep_dev.rs:436`,
//   `fused_st_dq_qkv_prep_nvfp4.rs:423`), and the sliding-window/ring cap,
//   through `as i32` (`fused_st_dq_block_attn.rs:435`,
//   `fused_st_dq_block_attn_dev.rs:354`). 5 words, at `KQ_EPS` for 74/75. A
//   word here is refused when it is zero OR when it does not fit the 32-bit
//   load, because the `as u32`/`as i32` truncation of a parked pointer is
//   silent.
//
// Total: 29 OPERAND + 145 COLUMN + 6 COUNT + 7 MIRROR + 5 GEOMETRY = 192
// device-read words. `k03_sum_of_window_lists == K03_REQUIRED_WORDS` proves the
// class totals and the per-window lists are the same number, and
// `k03_all_window_words_unique` proves no word is counted twice and every word
// is inside its own 64-word window. PLAN-7 typed 110.
//
// Deliberately NOT required: id 72's canonical 58/59/60/61 position quad and id
// 74's slot 9 (`blk_pos_base`) - both are legitimately 0 while the context is
// still shorter than the sliding window or before the first commit
// (`dflash2_ctx_window_layout`, cited at `SF_COMMIT_POS`).
//
// What this gate still cannot see, stated as precisely as the ledger allows:
// * Presence, shape and cross-consistency only, never semantics. An address
//   that is 8-aligned, above `MIN_DEVICE_ADDR` and names the wrong tensor
//   passes; which address a band word holds is slice 12's authority
//   (`STAGES`/`BANDS`/`PORT_WEIGHT_READS`), not this file's.
// * A wholly unbound band column is PRINTED, not refused, while NO band word of
//   that window was published at all. `bind_draft_weights` runs before the
//   single upload (`native_engine.rs:13628`), so the served blob has every
//   published column bound while a fill-only blob - a unit test, a dry run -
//   has none, and refusing the latter would only teach the gate to be bypassed.
//   A window that is PARTLY published and still misses a column IS refused:
//   that is slice 12 skipping a word its port dereferences. Since WAVE13 H the
//   bind itself refuses a null in any published band word, wired or not
//   (`fill_draft_weights_into`, `fused_args_draft_weights.rs:2120`, refusal at
//   `:2202`), so the mixed-state leg can only fire on a blob that did not come
//   from the boot path - which is exactly the "producer exists, never called"
//   gap WE-F1 names for the PLE ports, where `assert_ple_ports_safe_to_compose`
//   exists but has no boot call site.

/// The three live native-BF16 windows in 71..=77 (`73, 75, 77`), in blob order.
const K03_SIDS: [u32; 3] = [D_BLOCK_ATTN_DEV, D_QKV_PREP_DEV, D_OUT_PROJ];

/// Words a K03 window loads as a singleton pointer operand.
const K03_OPERAND_WORDS: [(u32, &[usize]); 3] = [
    (D_BLOCK_ATTN_DEV, &[16, 17, 18, 19, 20]),
    (D_QKV_PREP_DEV, &[0, 6, 7, 8, 9]),
    (D_OUT_PROJ, &[0, 2]),
];

/// Per-layer columns written by `fill_fused_args_draft` (id 73 K/V context rings).
const K03_FILL_COLUMNS: [(u32, &[usize]); 1] = [(D_BLOCK_ATTN_DEV, &[K73_KCTX, K73_VCTX])];

/// Per-round block-size count words for the three live K03 windows.
const K03_COUNT_WORDS: [(u32, usize); 3] = [
    (D_BLOCK_ATTN_DEV, K73_BSIZE),
    (D_QKV_PREP_DEV, K75_BSIZE),
    (D_OUT_PROJ, K77_BSIZE),
];

/// Frozen geometry words read as 32-bit values (`K73_WINDOW`, `KQ_EPS`).
const K03_GEOMETRY_WORDS: [(u32, usize); 2] = [
    (D_BLOCK_ATTN_DEV, K73_WINDOW),
    (D_QKV_PREP_DEV, KQ_EPS),
];

/// How many weight-band columns slice 12 publishes for `sid`.
const fn k03_band_cols(sid: u32) -> usize {
    let mut i = 0;
    let mut n = 0;
    while i < crate::fused_args_draft_weights::PORT_WEIGHT_READS.len() {
        if crate::fused_args_draft_weights::PORT_WEIGHT_READS[i].0 == sid as usize {
            n += crate::fused_args_draft_weights::PORT_WEIGHT_READS[i].3 as usize;
        }
        i += 1;
    }
    n
}

/// The `n`-th weight-band column base of `sid`, or `usize::MAX` if exhausted.
const fn k03_band_col(sid: u32, n: usize) -> usize {
    let mut i = 0;
    let mut seen = 0;
    while i < crate::fused_args_draft_weights::PORT_WEIGHT_READS.len() {
        let row = crate::fused_args_draft_weights::PORT_WEIGHT_READS[i];
        if row.0 == sid as usize {
            let mut j = 0;
            while j < row.3 as usize {
                if seen == n {
                    return row.1 as usize + j * row.2 as usize;
                }
                seen += 1;
                j += 1;
            }
        }
        i += 1;
    }
    usize::MAX
}

/// How many per-layer columns `fill_fused_args_draft` publishes for `sid`.
const fn k03_fill_cols(sid: u32) -> usize {
    let mut i = 0;
    let mut n = 0;
    while i < K03_FILL_COLUMNS.len() {
        if K03_FILL_COLUMNS[i].0 == sid {
            n += K03_FILL_COLUMNS[i].1.len();
        }
        i += 1;
    }
    n
}

const _: () = assert!(k03_band_cols(D_BLOCK_ATTN_DEV) == 0);
const _: () = assert!(k03_band_cols(D_QKV_PREP_DEV) == 5);
const _: () = assert!(k03_band_cols(D_OUT_PROJ) == 1);
const _: () = assert!(k03_band_col(D_QKV_PREP_DEV, 4) == 36);
const _: () = assert!(k03_band_col(D_OUT_PROJ, 0) == 16);
const _: () = assert!(k03_band_col(D_OUT_PROJ, 1) == usize::MAX);
const _: () = assert!(k03_fill_cols(D_BLOCK_ATTN_DEV) == 2);
const _: () = assert!(k03_fill_cols(D_QKV_PREP_DEV) == 0);
const _: () = assert!(k03_fill_cols(D_OUT_PROJ) == 0);

const fn k03_operand_word_total() -> usize {
    let mut i = 0;
    let mut n = 0;
    while i < K03_OPERAND_WORDS.len() {
        n += K03_OPERAND_WORDS[i].1.len();
        i += 1;
    }
    n
}

const fn k03_column_count_total() -> usize {
    let mut i = 0;
    let mut n = 0;
    while i < K03_SIDS.len() {
        n += k03_band_cols(K03_SIDS[i]) + k03_fill_cols(K03_SIDS[i]);
        i += 1;
    }
    n
}

const fn k03_column_word_total() -> usize {
    k03_column_count_total() * NL
}

const K03_MAX_WORDS_PER_SID: usize = 64;

const fn k03_words_for_sid(sid: u32, out: &mut [usize; K03_MAX_WORDS_PER_SID]) -> usize {
    let mut n = 0;
    let mut i = 0;
    while i < K03_OPERAND_WORDS.len() {
        if K03_OPERAND_WORDS[i].0 == sid {
            let mut j = 0;
            while j < K03_OPERAND_WORDS[i].1.len() {
                out[n] = K03_OPERAND_WORDS[i].1[j];
                n += 1;
                j += 1;
            }
        }
        i += 1;
    }
    let mut c = 0;
    loop {
        let base = k03_band_col(sid, c);
        if base == usize::MAX {
            break;
        }
        let mut l = 0;
        while l < NL {
            out[n] = base + l;
            n += 1;
            l += 1;
        }
        c += 1;
    }
    i = 0;
    while i < K03_FILL_COLUMNS.len() {
        if K03_FILL_COLUMNS[i].0 == sid {
            let mut j = 0;
            while j < K03_FILL_COLUMNS[i].1.len() {
                let base = K03_FILL_COLUMNS[i].1[j];
                let mut l = 0;
                while l < NL {
                    out[n] = base + l;
                    n += 1;
                    l += 1;
                }
                j += 1;
            }
        }
        i += 1;
    }
    i = 0;
    while i < K03_COUNT_WORDS.len() {
        if K03_COUNT_WORDS[i].0 == sid {
            out[n] = K03_COUNT_WORDS[i].1;
            n += 1;
        }
        i += 1;
    }
    out[n] = S_BLOCK_LEN;
    n += 1;
    i = 0;
    while i < K03_GEOMETRY_WORDS.len() {
        if K03_GEOMETRY_WORDS[i].0 == sid {
            out[n] = K03_GEOMETRY_WORDS[i].1;
            n += 1;
        }
        i += 1;
    }
    n
}

const fn k03_sum_of_window_lists() -> usize {
    let mut total = 0;
    let mut i = 0;
    while i < K03_SIDS.len() {
        let mut scratch = [usize::MAX; K03_MAX_WORDS_PER_SID];
        total += k03_words_for_sid(K03_SIDS[i], &mut scratch);
        i += 1;
    }
    total
}

const fn k03_window_words_unique(sid: u32) -> bool {
    let mut out = [usize::MAX; K03_MAX_WORDS_PER_SID];
    let n = k03_words_for_sid(sid, &mut out);
    let mut i = 0;
    while i < n {
        if out[i] >= ARG_STRIDE {
            return false;
        }
        let mut j = i + 1;
        while j < n {
            if out[i] == out[j] {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

const fn k03_all_window_words_unique() -> bool {
    let mut i = 0;
    while i < K03_SIDS.len() {
        if !k03_window_words_unique(K03_SIDS[i]) {
            return false;
        }
        i += 1;
    }
    true
}

/// Device-read words required across the 3 live K03 windows (73, 75, 77):
/// 12 operands + 40 column words + 3 counts + 3 mirrors + 2 geometry = 60.
const fn k03_required_word_total() -> usize {
    k03_operand_word_total()
        + k03_column_word_total()
        + K03_COUNT_WORDS.len()
        + K03_SIDS.len()
        + K03_GEOMETRY_WORDS.len()
}

const K03_REQUIRED_WORDS: usize = k03_required_word_total();

const _: () = assert!(k03_operand_word_total() == 12);
const _: () = assert!(k03_column_count_total() == 8);
const _: () = assert!(k03_column_word_total() == 40);
const _: () = assert!(K03_COUNT_WORDS.len() == 3);
const _: () = assert!(K03_GEOMETRY_WORDS.len() == 2);
const _: () = assert!(K03_REQUIRED_WORDS == 60);
const _: () = assert!(k03_sum_of_window_lists() == K03_REQUIRED_WORDS);
const _: () = assert!(k03_all_window_words_unique());

const fn k03_derived_max_words_per_sid() -> usize {
    let mut i = 0;
    let mut max = 0;
    while i < K03_SIDS.len() {
        let mut scratch = [usize::MAX; K03_MAX_WORDS_PER_SID];
        let n = k03_words_for_sid(K03_SIDS[i], &mut scratch);
        if n > max {
            max = n;
        }
        i += 1;
    }
    max
}

const _: () = assert!(k03_derived_max_words_per_sid() == 33);
const _: () = assert!(k03_derived_max_words_per_sid() < K03_MAX_WORDS_PER_SID);

const fn k03_band_col_total() -> usize {
    let mut i = 0;
    let mut n = 0;
    while i < K03_SIDS.len() {
        n += k03_band_cols(K03_SIDS[i]);
        i += 1;
    }
    n
}

const fn k03_fill_col_total() -> usize {
    let mut i = 0;
    let mut n = 0;
    while i < K03_SIDS.len() {
        n += k03_fill_cols(K03_SIDS[i]);
        i += 1;
    }
    n
}

const _: () = assert!(k03_band_col_total() == 6);
const _: () = assert!(k03_fill_col_total() == 2);
const _: () = assert!(k03_band_col_total() + k03_fill_col_total() == k03_column_count_total());

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum K03ColumnSource {
    Band,
    Fill,
}

fn k03_columns(sid: u32) -> Vec<(usize, K03ColumnSource)> {
    let mut cols: Vec<(usize, K03ColumnSource)> = Vec::new();
    let mut n = 0;
    loop {
        let base = k03_band_col(sid, n);
        if base == usize::MAX {
            break;
        }
        cols.push((base, K03ColumnSource::Band));
        n += 1;
    }
    for (fsid, bases) in K03_FILL_COLUMNS {
        if fsid == sid {
            for &base in bases {
                cols.push((base, K03ColumnSource::Fill));
            }
        }
    }
    cols
}

#[inline]
fn k03_hole(sid: u32, off: usize, why: &str) -> String {
    let w = sid as usize * ARG_STRIDE + off;
    format!("{sid}:{off} (word {w}) {why}")
}

#[derive(Default)]
struct K03Scan {
    holes: Vec<String>,
    unbound_band_columns: Vec<String>,
    per_sid: Vec<(u32, usize, usize, usize, bool)>,
}

/// Sweep the native-BF16 K03 ledger across windows 73, 75, and 77.
fn k03_scan(blob: &[u64]) -> K03Scan {
    let mut scan = K03Scan::default();
    for sid in K03_SIDS {
        let mut bad: Vec<String> = Vec::new();
        let mut unbound = 0usize;
        for (osid, words) in K03_OPERAND_WORDS {
            if osid != sid {
                continue;
            }
            for &off in words {
                let v = get(blob, sid, off);
                if v == 0 {
                    bad.push(k03_hole(sid, off, "null operand the port dereferences"));
                } else if !address_shaped(v) {
                    bad.push(k03_hole(
                        sid,
                        off,
                        &format!(
                            "operand {v:#x} is not a device address (8-aligned, above \
                             {MIN_DEVICE_ADDR:#x})"
                        ),
                    ));
                }
            }
        }
        let mirror = get(blob, sid, S_BLOCK_LEN);
        if mirror < 2 {
            bad.push(k03_hole(
                sid,
                S_BLOCK_LEN,
                &format!("block_len mirror {mirror} < 2, so the round replays no rows"),
            ));
        }
        for (csid, off) in K03_COUNT_WORDS {
            if csid != sid {
                continue;
            }
            let v = get(blob, sid, off);
            if v < 2 || v != mirror {
                bad.push(k03_hole(
                    sid,
                    off,
                    &format!("block size {v} != this round's block_len mirror {mirror}"),
                ));
            }
        }
        for (gsid, off) in K03_GEOMETRY_WORDS {
            if gsid != sid {
                continue;
            }
            let v = get(blob, sid, off);
            if v == 0 {
                bad.push(k03_hole(sid, off, "frozen geometry word is zero"));
            } else if v > u32::MAX as u64 {
                bad.push(k03_hole(
                    sid,
                    off,
                    &format!("geometry word {v:#x} does not fit 32 bits"),
                ));
            }
        }
        let cols = k03_columns(sid);
        let mut band_published = 0usize;
        for (base, src) in &cols {
            if *src == K03ColumnSource::Band {
                for l in 0..NL {
                    if get(blob, sid, base + l) != 0 {
                        band_published += 1;
                    }
                }
            }
        }
        for (base, src) in cols {
            let mut bound = 0usize;
            for l in 0..NL {
                if get(blob, sid, base + l) != 0 {
                    bound += 1;
                }
            }
            if bound == 0 {
                if src != K03ColumnSource::Band {
                    continue;
                }
                if band_published > 0 {
                    bad.push(k03_hole(
                        sid,
                        base,
                        "band column absent although this window's band is partly published",
                    ));
                } else {
                    scan.unbound_band_columns
                        .push(k03_hole(sid, base, "band column never published on this blob"));
                    unbound += 1;
                }
                continue;
            }
            for l in 0..NL {
                let v = get(blob, sid, base + l);
                if v == 0 {
                    bad.push(k03_hole(
                        sid,
                        base + l,
                        "half-bound per-layer column: null layer entry",
                    ));
                } else if !address_shaped(v) {
                    bad.push(k03_hole(
                        sid,
                        base + l,
                        &format!("column word {v:#x} is not a device address"),
                    ));
                }
            }
        }
        let nbad = bad.len();
        scan.holes.extend(bad);
        let mut window_words = [usize::MAX; K03_MAX_WORDS_PER_SID];
        let required = k03_words_for_sid(sid, &mut window_words);
        scan.per_sid.push((
            sid,
            required,
            nbad,
            unbound,
            crate::fused_args_draft_weights::served_by_wired_round(sid as usize),
        ));
    }
    scan
}

static K03_LEDGER_REPORTED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

fn k03_report_ledger(scan: &K03Scan) {
    if K03_LEDGER_REPORTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let mut zero_and_live = 0usize;
    let mut unusable = 0usize;
    for (sid, required, holes, unbound, launched) in &scan.per_sid {
        eprintln!(
            "fused draft K03 ledger: SID {sid} required_words={required} \
             unusable_words={holes} unbound_band_columns={unbound} launched={}",
            if *launched { "LAUNCHED" } else { "not dispatched" },
        );
        unusable += holes;
        if *launched && *holes > 0 {
            zero_and_live += 1;
        }
    }
    for line in &scan.unbound_band_columns {
        eprintln!("fused draft K03 ledger NOTE (no bind on this blob): {line}");
    }
    eprintln!(
        "fused draft K03 ledger: zero-and-live SIDs in [73,75,77] = {zero_and_live} \
         ({unusable} unusable of {K03_REQUIRED_WORDS} derived words over {} windows; {} \
         band columns and {} fill columns graded)",
        scan.per_sid.len(),
        k03_band_col_total(),
        k03_fill_col_total(),
    );
}

/// Compile-time table of weight-band column bases for the 3 live K03 windows.
const K03_BAND_COL_TABLE: [(u32, [usize; 5], usize); 3] = {
    let mut out = [(0u32, [0usize; 5], 0usize); 3];
    let mut i = 0;
    while i < K03_SIDS.len() {
        let sid = K03_SIDS[i];
        let mut bases = [0usize; 5];
        let mut n = 0;
        loop {
            let base = k03_band_col(sid, n);
            if base == usize::MAX {
                break;
            }
            bases[n] = base;
            n += 1;
        }
        out[i] = (sid, bases, n);
        i += 1;
    }
    out
};

/// Zero-allocation fast validator mathematically identical to `k03_scan(blob).holes.is_empty()`.
#[inline]
fn k03_validate_fast(blob: &[u64]) -> bool {
    for &(sid, words) in &K03_OPERAND_WORDS {
        for &off in words {
            let v = get(blob, sid, off);
            if v == 0 || !address_shaped(v) {
                return false;
            }
        }
    }
    for &sid in &K03_SIDS {
        if get(blob, sid, S_BLOCK_LEN) < 2 {
            return false;
        }
    }
    for &(sid, off) in &K03_COUNT_WORDS {
        let mirror = get(blob, sid, S_BLOCK_LEN);
        let v = get(blob, sid, off);
        if v < 2 || v != mirror {
            return false;
        }
    }
    for &(sid, off) in &K03_GEOMETRY_WORDS {
        let v = get(blob, sid, off);
        if v == 0 || v > u32::MAX as u64 {
            return false;
        }
    }
    for &(sid, bases, count) in &K03_BAND_COL_TABLE {
        let mut band_published = false;
        let mut any_empty_band = false;
        for &base in &bases[..count] {
            let mut bound = 0usize;
            for l in 0..NL {
                let v = get(blob, sid, base + l);
                if v != 0 {
                    if !address_shaped(v) {
                        return false;
                    }
                    bound += 1;
                }
            }
            if bound == 0 {
                any_empty_band = true;
            } else if bound < NL {
                return false;
            } else {
                band_published = true;
            }
        }
        if band_published && any_empty_band {
            return false;
        }
    }
    for &(sid, bases) in &K03_FILL_COLUMNS {
        for &base in bases {
            let mut bound = 0usize;
            for l in 0..NL {
                let v = get(blob, sid, base + l);
                if v != 0 {
                    if !address_shaped(v) {
                        return false;
                    }
                    bound += 1;
                }
            }
            if bound != 0 && bound < NL {
                return false;
            }
        }
    }
    true
}

/// Refuse the draft round unless the K03 ledger's [`K03_REQUIRED_WORDS`]
/// derived device-read words of drafter SIDs 73/75/77 hold valid values.
pub(crate) fn assert_k03_windows_populated(blob: &[u64]) -> Result<()> {
    if K03_LEDGER_REPORTED.load(std::sync::atomic::Ordering::Relaxed) && k03_validate_fast(blob) {
        return Ok(());
    }
    let scan = k03_scan(blob);
    k03_report_ledger(&scan);
    let holes = scan.holes;
    let shown = holes
        .iter()
        .take(8)
        .cloned()
        .collect::<Vec<_>>()
        .join(", ");
    ensure!(
        holes.is_empty(),
        "fused draft K03 gate: {}/{} derived device-read words of drafter SIDs 73/75/77 \
         are unusable in the blob about to be uploaded: {}{}",
        holes.len(),
        K03_REQUIRED_WORDS,
        shown,
        if holes.len() > 8 { ", ..." } else { "" },
    );
    Ok(())
}

/// Calibration parameters for EVICT adaptive-W speculative draft sizing (used by
/// `dflash2_forward.rs`).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq)]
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

impl Default for EvictCalibParams {
    fn default() -> Self {
        Self {
            a_logit: 0.75,
            b_margin: 0.22,
            rho_ema: 0.28,
            c_draft_ms: 0.87,
            c_base_verify_ms: 3.346,
            c_per_grp_ms: 0.07406,
            c_ovh_per_w_ms: 0.012,
            w_min: 2,
            w_max: 8,
            bias: [0.0, -0.12, -0.24, -0.36, -0.48, -0.60, -0.72],
        }
    }
}

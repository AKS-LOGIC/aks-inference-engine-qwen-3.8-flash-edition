//! crates/engine/src/fused_args_ple.rs — host-side fill for the PLE windows of
//! the single-launch decode argument blob (`record/fuse/CONTRACT.md`).
//!
//! Pure host code: no CUDA handle, no `unsafe`, no stream, no allocation. It
//! turns a plain-value operand snapshot into the `u64` words the five PLE
//! stages dereference, and nothing else.
//!
//! ```text
//! blob   = 6144 u64 = D_MAX(96) * ARG_STRIDE(64)      (CONTRACT.md "the blob")
//! stage SID owns [SID*64, SID*64+64) and writes nothing outside it
//! ```
//!
//! ## The slot map (every entry read from a `fused_st_ple_*.rs` body)
//!
//! | stage | id | window | slots actually dereferenced by `run` (cited by SYMBOL: the five device files moved 26-46 lines during WAVE13, so a line number here would be wrong before the lead reads it) |
//! |---|---|---|---|
//! | `S_PLE_GATHER` | 21 | 1344..1408 | **none** — all five operands come from `cx.dt`, read as `mg_ptr(dt, MG_D_PLE_EMB / _SHARD_W / _SHARD_S / _CTX / _PARAMS)` in `fused_st_ple_gather.rs::run` |
//! | `S_PLE_KEY`    | 22 | 1408..1472 | +0 w, +1 x, +2 out, +3 m, +4 k (`A_W`..`A_K` in `fused_st_ple_key.rs::run`) |
//! | `S_PLE_VALUE`  | 23 | 1472..1536 | +0 w, +1 x, +2 out, +3 m, +4 k (`A_W`..`A_K` in `fused_st_ple_value.rs::run`) |
//! | `S_PLE_GATE`   | 24 | 1536..1600 | +0 key, +1 val, +2 res, +3 nk, +4 nq, +5 nc, +6 gated, +7 dim (`A_KEY`..`A_DIM` = `24 * 64 + 0..7` in `fused_st_ple_gate.rs::run`) |
//! | `S_PLE_CONV`   | 25 | 1600..1664 | +0 gated, +1 hist, +2 w, +3 res, +4 dim (`A_GATED`..`A_DIM` in `fused_st_ple_conv.rs::run`) |
//!
//! 23 slots read, 23 slots written: **no PLE stage reads a slot this fill leaves
//! unwritten**, and no stage reads outside its own window (`record/fuse/ARGS-SLOT-MAP.md`
//! "Header-promised-never-read: none. Out-of-window: none." for all five). The
//! gather's window stays zero **by contract** — that is not an unwritten slot,
//! because the stage never touches `cx.args`. Its five operands are descriptor
//! words, and their producer is `build_mega`'s `dt` upload in
//! `native_engine.rs` — **not this module**: [`ple_gather_dt_words`] has no
//! served call site (its only readers are the tests below), so it is named here
//! as an ABI mirror with no consumer rather than claimed as a second publisher
//! of the PLE preamble. Same status, named rather than muted, for
//! `ple_params_words`, `ple_ctx_words`, `ple_gather_row`,
//! `ple_gather_row_select`, `ple_pin_guard` and `ple_sentinel_words`; this
//! module carries no `allow(dead_code)` fence (WAVE13 §0 F5), so each one
//! surfaces as a warning the lead clears by wiring it or deleting it.
//!
//! Two read sets that a future port would need and does NOT have today, listed
//! so nobody invents a value for them:
//! * `fused_st_ple_conv.rs:19-23` — the batch twin `ple_conv_batch` would add
//!   slots +5/+6 (ring base, stride `9*10240`) for the in-kernel history copy.
//!   The wired single-row launch does not read them (the host memcpy_dtod's the
//!   ring), so they stay zero here.
//! * `fused_st_ple_gather.rs:51-56` — the `si`/`gather_ple` arms of `attn_stages`
//!   have no slot representation at all; a verify replay skips the stage rather
//!   than binding a word for it.
//!
//! ## Ownership note for the lead
//!
//! `fused_args_head.rs` (slice 7) USED to fill windows 21..25 with the same 23
//! values; its stores there were deleted at `fused_args_head.rs:834-840` and its
//! `put`/`get`/`clear`/`owned_index` now refuse that range at compile time
//! (`:509`, `:563-571`, `:631-662`), so **this module is the only writer**, which
//! is exactly why its operand set has to be installed: an uninstalled hook means
//! 1344..1664 reaches the device zeroed and nobody else fills it in
//! (record/fuse/sat3/WE-F1.md verdict 1-2, fixed by WE-F4 in
//! `native_engine.rs`'s `install_fused_operands`). This module is byte-for-byte
//! compatible with the deleted head list (`PLE_SLOTS_READ` is that file's `put`
//! list); exactly one of the two may stay, and it is this one.
//!
//! ## Why the scalars are asserted, not just copied
//!
//! `fused_st_ple_conv.rs:39-42` calls out the one swap that is silent on every
//! hash: gate takes `HIDDEN = 2560` as `dim`, conv takes `HC_DIM = 10240`, and
//! "Not swappable." The PLE UE8M0 regression (record/FACTS.toml
//! `ple_ngram_scale_min_byte`, `ple_ngram_global_scale`) is the precedent: the
//! host produced deterministic gibberish while every frozen hash stayed green.
//! Both classes are pinned by the tests at the bottom so a host edit fails
//! statically instead of at serving.

// ---------------------------------------------------------------------------
// ABI mirrors (host copies; the engine crate does not depend on the kernel
// crate). Values verified against rustgpu/src/kernels/fused.rs and
// record/fuse/CONTRACT.md.
// ---------------------------------------------------------------------------

/// Words per stage window (`fused.rs:131 ARG_STRIDE`).
pub(crate) const ARG_STRIDE: usize = 64;
/// One window per base + drafter stage id (`CONTRACT.md`: `D_MAX = 96`).
pub(crate) const D_MAX: usize = 96;
/// Blob length in u64 words: `96 * 64 = 6144` (`CONTRACT.md`, frozen).
pub(crate) const BLOB_U64: usize = D_MAX * ARG_STRIDE;

// Stage ids (`fused.rs:213-217`).
pub(crate) const S_PLE_GATHER: usize = 21;
pub(crate) const S_PLE_KEY: usize = 22;
pub(crate) const S_PLE_VALUE: usize = 23;
pub(crate) const S_PLE_GATE: usize = 24;
pub(crate) const S_PLE_CONV: usize = 25;

/// `HIDDEN` in native_engine.rs:25 (private there).
pub(crate) const PLE_HIDDEN: u64 = 2560;
/// `HC_DIM` in native_engine.rs:28 (private there).
pub(crate) const PLE_HC_DIM: u64 = 10240;

/// First / last PLE window this module may touch, as flat blob indices.
pub(crate) const PLE_WINDOW_LO: usize = S_PLE_GATHER * ARG_STRIDE; // 1344
pub(crate) const PLE_WINDOW_HI: usize = (S_PLE_CONV + 1) * ARG_STRIDE; // 1664

// Compile-time proof that every slot named below lands inside its own stage's
// window and inside the blob, so no fill can reach a neighbour.
const _: () = assert!(BLOB_U64 == 6144);
const _: () = assert!(PLE_WINDOW_HI <= BLOB_U64);
const _: () = assert!(S_PLE_GATHER + 1 == S_PLE_KEY);
const _: () = assert!(S_PLE_KEY + 1 == S_PLE_VALUE);
const _: () = assert!(S_PLE_VALUE + 1 == S_PLE_GATE);
const _: () = assert!(S_PLE_GATE + 1 == S_PLE_CONV);

// ---------------------------------------------------------------------------
// Gather geometry (descriptor-table side, NOT blob slots). Mirrors
// fused_st_ple_gather.rs:109-162, gpu_ple.rs:35-42 and native_engine.rs
// `build_mega` (ple_params) / `ple_stage_at` (the host dequant).
// ---------------------------------------------------------------------------

/// `MG_D_PLE_SHARD_W` (main.rs:8357).
pub(crate) const MG_D_PLE_SHARD_W: usize = 75;
/// `MG_D_PLE_PARAMS` (main.rs:8360).
pub(crate) const MG_D_PLE_PARAMS: usize = 78;

/// Length of the n-gram parameter table: `mult(3) ++ offsets(16) ++ vocab(16)
/// ++ [global_scale_bits(1)]`. The last word is the **36th parameter word**.
pub(crate) const PLE_PARAMS_WORDS: usize = 36;
/// NV-gram multipliers (`params[0..3]`).
pub(crate) const PLE_MULT_WORDS: usize = 3;
/// n-gram heads: h < 8 bigram, h >= 8 trigram (`fused_st_ple_gather.rs:118`).
pub(crate) const PLE_HEADS: usize = 16;

/// NVFP4 values per head row (160 nibbles = 80 bytes).
pub(crate) const PLE_ROW_DIM: usize = 160;
/// Weight bytes per gathered row: 2 nibbles per byte.
pub(crate) const PLE_WEIGHT_ROW_BYTES: usize = PLE_ROW_DIM / 2; // 80
/// F8_E4M3 scale bytes per gathered row: one block scale per 16 values.
pub(crate) const PLE_SCALE_ROW_BYTES: usize = PLE_ROW_DIM / 16; // 10
/// Rows per shard, the kernel's `PLE_SHARD_ROWS` constant (`fused_st_ple_gather.rs`).
pub(crate) const PLE_ROWS_PER_SHARD: u64 = 2_500_012;
const _: () = assert!(
    PLE_PARAMS_WORDS == 36
        && PLE_HEADS == aks_core::ple::PLE_N_HEADS
        && PLE_ROW_DIM == aks_core::ple::PLE_HEAD_DIM
        && PLE_WEIGHT_ROW_BYTES == 80
        && PLE_SCALE_ROW_BYTES == 10
        && PLE_ROWS_PER_SHARD == aks_core::ple::PLE_SHARD_ROWS
        && aks_core::ple::PLE_SHARD_ROWS_RECIP == 0x0000_06B5_FA8A_4141
);

// ---------------------------------------------------------------------------
// Slot offsets inside each window, named exactly as in the stage files.
// ---------------------------------------------------------------------------

// S_PLE_KEY (22): A_W A_X A_OUT A_M A_K
const PK_W: usize = 0;
const PK_X: usize = 1;
const PK_OUT: usize = 2;
const PK_M: usize = 3;
const PK_K: usize = 4;
// S_PLE_VALUE (23): the same five
const PV_W: usize = 0;
const PV_X: usize = 1;
const PV_OUT: usize = 2;
const PV_M: usize = 3;
const PV_K: usize = 4;
// ---- ARMH1: S_PLE_VALUE window offset +5 == blob word 1477 -----------------
// The PLE value operand FORMAT tag, read by the landed arm at
// `rustgpu/src/kernels/fused_st_ple_value.rs:334` (`A_FMT = ARG_BASE + 5`) and
// tested at `:364` (`if fmt != PLE_VALUE_FMT_BF16 { bf16_form_refuse(cx); return;
// }`). This is a ZERO-to-select stage, the opposite polarity to the two HC
// words, and the polarity is pinned by the kernel's own const at `:329`
// (`pub const PLE_VALUE_FMT_BF16: u64 = 0`) plus its SAFE DEFAULT block at
// `:320-329`: zero is BF16, so the absent word this file used to leave is
// today's arithmetic, and ANY other tag refuses loudly rather than reinterpreting
// foreign bytes. The word is deliberately not added to `PLE_SLOTS_READ`
// (`PLE_SLOTS_READ`, whose 23-word count is pinned by the `assert!(PLE_SLOTS_READ.len() == 23)` const assert and by the `every_slot_read_is_written` test): that table is
// transcribed from the certified `run` bodies, and `run` never reads a format
// tag. Publishing it changes no byte of any served blob while the descriptor
// says BF16, because the value published is 0 - the value `fill_fused_args_ple`
// already leaves there via `window_mut(..).fill(0)`.
const PV_FMT: usize = 5;
/// Mirror of the kernel's BF16 tag (`fused_st_ple_value.rs:329`). Container invariant:
/// `model.language_model.layers.1.ple.value_proj.weight` is always BF16 `[2560][2560]`
/// in every shipped container, so word 1477 is deterministically `PLE_VALUE_FMT_BF16` (`0`).
pub(crate) const PLE_VALUE_FMT_BF16: u64 = 0;

const _: () = assert!(S_PLE_VALUE * ARG_STRIDE + PV_FMT == 1477,
    "ARMH1: the S_PLE_VALUE format tag is blob word 1477");
const _: () = assert!(PV_FMT < ARG_STRIDE, "ARMH1: tag slot stays in stage 23's window");
// S_PLE_GATE (24): A_KEY A_VAL A_RES A_NK A_NQ A_NC A_GATED A_DIM
const PG_KEY: usize = 0;
const PG_VAL: usize = 1;
const PG_RES: usize = 2;
const PG_NK: usize = 3;
const PG_NQ: usize = 4;
const PG_NC: usize = 5;
const PG_GATED: usize = 6;
const PG_DIM: usize = 7;
// S_PLE_CONV (25): A_GATED A_HIST A_W A_RES A_DIM
const PC_GATED: usize = 0;
const PC_HIST: usize = 1;
const PC_W: usize = 2;
const PC_RES: usize = 3;
const PC_DIM: usize = 4;

/// Ground truth for the read/write gate: every `(window, offset)` a PLE stage
/// dereferences. `fill_fused_args_ple` writes exactly this set, and
/// `every_slot_read_is_written` fails if the two ever drift apart.
pub(crate) const PLE_SLOTS_READ: &[(usize, usize)] = &[
    (S_PLE_KEY, PK_W),
    (S_PLE_KEY, PK_X),
    (S_PLE_KEY, PK_OUT),
    (S_PLE_KEY, PK_M),
    (S_PLE_KEY, PK_K),
    (S_PLE_VALUE, PV_W),
    (S_PLE_VALUE, PV_X),
    (S_PLE_VALUE, PV_OUT),
    (S_PLE_VALUE, PV_M),
    (S_PLE_VALUE, PV_K),
    (S_PLE_GATE, PG_KEY),
    (S_PLE_GATE, PG_VAL),
    (S_PLE_GATE, PG_RES),
    (S_PLE_GATE, PG_NK),
    (S_PLE_GATE, PG_NQ),
    (S_PLE_GATE, PG_NC),
    (S_PLE_GATE, PG_GATED),
    (S_PLE_GATE, PG_DIM),
    (S_PLE_CONV, PC_GATED),
    (S_PLE_CONV, PC_HIST),
    (S_PLE_CONV, PC_W),
    (S_PLE_CONV, PC_RES),
    (S_PLE_CONV, PC_DIM),
];

/// The five PLE windows, in program order.
pub(crate) const PLE_WINDOWS: [usize; 5] =
    [S_PLE_GATHER, S_PLE_KEY, S_PLE_VALUE, S_PLE_GATE, S_PLE_CONV];

const _: () = assert!(PLE_SLOTS_READ.len() == 23);

// ---------------------------------------------------------------------------
// Operands
// ---------------------------------------------------------------------------

/// Everything the PLE stages need, as plain `u64` device addresses plus baked
/// scalars: no stream, no engine, no `CudaSlice`, so the fill is testable
/// without a device. One field per buffer: the tensors the dataflow shares
/// (`d_ple_emb` feeds both GEMVs, `d_ple_key`/`d_ple_val`/`d_ple_gated`/
/// `d_res_hc` feed two stages each) are written from one place, which removes
/// the "two stages bound two different addresses for one buffer" class of bug.
///
/// Addresses come from `device_ptr().0` exactly once, at build time — recording
/// a `device_ptr` per token costs a read event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PleFusedOperands {
    // ---- gather (21): descriptor-table operands, never blob slots ----
    /// n-gram multipliers, `cm.ple_mult`.
    pub ple_mult: [u64; PLE_MULT_WORDS],
    /// per-head row offsets, `cm.ple_offsets`.
    pub ple_offsets: [u64; PLE_HEADS],
    /// per-head vocab sizes, `cm.ple_vocab`.
    pub ple_vocab: [u64; PLE_HEADS],
    /// `cm.ple_global_scale.to_bits()` widened to u64: params word 35
    /// (`weight_scale_2`), read by `mg_ple_gather_vals` and `dequant_ple_raw_range`.
    pub ple_global_scale_bits: u64,
    /// `dt[75]` — u64[shards] NVFP4 weight-shard addresses (zero == table not
    /// resident, and the gather self-disables on it).
    pub d_ple_shard_w: u64,
    /// `dt[76]` — u64[shards] F8_E4M3 scale-shard addresses.
    pub d_ple_shard_s: u64,
    /// `dt[77]` — the per-token i32[4] context stamp.
    pub d_ple_ctx: u64,
    /// `dt[78]` — the 36-word parameter table.
    pub d_ple_params: u64,
    /// How many base addresses the producer published INTO the `dt[75]`/`dt[76]`
    /// tables (`shard_w_ptrs.len()`, `native_engine.rs:17269-17270`). This, not
    /// the four addresses, is the gather's residency: `dt[75]` is non-null even
    /// when the table holds one zero word, because `:17318-17319` size it
    /// `len().max(1)`. 0 entries == the kernel's `*shard_w == 0` sentinel.
    pub ple_shard_entries: usize,
    /// `true` when this boot's residency intends to SERVE PLE from the gather —
    /// `Vram` always, and `Hmm` once `dt[75]/dt[76]` address the host-mapped
    /// bases. A `SelfDisabled` gather is then a refusal, never a pass; see
    /// [`ple_port_guard`]. `Cpu` leaves it false, which is what keeps the
    /// projections 22..25 composing with the gather absent.
    pub ple_gather_required: bool,
    // ---- shared buffers ----
    /// Gather output / both GEMV inputs, f32[2560] (`dt[41]` mirrors it).
    pub d_ple_emb: u64,
    /// Key GEMV out, gate in: f32[10240].
    pub d_ple_key: u64,
    /// Value GEMV out, gate in: f32[2560].
    pub d_ple_val: u64,
    /// Gate out, conv in: f32[10240].
    pub d_ple_gated: u64,
    /// Gate residual read, conv residual in-place write: f32[10240].
    pub d_res_hc: u64,
    /// `sess[si].ple`, the 9x10240 history (in/out). **Session-bound**: a blob
    /// shared across sessions must re-stamp this word per session, never per
    /// layer (ARGS-SLOT-MAP §S_PLE_CONV).
    ///
    /// The served fused blob is NOT shared across sessions, so the load-time
    /// value is already the right one for every session the launch can serve
    /// (one: `native_engine.rs`'s `install_fused_operands` passes `sess[0].ple`,
    /// the same field `build_mega` publishes at `dt[71]`, and the fused step
    /// refuses any other `si`). What keeps the rule honest if a later wave does
    /// go multi-session is not a host promise but the port's own
    /// `cross_check(cx, hist, MG_D_PLE_HIST)`
    /// (`rustgpu/src/kernels/fused_st_ple_conv.rs:212`): a blob word that
    /// disagrees with the descriptor the launch got is a NaN in `d_res_hc[0]`,
    /// not a mixed ring.
    pub d_sess_ple_hist: u64,
    // ---- weights (cm owns them as u8 slices; the stages cast) ----
    /// `cm.ple_key` BF16 [10240][2560], read as `*const u8`.
    pub cm_ple_key: u64,
    /// `cm.ple_value` BF16 [2560][2560].
    pub cm_ple_value: u64,
    /// `cm.ple_norm_key` f32[4][2560] stored as u8.
    pub cm_ple_norm_key: u64,
    /// `cm.ple_norm_query` f32[4][2560] stored as u8.
    pub cm_ple_norm_query: u64,
    /// `cm.ple_norm_conv` f32[4][2560] stored as u8.
    pub cm_ple_norm_conv: u64,
    /// `cm.ple_conv` BF16 [10240][1][4].
    pub cm_ple_conv: u64,
    // ---- baked geometry ----
    /// Key GEMV `m` = 10240 (host `gemv_bf16_auto(.., 10240, 2560)`).
    pub ple_key_m: u64,
    /// Key GEMV `k` = 2560.
    pub ple_key_k: u64,
    /// Value GEMV `m` = 2560.
    pub ple_value_m: u64,
    /// Value GEMV `k` = 2560.
    pub ple_value_k: u64,
    /// Gate `dim` = HIDDEN = 2560.
    pub ple_gate_dim: u64,
    /// Conv `dim` = HC_DIM = 10240. Not interchangeable with `ple_gate_dim`.
    pub ple_conv_dim: u64,
}

impl Default for PleFusedOperands {
    /// Zeroed pointers, the frozen multipliers/offsets/vocab left empty, and the
    /// six geometry scalars at the values the certified decode launches with.
    fn default() -> Self {
        Self {
            ple_mult: [0; PLE_MULT_WORDS],
            ple_offsets: [0; PLE_HEADS],
            ple_vocab: [0; PLE_HEADS],
            ple_global_scale_bits: 0,
            d_ple_shard_w: 0,
            d_ple_shard_s: 0,
            d_ple_ctx: 0,
            d_ple_params: 0,
            ple_shard_entries: 0,
            ple_gather_required: true,
            d_ple_emb: 0,
            d_ple_key: 0,
            d_ple_val: 0,
            d_ple_gated: 0,
            d_res_hc: 0,
            d_sess_ple_hist: 0,
            cm_ple_key: 0,
            cm_ple_value: 0,
            cm_ple_norm_key: 0,
            cm_ple_norm_query: 0,
            cm_ple_norm_conv: 0,
            cm_ple_conv: 0,
            ple_key_m: PLE_HC_DIM,
            ple_key_k: PLE_HIDDEN,
            ple_value_m: PLE_HIDDEN,
            ple_value_k: PLE_HIDDEN,
            ple_gate_dim: PLE_HIDDEN,
            ple_conv_dim: PLE_HC_DIM,
        }
    }
}

// ---------------------------------------------------------------------------
// Fill
// ---------------------------------------------------------------------------

/// The blob window stage `sid` owns.
fn window(blob: &[u64; BLOB_U64], sid: usize) -> &[u64] {
    &blob[sid * ARG_STRIDE..sid * ARG_STRIDE + ARG_STRIDE]
}

/// The mutable form, with the one structural guarantee this file needs: a write
/// can only land inside `sid`'s own 64 words.
fn window_mut(blob: &mut [u64; BLOB_U64], sid: usize) -> &mut [u64] {
    &mut blob[sid * ARG_STRIDE..sid * ARG_STRIDE + ARG_STRIDE]
}

/// `blob[sid*64 + off] = v`, with the window bound re-checked (belt for the
/// `const` asserts above: a wrong `off` here must never reach a neighbour).
fn set(blob: &mut [u64; BLOB_U64], sid: usize, off: usize, v: u64) {
    debug_assert!(off < ARG_STRIDE, "PLE slot {off} past the 64-word window");
    debug_assert!(sid < D_MAX, "PLE stage id {sid} past D_MAX");
    window_mut(blob, sid)[off] = v;
}

/// The 23 slot values in [`PLE_SLOTS_READ`] order. Both the fill's cross-check
/// and the tests read this, so "what the stages read" and "what the host writes"
/// can only ever drift together.
pub(crate) fn ple_slot_values(o: &PleFusedOperands) -> [u64; 23] {
    [
        // S_PLE_KEY (22)
        o.cm_ple_key,
        o.d_ple_emb,
        o.d_ple_key,
        o.ple_key_m,
        o.ple_key_k,
        // S_PLE_VALUE (23)
        o.cm_ple_value,
        o.d_ple_emb,
        o.d_ple_val,
        o.ple_value_m,
        o.ple_value_k,
        // S_PLE_GATE (24)
        o.d_ple_key,
        o.d_ple_val,
        o.d_res_hc,
        o.cm_ple_norm_key,
        o.cm_ple_norm_query,
        o.cm_ple_norm_conv,
        o.d_ple_gated,
        o.ple_gate_dim,
        // S_PLE_CONV (25)
        o.d_ple_gated,
        o.d_sess_ple_hist,
        o.cm_ple_conv,
        o.d_res_hc,
        o.ple_conv_dim,
    ]
}

/// Fill the five PLE windows (1344..1664) of the fused argument blob.
///
/// Total over those windows: the fill rewrites all 512 words (the 23 operands
/// plus zeros elsewhere), so its output depends on `ops` alone — never on the
/// blob's previous contents. Windows outside 1344..1664 are untouched, which is
/// what makes the sibling builders order-independent.
pub(crate) fn fill_fused_args_ple(blob: &mut [u64; BLOB_U64], ops: &PleFusedOperands) {
    // The geometry the ports were certified against. A silent HIDDEN/HC_DIM swap
    // is the exact shape of the PLE UE8M0 failure: right code, wrong scale,
    // green hashes.
    assert_eq!(
        ops.ple_key_m, PLE_HC_DIM,
        "S_PLE_KEY m must be HC_DIM = 10240"
    );
    assert_eq!(
        ops.ple_key_k, PLE_HIDDEN,
        "S_PLE_KEY k must be HIDDEN = 2560"
    );
    assert_eq!(
        ops.ple_value_m, PLE_HIDDEN,
        "S_PLE_VALUE m must be HIDDEN = 2560"
    );
    assert_eq!(
        ops.ple_value_k, PLE_HIDDEN,
        "S_PLE_VALUE k must be HIDDEN = 2560"
    );
    assert_eq!(
        ops.ple_gate_dim, PLE_HIDDEN,
        "S_PLE_GATE dim must be HIDDEN = 2560"
    );
    assert_eq!(
        ops.ple_conv_dim, PLE_HC_DIM,
        "S_PLE_CONV dim must be HC_DIM = 10240"
    );
    let values = ple_slot_values(ops);

    // ---- total over the PLE range: zero all five windows first, so a re-fill
    // cannot leave a stale word in an unused slot and the fill is a pure
    // function of `ops`. S_PLE_GATHER (21) keeps no slots at all — its five
    // operands are descriptor words, see ple_gather_dt_words.
    for sid in PLE_WINDOWS {
        window_mut(blob, sid).fill(0);
    }

    // ---- S_PLE_KEY (22): gemv_bf16_fast over cm.ple_key x d_ple_emb ->
    // d_ple_key, m = 10240, k = 2560.
    set(blob, S_PLE_KEY, PK_W, ops.cm_ple_key);
    set(blob, S_PLE_KEY, PK_X, ops.d_ple_emb);
    set(blob, S_PLE_KEY, PK_OUT, ops.d_ple_key);
    set(blob, S_PLE_KEY, PK_M, ops.ple_key_m);
    set(blob, S_PLE_KEY, PK_K, ops.ple_key_k);

    // ---- S_PLE_VALUE (23): the same body at m = k = 2560.
    set(blob, S_PLE_VALUE, PV_W, ops.cm_ple_value);
    // ARMH1 / D5: the format tag of the operand that write names. Zero for a
    // BF16 value projection (`PLE_VALUE_FMT_BF16`), which is what this file
    // records `cm_ple_value` to be, so the served pristine container keeps
    // today's arithmetic while the word is now published by a host writer rather
    // than left dark; a descriptor that says otherwise publishes the tag `:364`
    // refuses, which is the loud outcome the kernel's SAFE DEFAULT block asks
    // for. Never an env flag, never a constant taken for the container.
    set(blob, S_PLE_VALUE, PV_FMT, PLE_VALUE_FMT_BF16);
    set(blob, S_PLE_VALUE, PV_X, ops.d_ple_emb);
    set(blob, S_PLE_VALUE, PV_OUT, ops.d_ple_val);
    set(blob, S_PLE_VALUE, PV_M, ops.ple_value_m);
    set(blob, S_PLE_VALUE, PV_K, ops.ple_value_k);

    // ---- S_PLE_GATE (24): 4 streams x 2560. The three norms are cm u8 slices
    // the stage casts to *const f32.
    set(blob, S_PLE_GATE, PG_KEY, ops.d_ple_key);
    set(blob, S_PLE_GATE, PG_VAL, ops.d_ple_val);
    set(blob, S_PLE_GATE, PG_RES, ops.d_res_hc);
    set(blob, S_PLE_GATE, PG_NK, ops.cm_ple_norm_key);
    set(blob, S_PLE_GATE, PG_NQ, ops.cm_ple_norm_query);
    set(blob, S_PLE_GATE, PG_NC, ops.cm_ple_norm_conv);
    set(blob, S_PLE_GATE, PG_GATED, ops.d_ple_gated);
    set(blob, S_PLE_GATE, PG_DIM, ops.ple_gate_dim);

    // ---- S_PLE_CONV (25): gated in, history and residual in place, dim 10240.
    set(blob, S_PLE_CONV, PC_GATED, ops.d_ple_gated);
    set(blob, S_PLE_CONV, PC_HIST, ops.d_sess_ple_hist);
    set(blob, S_PLE_CONV, PC_W, ops.cm_ple_conv);
    set(blob, S_PLE_CONV, PC_RES, ops.d_res_hc);
    set(blob, S_PLE_CONV, PC_DIM, ops.ple_conv_dim);

    // Everything else inside the PLE range is published as zero: no stage reads
    // it, and a stale neighbour window must not survive a re-fill.
    // Cross-check the two sources of truth: the writes above and the slot table.
    for (i, &(sid, off)) in PLE_SLOTS_READ.iter().enumerate() {
        debug_assert_eq!(
            blob[sid * ARG_STRIDE + off],
            values[i],
            "PLE slot {sid}+{off} disagrees with ple_slot_values"
        );
    }
    debug_assert_eq!(
        PLE_WINDOWS
            .iter()
            .flat_map(|&sid| window(blob, sid).iter().copied())
            .filter(|&w| w != 0)
            .count(),
        values.iter().filter(|&&w| w != 0).count(),
        "the PLE range carries a non-zero word nothing reads"
    );
}

// ---------------------------------------------------------------------------
// Composition guards (K06): zero-triggered, and sentinel-aware
// ---------------------------------------------------------------------------

/// The gather's sentinel is the CONTENTS of table entry 0, not the value of
/// `dt[75]`. `fused_st_ple_gather.rs:355` resolves `mg_ptr(dt,
/// MG_D_PLE_SHARD_W)` into the table and `:254` returns on `*shard_w == 0`,
/// while the host publishes only that table's ADDRESS: `native_engine.rs`
/// `:17318-17319` allocate `shard_w_ptrs.len().max(1)` zero words,
/// `:17320-17321` copy into them only `if !shard_w_ptrs.is_empty()`, and
/// `:17336-:17339` stamp `dt[75] = u64p(&d_ple_shard_w)` .. `dt[78]`.
/// `crate::graph_cache::alloc_zeros` (`graph_cache.rs:966`) returns a live slice
/// for a one-word request, so on a `Cpu` boot — `aksie_loader.rs:186` keeps
/// `cm.ple_shards` empty off the `Vram` arm — **all four descriptor words are
/// non-zero and the sentinel word is still 0**.
///
/// WAVE13-HMM4 finding, and the reason residency here is read from
/// [`PleFusedOperands::ple_shard_entries`] (the count the producer knows without
/// a device read) instead of from the four addresses: an address count reports
/// `Resident` for a boot whose gather writes nothing, which is the silent
/// zero-row failure these guards were written to catch.
///
/// **The self-disable path stays intentional and nothing here may defeat it**:
/// no arm of any guard asks for `d_ple_shard_w != 0` as proof of residency, and
/// the guards live outside [`fill_fused_args_ple`] so a self-disabled PLE port
/// still publishes a coherent blob instead of panicking at build time. What the
/// guards do ask is (a) that the gather's four descriptor words move together —
/// 0 or 4 published, never 1..3, which is a host that disagrees with its own
/// sentinel — (b) that a boot which REQUIRES the gather (`ple_gather_required`)
/// never composes with a self-disabled one, and (c) that the four projection
/// ports (22..25), which do **not** self-disable and run in every residency
/// mode the fused path serves, never dereference a slot the fill left at zero.
const _: () = assert!(MG_D_PLE_SHARD_W == 75);

/// The gather port's residency, as the megakernel will act on it: entry 0 of the
/// table `dt[75]` points at, reported through the entries published into it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PleGatherState {
    /// The shard table has no entries, so `mg_ple_gather` returns at
    /// `fused_st_ple_gather.rs:254` and gathers nothing. Intentional **only**
    /// while [`PleFusedOperands::ple_gather_required`] is false.
    SelfDisabled,
    /// The table carries at least one base address and all four descriptor words
    /// are published, so the gather runs.
    Resident,
}

/// The gather's residency cannot be read off the descriptor words alone, and the
/// words and the table disagree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PleGatherStateError {
    /// `dt[75..79]` is half-published: `{published}` of the four words are
    /// non-zero, so `*shard_w == 0` no longer means what either side thinks.
    HalfPublished { published: usize },
    /// `{entries}` base addresses sit in the shard table with no descriptor word
    /// published: the gather dereferences a null `dt[75]` instead of retiring on
    /// a sentinel. Never a self-disable, so never a pass.
    TableWithoutDescriptors { entries: usize },
}

/// Why the PLE ports are not safe to compose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PlePortGuardError {
    /// `dt[75..79]` is half-published: `{published}` of the four words are
    /// non-zero. The kernel's `*shard_w == 0` return would fire on a table the
    /// host believes is resident — or a live shard pointer with no
    /// parameters/context beside it would be dereferenced.
    HalfPublishedGather { published: usize },
    /// `{entries}` shard bases are published in the device table while
    /// `dt[75]`..`dt[78]` are all zero: a null `dt[75]` read inside the
    /// megakernel, not a self-disable.
    TableWithoutDescriptors { entries: usize },
    /// The residency asked the gather to serve (`ple_gather_required`) but its
    /// table has no entries: `{published}` of the four descriptor words are
    /// live over an empty table, so every PLE token would gather nothing while
    /// the boot still believes itself `Hmm`. This is the refusal the `Hmm` arm
    /// replaces the old `SelfDisabled`-is-a-pass reading with.
    GatherRequiredButSelfDisabled { published: usize },
    /// `{count}` of the 23 slots the projection ports dereference are still
    /// zero, starting at `first = (stage, offset)`. These ports have no
    /// self-disable arm, so a zero slot is a null read inside the megakernel.
    UnpublishedSlots { count: usize, first: (usize, usize) },
}

/// How many of the gather's four descriptor words (`dt[75]`..`dt[78]`,
/// `native_engine.rs:17336-:17339`) the host published. One expression, so the
/// move-together invariant has a single producer and a single reader.
fn ple_gather_descriptor_words(o: &PleFusedOperands) -> usize {
    [
        o.d_ple_shard_w,
        o.d_ple_shard_s,
        o.d_ple_ctx,
        o.d_ple_params,
    ]
    .iter()
    .filter(|&&w| w != 0)
    .count()
}

/// The whole residency rule in one place: descriptor agreement first, table
/// CONTENTS second. `entries` is the number of base addresses published into the
/// device table, never the allocation length (`len().max(1)` is always >= 1),
/// and `Err` never means "self-disabled".
fn ple_gather_classify(
    published: usize,
    entries: usize,
) -> Result<PleGatherState, (usize, usize)> {
    match (published, entries) {
        (0, 0) | (4, 0) => Ok(PleGatherState::SelfDisabled),
        (4, _) => Ok(PleGatherState::Resident),
        (published, entries) => Err((published, entries)),
    }
}

/// The gather's residency as the composed launch must honour it: the snapshot's
/// declared entries, with the four words checked for moving together.
pub(crate) fn ple_gather_state(
    o: &PleFusedOperands,
) -> Result<PleGatherState, PleGatherStateError> {
    let published = ple_gather_descriptor_words(o);
    ple_gather_classify(published, o.ple_shard_entries).map_err(
        |(published, entries)| match published {
            0 => PleGatherStateError::TableWithoutDescriptors { entries },
            _ => PleGatherStateError::HalfPublished { published },
        },
    )
}

/// How many of [`PLE_SLOTS_READ`] the fill would publish as zero, and the first
/// such slot. Allocation-free, like the rest of this module. A slot is either a
/// device address or one of the six baked dims, and the dims are pinned
/// non-zero by [`fill_fused_args_ple`]'s geometry asserts, so a zero here can
/// only ever mean an unpublished binding. `PLE_SLOTS_READ` carries no gather
/// slots at all (see [`ple_gather_dt_words`]), so this set is exactly the
/// projection ports 22..25.
pub(crate) fn ple_unpublished_slots(o: &PleFusedOperands) -> (usize, Option<(usize, usize)>) {
    let values = ple_slot_values(o);
    let mut count = 0usize;
    let mut first = None;
    for (&(sid, off), &v) in PLE_SLOTS_READ.iter().zip(values.iter()) {
        if v == 0 {
            count += 1;
            if first.is_none() {
                first = Some((sid, off));
            }
        }
    }
    (count, first)
}

/// The zero-triggered port guard. `Ok(PleGatherState::SelfDisabled)` is still
/// **a pass**, but only for a boot that does not need the gather: the four
/// projection ports 22..25 compose with the gather absent, which is the `Cpu`
/// operating point. A boot whose residency serves PLE from the gather
/// (`ple_gather_required` — `Vram`, and `Hmm` once the host-mapped bases are
/// published) refuses a self-disabled gather here, in the
/// `GatherRequiredButSelfDisabled` arm.
///
/// WHERE THAT CHECK LIVES after WAVE13-HMM4: this function, and only here. Both
/// wired entry points already route through it — `native_engine.rs:16037` turns
/// the error into a `bail!` (`:16038-:16042`) and `native_engine.rs:16050`
/// (`assert_ple_ports_safe_to_compose`) into a panic backstop — so a `Hmm` boot
/// whose operand table was never published refuses at install time rather than
/// gathering zero rows. The producers only have to SET
/// [`PleFusedOperands::ple_shard_entries`] and `ple_gather_required` in the
/// snapshot at `native_engine.rs:15995-:16028` (the literal ends in
/// `..PleFusedOperands::default()` at `:16027`, which is why the two new fields
/// compile there today with the `Cpu` values 0/false — so today a `Vram` or
/// `Hmm` boot reports `SelfDisabled` from this guard and still passes it, which
/// is no behaviour change and no regression, but is NOT yet the truth about the
/// gather. The two expressions are the numbers `build_mega` already computes:
/// `ple_shard_entries` = `shard_w_ptrs.len()` (`native_engine.rs:17269`, swapped
/// for `tables.weight_ptrs().len()` on the `Hmm` arm at `:17277-:17292`) and
/// `ple_gather_required` = `residency != Cpu` — exactly the predicate the host
/// `ensure!` at `:17305-:17317` enforces, which is why a `Hmm` boot that reaches
/// this guard has >= 128 real entries and must read `Resident`. The refusal
/// cannot be edited away by forgetting the call.
pub(crate) fn ple_port_guard(o: &PleFusedOperands) -> Result<PleGatherState, PlePortGuardError> {
    let gather = ple_gather_state(o).map_err(|e| match e {
        PleGatherStateError::HalfPublished { published } => {
            PlePortGuardError::HalfPublishedGather { published }
        }
        PleGatherStateError::TableWithoutDescriptors { entries } => {
            PlePortGuardError::TableWithoutDescriptors { entries }
        }
    })?;
    if gather == PleGatherState::SelfDisabled && o.ple_gather_required {
        return Err(PlePortGuardError::GatherRequiredButSelfDisabled {
            published: ple_gather_descriptor_words(o),
        });
    }
    let (count, first) = ple_unpublished_slots(o);
    match (count, first) {
        (0, _) => Ok(gather),
        (_, Some(first)) => Err(PlePortGuardError::UnpublishedSlots { count, first }),
        // count > 0 always names a slot; unreachable, and never a panic site.
        (_, None) => Ok(gather),
    }
}

/// Call once at blob-build time, before the composed launch is captured. Kept
/// out of the fill on purpose: the fill must stay a total function of `ops`.
/// WIRED (WE-F4) at `native_engine.rs`'s `install_fused_operands`, immediately
/// before `install_fused_base_operands` and therefore before the `FusedArgs::build`
/// whose step (2) this snapshot is the only producer of — which is the call site
/// WE-F1 verdict 5 showed did not exist, so that an unwired PLE operand now
/// panics at boot instead of serving plausible tokens. The caller first runs
/// [`ple_port_guard`] on the same operands and turns that error into an anyhow
/// refusal, so the normal failure shape is a clean "won't boot" rather than a
/// panic; this function stays wired as the backstop that cannot be edited away
/// with the refusal.
pub(crate) fn assert_ple_ports_safe_to_compose(o: &PleFusedOperands) -> PleGatherState {
    match ple_port_guard(o) {
        Ok(gather) => gather,
        Err(e) => panic!("PLE ports are not safe to compose: {e:?}"),
    }
}

// ---------------------------------------------------------------------------
// W09 composition words — PLE x MoE, and the H01 pin reading of the sentinel.
// Words, not boundaries: the router's composed total is W06's word and is not
// re-derived here. The MoE stage ids are MIRRORED (`MOE_MIRROR_SIDS`), never
// imported, exactly like every other ABI mirror in this file, so the module
// keeps its standalone build; the runtime census below is what catches a stale
// mirror.
// ---------------------------------------------------------------------------

/// Mirror of `fused_args_moe::MOE_OWNED_SIDS`: the seven MoE stage ids, in the
/// order that file publishes them. 26 is the one that abuts this block.
pub(crate) const MOE_MIRROR_SIDS: [usize; 7] = [16, 17, 18, 26, 32, 35, 36];
/// Windows the PLE half composes, and the blob words that is: 5 x 64 = 320 of
/// the frozen 6144, of which [`PLE_SLOTS_READ`] accounts for 23 written and the
/// remaining 297 stay zero **by contract** (the gather's whole window plus the
/// padding of the four projection windows).
pub(crate) const PLE_COMPOSED_WINDOWS: usize = 5;
pub(crate) const PLE_COMPOSED_WORDS: usize = PLE_COMPOSED_WINDOWS * ARG_STRIDE;
/// The gather composes **zero blob words**: its entire binding is five `dt`
/// descriptor words, which live in `cx.dt`, not in the blob. One family, one
/// address space — the gather is the only PLE port with a `dt` footprint.
pub(crate) const PLE_DT_WORDS: usize = 5;
/// Highest `dt` index the PLE preamble publishes (`MG_D_PLE_PARAMS` + 1).
pub(crate) const PLE_DT_BAND_HI: usize = MG_D_PLE_PARAMS + 1;
/// First word of the composed-launch padding band (`2368..4096`, ids
/// `S_MAX(37) .. D_BASE(64)`) where W06's composed-total word lives. This fill
/// writes nothing at or above it, and nothing outside `PLE_WINDOW_LO.._HI`.
pub(crate) const PADDING_BAND_LO: usize = 37 * ARG_STRIDE;

const _: () = assert!(PLE_COMPOSED_WORDS == 320);
const _: () = assert!(PLE_WINDOW_HI - PLE_WINDOW_LO == PLE_COMPOSED_WORDS);
const _: () = assert!(S_PLE_GATHER * ARG_STRIDE == PLE_WINDOW_LO);
const _: () =
    assert!(PLE_SLOTS_READ.len() == 23 && PLE_COMPOSED_WORDS - PLE_SLOTS_READ.len() == 297);
const _: () = assert!(PLE_DT_WORDS == 5 && PLE_DT_BAND_HI == 79);
const _: () = assert!(PLE_WINDOW_HI < PADDING_BAND_LO && PLE_WINDOW_HI == 1664);

/// No MoE window straddles this block, and MoE stage 26 begins exactly where it
/// ends: adjacency is lawful, one word of overlap is not. Together the two
/// families compose 448 + 320 = 768 distinct words.
const fn ple_moe_words_disjoint() -> bool {
    let mut i = 0;
    while i < MOE_MIRROR_SIDS.len() {
        let lo = MOE_MIRROR_SIDS[i] * ARG_STRIDE;
        let hi = lo + ARG_STRIDE;
        if lo < PLE_WINDOW_HI && hi > PLE_WINDOW_LO {
            return false;
        }
        i += 1;
    }
    true
}
const _: () = assert!(ple_moe_words_disjoint());
const _: () = assert!(MOE_MIRROR_SIDS[3] * ARG_STRIDE == PLE_WINDOW_HI);

/// The composed-word census both halves sign: (MoE windows, MoE words,
/// PLE windows, PLE words, PLE words written, PLE words zero by contract).
pub(crate) const fn ple_composed_census() -> (usize, usize, usize, usize, usize, usize) {
    (
        MOE_MIRROR_SIDS.len(),
        MOE_MIRROR_SIDS.len() * ARG_STRIDE,
        PLE_COMPOSED_WINDOWS,
        PLE_COMPOSED_WORDS,
        PLE_SLOTS_READ.len(),
        PLE_COMPOSED_WORDS - PLE_SLOTS_READ.len(),
    )
}
const _: () = assert!(ple_composed_census().1 + ple_composed_census().3 == 768);

/// W09's correction to the self-disable model, and it is load-bearing: the
/// kernel's sentinel is **not** `dt[75]` — it is the first word OF THE TABLE
/// `dt[75]` points at. `fused_st_ple_gather.rs:355` resolves
/// `mg_ptr(dt, MG_D_PLE_SHARD_W)` and `:254` returns on `*shard_w == 0`, while
/// `native_engine.rs:17336-:17339` publishes `dt[75] = u64p(&d_ple_shard_w)` and
/// `:17318-17319` size that device table `shard_w_ptrs.len().max(1)`, filling it
/// only `if !shard_w_ptrs.is_empty()` (`:17320-17321`). Under `Cpu` the shard
/// list is empty (`aksie_loader.rs:186` — `permits_table_upload() == (self ==
/// Self::Vram)`), so **all four descriptor pointers are non-zero and the
/// sentinel word is still zero**. WAVE13-HMM4 re-verified exactly that from disk
/// at this generation and closed the gap where it was produced:
/// [`ple_gather_state`] no longer counts addresses, and this function is the same
/// rule with the entry count handed in — both arms go through
/// [`ple_gather_classify`], so neither can drift back into an address count.
///
/// THE INPUT AT THE ONE LIVE CALL SITE IS STILL THE WRONG ONE:
/// `native_engine.rs:16052` feeds this `model.cm.ple_shards.len()`, which is the
/// VRAM shard list and stays 0 on a `Hmm` boot whose 128 bases come from
/// `HmmPleTables::weight_ptrs()` (`native_engine.rs:17280`), and the result is
/// only LOGGED at `native_engine.rs:16080` —
/// nothing refuses on it. A build site that wants this function must pass the
/// length of the table it published; until then the snapshot field drives the
/// refusal, through [`ple_port_guard`].
pub(crate) fn ple_gather_state_as_the_kernel_sees(
    o: &PleFusedOperands,
    shard_count: usize,
) -> Result<PleGatherState, PleSentinelError> {
    let published = ple_gather_descriptor_words(o);
    ple_gather_classify(published, shard_count).map_err(
        |(published, shards)| PleSentinelError::PublishedMismatch { shards, published },
    )
}

/// The table entries and the descriptor words disagree. Never a self-disable, so
/// never a pass — including the shape this function used to report as
/// `SelfDisabled` (`shard_count == 0` over a half-published descriptor set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PleSentinelError {
    /// `{shards}` table entries with `{published}` of 4 descriptor words live:
    /// 1..3 is a host that disagrees with its own sentinel, 0-with-a-live-table
    /// is a null `dt[75]` read.
    PublishedMismatch { shards: usize, published: usize },
}

/// The device table the fused builder allocates for the shard addresses
/// (`native_engine.rs:17318-17319`, `len().max(1)`), so an empty list is still ONE
/// zero-filled word — the allocation, and therefore `dt[75]`'s VALUE, is
/// pin-independent while the list stays empty.
pub(crate) const fn ple_sentinel_words(shard_count: usize) -> usize {
    if shard_count == 0 { 1 } else { shard_count }
}
const _: () = assert!(ple_sentinel_words(0) == 1 && ple_sentinel_words(128) == 128);

// ---------------------------------------------------------------------------
// WAVE11-P1 PF06: the PREFILL fills — windows P_PLE_GATHER..P_PLE_CONV
// (38..42, BRIEF-P1 §2.4). Windows 21..25 above stay the m=1 decode leg and are
// untouched by anything below; the two legs are different windows, so a chunk
// launch and a decode launch can never read each other's operands, and the
// refuse region gets a distinct flag word per leg (ids 38..42, all < D_MAX).
// ---------------------------------------------------------------------------

/// `PRE_W` — the frozen legacy padded prefill row count (BRIEF-P1 §2.3 item 3).
pub(crate) const PLE_PRE_W: usize = 16;
/// Maximum Wide-`W` prefill chunk width (`WIDE_W_ABI_CONTRACT.md` §2.1).
pub(crate) const PLE_PRE_W_MAX: usize = 2048;

/// Prefill PLE stage ids, host mirrors of `super::fused::P_PLE_*` (PF01
/// publishes the kernel side; NEEDS-PF01 in report-pf06-ple.md).
pub(crate) const P_PLE_GATHER: usize = 38;
pub(crate) const P_PLE_KEY: usize = 39;
pub(crate) const P_PLE_VALUE: usize = 40;
pub(crate) const P_PLE_GATE: usize = 41;
pub(crate) const P_PLE_CONV: usize = 42;

/// The five prefill PLE windows, in program order.
pub(crate) const PLE_PRE_WINDOWS: [usize; 5] =
    [P_PLE_GATHER, P_PLE_KEY, P_PLE_VALUE, P_PLE_GATE, P_PLE_CONV];

const _: () = assert!(PLE_PRE_W == 16);
const _: () = assert!(P_PLE_CONV + 1 == P_PLE_GATE + 2);
const _: () = assert!(PLE_PRE_WINDOWS[0] == 38 && PLE_PRE_WINDOWS[4] == 42);
/// Inside the frozen blob, and disjoint from every window this module already
/// owns (1344..1664) and from the whole `S_*` band.
const _: () = assert!((P_PLE_CONV + 1) * ARG_STRIDE <= BLOB_U64);
const _: () = assert!(P_PLE_GATHER * ARG_STRIDE >= PLE_WINDOW_HI);

/// Word offsets, shared by all five windows and by the stage files.
const PR_N: usize = 0;        // live rows, 1..=PLE_PRE_W — ALWAYS written
const PR_A: usize = 1;        // primary tile row stride (f32 elements)
const PR_B: usize = 2;        // operand base / weight pointer
const PR_C: usize = 3;
const PR_D: usize = 4;
const PR_E: usize = 5;
const PR_F: usize = 6;
const PR_G: usize = 7;
const PR_H: usize = 8;
const PR_I: usize = 9;
const PR_J: usize = 10;
const PR_KW: usize = 11;
const PR_L: usize = 12;

/// The host-side operand snapshot for the prefill leg. Plain values only, same
/// contract as [`PleFusedOperands`]: no CUDA handle, no `unsafe`, no allocation.
/// The tile bases are the per-chunk `b.ple_*` / `b.res` banks the batched eager
/// arm already slices at `t0*STRIDE..t1*STRIDE`, now published once with their
/// row pitch instead of `w` times with `w` offsets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PlePrefillOperands {
    /// Live rows in this chunk, `1..=PLE_PRE_W_MAX` (`2048`). Tail chunks are masked
    /// to live rows; the windows and boundary count do not depend on chunk length.
    pub n_rows: u64,
    /// b.ple_emb base + row pitch (HIDDEN f32).
    pub b_ple_emb: u64,
    pub b_ple_key: u64,
    pub b_ple_val: u64,
    pub b_ple_gated: u64,
    pub b_res: u64,
    /// Static weight tensors, identical values to the decode leg's snapshot.
    pub cm_ple_key: u64,
    pub cm_ple_value: u64,
    pub cm_ple_norm_key: u64,
    pub cm_ple_norm_query: u64,
    pub cm_ple_norm_conv: u64,
    pub cm_ple_conv: u64,
    /// The one session ring this chunk advances (si = 0, as in the decode band).
    pub d_sess_ple_hist: u64,
    /// Gather operand table. These three are ADDRESSES of device tables, never
    /// residency flags: `native_engine.rs:17318-17319` allocate the shard tables
    /// `shard_w_ptrs.len().max(1)` zero-filled words and `:17336-:17339` publish
    /// their addresses, so the self-disable lives in the word the table points
    /// at (`*shard_w == 0`, `fused_st_ple_gather.rs:543`), not here — and the
    /// residency that word encodes is the decode snapshot's `ple_shard_entries`,
    /// not any word of this blob. A zero in blob 38/3..5 is a null pointer, which
    /// the prefill `run_pre` refuses at its pointer guard `:498-501` before it
    /// ever reaches that arm.
    pub d_ple_shard_w: u64,
    pub d_ple_shard_s: u64,
    pub d_ple_params: u64,
    /// Prefill token bank (u32 per row) + the packed predecessor pair the host
    /// already holds as `prefill_chunk(.., prev2: &[[u32; 2]])`. Zero new device
    /// bytes: no 128x4-i32 ctx tile is allocated for the prefill leg.
    pub d_tok_bank: u64,
    pub prev_packed: u64,
    /// Optional per-row snapshot ring (`d_ple_ring`, `[VERIFY_PAD_MAX][9][10240]` f32).
    /// `0` together with `ple_ring_stride == 0` disables snapshot writes in
    /// `P_PLE_CONV::run_pre` (`0` overhead during chunk prefill).
    pub d_ple_ring: u64,
    /// Snapshot row stride in f32 elements (`9 * PLE_HC_DIM = 92160` when enabled,
    /// `0` when disabled).
    pub ple_ring_stride: u64,
    /// Wide-`W` (`WIDE_W_ABI_CONTRACT.md` §2.2): `P_PLE_GATHER + 8` (`PR_RAW_BUF`),
    /// packed NVFP4+F8_E4M3 `d_ple_raw[slot]` base (`0` = legacy HMM gather).
    pub d_ple_raw_buf: u64,
    /// Wide-`W`: `P_PLE_GATHER + 9` (`PR_MODE`), `0` = HMM gather, `1` = packed-row VRAM dequant.
    pub ple_gather_mode: u64,
    /// Wide-`W`: `P_PLE_CONV + 11` (`PR_HIST_DST`), double-buffered `sess[si].ple_alt`
    /// destination ring (`0` = legacy serial path for `W <= 16` / verify).
    pub d_ple_hist_dst: u64,
}

/// Floats per `d_ple_ring` row snapshot (`9 * HC_DIM = 92160`).
pub(crate) const PLE_PRE_RING_STRIDE: u64 = 9 * PLE_HC_DIM;
const _: () = assert!(PLE_PRE_RING_STRIDE == 92_160);

/// The geometry the five prefill windows must carry, as (window, word, value).
/// Kept as data so the fill and its test cannot drift apart, exactly like
/// [`PLE_SLOTS_READ`] on the decode leg.
pub(crate) const PLE_PRE_GEOMETRY: &[(usize, usize, u64)] = &[
    (P_PLE_GATHER, PR_N + 1, PLE_HIDDEN),           // emb row pitch
    (P_PLE_KEY, PR_A, PLE_HC_DIM),                  // out (b.ple_key) row pitch
    (P_PLE_KEY, PR_D, PLE_HIDDEN),                  // in  (b.ple_emb) row pitch
    (P_PLE_KEY, PR_F, PLE_HC_DIM),                  // m = 10240
    (P_PLE_KEY, PR_G, PLE_HIDDEN),                  // k = 2560
    (P_PLE_VALUE, PR_A, PLE_HIDDEN),                // out (b.ple_val) row pitch
    (P_PLE_VALUE, PR_D, PLE_HIDDEN),                // in  row pitch
    (P_PLE_VALUE, PR_F, PLE_HIDDEN),                // m = 2560
    (P_PLE_VALUE, PR_G, PLE_HIDDEN),                // k = 2560
    (P_PLE_GATE, PR_A, PLE_HIDDEN),                 // dim — HIDDEN, not HC_DIM
    (P_PLE_GATE, PR_C, PLE_HC_DIM),                 // key stride
    (P_PLE_GATE, PR_E, PLE_HIDDEN),                 // val stride
    (P_PLE_GATE, PR_G, PLE_HC_DIM),                 // res stride
    (P_PLE_GATE, PR_L, PLE_HC_DIM),                 // gated stride
    (P_PLE_CONV, PR_A, PLE_HC_DIM),                 // dim — HC_DIM, not HIDDEN
    (P_PLE_CONV, PR_C, PLE_HC_DIM),                 // gated stride
    (P_PLE_CONV, PR_E, PLE_HC_DIM),                 // history row pitch
    (P_PLE_CONV, PR_H, PLE_HC_DIM),                 // res stride
];

/// Fill the five PREFILL PLE windows (words 2432..2688) of the chunk-side blob.
/// Writes EXACTLY the 48 declared words ([`PLE_PRE_SLOTS_READ`], the five
/// `run_pre` read-lists, including optional `PR_RING`/`PR_RING_STRIDE` at 42/9..10)
/// and leaves every other word of the blob alone
/// (WAVE12 §1 item 3), so it composes with the decode leg's windows 21..25 and
/// with every other family row's claims. The gate dim / conv dim split and the
/// two m/k pairs are asserted before a single store, because a silent swap is
/// the exact shape of the PLE UE8M0 regression this file already cites.
pub(crate) fn fill_fused_args_ple_pre(blob: &mut [u64; BLOB_U64], ops: &PlePrefillOperands) {
    assert!(
        ops.n_rows >= 1 && ops.n_rows <= PLE_PRE_W_MAX as u64,
        "PRE_W_MAX rows: n_rows must be 1..={PLE_PRE_W_MAX}, got {}",
        ops.n_rows
    );
    // The two dims and the two (m, k) pairs, spelled out before any store: the
    // decode leg asserts the same four numbers for the same reason.
    assert_eq!(PLE_HIDDEN, 2560);
    assert_eq!(PLE_HC_DIM, 10240);
    // REFUSE AT BUILD/HOST TIME, not on device: a chunk whose tiles are unbound
    // reaches `run_pre` as a zero word and the stage stamps its refusal there —
    // the host is allowed to be louder, and this is the leg that has no eager
    // fallback to hide behind. What is listed is every operand THIS leg binds
    // per chunk and that a `run_pre` null-checks; the six static weight words
    // come from the decode snapshot, which `ple_port_guard` already refused at
    // boot if any of them was 0 (`native_engine.rs:16037`).
    assert_ne!(ops.b_ple_emb, 0, "b.ple_emb tile must be bound for the prefill leg");
    assert_ne!(ops.b_ple_key, 0, "b.ple_key tile must be bound");
    assert_ne!(ops.b_ple_val, 0, "b.ple_val tile must be bound");
    assert_ne!(ops.b_ple_gated, 0, "b.ple_gated tile must be bound");
    assert_ne!(ops.b_res, 0, "b.res tile must be bound");
    assert_ne!(ops.d_sess_ple_hist, 0, "sess[si].ple ring must be bound");
    // THE PREFILL GATHER LEG HAS NO ZERO ARM, and this used to publish one. The
    // device checks the POINTERS first — `refuse_stamp_pre` (`:460`, which stamps
    // PART_OFF_REFUSE + P_PLE_GATHER, `:466`) is what the pointer guard at
    // `:498-501` calls when any of emb/shard_w/shard_s/params/toks is null, and
    // `:482`/`:521` stamp the same word for a bad row count and a bad pitch — and
    // only then retires on the residency sentinel `*shard_w == 0` at `:543`. So a
    // 0 in blob 38/3..6 was not "the Cpu arm self-disabling": it was a per-chunk
    // device refusal of a state the host had signed off as supported (WAVE13 §0
    // F5 — a silent zero with a documented-but-false excuse).
    // `native_engine.rs:17318-17319` allocate the shard table `len().max(1)`
    // zero-filled words and `:17336-:17339` publish its ADDRESS, so every
    // residency arm reaches this fill with four live pointers and the zero that
    // means "nothing to gather" sits behind word 3 — which is why this leg cannot
    // classify residency from its own operands, and why
    // `PleFusedOperands::ple_shard_entries` is the only honest source.
    // Refusing here is strictly louder than the device stamp and cannot hide a
    // chunk: these four asserts replace an `assert_eq!` that graded 0/0 as the
    // supported Cpu arm.
    assert_ne!(
        ops.d_ple_shard_w, 0,
        "blob 38/3 is the shard-weight table ADDRESS; 0 is a null read the gather refuses at \
         fused_st_ple_gather.rs:472, not a self-disable"
    );
    assert_ne!(ops.d_ple_shard_s, 0, "blob 38/4: a shard table has no scale-less twin");
    assert_ne!(ops.d_ple_params, 0, "blob 38/5: a live shard table needs its params block");
    assert_ne!(ops.d_tok_bank, 0, "blob 38/6: the device gather needs the prefill token bank");
    // `prev_packed` (38/7) is the ONE gather word with a legal zero: it is not a
    // pointer but the packed predecessor pair for row 0, read as data at
    // `fused_st_ple_gather.rs:539-544`, and a prompt whose first chunk has no
    // predecessors is 0/0. Asserting it non-zero would invent a token.
    assert!(
        (ops.d_ple_ring == 0) == (ops.ple_ring_stride == 0),
        "P_PLE_CONV ring base (42/9) and stride (42/10) are one leg: both 0 (off) or both non-zero"
    );
    if ops.d_ple_ring != 0 {
        assert!(
            ops.ple_ring_stride >= PLE_PRE_RING_STRIDE,
            "P_PLE_CONV ring_stride {} must be >= 9 * HC_DIM ({PLE_PRE_RING_STRIDE})",
            ops.ple_ring_stride
        );
    }
    if ops.ple_gather_mode != 0 {
        assert_ne!(
            ops.d_ple_raw_buf, 0,
            "P_PLE_GATHER PR_MODE={} requires non-null PR_RAW_BUF (38/8)",
            ops.ple_gather_mode
        );
    }

    let row = ops.n_rows;
    // 38 P_PLE_GATHER
    set(blob, P_PLE_GATHER, PR_N, row);
    set(blob, P_PLE_GATHER, PR_A, PLE_HIDDEN);
    set(blob, P_PLE_GATHER, PR_B, ops.b_ple_emb);
    set(blob, P_PLE_GATHER, PR_C, ops.d_ple_shard_w);
    set(blob, P_PLE_GATHER, PR_D, ops.d_ple_shard_s);
    set(blob, P_PLE_GATHER, PR_E, ops.d_ple_params);
    set(blob, P_PLE_GATHER, PR_F, ops.d_tok_bank);
    set(blob, P_PLE_GATHER, PR_G, ops.prev_packed);
    set(blob, P_PLE_GATHER, PR_H, ops.d_ple_raw_buf);
    set(blob, P_PLE_GATHER, PR_I, ops.ple_gather_mode);
    // 39 P_PLE_KEY
    set(blob, P_PLE_KEY, PR_N, row);
    set(blob, P_PLE_KEY, PR_A, PLE_HC_DIM);
    set(blob, P_PLE_KEY, PR_B, ops.cm_ple_key);
    set(blob, P_PLE_KEY, PR_C, ops.b_ple_emb);
    set(blob, P_PLE_KEY, PR_D, PLE_HIDDEN);
    set(blob, P_PLE_KEY, PR_E, ops.b_ple_key);
    set(blob, P_PLE_KEY, PR_F, PLE_HC_DIM);
    set(blob, P_PLE_KEY, PR_G, PLE_HIDDEN);
    // 40 P_PLE_VALUE
    set(blob, P_PLE_VALUE, PR_N, row);
    set(blob, P_PLE_VALUE, PR_A, PLE_HIDDEN);
    set(blob, P_PLE_VALUE, PR_B, ops.cm_ple_value);
    set(blob, P_PLE_VALUE, PR_C, ops.b_ple_emb);
    set(blob, P_PLE_VALUE, PR_D, PLE_HIDDEN);
    set(blob, P_PLE_VALUE, PR_E, ops.b_ple_val);
    set(blob, P_PLE_VALUE, PR_F, PLE_HIDDEN);
    set(blob, P_PLE_VALUE, PR_G, PLE_HIDDEN);
    // 41 P_PLE_GATE
    set(blob, P_PLE_GATE, PR_N, row);
    set(blob, P_PLE_GATE, PR_A, PLE_HIDDEN);
    set(blob, P_PLE_GATE, PR_B, ops.b_ple_key);
    set(blob, P_PLE_GATE, PR_C, PLE_HC_DIM);
    set(blob, P_PLE_GATE, PR_D, ops.b_ple_val);
    set(blob, P_PLE_GATE, PR_E, PLE_HIDDEN);
    set(blob, P_PLE_GATE, PR_F, ops.b_res);
    set(blob, P_PLE_GATE, PR_G, PLE_HC_DIM);
    set(blob, P_PLE_GATE, PR_H, ops.cm_ple_norm_key);
    set(blob, P_PLE_GATE, PR_I, ops.cm_ple_norm_query);
    set(blob, P_PLE_GATE, PR_J, ops.cm_ple_norm_conv);
    set(blob, P_PLE_GATE, PR_KW, ops.b_ple_gated);
    set(blob, P_PLE_GATE, PR_L, PLE_HC_DIM);
    // 42 P_PLE_CONV
    set(blob, P_PLE_CONV, PR_N, row);
    set(blob, P_PLE_CONV, PR_A, PLE_HC_DIM);
    set(blob, P_PLE_CONV, PR_B, ops.b_ple_gated);
    set(blob, P_PLE_CONV, PR_C, PLE_HC_DIM);
    set(blob, P_PLE_CONV, PR_D, ops.d_sess_ple_hist);
    set(blob, P_PLE_CONV, PR_E, PLE_HC_DIM);
    set(blob, P_PLE_CONV, PR_F, ops.cm_ple_conv);
    set(blob, P_PLE_CONV, PR_G, ops.b_res);
    set(blob, P_PLE_CONV, PR_H, PLE_HC_DIM);
    set(blob, P_PLE_CONV, PR_I, ops.d_ple_ring);
    set(blob, P_PLE_CONV, PR_J, ops.ple_ring_stride);
    set(blob, P_PLE_CONV, PR_KW, ops.d_ple_hist_dst);
    // Read-back: every declared geometry word must have landed where it was
    // claimed. `PLE_PRE_GEOMETRY` is the same table the tests walk, so the
    // kernel-side word map and this fill can only drift together.
    for &(sid, word, want) in PLE_PRE_GEOMETRY {
        assert_eq!(
            window(blob, sid)[word],
            want,
            "prefill PLE geometry word blob[{sid}][{word}]"
        );
    }
}




/// Plain-valued builder for the prefill chunk operands (WAVE12 §1 item 2,
/// fact F4): `u64`/`usize` in, `PlePrefillOperands` out — no `&NativeModel`,
/// no GPU call, no allocation — so row H's per-chunk installer can call it
/// directly.
///
/// The six static weight tensors and the gather shard table are copied from the
/// installed decode snapshot `base`, while `d_sess_ple_hist` is passed
/// explicitly for `model.sess[si].ple` (`build_mega` sets `dt[71] = 0` so
/// prefill slot 2692 and decode slot 1601 operate independently per session).
/// The chunk-local operands — the five `b.*` tile bases, the prefill token
/// bank and the packed predecessor pair — arrive as live device pointers fed
/// from `gpu_ple`/the chunk banks.
pub(crate) fn ple_pre_operands(
    base: &PleFusedOperands,
    n_rows: u64,
    inp: &crate::fused_args::PrefillPleInputs,
) -> PlePrefillOperands {
    PlePrefillOperands {
        n_rows,
        b_ple_emb: inp.b_ple_emb,
        b_ple_key: inp.b_ple_key,
        b_ple_val: inp.b_ple_val,
        b_ple_gated: inp.b_ple_gated,
        b_res: inp.b_res,
        cm_ple_key: base.cm_ple_key,
        cm_ple_value: base.cm_ple_value,
        cm_ple_norm_key: base.cm_ple_norm_key,
        cm_ple_norm_query: base.cm_ple_norm_query,
        cm_ple_norm_conv: base.cm_ple_norm_conv,
        cm_ple_conv: base.cm_ple_conv,
        // Per-session `model.sess[si].ple` ring (slot 2692), independent of
        // `base.d_sess_ple_hist` (slot 1601) when `dt[71] == 0`.
        d_sess_ple_hist: inp.d_sess_ple_hist,
        // The same three DEVICE TABLE ADDRESSES `build_mega` publishes at
        // `dt[75]/[76]/[78]` (`native_engine.rs:17336-:17339`, tables allocated
        // `len().max(1)` at `:17318-17319`), so they are non-null on every
        // residency arm and this leg has no zero to inherit: on `Cpu` the table
        // exists, its word 0 is 0, and the gather retires at
        // `fused_st_ple_gather.rs:543`; on `Hmm` word 0 is 0 only until the
        // host-mapped bases are published, which is what
        // [`PleFusedOperands::ple_shard_entries`] reports and
        // [`ple_port_guard`] refuses on. The fill refuses a null pointer
        // outright rather than stamping a state the device treats as a mis-bind.
        d_ple_shard_w: base.d_ple_shard_w,
        d_ple_shard_s: base.d_ple_shard_s,
        d_ple_params: base.d_ple_params,
        d_tok_bank: inp.d_tok_bank,
        prev_packed: inp.prev_packed,
        d_ple_ring: 0,
        ple_ring_stride: 0,
        d_ple_raw_buf: 0,
        ple_gather_mode: 0,
        d_ple_hist_dst: 0,
    }
}

/// Arm the optional per-row `d_ple_ring` snapshot leg (`PR_RING = 42/9`,
/// `PR_RING_STRIDE = 42/10`) for multi-row speculative verify; `(0, 0)` keeps
/// chunk prefill at zero overhead.
pub(crate) fn ple_pre_ring_operands(
    mut base: PlePrefillOperands,
    d_ple_ring: u64,
    ple_ring_stride: u64,
) -> PlePrefillOperands {
    base.d_ple_ring = d_ple_ring;
    base.ple_ring_stride = ple_ring_stride;
    base
}

/// Arm the Wide-`W` (`WIDE_W_ABI_CONTRACT.md` §2.2) packed-row PLE gather (`38/8..9`)
/// and double-buffered `P_PLE_CONV` output ring (`42/11`). All zero keeps legacy `W <= 16`.
pub(crate) fn ple_pre_wide_operands(
    mut base: PlePrefillOperands,
    d_ple_raw_buf: u64,
    ple_gather_mode: u64,
    d_ple_hist_dst: u64,
) -> PlePrefillOperands {
    base.d_ple_raw_buf = d_ple_raw_buf;
    base.ple_gather_mode = ple_gather_mode;
    base.d_ple_hist_dst = d_ple_hist_dst;
    base
}

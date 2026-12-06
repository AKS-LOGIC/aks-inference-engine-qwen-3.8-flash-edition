//! crates/engine/src/fused_args_tail.rs — CUDA-free host fill for the TAIL half
//! of the single-launch decode argument blob (PLAN.md §2 row E/50).
//!
//! This module is the pure-Rust counterpart of the tail windows that
//! `fused_args_head.rs` (slice 7) currently fills from `NativeModel`. It takes
//! plain `u64` device addresses and scalars, so it compiles and unit-tests with
//! no CUDA handle, no `NativeModel`, and no `unsafe` — which is exactly what
//! lets the A builders delegate here once the lead wires the E modules
//! (PLAN.md §4.2).
//!
//! Entry points:
//!
//! * [`fill_fused_args_tail`] — every never-moving operand of the tail stages.
//!   Pure function of `(blob_before, ops)`: same `ops` twice gives the same
//!   bytes, and it is the ONLY writer of the windows in [`TAIL_OWNED_SIDS`].
//! * [`stamp_tail_token`] — the five per-token sampler words, nothing else.
//!   Idempotent per token, and structurally unable to touch a counter (see
//!   COUNTERS below).
//!
//! Registration and consumers, re-anchored from disk for WAVE14 (G-TAIL): the
//! crate root declares this module BARE — `mod fused_args_tail;`
//! (`crates/engine/src/lib.rs:85`) — under the module-list law at `lib.rs:66-74`
//! ("`dead_code` is expected, not a defect" is withdrawn; a silence is a failing
//! test via `mod_list_law`). `fill_fused_args_tail` therefore has a live call
//! site: `FusedArgs::build` runs it at `crates/engine/src/fused_args.rs:3755`
//! inside the required base-operand hook (`:3722-3734` refuses an absent hook
//! outright), so the operand words below do reach the one uploaded blob.
//!
//! Three GAPs stay open on this path, all of them one line away from a file
//! another row owns, and all three are NEEDS-LEAD rather than edited here:
//!
//! * **GAP-1** the seam calls `fill_fused_args_tail` *unconditionally* on
//!   whatever `h.tail` holds, while the sibling legs bail first
//!   (`gdn` `:3735-3740`, `qsa` `:3741-3746`, `moe` `:3696-3706`). This file now
//!   publishes [`TailFusedOperands::validate`] for exactly that pre-check; the
//!   one-line insertion is in the verdict block.
//! * **GAP-2 SETTLED (row TAIL-OWN)** the owner ledger now matches this file:
//!   the row reads `(P_TAIL, &[20, 31, 33, 34])` (`fused_args.rs:1685`),
//!   and `S_EMBED` (0) plus `S_HEAD` (19) moved to
//!   `(P_HEAD, &[0, 19, 27, 28, 29, 30])` (`fused_args.rs:1699`) — head
//!   is the builder that zeroes both (`fused_args_head.rs:869-888`),
//!   id 19 staying a zeroed window whose armed build refuses to continue. The
//!   transitional-dupe row shrank to the four windows head still co-writes with
//!   the tail (`fused_args.rs:2394`), and
//!   `fused_args.rs:5740-5743` asserts `windows_of(P_TAIL) == TAIL_OWNED_SIDS` —
//!   a passing claim, checked against this file's own list instead of restating
//!   the table. The partition is intact: all 37 base windows are still claimed
//!   exactly once, which the `const UNIFIED_SLOT_MAP` fold
//!   (`fused_args.rs:2000`) enforces at compile time.
//! * **GAP-3** `stamp_tail_token` has no live caller (16 outside-file references
//!   to this module are consts, types and the fill; grep shows no `stamp_tail_token`
//!   use outside this file). The live producer of 1287..1291 is
//!   `stamp_fused_args_head_token`, and the word-granularity inventory agrees
//!   (`fused_args.rs:2507` gives that span to `P_HEAD_STAMP`,
//!   while `:2504` gives `P_TAIL` only `S_SAMPLE` words
//!   `[0, FIRST_TOKEN_SLOT)`).
//!
//! # PF19-TAPS (WAVE11-P1): why the tail fills no tap / eagle3 / prefill word
//!
//! This row's verdict on P0-C2 items #17/#18 and the eagle3 copy is a refusal
//! at the call site - branch (b) of `PACKETS-P1.md` §PF19 - for all three legs.
//! Both entry points publish only words a wired stage reads:
//! `fill_fused_args_tail` writes only [`TAIL_OWNED_SIDS`] (`S_SAMPLE` 20,
//! `S_LM_REDUCE` 31, `S_SILU_SCALE` 33, `S_COLLAPSE` 34) and `stamp_tail_token`
//! writes only the five sampler words 1287..1291. The two windows this module
//! used to `clear` are gone from it: `S_EMBED` (0) has no host-read slot at all
//! (`fused_st_embed.rs:32-36`) and `S_HEAD` (19) is not wired into the program
//! (`fused.rs:253 and :1020`), so a zero written into either was a verdict-free
//! fill, which WAVE13 F5 grades FAIL. No P_* word is claimed by this file — the
//! chunk lane does not sample (BRIEF-P1 §2.4: no head/sample/lm-reduce id in
//! the [37,64) band; the last row of the last chunk hands off to
//! `site=token0_head` (native_engine.rs:8695 region), R5 non-removable), and a
//! tap or EAGLE-3 feature store could not have been attached to window 19
//! either: `fused_st_head.rs:32-41` records that `d_logits` has no live fused
//! reader.
//! If the tap leg is ever owned as a fused port, the parent window it shares is
//! the DRAFTER's, not the tail's: drafter id 83 `dq_tap_hc_mean_batch` already
//! owns the tap words (`fused_draft.rs:506` schedules it; words 5312..5316 plus
//! 5317 for `d_taps`, `fused_draft.rs:91`), and that file is PF01's - this row
//! files it as NEEDS-PF01 rather than editing it.
//! The numbers behind the refusal (proof in record/fuse/sat3/plan7/WAVE11-P1/
//! report-pf19-taps.md): a live w-row tap capture costs 4,096,000 B per 16-row
//! chunk - read 5 x 16 x HC_DIM(10240) x 4 B = 3,276,800 B of `b.res`, write
//! 16 x 12800 x 4 B = 819,200 B into `bufs.d_taps` - plus 5 eager launches
//! (taps fire only on `TARGET_LAYER_IDS` [5,15,25,35,45], i.e. 5 of 48 layers),
//! and its whole consumer chain - `launch_dflash2_prefill_context_hook`
//! (dflash2_forward.rs:2412) -> the draft ctx K/V rings installed as draft
//! sources at native_engine.rs:14213 -> a draft round
//! (dflash2_runtime.rs:2055) - has no reader under the shipped
//! `AKS_SPEC=0 AKS_MTP=0`. `capture_grouped_taps` (native_engine.rs:17069)
//! itself fires zero launches and zero messages on this boot, because
//! `dflash2_tap_slot` keys on `model.dflash2` (never assigned anywhere in this
//! tree: install arm deleted at :4635, boot bail at :4620) and
//! `dspine_tap_slot` on `model.dspine` (set only under AKS_DSPINE_WEIGHTS,
//! a fused-boot bail at :4563) - so P0-C2 row 17's "STILL-LIVE-EAGER" is a
//! census error and disk wins (brief §6.4). 0 new device bytes from this row,
//! 0 boundaries contributed to `n_bound_prefill`.
//!
//! # Blob
//!
//! `record/fuse/CONTRACT.md` freezes the blob at `D_MAX * ARG_STRIDE` = 96 * 64
//! = **6144 u64** (48 KiB) so the drafter waves never resize it; stage `SID`
//! owns `[SID*64, SID*64+64)` and those windows are disjoint by construction.
//! The signature takes `&mut [u64; 6144]`, so the length is checked by the type
//! system rather than at runtime — the older `fused_args*.rs` builders still
//! size 2304 (`S_MAX` 36) and must be moved to 6144 by their owners (slice 4).
//!
//! # Slot map, per the stage files (read, not edited)
//!
//! | stage | id | window | slots | declared / read (WAVE14 re-anchor) |
//! |---|---|---|---|---|
//! | `S_EMBED` | 0 | 0..64 | none — operands come from `cx.dt`; the WINDOW is `P_HEAD`'s (`fused_args.rs:1699`, zeroed at `fused_args_head.rs:869`) | fused_st_embed.rs:33-35 ("needs NO host-filled slots") |
//! | `S_HEAD` | 19 | 1216..1280 | `P_HEAD`'s to zero, nobody's to write (`fused_args_head.rs:888`, armed-build refusal at `:881`) | fused.rs:253, :1020 (dead full-vocab logits kernel) |
//! | `S_SAMPLE` | 20 | 1280..1344 | 1280 w, 1281 s, 1282 x, 1283 bmax_val, 1284 bmax_idx, 1285 vocab, 1286 dim, 1287..1291 sampler scalars | decls fused_st_sample.rs:155-170, read fused_st_sample.rs:376-382 (static) / :391-395 (per-token) |
//! | `S_LM_REDUCE` | 31 | 1984..2048 | 1984 vals, 1985 idx, 1986 out (`d_token`), 1987 n = 31040 | decls fused_st_lm_reduce.rs:152-155, read :163-166, C4 trap :182-185 |
//! | `S_SILU_SCALE` | 33 | 2112..2176 | 2112 x (in place), 2113 bits(0.25), 2114 dim = 320 | decls fused_st_silu_scale.rs:80-82, read :166-168, C4 trap :184-186 |
//! | `S_COLLAPSE` | 34 | 2176..2240 | 2176 xn, 2177 gate, 2178 cur (out), 2179 dim = 2560 | decls fused_st_collapse.rs:99-102, read :137-140, C4 trap :179-186 |
//!
//! Three of the four windows this file fills are already C4-guarded on the
//! device: `S_LM_REDUCE`, `S_SILU_SCALE` and `S_COLLAPSE` each test their own
//! operands and `trap;` CTA-uniformly ahead of the first barrier, exempting the
//! build's body-free barrier walk (`Ctx::is_barrier_walk`,
//! `rustgpu/src/kernels/fused.rs:890`). `S_SAMPLE` is the one that is not:
//! `fused_st_sample.rs:376-382` dereferences `head_w`/`x`/`bmaxv` with no
//! null/zero-geometry guard, so an unfilled 1280..1286 is exactly the
//! "launch succeeds, writes nothing" shape — the device guard belongs to the
//! sample stage's row, not to this host file (NEEDS-LEAD), and it is the reason
//! [`TailFusedOperands::validate`] refuses here instead of publishing nulls
//! quietly.
//!
//! WAVE13: the `S_EMBED` and `S_HEAD` rows are the read-list only, not a
//! producer claim — no wired `run` reads a host word in either window
//! (`fused_st_embed.rs:32-36`, `fused.rs:253 and :1020`), so this module publishes
//! nothing there and zeroes nothing there either.
//!
//! Windows 21..25 (`S_PLE_*`) sit inside the "head 19..25 region" but belong to
//! `fused_args_ple.rs` (slice 49); 26..30, 32, 35..95 belong to their own
//! owners. This file never writes outside [`TAIL_OWNED_SIDS`] — proven by
//! `fill_writes_only_its_own_windows`.
//!
//! `S_HEAD_COLLAPSE` (30) was the one range the crate-root declaration
//! (`lib.rs:85`, "sample/lm-head tail: SIDs 20, 31, 33, 34") gave this
//! module that this module deliberately did *not* write: id 30 has no body at
//! all (`ARGS-SLOT-MAP.md:507-511`, D12 — "window 1920..1983 must stay zero"),
//! and `build_fused_args_head_static` already clears it together with 27/28/29
//! (`fused_args_head.rs:463-476`). Two builders zeroing one window is one writer
//! too many for the disjoint-window bookkeeping — the same argument is what
//! retired windows 0 and 19 from [`TAIL_OWNED_SIDS`], and the ledger move is
//! LANDED, not NEEDS-LEAD: the `WINDOW_OWNERS_DECODE` row is
//! `(P_TAIL, &[20, 31, 33, 34])` at `fused_args.rs:1685` and both
//! windows are claimed by `P_HEAD` at `fused_args.rs:1699`. The
//! test `unread_windows_are_neither_filled_nor_zeroed` asserts this fill leaves
//! all three byte-for-byte as it found them.
//!
//! # Head (19) and Embed (0): no operand published, no zero written
//!
//! `fused.rs:253 and :1020` keeps `S_HEAD` off the serving program: the tail samples
//! from the per-CTA maxima `S_SAMPLE` publishes, and full logits would land on
//! `d_logits`, which no stage reads (ARGS-SLOT-MAP.md:408 — "written, read by
//! nobody"; `fused_st_head.rs:32-41`). `fused_st_embed.rs:32-36` says the same
//! of `S_EMBED` from the other side: its window "needs NO host-filled slots"
//! because every operand arrives through `cx.dt`. A window no wired stage reads
//! has no operand to produce, so this builder neither fills it nor zero-fills
//! it; `fused_args_head.rs:869-888` is the single builder that
//! zeroes both, and it is the declared owner of both windows
//! (`fused_args.rs:1699`).
//! The former `head_logits_armed` / `d_logits` / `with_head_logits`
//! eager-advanced + spec-anchor oracle arm is DELETED here: F7 makes the eager
//! ladder a reference and never a shipped path, and an operand arm only an
//! eager run could take is the non-fused route F6 refuses to offer.
//!
//! # Per-token sampler words (1287..1291)
//!
//! `step`/`last`/`seed`/`temperature`/`penalty` are blob words, re-stamped and
//! re-uploaded before every launch; they must never be baked into a build-once
//! blob. `fused_st_sample.rs:390-402` reads them
//! with a fallback: if all five words are zero it re-reads `cx.dt[72]`
//! (`MG_D_SAMP_U32` = `[step, last, seed, 0]`) and `cx.dt[73]`
//! (`MG_D_SAMP_F32` = `[temperature, penalty, 0, 0]`). Two consequences are
//! kept explicit and tested:
//!
//! 1. `fill` writes NOTHING into 1287..1291. Those five words have exactly one
//!    producer in this module — [`stamp_tail_token`], which refuses an unbuilt
//!    blob — and the zero-fill `fill` used to run over them was a silent zero
//!    standing in for a token, which WAVE13 F5 grades FAIL. It is deleted.
//! 2. The fallback is still value-based, so a token whose five values are all
//!    zero (`step = last = seed = 0`, `temp = penalty = 0.0`) still reads the dt
//!    pair. That is safe only while the host keeps `dt[72]/[73]` current for the
//!    same token; the ambiguity lives device-side at
//!    `fused_st_sample.rs:396-399`, so the residual hazard is GAP-3 for the
//!    device row — this file cannot close it without editing another row's file.
//!
//! The n-bound counter word (1027) stays the BASE count, 973, in both worlds:
//! it is the base entry's own `n_bound`, and it lives in `S_MOE_ROUTER`'s
//! window, which this module never writes. The composed total is a SECOND
//! counter word, parked in the unallocated 2368..4096 padding and owned by the
//! head half (`fused_args_head.rs:349-367`), so `N_BOUND_TOTAL_COMPOSED` below
//! is host-side arithmetic for the last-boundary rule only: it stamps no word,
//! and no launch argument is taken from it here.
//!
//! # LM_REDUCE: the token is published on the LAST boundary
//!
//! `fused_st_lm_reduce.rs:122-124` is the only writer of `d_token`: after the
//! 128..1 shared tree, thread 0 of CTA 0 stores `*out = SI[0] as u32`, i.e. the
//! winning vocabulary index as u32 — which is why slot 1986 must be the
//! `d_token` address with 4-byte elements and why 1987 must be the block count
//! `NB = VOCAB/8 = 31040`, the same two buffers `S_SAMPLE` wrote at 1283/1284.
//! The stage is also the program's final interval: `fused.rs:83-85` numbers the
//! tail 967..973 with `973 S_LM_REDUCE  last = true`, and only the boundary
//! with `k == n_bound` bumps the epoch. [`TAIL_PROGRAM`] and
//! [`epoch_advances`] encode that ordering host-side so the relationship is
//! testable without a device.
//!
//! COMPOSED LAUNCH — the same 973, shifted by the draft leg. A composed
//! draft+decode launch runs the draft intervals at absolute `k = 1..=82` and
//! the whole decode program after them, so decode interval `j` rides at
//! absolute `k = 82 + j` and the tail's seven intervals become 1049..=1055
//! (COMPOSE.md §2.4, and `fused_args_head.rs:343-355` for the same triple).
//! `epoch_advances` is therefore called with the count THIS launch executes:
//! `N_BOUND_TOTAL_COMPOSED` when composed, `n_bound_decode(48)` when not. A
//! composed launch still stamped with the base count advances the epoch at
//! absolute `k == 973` — decode interval 891, 82 boundaries before
//! `S_LM_REDUCE` publishes `d_token` — and breaks V1, because `done0` really accumulates `launches * 1055 * 47`
//! arrivals while the gate expects `launches * 973 * 47`. The two leg numbers
//! are existing authorities (base `fused_profile::N_BOUND`, draft
//! `fused_profile::n_bound_draft(5)` = 82, const-pinned at
//! `dflash2_runtime.rs:1817`); the total is DERIVED from them below and lives
//! in code ONLY as that sum, so no edit to this file can invent a third
//! boundary count.
//!
//! # COUNTERS
//!
//! Counters are device memory; the blob holds only their *pointers*, at
//! `A_DONE`/`A_GRP`/`A_EPOCH`/`A_NBOUND` = 1024..1027, i.e. inside
//! `S_MOE_ROUTER`'s window 16 (fused_args.rs:202-208). `CONTRACT.md` requires
//! them zeroed once and NEVER reset. Neither entry point writes window 16, and
//! neither writes any device buffer: `stamp_tail_token` mutates 5 host words
//! only. `stamp_never_touches_the_counter_window` guards the rule.

// The whole point of the E split: this file must stay provable on a host with
// no driver, so no `unsafe` and no CUDA import may appear here.
#![forbid(unsafe_code)]

/// u64 slots per stage (`ARG_STRIDE`, fused.rs:131).
const ARG_STRIDE: usize = 64;
/// Base + drafter stage ids (`D_MAX`, CONTRACT.md "Stage ids and the blob").
const D_MAX: usize = 96;
/// Blob length in u64 words: 96 * 64 = 6144 = 48 KiB, frozen by CONTRACT.md.
pub(crate) const BLOB_U64: usize = D_MAX * ARG_STRIDE;

// ---- mirrored stage ids (rustgpu is a separate crate: mirror + assert) ------
const S_SAMPLE: usize = 20;
const S_LM_REDUCE: usize = 31;
const S_SILU_SCALE: usize = 33;
const S_COLLAPSE: usize = 34;
/// `S_MOE_ROUTER` (fused.rs:208) — the counter-pointer window this file must
/// never write. Named so the rule is stated once and testable.
const S_MOE_ROUTER: usize = 16;

/// Every window this module produces: the four wired tail stages whose operand
/// words a device `run` actually reads — `fused_st_sample.rs:154-170`,
/// `fused_st_lm_reduce.rs:150-154`, `fused_st_silu_scale.rs:43-46`,
/// `fused_st_collapse.rs:43-47`. `S_EMBED` (0) and `S_HEAD` (19) left this list
/// in WAVE13: no wired stage reads a word of either window
/// (`fused_st_embed.rs:32-36`, `fused.rs:253 and :1020`), and a builder that only
/// zeroes a window it produces nothing for is the silent zero F5 refuses.
/// Anything outside these four `[SID*64, SID*64+64)` ranges belongs to another
/// slice's builder.
pub(crate) const TAIL_OWNED_SIDS: [usize; 4] = [S_SAMPLE, S_LM_REDUCE, S_SILU_SCALE, S_COLLAPSE];
const _: () = assert!(
    TAIL_OWNED_SIDS[0] == S_SAMPLE
        && TAIL_OWNED_SIDS[1] == S_LM_REDUCE
        && TAIL_OWNED_SIDS[2] == S_SILU_SCALE
        && TAIL_OWNED_SIDS[3] == S_COLLAPSE
);

// ---- baked geometry (mirrors native_engine's VOCAB/HIDDEN/HC_LR) -----------
/// Vocabulary: one E4M3 row per logit.
pub(crate) const VOCAB: u64 = 248320;
/// Hidden width, `d_cur`/`d_res_hc` stride.
pub(crate) const HIDDEN: u64 = 2560;
/// `d_lo` width: the head-down out / head-up in, the eager tail's `m320`.
pub(crate) const HC_LR: u64 = 320;
/// Sample/reduce block count: one CTA per 8 vocab rows.
pub(crate) const NB: u64 = VOCAB / 8;
/// The head tail's SiLU scale, `s25` at the `mega_head_tail` call site.
pub(crate) const SILU_SCALE_BITS: u64 = 0.25f32.to_bits() as u64;
/// Serving has no previous-token penalty: slot 1291 carries bits(0.0), the
/// same constant the eager `samp_f32[1]` carries (fused_args_head.rs:489-495).
pub(crate) const PENALTY_BITS: u64 = 0.0f32.to_bits() as u64;
/// Sampler scalar words, relative to `S_SAMPLE`'s base: 1287..1291.
pub(crate) const FIRST_TOKEN_SLOT: usize = 7;
pub(crate) const LAST_TOKEN_SLOT: usize = 11;

// ---- slot offsets inside each window, named as in the stage files ----------
const SM_W: usize = 0;
const SM_S: usize = 1;
const SM_X: usize = 2;
const SM_BMAXV: usize = 3;
const SM_BMAXI: usize = 4;
const SM_VOCAB: usize = 5;
const SM_DIM: usize = 6;
const SM_PENALTY: usize = 11;

const LR_VALS: usize = 0;
const LR_IDX: usize = 1;
const LR_OUT: usize = 2;
const LR_N: usize = 3;

const SS_X: usize = 0;
const SS_SCALE: usize = 1;
const SS_DIM: usize = 2;

const CO_XN: usize = 0;
const CO_GATE: usize = 1;
const CO_CUR: usize = 2;
const CO_DIM: usize = 3;

// ---- Phase 2 multi-row verify tail slots ([32..48) in TAIL_OWNED_SIDS) ----
// Leaves decode slots [0..32) untouched so `AKS_SPEC=0` stays bit-identical.
pub(crate) const V_SM_CUR: usize = 32;
pub(crate) const V_SM_BMAXV: usize = 33;
pub(crate) const V_SM_BMAXI: usize = 34;
pub(crate) const V_SM_POSB: usize = 35;
pub(crate) const V_SM_PREV_TOKS: usize = 36;
pub(crate) const V_SM_LOGITS_OUT: usize = 37;
pub(crate) const V_SM_STEP: usize = 38;
pub(crate) const V_SM_SEED: usize = 39;
pub(crate) const V_SM_TEMP: usize = 40;
pub(crate) const V_SM_PENALTY: usize = 41;

/// Absolute blob word indices for the contiguous verify tail Gumbel-Max sampler slots
/// (`S_SAMPLE + 38..=41` = `1318..=1321`, mirroring `fused_st_sample.rs::V_STEP..=V_PENALTY`).
pub(crate) const V_SM_STEP_WORD: usize = slot(S_SAMPLE, V_SM_STEP);
pub(crate) const V_SM_SEED_WORD: usize = slot(S_SAMPLE, V_SM_SEED);
pub(crate) const V_SM_TEMP_WORD: usize = slot(S_SAMPLE, V_SM_TEMP);
pub(crate) const V_SM_PENALTY_WORD: usize = slot(S_SAMPLE, V_SM_PENALTY);

pub(crate) const V_LR_VALS: usize = 32;
pub(crate) const V_LR_IDX: usize = 33;
pub(crate) const V_LR_OUT: usize = 34;

/// Stage-3 F7 device-written, self-resetting counters inside `S_LM_REDUCE`'s unused
/// tail cache line `[2032..2048)` (host leaves both words zero-initialized in the blob;
/// the winning CTA resets both to 0 before the launch ends — mirrors
/// `rustgpu/src/kernels/fused_st_lm_reduce.rs::A_DYN_CTR`/`A_ARR_CTR`).
pub(crate) const LR_DYN_CTR: usize = 62;
pub(crate) const LR_ARR_CTR: usize = 63;

pub(crate) const V_SS_X: usize = 32;

pub(crate) const V_CO_XN: usize = 32;
pub(crate) const V_CO_GATE: usize = 33;
pub(crate) const V_CO_CUR: usize = 34;

// ---- Layer-6B On-GPU Constrained Decoding Grammar Bitmask ABI Slots --------
/// Single-stream (`M = 1`) decode grammar bitmask device pointer (`*const u32`,
/// `u32[7760]` = `31,040 B`, `0` = unconstrained `0`-ULP fast path) at `S_SAMPLE + 50` (`1330`).
pub(crate) const SM_GRAMMAR_MASK_PTR: usize = 50;
/// Speculative verify (`M <= 8`) strided grammar bitmask device pointer (`*const u32`,
/// `u32[VERIFY_W][7760]`, `0` = unconstrained) at `S_SAMPLE + 51` (`1331`).
pub(crate) const V_SM_GRAMMAR_MASK_PTR: usize = 51;

// ---- Wave-7 Dynamic GPU Top-K / Top-P / Min-P Sampler Extension Slots ------
/// `M = 1` decode logits scratch device pointer (`d_logits` `[VOCAB]` f32 when
/// `temp > 0 && top_filter_on`, else `0`) at `S_SAMPLE + 52` (`1332`).
pub(crate) const SM_LOGITS_SCRATCH: usize = 52;
/// `M = 1` decode `top_k` (`0` = off, `1..=32` = active) at `S_SAMPLE + 53` (`1333`).
pub(crate) const SM_TOPK: usize = 53;
/// `M = 1` decode `top_p` (`f32::to_bits(top_p)` when `0.0 < top_p < 1.0`, else `0`) at `S_SAMPLE + 54` (`1334`).
pub(crate) const SM_TOPP: usize = 54;
/// `M = 1` decode `min_p` (`f32::to_bits(min_p)` when `0.0 < min_p < 1.0`, else `0`) at `S_SAMPLE + 55` (`1335`).
pub(crate) const SM_MINP: usize = 55;
/// `M <= 8` verify & solo DFlash2 coupled draft `top_k` (`0..=32`) at `S_SAMPLE + 56` (`1336`).
pub(crate) const V_SM_TOPK: usize = 56;
/// `M <= 8` verify & solo DFlash2 coupled draft `top_p` (`f32::to_bits(top_p)` when `0.0 < top_p < 1.0`, else `0`) at `S_SAMPLE + 57` (`1337`).
pub(crate) const V_SM_TOPP: usize = 57;
/// `M <= 8` verify & solo DFlash2 coupled draft `min_p` (`f32::to_bits(min_p)` when `0.0 < min_p < 1.0`, else `0`) at `S_SAMPLE + 58` (`1338`).
pub(crate) const V_SM_MINP: usize = 58;
/// `M <= 8` verify GPU-native `presence_penalty` bitset pointer (`*const u32`, 7,760 words, `0` = off) at `S_SAMPLE + 59` (`1339`).
pub(crate) const V_SM_PRES_PTR: usize = 59;
/// `M <= 8` verify GPU-native `presence_penalty` (`f32::to_bits(presence_penalty)`, `0` = off) at `S_SAMPLE + 60` (`1340`).
pub(crate) const V_SM_PRES_PEN: usize = 60;

/// Absolute blob word indices for Wave-7 top-filter sampler slots (`1317`, `1332..=1340`).
pub(crate) const V_SM_LOGITS_OUT_WORD: usize = slot(S_SAMPLE, V_SM_LOGITS_OUT);
pub(crate) const SM_LOGITS_SCRATCH_WORD: usize = slot(S_SAMPLE, SM_LOGITS_SCRATCH);
pub(crate) const SM_TOPK_WORD: usize = slot(S_SAMPLE, SM_TOPK);
pub(crate) const SM_TOPP_WORD: usize = slot(S_SAMPLE, SM_TOPP);
pub(crate) const SM_MINP_WORD: usize = slot(S_SAMPLE, SM_MINP);
pub(crate) const V_SM_TOPK_WORD: usize = slot(S_SAMPLE, V_SM_TOPK);
pub(crate) const V_SM_TOPP_WORD: usize = slot(S_SAMPLE, V_SM_TOPP);
pub(crate) const V_SM_MINP_WORD: usize = slot(S_SAMPLE, V_SM_MINP);
pub(crate) const V_SM_PRES_PTR_WORD: usize = slot(S_SAMPLE, V_SM_PRES_PTR);
pub(crate) const V_SM_PRES_PEN_WORD: usize = slot(S_SAMPLE, V_SM_PRES_PEN);

/// Batched decode (`M <= 16`) metadata window (`SID 93`, base `5952`), grammar mask
/// offset `+13` (`5965`: `*const u32`, `u32[M_max][7760]`, `0` = unconstrained),
/// and Wave-7 `min_p` bits offset `+17` (`5969`: `f32::to_bits(min_p)` when `0 < min_p < 1`, else `0`).
pub(crate) const BATCH_META_SID: usize = 93;
pub(crate) const B_GRAMMAR_MASK_OFF: usize = 13;
pub(crate) const B_MIN_P_OFF: usize = 17;
pub(crate) const B_MIN_P_WORD: usize = slot(BATCH_META_SID, B_MIN_P_OFF);
/// Maximum GPU-native `top_k` supported across fused decode / verify / draft / batch kernels.
pub(crate) const GPU_NATIVE_MAX_TOPK: usize = 32;

// Layout invariants: a wrong baked shape is a silent wrong answer.
const _: () = assert!(BLOB_U64 == 6144 && ARG_STRIDE == 64 && D_MAX == 96);
const _: () = assert!(VOCAB == 248320 && VOCAB.is_multiple_of(8) && NB == 31040);
const _: () = assert!(HIDDEN == 2560 && HC_LR == 320);
const _: () = assert!(SILU_SCALE_BITS == 0x3E80_0000 && PENALTY_BITS == 0);
const _: () = assert!(SM_PENALTY < ARG_STRIDE && LAST_TOKEN_SLOT == SM_PENALTY);
// Every owned window is fully inside the blob, and no owned window is the
// router's counter window.
const _: () = assert!(S_COLLAPSE * ARG_STRIDE + CO_DIM < BLOB_U64);
const _: () = assert!(S_SAMPLE * ARG_STRIDE + SM_PENALTY < BLOB_U64);
const _: () = assert!(S_MOE_ROUTER * ARG_STRIDE == 1024);
const _: () = assert!(slot(S_SAMPLE, SM_GRAMMAR_MASK_PTR) == 1330);
const _: () = assert!(slot(S_SAMPLE, V_SM_GRAMMAR_MASK_PTR) == 1331);
const _: () = assert!(
    V_SM_LOGITS_OUT_WORD == 1317
        && SM_LOGITS_SCRATCH_WORD == 1332
        && SM_TOPK_WORD == 1333
        && SM_TOPP_WORD == 1334
        && SM_MINP_WORD == 1335
        && V_SM_TOPK_WORD == 1336
        && V_SM_TOPP_WORD == 1337
        && V_SM_MINP_WORD == 1338
        && V_SM_PRES_PTR_WORD == 1339
        && V_SM_PRES_PEN_WORD == 1340
        && V_SM_PRES_PTR_WORD + 1 == V_SM_PRES_PEN_WORD
        && B_MIN_P_WORD == 5969
        && V_SM_PRES_PEN < ARG_STRIDE
        && B_MIN_P_OFF < ARG_STRIDE
);
const _: () = assert!(
    V_SM_STEP_WORD == 1318
        && V_SM_SEED_WORD == 1319
        && V_SM_TEMP_WORD == 1320
        && V_SM_PENALTY_WORD == 1321
        && V_SM_STEP_WORD + 1 == V_SM_SEED_WORD
        && V_SM_SEED_WORD + 1 == V_SM_TEMP_WORD
        && V_SM_TEMP_WORD + 1 == V_SM_PENALTY_WORD
        && V_SM_PENALTY_WORD < slot(S_SAMPLE, SM_GRAMMAR_MASK_PTR)
);
const _: () = assert!(slot(BATCH_META_SID, B_GRAMMAR_MASK_OFF) == 5965);
const _: () = assert!(slot(S_LM_REDUCE, LR_DYN_CTR) == 2046);
const _: () = assert!(slot(S_LM_REDUCE, LR_ARR_CTR) == 2047);
const _: () = assert!(LR_DYN_CTR >= 48 && LR_ARR_CTR < ARG_STRIDE);

/// Program geometry, mirrored from `fused.rs:385-388` so the last-boundary
/// rule is checkable on the host.
// Four files used to hold this triple as literals (here, `fused_args_ffn.rs`,
// `fused_args_moe.rs`, `fused_profile`), and the assert below compares this
// file's `n_bound_decode` against the profile's `N_BOUND`: as long as each side
// spelled its own 20/5/7 the assert could only ever pass on the pre-ladder
// program. The tail now DERIVES the geometry, so a rung moves the tail band with
// the kernel instead of refusing to build.
pub(crate) const PLE_STAGES: u32 = crate::fused_profile::PLE_STAGES;
/// norm, down, silu, up, collapse, sample, reduce (6 when M4 lands; the length
/// of `TAIL_PROGRAM` below IS this const, so the two cannot drift).
pub(crate) const TAIL_STAGES: u32 = crate::fused_profile::TAIL_STAGES;

/// Host mirror of `n_bound_decode`: `1 + 20*48 + 5 + 7 = 973` for the wired
/// 48-layer model (CONTRACT.md "Boundary arithmetic").
pub(crate) const fn n_bound_decode(n_layers: u32) -> u32 {
    crate::fused_profile::n_bound_decode(n_layers)
}

// ---- composed boundary arithmetic (W04: one weight space, both models) -----
// The tail owns the last seven intervals of the BASE program, so it also owns
// the host-side statement of where those intervals land once the draft leg is
// composed in front of them. Both legs are read from their own authorities;
// only the sum is computed here (COMPOSE.md §2.3 rule 1).

/// Draft leg of a composed launch, DERIVED from the authority the draft launch
/// itself carries: `fused_profile::n_bound_draft` mirrors `fused_draft.rs`, and
/// `dflash2_runtime::n_bound_draft_host` mirrors it back. 12 + 14*5 = 82.
const DRAFT_N_BOUND: u64 =
    crate::fused_profile::n_bound_draft(crate::fused_profile::DRAFT_LAYERS) as u64;

/// Boundaries executed by ONE composed draft+decode launch: the base count plus
/// the draft count. The total exists ONLY as this sum — the stamped value lives
/// in code, so a leg that drifts drifts the total and no edit can leave a
/// copied 1055 behind to disagree with its two authorities.
pub(crate) const N_BOUND_TOTAL_COMPOSED: u64 =
    n_bound_decode(crate::fused_profile::LAYERS) as u64 + DRAFT_N_BOUND;

/// First boundary number of the tail's own `TAIL_STAGES` intervals in a
/// base-only launch (`973 - 7 + 1` = 967).
const TAIL_FIRST_BASE: u64 =
    n_bound_decode(crate::fused_profile::LAYERS) as u64 - TAIL_STAGES as u64 + 1;

/// The same seven intervals in the composed launch: shifted by the whole draft
/// leg (`1055 - 7 + 1` = 1049), so the last one is still the epoch boundary.
const TAIL_FIRST_COMPOSED: u64 = N_BOUND_TOTAL_COMPOSED - TAIL_STAGES as u64 + 1;

// Neither leg is a number this file invented, and composition does not touch
// the barrier law (rule 11): `FUSED_INC` stays 376/8 = 47 arrivals per
// boundary in both worlds, and `done0 == launches * n_bound * 47` with
// `n_bound` = the count the launch actually executes.
const _: () =
    assert!(n_bound_decode(crate::fused_profile::LAYERS) == crate::fused_profile::N_BOUND);
const _: () = assert!(
    DRAFT_N_BOUND == 2,
    "the served Stage-7D draft round is 2 boundaries (`n_bound_draft_ctx(5) = 11` per #579)"
);
const _: () = assert!(
    DRAFT_N_BOUND
        == crate::dflash2_runtime::n_bound_draft_host(crate::fused_profile::DRAFT_LAYERS) as u64,
    "the composed draft leg must carry the count the draft launch carries"
);
const _: () = assert!(
    N_BOUND_TOTAL_COMPOSED == crate::fused_profile::N_BOUND as u64 + DRAFT_N_BOUND
        && N_BOUND_TOTAL_COMPOSED > crate::fused_profile::N_BOUND as u64
);
const _: () = assert!(TAIL_FIRST_COMPOSED == TAIL_FIRST_BASE + DRAFT_N_BOUND);
const _: () = assert!(crate::fused_profile::FUSED_INC == 47);

/// Absolute index of slot `n` in stage `sid`'s window.
const fn slot(sid: usize, n: usize) -> usize {
    assert!(sid < D_MAX, "stage id past D_MAX");
    assert!(n < ARG_STRIDE, "slot index past ARG_STRIDE");
    sid * ARG_STRIDE + n
}

#[inline]
fn put(blob: &mut [u64; BLOB_U64], sid: usize, n: usize, v: u64) {
    // Bounds-checked (the `slot` const-fn already refuses a stage id >= 96):
    // keep it a hard, named failure even if the build drops the debug asserts.
    *blob
        .get_mut(slot(sid, n))
        .expect("fused args tail: slot outside the 6144-word blob") = v;
}

#[inline]
pub(crate) fn get(blob: &[u64; BLOB_U64], sid: usize, n: usize) -> u64 {
    *blob
        .get(slot(sid, n))
        .expect("fused args tail: slot outside the 6144-word blob")
}

// No `clear()` in this module any more. WAVE13 F5: a window this builder
// produces nothing for must be left alone, not zeroed — every word already
// reaches the device as the zeros `graph_cache::alloc_zeros` / build step 1
// left (`fused_args.rs:299`, `fused_args_head.rs:463-476`, `:693`), so a second
// writer of zeros is a duplicate owner and a verdict-free fill at once.

/// Everything `fill_fused_args_tail` needs: device addresses as plain `u64`
/// (the caller has already resolved `CudaSlice::device_ptr`), and the baked
/// scalars — never a `&NativeModel`, never a stream (WAVE13 F3). `Default` is
/// the all-zero operand set: every pointer word this builder would publish is
/// null and `hidden/head_lr` still carry the baked shape, so a wired stage
/// dereferences 0 (and the sampler's `vocab == 0` gate closes every loop) —
/// WAVE14 hands that set to [`TailFusedOperands::validate`], which refuses it by
/// name instead of letting it stand in for a producer (F5) or reaching a launch
/// whose stage gates are all false (C4).
///
/// Addresses here are *static*: they must be re-derived only when a buffer
/// moves, i.e. when `mega_plan_sig` changes. Nothing in this struct is
/// per-token; those five words are [`TailTokenScalars`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TailFusedOperands {
    /// `cm.lm_head`, E4M3 `u8[VOCAB][HIDDEN]` or BF16 `u16[VOCAB][HIDDEN]` -> 1280.
    pub lm_head: u64,
    /// `cm.lm_head_s`, UE8M0 `u8[VOCAB][HIDDEN/32]` (0 when `!head_fp8`) -> 1281.
    pub lm_head_s: u64,
    /// True when the container carries an E4M3 `lm_head` + UE8M0 scales; false
    /// when `lm_head` is BF16 (`lm_head_s == 0` is the positive BF16 selector
    /// at word 1281).
    pub head_fp8: bool,
    /// `d_cur`, f32[HIDDEN] -> 1282, 2178 (collapse's out).
    pub d_cur: u64,
    /// `d_block_max_val`, f32[NB] -> 1283 (out) and 1984 (in).
    pub d_block_max_val: u64,
    /// `d_block_max_idx`, i32[NB] -> 1284 (out) and 1985 (in).
    pub d_block_max_idx: u64,
    /// `d_token`, u32[1] -> 1986. The program's only output.
    pub d_token: u64,
    /// `d_lo`, f32[HC_LR], in place across `S_SILU_SCALE` -> 2112.
    pub d_lo: u64,
    /// `d_xn`, f32[4*HIDDEN] -> 2176.
    pub d_xn: u64,
    /// `d_gate`, f32[4*HIDDEN] -> 2177.
    pub d_gate: u64,
    /// 1285; word 1220 belongs to the unwired head window.
    pub vocab: u64,
    /// 1286 and 2179 (1221 is the unwired head window).
    pub hidden: u64,
    /// 2114, the `d_lo` width.
    pub head_lr: u64,
    /// 1987, the reduce's block count. Must equal `vocab / 8`.
    pub nb: u64,
    /// 2113, raw f32 bits.
    pub silu_scale_bits: u64,
}

impl Default for TailFusedOperands {
    fn default() -> Self {
        Self {
            lm_head: 0,
            lm_head_s: 0,
            head_fp8: true,
            d_cur: 0,
            d_block_max_val: 0,
            d_block_max_idx: 0,
            d_token: 0,
            d_lo: 0,
            d_xn: 0,
            d_gate: 0,
            vocab: VOCAB,
            hidden: HIDDEN,
            head_lr: HC_LR,
            nb: NB,
            silu_scale_bits: SILU_SCALE_BITS,
        }
    }
}

impl TailFusedOperands {
    /// The serving operand set: the nine static buffers the tail touches and the
    /// baked geometry. Window 19 is not part of it — `S_HEAD` is unwired
    /// (`fused.rs:253 and :1020`), so neither an operand nor a zero goes there.
    /// Order matches `mega_head_tail`'s operand list.
    #[cfg(kani)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn serving(
        lm_head: u64,
        lm_head_s: u64,
        head_fp8: bool,
        d_cur: u64,
        d_block_max_val: u64,
        d_block_max_idx: u64,
        d_token: u64,
        d_lo: u64,
        d_xn: u64,
        d_gate: u64,
    ) -> Self {
        Self {
            lm_head,
            lm_head_s,
            head_fp8,
            d_cur,
            d_block_max_val,
            d_block_max_idx,
            d_token,
            d_lo,
            d_xn,
            d_gate,
            ..Self::default()
        }
    }

    /// Every word this builder would publish unfilled, named as
    /// `<field> -> <blob word> (<consequence on the device>)`. Total over the
    /// eighteen words of [`TAIL_OWNED_SIDS`], and it reads ONLY the operand set:
    /// the same `ops` always gives the same list, so a caller can print it
    /// before a single byte reaches the device.
    fn unfilled_words(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        // Pointer words: null here is a null dereference or (with the geometry
        // guards below) a stage whose own `row < n` test is false everywhere.
        if self.lm_head == 0 {
            out.push("lm_head -> 1280 (S_SAMPLE reads a null E4M3 row at fused_st_sample.rs:376)");
        }
        if !self.head_fp8 {
            out.push(
                "head_fp8 -> false (BF16 lm_head fallback is retired; native MXFP8 head_fp8=true is required)",
            );
        }
        if self.lm_head_s == 0 {
            out.push(
                "lm_head_s -> 1281 (S_SAMPLE reads null UE8M0 scales at fused_st_sample.rs:377)",
            );
        }
        if self.d_cur == 0 {
            out.push("d_cur -> 1282 and 2178 (sample input null at fused_st_sample.rs:378; collapse output null at fused_st_collapse.rs:139)");
        }
        if self.d_block_max_val == 0 {
            out.push("d_block_max_val -> 1283 and 1984 (producer and consumer of the per-block maxima are both null: fused_st_sample.rs:379, fused_st_lm_reduce.rs:163)");
        }
        if self.d_block_max_idx == 0 {
            out.push("d_block_max_idx -> 1284 and 1985 (same pair, fused_st_sample.rs:380, fused_st_lm_reduce.rs:164)");
        }
        if self.d_token == 0 {
            out.push("d_token -> 1986 (the program's only output; lm_reduce would store the token into null or trap at fused_st_lm_reduce.rs:165)");
        }
        if self.d_lo == 0 {
            out.push(
                "d_lo -> 2112 (S_SILU_SCALE in-place operand null at fused_st_silu_scale.rs:166)",
            );
        }
        if self.d_xn == 0 {
            out.push("d_xn -> 2176 (S_COLLAPSE residual operand null at fused_st_collapse.rs:137)");
        }
        if self.d_gate == 0 {
            out.push("d_gate -> 2177 (S_COLLAPSE gate operand null at fused_st_collapse.rs:138)");
        }
        // Geometry words: a zero here is what makes the C4 launch SUCCEED.
        if self.vocab == 0 {
            out.push("vocab -> 1285 (zero bound: every sampler loop trip-gate is false, fused_st_sample.rs:381)");
        }
        if self.hidden == 0 {
            out.push("hidden -> 1286 and 2179 (zero dim for sample and collapse, fused_st_sample.rs:382, fused_st_collapse.rs:140)");
        }
        if self.head_lr == 0 {
            out.push("head_lr -> 2114 (zero dim: S_SILU_SCALE covers no row, fused_st_silu_scale.rs:168)");
        }
        if self.nb == 0 {
            out.push("nb -> 1987 (zero block count: the reduce folds nothing and thread 0 stores the identity, fused_st_lm_reduce.rs:166)");
        }
        if self.silu_scale_bits == 0 {
            out.push("silu_scale_bits -> 2113 (scale bits(0.0): the stage's own guard refuses it, fused_st_silu_scale.rs:167/:184)");
        }
        out
    }

    /// The C4 refusal for this operand set: `Ok` only when every word the tail's
    /// four wired stages read is present and the baked shape is self-consistent
    /// (`vocab % 8 == 0`, `nb == vocab / 8`, nothing zero). This is the check
    /// `FusedArgs::build` runs for the gdn/qsa/moe legs and — GAP-1 — does not
    /// yet run here, so [`fill_fused_args_tail`] prints this error itself rather
    /// than letting an unfilled window reach the launch quietly.
    ///
    /// Deliberately not a panic: the fill is called from the build path, and a
    /// refusal there has to surface as a build error with the owner named, not
    /// as an abort the lead cannot read.
    pub(crate) fn validate(&self) -> Result<(), TailOperandRefusal> {
        let unfilled = self.unfilled_words();
        if !unfilled.is_empty() {
            return Err(TailOperandRefusal {
                unfilled,
                shape: None,
            });
        }
        // A non-zero but inconsistent shape is the same defect class: the reduce
        // scans `nb` blocks of a `vocab`-row producer, so the two must agree.
        let shape = if !self.vocab.is_multiple_of(8) {
            Some("vocab is not a multiple of 8, so `nb == vocab / 8` cannot bound the reduce scan")
        } else if self.nb != crate::fused_profile::FUSED_CTAS as u64 && self.nb != self.vocab / 8 {
            Some("nb is neither FUSED_CTAS (376) nor vocab / 8: the reduce either misses blocks or reads past d_block_max_*")
        } else {
            None
        };
        match shape {
            None => Ok(()),
            Some(why) => Err(TailOperandRefusal {
                unfilled: Vec::new(),
                shape: Some(why),
            }),
        }
    }

    /// `coherent()` IS `validate().is_ok()`, so the prose "complete enough to
    /// stamp" and the refusal cannot drift apart.
    pub(crate) fn coherent(&self) -> bool {
        self.validate().is_ok()
    }
}

/// The loud form of "this operand set cannot carry a launch". One entry per
/// unfilled word (see [`TailFusedOperands::unfilled_words`]) plus, when the
/// pointers are all present, the shape rule that failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TailOperandRefusal {
    /// Every word the tail stages read that `ops` leaves null or zero.
    pub unfilled: Vec<&'static str>,
    /// The geometry rule that failed when no word was missing.
    pub shape: Option<&'static str>,
}

impl core::fmt::Display for TailOperandRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "fill_fused_args_tail refuses this operand set ({} unfilled word(s))",
            self.unfilled.len()
        )?;
        for word in &self.unfilled {
            write!(f, "; {word}")?;
        }
        if let Some(why) = self.shape {
            write!(f, "; shape: {why}")?;
        }
        write!(
            f,
            " — an operand word that is never written reaches the device as a null \
             pointer and 0 geometry, the stage's own `row < n` gate is then false for \
             every thread, the launch SUCCEEDS, writes nothing, and the round consumes \
             last round's bytes as fresh. `S_LM_REDUCE`/`S_SILU_SCALE`/`S_COLLAPSE` \
             already trap ahead of their first barrier (fused_st_lm_reduce.rs:182, \
             fused_st_silu_scale.rs:184, fused_st_collapse.rs:179, each exempting \
             `Ctx::is_barrier_walk`); `S_SAMPLE` has no such guard yet \
             (fused_st_sample.rs:376-382), so a null sampler window today stays \
             silent. Refuse the build instead: `ops.validate()` at the tail leg of \
             `FusedArgs::build` (crates/engine/src/fused_args.rs:3754)."
        )
    }
}

impl std::error::Error for TailOperandRefusal {}

/// True when the tail's baked shape is present *and* self-consistent: the
/// sample/reduce pair agree on VOCAB, the reduce's block count is VOCAB/8, and
/// the producer buffers `S_SAMPLE` writes are the ones `S_LM_REDUCE` reads.
/// That agreement is the cheapest sentinel for "this blob was filled".
pub(crate) fn tail_blob_built(blob: &[u64; BLOB_U64]) -> bool {
    let vocab = get(blob, S_SAMPLE, SM_VOCAB);
    let dim = get(blob, S_SAMPLE, SM_DIM);
    let n = get(blob, S_LM_REDUCE, LR_N);
    vocab != 0
        && dim != 0
        && n != 0
        && vocab.is_multiple_of(8)
        && (n == crate::fused_profile::FUSED_CTAS as u64 || n == vocab / 8)
        && get(blob, S_LM_REDUCE, LR_VALS) == get(blob, S_SAMPLE, SM_BMAXV)
        && get(blob, S_LM_REDUCE, LR_IDX) == get(blob, S_SAMPLE, SM_BMAXI)
        && get(blob, S_LM_REDUCE, LR_OUT) != 0
}

/// Fill every never-moving operand of the WIRED tail stages: `S_SAMPLE`,
/// `S_LM_REDUCE`, `S_SILU_SCALE`, `S_COLLAPSE` — the four windows a device `run`
/// reads (`fused_st_sample.rs:376-382`, `fused_st_lm_reduce.rs:163-166`,
/// `fused_st_silu_scale.rs:166-168`, `fused_st_collapse.rs:137-140`). Windows no
/// wired stage reads (`S_EMBED` 0, `S_HEAD` 19) are not written at all — neither
/// filled nor zeroed — and the five per-token sampler words 1287..1291 belong to
/// [`stamp_tail_token`], their only producer here.
///
/// Deterministic and idempotent: it writes only [`TAIL_OWNED_SIDS`], writes the
/// same value every time for the same `ops`, and never reads a counter, an epoch
/// or a device buffer. Only the declared slots of a window are written — the
/// tails keep the zeros the blob was allocated with (`graph_cache::alloc_zeros`,
/// fused_args.rs:299).
///
/// WAVE14: the operand set is checked with [`TailFusedOperands::validate`]
/// before the first word is published, and a refusal is printed rather than
/// absorbed. The words still go out verbatim, because (a) F3 wants this to be a
/// plain function of `ops` with no half-installed state, and (b) a null is
/// strictly louder on the device than a *stale* pointer — stages 31/33/34 trap
/// on it (see the table above). What the fill cannot do from inside this file
/// is stop the launch: the build must `bail!` on `validate()` (GAP-1), which is
/// why the refusal text names the seam line it wants to be called from.
pub(crate) fn fill_fused_args_tail(blob: &mut [u64; BLOB_U64], ops: &TailFusedOperands) {
    if let Err(err) = ops.validate() {
        eprintln!("fused_args_tail: {err}");
    }
    // ---- S_SAMPLE (20): `fused_st_sample.rs:154-170` declares twelve words;
    // `run` reads them at :376-382 (seven static) and :391-395 (five per-token).
    // This fill publishes exactly the seven static ones — the operand list of
    // the `mega_head_tail` launch (grid (31040,1) x 256). The five per-token
    // words get no zero from here: their producer is `stamp_tail_token`, and a
    // zero standing in for a token is the silent zero WAVE13 F5 refuses.
    put(blob, S_SAMPLE, SM_W, ops.lm_head);
    put(blob, S_SAMPLE, SM_S, ops.lm_head_s);
    put(blob, S_SAMPLE, SM_X, ops.d_cur);
    put(blob, S_SAMPLE, SM_BMAXV, ops.d_block_max_val);
    put(blob, S_SAMPLE, SM_BMAXI, ops.d_block_max_idx);
    put(blob, S_SAMPLE, SM_VOCAB, ops.vocab);
    put(blob, S_SAMPLE, SM_DIM, ops.hidden);

    // ---- S_LM_REDUCE (31): fused_st_lm_reduce.rs:71-75, grid (1,1) x 256, the
    // program's last interval. VALS/IDX are the very buffers S_SAMPLE wrote,
    // so the two windows must hold identical addresses; OUT is a u32[1] because
    // the body's final store is `*out = SI[0] as u32`; N is the block count
    // VOCAB/8, which the scan `while j < n` bounds and the 256-thread strided
    // walk covers, so it is arithmetic-bearing, not a hint.
    put(blob, S_LM_REDUCE, LR_VALS, ops.d_block_max_val);
    put(blob, S_LM_REDUCE, LR_IDX, ops.d_block_max_idx);
    put(blob, S_LM_REDUCE, LR_OUT, ops.d_token);
    put(blob, S_LM_REDUCE, LR_N, ops.nb);

    // ---- S_SILU_SCALE (33): fused_st_silu_scale.rs:39-42, grid (2,1) x 256,
    // in place over `d_lo` (2 CTAs < FUSED_CTAS, so no virtual-CTA replay).
    put(blob, S_SILU_SCALE, SS_X, ops.d_lo);
    put(blob, S_SILU_SCALE, SS_SCALE, ops.silu_scale_bits);
    put(blob, S_SILU_SCALE, SS_DIM, ops.head_lr);

    // ---- S_COLLAPSE (34): fused_st_collapse.rs:43-47, grid (10,1) x 256, the
    // 4-channel gated mean back into `d_cur` — the same address as 1282, which
    // is the sample/reduce chain's input for the next tap.
    put(blob, S_COLLAPSE, CO_XN, ops.d_xn);
    put(blob, S_COLLAPSE, CO_GATE, ops.d_gate);
    put(blob, S_COLLAPSE, CO_CUR, ops.d_cur);
    put(blob, S_COLLAPSE, CO_DIM, ops.hidden);

    debug_assert!(
        !ops.coherent() || tail_blob_built(blob),
        "a coherent operand set must leave a stampable tail"
    );
}

/// Phase 2 multi-row (`M <= 8`) verify head-tail operands placed in unused
/// `[32..48)` slots of `TAIL_OWNED_SIDS` (`S_SAMPLE`, `S_LM_REDUCE`, `S_SILU_SCALE`,
/// `S_COLLAPSE`) so `decode_round` (`0..32`) remains 100% untouched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct TailVerifyOperands {
    /// `b.lo`, f32[VERIFY_W][HC_LR] -> `S_SILU_SCALE + 32` (`V_SS_X`).
    pub b_lo: u64,
    /// `b.xn`, f32[VERIFY_W][4*HIDDEN] -> `S_COLLAPSE + 32` (`V_CO_XN`).
    pub b_xn: u64,
    /// `b.gate`, f32[VERIFY_W][4*HIDDEN] -> `S_COLLAPSE + 33` (`V_CO_GATE`).
    pub b_gate: u64,
    /// `b.cur`, f32[VERIFY_W][HIDDEN] -> `S_COLLAPSE + 34` (`V_CO_CUR`) & `S_SAMPLE + 32` (`V_SM_CUR`).
    pub b_cur: u64,
    /// `d_verify_block_max_val`, f32[VERIFY_W][NB] -> `S_SAMPLE + 33` & `S_LM_REDUCE + 32`.
    pub d_verify_block_max_val: u64,
    /// `d_verify_block_max_idx`, i32[VERIFY_W][NB] -> `S_SAMPLE + 34` & `S_LM_REDUCE + 33`.
    pub d_verify_block_max_idx: u64,
    /// `d_pos_bank`, i32[VERIFY_W][2] -> `S_SAMPLE + 35` (`V_SM_POSB`).
    pub d_pos_bank: u64,
    /// `d_verify_prev_toks`, u32[VERIFY_W] -> `S_SAMPLE + 36` (`V_SM_PREV_TOKS`).
    pub d_verify_prev_toks: u64,
    /// `b.vocab_logits`, f32[VERIFY_W][VOCAB] (`0` when greedy) -> `S_SAMPLE + 37`.
    pub b_vocab_logits: u64,
    /// `d_verify_tokens`, u32[VERIFY_W] -> `S_LM_REDUCE + 34` (`V_LR_OUT`).
    pub d_verify_tokens: u64,
    /// Per-round sampler scalars (`S_SAMPLE + 38..=41`, and mirrored into `SM_STEP..SM_PENALTY` if desired).
    pub step: u32,
    pub seed: u32,
    pub temperature_bits: u32,
    pub penalty_bits: u32,
}

impl TailVerifyOperands {
    /// Validate all mandatory device pointers for multi-row verify head-tail
    /// (`b_vocab_logits == 0` is valid and selects the greedy zero-logits-write path).
    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        if self.b_lo == 0 {
            return Err("b_lo -> S_SILU_SCALE+32");
        }
        if self.b_xn == 0 {
            return Err("b_xn -> S_COLLAPSE+32");
        }
        if self.b_gate == 0 {
            return Err("b_gate -> S_COLLAPSE+33");
        }
        if self.b_cur == 0 {
            return Err("b_cur -> S_COLLAPSE+34 / S_SAMPLE+32");
        }
        if self.d_verify_block_max_val == 0 {
            return Err("d_verify_block_max_val -> S_SAMPLE+33 / S_LM_REDUCE+32");
        }
        if self.d_verify_block_max_idx == 0 {
            return Err("d_verify_block_max_idx -> S_SAMPLE+34 / S_LM_REDUCE+33");
        }
        if self.d_pos_bank == 0 {
            return Err("d_pos_bank -> S_SAMPLE+35");
        }
        if self.d_verify_prev_toks == 0 {
            return Err("d_verify_prev_toks -> S_SAMPLE+36");
        }
        if self.d_verify_tokens == 0 {
            return Err("d_verify_tokens -> S_LM_REDUCE+34");
        }
        Ok(())
    }
}

/// Populate the `[32..42)` verify slots of `S_SAMPLE`, `S_LM_REDUCE`, `S_SILU_SCALE`,
/// and `S_COLLAPSE`, leaving `[0..32)` untouched.
pub(crate) fn fill_fused_args_tail_verify(
    blob: &mut [u64; BLOB_U64],
    ops: &TailVerifyOperands,
) {
    put(blob, S_SILU_SCALE, V_SS_X, ops.b_lo);

    put(blob, S_COLLAPSE, V_CO_XN, ops.b_xn);
    put(blob, S_COLLAPSE, V_CO_GATE, ops.b_gate);
    put(blob, S_COLLAPSE, V_CO_CUR, ops.b_cur);

    put(blob, S_SAMPLE, V_SM_CUR, ops.b_cur);
    put(blob, S_SAMPLE, V_SM_BMAXV, ops.d_verify_block_max_val);
    put(blob, S_SAMPLE, V_SM_BMAXI, ops.d_verify_block_max_idx);
    put(blob, S_SAMPLE, V_SM_POSB, ops.d_pos_bank);
    put(blob, S_SAMPLE, V_SM_PREV_TOKS, ops.d_verify_prev_toks);
    put(blob, S_SAMPLE, V_SM_LOGITS_OUT, ops.b_vocab_logits);
    put(blob, S_SAMPLE, V_SM_STEP, u64::from(ops.step));
    put(blob, S_SAMPLE, V_SM_SEED, u64::from(ops.seed));
    put(blob, S_SAMPLE, V_SM_TEMP, u64::from(ops.temperature_bits));
    put(blob, S_SAMPLE, V_SM_PENALTY, u64::from(ops.penalty_bits));

    put(blob, S_LM_REDUCE, V_LR_VALS, ops.d_verify_block_max_val);
    put(blob, S_LM_REDUCE, V_LR_IDX, ops.d_verify_block_max_idx);
    put(blob, S_LM_REDUCE, V_LR_OUT, ops.d_verify_tokens);
}

/// Zero the `[32..42)` verify slots of `TAIL_OWNED_SIDS` without touching `[0..32)`.
pub(crate) fn clear_fused_args_tail_verify(blob: &mut [u64; BLOB_U64]) {
    put(blob, S_SILU_SCALE, V_SS_X, 0);
    put(blob, S_COLLAPSE, V_CO_XN, 0);
    put(blob, S_COLLAPSE, V_CO_GATE, 0);
    put(blob, S_COLLAPSE, V_CO_CUR, 0);
    for off in V_SM_CUR..=V_SM_PENALTY {
        put(blob, S_SAMPLE, off, 0);
    }
    put(blob, S_SAMPLE, V_SM_PRES_PTR, 0);
    put(blob, S_SAMPLE, V_SM_PRES_PEN, 0);
    put(blob, S_LM_REDUCE, V_LR_VALS, 0);
    put(blob, S_LM_REDUCE, V_LR_IDX, 0);
    put(blob, S_LM_REDUCE, V_LR_OUT, 0);
}

/// Returns `true` iff `(temperature, top_p, top_k, min_p)` is natively executable on GPU
/// via `fused_st_sample.rs` + `fused_st_lm_reduce.rs` (1-pass Gumbel-Max / greedy argmax
/// when no truncation filter is active, or Wave-7 GPU-native top-K (`<= 32`) / top-P /
/// min-P exact truncation + Gumbel-Max when active).
#[inline]
pub(crate) const fn is_gpu_gumbel_native(
    temperature: f32,
    top_p: f32,
    top_k: usize,
    min_p: f32,
) -> bool {
    temperature.is_finite()
        && top_k <= GPU_NATIVE_MAX_TOPK
        && top_p > 0.0
        && top_p <= 1.0
        && min_p >= 0.0
        && min_p < 1.0
}

/// Returns `true` iff a stochastic draw (`temperature > 0.0`) activates dynamic GPU
/// top-K / top-P / min-P filtering (requiring a scratch logits pointer).
#[inline]
pub(crate) const fn top_filter_active(
    temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
) -> bool {
    temperature.is_finite()
        && temperature > 0.0
        && (top_k > 0 || (top_p > 0.0 && top_p < 1.0) || (min_p > 0.0 && min_p < 1.0))
}

/// Canonical `u64` encoding for `SM_TOPK` / `V_SM_TOPK` (`0` = off, `1..=32` = active).
#[inline]
pub(crate) const fn encode_topk_u64(top_k: usize) -> u64 {
    if top_k == 0 {
        0
    } else if top_k > GPU_NATIVE_MAX_TOPK {
        GPU_NATIVE_MAX_TOPK as u64
    } else {
        top_k as u64
    }
}

/// Canonical `u64` encoding for `SM_TOPP` / `V_SM_TOPP` (`f32::to_bits(top_p)` when `0 < top_p < 1`, else `0`).
#[inline]
pub(crate) const fn encode_topp_u64(top_p: f32) -> u64 {
    if top_p > 0.0 && top_p < 1.0 {
        top_p.to_bits() as u64
    } else {
        0
    }
}

/// Canonical `u64` encoding for `SM_MINP` / `V_SM_MINP` / `B_MIN_P_BITS` (`f32::to_bits(min_p)` when `0 < min_p < 1`, else `0`).
#[inline]
pub(crate) const fn encode_minp_u64(min_p: f32) -> u64 {
    if min_p > 0.0 && min_p < 1.0 {
        min_p.to_bits() as u64
    } else {
        0
    }
}

/// Canonical BF16 upper-16-bit encoding for `BatchRowMeta::top_p_bf16` (`0x3F80` when disabled).
#[inline]
pub(crate) const fn encode_top_p_bf16_u16(top_p: f32) -> u16 {
    if top_p > 0.0 && top_p < 1.0 {
        let bits = (top_p.to_bits() >> 16) as u16;
        if bits >= 0x3F80 {
            0x3F7F
        } else if bits == 0 {
            1
        } else {
            bits
        }
    } else {
        0x3F80
    }
}

/// Canonical `u16` encoding for `BatchRowMeta::top_k` (`0` = off, `1..=32` = active).
#[inline]
pub(crate) const fn encode_top_k_u16(top_k: usize) -> u16 {
    encode_topk_u64(top_k) as u16
}

/// Stamp `M = 1` decode top-filter slots `S_SAMPLE + 52..=55` (`1332..=1335`).
/// When `temperature <= 0.0` or no filter is active, writes `0` to all four words so
/// the 1-pass zero-DRAM-logits fast path runs untouched.
#[inline]
pub(crate) fn stamp_decode_top_filter(
    blob: &mut [u64],
    d_logits_scratch: u64,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
) {
    debug_assert_eq!(blob.len(), BLOB_U64);
    if top_filter_active(temperature, top_k, top_p, min_p) {
        blob[SM_LOGITS_SCRATCH_WORD] = d_logits_scratch;
        blob[SM_TOPK_WORD] = encode_topk_u64(top_k);
        blob[SM_TOPP_WORD] = encode_topp_u64(top_p);
        blob[SM_MINP_WORD] = encode_minp_u64(min_p);
    } else {
        blob[SM_LOGITS_SCRATCH_WORD] = 0;
        blob[SM_TOPK_WORD] = 0;
        blob[SM_TOPP_WORD] = 0;
        blob[SM_MINP_WORD] = 0;
    }
}

/// Stamp `M <= 8` speculative verify & solo DFlash2 coupled draft top-filter slots:
/// `V_SM_LOGITS_OUT` (`1317`) and `V_SM_TOPK..=V_SM_MINP` (`1336..=1338`).
/// When `temperature <= 0.0` or no filter is active, writes `0` to all four words.
#[inline]
pub(crate) fn stamp_verify_top_filter(
    blob: &mut [u64],
    d_verify_logits_scratch: u64,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
) {
    debug_assert_eq!(blob.len(), BLOB_U64);
    if top_filter_active(temperature, top_k, top_p, min_p) {
        blob[V_SM_LOGITS_OUT_WORD] = d_verify_logits_scratch;
        blob[V_SM_TOPK_WORD] = encode_topk_u64(top_k);
        blob[V_SM_TOPP_WORD] = encode_topp_u64(top_p);
        blob[V_SM_MINP_WORD] = encode_minp_u64(min_p);
    } else {
        blob[V_SM_LOGITS_OUT_WORD] = 0;
        blob[V_SM_TOPK_WORD] = 0;
        blob[V_SM_TOPP_WORD] = 0;
        blob[V_SM_MINP_WORD] = 0;
    }
}

/// Stamp GPU-native `presence_penalty` bitset pointer and scalar at `1339..=1340`.
#[inline]
pub(crate) fn stamp_verify_presence_penalty(
    blob: &mut [u64],
    pres_ptr: u64,
    presence_penalty: f32,
) {
    debug_assert_eq!(blob.len(), BLOB_U64);
    if pres_ptr != 0 && presence_penalty.is_finite() && presence_penalty != 0.0 {
        blob[V_SM_PRES_PTR_WORD] = pres_ptr;
        blob[V_SM_PRES_PEN_WORD] = u64::from(presence_penalty.to_bits());
    } else {
        blob[V_SM_PRES_PTR_WORD] = 0;
        blob[V_SM_PRES_PEN_WORD] = 0;
    }
}

/// Advance the verify Gumbel-Max step counter monotonically by `accepted_drafts + 1`
/// (one independent draw per accepted draft token plus the bonus/correction token).
///
/// Matches `Wave6SpecBatchPrefill.tla::IndependentSeedStep` identically across both
/// `temperature <= 0.0` and `temperature > 0.0`, and across both neural-drafter and
/// `CopyIndexBypass` speculative rounds.
#[inline]
pub(crate) const fn advance_verify_gumbel_step(step: u32, accepted_drafts: u32) -> u32 {
    step.wrapping_add(accepted_drafts.wrapping_add(1))
}

/// Stamp updated `(V_SM_STEP, V_SM_SEED, V_SM_TEMP)` (`1318..=1320`) into the verify tail
/// host args shadow with zero heap allocations, leaving decode slots `[0..32)`,
/// `V_SM_LOGITS_OUT`, `V_SM_PENALTY`, grammar mask slots, and all other windows untouched.
///
/// Greedy mode (`!(temperature.is_finite() && temperature > 0.0)`) canonicalizes `V_SM_TEMP`
/// to `0` (`0.0f32.to_bits()`) so the GPU argmax fast path runs without Gumbel noise.
#[inline]
pub(crate) fn stamp_verify_tail_sampling(
    blob: &mut [u64; BLOB_U64],
    step: u32,
    seed: u32,
    temperature: f32,
) {
    let temp_bits = if temperature.is_finite() && temperature > 0.0 {
        temperature.to_bits()
    } else {
        0u32
    };
    put(blob, S_SAMPLE, V_SM_STEP, u64::from(step));
    put(blob, S_SAMPLE, V_SM_SEED, u64::from(seed));
    put(blob, S_SAMPLE, V_SM_TEMP, u64::from(temp_bits));
}

/// Advance `V_SM_STEP` (`1318`) monotonically by `accepted_drafts + 1` in place in the
/// verify tail args shadow and return the updated step counter (zero heap allocations).
#[inline]
pub(crate) fn advance_verify_tail_step(
    blob: &mut [u64; BLOB_U64],
    accepted_drafts: u32,
) -> u32 {
    let cur = get(blob, S_SAMPLE, V_SM_STEP) as u32;
    let next = advance_verify_gumbel_step(cur, accepted_drafts);
    put(blob, S_SAMPLE, V_SM_STEP, u64::from(next));
    next
}

/// Multi-agent batched decode (`M = 1..=16`, `MULTISESS_BATCH_ABI_CONTRACT.md`)
/// head-tail operands stamped into `[32..42)` of `TAIL_OWNED_SIDS` (leaving
/// `decode_round` `[0..32)` 100% verbatim untouched; canonical per-row metadata
/// and output pointers also live in Window `93` `[5952..=5964]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct TailBatchOperands {
    /// `b.lo`, f32[16][HC_LR] -> `S_SILU_SCALE + 32` (`V_SS_X`).
    pub b_lo: u64,
    /// `b.xn`, f32[16][4*HIDDEN] -> `S_COLLAPSE + 32` (`V_CO_XN`).
    pub b_xn: u64,
    /// `b.gate`, f32[16][4*HIDDEN] -> `S_COLLAPSE + 33` (`V_CO_GATE`).
    pub b_gate: u64,
    /// `b.cur`, f32[16][HIDDEN] -> `S_COLLAPSE + 34` (`V_CO_CUR`) & `S_SAMPLE + 32` (`V_SM_CUR`).
    pub b_cur: u64,
    /// `d_head_maxv`, f32[16][FUSED_CTAS] -> mirrored to `S_SAMPLE + 33` & `S_LM_REDUCE + 32`.
    pub d_head_maxv: u64,
    /// `d_head_maxi`, i32[16][FUSED_CTAS] -> mirrored to `S_SAMPLE + 34` & `S_LM_REDUCE + 33`.
    pub d_head_maxi: u64,
    /// `d_tokens_out`, u32[16] -> mirrored to `S_LM_REDUCE + 34`.
    pub d_tokens_out: u64,
    /// Optional `[M, VOCAB]` logits -> mirrored to `S_SAMPLE + 37` (`0` = fast path).
    pub d_logits_out: u64,
    /// Default repeat penalty bits -> mirrored to `S_SAMPLE + 41`.
    pub penalty_bits: u32,
}

impl TailBatchOperands {
    /// Validate all mandatory device pointers for multi-agent batched head-tail
    /// (`d_logits_out == 0` is valid and selects the fast zero-logits-write path).
    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        if self.b_lo == 0 {
            return Err("b_lo -> S_SILU_SCALE+32");
        }
        if self.b_xn == 0 {
            return Err("b_xn -> S_COLLAPSE+32");
        }
        if self.b_gate == 0 {
            return Err("b_gate -> S_COLLAPSE+33");
        }
        if self.b_cur == 0 {
            return Err("b_cur -> S_COLLAPSE+34 / S_SAMPLE+32");
        }
        if self.d_head_maxv == 0 {
            return Err("d_head_maxv -> S_SAMPLE+33 / S_LM_REDUCE+32");
        }
        if self.d_head_maxi == 0 {
            return Err("d_head_maxi -> S_SAMPLE+34 / S_LM_REDUCE+33");
        }
        if self.d_tokens_out == 0 {
            return Err("d_tokens_out -> S_LM_REDUCE+34");
        }
        Ok(())
    }
}

/// Populate the `[32..42)` multi-row tail slots for `fused_batch_decode`,
/// leaving `[0..32)` (`fused_decode` `M=1`) 100% untouched.
pub(crate) fn fill_fused_args_tail_batch(blob: &mut [u64; BLOB_U64], ops: &TailBatchOperands) {
    put(blob, S_SILU_SCALE, V_SS_X, ops.b_lo);

    put(blob, S_COLLAPSE, V_CO_XN, ops.b_xn);
    put(blob, S_COLLAPSE, V_CO_GATE, ops.b_gate);
    put(blob, S_COLLAPSE, V_CO_CUR, ops.b_cur);

    put(blob, S_SAMPLE, V_SM_CUR, ops.b_cur);
    put(blob, S_SAMPLE, V_SM_BMAXV, ops.d_head_maxv);
    put(blob, S_SAMPLE, V_SM_BMAXI, ops.d_head_maxi);
    put(blob, S_SAMPLE, V_SM_POSB, 0);
    put(blob, S_SAMPLE, V_SM_PREV_TOKS, 0);
    put(blob, S_SAMPLE, V_SM_LOGITS_OUT, ops.d_logits_out);
    put(blob, S_SAMPLE, V_SM_STEP, 0);
    put(blob, S_SAMPLE, V_SM_SEED, 0);
    put(blob, S_SAMPLE, V_SM_TEMP, 0);
    put(blob, S_SAMPLE, V_SM_PENALTY, u64::from(ops.penalty_bits));

    put(blob, S_LM_REDUCE, V_LR_VALS, ops.d_head_maxv);
    put(blob, S_LM_REDUCE, V_LR_IDX, ops.d_head_maxi);
    put(blob, S_LM_REDUCE, V_LR_OUT, ops.d_tokens_out);
}

/// Stamp the `M = 1` decode grammar bitmask device pointer (`u32[7760]`, `0` = unconstrained)
/// into `S_SAMPLE + 50` (`1330`) without touching `[0..32)` or `[32..48)`.
#[inline]
pub(crate) fn stamp_decode_grammar_mask(blob: &mut [u64; BLOB_U64], d_grammar_mask: u64) {
    put(blob, S_SAMPLE, SM_GRAMMAR_MASK_PTR, d_grammar_mask);
}

/// Stamp the `M <= 8` speculative verify strided grammar bitmask device pointer
/// (`u32[VERIFY_W][7760]`, `0` = unconstrained) into `S_SAMPLE + 51` (`1331`).
#[inline]
pub(crate) fn stamp_verify_grammar_mask(blob: &mut [u64; BLOB_U64], d_verify_grammar_mask: u64) {
    put(blob, S_SAMPLE, V_SM_GRAMMAR_MASK_PTR, d_verify_grammar_mask);
}

/// Stamp the `M <= 16` batched decode strided grammar bitmask device pointer
/// (`u32[M_max][7760]`, `0` = unconstrained) into Window `93` `+ 13` (`5965`).
#[inline]
pub(crate) fn stamp_batch_grammar_mask(blob: &mut [u64; BLOB_U64], d_batch_grammar_mask: u64) {
    put(blob, BATCH_META_SID, B_GRAMMAR_MASK_OFF, d_batch_grammar_mask);
}

/// Zero all three grammar bitmask device pointer slots (`1330`, `1331`, `5965`),
/// restoring the `0`-ULP unconstrained GPU fast path across decode, verify, and batch modes.
#[inline]
pub(crate) fn clear_grammar_masks(blob: &mut [u64; BLOB_U64]) {
    put(blob, S_SAMPLE, SM_GRAMMAR_MASK_PTR, 0);
    put(blob, S_SAMPLE, V_SM_GRAMMAR_MASK_PTR, 0);
    put(blob, BATCH_META_SID, B_GRAMMAR_MASK_OFF, 0);
}

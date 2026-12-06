//! fused_args.rs — the orchestrator that owns the fused-decode argument blob
//! and the grid-barrier counters.
//!
//! Contract (read first): `record/fuse/CONTRACT.md`, then
//! `rustgpu/src/kernels/fused.rs`. ONE `fused_decode`
//! launch replays one decode token; every stage reads its operands out of ONE
//! device blob of u64 slots — stage `SID` owns the disjoint window
//! `[SID*ARG_STRIDE, SID*ARG_STRIDE+ARG_STRIDE)` with `ARG_STRIDE = 64`
//! (fused.rs:131, :160) and loads a slot with `cx.a64(i)` = `*(args + i*8)`
//! (fused.rs:191). This struct allocates that blob plus its pinned host
//! mirror, allocates the three monotone barrier counters, calls the three
//! stage-half builders, refreshes the per-token slots and pushes the whole
//! thing to the device. It is the only host object that knows where the barrier
//! counters live, which is why the router's counter slots are written here and
//! nowhere else.
//!
//! # Blob geometry (frozen in CONTRACT.md, "Stage ids and the blob")
//!
//! ```text
//! blob u64[6144] = 49152 B = 48 KiB          (D_MAX 96 x ARG_STRIDE 64)
//!   slot i     -> byte offset i*8
//!   stage SID  -> slots [SID*64, SID*64+64) = bytes [SID*512, SID*512+512)
//!
//!   BASE region    [0,    4096)  = the windows of SIDs  0..63  (D_BASE * 64)
//!     ids 0..36 as in fused.rs, S_MAX = 37 (`S_QUANT_SHARED = 36` is newest);
//!     37 windows are live and 27 stay zero. The region is sized for the frozen
//!     64 base windows, not for the current highest id, so no later wave has to
//!     resize the blob.
//!     Those 27 windows are words [2368, 4096), the UNALLOCATED reserve that
//!     `fused_args_head.rs`'s `COMPOSED_WORD_WINDOW` claims for the composed
//!     round's `n_bound` — nothing in this file writes word 2368. And the answer
//!     to "who owns window N", for base AND drafter ids together, comes from ONE
//!     table: [`UNIFIED_SLOT_MAP`], folded at compile time from
//!     [`WINDOW_OWNERS`] + [`DRAFT_WINDOW_OWNERS`], where an id claimed twice or
//!     not at all is a COMPILE error rather than a test failure.
//!   DRAFTER region [4096, 6144)  = the windows of SIDs 64..95  (D_BASE..D_MAX)
//!     ONE OWNER TAG PER ID ([`DRAFT_WINDOW_OWNERS`]), never written by this
//!     file: ids 64..=91 are the `dflash2.rs` entries slice 42 mirrors (PLAN.md
//!     §2-D), ids 92..94 are free headroom nobody binds, and id 95 is the
//!     draft-out slab `native_engine.rs` mirrors. Within a wired window the
//!     slice-12 weight band is a SECOND, WORD-scoped producer, which is why the
//!     gate below checks words and not only windows.
//!
//!   written by, in the order [`FusedArgs::build`] runs it:
//!     (1) CLEAR     every word of the mirror, all 96 windows (so a window no
//!                   producer claims reaches the device as 0, not as garbage).
//!     (2) BASE FILL the six pure fill modules, one owner per window:
//!               fill_fused_args_gdn   SID 5..9    (fused_args_gdn.rs)
//!               fill_fused_args_qsa   SID 10..12,15 (fused_args_qsa.rs)
//!               fill_fused_args_hc    SID 1..3    (fused_args_hc.rs; the
//!                                             windows `fused_args_ffn`
//!                                             delegates as HC_DELEGATED_SIDS)
//!               fill_fused_args_moe   SID 16,17,18,26,32,35,36 (fused_args_moe;
//!                                             the only producer of stage 36's
//!                                             window, see [`SID_36_WORDS`])
//!               fill_fused_args_ple   SID 21..25  (fused_args_ple; sole owner
//!                                             of 1344..1664 — head's copy is
//!                                             gone (slice 9) and this fill is
//!                                             reached, because
//!                                             `native_engine.rs`'s
//!                                             `install_fused_operands` now
//!                                             installs the `ple` operand set
//!                                             through the hook below)
//!               fill_fused_args_tail  SID 20,31,33,34 (fused_args_tail)
//!                                             0, 19 dropped: 0 and 19 are `build_fused_args_head_static`'s rows
//!     (3) TABLES    build_fused_args_attn   the 22 attn table words (its own
//!                                             windows are now 13,14 + the
//!                                             table words it still parks in
//!                                             gdn/qsa windows, see
//!                                             [`WAVE1_TRANSITIONAL_DUPES`])
//!               build_fused_args_ffn  SID 4,16,17,18,26,32,35
//!                                             (fused_args_ffn.rs `OWNED_SIDS`;
//!                                             1..3 delegated to `hc`)
//!               build_fused_args_head_static  SID 0,19,27..30 + 20,31,33,34
//!                                             (fused_args_head.rs: it OWNS and
//!                                             CLEARS 0/19/27..30 — `S_EMBED` and
//!                                             the gated `S_HEAD` are its windows
//!                                             since WAVE14 G-TAIL — and WRITES
//!                                             20/31/33/34, the same values
//!                                             `tail` owns as declarations, see
//!                                             [`WAVE1_TRANSITIONAL_DUPES`]),
//!                                             and is compile-time FENCED out of
//!                                             21..25 — `fused_args_head.rs:509`,
//!                                             `:563-571`, `:631-634`, and its
//!                                             stores there deleted at
//!                                             `:834-840`. The "+ 0,19..25" this
//!                                             header used to print is what made
//!                                             an unwired PLE window look like a
//!                                             builder still wrote it.)
//!     (4) DRAFTER   fill_fused_args_draft (installed DraftSources, slice 13),
//!               which writes ids 64..=91 only, + bind_draft_weights (slice 12),
//!               which owns the weight band words inside those ids. Both touch
//!               only the drafter region; id 95's four slab words are written by
//!               `native_engine.rs`'s `fill_fused_draft_windows` through
//!               `with_blob_mut` (not by `build`), and ids 92..94 by nobody.
//!     (5) COUNTERS  (this file) SID 16 slots 1024..1028 — the documented
//!               last-write-wins overlay on `moe`'s router window, plus the
//!               `upload()` that follows, which is the ONLY device write.
//!     SID 16 block = slots 1024..1088 (`fused_args_ffn::router::A_*`):
//!       1024+0 A_DONE   u64 device base of the `done` counters   <- written HERE
//!       1024+1 A_GRP     u64 device base of the `grp` counters    <- written HERE
//!       1024+2 A_EPOCH   u64 device base of the launch index      <- written HERE
//!       1024+3 A_NBOUND  u64 n_bound, the same value as the kernel arg <- HERE
//!       1024+4 A_KSTAGE, 1024+5 A_BPL: the router's two internal boundaries'
//!          barrier arithmetic, which `install_ffn_operands(.. done, grp, epoch ..)`
//!          bakes (fused_args_ffn.rs:1193). NOT written here: SID 16 is the
//!          FFN builder's block, and the stage says so itself
//!          (fused_st_moe_router.rs: "bake A_NBOUND/A_KSTAGE/A_BPL plus the
//!          three counter pointers into this stage's slots; until those slots are
//!          filled this stage must not be wired"). A zero target spins there.
//! ```
//!
//! # Boundary arithmetic (one number, spelled three ways that must agree)
//!
//! `fused.rs:385 n_bound_decode` is the only formula: one boundary per stage
//! execution plus the MoE router's two internal barriers per layer, i.e.
//! `1 + BPL_DECODE(20)*n_layers + PLE_STAGES(5, only for n_layers >= 2) +
//! TAIL_STAGES(7)`; at 48 layers `1 + 20*48 + 5 + 7 = 973`, the frozen value in
//! CONTRACT.md. This file used to carry its own stale local copy of the
//! pre-compose arithmetic; it is deleted. Now [`n_bound_decode`] is the rustgpu
//! formula verbatim, [`N_BOUND_DECODE_48`] is the same value as a const (and
//! const-asserts to it), and `tests::header_agrees_with_the_formula` proves
//! this header quotes it, that formula and const agree, and that the FFN
//! builder's baked `FUSED_N_BOUND`/`FUSED_N_BOUND_BODY` (fused_args_ffn.rs:258,
//! :290 — its own const/formula/body triple) is the same 973. The two remaining
//! stale copies — `native_engine.rs`'s `fused_n_bound` (slice 1) and
//! `PROGRAM-ORDER.md` §3 (slice 80) — must land on 973 too, which is why the
//! number is asserted here rather than restated.
//!
//! # Graph-replay safety: the never-reset invariant
//!
//! The pinned mirror, the device blob and `done`, `grp`, `epoch` are
//! `alloc_zeros`/`alloc_pinned`-ed ONCE, in [`FusedArgs::new`], and never
//! written by host code again — there is deliberately no reset method, and
//! every method past `new` takes `&self`, so no caller can re-allocate or
//! re-zero through this handle. The two read-back staging families DCTX22
//! added are armed once OUTSIDE `new` — the H4 dump's `bank`/`epoch` pair
//! behind an `Option` guard, the wedged-prefill odometer self-diagnostic
//! behind a process-wide `Once` — because a boot that never dumps or never
//! wedges should pay no page-locked bytes. They hold HOST memory only: no
//! captured graph names either address, so neither can make a replay read a
//! stale epoch, which is what the invariant above actually protects. Launch `L`'s boundary `k` waits for
//! `(L * n_bound + k) * FUSED_INC`
//! (fused.rs:15-19), and `L` is not a kernel argument: it is read from the
//! device-resident `epoch` at kernel entry (fused.rs:175-180) and advanced by
//! that launch's own last boundary (main.rs:2748-2753). The counters therefore
//! ARE the generation, which is exactly what makes replaying a captured launch
//! legal. Resetting any one of them (or re-allocating them per request) sends
//! the epoch back under a `done` that still holds the old arrivals, and the
//! next barrier then compares against a target it has already passed — it
//! releases early and silently reads a stage that has not run
//! (main.rs:2705-2711). The same rule holds for the blob: one device
//! allocation, re-uploaded in place forever, because a captured graph baked its
//! address.
//!
//! [`FusedArgs::stamp_token`] is the only per-token writer into the mirror. It
//! is TWO stampers behind that one call: the head stamper's five sampler words
//! (slots 1287..1291) and, when the blob carries a drafter, the drafter's
//! per-round words (`fused_args_draft::stamp_draft_token`, one call per token,
//! same pinned borrow, so the single `upload` that follows pushes both). That is
//! enforced, not just documented: `build` keeps a debug-build snapshot of the
//! mirror and `stamp_token` diffs every word outside [`is_per_token_slot`]
//! against it, so a stamper that drifts into another stage's window fails at the
//! first token instead of at the V4 hash gate. The per-token set is therefore
//! the sampler window PLUS exactly the words `fused_args_draft`'s own stamp
//! table declares (its canonical 56..63 mirror and its `KERNEL_STAMPS`
//! offsets) — asked of that module rather than copied here, because a copied
//! list drifts the moment a kernel body moves a word.
//!
//! # Sizes, and the evidence for every number
//!
//! * blob `6144` u64 = `D_MAX(96) * ARG_STRIDE(64)` = 49152 B = 48 KiB, frozen
//!   so the drafter waves never resize it (CONTRACT.md). The engine crate does
//!   not link the rustgpu workspace, so the constants are mirrored here and in
//!   each builder (`BLOB_WORDS` / `BLOB_U64`). The attention and FFN halves only
//!   demand "at least the base region" (`blob.len() >= BLOB_U64`,
//!   fused_args_attn.rs:858, fused_args_ffn.rs:844), which 6144 satisfies; the
//!   head builder asserts the equality (`blob.len() == BLOB_U64`,
//!   fused_args_head.rs:314, :477) on a `BLOB_U64` that is itself
//!   `D_MAX*ARG_STRIDE` and const-asserted to 6144 (fused_args_head.rs:222,
//!   :308), so all four copies of the size are the same number and
//!   [`FusedArgs::build`] cannot hand a half a blob it would reject.
//! * `done` = 16 u64 = one `STAGE_STRIDE` line (rustgpu/src/main.rs:2713).
//!   `stage_sync` touches `done.add(stage * STAGE_STRIDE)` (main.rs:2738) and
//!   the fused launch always passes `stage = 0` — the `b!()` macro's fifth
//!   argument (fused.rs:188) — so `done[0]` is the only counter this program
//!   uses, and it gets a full 128-byte line. The 2-stage oracles allocate
//!   exactly `2 * 16` for their two sites (main.rs:11077, :11124), i.e. 16
//!   words per site, which is this sizing rule.
//! * `grp` = 188 * 16 = 3008 u64 = 24064 B. Index expression
//!   `grp.add((stage * STAGE_GROUPS + bx / FOLD) * STAGE_STRIDE)` with
//!   `STAGE_GROUPS = 188`, `STAGE_STRIDE = 16`, `FOLD = 8` (main.rs:2712-2717,
//!   :2739): `STAGE_GROUPS` is the number of lines per barrier site, so one
//!   site is `188 * 16` words. With `FUSED_CTAS = 376` (fused.rs:51) only lines
//!   `0..=46` are ever hit (`375 / 8 = 46`), i.e. `FUSED_INC = 376 / 8 = 47`
//!   bumps per boundary (fused.rs:56); the other 141 lines are padding that
//!   costs 18048 B and buys the guarantee that a larger grid or a `FOLD` of 2
//!   (376/2 = 188) cannot walk off the end. The oracles size it the same way
//!   (`3 * 188 * 16`, `2 * 188 * 16`; main.rs:11078, :11125).
//! * `epoch` = 16 u64 = one padded line; only `[0]` is read and advanced
//!   (`*(epoch as *const DeviceAtomicU64)`, fused.rs:177, main.rs:2751), and the
//!   oracles allocate 16 words for it too (main.rs:11079, :11126, :11164).
//!   The three buffers are separate allocations, so a `done` line can never
//!   share a 128-byte line with a `grp` line.
//!
//! # Upload, and what it costs per token
//!
//! [`FusedArgs::upload`] is ONE `cudaMemcpyAsync` out of the pinned mirror, so
//! the per-token path is `stamp_token()` + `upload()` = one copy. That is not a
//! convenience: the sampler stage requires it. Slots 1287..1291 hold
//! `step`/`last`/`seed`/`temperature`/`penalty`, and "a host that builds the
//! blob once and replays it would freeze token 0's step/seed/last for the whole
//! generation, silently" (fused_st_sample.rs:46-54).
//!
//! How much of the blob that one copy carries (D6, PLAN-SATURATION-9). All
//! 49152 B go up while the device's contents are unknown — before the first
//! successful push, and again after any push that failed — and from then on
//! only the window-aligned span around what differs from the copy the device
//! holds. The per-token writers are SID 20's sampler words and the drafter band
//! `[4096,5888)` ([`is_per_token_slot`]), so the steady-state span is windows
//! 20..=91 = 4608 words = 36 KiB of the 48 KiB blob. What this still does NOT
//! do is split the push in two: the two writer bands are not contiguous (slots
//! 1287..=1291 = bytes 10296..10336 inside SID 20's window,
//! `record/fuse/bind/sample.md` §2), so per-token-precision staging costs a
//! second ~1.5-2 us driver enqueue to save 20 KiB of wire, which is the
//! arithmetic this header has always given. What was wrong was the other half
//! of that argument — that a smaller copy must be a *partial window*: padding
//! the span to [`ARG_STRIDE`] at both ends keeps every transfer a whole number
//! of descriptor windows, which is the shape a stage cannot observe
//! half-applied.
//!
//! What the span costs that the whole blob did not: one pass over 6144 u64 of
//! pinned host memory, and one event record/wait pair on the mirror writers
//! ([`FusedArgs::wait_segment_pushes`]) — host RAM and driver calls, not PCIe
//! wire. Neither is measured here: the boundary and floor figures this header
//! quotes are I07's to re-base, and decision D16 makes them outcomes, not bars.
//!
//! # How the serving wiring uses it
//!
//! Once, at load, right after `build_mega` and after BOTH install hooks
//! (`set_fused_attn_sources`, `install_ffn_operands`) have handed the builders
//! their device addresses:
//!
//! ```text
//! let args = FusedArgs::new(&stream, LAYERS as u32)?;
//! unsafe { args.build(&model)?; };                   // fills the mirror + router slots
//! args.upload(&stream)?;                             // the static part, once
//! // install_ffn_operands(FfnOperands { .., done: args.done_ptr(),
//! //        grp: args.grp_ptr(), epoch: args.epoch_ptr(), .. })   <- SAME counters
//! ```
//!
//! Then per token: `unsafe { args.stamp_token(&model)?; }`, `args.upload(&stream)?`,
//! replay the captured `mode::FUSED` graph, launch with
//! `args.args_ptr()/n_layers()/n_bound()/done_ptr()/grp_ptr()/epoch_ptr()/aux()`
//! and the shape from `launch_shape()` (grid 376 x block (32,8,1); any other
//! grid deadlocks the barrier). `stamp_token` is the WHOLE per-token write for
//! both halves of the blob — the sampler words and, with a DFlash 2 drafter
//! bound, the draft round's scalars — precisely because `upload` is one copy
//! and a draft round whose scalars missed that copy replays the previous
//! round's positions.
//!
//! Borrow note for `stamp_token(model)`: both halves read the model, so calling
//! them needs `&NativeModel` while `FusedArgs` is reached through `model.fused`
//! — take the
//! fused state out first (`let mut fd = model.fused.take(); ..;
//! model.fused = Some(fd);`) or the two borrows conflict. The head half is an
//! `impl NativeModel` method outright
//! (`stamp_fused_args_head_token`, `fused_args_head.rs:308,475`); the drafter
//! half is a `&NativeModel` read (`NativeModel::fused_draft_round_token`,
//! `fused_args_draft.rs`) feeding the free function `stamp_draft_token`.
//!
//! If the H2D is captured INSIDE the graph instead of being enqueued per token,
//! the graph bakes both the mirror address and the device address and
//! `upload()` is called once, at capture time — the fixed-address staging rule
//! the region builder already follows (native_engine.rs:692-694: "H2D is legal
//! (it becomes a graph copy node reading the fixed pinned staging the caller
//! refills before each replay)"). Keep this struct alive either way: it owns
//! the mirror the graph reads, the blob and the counters.
//!
//! # The frozen host API, and how the old seam maps onto it
//!
//! CONTRACT.md "Host API" freezes the seven entry points, and they are the
//! whole surface of this type: `new(stream, n_layers)`, `build(&self, model)`,
//! `stamp_token(&self, model)`, `upload(stream)`,
//! `args_ptr()/done_ptr()/grp_ptr()/epoch_ptr()`, `n_bound()`, `n_layers()`.
//! The adapter block that used to sit at `native_engine.rs:7890-7912` predated
//! all of this and called `FusedArgs::build(model, done, grp, epoch) -> Self`;
//! slice 1 has since replaced it with `fused_args_build(model, &args)` and
//! `fused_args_token(..)`, which are exactly the two shapes below.
//!   * construction, fill, upload: `new(&stream, LAYERS as u32)` then
//!     `build(&model)` then `upload(&stream)`. `build` lost its `eng` argument
//!     (CONTRACT.md's "// no eng"), and `new` takes no model or engine handle at
//!     all, so `FusedArgs` stays `'static` and the `FusedDecode { args }` field
//!     needs no lifetime parameter. The counters are no longer constructor
//!     arguments either: they are owned here and handed back out through
//!     `done_ptr()/grp_ptr()/epoch_ptr()`.
//!   * why dropping `eng` is possible: the attention and FFN halves are `impl
//!     NativeEngine` methods that IGNORE `self` and read process-global
//!     installed snapshots — the FFN one writes `let _ = self;` outright
//!     (`fused_args_ffn.rs:815-849`), and the attention one only calls its own
//!     private `installed()` (`fused_args_attn.rs:1046`). A receiver is
//!     therefore a namespace, not information, and [`builder_receiver`]
//!     fabricates that namespace from the seven `NativeEngine` fields, all of
//!     which are `None`/zero and none of which either builder reads. This is
//!     sound ONLY while both keep ignoring `self`; the honest form is a
//!     receiver-free entry point (attn's `fill_fused_args_attn(&src, blob)` is
//!     already `pub(crate)`, its `installed()` is not), which is reported to
//!     the lead rather than reached across a module boundary from the file that
//!     owns one module (CONTRACT.md: a slice that needs a change "reports the
//!     need and stops").
//!   * `stamp_token(tok, pos, step, last, seed, temperature)` takes no values:
//!     the head stamper reads `model.mega_step/mega_last/mega_seed/mega_temp`
//!     itself (fused_args_head.rs:491-495) and the draft stamp reads the
//!     round's scalars off the drafter runtime plus `model.mega_draft_blk_pos`
//!     (fused_args_draft.rs, `NativeModel::fused_draft_round_token`), and the token id and position are
//!     not blob words at all — they ride on `d_tokpos`/`ple_ctx` through the
//!     descriptor table (fused_args_head.rs:470-473). `stamp_token(&model)` is
//!     the forward.
//!   * the counters and the blob are owned HERE, not in `FusedDecode`. Allocate
//!     them twice and the kernel arguments and the blob's `A_DONE`/`A_GRP`/
//!     `A_EPOCH` name different counters, which spins the barrier: use
//!     `done_ptr()/grp_ptr()/epoch_ptr()` (or `done_slice()/grp_slice()/
//!     epoch_slice()` for a `.arg()` launch site) for the launch, the FFN
//!     operand snapshot and nothing else.
//!   * `upload(&self, stream)`, `args_ptr()`, `n_bound()`, `n_layers()` are as
//!     assumed; `args_ptr()` is an alias of [`FusedArgs::blob_ptr`], which is
//!     the name the brief uses.

use std::cell::RefCell;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use cudarc::driver::{
    CudaContext, CudaEvent, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, PinnedHostSlice,
};

use crate::fused_args_hc::{S_HC_DOWN, S_HC_NORM, S_HC_UP};
use crate::native_engine::{NativeEngine, NativeModel};

// ---------------------------------------------------------------------------
// Blob geometry: a mirror of rustgpu/src/kernels/fused.rs. Separate workspace,
// so the constants are duplicated deliberately and asserted, never inferred.
// ---------------------------------------------------------------------------

/// u64 arg slots owned by one stage (`ARG_STRIDE`, fused.rs:179).
const ARG_STRIDE: usize = 64;
/// Stage ids `0..S_MAX-1` of the base program (`S_MAX`, fused.rs:346 = 37 since
/// `S_QUANT_SHARED = 36`). Reached through the attention builder's copy, which
/// CONTRACT.md freezes at the same 37, so the two cannot disagree silently.
const S_MAX: usize = crate::fused_args_attn::S_MAX;
/// First drafter stage id (`D_BASE`, fused.rs:351). Ids `S_MAX..D_BASE` are
/// deliberately unallocated headroom, not somebody else's window.
const D_BASE: usize = 64;
/// One past the last legal stage id (`D_MAX`, fused.rs:355), i.e. the size the
/// one blob is frozen at so no drafter wave ever has to resize it.
const D_MAX: usize = 96;
/// `S_MOE_ROUTER` (`fused_args_ffn.rs:131`) — the one stage block this file
/// writes into.
const S_MOE_ROUTER: usize = crate::fused_args_ffn::S_MOE_ROUTER;

/// Words of the BASE region, `[0, 4096)`: the windows of SIDs `0..63`. 37 of
/// them are live, the rest stay zero for the whole base program.
const BASE_REGION_WORDS: usize = D_BASE * ARG_STRIDE;
/// Words of the DRAFTER region, `[4096, 6144)`: the windows of SIDs `64..95`,
/// owned by the drafter args modules and never written from here.
const DRAFTER_REGION_WORDS: usize = (D_MAX - D_BASE) * ARG_STRIDE;
/// Blob size in u64 slots: `D_MAX * ARG_STRIDE` = 6144 (CONTRACT.md).
pub(crate) const BLOB_WORDS: usize = D_MAX * ARG_STRIDE;
/// Blob size in bytes: 49152 = 48 KiB.
const BLOB_BYTES: usize = BLOB_WORDS * 8;

/// `S_SAMPLE` (`fused_args_head.rs:226`) — the stage that owns the per-token
/// words, so the only stage `stamp_token` may write.
const S_SAMPLE: usize = 20;
/// First per-token slot: `S_SAMPLE*64 + 7` = 1287, the sampler's `step`
/// (`SM_STEP`..`SM_PENALTY`, `fused_args_head.rs:282-286`, asserted to 1287 and
/// 1291 at `fused_args_head.rs:317-319`).
const PER_TOKEN_LO: usize = S_SAMPLE * ARG_STRIDE + 7;
/// One past the last per-token slot (`SM_PENALTY + 1`): five words, `step`,
/// `last`, `seed`, `temperature`, `penalty`.
const PER_TOKEN_HI: usize = PER_TOKEN_LO + 5;

/// Router block base: 16 * 64 = 1024 (fused_st_moe_router.rs:108).
const ROUTER_BASE: usize = S_MOE_ROUTER * ARG_STRIDE;
/// Counter bases and `n_bound`, which the router stage loads out of the blob to
/// run its two internal boundaries (fused_st_moe_router.rs:109-112, :405-408).
const A_DONE: usize = ROUTER_BASE;
const A_GRP: usize = ROUTER_BASE + 1;
const A_EPOCH: usize = ROUTER_BASE + 2;
const A_NBOUND: usize = ROUTER_BASE + 3;

/// u64 counter slots per 128-byte line (rustgpu `STAGE_STRIDE`, main.rs:2713).
const STAGE_STRIDE: usize = 16;
/// Counter lines per barrier site (rustgpu `STAGE_GROUPS`, fused.rs `FUSED_SMS`).
const STAGE_GROUPS: usize = crate::fused_profile::SM_COUNT as usize;
/// Arrivals folded into one published counter bump (the ONE fold source).
const FOLD: usize = crate::fused_profile::FOLD as usize;
/// Resident CTAs of the fused launch: `SM_COUNT x CTAS_PER_SM` = 376.
pub(crate) const FUSED_CTAS: u32 = crate::fused_profile::CTAS;
/// Counter bumps per boundary: 376 / 8 = 47 (`FUSED_INC`, fused.rs).
pub(crate) const FUSED_INC: u64 = crate::fused_profile::FUSED_INC as u64;
const _: () = assert!(FUSED_INC == (FUSED_CTAS as u64 / FOLD as u64)
    && (FUSED_CTAS as usize).is_multiple_of(FOLD),
    "L5: this file's INC must BE CTAS/FOLD of the shape authority");

/// Barrier sites the program can name: bank 0 is the trunk / composed launch
/// (`fused.rs:1208`, `:1213` pass `0`), bank 1 is `DRAFT_BANK`
/// (`fused_draft.rs:337`, the standalone draft entry).
const DONE_BANKS: usize = 2;

// ---- H1 / H3 / H5: the whole participation bank (record/fuse/sat3/WE-F1-ALL.md §4) --
//
// WE-F1-ALL hole 3: of the 16 + 3008 + 16 words this file allocates, the host
// read back 16. Hole 1: nothing in the program is addressed by a boundary index,
// because `stage_sync` folds the boundary ordinal into the counter VALUE. The
// fix is a bank whose ADDRESS is the SID. It lives at the tail of the `done`
// allocation, not in a buffer of its own, because `stage_sync` may not take a
// new launch argument: its five call sites (`fused.rs:662`, `:1092`, `:1208`,
// `:1213`, `fused_draft.rs:457`) are other rows' files, and a signature change
// there is a build-gate failure. `done_ptr()` therefore stays the base of the
// whole region and keeps naming the SAME buffer the blob's `A_DONE` word holds.
//
// H5 rides along in the same allocation and is the bug the doc names: with
// `DONE_WORDS = STAGE_STRIDE` the draft bank's `done.add(1 * 16)` landed one
// 128-byte line PAST the allocation, and `dflash2_runtime.rs
// `executed_boundaries` already reads `DRAFT_DONE_WORDS` = 2 lines back from
// this very pointer. The used span of one bank stays `DONE_WORDS` (the
// `fused_args_ffn.rs` descriptor table and the sizing test pin it to
// `STAGE_STRIDE` = `FUSED_DONE_U64` = 16, and that file is not this row's);
// what the allocator sees is `DONE_ALLOC_WORDS`.
/// Participation slots: the composed boundary count, DERIVED with the same
/// function the served launch's odometer uses (`fused_profile::n_bound_composed`,
/// FANOUT50 §1 — never typed), so slot `k - 1` of the bank is boundary `k` and
/// the `(ord - 1) % PART_SLOTS == k - 1` fold the device stamp relies on holds
/// for EVERY launch, not just the first. 973 trunk + 82 draft = 1055.
pub(crate) const PART_SLOTS: usize =
    crate::fused_profile::n_bound_composed(CONFIG_N_LAYERS, CONFIG_DRAFT_LAYERS) as usize;
/// Target consolidated trunk boundary count under 0.30 ms barrier budget (253 boundaries).
pub(crate) const N_BOUND_TARGET_CONSOLIDATED: u32 =
    crate::fused_profile::N_BOUND_TARGET_CONSOLIDATED;
/// Target composed boundary count under 0.30 ms barrier budget (253 trunk + 82 draft = 335).
pub(crate) const N_BOUND_COMPOSED_TARGET_CONSOLIDATED: usize =
    crate::fused_profile::N_BOUND_COMPOSED_TARGET_CONSOLIDATED as usize;
/// The frozen served configuration this bank is sized for: 48 trunk layers and
/// the 5-layer DFlash 2 drafter.
const CONFIG_N_LAYERS: u32 = 48;
const CONFIG_DRAFT_LAYERS: u32 = 5;
/// Visit counters, pinned to `1056` words (`66 * 16` = 8448 B) so `PART_OFF_WORK` (1088)
/// and `PART_OFF_REFUSE` (1184) stay invariant across `main.rs` and the 11 kernel asserts
/// even as `PART_SLOTS` drops to `872` (`N_BOUND_COMPOSED`) in Phase 3.
pub(crate) const PART_VISIT_WORDS: usize = 1056;
/// H3 per-PORT words: work and refusal stamps are indexed by the operand-blob
/// stage window (`S_*`, up to `D_MAX` descriptor slots), NOT by boundary, so an
/// arrival at the next barrier cannot be mistaken for a port that retired a
/// tile. One word per stage id, padded to a line.
pub(crate) const PART_PORT_SLOTS: usize = D_MAX / STAGE_STRIDE * STAGE_STRIDE;
pub(crate) const PART_WORK_WORDS: usize = PART_PORT_SLOTS;
pub(crate) const PART_REFUSE_WORDS: usize = PART_PORT_SLOTS;
/// Word offsets of the three regions from the base of the `done` allocation.
/// `rustgpu/src/main.rs` mirrors all six numbers; H4's dump is only meaningful
/// while the two halves agree, which is why every one of them is asserted.
pub(crate) const PART_OFF_VISIT: usize = DONE_BANKS * STAGE_STRIDE;
pub(crate) const PART_OFF_WORK: usize = PART_OFF_VISIT + PART_VISIT_WORDS;
pub(crate) const PART_OFF_REFUSE: usize = PART_OFF_WORK + PART_WORK_WORDS;
const PART_TOTAL_WORDS: usize = PART_VISIT_WORDS + PART_WORK_WORDS + PART_REFUSE_WORDS;
/// The allocation `stage_sync` walks: two `done` banks plus the whole bank.
const DONE_ALLOC_WORDS: usize = DONE_BANKS * STAGE_STRIDE + PART_TOTAL_WORDS;

const _: () = assert!(
    PART_SLOTS == crate::fused_profile::N_BOUND_COMPOSED as usize,
    "H1 sizes the bank by the composed boundary count the device mirror derives");
const _: () = assert!(N_BOUND_TARGET_CONSOLIDATED == 253, "consolidated target is 253 trunk boundaries");
const _: () = assert!(N_BOUND_COMPOSED_TARGET_CONSOLIDATED == 255, "consolidated target is 255 composed boundaries (253 base + 2 draft)");
const _: () = assert!(PART_SLOTS == N_BOUND_DECODE_48 as usize
    + crate::fused_profile::n_bound_draft(CONFIG_DRAFT_LAYERS) as usize,
    "the bank's slot count is the odometer's own two legs, summed");
const _: () = assert!(
    PART_VISIT_WORDS.is_multiple_of(STAGE_STRIDE)
        && PART_VISIT_WORDS >= PART_SLOTS
        && PART_OFF_REFUSE == 1184,
    "PART_VISIT_WORDS stays anchored at 1056 (`PART_OFF_REFUSE == 1184`), covering PART_SLOTS");
const _: () = assert!(PART_PORT_SLOTS == 96);
const _: () = assert!(
    PART_OFF_VISIT == DONE_BANKS * STAGE_STRIDE
        && PART_OFF_WORK == PART_OFF_VISIT + PART_VISIT_WORDS
        && PART_OFF_REFUSE == PART_OFF_WORK + PART_WORK_WORDS
        && PART_OFF_REFUSE + PART_REFUSE_WORDS <= DONE_ALLOC_WORDS,
    "the three region offsets are the derived runs of the bank, and the bank covers them");
// W13 ARGS-SEAM decision (c), resolving WAVE12-CORRECTIONS §4's refuse-slot
// aliasing. §4 read the two arms as colliding — "every prefill SID in 37..63
// aliases the decode slot of the same number". REFUTED on this tree:
// `rustgpu/src/kernels/fused.rs:78` fixes the base arm at ids
// `S_EMBED=0 .. S_QUANT_SHARED=36` (`:988` `pub const S_EMBED: u32 = 0`;
// `fused_st_embed.rs:127` stamps decode `+S_EMBED`, `:474` prefill `+P_EMBED`),
// so NO live decode-band SID is in 37..63 and the two arms' raw-SID indexing
// partitions the 96 refuse words into three disjoint arm bands. The
// `PART_OFF_REFUSE_PRE` region §4 floated is NOT owed and no device bank moves:
const PART_REFUSE_DECODE_SLOTS: usize = S_MAX;            // slots 0..37
const PART_REFUSE_PREFILL_SLOTS: usize = D_BASE - S_MAX;  // slots 37..64
const PART_REFUSE_DRAFTER_SLOTS: usize = D_MAX - D_BASE;  // slots 64..96
const _: () = assert!(
    PART_REFUSE_DECODE_SLOTS + PART_REFUSE_PREFILL_SLOTS + PART_REFUSE_DRAFTER_SLOTS
        == PART_REFUSE_WORDS,
    "W13 ARGS-SEAM (c): the refuse region's 96 slots partition by arm"
);
const _: () = assert!(DONE_BANKS * STAGE_STRIDE > STAGE_STRIDE, "H5: bank 1 is in bounds");
const _: () = assert!(DONE_ALLOC_WORDS == 1280);
/// `grp`: the whole 188-line site, of which 47 lines are used at 376 CTAs.
const GRP_WORDS: usize = STAGE_GROUPS * STAGE_STRIDE;
/// `epoch`: one padded line, only `[0]` used.
const EPOCH_WORDS: usize = STAGE_STRIDE;

// ---- A9: the prefill line's OWN counter bank (LEAD-ADJUDICATIONS-P1.md A9) --------
//
// `PREFILL_BANK = 2` is a stage index into `stage_sync`'s addressing, not an
// index into THIS allocation: at `DONE_BANKS = 2` the word `done.add(2 * 16)` is
// `PART_OFF_VISIT`, the H2 participation visit slot. Passing `done_ptr()` to
// `fused_prefill` would make the prefill odometer increment the visit word and
// be incremented by it — a launch where no boundary is ever `last`, hanging at
// 376 resident CTAs with no trap and nothing for a bit diff to read.
//
// The fix is the precedent `dflash2_runtime.rs:2390-2412` already sets for
// `DRAFT_BANK`: the bank's owner allocates its own contiguous, never-reset
// triple and hands `stage_sync` pointers into it, so the stage index costs
// address space in ITS OWN bank rather than re-routing through the trunk's.
// Nothing here moves: `DONE_BANKS`, `PART_OFF_*` and `DONE_ALLOC_WORDS` keep
// their pinned values, and the participation region keeps exclusive use of
// word 32.
/// The stage index the prefill program arrives on (`fused.rs` `PREFILL_BANK`).
pub(crate) const PRE_CTR_BANK: usize = 2;
const PRE_CTR_LINE_WORDS: usize = STAGE_STRIDE;
/// Lines `stage_sync` folds 376 resident CTAs into (`STAGE_GROUPS`), and how
/// many of them the prefill leg actually indexes (`bx / FOLD`, `FOLD = 8`).
const PRE_CTR_GRP_LINES: usize = STAGE_GROUPS;
const PRE_CTR_GRP_ACTIVE: usize = 47;
/// Words the `done` region spans so `done[PRE_CTR_BANK * STAGE_STRIDE]` is
/// inside the allocation.
pub(crate) const PRE_DONE_WORDS: usize =
    (PRE_CTR_BANK + 1) * PRE_CTR_LINE_WORDS;
/// Words the `grp` region spans so
/// `grp[(PRE_CTR_BANK * STAGE_GROUPS + 46) * STAGE_STRIDE + 15]` is inside it.
pub(crate) const PRE_GRP_WORDS: usize =
    (PRE_CTR_BANK * PRE_CTR_GRP_LINES + PRE_CTR_GRP_ACTIVE) * PRE_CTR_LINE_WORDS;
/// The whole prefill counter bank: `done` + `grp` + one `epoch` line. One
/// allocation, three derived bases, so a pointer that drifts between them is a
/// refusal at arm time rather than a boundary that never fires.
pub(crate) const PRE_CTR_BANK_WORDS: usize =
    PRE_DONE_WORDS + PRE_GRP_WORDS + PRE_CTR_LINE_WORDS;

const _: () = assert!(
    PRE_DONE_WORDS == 48 && PRE_GRP_WORDS == 6768 && PRE_CTR_BANK_WORDS == 6832,
    "A9: prefill bank = 48 done + 6768 grp + 16 epoch u64 (54,656 B); stage_sync's
     `stage * STRIDE` addressing at PREFILL_BANK = 2 is what sets these"
);
const _: () = assert!(
    PRE_CTR_BANK == DONE_BANKS,
    "the prefill line sits immediately past the trunk's banks by index, which is \
     exactly why it may not share the trunk's allocation"
);

// ---- WAVE18-BC2: the prefill bank's per-(CTA, warp) breadcrumb tail -------------
//
// `stage_sync` stamps, before its entry `bar.sync 2` and only on `PREFILL_BANK`,
// one `red.global.max.u32` per WARP per boundary carrying the raw barrier
// `target`. That is the one datum the odometer cannot give: `done=846` with
// `arrivals_at_next=0` says boundary 19 was crossed by nobody, and the two
// reasons for that need different fixes — every CTA still inside body 18, or
// every CTA's entry barrier held open by a strict subset of its OWN 256 threads
// (which a barrier-COUNT audit cannot see, per WAVE15-PREB, and which
// `compute-sanitizer synccheck` cannot see either, because the count is right and
// a `cp.async` group is what fails to retire). The warp index is `threadIdx_y`
// — the launch is `376 x (32, 8, 1)` — so `bc[bx * 8 + w]` is the last boundary
// that warp ENTERED.
//
// The tail is appended past every word the bank itself owns, so it is only in
// bounds because THIS file allocates it: `PRE_BANK_ALLOC_WORDS`. The device's
// base (`rustgpu/src/main.rs` `PRE_BC_OFF_U32 = 6832 * 2`) mirrors
// `PRE_CTR_BANK_WORDS`, and the two must move in the same commit — a stale base
// aims the stamp at a live `grp` fold counter, which fabricates arrivals and makes
// every odometer reading after it a lie. Nothing device-side can catch that
// drift; this line and the `bank_words=` field of `verdict=PRE_ODOM` are the check.
//
// `max` + never-reset means the tail holds the FURTHEST boundary ever entered,
// monotone across requests within a boot: a second request can only raise it, so
// no zeroing is needed and none is done (same invariant as the counter bank).
pub(crate) const PRE_BC_WARPS: usize =
    crate::fused_profile::BLOCK.1 as usize; // blockDim.y == warp count, NOT FOLD
pub(crate) const PRE_BC_CTAS: usize = crate::fused_profile::CTAS as usize;
/// u32 words in the breadcrumb line: one per (CTA, warp).
pub(crate) const PRE_BC_U32_WORDS: usize = PRE_BC_CTAS * PRE_BC_WARPS;
/// u64 words the prefill counter bank must be allocated for, counters + tail.
pub(crate) const PRE_BANK_ALLOC_WORDS: usize = PRE_CTR_BANK_WORDS + PRE_BC_U32_WORDS / 2;
const _: () = assert!(
    PRE_BC_WARPS == 8 && PRE_BC_CTAS == 376,
    "the breadcrumb indexes threadIdx_y, which is `fused_profile::BLOCK.1`, and `blockIdx_x`, \
     which is `CTAS`; FOLD is CTAs-per-group and only coincidentally equals the warp count"
);
const _: () = assert!(
    PRE_BC_U32_WORDS == 3008 && PRE_BANK_ALLOC_WORDS == 6832 + 1504,
    "A9's 6832-word bank plus BC2's 376x8 u32 breadcrumb tail = 8336 u64 words (66,688 B)"
);
const _: () = assert!(PRE_BC_U32_WORDS.is_multiple_of(2), "the tail must start and end on whole u64 words");

/// WAVE18-BC2: read the breadcrumb tail out of a dumped prefill bank and say
/// which shape the wedge is, in one line.
///
/// `inc` is `FUSED_INC` (arrivals per boundary) and `done` is the odometer word,
/// so the boundary the walk is *pending* on is `done / inc + 1` and its target is
/// `(done / inc + 1) * inc`. A warp whose stamp is below that never reached the
/// entry barrier of the pending boundary. Three verdicts, and they are disjoint:
///   * `BC_SHAPE_A` — nobody stamped the pending boundary at all: every warp is
///     inside the body between the last crossed boundary and the next, so the
///     ordinal table names the function to read.
///   * `BC_SHAPE_B` — some warps stamped it and some did not: the ones that did
///     are parked at `bar.sync 2` waiting for the others, and `lag_by_warp` names
///     the thread subset that never got there. This is the intra-block class.
///   * `BC_ALL_AT_ENTRY` — every warp stamped it yet `done` did not advance, which
///     is not a participation fault at all: the barrier was reached by all 256
///     threads and the billing after it is where the launch died.
pub(crate) fn prefill_bc_summary(host: &[u64], inc: u64, done: u64) -> String {
    let base = PRE_CTR_BANK_WORDS * 2; // u32 index of the tail inside the dump
    let n = PRE_BC_U32_WORDS;
    let dword = |i: usize| -> Option<u64> {
        host.get(i / 2)
            .map(|w| (w >> ((i % 2) * 32)) as u32 as u64)
    };
    let mut max_t = 0u64;
    let mut unreadable = 0usize;
    for s in 0..n {
        match dword(base + s) {
            Some(v) if v > max_t => max_t = v,
            None => unreadable += 1,
            _ => {}
        }
    }
    let pending_k = done / inc + 1;
    let pending = pending_k * inc;
    if max_t == 0 {
        return format!(
            "[prefill] verdict=BC_ABSENT tail_words={n} unreadable={unreadable} pending={pending} \
             note=no_warp_ever_entered_a_boundary_or_the_host_allocation_is_narrower_than_the_stamp"
        );
    }
    let mut at_max = 0usize;
    let mut lag_ctas = 0usize;
    let mut first_lag: Vec<usize> = Vec::new();
    let mut lag_by_warp = [0usize; PRE_BC_WARPS];
    for bx in 0..PRE_BC_CTAS {
        let mut behind = 0usize;
        for (w, lag) in lag_by_warp.iter_mut().enumerate() {
            let v = dword(base + bx * PRE_BC_WARPS + w).unwrap_or(0);
            if v >= max_t {
                at_max += 1;
                continue;
            }
            behind += 1;
            *lag += 1;
        }
        if behind > 0 {
            lag_ctas += 1;
            if first_lag.len() < 6 {
                first_lag.push(bx);
            }
        }
    }
    let shown: Vec<String> = lag_by_warp
        .iter()
        .enumerate()
        .map(|(w, c)| format!("{w}:{c}"))
        .collect();
    let shape = if max_t < pending {
        "BC_SHAPE_A"
    } else if at_max == n {
        "BC_ALL_AT_ENTRY"
    } else {
        "BC_SHAPE_B"
    };
    let maxb = max_t / inc;
    let lag_w = shown.join(",");
    let lag_c = first_lag
        .iter()
        .map(|b| b.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let ctas = PRE_BC_CTAS;
    format!(
        "[prefill] verdict={shape} bc_max={max_t} bc_max_boundary={maxb} pending_target={pending} \
         pending_boundary={pending_k} warps_at_max={at_max}/{n} lag_ctas={lag_ctas}/{ctas} \
         lag_by_warp={lag_w} first_lag_ctas={lag_c} tail_words={n} unreadable={unreadable}"
    )
}

// ---- DCTX8: the ctx commit's OWN counter triple (WAVE14-DCTX-B) --------------
//
// `fused_draft.rs`'s `fused_draft_ctx` entry arrives on the standalone draft
// round's stage index while billing its own, different total. `stage_sync` scales
// `done` and `grp` by that index but reads and bumps ONE unindexed `epoch` word
// per triple, and every caller bakes `base = epoch * n_bound` — so two totals may
// share a stage index only if they never share a triple. Hence a fifth
// allocation, on `dflash2_runtime.rs`'s draft-bank and A9's prefill-bank
// precedent.
//
// What DELIBERATELY DOES NOT MOVE is the trunk geometry: `DONE_BANKS`,
// `PART_OFF_*` and `DONE_ALLOC_WORDS` keep their pinned values, because the ctx
// leg's stage index is already inside `DONE_BANKS` — widening the trunk would
// slide `PART_OFF_VISIT` off word 32 (asserted above, mirrored in
// `rustgpu/src/main.rs`) to buy address space this leg never addresses while
// leaving the odometer collision untouched. `rustgpu/src/main.rs` mirrors all
// four numbers below and pins the census entry (`fused::DRAFT_CTX_BANK`).
/// The stage index `fused_draft_ctx` passes — the draft round's, recovered from
/// the draft bank's own published `done` span (`(stage + 1) * STAGE_STRIDE`)
/// instead of typed, so a repriced draft bank reprices the ctx bank with it.
pub(crate) const CTX_CTR_BANK: usize =
    crate::dflash2_runtime::DRAFT_DONE_WORDS / STAGE_STRIDE - 1;
/// done / grp / total: the ctx leg is the draft leg's twin in GEOMETRY (same
/// stage index, same 376 CTAs folded 8:1) and a separate allocation, so its
/// widths are read from the drafter's published bank numbers rather than
/// re-derived here — no third copy of the arithmetic, and no typed total.
pub(crate) const CTX_DONE_WORDS: usize = crate::dflash2_runtime::DRAFT_DONE_WORDS;
pub(crate) const CTX_GRP_WORDS: usize = crate::dflash2_runtime::DRAFT_GRP_WORDS;
pub(crate) const CTX_CTR_BANK_WORDS: usize = crate::dflash2_runtime::DRAFT_CTR_BANK_WORDS;

const _: () = assert!(
    CTX_CTR_BANK * STAGE_STRIDE < PART_OFF_VISIT && CTX_CTR_BANK < DONE_BANKS,
    "DCTX8: the ctx leg's stage line is INSIDE the trunk's bank span — word 16 there is the \
     standalone draft round's own odometer — so `ctx_done_ptr()` must keep naming the ctx \
     allocation. Handing `done_ptr()` to a ctx launch puts 11 boundaries on the 82-boundary \
     epoch: the launch whose target the other one never writes, hanging at 376 resident CTAs \
     with no trap and nothing for a bit diff to read."
);
const _: () = assert!(
    CTX_CTR_BANK_WORDS == CTX_DONE_WORDS + CTX_GRP_WORDS + STAGE_STRIDE
        && CTX_GRP_WORDS > CTX_DONE_WORDS,
    "DCTX8: one allocation, three bases — `ctx_grp_ptr()`/`ctx_epoch_ptr()` are offsets into \
     THIS bank, so a launch cannot mix the trunk's `done` with the ctx `grp`"
);

// ---- p2_10 / VERIFY_BANK = 5: THE MULTI-ROW VERIFY COUNTER TRIPLE ------------
/// Multi-row speculative verify width (`VERIFY_W = 8`, matching `fused.rs::VERIFY_W`).
pub(crate) const VERIFY_W: u32 = crate::fused_profile::VERIFY_W;
/// Dedicated stage index for `fused_verify` / `fused_verify_barrier` (`fused.rs::VERIFY_BANK = 5`).
pub(crate) const VERIFY_CTR_BANK: usize = crate::fused_profile::VERIFY_BANK;
/// Words the verify `done` region spans so `done[VERIFY_CTR_BANK * STAGE_STRIDE]` is in bounds.
pub(crate) const VERIFY_DONE_WORDS: usize = (VERIFY_CTR_BANK + 1) * STAGE_STRIDE;
/// Words the verify `grp` region spans so
/// `grp[(VERIFY_CTR_BANK * STAGE_GROUPS + 46) * STAGE_STRIDE + 15]` is in bounds.
pub(crate) const VERIFY_GRP_WORDS: usize =
    (VERIFY_CTR_BANK * PRE_CTR_GRP_LINES + PRE_CTR_GRP_ACTIVE) * STAGE_STRIDE;
/// Whole verify counter bank (`done` + `grp` + `epoch` in ONE never-reset `u64` allocation):
/// `96 + 15_792 + 16 = 15_904` words (`127_232` bytes).
pub(crate) const VERIFY_CTR_BANK_WORDS: usize =
    VERIFY_DONE_WORDS + VERIFY_GRP_WORDS + STAGE_STRIDE;

/// Boundaries executed by one `fused_verify` launch at `n_layers` layers (`196` at 48 layers under Stage-7D).
pub(crate) const fn n_bound_verify(n_layers: u32) -> u32 {
    crate::fused_profile::n_bound_verify(n_layers)
}

const _: () = assert!(VERIFY_W == 8 && VERIFY_CTR_BANK == 5);
const _: () = assert!(
    VERIFY_DONE_WORDS == 96
        && VERIFY_GRP_WORDS == 15_792
        && VERIFY_CTR_BANK_WORDS == 15_904
        && VERIFY_CTR_BANK_WORDS == VERIFY_DONE_WORDS + VERIFY_GRP_WORDS + STAGE_STRIDE
);
const _: () = assert!(
    n_bound_verify(crate::fused_profile::LAYERS) == 196
        && crate::fused_profile::N_BOUND_VERIFY_SERVED == 196
);

// ---- Stage-7D Single-Launch Speculative Round (`SPEC_ROUND_BANK = 7`) -------
/// Dedicated stage index for `fused_spec_round` (`fused.rs::SPEC_ROUND_BANK = 7`,
/// disjoint from 0=COMPOSED, 1=DRAFT, 2=PREFILL, 3=MIXED, 4=DRAFT_CTX, 5=VERIFY, 6=BATCH).
pub(crate) const SPEC_ROUND_CTR_BANK: usize = crate::fused_profile::SPEC_ROUND_BANK;
/// Words the spec-round `done` region spans so `done[SPEC_ROUND_CTR_BANK * STAGE_STRIDE]` is in bounds.
pub(crate) const SPEC_ROUND_DONE_WORDS: usize = (SPEC_ROUND_CTR_BANK + 1) * STAGE_STRIDE;
/// Words the spec-round `grp` region spans so
/// `grp[(SPEC_ROUND_CTR_BANK * STAGE_GROUPS + 46) * STAGE_STRIDE + 15]` is in bounds.
pub(crate) const SPEC_ROUND_GRP_WORDS: usize =
    (SPEC_ROUND_CTR_BANK * PRE_CTR_GRP_LINES + PRE_CTR_GRP_ACTIVE) * STAGE_STRIDE;
/// Whole spec-round counter bank (`done` + `grp` + `epoch` in ONE never-reset `u64` allocation):
/// `128 + 21_808 + 16 = 21_952` words (`175_616` bytes).
pub(crate) const SPEC_ROUND_CTR_BANK_WORDS: usize =
    SPEC_ROUND_DONE_WORDS + SPEC_ROUND_GRP_WORDS + STAGE_STRIDE;
/// Boundaries executed by one `fused_spec_round` launch (`2` draft + `196` verify = `198` at `48, 5`).
pub(crate) const fn n_bound_spec_round(n_layers: u32, draft_layers: u32) -> u32 {
    crate::fused_profile::n_bound_spec_round(n_layers, draft_layers)
}

const _: () = assert!(
    SPEC_ROUND_CTR_BANK == 7
        && SPEC_ROUND_DONE_WORDS == 128
        && SPEC_ROUND_GRP_WORDS == 21_808
        && SPEC_ROUND_CTR_BANK_WORDS == 21_952
        && SPEC_ROUND_CTR_BANK_WORDS == SPEC_ROUND_DONE_WORDS + SPEC_ROUND_GRP_WORDS + STAGE_STRIDE
        && n_bound_spec_round(crate::fused_profile::LAYERS, crate::fused_profile::DRAFT_LAYERS)
            == 198
        && crate::fused_profile::N_BOUND_SPEC_ROUND_SERVED == 198
);

// ---- p4_stage_05 / MIX_CTR_BANK = 3: THE MIXED-STEP COUNTER TRIPLE ----------
/// The stage index the composed mixed program arrives on (`fused.rs` `MIXED_BANK`).
pub(crate) const MIX_CTR_BANK: usize = 3;
pub(crate) const MIX_DONE_WORDS: usize = (MIX_CTR_BANK + 1) * STAGE_STRIDE;
pub(crate) const MIX_GRP_WORDS: usize = (MIX_CTR_BANK + 1) * STAGE_GROUPS * STAGE_STRIDE;
pub(crate) const MIX_CTR_BANK_WORDS: usize = MIX_DONE_WORDS + MIX_GRP_WORDS + STAGE_STRIDE;

const _: () = assert!(
    MIX_DONE_WORDS == 64 && MIX_GRP_WORDS == 12_032 && MIX_CTR_BANK_WORDS == 12_112,
    "MIXED_BANK=3: 64 done + 12032 grp + 16 epoch u64 words (matching rustgpu/src/main.rs:3068-3069)"
);

// ---- Team 1 Wide-`W` (`WIDE_W_ABI_CONTRACT.md` §3.2): PRE_SUB_BAR counter pair ---
/// Dedicated never-reset dynamic sub-stage barrier pair for Wide-`W` prefill
/// (`P_PLE_GATHER`, `P_GDN_STEP`, `P_ATTN_PART`): `d_pre_sub_done` (`16` u64 = 128 B)
/// followed by `d_pre_sub_grp` (`188 * 16 = 3,008` u64 = 24,064 B) in ONE contiguous
/// allocation (`3,024` u64 = `24,192 B`), zeroed once at load.
pub(crate) const PRE_SUB_DONE_WORDS: usize = STAGE_STRIDE;
pub(crate) const PRE_SUB_GRP_WORDS: usize = STAGE_GROUPS * STAGE_STRIDE;
pub(crate) const PRE_SUB_CTR_WORDS: usize = PRE_SUB_DONE_WORDS + PRE_SUB_GRP_WORDS;
const _: () = assert!(
    PRE_SUB_DONE_WORDS == 16 && PRE_SUB_GRP_WORDS == 3_008 && PRE_SUB_CTR_WORDS == 3_024
);

// ---- Team 2 Multi-Agent Batched Decode (`MULTISESS_BATCH_ABI_CONTRACT.md` §1-§2) ---
/// Maximum concurrent rows executed by `fused_batch_decode` (`M in 1..=16`).
pub(crate) const BATCH_MAX_ROWS: u32 = 16;
/// Dedicated stage index for `fused_batch_decode` / `fused_batch_decode_barrier`
/// (disjoint from 0=COMPOSED, 1=DRAFT, 2=PREFILL, 3=MIXED, 4=DRAFT_CTX, 5=VERIFY).
pub(crate) const BATCH_CTR_BANK: usize = 6;
/// Words the batch `done` region spans so `done[BATCH_CTR_BANK * STAGE_STRIDE]` is in bounds.
pub(crate) const BATCH_DONE_WORDS: usize = (BATCH_CTR_BANK + 1) * STAGE_STRIDE;
/// Words the batch `grp` region spans so
/// `grp[(BATCH_CTR_BANK * STAGE_GROUPS + 46) * STAGE_STRIDE + 15]` is in bounds.
pub(crate) const BATCH_GRP_WORDS: usize =
    (BATCH_CTR_BANK * PRE_CTR_GRP_LINES + PRE_CTR_GRP_ACTIVE) * STAGE_STRIDE;
/// Whole batch counter bank (`done` + `grp` + `epoch` in ONE never-reset u64 allocation):
/// `112 + 18_800 + 16 = 18_928` words (`151_424 B`).
pub(crate) const BATCH_CTR_BANK_WORDS: usize =
    BATCH_DONE_WORDS + BATCH_GRP_WORDS + STAGE_STRIDE;

/// Boundaries executed by one `fused_batch_decode` launch at `n_layers` layers (`358` at 48 layers under Stage-7E + Wave 3C).
/// Strictly width-invariant for all `M in 1..=16` and distinct from every other bank.
pub(crate) const fn n_bound_batch_decode(n_layers: u32) -> u32 {
    crate::fused_profile::n_bound_batch_decode(n_layers)
}
pub(crate) const N_BOUND_BATCH_DECODE_48: u32 = n_bound_batch_decode(CONFIG_N_LAYERS);

/// Per-row control bitmask values for [`BatchRowMeta::flags`].
pub(crate) const BATCH_ROW_LIVE: u16 = 1 << 0;
pub(crate) const BATCH_ROW_DECODE: u16 = 1 << 1;
pub(crate) const BATCH_ROW_PREFILL: u16 = 1 << 2;
pub(crate) const BATCH_ROW_FINAL_PREFILL: u16 = 1 << 3;
pub(crate) const BATCH_ROW_GRAMMAR_MASK: u16 = 1 << 6;
pub(crate) const BATCH_ROW_HB12: u16 = 1 << 7;

/// Window `93` mode flags (`B_MODE_FLAGS`, word `5962`).
pub(crate) const BATCH_MODE_PACK_MIXED: u64 = 1 << 0;
pub(crate) const BATCH_MODE_HB12_ATTN: u64 = 1 << 1;
pub(crate) const BATCH_MODE_MULTI_SPEC: u64 = 1 << 3;

/// Wave 3C Batched Multi-Agent Speculative Decode control block (`256 B`, `align(64)`),
/// mirrored verbatim in `rustgpu/src/kernels/fused.rs::BatchSpecCtrl` and referenced by
/// `B_SPEC_CTRL_PTR` (slot `5966`).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BatchSpecCtrl {
    /// `+0x00`: active speculative agent groups (`1..=5`).
    pub n_groups: u32,
    /// `+0x04`: reserved padding (`0`).
    pub pad0: u32,
    /// `+0x08`: first flat row index in `0..16` for each group `g`.
    pub row_start: [u8; 8],
    /// `+0x10`: verify width `W_g` in `1..=8` for each group `g` (`sum <= 16`).
    pub row_len: [u8; 8],
    /// `+0x18..0x58`: proposed draft token IDs aligned with flat verify rows (`r + 1` for `r - rs < rl - 1`).
    pub draft_toks: [u32; 16],
    /// `+0x58..0x78`: accepted token count `1..=row_len[g]` written by GPU Warp 0 accept walk.
    pub accepted_cnt: [u32; 8],
    /// `+0x78..0x98`: bonus/correction token `tokens_out[rs + acc_g - 1]` written by GPU accept walk.
    pub bonus_tok: [u32; 8],
    /// `+0x98..0x100`: zero-initialized tail padding to exact `256 B`.
    pub pad_tail: [u32; 26],
}


/// Wave 3C per-row multi-session batched drafting descriptor (`128 B`, `align(64)` x `16` = `2,048 B`),
/// mirrored verbatim in `rustgpu/src/kernels/fused.rs::DraftBatchRowMeta` and referenced by
/// `B_DRAFT_BATCH_META_PTR` (slot `5968`, `0` = single-session fast path unchanged).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DraftBatchRowMeta {
    /// `+0x00..0x28`: per-layer context K ring base pointers (`5` DFlash2 layers).
    pub k_ctx_ptrs: [u64; 5],
    /// `+0x28..0x50`: per-layer context V ring base pointers (`5` DFlash2 layers).
    pub v_ctx_ptrs: [u64; 5],
    /// `+0x50`: session context window base position.
    pub ctx_pos_base: i64,
    /// `+0x58`: session draft block base position (`pos`).
    pub blk_pos_base: i64,
    /// `+0x60`: valid context token count in session's K/V ring (`0..=2048`).
    pub n_ctx: u32,
    /// `+0x64`: ring tail write index (`0..2048`).
    pub ring_tail: u32,
    /// `+0x68`: first flat row of this session's group in `0..16`.
    pub group_start: u16,
    /// `+0x6A`: row count `W_g` of this session's group (`2..=8`).
    pub group_len: u16,
    /// `+0x6C`: local token index inside the group (`0..W_g`).
    pub local_tok: u16,
    /// `+0x6E`: session slot index `si`.
    pub session_idx: u16,
    /// `+0x70`: per-session RNG seed for Coupled Gumbel-Max (`temp > 0`).
    pub rng_seed: u32,
    /// `+0x74`: per-row target token step (`token_step + local_tok`).
    pub step_idx: u32,
    /// `+0x78`: `f32::to_bits(temperature)` (`0` = deterministic greedy).
    pub temp_bits: u32,
    /// `+0x7C`: bit 0 = `local_tok > 0` (emit draft proposal token).
    pub flags: u32,
}

/// Per-row state & sampling descriptor for `fused_batch_decode` (`M = 1..=16`).
/// Exact `MULTISESS_BATCH_ABI_CONTRACT.md:25-69` layout (`64 B`, `align(64)`, zero padding),
/// mirrored verbatim in `rustgpu/src/kernels/fused.rs::BatchRowMeta`.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BatchRowMeta {
    /// 0x00: `model.sess[si].gdn` base (`[36][48][128][128]` f32).
    pub gdn_state_ptr: u64,
    /// 0x08: `model.sess[si].hist` base (`[36][3][10240]` f32).
    pub gdn_hist_ptr: u64,
    /// 0x10: `model.sess[si].ple` base (`[9][10240]` f32).
    pub ple_hist_ptr: u64,
    /// 0x18: `&d_kv_page_table[si * max_pages]` (`*const u32`), or `0` in segmented mode.
    pub kv_page_table_ptr: u64,
    /// 0x20: current token position `pos` in `[0, cslot)`.
    pub pos: u32,
    /// 0x24: `prev_tok` (`t - 1` = newest predecessor `sess.prev2[1]`).
    pub prev_tok: u32,
    /// 0x28: `prev2_tok` (`t - 2` = oldest predecessor `sess.prev2[0]`).
    pub prev2_tok: u32,
    /// 0x2C: premixed PRNG seed (`seed.wrapping_mul(1664525).wrapping_add(step.wrapping_mul(1013904223))`).
    pub rng_seed: u32,
    /// 0x30: `f32::to_bits(temperature)` (`0` = deterministic greedy argmax).
    pub temp_bits: u32,
    /// 0x34: `top_p` encoded as BF16 upper 16 bits (`0x3F80` = 1.0).
    pub top_p_bf16: u16,
    /// 0x36: `top_k` (`0` = disabled).
    pub top_k: u16,
    /// 0x38: `session_idx` (`si` in `0..AGENTS_MAX`).
    pub session_idx: u16,
    /// 0x3A: row control bitmask (`BATCH_ROW_*`).
    pub flags: u16,
    /// 0x3C: assigned QSA split-K chunk count `c_r >= 1` (`sum c_r <= 1024`).
    pub attn_chunks: u16,
    /// 0x3E: prefix sum `sum_{j=0..r} attn_chunks[j]` in `[0..1024)`.
    pub attn_part_off: u16,
}

/// Team 2 Window `93` (`[5952, 6016)`) — exact `MULTISESS_BATCH_ABI_CONTRACT.md:101-118` layout.
pub(crate) const BATCH_META_SID: usize = 93;
pub(crate) const B_META_BASE: usize = BATCH_META_SID * ARG_STRIDE; // 5952
pub(crate) const B_ROW_META_PTR: usize = B_META_BASE; // 5952
pub(crate) const B_NUM_ROWS: usize = B_META_BASE + 1; // 5953
pub(crate) const B_NUM_DECODE_ROWS: usize = B_META_BASE + 2; // 5954
pub(crate) const B_TOTAL_ATTN_CHUNKS: usize = B_META_BASE + 3; // 5955
pub(crate) const B_TOKENS_OUT_PTR: usize = B_META_BASE + 4; // 5956
pub(crate) const B_LOGITS_OUT_PTR: usize = B_META_BASE + 5; // 5957
pub(crate) const B_HEAD_MAXV_PTR: usize = B_META_BASE + 6; // 5958
pub(crate) const B_HEAD_MAXI_PTR: usize = B_META_BASE + 7; // 5959
pub(crate) const B_HC_DOWN_HEAD_CTR: usize = B_META_BASE + 8; // 5960
pub(crate) const B_PENALTY_BITS: usize = B_META_BASE + 9; // 5961
pub(crate) const B_MODE_FLAGS: usize = B_META_BASE + 10; // 5962
pub(crate) const B_PREFILL_SI: usize = B_META_BASE + 11; // 5963
pub(crate) const B_HB12_THRESH: usize = B_META_BASE + 12; // 5964
pub(crate) const B_META_WORDS: usize = 13;
// Slot `5965` (`B_META_BASE + 13`) is `B_GRAMMAR_MASK_PTR` owned by `fused_args_tail.rs`.
pub(crate) const B_SPEC_CTRL_PTR: usize = B_META_BASE + 14; // 5966
pub(crate) const B_BATCH_TAPS_PTR: usize = B_META_BASE + 15; // 5967
pub(crate) const B_DRAFT_BATCH_META_PTR: usize = B_META_BASE + 16; // 5968
pub(crate) const B_MIN_P_BITS: usize = B_META_BASE + 17; // 5969
const _: () = assert!(B_MIN_P_BITS == 5969 && B_MIN_P_BITS == crate::fused_args_tail::B_MIN_P_WORD);

/// Wave-6 Window `94` Tree-2 verify control & topology slots (strictly below `6080` = `D_DRAFT_OUT_SLOT`).
pub(crate) const W94_SPEC_MODE_FLAGS_SLOT: usize = 94 * ARG_STRIDE + 50; // 6066
pub(crate) const W94_TREE2_PACKED_MASK_SLOT: usize = 94 * ARG_STRIDE + 60; // 6076
pub(crate) const W94_TREE2_POS_DELTAS_SLOT: usize = 94 * ARG_STRIDE + 61; // 6077
pub(crate) const W94_TREE2_WIN_PATH_PTR_SLOT: usize = 94 * ARG_STRIDE + 62; // 6078
pub(crate) const SPEC_FLAG_TREE2_VERIFY: u64 = 1u64 << 8; // 256
const _: () = assert!(
    W94_SPEC_MODE_FLAGS_SLOT == 6066
        && W94_TREE2_PACKED_MASK_SLOT == 6076
        && W94_TREE2_POS_DELTAS_SLOT == 6077
        && W94_TREE2_WIN_PATH_PTR_SLOT == 6078
        && W94_TREE2_WIN_PATH_PTR_SLOT < 6080
        && SPEC_FLAG_TREE2_VERIFY == 256
        && (SPEC_FLAG_TREE2_VERIFY & 0xFF) == 0
);

const _: () = assert!(
    core::mem::size_of::<BatchRowMeta>() == 64
        && core::mem::align_of::<BatchRowMeta>() == 64
        && core::mem::size_of::<[BatchRowMeta; BATCH_MAX_ROWS as usize]>() == 1024
        && core::mem::size_of::<BatchSpecCtrl>() == 256
        && core::mem::align_of::<BatchSpecCtrl>() == 64
        && core::mem::size_of::<DraftBatchRowMeta>() == 128
        && core::mem::align_of::<DraftBatchRowMeta>() == 64
        && core::mem::size_of::<[DraftBatchRowMeta; BATCH_MAX_ROWS as usize]>() == 2048
);
const _: () = assert!(
    core::mem::offset_of!(BatchSpecCtrl, n_groups) == 0x00
        && core::mem::offset_of!(BatchSpecCtrl, pad0) == 0x04
        && core::mem::offset_of!(BatchSpecCtrl, row_start) == 0x08
        && core::mem::offset_of!(BatchSpecCtrl, row_len) == 0x10
        && core::mem::offset_of!(BatchSpecCtrl, draft_toks) == 0x18
        && core::mem::offset_of!(BatchSpecCtrl, accepted_cnt) == 0x58
        && core::mem::offset_of!(BatchSpecCtrl, bonus_tok) == 0x78
        && core::mem::offset_of!(BatchSpecCtrl, pad_tail) == 0x98
);
const _: () = assert!(
    core::mem::offset_of!(DraftBatchRowMeta, k_ctx_ptrs) == 0x00
        && core::mem::offset_of!(DraftBatchRowMeta, v_ctx_ptrs) == 0x28
        && core::mem::offset_of!(DraftBatchRowMeta, ctx_pos_base) == 0x50
        && core::mem::offset_of!(DraftBatchRowMeta, blk_pos_base) == 0x58
        && core::mem::offset_of!(DraftBatchRowMeta, n_ctx) == 0x60
        && core::mem::offset_of!(DraftBatchRowMeta, ring_tail) == 0x64
        && core::mem::offset_of!(DraftBatchRowMeta, group_start) == 0x68
        && core::mem::offset_of!(DraftBatchRowMeta, group_len) == 0x6A
        && core::mem::offset_of!(DraftBatchRowMeta, local_tok) == 0x6C
        && core::mem::offset_of!(DraftBatchRowMeta, session_idx) == 0x6E
        && core::mem::offset_of!(DraftBatchRowMeta, rng_seed) == 0x70
        && core::mem::offset_of!(DraftBatchRowMeta, step_idx) == 0x74
        && core::mem::offset_of!(DraftBatchRowMeta, temp_bits) == 0x78
        && core::mem::offset_of!(DraftBatchRowMeta, flags) == 0x7C
);
const _: () = assert!(
    BATCH_CTR_BANK == 6
        && BATCH_DONE_WORDS == 112
        && BATCH_GRP_WORDS == 18_800
        && BATCH_CTR_BANK_WORDS == 18_928
        && BATCH_CTR_BANK_WORDS == BATCH_DONE_WORDS + BATCH_GRP_WORDS + STAGE_STRIDE
);
const _: () = assert!(
    N_BOUND_BATCH_DECODE_48 == 358
        && N_BOUND_BATCH_DECODE_48 != N_BOUND_DECODE_48
        && N_BOUND_BATCH_DECODE_48 != N_BOUND_PREFILL_48
        && N_BOUND_BATCH_DECODE_48 != n_bound_verify(CONFIG_N_LAYERS)
);
const _: () = assert!(
    B_META_BASE == 5952
        && B_HB12_THRESH == 5964
        && B_SPEC_CTRL_PTR == 5966
        && B_BATCH_TAPS_PTR == 5967
        && B_DRAFT_BATCH_META_PTR == 5968
        && B_META_BASE + ARG_STRIDE <= BLOB_WORDS
);

// ---- N09 (PLAN-9 11.1): THE HOST-MAPPED ODOMETER CARRIER -----------------------
//
// The device half of this contract is `rustgpu/src/kernels/fused.rs`'s `ODO_*`
// block and `Ctx::publish_odo`. This file owns the allocation, the zeroing, the
// address handed to launch slot 3 and the host read. The five words are
// restated here because the two crates never link against each other: same
// order, same offsets, tied three ways — the asserts below, the `FusedArgs`
// field that carries the address into `launch_compose`, and the `ODO-TIE`
// census in `crates/bench/bin/fused-mode-b.sh`, which greps BOTH files and
// fails if one list moves without the other.
//
// Why a device-written host word instead of the cheaper-looking "one D2H per
// request": a request-end read is a read of a kernel that may still be running.
// `done0` then sits between two launches and the ledger's exact-division law
// (`done0 == launches * n_bound * FUSED_INC`) fails on a healthy boot. The
// device publishes only at its OWN entry tail, where `done0` is final, in
// fence-then-commit order, so the host never has to wait: it takes one volatile
// read cluster per request, performs zero CUDA calls and zero synchronisation,
// and the proof stops costing a round-trip. That is the whole redesign.
//
// Why this is not the C4 trap (an operand word aimed at a buffer nothing
// writes): `ODO_SELF` is echoed by the device itself, so a carrier that was
// never published through — because the launch was an oracle, a barrier walk, a
// pre-PFN build, or a host address the device could not dereference — keeps its
// zeros and the read fails closed instead of inventing a number.
pub(crate) const ODO_N_BOUND: usize = 0;
pub(crate) const ODO_INC: usize = 1;
pub(crate) const ODO_SELF: usize = 2;
pub(crate) const ODO_LAUNCHES: usize = 3;
pub(crate) const ODO_DONE0: usize = 4;
/// Word 5 inside the 128 B carrier: legacy stop flag (host clears alongside word 7
/// before queuing and after stream drain; never written by host while `Q = 4` graphs
/// are in flight).
pub(crate) const ODO_STOP_FLAG: usize = 5;
/// Word 7 inside the 128 B carrier (`aux + 56 B`; word 6 holds the stashed entry
/// epoch): legacy host-mapped stop latch mirrored by `fused_step_advance` strictly
/// between queued graph launches. Served `fused_decode`/`fused_compose` entries now
/// poll the GDDR7 L2-resident Bank-0 `done` padding word `[done + DONE_STOP_LATCH_OFF]`
/// (`done[4]`, `+32 B`) so kernel entry touches zero PCIe lines on `aux`.
pub const ODO_STOP_LATCH: usize = 7;
/// Byte offset of the GDDR7 L2-resident stop latch inside Bank-0 `done` padding
/// (`done[4]`, dedicated 32 B L2 sector `[32..64)`, disjoint from `done[0]` `+0 B`,
/// `done[1]` `+8 B`, and Stage-6 fast barrier counter `[done + 64]`).
pub const DONE_STOP_LATCH_OFF: usize = 32;
/// Byte offset of the GDDR7 L2-resident entry epoch stash inside Bank-0 `done` padding
/// (`done[5]`, same dedicated 32 B L2 sector `[32..64)`).
pub const DONE_EPH_STASH_OFF: usize = 40;
/// u64 words allocated, not used: 16 x 8 = 128 B, the same span the device
/// block declares. The published payload words live in the first 64 B.
pub(crate) const ODO_SHADOW_WORDS: usize = 16;
const _: () = assert!(
    ODO_STOP_LATCH == 7
        && ODO_STOP_LATCH < ODO_SHADOW_WORDS
        && ODO_STOP_FLAG == 5
        && ODO_DONE0 == 4
        && ODO_LAUNCHES == 3
        && ODO_SELF == 2
        && ODO_INC == 1
        && ODO_N_BOUND == 0
        && ODO_SHADOW_WORDS * 8 == 128
        && DONE_STOP_LATCH_OFF == 32
        && DONE_EPH_STASH_OFF == 40
        && DONE_STOP_LATCH_OFF.is_multiple_of(8)
        && DONE_EPH_STASH_OFF.is_multiple_of(8)
        && DONE_STOP_LATCH_OFF >= 16
        && DONE_EPH_STASH_OFF + 8 <= 64
        && (DONE_EPH_STASH_OFF + 8) <= STAGE_STRIDE * 8,
    "N09/Stage-7: carrier layout and Bank-0 done[4..5] sector [32..64) must match fused.rs"
);
/// The device's `FUSED_INC` must equal this crate's shape mirror, or the
/// division below grades a launch counter the host cannot re-derive. This is
/// the same equality the device-side publish asserts by construction.
const _: () = assert!(FUSED_INC == 47, "N09: carrier INC mirror is CTAS/FOLD = 47");

/// The process's one carrier. `OnceLock` for the reason `BASE_OPERANDS`
/// (this file, `static BASE_OPERANDS`) is: a captured decode graph bakes the
/// address it was handed at capture, so the address may never move — not across
/// a model reload, not across a re-bind. Keeping the `PinnedHostSlice` inside a
/// process-lifetime static is the other half: its `Drop` calls `free_host`, and
/// a stale graph that still writes this page must write live memory.
struct OdoCarrier {
    /// Never dropped; see above. This is what keeps the mapping registered.
    _pin: PinnedHostSlice<u64>,
    /// The mapped address, identical for host and device under UVA/HMM — the
    /// mechanism `aksie_loader.rs:1515-1519` already ships for the 28.8 GB PLE
    /// table ("Direct read-only MAP_SHARED addresses under HMM"). The device
    /// echoes it into `ODO_SELF`, which is the runtime proof it dereferenced.
    ptr: *mut u64,
}
// The pointer is written once before `set()` and read-only after; the memory it
// names is page-locked, device-mapped and never freed. Only the device writes
// the payload words, and the host reads them.
unsafe impl Sync for OdoCarrier {}
// `OnceLock<T>: Sync` additionally requires `T: Send`. The same argument as above
// holds: the carrier is process-lifetime, its page is never freed and its pointer
// never changes after `set()`, so sharing it across threads moves nothing.
unsafe impl Send for OdoCarrier {}

static ODO_CARRIER: std::sync::OnceLock<OdoCarrier> = std::sync::OnceLock::new();
static PREFILL_ODO_CARRIER: std::sync::OnceLock<OdoCarrier> = std::sync::OnceLock::new();

/// A snapshot of the carrier as one set, or all zeros when the device has never
/// published through it.
pub(crate) struct OdoWords {
    /// Launches completed, as the device derived it (`entry epoch + 1`).
    pub launches: u64,
    /// The bank-0 `done` odometer at the moment of that publish.
    pub done0: u64,
    /// The boundary total that launch was priced with (790 decode, 872
    /// composed, 785 prefill) — device-sourced, so the ledger never trusts a host literal.
    pub n_bound: u64,
    /// `Some(true)` when the publish is internally consistent: `done0` equals
    /// `launches * n_bound * inc` exactly and the self word echoes the address.
    pub consistent: bool,
}

/// Allocate (once per process) and zero a carrier in `slot`, returning its device-mapped UVA address.
fn alloc_odo_carrier_in(
    slot: &std::sync::OnceLock<OdoCarrier>,
    stream: &Arc<CudaStream>,
    label: &str,
) -> Result<u64> {
    if let Some(c) = slot.get() {
        return Ok(c.ptr as u64);
    }
    // `DEVICEMAP`, explicitly, and deliberately NOT the default: `alloc_pinned`
    // passes `CU_MEMHOSTALLOC_WRITECOMBINED` (cudarc core.rs:1483-1488), which
    // is the right flag for an H2D source the CPU writes and the GPU drains, and
    // the wrong one here — a WC page read by the CPU is an uncached streaming
    // read of a line the device is writing, and this page is read by the CPU.
    // DEVICEMAP maps the page into the device address space, which is the point.
    let mut pin = unsafe {
        stream
            .context()
            .alloc_pinned_with_flags::<u64>(
                ODO_SHADOW_WORDS,
                cudarc::driver::sys::CU_MEMHOSTALLOC_DEVICEMAP,
            )
    }
    .with_context(|| format!("alloc {label} (128 B, device-mapped pinned)"))?;
    // `alloc_pinned*` hands back uninitialised memory — the same hazard the blob
    // mirror notes above — and here garbage is worse than garbage: a non-zero
    // `ODO_SELF` could read as a publish that never happened. Zeroed before any
    // launch can be handed the address.
    let ptr = pin.as_mut_ptr().with_context(|| format!("map {label}"))?;
    unsafe { std::ptr::write_bytes(ptr, 0, ODO_SHADOW_WORDS) };
    if slot.set(OdoCarrier { _pin: pin, ptr }).is_err() {
        // Lost an initialisation race (two model loads at once): the winner's
        // carrier is the process's, and this function must return ITS address,
        // because a graph captured against the loser's would never be readable.
        return Ok(slot
            .get()
            .expect("carrier set by a concurrent init")
            .ptr as u64);
    }
    Ok(ptr as u64)
}

/// Allocate (once per process) and zero the decode/compose carrier.
fn odo_carrier_init(stream: &Arc<CudaStream>) -> Result<u64> {
    alloc_odo_carrier_in(&ODO_CARRIER, stream, "odometer carrier")
}

/// Allocate (once per process) and zero the prefill odometer carrier.
fn odo_prefill_carrier_init(stream: &Arc<CudaStream>) -> Result<u64> {
    alloc_odo_carrier_in(&PREFILL_ODO_CARRIER, stream, "prefill odometer carrier")
}

/// Read the given carrier as one snapshot. Volatile loads only: no CUDA API call, no
/// event, no synchronisation, nothing that can wait — which is the entire
/// purpose of this row.
fn odo_read_from(carrier: Option<&'static OdoCarrier>) -> OdoWords {
    let Some(c) = carrier else {
        return OdoWords::nothing();
    };
    let p = c.ptr;
    let word = |i: usize| unsafe { std::ptr::read_volatile(p.add(i)) };
    let mut last = OdoWords::nothing();
    for _ in 0..ODO_READ_TRIES {
        let commit0 = word(ODO_DONE0);
        if commit0 == 0 {
            // Never published: nothing to tie, and the zeros are the answer.
            return OdoWords::nothing();
        }
        let (nb, inc, selfw, launches) = (
            word(ODO_N_BOUND),
            word(ODO_INC),
            word(ODO_SELF),
            word(ODO_LAUNCHES),
        );
        let commit1 = word(ODO_DONE0);
        last = OdoWords {
            launches,
            done0: commit0,
            n_bound: nb,
            consistent: commit0 == commit1
                && selfw == c.ptr as u64
                && nb != 0
                && inc == FUSED_INC
                && launches != 0
                && done0_law(commit0, launches, nb, inc),
        };
        if last.consistent {
            return last;
        }
    }
    // Every attempt tore or contradicted the law. Hand back the raw scalars
    // (`n_bound`, `inc`) so a reader can see WHAT the device published, with
    // the counters at zero so no grader can mistake the state for a proof.
    OdoWords { consistent: false, ..last }
}

pub(crate) fn odo_read() -> OdoWords {
    odo_read_from(ODO_CARRIER.get())
}

/// Set or clear the legacy device stop flag (`ODO_STOP_FLAG = 5`) inside the decode
/// odometer carrier. Clearing (`stop == false`) also zeroes `ODO_STOP_LATCH = 7` so
/// any caller clearing stop state after stream drain clears both words together.
pub(crate) fn odo_set_stop_flag(stop: bool) {
    if let Some(c) = ODO_CARRIER.get() {
        unsafe {
            std::ptr::write_volatile(c.ptr.add(ODO_STOP_FLAG), if stop { 1 } else { 0 });
            if !stop {
                std::ptr::write_volatile(c.ptr.add(ODO_STOP_LATCH), 0u64);
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
    }
}

/// Clear both the GDDR7 L2-resident stop latch (`[done_ptr + DONE_STOP_LATCH_OFF]`,
/// `done[4]`, `+32 B`) via `cuMemsetD32Async(..., 0, 2, stream)` and the mirrored
/// host-mapped `ODO_STOP_LATCH = 7` (`aux + 56 B`) word.
///
/// Call ONLY strictly before queuing `Q = 4` graphs and after `stream_sync_bounded`
/// drains all in-flight launches.
pub fn odo_clear_stop_latch(stream: &Arc<CudaStream>, done_ptr: u64) -> Result<()> {
    if done_ptr != 0 {
        stream
            .context()
            .bind_to_thread()
            .context("bind CUDA context for odo_clear_stop_latch")?;
        let rc = unsafe {
            cudarc::driver::sys::cuMemsetD32Async(
                (done_ptr + DONE_STOP_LATCH_OFF as u64) as cudarc::driver::sys::CUdeviceptr,
                0u32,
                2usize,
                stream.cu_stream(),
            )
        };
        ensure!(
            rc == cudarc::driver::sys::CUresult::CUDA_SUCCESS,
            "cuMemsetD32Async(done + {DONE_STOP_LATCH_OFF}, 0, 2) failed: {rc:?}"
        );
    }
    if let Some(c) = ODO_CARRIER.get() {
        unsafe {
            std::ptr::write_volatile(c.ptr.add(ODO_STOP_LATCH), 0u64);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
    }
    Ok(())
}

/// Return the device-mapped UVA pointer to the decode odometer carrier (`aux`),
/// or `0` if the carrier has not been allocated.
pub fn odo_carrier_dev_ptr() -> u64 {
    ODO_CARRIER.get().map_or(0, |c| c.ptr as u64)
}

/// Device-mapped pinned ring control block (`384 B` = `48 u64`) for Mode A `Q = 4`
/// pipelined decode (`fused_compose` + `fused_step_advance`).
/// Word map (`RING_CTL_WORDS = 48`):
/// - `0..8`:   `16 x u32` token ring (`RING_CAP = 16`)
/// - `8..24`:  `16 x u64` step sequence numbers
/// - `24`:     `step_idx`
/// - `25`:     `stop` request flag (written by host or `fused_step_advance`)
/// - `26`:     `cslot`
/// - `27..30`: DFlash2 draft pointers & window cap
/// - `31`:     `eos_pair` (`248044 | (248046 << 32)`)
/// - `32`: `RING_CTL_AUX_PTR` — device UVA of decode odometer carrier (`aux`) so
///   `fused_step_advance` mirrors `aux[ODO_STOP_LATCH]` (`+56 B`) between graphs
/// - `33`: `RING_CTL_DONE_PTR` — Bank-0 GDDR7 `done_ptr()` so `fused_step_advance`
///   latches `[done + DONE_STOP_LATCH_OFF]` (`done[4]`, `+32 B`) between graphs
pub(crate) const RING_CAP: usize = 16;
pub(crate) const RING_CTL_WORDS: usize = 48;
/// Word 32 inside `DeviceRingCtl` (`ctl + 256 B`, strictly past word 31 `eos_pair`).
pub const RING_CTL_AUX_PTR: usize = 32;
/// Word 33 inside `DeviceRingCtl` (`ctl + 264 B`, immediately after `RING_CTL_AUX_PTR`).
pub const RING_CTL_DONE_PTR: usize = 33;
const _: () = assert!(
    RING_CTL_AUX_PTR == 32
        && RING_CTL_DONE_PTR == 33
        && RING_CTL_DONE_PTR < RING_CTL_WORDS,
    "RING_CTL_AUX_PTR (32) and RING_CTL_DONE_PTR (33) must sit past word 31 eos_pair inside RING_CTL_WORDS = 48"
);

pub(crate) struct DeviceRingCtl {
    _pin: PinnedHostSlice<u64>,
    pub ptr: *mut u64,
}
unsafe impl Sync for DeviceRingCtl {}
unsafe impl Send for DeviceRingCtl {}

impl DeviceRingCtl {
    pub(crate) fn alloc(stream: &Arc<CudaStream>) -> Result<Self> {
        let mut pin = unsafe {
            stream
                .context()
                .alloc_pinned_with_flags::<u64>(
                    RING_CTL_WORDS,
                    cudarc::driver::sys::CU_MEMHOSTALLOC_DEVICEMAP,
                )
        }
        .context("alloc DeviceRingCtl (384 B, device-mapped pinned)")?;
        let ptr = pin.as_mut_ptr().context("map DeviceRingCtl")?;
        unsafe { std::ptr::write_bytes(ptr, 0, RING_CTL_WORDS) };
        Ok(Self { _pin: pin, ptr })
    }

    #[inline]
    pub(crate) unsafe fn init_for_request(
        &self,
        cslot: usize,
        d_draft_ids: u64,
        d_block_ids_i32: u64,
        d_draft_meta: u64,
        draft_win_cap: usize,
        done_ptr: u64,
    ) {
        unsafe {
            std::ptr::write_bytes(self.ptr, 0, RING_CTL_WORDS);
            std::ptr::write_volatile(self.ptr.add(26), cslot as u64);
            std::ptr::write_volatile(self.ptr.add(27), d_draft_ids);
            std::ptr::write_volatile(self.ptr.add(28), d_block_ids_i32);
            std::ptr::write_volatile(self.ptr.add(29), d_draft_meta);
            std::ptr::write_volatile(self.ptr.add(30), draft_win_cap as u64);
            std::ptr::write_volatile(
                self.ptr.add(31),
                (248044u64) | (248046u64 << 32),
            );
            std::ptr::write_volatile(
                self.ptr.add(RING_CTL_AUX_PTR),
                odo_carrier_dev_ptr(),
            );
            std::ptr::write_volatile(
                self.ptr.add(RING_CTL_DONE_PTR),
                done_ptr,
            );
        }
    }
}

/// How many times a torn window is re-read before it is reported (see
/// [`odo_read`]).
const ODO_READ_TRIES: usize = 3;

impl OdoWords {
    fn nothing() -> Self {
        Self { launches: 0, done0: 0, n_bound: 0, consistent: false }
    }
}

/// L5 as a predicate: `done0 == launches * n_bound * FUSED_INC`, exact, with no
/// wrap-around. A saturating multiply is not a law, so the products are checked
/// for overflow instead of being allowed to wrap into agreement.
fn done0_law(done0: u64, launches: u64, n_bound: u64, inc: u64) -> bool {
    match n_bound.checked_mul(inc).and_then(|per_launch| launches.checked_mul(per_launch)) {
        Some(total) => total == done0,
        None => false,
    }
}

// ---- H4: the `WE1A` producer (WE-F1-ALL.md §4 H4, §4.1 map, §5 dump shape) -------
//
// H4 is the read side of the whole thing: without it the bank exists, the device
// stamps it, and NOBODY can look. The record prices the read at one D2H of the
// whole `done` allocation plus the epoch line and names the target format byte
// for byte — the `struct.Struct("<4sBBHIIQQIIQQ" + "I"*8)` at
// `tools/we_f1_all.py:156` is the authority and [`WE1A_BYTES`] is its length.
// The bytes below are little-endian and unpadded, exactly as `<` spells that in
// Python: a `u32` at offset 8, a `u64` at 16, eight `u32` geometry words at
// 56..88. Field order is `tools/we_f1_all.py:281`'s own unpack tuple, and the
// geometry order is `GEOM_FIELDS` at `:158` — both mirrored, both asserted.
pub(crate) const WE1A_MAGIC: &[u8; 4] = b"WE1A";
/// v2, the only version that carries the §4.1 geometry block — the reason the
/// reader grades H1/H3/H5 at all (`we_f1_all.py:571` "a truncated bank cannot
/// testify", `:608` "no geometry block ... ungraded FAIL").
const WE1A_VERSION: u8 = 2;
/// The three flags of `we_f1_all.py:165-167`: the dump carries the per-port
/// refusal words, the per-port work words, and the v2 geometry block.
const WE1A_F_REFUSE: u8 = 1;
const WE1A_F_WORK: u8 = 2;
const WE1A_F_GEOM: u8 = 4;
/// All three. The port regions are carried as the DEVICE holds them, which today
/// is zeros: H3's stamps live in the stage bodies (`kernels/fused_st_*.rs`, not
/// this row), so the regions exist and are empty, and the reader's
/// `we_f1_all_work` / `we_f1_all_ports` keep FAILing while that is true. Claiming
/// the flags would be a lie about the allocation, not about execution — the
/// execution claim is what `we_f1_all_h3` prices, and it is a bank-half claim.
const WE1A_FLAGS: u8 = WE1A_F_GEOM | WE1A_F_WORK | WE1A_F_REFUSE;
/// `HDR2.size` = 56 B of scalars + 8 x u32 of geometry.
const WE1A_HDR_BYTES: usize = 56 + 8 * 4;
/// The dump's length, and the record's re-priced per-token cost: 88 + 1055*8 +
/// 96*4 + 96*4 = 9296 B (`WE-F1-ALL.md:126-129`, against the 16 B the two
/// `slice(0..1)` reads in `native_engine.rs`'s engage block cost today).
pub(crate) const WE1A_BYTES: usize =
    WE1A_HDR_BYTES + 8 * PART_SLOTS + 4 * PART_WORK_WORDS + 4 * PART_REFUSE_WORDS;
/// Where the dump goes: `WE_F1_ALL_DUMP`, the same env the two readers name
/// (`tools/we_f1_all.py:99`, `tools/exec_census.py:487`), with a `/tmp` default
/// so a boot that set `AKS_FUSED_ENGAGE` but forgot the path still produces an
/// artefact a reader can be pointed at.
const WE1A_DEFAULT_PATH: &str = "/tmp/aksie_we1a.bin";

const _: () = assert!(WE1A_HDR_BYTES == 88, "we_f1_all.py HDR2.size");
const _: () = assert!(
    WE1A_BYTES - WE1A_HDR_BYTES
        == 8 * PART_SLOTS + 4 * PART_WORK_WORDS + 4 * PART_REFUSE_WORDS,
    "the dump payload is the geometry of the bank: one u64 per slot, one u32 per work/refuse word");
/// The bank is `DONE_ALLOC_WORDS` u64 = 10 240 B allocated, of which the dump
/// carries 9 296 B: the 32 odometer/grp words of the two `done` banks and the
/// 1-word visit padding stay in the device because the format has no field for
/// them, and the geometry block names the allocation instead.
const _: () = assert!(
    WE1A_BYTES <= DONE_ALLOC_WORDS * 8,
    "the dump is a projection of the bank"
);

// Layout invariants, checked at compile time rather than at runtime. The blob
// geometry is frozen in CONTRACT.md, so these are gates on the file, not notes.
const _: () = assert!(ARG_STRIDE == 64 && D_BASE == 64 && D_MAX == 96);
const _: () = assert!(BLOB_WORDS == 6144, "the one blob is D_MAX*ARG_STRIDE words");
const _: () = assert!(BLOB_BYTES == 49152, "6144 u64 words are 49152 bytes");
const _: () = assert!(BLOB_BYTES == 48 * 1024, "and that is 48 KiB, exactly");
const _: () = assert!(BASE_REGION_WORDS == 4096, "base region is [0, 4096)");
const _: () = assert!(
    DRAFTER_REGION_WORDS == 2048,
    "drafter region is [4096, 6144)"
);
const _: () = assert!(
    BASE_REGION_WORDS + DRAFTER_REGION_WORDS == BLOB_WORDS,
    "the two regions tile the blob with no gap and no overlap"
);
const _: () = assert!(
    S_MAX <= D_BASE,
    "no base window reaches into the drafter region"
);
const _: () = assert!(
    S_MAX * ARG_STRIDE == crate::fused_args_attn::BLOB_WORDS,
    "the live base windows are exactly what the attention half declares"
);
const _: () = assert!(
    BASE_REGION_WORDS == crate::fused_args_attn::BASE_REGION_WORDS,
    "and its word for the region boundary is this file's"
);
const _: () = assert!((FUSED_CTAS as usize).is_multiple_of(FOLD) && FUSED_INC == 47);
const _: () = assert!(STAGE_GROUPS >= FUSED_CTAS as usize / FOLD);
const _: () = assert!(A_NBOUND < BASE_REGION_WORDS && ROUTER_BASE == 1024);
const _: () = assert!(
    PER_TOKEN_LO == 1287 && PER_TOKEN_HI == 1292,
    "the five sampler words are the window the head stamper stamps"
);
const _: () = assert!(
    win_lo(D_MAX - 1) + ARG_STRIDE == BASE_REGION_WORDS + DRAFTER_REGION_WORDS,
    "the last drafter window ends exactly at the end of the blob"
);

/// Boundary arithmetic of the decode program, verbatim from
/// `rustgpu/src/kernels/fused.rs:542 n_bound_decode`: one boundary per stage
/// execution, i.e. 1 embed + `BPL_DECODE` per layer + layer 1's PLE block (only
/// when there is more than one layer) + the head tail, and `BPL_DECODE = 20`
/// already contains the MoE router's two internal barriers.
///
/// This is the only host copy of the formula in this file — the local variant
/// it replaces counted 17 stage boundaries per layer and 7 fixed extras, so it
/// under-stated the frozen CONTRACT.md number. The kernel argument and the
/// `A_NBOUND` slot baked for the router are this one value, so a launch and the
/// blob cannot disagree about boundary index arithmetic; the const asserts below
/// tie this file to the FFN builder's own triple, and
/// `tests::header_agrees_with_the_formula` ties all of them to this header.
pub(crate) const fn n_bound_decode(n_layers: u32) -> u32 {
    crate::fused_profile::n_bound_decode(n_layers)
}

/// `n_bound_decode`'s terms, read from the one host authority (`crate::fused_profile`).
const BPL_DECODE: u32 = crate::fused_profile::BPL_DECODE;
const PLE_STAGES: u32 = crate::fused_profile::PLE_STAGES;
const TAIL_STAGES: u32 = crate::fused_profile::TAIL_STAGES;

/// The served Phase 3 value for 48 layers: `790`.
pub(crate) const N_BOUND_DECODE_48: u32 = n_bound_decode(48);
/// Canonical alias for base decode boundary count (`N_BOUND_BASE`).
pub(crate) const N_BOUND_BASE: u32 = crate::fused_profile::N_BOUND_BASE;
const _: () = assert!(
    N_BOUND_DECODE_48 == crate::fused_profile::N_BOUND,
    "the host walk and the profile base count are one number"
);
const _: () = assert!(N_BOUND_BASE == crate::fused_profile::N_BOUND);
const _: () = assert!(BPL_DECODE == crate::fused_args_ffn::FUSED_BPL as u32);
const _: () = assert!(PLE_STAGES == crate::fused_args_ffn::FUSED_PLE_STAGES as u32);
const _: () = assert!(TAIL_STAGES == crate::fused_args_ffn::FUSED_TAIL_STAGES as u32);
const _: () = assert!(N_BOUND_DECODE_48 == crate::fused_args_ffn::FUSED_N_BOUND as u32);
const _: () = assert!(N_BOUND_DECODE_48 == crate::fused_args_ffn::FUSED_N_BOUND_BODY as u32);
const _: () = assert!(
    N_BOUND_DECODE_48 == crate::fused_args_ffn::FUSED_N_BOUND_FUSED_RS as u32,
    "and with the FFN half's own mirror of the rustgpu formula"
);

/// First slot of stage `sid`'s window.
#[inline(always)]
const fn win_lo(sid: usize) -> usize {
    sid * ARG_STRIDE
}
/// One past the last slot of stage `sid`'s window.
#[inline(always)]
const fn win_hi(sid: usize) -> usize {
    win_lo(sid) + ARG_STRIDE
}
/// The stage that owns slot `i`.
#[inline(always)]
const fn sid_of(i: usize) -> usize {
    i / ARG_STRIDE
}
/// Is `i` inside stage `sid`'s window (the assertion every table word proves)?
#[inline(always)]
const fn in_window(i: usize, sid: usize) -> bool {
    i >= win_lo(sid) && i < win_hi(sid)
}
/// Which region owns slot `i`: `"base"` below 4096, `"drafter"` above.
#[inline(always)]
const fn region_of(i: usize) -> &'static str {
    if i < BASE_REGION_WORDS {
        "base"
    } else {
        "drafter"
    }
}
/// The slots a per-token stamp may write: the five sampler words inside SID 20
/// (`stamp_fused_args_head_token`) plus EVERY per-round drafter word
/// [`crate::fused_args_draft::is_draft_stamp_word`] recognises (the canonical
/// 56..63 mirror of each wired window and that window's kernel-positioned
/// stamps from `KERNEL_STAMPS`).
///
/// The drafter half is asked of ITS OWN module on purpose: which words
/// `stamp_draft_token` writes is a property of the kernel bodies it mirrors, and
/// a second literal list here would be a second source of truth that drifts.
/// `pub(crate)` because the draft module's round-trip test asserts the two
/// lists agree word for word.
#[inline(always)]
pub(crate) const fn is_per_token_slot(i: usize) -> bool {
    (i >= PER_TOKEN_LO && i < PER_TOKEN_HI)
        || crate::fused_args_draft::is_draft_stamp_word(i)
}

/// Per-session base-region pointer slots that `stamp_token` rebinds when
/// `model.mega_si` changes sessions:
///   - 384:  S_GDN_CONV + 0 (`sess[si].hist`)
///   - 448:  S_GDN_HIST + 0 (`sess[si].hist`)
///   - 579:  S_GDN_STEP + 3 (`sess[si].gdn`)
///   - 1601: S_PLE_CONV + 1 (`sess[si].ple`)
#[inline(always)]
pub(crate) const fn is_per_session_base_slot(i: usize) -> bool {
    matches!(i, 384 | 448 | 579 | 1601)
}

/// Per-step GPU grammar bitmask pointer slots (`L6-G1`, `fused_args_tail.rs:1113-1138`):
///   - 1330: `S_SAMPLE + 50` (`M=1` decode bitmask `u32[7760]`)
///   - 1331: `S_SAMPLE + 51` (`M<=8` verify strided bitmask `u32[VERIFY_W][7760]`)
///   - 5965: `BATCH_META_SID + 13` (`M<=16` batch strided bitmask `u32[M_max][7760]`)
#[inline(always)]
pub(crate) const fn is_per_step_grammar_slot(i: usize) -> bool {
    matches!(i, 1330 | 1331 | 5965)
}

/// Wave-7 per-step GPU top-K / top-P / min-P sampler filter & scratch logits slots:
///   - 1317: `S_SAMPLE + 37` (`V_SM_LOGITS_OUT` verify `[VERIFY_W, VOCAB]` logits scratch)
///   - 1332..=1335: `S_SAMPLE + 52..=55` (`SM_LOGITS_SCRATCH`, `SM_TOPK`, `SM_TOPP`, `SM_MINP`)
///   - 1336..=1338: `S_SAMPLE + 56..=58` (`V_SM_TOPK`, `V_SM_TOPP`, `V_SM_MINP`)
///   - 5957: `BATCH_META_SID + 5` (`B_LOGITS_OUT_PTR` batch `[16, VOCAB]` logits scratch)
///   - 5969: `BATCH_META_SID + 17` (`B_MIN_P_BITS` batch `min_p` f32 bits)
#[inline(always)]
pub(crate) const fn is_per_step_sampler_filter_slot(i: usize) -> bool {
    matches!(i, 1317 | 1332..=1338 | 5957 | 5969)
}

/// The whole blob, spelled once.
type WindowSpan = (usize, usize);
const FULL_BLOB: WindowSpan = (0, BLOB_WORDS);

/// K07 — is drafter window `sid` **body-free**: did `build` step (1)'s clear
/// leave its whole static operand half zero, so no producer installed operands
/// and the composed launch has nothing to run there?
///
/// The test is the static half `[0, S_BLOCK_LEN)` = slots 56 words below the
/// canonical per-round mirror, because that is exactly the span
/// `fill_fused_args_draft` and `bind_draft_weights` own: a window with a wired
/// body has at least one non-zero pointer or constant there, and a window whose
/// body is absent from this program is still all zeros.
#[inline(always)]
fn draft_window_is_body_free(blob: &[u64], sid: u32) -> bool {
    let lo = win_lo(sid as usize);
    blob[lo..lo + crate::fused_args_draft::S_BLOCK_LEN]
        .iter()
        .all(|&w| w == 0)
}

/// Zero-alloc restoration for body-free drafter windows in `stamp_token`:
/// `draft_window_is_body_free` has already verified `blob[lo..lo + S_BLOCK_LEN]` are
/// all zero, so clearing `[S_BLOCK_LEN..ARG_STRIDE)` and `kernel_stamps_for(sid)` offsets in
/// `[0..S_BLOCK_LEN)` restores the pre-stamp zero state identically without cloning `Vec<u64>`
/// or linearly scanning all 56 static offsets.
#[inline]
fn clear_stamped_body_free_window(blob: &mut [u64], sid: u32) {
    let lo = win_lo(sid as usize);
    let band_lo = lo + crate::fused_args_draft::S_BLOCK_LEN;
    blob[band_lo..lo + ARG_STRIDE].fill(0u64);
    for &(off, _) in crate::fused_args_draft::kernel_stamps_for(sid) {
        if off < crate::fused_args_draft::S_BLOCK_LEN {
            blob[lo + off] = 0;
        }
    }
}

/// Debug gate on the slot writes [`FusedArgs::build`] performs, and on the
/// window geometry they sit in. Compiled away in an optimised build (every
/// check below is a `debug_assert!`), but in a debug build it turns the three
/// claims the whole blob rests on into something that fails at the first bad
/// write instead of as a NULL dereference on the device:
///
/// * **Every write stays inside the frozen blob.** Each index is below
///   [`BLOB_WORDS`] (6144) and below `blob.len()` — the mirror the builders see
///   is the same 48 KiB one, never a short copy of it — inside the window of
///   the SID that owns it, below [`S_MAX`] so no base write can reach the
///   drafter region `[4096, 6144)` that wave D owns, and inside SID 16's router
///   block only where the FFN half also writes (the documented
///   last-write-wins overlap, ARGS-SLOT-MAP §4 C2).
/// * **Stage windows cannot collide.** The `ARG_STRIDE`-spaced windows of all
///   `D_MAX` ids abut exactly, tile `[0, 6144)` with no gap and no overlap, and
///   no two writes in [`ORCHESTRATOR_WRITES`] name the same slot.
/// * **Ownership is WORD-exact where two producers genuinely share one window.**
///   [`assert_word_claims`] expands [`word_claims`] to absolute words: every
///   word of the drafter region has at least one declared producer, and no word
///   has two unless the pair is admitted by [`SHARED_WORD_CLAIMS`] for that
///   window or by the declared slice-42 band double-writes in
///   `fused_args_draft_weights::HOST42_MOVES_OUT`. A window-level tag cannot see
///   a word-level conflict (the blanket drafter tag used to hide id 95's slab
///   and ids 92..94's non-producer); this pass can.
#[track_caller]
fn assert_slot_discipline(blob: &[u64]) {
    // The mirror handed to the builders is the WHOLE frozen blob or nothing.
    // This is the check that catches the resize regression itself: a short
    // mirror silently leaves the windows past its end — stage 36's
    // `[win_lo(36), win_hi(36))` and every drafter window — unread by any
    // builder and NULL on the device, because `Ctx::a64` has no bound check.
    assert_eq!(
        blob.len(),
        BLOB_WORDS,
        "the fused args mirror is {} words, but the frozen blob is {BLOB_WORDS} \
         (D_MAX*ARG_STRIDE = 48 KiB): a short mirror leaves every window past its end NULL",
        blob.len()
    );
    for &(sid, slot, what) in ORCHESTRATOR_WRITES
        .iter()
        .chain(ORCHESTRATOR_PREFILL_WRITES.iter())
    {
        debug_assert!(
            slot < BLOB_WORDS,
            "fused args write {what} at slot {slot} is outside the frozen blob [0, {BLOB_WORDS})"
        );
        debug_assert!(
            slot < blob.len(),
            "fused args write {what} at slot {slot} is past the {blob_len}-word mirror it was \
             handed — the mirror must be the whole {BLOB_WORDS}-word blob",
            blob_len = blob.len()
        );
        debug_assert!(
            in_window(slot, sid),
            "fused args write {what} at slot {slot} leaves SID {sid}'s window [{}, {})",
            win_lo(sid),
            win_hi(sid)
        );
        // THREE write classes, WAVE11-P1/PF02 item 1. This gate used to say a
        // base write must be `sid < S_MAX`, which made every prefill window
        // un-writable and the `[S_MAX, D_BASE)` band unreachable from the host:
        //   base     `sid < S_MAX`         — the decode program's windows;
        //   prefill  `[S_MAX, D_BASE)`      — the `fused_prefill` band, legal ONLY
        //                                    on a word PREFILL_WORD_CLAIMS names;
        //   drafter  `[D_BASE, D_MAX)`      — wave D's; this file never writes one.
        // The build-time text below names the LAW, not just the number, which is
        // what item 1 asks for.
        if is_prefill_sid(sid) {
            debug_assert!(
                region_of(slot) == "base",
                "LAW: a prefill-band write must stay inside the BASE region \
                 [0, {BASE_REGION_WORDS}) — the band [{P_FIRST}, {P_LAST}] is 27 windows of \
                 the frozen blob and reaches no drafter word. fused args prefill write {what} \
                 at slot {slot} (SID {sid}) does not."
            );
            debug_assert!(
                prefill_word_claim(sid, slot - win_lo(sid)).is_some(),
                "LAW: B11, every word of the blob needs a DECLARED producer. fused args prefill \
                 write {what} at slot {slot} is window SID {sid} word {} — not in \
                 PREFILL_WORD_CLAIMS, which lists the {} words of the band that have a declared \
                 producer: the four this file writes at build (the counter overlay and launch \
                 total, window 58 words 0..=3) plus every word a family fill stamps per chunk \
                 that this file can cite a read site for (window 37 words 0..=3 for embed, \
                 38.7 for PLE, 47.0/1/2/3/4/8/9/10/11/12 for GDN, 48.0..=1 for QSA, \
                 58.6/8/10/15..=22 for the router, 61.0/61.3 for gate-up, 62.0/3/5 for \
                 quant-shared). A word with NO producer here may only ever reach the device \
                 as build step (1) cleared it; a band word a fill stamps that is NOT here is \
                 the word-level gap WAVE13 ARGS-SEAM reports, not a licence to write it. Blob word 3716 (SID 58 word 4) is NOT claimed here: WAVE12 F3 retires `A_PRE_LAYER_TABLE`, and the device reads that word as the router's own `P_K0` layer-0 boundary count, which `fused_args_moe` claims in its own file.",
                slot - win_lo(sid),
                PREFILL_WORD_CLAIMS.len()
            );
        } else if sid < S_MAX {
            debug_assert!(
                sid < S_MAX && region_of(slot) == "base",
                "fused args write {what} at slot {slot} (SID {sid}) reaches the drafter region \
                 [{BASE_REGION_WORDS}, {BLOB_WORDS}), which wave D owns"
            );
            debug_assert!(
                (ROUTER_BASE..=A_NBOUND).contains(&slot),
                "LAW: one window, one producer (B11) — SID {S_MOE_ROUTER} is the one base \
                 window this file may touch outside the prefill band, and only for its four \
                 counter words [{ROUTER_BASE}, {}): fused args write {what} at slot {slot} is \
                 outside it",
                A_NBOUND + 1
            );
        } else {
            debug_assert!(
                false,
                "LAW: the three write classes are base `sid < {S_MAX}`, prefill \
                 [{P_FIRST}, {P_LAST}] and drafter [{D_BASE}, {D_MAX}) — SID {sid} is a drafter \
                 window, and fused args write {what} at slot {slot} reaches it from this file, \
                 which owns none of wave D's operands"
            );
        }
        debug_assert!(
            !is_per_token_slot(slot),
            "fused args write {what} at slot {slot} is a per-token sampler word"
        );
    }
    let mut seen: Vec<usize> = Vec::new();
    for &(sid, slot, what) in ORCHESTRATOR_WRITES
        .iter()
        .chain(ORCHESTRATOR_PREFILL_WRITES.iter())
    {
        let _ = sid;
        debug_assert!(
            !seen.contains(&slot),
            "two fused args writes name slot {slot} ({what}): one window cannot hold two \
             different operands"
        );
        seen.push(slot);
    }
    for sid in 0..D_MAX {
        debug_assert!(
            win_lo(sid) < BLOB_WORDS && win_hi(sid) <= BLOB_WORDS,
            "SID {sid}'s window [{}, {}) is not inside the blob [0, {BLOB_WORDS})",
            win_lo(sid),
            win_hi(sid)
        );
        debug_assert!(
            sid_of(win_lo(sid)) == sid && sid_of(win_hi(sid) - 1) == sid,
            "SID {sid}'s window holds another stage's ids — windows overlap"
        );
        if sid + 1 < D_MAX {
            debug_assert!(
                win_hi(sid) == win_lo(sid + 1),
                "SID {sid}'s window ends at {end}, but SID {next} starts at {next_lo}: windows \
                 must abut, not overlap or leave a gap",
                end = win_hi(sid),
                next = sid + 1,
                next_lo = win_lo(sid + 1)
            );
        }
    }
    debug_assert_eq!(
        win_hi(D_MAX - 1),
        BLOB_WORDS,
        "the blob is not a whole number of stage windows"
    );
    debug_assert!(
        win_hi(S_MAX - 1) <= blob.len(),
        "the newest base window [{}, {}) is past the {}-word mirror: `S_QUANT_SHARED`'s slots \
         would never be uploaded and the stage reads NULL",
        win_lo(S_MAX - 1),
        win_hi(S_MAX - 1),
        blob.len()
    );
    const {
        assert!(
            S_MAX * ARG_STRIDE <= BASE_REGION_WORDS,
            "the live base windows reach the drafter region"
        );
    }
    // --- one producer per window -------------------------------------------
    // The declaration in [`WINDOW_OWNERS`] is the authority; a window nobody
    // claims is a stage that reads garbage (stage 36 before this slice landed),
    // and a window two entries claim is a stage whose value depends on the
    // order `build` happens to run in.
    for sid in 0..D_MAX {
        let owner = owner_of(sid);
        debug_assert!(
            owner != "<two producers>",
            "window SID {sid} [{}, {}) is claimed by two WINDOW_OWNERS entries: one window \
             cannot hold two operands",
            win_lo(sid),
            win_hi(sid)
        );
        debug_assert!(
            owner != "<unowned>",
            "window SID {sid} [{}, {}) has no declared producer: stage {sid} would read the \
             zeros step 1 of build left, which is the SID 36 defect",
            win_lo(sid),
            win_hi(sid)
        );
        debug_assert!(
            win_hi(sid) <= blob.len(),
            "SID {sid}'s window ends past the {}-word mirror it was handed",
            blob.len()
        );
    }
    debug_assert_eq!(
        owner_of(ORCHESTRATOR_OVERLAY_ON),
        P_MOE,
        "this file's four counter words overlay SID {ORCHESTRATOR_OVERLAY_ON}, whose owner \
         must be the MoE fill"
    );
    // A wave-1 builder may still write a window owned by a fill module only
    // while it appears in [`WAVE1_TRANSITIONAL_DUPES`], and only for the
    // windows that entry names. Slices 9/10/11 delete entries as they delegate.
    for (builder, owner, sids) in WAVE1_TRANSITIONAL_DUPES.iter() {
        let declared = windows_of(owner);
        for sid in sids.iter() {
            debug_assert!(
                declared.contains(sid),
                "{builder} duplicates window SID {sid}, which {owner} does not own: the dupe \
                 list names a window no producer claims"
            );
        }
    }
    let mut dupe_windows: Vec<usize> = Vec::new();
    for (_, _, sids) in WAVE1_TRANSITIONAL_DUPES.iter() {
        for sid in sids.iter() {
            debug_assert!(
                !dupe_windows.contains(sid),
                "window SID {sid} is duplicated by two wave-1 builders: the blob's value for \
                 it depends on build order"
            );
            dupe_windows.push(*sid);
        }
    }
    // --- word-level ownership ----------------------------------------------
    // The loop above can only say "one entry owns this window"; a blanket
    // drafter tag therefore hid id 95's slab, ids 92..94's non-producer and the
    // weight band's second claim on a wired window. This pass reads no blob
    // values (it is what `tests::every_slot_write_stays_inside_the_frozen_blob`
    // exercises on an all-zero mirror) and fails on a word two producers claim
    // without an admission, or on a drafter word no producer claims at all.
    assert_word_claims();
    // W02, the behavioural half of the map: what is LEFT of `[2368, 4096)` after
    // the prefill band took its declared words is still reserve, so NOTHING may
    // have put a value there. A non-zero word is a producer that landed on the
    // band without declaring it in WINDOW_OWNERS + PREFILL_WORD_CLAIMS, and the
    // reserve then reaches the device carrying somebody's operand instead of the
    // zero build step (1) left. Debug-only, like every other check in this
    // function, so an optimised build is unchanged.
    if blob.len() == BLOB_WORDS {
        // WAVE11-P1 H1 deleted the bound assert that used to sit here: it tested
        // `word_is_unallocated(word)` in the same loop that `continue`s past every
        // word with a declared producer, so it was an implicit "the band declares
        // nothing" claim, and PF02 parking `A_PRE_W` at word 2369 was the first
        // honest change to break it. What replaces it is two-sided and each half
        // can fire: the skip must have a job (some word in the band declares a
        // prefill producer) and the zero law below must have a job (some word in
        // the band declares nothing). A scan whose split degenerates to one side
        // is a silent no-op, which is the failure this function exists to catch.
        let mut declared = 0usize;
        for (word, &val) in blob
            .iter()
            .enumerate()
            .take(UNALLOCATED_LAST_WORD_PLUS)
            .skip(UNALLOCATED_FIRST_WORD)
        {
            if word_has_prefill_producer(word) {
                declared += 1;
                continue;
            }
            debug_assert!(
                val == 0,
                "unallocated word {word} (SID {}, inside the composed reserve [{}, {})) holds \
                 {val:#x}: no producer is declared for it, so only build step (1)'s zero may \
                 reach it. A slice that means to write the reserve (COMPOSE.md S5's \
                 `stamp_composed_n_bound`) declares its id in WINDOW_OWNERS and moves \
                 UNALLOCATED_FIRST_WORD in the SAME change.",
                sid_of(word),
                UNALLOCATED_FIRST_WORD,
                UNALLOCATED_LAST_WORD_PLUS,
            );
        }
        let band = UNALLOCATED_LAST_WORD_PLUS - UNALLOCATED_FIRST_WORD;
        debug_assert!(
            declared > 0,
            "the reserve scan [{}, {}) skipped ZERO declared prefill words: \
             `word_has_prefill_producer` is dead against this band, so either \
             PREFILL_WORD_CLAIMS lost its [37, 64) entries or \
             UNALLOCATED_FIRST_WORD moved past them -- either way the `continue` \
             above is decoration and the ownership map and the blob no longer \
             agree.",
            UNALLOCATED_FIRST_WORD,
            UNALLOCATED_LAST_WORD_PLUS
        );
        debug_assert!(
            declared < band,
            "the reserve scan [{}, {}) declared EVERY word it scans: the zero law \
             above is unreachable, so the band holds no reserve and a non-zero \
             write there would pass silently.",
            UNALLOCATED_FIRST_WORD,
            UNALLOCATED_LAST_WORD_PLUS
        );
    }
}

/// The only slots this file writes, as `(owning SID, absolute slot, name)`.
/// Every one of them is a router counter word in SID 16's window; all other
/// windows belong to the stage builders. [`assert_slot_discipline`]
/// is the debug gate over this list.
const ORCHESTRATOR_WRITES: [(usize, usize, &str); 4] = [
    (S_MOE_ROUTER, A_DONE, "A_DONE"),
    (S_MOE_ROUTER, A_GRP, "A_GRP"),
    (S_MOE_ROUTER, A_EPOCH, "A_EPOCH"),
    (S_MOE_ROUTER, A_NBOUND, "A_NBOUND"),
];

// ---------------------------------------------------------------------------
// Ownership: exactly one producer per WORD where a window is shared, and
// exactly one entry per drafter id.
//
// Wave 1 left four windows with two live writers (`fused_args_head` and
// `fused_args_ple` both filling 1344..1664 — the first half of that pair is
// gone: head's stores were deleted at `fused_args_head.rs:834-840` and ple's
// fill is the only producer now that `native_engine.rs` installs the operand
// set, `fused_args_ffn` duplicating the hc
// block, `fused_args_attn` filling gdn/qsa windows inline) and one window with
// NO writer at all: stage 36's `[win_lo(S_QUANT_SHARED), win_hi(S_QUANT_SHARED))`,
// which stage 36's body reads as `A_X`/`A_A4`/`A_ASC`. The table below is the
// single-owner declaration this file now fills to;
// [`WAVE1_TRANSITIONAL_DUPES`] is the shrinking list of places where a wave-1
// builder still writes a window whose declared owner is a fill module, and
// [`assert_slot_discipline`] fails on any overlap that is not on that list.
//
// A window is not always one producer, though, and pretending otherwise hid two
// real facts: the drafter region's 32 windows are NOT one producer (ids 92..94
// have none, id 95's first four words are `native_engine.rs`'s slab, and inside
// every wired window the slice-12 weight band is a second, word-scoped writer),
// and SID 20 is written by three different functions that together own twelve
// different words. So ownership is DECLARED twice — [`WINDOW_OWNERS`] +
// [`DRAFT_WINDOW_OWNERS`] — and ANSWERED once: [`UNIFIED_SLOT_MAP`] folds both
// tables into one row per id (W02), and [`owner_of`] / [`windows_of`] read only
// that fold. [`word_claims`] still answers "who owns this word" — see
// [`assert_word_claims`].
// ---------------------------------------------------------------------------

/// `S_QUANT_SHARED` (`fused_args_moe.rs:142`) — the newest base id.
const S_QUANT_SHARED: usize = crate::fused_args_moe::S_QUANT_SHARED;

/// Producer labels, as they appear in [`WINDOW_OWNERS`],
/// [`DRAFT_WINDOW_OWNERS`] and the error text.
const P_GDN: &str = "fused_args_gdn::fill_fused_args_gdn";
const P_QSA: &str = "fused_args_qsa::fill_fused_args_qsa";
const P_HC: &str = "fused_args_hc::fill_fused_args_hc";
const P_MOE: &str = "fused_args_moe::fill_fused_args_moe";
const P_PLE: &str = "fused_args_ple::fill_fused_args_ple";
const P_TAIL: &str = "fused_args_tail::fill_fused_args_tail";
const P_ATTN: &str = "NativeEngine::build_fused_args_attn (table words only)";
const P_FFN: &str = "NativeEngine::build_fused_args_ffn";
const P_HEAD: &str = "NativeModel::build_fused_args_head_static";
/// The drafter mirror producer's NAMESPACE: `fill_fused_args_draft` is ONE
/// function, but it does not own all 32 drafter windows, so it is never used as
/// a window label on its own — [`draft_owner`] spells the id into the label.
/// Kept as a prefix so [`FusedArgs::report_producers`] can still match the
/// producer that actually ran (`fill_drafter_regions` pushes this string).
const P_DRAFT: &str = "fused_args_draft::fill_fused_args_draft";
const P_CLEARED: &str = "(no producer: cleared by build step 1)";
/// The slice-12 weight band: a second, WORD-scoped producer inside a wired
/// drafter window. Never a window label — `bind_draft_weights` writes band
/// slots and nothing else.
const P_DRAFTW: &str = "fused_args_draft_weights::bind_draft_weights (weight band words)";
/// Ids above `D_LAST_WIRED` but below the slab id: free headroom in `fused.rs`'s
/// id map. `fill_fused_args_draft`'s zero loop stops at `DRAFT_WRITTEN_HI` =
/// `(D_LAST_WIRED+1)*64`, so NOTHING binds these windows and they reach the
/// device as the zeros build step 1 left. Declared as a label so a future slice
/// that does find a producer for one of them trips the word gate instead of
/// quietly sharing the window.
const P_DRAFT_UNWIRED: &str = "(no drafter producer: free headroom above D_LAST_WIRED)";
/// The slab id's first four words: the draft-out pointer plus the draft counter
/// bank, mirrored by `native_engine.rs`'s `FusedDraftSide::window_writes()`
/// (through `fill_fused_draft_windows`, never by `build`).
const P_DRAFT_OUT: &str = "NativeEngine::fill_fused_draft_windows (draft-out slab + bank words)";
/// The five per-token sampler words of SID 20. Not a fill: the only LIVE writer
/// of `1287..1292` after `build` is `stamp_fused_args_head_token`, and the
/// fills merely zero those words, which is a hand-off and not an operand claim.
const P_HEAD_STAMP: &str = "NativeModel::stamp_fused_args_head_token (per-token sampler words)";
/// This file's own four counter words in SID 16 — the documented
/// last-write-wins overlay, now visible at word level.
const P_ORCH: &str = "fused_args::build (router counter overlay)";

/// `D_LAST_WIRED` (`fused_args_draft.rs:173`) — the last drafter id
/// `fill_fused_args_draft` writes; `(D_LAST_WIRED+1)*64 = DRAFT_WRITTEN_HI`.
const D_LAST_WIRED: usize = crate::fused_args_draft::D_LAST_WIRED as usize;
const _: () = assert!(
    (D_LAST_WIRED + 1) * ARG_STRIDE == crate::fused_args_draft::DRAFT_WRITTEN_HI,
    "the last wired drafter id must end exactly where the fill's zero loop does"
);
/// The drafter id that is not a stage at all: the draft-out slab window
/// (`spec_proposal::FUSED_DRAFT_OUT_SID`), which the weight module independently
/// calls `D_DRAFT_OUT_SID`.
const D_DRAFT_OUT_SID: usize = crate::spec_proposal::FUSED_DRAFT_OUT_SID;
/// The slab words `native_engine.rs` mirrors into that window:
/// `FUSED_DRAFT_OUT_SLOT..+3` (slab, done, grp, epoch) — the four entries
/// `FusedDraftSide::window_writes()` returns.
const D_DRAFT_OUT_WORDS: usize = 4;
const _: () = assert!(
    D_DRAFT_OUT_SID == crate::fused_args_draft_weights::D_DRAFT_OUT_SID
        && D_DRAFT_OUT_SID == D_MAX - 1,
    "the slab is the last drafter window, and both modules agree on which one"
);
const _: () = assert!(
    crate::spec_proposal::FUSED_DRAFT_OUT_SLOT == D_DRAFT_OUT_SID * ARG_STRIDE
        && D_DRAFT_OUT_WORDS < ARG_STRIDE,
    "the four mirrored slab words are a prefix of that window, not a run past its end"
);

/// One owner label PER drafter id, indexed by `sid - D_BASE`, so the 32 windows
/// cannot be described by one blanket tag: id 70's mirror and id 71's mirror are
/// different producers in this file's eyes, and the ids above `D_LAST_WIRED` are
/// not the fill's at all. `fill_drafter_regions` still reports the namespace
/// [`P_DRAFT`], which is why the wired labels all start with it.
const DRAFT_WINDOW_OWNERS: [&str; D_MAX - D_BASE] = [
    "fused_args_draft::fill_fused_args_draft[id 64]",
    P_DRAFT_UNWIRED, // 65 retired
    P_DRAFT_UNWIRED, // 66 retired NVFP4
    "fused_args_draft::fill_fused_args_draft[id 67]",
    "fused_args_draft::fill_fused_args_draft[id 68]",
    "fused_args_draft::fill_fused_args_draft[id 69]",
    P_DRAFT_UNWIRED, // 70 retired NVFP4
    P_DRAFT_UNWIRED, // 71 retired NVFP4
    P_DRAFT_UNWIRED, // 72 retired eager
    "fused_args_draft::fill_fused_args_draft[id 73]",
    P_DRAFT_UNWIRED, // 74 retired eager
    "fused_args_draft::fill_fused_args_draft[id 75]",
    P_DRAFT_UNWIRED, // 76 retired NVFP4
    "fused_args_draft::fill_fused_args_draft[id 77]",
    P_DRAFT_UNWIRED, // 78 retired NVFP4
    "fused_args_draft::fill_fused_args_draft[id 79]",
    P_DRAFT_UNWIRED, // 80 retired NVFP4
    "fused_args_draft::fill_fused_args_draft[id 81]",
    P_DRAFT_UNWIRED, // 82 retired eager
    "fused_args_draft::fill_fused_args_draft[id 83]",
    P_DRAFT_UNWIRED, // 84 retired eager
    "fused_args_draft::fill_fused_args_draft[id 85]",
    P_DRAFT_UNWIRED, // 86 retired NVFP4
    "fused_args_draft::fill_fused_args_draft[id 87]",
    "fused_args_draft::fill_fused_args_draft[id 88]",
    "fused_args_draft::fill_fused_args_draft[id 89]",
    "fused_args_draft::fill_fused_args_draft[id 90]",
    "fused_args_draft::fill_fused_args_draft[id 91]",
    P_DRAFT_UNWIRED,
    P_DRAFT_UNWIRED,
    P_DRAFT_UNWIRED,
    P_DRAFT_OUT,
];
const _: () = assert!(DRAFT_WINDOW_OWNERS.len() == D_MAX - D_BASE);
/// The mirror producer of drafter window `sid`, by id.
const fn draft_owner(sid: usize) -> &'static str {
    assert!(sid >= D_BASE && sid < D_MAX, "not a drafter stage id");
    DRAFT_WINDOW_OWNERS[sid - D_BASE]
}
/// Does `sid`'s window have a mirror producer at all (the 16 live `DRAFT_IDS`,
/// not retired NVFP4/eager slots or the free-headroom tail)?
const fn drafter_id_is_wired(sid: usize) -> bool {
    sid >= D_BASE && sid <= D_LAST_WIRED && crate::fused_args_draft::is_wired_draft_sid(sid as u32)
}

// ---------------------------------------------------------------------------
// THE PREFILL BAND `[S_MAX, D_BASE)` = window ids 37..=63 (WAVE11-P1 / PF02).
//
// `fused.rs`'s own prose calls ids 37..63 "deliberately unallocated headroom",
// and BRIEF-P1 §2.4 freezes what that headroom is FOR: the 27 `P_*` stage ids of
// the w-row prefill program, one window each = 27 x 64 = 1,728 words of the
// frozen 6,144-word blob. `D_MAX`, `S_MAX`, `D_BASE` and `BLOB_WORDS` do not move
// (invariant B8); what moves is the WRITE CLASSIFICATION, which until this band
// had three illegal classes for a base write: below `S_MAX` only.
//
// The law this file now enforces is THREE classes, not one:
//   * base     — `sid < S_MAX`          : the 973-boundary decode program;
//   * prefill  — `S_MAX <= sid < D_BASE`: the `fused_prefill` program's windows,
//                legal for a write ONLY where `PREFILL_WORD_CLAIMS` declares the
//                word (invariant B11, "every word needs a declared producer");
//   * drafter  — `D_BASE <= sid < D_MAX`: wave D's, untouched here.
//
// B10 ("a new base SID must appear in fused.rs before the engine mirror
// compiles") is why the 27 ids below are a MIRROR with the same deliberate
// duplication the blob geometry already uses at the top of this file: PF01 owns
// `rustgpu/src/kernels/fused.rs` and publishes the `P_*` consts there; this file
// may not add them, so it names the same numbers and the `assert_slot_discipline`
// prefill class is the only thing that makes a word of the band writable. A
// stage id that exists here but not in `fused.rs` is a `## NEEDS-PF01` line, not
// a silent extra window.
// ---------------------------------------------------------------------------

/// First stage id of the prefill band (`P_FIRST`, `fused.rs` = `S_MAX` = 37).
pub(crate) const P_FIRST: usize = S_MAX;
/// Last stage id of the prefill band (`P_LAST`, `fused.rs` = `D_BASE - 1` = 63).
pub(crate) const P_LAST: usize = D_BASE - 1;
/// Windows in the band, and the words they are worth (27 / 1,728).
pub(crate) const P_COUNT: usize = D_BASE - S_MAX;
pub(crate) const PREFILL_BAND_WORDS: usize = P_COUNT * ARG_STRIDE;

// BRIEF-P1 §2.4's table, id by id, in id order.
pub(crate) const P_EMBED: usize = 37;
pub(crate) const P_PLE_GATHER: usize = 38;
pub(crate) const P_PLE_KEY: usize = 39;
pub(crate) const P_PLE_VALUE: usize = 40;
pub(crate) const P_PLE_GATE: usize = 41;
pub(crate) const P_PLE_CONV: usize = 42;
pub(crate) const P_QKV: usize = 43;
pub(crate) const P_GDN_CONV: usize = 44;
pub(crate) const P_GDN_HIST: usize = 45;
pub(crate) const P_GDN_L2: usize = 46;
pub(crate) const P_GDN_STEP: usize = 47;
pub(crate) const P_QSA_Q: usize = 48;
pub(crate) const P_QSA_KV: usize = 49;
pub(crate) const P_QSA_PREP: usize = 50;
pub(crate) const P_ATTN_PART: usize = 51;
pub(crate) const P_ATTN_MERGE: usize = 52;
pub(crate) const P_OUT_PROJ: usize = 53;
pub(crate) const P_HC_NORM: usize = 54;
pub(crate) const P_HC_DOWN: usize = 55;
pub(crate) const P_HC_UP: usize = 56;
pub(crate) const P_COMBINE: usize = 57;
pub(crate) const P_MOE_ROUTER: usize = 58;
pub(crate) const P_MOE_GU: usize = 59;
pub(crate) const P_MOE_DOWN: usize = 60;
pub(crate) const P_MOE_GATEUP: usize = 61;
pub(crate) const P_QUANT_SHARED: usize = 62;
pub(crate) const P_MOE_SHDOWN: usize = 63;

/// The whole band, in id order. `[P_FIRST, P_LAST]` with no gap and no
/// duplicate is asserted by [`PREFILL_SIDS_ABOVE_S_MAX`], [`PREFILL_SIDS_BELOW_D_BASE`]
/// and the const fold below, so this list cannot be one short without a build
/// error (which is what stops the band from being silently re-partitioned).
const PREFILL_SIDS: [usize; P_COUNT] = [
    P_EMBED, P_PLE_GATHER, P_PLE_KEY, P_PLE_VALUE, P_PLE_GATE, P_PLE_CONV, P_QKV, P_GDN_CONV,
    P_GDN_HIST, P_GDN_L2, P_GDN_STEP, P_QSA_Q, P_QSA_KV, P_QSA_PREP, P_ATTN_PART, P_ATTN_MERGE,
    P_OUT_PROJ, P_HC_NORM, P_HC_DOWN, P_HC_UP, P_COMBINE, P_MOE_ROUTER, P_MOE_GU, P_MOE_DOWN,
    P_MOE_GATEUP, P_QUANT_SHARED, P_MOE_SHDOWN,
];
const _: () = assert!(P_FIRST == 37 && P_LAST == 63 && P_COUNT == 27);
const _: () = assert!(PREFILL_BAND_WORDS == 1728, "the band is 27 windows of 64 words");
const _: () = assert!(P_FIRST >= S_MAX && P_LAST < D_BASE, "BRIEF-P1 §2.4: the band is [S_MAX, D_BASE)");
const _: () = assert!(win_lo(P_FIRST) == 2368 && win_hi(P_LAST) == BASE_REGION_WORDS,
    "the band tiles exactly the base headroom and reaches no drafter word");
/// Is `sid` one of the 27 prefill stage ids?
const fn is_prefill_sid(sid: usize) -> bool {
    sid >= P_FIRST && sid <= P_LAST
}

/// The frozen w-row width (`PRE_W`, `fused.rs`, published by PF01): rows past a
/// chunk's real length are masked, never skipped (BRIEF-P1 §2.3), so the width
/// is a compile-time constant and every extent below is derived from it. This
/// file may not read `fused.rs`, so it mirrors it — and refuses the prefill
/// launch against any other width (see [`install_fused_prefill_operands`]).
pub(crate) const PRE_W: u32 = 16;
/// Wide-`W` maximum prefill chunk width (`WIDE_W_ABI_CONTRACT.md` §2.2).
pub(crate) const PRE_W_MAX: u32 = 2048;

/// The prefill program's own boundary bill (BRIEF-P1 §2.3: a function of layers
/// ONLY, never of the chunk's real row count). It counts BOUNDARIES — the `bp!()`
/// calls the trunk walk actually executes — and not stages. Those are different
/// numbers, and the difference is the whole trap: §2.4's order names 13 stages
/// per layer (trunk 5 + `P_OUT_PROJ` + `P_HC_NORM/DOWN/UP` + `P_COMBINE` +
/// `P_MOE_ROUTER/GU/DOWN`), but the trunk carries 18 lead-side `bp!()`s and the
/// router executes 2 of its own inside its body, which is exactly the split the
/// device publishes as `PRE_B_PER_LAYER + ROUTER_INTERNAL == BPL_DECODE`
/// (`rustgpu/src/kernels/fused.rs`, PF01) — 18 + 2 = 20 per layer. Billing the
/// stage count would retire 336 boundaries per chunk that the program executes,
/// i.e. a launch in which no boundary is ever `last`: a hang at 376 resident
/// CTAs, with no trap and no bit diff. `P_QUANT_SHARED`, `P_MOE_GATEUP` and
/// `P_MOE_SHDOWN` add nothing, the same way the router's internals do — they are
/// barrier-free tails inside the MoE leg's single closing `bp!()`.
/// The prefill walk per-layer term is the device exported `BPL_DECODE` (the lead-side
/// `bp!()`s plus the router internals), read from the same `fused_profile` rung the decode
/// mirror reads at `BPL_DECODE` -- never typed in this file.
const P_BPL_PRE: u32 = crate::fused_profile::BPL_GDN_PRE;
const P_BPL_QSA_PRE: u32 = crate::fused_profile::BPL_QSA_PRE;
const P_BPL_GDN_PRE: u32 = crate::fused_profile::BPL_GDN_PRE;
const P_EMBED_STAGES: u32 = 1;
const P_PLE_STAGES_PRE: u32 = crate::fused_profile::PLE_STAGES_PRE;
const P_POST_MOE_TAIL_PRE: u32 = crate::fused_profile::PRE_B_POST_MOE_TAIL;
/// Prefill does not sample, head the tail or reduce: the last row of the last
/// chunk hands off to `site=token0_head` (BRIEF-P1 §2.4), which is R5
/// non-removable and outside this program, so the prefill tail term is zero.
const P_HEAD_TAIL_STAGES: u32 = 0;

/// `n_bound_prefill`'s host mirror of `fused.rs`'s function (`785` at 48 layers).
pub(crate) const fn n_bound_prefill(n_layers: u32) -> u32 {
    let ple = if n_layers >= 2 { P_PLE_STAGES_PRE } else { 0 };
    let post_moe = if n_layers >= 1 { P_POST_MOE_TAIL_PRE } else { 0 };
    P_EMBED_STAGES
        + P_BPL_QSA_PRE * crate::fused_profile::n_qsa_layers(n_layers)
        + P_BPL_GDN_PRE * crate::fused_profile::n_gdn_layers(n_layers)
        + ple
        + post_moe
        + P_HEAD_TAIL_STAGES
}
/// The served Phase 3 value (`785` at 48 layers).
pub(crate) const N_BOUND_PREFILL_48: u32 = n_bound_prefill(CONFIG_N_LAYERS);
const _: () = assert!(
    P_BPL_PRE == crate::fused_profile::BPL_GDN_PRE
        && N_BOUND_PREFILL_48 == crate::fused_profile::N_BOUND_PREFILL_SERVED,
    "PREFILL_NBOUND: must match fused_profile::N_BOUND_PREFILL_SERVED"
);
const _: () = assert!(
    N_BOUND_PREFILL_48 + TAIL_STAGES
        == N_BOUND_DECODE_48
            + crate::fused_profile::PRE_ROUTER_INTERNAL_EXTRA
            + crate::fused_profile::STAGE3_DECODE_NON_TAIL_SAVED
            + P_HEAD_TAIL_STAGES
            + P_POST_MOE_TAIL_PRE,
    "PREFILL_NBOUND: prefill + head_tail == decode + prefill-only boundaries + M6-A post-MoE combine tail"
);
const _: () = assert!(
    N_BOUND_PREFILL_48 != N_BOUND_DECODE_48 && N_BOUND_PREFILL_48 != PART_SLOTS as u32,
    "the prefill total is its own odometer: a launch cannot tell bank 0 from bank 2 by a number \
     they share"
);

/// Producer labels for the band. A label that begins `"(prefill owed: …)"` is a
/// window this wave has GIVEN AN OWNER but not yet a value: the family fill
/// named in the label writes it in `fused_args_<family>.rs`, which that row owns
/// and this row does not. The window is therefore no longer headroom — that is
/// the point of item 2 — and the band's claimed words stop being covered by the
/// W02 zero reserve, while an unclaimed word of a claimed window still may only
/// ever reach the device as build step (1) cleared it.
///
/// `P_PRE_MOE` owns FIVE windows (58/59/60, then 62/63 after the FFN row) and
/// `P_PRE_FFN` ONE (61). Their ids interleave (58,59,60 then 61 then 62,63), so the
/// MoE row appears twice in [`PREFILL_OWNER_ROWS`] rather than once out of order:
/// the fold that derives [`PREFILL_CLAIMED_SIDS`] compares positionally against the
/// id-ordered [`PREFILL_SIDS`], so a row's windows must be contiguous in id order or
/// the partition check fires.
///
/// WAVE12 (rows A..G) retargets every label at the builder + fill the family
/// actually delivers (`<fam>_pre_operands` -> `fill_fused_args_<fam>_pre`), and moves
/// window 53 to attention (row E) and window 57 to HC (row F) — which is why
/// `P_PRE_HEAD` / `P_PRE_TAIL` are deleted rather than repointed, and why every band
/// label now names `install_fused_prefill_chunk` as the caller that reaches it.
const P_PRE_EMBED: &str = "(prefill owed: fused_args_embed::embed_pre_operands + fill_fused_args_embed_pre, P_EMBED 37, via install_fused_prefill_chunk)";
const P_PRE_PLE: &str = "(prefill owed: fused_args_ple::ple_pre_operands + fill_fused_args_ple_pre, P_PLE_* 38..=42, via install_fused_prefill_chunk)";
const P_PRE_GDN: &str = "(prefill owed: fused_args_gdn::gdn_pre_operands + fill_fused_args_gdn_pre, P_QKV + P_GDN_* 43..=47, via install_fused_prefill_chunk)";
const P_PRE_QSA: &str = "(prefill owed: fused_args_qsa::qsa_pre_operands + fill_fused_args_qsa_pre, P_QSA_* 48..=50, via install_fused_prefill_chunk)";
const P_PRE_ATTN: &str = "(prefill owed: fused_args_attn::attn_pre_operands + fill_fused_args_attn_pre, P_ATTN_* 51..=52 + P_OUT_PROJ 53, via install_fused_prefill_chunk)";
const P_PRE_HC: &str = "(prefill owed: fused_args_hc::hc_pre_operands + fill_pre_hc, P_HC_* 54..=56 + P_COMBINE 57, via install_fused_prefill_chunk)";
const P_PRE_MOE: &str = "(prefill owed: fused_args_moe::moe_router_pre_operands + fill_fused_args_router_pre (58), moe_quant_shared_pre_operands + fill_fused_args_quant_shared_pre (62), fused_args_ffn::fill_fused_args_ffn_pre (59/60/63), via install_fused_prefill_chunk)";
const P_PRE_FFN: &str = "(prefill owed: fused_args_ffn::ffn_gateup_pre_operands + fill_fused_args_ffn_pre, P_MOE_GATEUP 61, via install_fused_prefill_chunk)";
/// This file's own prefill words: the counter overlay, the launch total and the
/// frozen width word — the exact sibling of [`P_ORCH`]'s four decode words. The
/// per-layer-table word that used to sit in this row is retired (WAVE12 F3).
const P_PRE_ORCH: &str = "fused_args::build (prefill counter/total overlay, window 58 words 0..=3; W12-INTEGRATE removed its claim on window 37, whose four words row A's per-chunk fill stamps)";

/// The band's windows, grouped by the owner that will fill them. Together with
/// the rows above this is still a partition of all [`D_MAX`] ids: every prefill
/// id is named exactly once, and `UNIFIED_SLOT_MAP`'s compile-time fold rejects
/// both a hole and a double claim.
const PREFILL_OWNER_ROWS: [(&str, &[usize]); 9] = [
    (P_PRE_EMBED, &[P_EMBED]),
    (P_PRE_PLE, &[P_PLE_GATHER, P_PLE_KEY, P_PLE_VALUE, P_PLE_GATE, P_PLE_CONV]),
    (P_PRE_GDN, &[P_QKV, P_GDN_CONV, P_GDN_HIST, P_GDN_L2, P_GDN_STEP]),
    (P_PRE_QSA, &[P_QSA_Q, P_QSA_KV, P_QSA_PREP]),
    (P_PRE_ATTN, &[P_ATTN_PART, P_ATTN_MERGE, P_OUT_PROJ]),
    (P_PRE_HC, &[P_HC_NORM, P_HC_DOWN, P_HC_UP, P_COMBINE]),
    (P_PRE_MOE, &[P_MOE_ROUTER, P_MOE_GU, P_MOE_DOWN]),
    (P_PRE_FFN, &[P_MOE_GATEUP]),
    (P_PRE_MOE, &[P_QUANT_SHARED, P_MOE_SHDOWN]),
];
/// The band's ids, derived from the owner rows so the owner table and the id
/// list cannot drift apart.
const PREFILL_CLAIMED_SIDS: [usize; P_COUNT] = {
    let mut v = [usize::MAX; P_COUNT];
    let mut n = 0;
    let mut r = 0;
    while r < PREFILL_OWNER_ROWS.len() {
        let sids = PREFILL_OWNER_ROWS[r].1;
        let mut i = 0;
        while i < sids.len() {
            v[n] = sids[i];
            n += 1;
            i += 1;
        }
        r += 1;
    }
    assert!(n == P_COUNT, "the prefill owner rows do not name all 27 band windows exactly once");
    v
};
const _: () = assert!({
    let mut i = 0;
    while i < P_COUNT {
        assert!(PREFILL_CLAIMED_SIDS[i] == PREFILL_SIDS[i], "a band window has no owner row");
        i += 1;
    }
    true
});
/// Every prefill window now has a declared owner, so no base window is left to
/// the clear alone. The const stays (length 0) because the W02 reserve loop,
/// `word_is_unallocated` and the owner-table fold are all written against it: a
/// future slice that takes a band window BACK out of the program re-fills this
/// list and the reserve gate starts requiring zero there again.
const HEADROOM_SIDS: [usize; 0] = [];
/// `(window sid, word offset, name, producer)` for every word of the band that
/// has a DECLARED producer — both classes: the four words THIS file writes at
/// build (`P_PRE_ORCH`), the two extent words row D stamps, and the three words
/// row A's `fill_fused_args_embed_pre` stamps per chunk. Producer-ness is what
/// the W02 reserve scan below asks, so a word with a real producer that is
/// missing here reads as "only build step (1)'s zero may ever reach it" and
/// stamps a legal per-chunk write as a corruption. Offset arithmetic only; the
/// words are absolute via `win_lo(sid) + off` in [`prefill_word_claim`].
///
/// W12-INTEGRATE (row A's device reading, WAVE12-CORRECTIONS §1): window 37's
/// device map is `A_PRE_TABLE` 0 / `A_PRE_TOKS` 1 / `A_PRE_RES` 2 / `A_PRE_W` 3
/// (`fused_args_embed.rs:14-17`, graded against `fused_st_embed.rs:409-417` and
/// the reads at :549-552). This table used to say `A_PRE_W` at off 1 and parked
/// the orchestrator's per-boot `pre_w` there, which put the value 16 where the
/// stage dereferences a token-id pointer. The claim now names the word the
/// device actually reads, with the fill that writes it as its producer.
const PREFILL_WORD_CLAIMS: [(usize, usize, &str, &str); 118] = [
    // --- window 37, P_EMBED: all four words, graded against the device map ---
    // (`fused_args_embed.rs:14-17` mirrors `fused_st_embed.rs:409/411/413/417`,
    // read at `:549-552`), all four stamped per chunk by
    // `fill_fused_args_embed_pre`, called from this file's seam at `:3211`.
    (P_EMBED, 0, "A_PRE_TABLE", P_PRE_EMBED),
    (P_EMBED, 1, "A_PRE_TOKS", P_PRE_EMBED),
    (P_EMBED, 2, "A_PRE_RES", P_PRE_EMBED),
    (P_EMBED, 3, "A_PRE_W", P_PRE_EMBED),
    // --- window 38: the packed predecessor seed (`:2852-2866`, device
    // `fused_st_ple_gather.rs:482-484`, read as a SCALAR at 38.7) ---
    (P_PLE_GATHER, 7, "ple.prev_packed (38.7 seed)", P_PRE_PLE),
    // --- window 42, P_PLE_CONV: optional verify snapshot ring (`#562`) ---
    (P_PLE_CONV, 9, "ple.d_ple_ring (42.9)", P_PRE_PLE),
    (P_PLE_CONV, 10, "ple.ple_ring_stride (42.10)", P_PRE_PLE),
    // --- window 47, P_GDN_STEP: the ten operands of `:2898-2934`, read once
    // into `PreOps` at `fused_st_gdn_step.rs:718-733` from the consts at `:387-412`
    // and stamped by `fill_fused_args_gdn_pre` (`:3278`) through
    // `gdn_step_pre_operands` (`:3265`). WAVE13 §1.4 / WAVE13-CORRECTIONS C1
    // retargets the VALUES of +0/+1/+2 to field views of the packed qkv row
    // (`b.qkv + 0 / 2048 / 4096`) and deletes `Batch.qs/ks/vs`; that is rows
    // `NE-PREFILL-C` (host) and `P47-GDNSTEP` (device pitch 10240). The PRODUCER
    // of these three words is unchanged, so the claims stand either way.
    (P_GDN_STEP, 0, "W_QS", P_PRE_GDN),
    (P_GDN_STEP, 1, "W_KS", P_PRE_GDN),
    (P_GDN_STEP, 2, "W_VS", P_PRE_GDN),
    (P_GDN_STEP, 3, "W_STATE", P_PRE_GDN),
    (P_GDN_STEP, 4, "W_OUT", P_PRE_GDN),
    (P_GDN_STEP, 8, "W_GAMMA", P_PRE_GDN),
    (P_GDN_STEP, 9, "W_NCTR", P_PRE_GDN),
    (P_GDN_STEP, 10, "W_RING", P_PRE_GDN),
    (P_GDN_STEP, 11, "W_RING_STRIDE", P_PRE_GDN),
    (P_GDN_STEP, 12, "W_T0", P_PRE_GDN),
    // --- window 48: the two extent words row D stamps (`:3280-3301`) ---
    (P_QSA_Q, 0, "A_XW_EXTENT", P_PRE_QSA),
    (P_QSA_Q, 1, "A_OUTW_EXTENT", P_PRE_QSA),
    // --- window 58: this file's four build-time counter words ---
    (P_MOE_ROUTER, 0, "A_DONE_P", P_PRE_ORCH),
    (P_MOE_ROUTER, 1, "A_GRP_P", P_PRE_ORCH),
    (P_MOE_ROUTER, 2, "A_EPOCH_P", P_PRE_ORCH),
    (P_MOE_ROUTER, 3, "A_NBOUND_P", P_PRE_ORCH),
    // --- window 58: the eleven carrier bases `:3085-3095` names to
    // `prefill_panicking_operand_gaps`, stamped by `fill_fused_args_router_pre`
    // (`:3349`) from `moe_router_pre_operands` (`:3335-3348`). Word 4 (`P_K0`)
    // stays OUT of this table: WAVE12 F3 retired the host's claim on it and row
    // G owns it in `fused_args_moe`. ---
    (P_MOE_ROUTER, 6, "moe.logits", P_PRE_MOE),
    (P_MOE_ROUTER, 8, "moe.slot", P_PRE_MOE),
    (P_MOE_ROUTER, 10, "moe.rw", P_PRE_MOE),
    (P_MOE_ROUTER, 15, "moe.expert_list", P_PRE_MOE),
    (P_MOE_ROUTER, 16, "moe.memb_off", P_PRE_MOE),
    (P_MOE_ROUTER, 17, "moe.memb_slot", P_PRE_MOE),
    (P_MOE_ROUTER, 18, "moe.nk", P_PRE_MOE),
    (P_MOE_ROUTER, 19, "moe.grp_off", P_PRE_MOE),
    (P_MOE_ROUTER, 20, "moe.grp_cnt", P_PRE_MOE),
    (P_MOE_ROUTER, 21, "moe.grp_slot", P_PRE_MOE),
    (P_MOE_ROUTER, 22, "moe.ng", P_PRE_MOE),
    // --- window 61, P_MOE_GATEUP: the two words the seam itself names
    // (`:3052-3057`, fed at `:3366-3388`): the GU input tile and the GU output
    // tile, which is word 58.6's carrier, not a second allocation. ---
    (P_MOE_GATEUP, 0, "ffn.gateup_x (61.0 GU input tile)", P_PRE_FFN),
    (P_MOE_GATEUP, 3, "ffn.gateup_out (61.3 = moe.logits)", P_PRE_FFN),
    // --- verify live_rows masks (p2_10: `Q_LIVE_ROWS` / `R_LIVE_ROWS`) ---
    (P_MOE_GU, 13, "Q_LIVE_ROWS (59.13)", P_PRE_ORCH),
    (P_MOE_DOWN, 14, "R_LIVE_ROWS (60.14)", P_PRE_ORCH),
    // --- window 62, P_QUANT_SHARED: the three bases `:3096-3098` names,
    // stamped by `fill_fused_args_quant_shared_pre` (`:3355`). Their PITCHES were
    // WAVE13-CORRECTIONS C2(a), now CLOSED by the lead ruling at
    // `fused_args_moe.rs::A8_ROW`: the resident pools are sized to the MoE
    // hidden row (`native_engine.rs:4354-4355`), so words 62.1/62.2/62.4/62.6
    // are 2560 / 10240 / 2560 / 80 and satisfy the device equalities at
    // `fused_st_quant_shared.rs:754-756`. This row claims the WORDS, not the
    // geometry. ---
    (P_QUANT_SHARED, 0, "moe.qs_x", P_PRE_MOE),
    (P_QUANT_SHARED, 3, "moe.qs_a8", P_PRE_MOE),
    (P_QUANT_SHARED, 5, "moe.qs_a8_sc", P_PRE_MOE),
    // --- window 42, P_PLE_CONV: explicit per-session PLE ring (Phase 4) ---
    (P_PLE_CONV, 4, "ple.d_sess_ple_hist (42.4)", P_PRE_PLE),
    // --- window 50, P_QSA_PREP: paged/multi-session KV metadata (Phase 4) ---
    (P_QSA_PREP, 18, "qsa.pp_si (50.18)", P_PRE_QSA),
    (P_QSA_PREP, 19, "qsa.pp_cslot (50.19)", P_PRE_QSA),
    (P_QSA_PREP, 20, "qsa.pp_pagetbl (50.20)", P_PRE_QSA),
    (P_QSA_PREP, 21, "qsa.pp_max_pages (50.21)", P_PRE_QSA),
    (P_QSA_PREP, 22, "qsa.pp_agents (50.22)", P_PRE_QSA),
    // --- window 51, P_ATTN_PART: paged/multi-session KV metadata (Phase 4) ---
    (P_ATTN_PART, 7, "attn.pp_sicbase (51.7)", P_PRE_ATTN),
    (P_ATTN_PART, 8, "attn.pp_cslot (51.8)", P_PRE_ATTN),
    (P_ATTN_PART, 9, "attn.pp_pagetbl (51.9)", P_PRE_ATTN),
    (P_ATTN_PART, 10, "attn.pp_max_pages (51.10)", P_PRE_ATTN),
    (P_ATTN_PART, 11, "attn.pp_si (51.11)", P_PRE_ATTN),
    (P_ATTN_PART, 12, "attn.pp_agents (51.12)", P_PRE_ATTN),
    // --- Wide-`W` (`WIDE_W_ABI_CONTRACT.md` §2.2) claims (+70 words = 123 total) ---
    // window 38, P_PLE_GATHER: packed-row VRAM dequant
    (P_PLE_GATHER, 8, "ple.d_ple_raw_buf (38.8)", P_PRE_PLE),
    (P_PLE_GATHER, 9, "ple.ple_gather_mode (38.9)", P_PRE_PLE),
    // window 42, P_PLE_CONV: double-buffered alt history destination
    (P_PLE_CONV, 11, "ple.d_ple_hist_dst (42.11)", P_PRE_PLE),
    // window 43, P_QKV: pre-quantized MXFP8 cur + wide flags
    (P_QKV, 25, "gdn.pq_cur_e4m3 (43.25)", P_PRE_GDN),
    (P_QKV, 26, "gdn.pq_cur_sc (43.26)", P_PRE_GDN),
    (P_QKV, 27, "gdn.pq_flags (43.27)", P_PRE_GDN),
    // window 44, P_GDN_CONV: BF16 conv output + fused hist pool
    (P_GDN_CONV, 4, "gdn.pc_out_bf16 (44.4)", P_PRE_GDN),
    (P_GDN_CONV, 5, "gdn.pc_hist_pool (44.5)", P_PRE_GDN),
    // window 47, P_GDN_STEP: WY chunked GDN TC + sub-barrier pair
    (P_GDN_STEP, 14, "gdn.ps_conv_bf16 (47.14)", P_PRE_GDN),
    (P_GDN_STEP, 15, "gdn.ps_wy_scratch (47.15)", P_PRE_GDN),
    (P_GDN_STEP, 16, "gdn.ps_out_e4m3 (47.16)", P_PRE_GDN),
    (P_GDN_STEP, 17, "gdn.ps_out_sc (47.17)", P_PRE_GDN),
    (P_GDN_STEP, 18, "gdn.ps_sub_done (47.18)", P_PRE_GDN),
    (P_GDN_STEP, 19, "gdn.ps_sub_grp (47.19)", P_PRE_GDN),
    (P_GDN_STEP, 20, "gdn.ps_wy_flags (47.20)", P_PRE_GDN),
    // window 48, P_QSA_Q: pre-quantized MXFP8 x
    (P_QSA_Q, 5, "qsa.pq_x_e4m3 (48.5)", P_PRE_QSA),
    (P_QSA_Q, 6, "qsa.pq_x_sc (48.6)", P_PRE_QSA),
    // window 49, P_QSA_KV: pre-quantized MXFP8 x + Lightning Indexer QK
    (P_QSA_KV, 6, "qsa.pk_x_e4m3 (49.6)", P_PRE_QSA),
    (P_QSA_KV, 7, "qsa.pk_x_sc (49.7)", P_PRE_QSA),
    (P_QSA_KV, 8, "qsa.pk_idx_qk_w_tab (49.8)", P_PRE_QSA),
    (P_QSA_KV, 9, "qsa.pk_idx_qk_s_tab (49.9)", P_PRE_QSA),
    (P_QSA_KV, 10, "qsa.pk_idx_q_raw (49.10)", P_PRE_QSA),
    (P_QSA_KV, 11, "qsa.pk_idx_k_raw (49.11)", P_PRE_QSA),
    // window 50, P_QSA_PREP: Lightning Indexer norm + pool + K-cache
    (P_QSA_PREP, 23, "qsa.pp_idx_q_raw (50.23)", P_PRE_QSA),
    (P_QSA_PREP, 24, "qsa.pp_idx_k_raw (50.24)", P_PRE_QSA),
    (P_QSA_PREP, 25, "qsa.pp_idx_qn_tab (50.25)", P_PRE_QSA),
    (P_QSA_PREP, 26, "qsa.pp_idx_kn_tab (50.26)", P_PRE_QSA),
    (P_QSA_PREP, 27, "qsa.pp_idx_q_fp8 (50.27)", P_PRE_QSA),
    (P_QSA_PREP, 28, "qsa.pp_idx_kcache (50.28)", P_PRE_QSA),
    (P_QSA_PREP, 29, "qsa.pp_idx_tail (50.29)", P_PRE_QSA),
    (P_QSA_PREP, 30, "qsa.pp_idx_kscale (50.30)", P_PRE_QSA),
    // window 51, P_ATTN_PART: fused epilogue + Lightning Indexer + sub-barrier
    (P_ATTN_PART, 13, "attn.pp_qfull_gate (51.13)", P_PRE_ATTN),
    (P_ATTN_PART, 14, "attn.pp_out_e4m3 (51.14)", P_PRE_ATTN),
    (P_ATTN_PART, 15, "attn.pp_out_sc (51.15)", P_PRE_ATTN),
    (P_ATTN_PART, 16, "attn.pp_idx_kcache (51.16)", P_PRE_ATTN),
    (P_ATTN_PART, 17, "attn.pp_idx_q_fp8 (51.17)", P_PRE_ATTN),
    (P_ATTN_PART, 18, "attn.pp_idx_scores (51.18)", P_PRE_ATTN),
    (P_ATTN_PART, 19, "attn.pp_idx_cand_a (51.19)", P_PRE_ATTN),
    (P_ATTN_PART, 20, "attn.pp_idx_cand_b (51.20)", P_PRE_ATTN),
    (P_ATTN_PART, 21, "attn.pp_idx_block_ids (51.21)", P_PRE_ATTN),
    (P_ATTN_PART, 22, "attn.pp_idx_counts (51.22)", P_PRE_ATTN),
    (P_ATTN_PART, 23, "attn.pp_idx_kscale (51.23)", P_PRE_ATTN),
    (P_ATTN_PART, 24, "attn.pp_flags (51.24)", P_PRE_ATTN),
    (P_ATTN_PART, 25, "attn.pp_sub_done (51.25)", P_PRE_ATTN),
    (P_ATTN_PART, 26, "attn.pp_sub_grp (51.26)", P_PRE_ATTN),
    // window 52, P_ATTN_MERGE: skip flag when part fused
    (P_ATTN_MERGE, 7, "attn.pm_flags (52.7)", P_PRE_ATTN),
    // window 53, P_OUT_PROJ: per-layer pre-quantized MXFP8 x banks
    (P_OUT_PROJ, 10, "attn.po_x_e4m3_bank (53.10)", P_PRE_ATTN),
    (P_OUT_PROJ, 11, "attn.po_x_sc_bank (53.11)", P_PRE_ATTN),
    // window 56, P_HC_UP: fused cur MXFP8
    (P_HC_UP, 20, "hc.cur_e4m3 (56.20)", P_PRE_HC),
    (P_HC_UP, 21, "hc.cur_sc (56.21)", P_PRE_HC),
    // window 58, P_MOE_ROUTER: tile BM + mode flags
    (P_MOE_ROUTER, 23, "moe.tile_bm (58.23)", P_PRE_MOE),
    (P_MOE_ROUTER, 24, "moe.mode_flags (58.24)", P_PRE_MOE),
    // windows 59/60, P_MOE_GU / P_MOE_DOWN: wide flags
    (P_MOE_GU, 14, "ffn.gu_wide_flags (59.14)", P_PRE_MOE),
    (P_MOE_DOWN, 15, "ffn.down_wide_flags (60.15)", P_PRE_MOE),
    // window 61, P_MOE_GATEUP: pre-quantized x/sh MXFP8 + wide flags
    (P_MOE_GATEUP, 12, "ffn.gateup_x_e4m3 (61.12)", P_PRE_FFN),
    (P_MOE_GATEUP, 13, "ffn.gateup_x_sc (61.13)", P_PRE_FFN),
    (P_MOE_GATEUP, 14, "ffn.gateup_sh_e4m3 (61.14)", P_PRE_FFN),
    (P_MOE_GATEUP, 15, "ffn.gateup_sh_sc (61.15)", P_PRE_FFN),
    (P_MOE_GATEUP, 16, "ffn.gateup_flags (61.16)", P_PRE_FFN),
    // window 62, P_QUANT_SHARED: 1x token-indexed NVFP4 + flags
    (P_QUANT_SHARED, 8, "moe.qs_a4_1x (62.8)", P_PRE_MOE),
    (P_QUANT_SHARED, 9, "moe.qs_asc_1x (62.9)", P_PRE_MOE),
    (P_QUANT_SHARED, 10, "moe.qs_flags (62.10)", P_PRE_MOE),
    // window 63, P_MOE_SHDOWN: pre-quantized sh MXFP8 + flags
    (P_MOE_SHDOWN, 7, "ffn.shdown_x_e4m3 (63.7)", P_PRE_MOE),
    (P_MOE_SHDOWN, 8, "ffn.shdown_x_sc (63.8)", P_PRE_MOE),
    (P_MOE_SHDOWN, 9, "ffn.shdown_flags (63.9)", P_PRE_MOE),
    // (P_MOE_ROUTER, 4, "A_PRE_LAYER_TABLE", P_PRE_ORCH) is DELETED (WAVE12 F3).
    // Word 3716 is the router's `P_K0` (`fused_st_moe_router.rs:968`, consumed by
    // `let k0 = cx.a64(P_K0)` at :1046), not a table base: this file may not write
    // it, and leaving it unclaimed here turns a stray host write into the B11
    // refusal instead of a silent corruption. Row G claims it in `fused_args_moe`.
    // WAVE13 ARGS-SEAM (a) CLOSES the reserve-scope question on word 2368, which
    // WAVE12B §5 left to the lead and WAVE12-CORRECTIONS §3 item 8 graded as one
    // of four unproduced embed words. The ruling is the one the tree already
    // forces: 2368 is `P_EMBED`'s word 0 (`win_lo(P_EMBED) == 2368`, `:1255`,
    // WAVE13 §1.3 "a blob word is SID*64 + off") and row A's fill stamps it as
    // `A_PRE_TABLE` per chunk (`fused_args_embed.rs:14`, device const
    // `fused_st_embed.rs:409`, dereferenced at `:549`). The competing reading was
    // `fused_args_ffn::A_NBOUND_COMPOSED` (same word, `fused_args_ffn.rs:520-521`)
    // written by `stamp_composed_n_bound` (`:537`, store at `:544`) — whose only
    // callers in the whole tree are that module's own tests (`:2206`, `:2227`,
    // `:2231`): an unwired, `#[allow(dead_code)]` opt-in (F5). An unproduced name
    // does not outrank a live producer, so the word is claimed here and the
    // composed round (COMPOSE.md S5) must move to a word of ITS OWN when it lands.
];
const _: () = assert!({
    let mut i = 0;
    while i < PREFILL_WORD_CLAIMS.len() {
        let (sid, off, _what, _who) = PREFILL_WORD_CLAIMS[i];
        assert!(is_prefill_sid(sid), "a prefill word claim is outside the band [37,63]");
        assert!(off < ARG_STRIDE, "a prefill word claim leaves its window");
        let mut j = i + 1;
        while j < PREFILL_WORD_CLAIMS.len() {
            let (d_sid, d_off, _, _) = PREFILL_WORD_CLAIMS[j];
            assert!(
                d_sid != sid || d_off != off,
                "B11: one band word, one producer — two PREFILL_WORD_CLAIMS rows claim the same \
                 word of the same window, so `prefill_word_claim` answers the collision with \
                 whichever row comes first"
            );
            j += 1;
        }
        i += 1;
    }
    // WAVE13 ARGS-SEAM (a): word 2368 IS claimed (see the `A_PRE_TABLE` row), and
    // the composed-round name for the same word is retired rather than shared.
    assert!(
        PREFILL_WORD_CLAIMS[0].0 == P_EMBED
            && PREFILL_WORD_CLAIMS[0].1 == 0
            && word_has_prefill_producer(win_lo(P_EMBED)),
        "word 2368 must be claimed as P_EMBED's A_PRE_TABLE by row A's per-chunk fill \
         (`fused_args_embed.rs:14`): the table's first row is that claim"
    );
    true
});
/// Is absolute blob word `word` claimed by a declared prefill producer?
const fn word_has_prefill_producer(word: usize) -> bool {
    let sid = sid_of(word);
    if !is_prefill_sid(sid) {
        return false;
    }
    let off = word - win_lo(sid);
    let mut i = 0;
    while i < PREFILL_WORD_CLAIMS.len() {
        let (c_sid, c_off, _, _) = PREFILL_WORD_CLAIMS[i];
        if c_sid == sid && c_off == off {
            return true;
        }
        i += 1;
    }
    false
}
/// The declaration behind a band word: `(name, producer label)` when this file
/// may write it, `None` when the word is reserve. Const, because
/// [`assert_slot_discipline`] is a debug gate that must not depend on a build.
const fn prefill_word_claim(sid: usize, off: usize) -> Option<(&'static str, &'static str)> {
    let mut i = 0;
    while i < PREFILL_WORD_CLAIMS.len() {
        let (c_sid, c_off, what, who) = PREFILL_WORD_CLAIMS[i];
        if c_sid == sid && c_off == off {
            return Some((what, who));
        }
        i += 1;
    }
    None
}
/// The `(owning sid, absolute slot, name)` triples THIS file writes into the
/// band — the prefill sibling of [`ORCHESTRATOR_WRITES`], and the only way a
/// prefill word becomes legal under `assert_slot_discipline`'s three-class law.
/// Bases: the counter words are THIS launch's own barrier bank, `A_NBOUND_P` the
/// total the odometer law is graded against. The sixth word this table used to own
/// (`A_PRE_LAYER_TABLE`, absolute 3716) is deleted by WAVE12 F3 — see
/// [`PREFILL_WORD_CLAIMS`]; neither `build` nor the per-chunk installer writes it.
///
/// W12-INTEGRATE deleted this table's fifth row, `(P_EMBED, 2369, "A_PRE_W")`. It
/// was a lie in both halves: the word is `A_PRE_TOKS` (the chunk's token-id bank,
/// `fused_args_embed.rs:15`), and `build` stamped `FusedPrefillOperands::pre_w`
/// — the constant 16 — into it, so an unarmed band reached `run_pre` with 16 in
/// the slot it dereferences as `cx.ap::<i32>(A_PRE_TOKS)`. Window 37 is stamped
/// per CHUNK by row A's fill, which owns all four words; this file now owns no
/// word of it. `pre_w` stays a validated operand (the `o.pre_w != PRE_W` guard in
/// `install_fused_prefill_operands`) and simply has no blob word of its own.
const ORCHESTRATOR_PREFILL_WRITES: [(usize, usize, &str); 4] = [
    (P_MOE_ROUTER, win_lo(P_MOE_ROUTER), "A_DONE_P"),
    (P_MOE_ROUTER, win_lo(P_MOE_ROUTER) + 1, "A_GRP_P"),
    (P_MOE_ROUTER, win_lo(P_MOE_ROUTER) + 2, "A_EPOCH_P"),
    (P_MOE_ROUTER, win_lo(P_MOE_ROUTER) + 3, "A_NBOUND_P"),
];
/// Absolute words of the prefill counter overlay, for `fill_base_regions`.
const A_DONE_P: usize = win_lo(P_MOE_ROUTER);
const A_GRP_P: usize = win_lo(P_MOE_ROUTER) + 1;
const A_EPOCH_P: usize = win_lo(P_MOE_ROUTER) + 2;
const A_NBOUND_P: usize = win_lo(P_MOE_ROUTER) + 3;
const _: () = assert!(A_DONE_P == 3712 && A_NBOUND_P == 3715);

/// MoE verify live-row masks (`fused_st_moe_gu::Q_LIVE_ROWS` / `fused_st_moe_down::R_LIVE_ROWS`).
/// Cleared to `0` (`PRE_W` fallback) by `install_fused_prefill_chunk` and stamped to
/// `live_rows` (`1..=VERIFY_W`) by `install_fused_verify_chunk`.
const Q_LIVE_ROWS_SLOT: usize = win_lo(P_MOE_GU) + 13;
const R_LIVE_ROWS_SLOT: usize = win_lo(P_MOE_DOWN) + 14;
const _: () = assert!(Q_LIVE_ROWS_SLOT == 3789 && R_LIVE_ROWS_SLOT == 3854);

/// Verify-width (`VERIFY_W = 8`) window slots stamped by `install_fused_verify_chunk`
/// over the `PRE_W = 16` defaults from `stamp_prefill_band_common`.
const V_ATTN_PART_WIDTH_SLOT: usize = win_lo(P_ATTN_PART) + 5;
const V_ATTN_MERGE_WIDTH_SLOT: usize = win_lo(P_ATTN_MERGE) + 5;
const V_COMBINE_ROWS_SLOT: usize = win_lo(P_COMBINE) + 7;
const V_MOE_ROUTER_NSEL_SLOT: usize = win_lo(P_MOE_ROUTER) + 13;
const V_MOE_ROUTER_ROWS_SLOT: usize = win_lo(P_MOE_ROUTER) + 14;
const V_MOE_GU_ROWS_SLOT: usize = win_lo(P_MOE_GU) + 10;
const V_MOE_DOWN_ROWS_SLOT: usize = win_lo(P_MOE_DOWN) + 13;
const V_MOE_GATEUP_ROWS_SLOT: usize = win_lo(P_MOE_GATEUP) + 11;
const V_QUANT_SHARED_ROWS_SLOT: usize = win_lo(P_QUANT_SHARED) + 7;
const V_MOE_SHDOWN_ROWS_SLOT: usize = win_lo(P_MOE_SHDOWN) + 4;
const _: () = assert!(
    V_ATTN_PART_WIDTH_SLOT == 3269
        && V_ATTN_MERGE_WIDTH_SLOT == 3333
        && V_COMBINE_ROWS_SLOT == 3655
        && V_MOE_ROUTER_NSEL_SLOT == 3725
        && V_MOE_ROUTER_ROWS_SLOT == 3726
        && V_MOE_GU_ROWS_SLOT == 3786
        && V_MOE_DOWN_ROWS_SLOT == 3853
        && V_MOE_GATEUP_ROWS_SLOT == 3915
        && V_QUANT_SHARED_ROWS_SLOT == 3975
        && V_MOE_SHDOWN_ROWS_SLOT == 4036
);

/// Head-tail multi-row HC verify operand slots in `[32..36)` of `S_HC_NORM` (1),
/// `S_HC_DOWN` (2), and `S_HC_UP` (3) (`#533` / `#542`, leaving `[0..32)` untouched).
const V_HC_NORM_RES: usize = win_lo(S_HC_NORM) + 32;
const V_HC_NORM_XN: usize = win_lo(S_HC_NORM) + 33;
const V_HC_DOWN_XN: usize = win_lo(S_HC_DOWN) + 32;
const V_HC_DOWN_LO: usize = win_lo(S_HC_DOWN) + 33;
const V_HC_DOWN_CTR: usize = win_lo(S_HC_DOWN) + 34;
const V_HC_DOWN_PART: usize = win_lo(S_HC_DOWN) + 35;
const V_HC_UP_LO: usize = win_lo(S_HC_UP) + 32;
const V_HC_UP_XN: usize = win_lo(S_HC_UP) + 33;
const V_HC_UP_GATE: usize = win_lo(S_HC_UP) + 34;
const _: () = assert!(
    V_HC_NORM_RES == 96
        && V_HC_NORM_XN == 97
        && V_HC_DOWN_XN == 160
        && V_HC_DOWN_PART == 163
        && V_HC_UP_LO == 224
        && V_HC_UP_GATE == 226
);

// F3 RESOLVED (WAVE12 row H): the per-layer-axis side table is DELETED, not
// parked. What went: `PREFILL_TABLE_LAYERS` / `PREFILL_TABLE_COLS` /
// `PREFILL_TABLE_WORDS`, `FusedArgs::add_prefill_layer_table`, the
// `A_PRE_LAYER_TABLE` word (3716) and `FusedPrefillOperands::layer_table_dev`.
// Why: (a) no device code in `rustgpu/src/kernels` dereferences a per-layer table
// (grep-verified), (b) the only host caller passed `layer_table_dev: 0`, so nothing
// was ever allocated, and (c) word 3716 is not free — the router reads it as `P_K0`,
// the launch's layer-0 boundary count, so 0 was "right" only by accident and a
// pointer there was a silent corruption. A family that later needs a 48-layer axis
// takes free offsets in its OWN window (window 58's device map is 0..22, so
// 23..63 are free) and claims them in its own file, like every other band word.

/// `(producer, windows it owns)`, one entry per producer, and — together with
/// [`DRAFT_WINDOW_OWNERS`] — a partition of all [`D_MAX`] windows, which the
/// [`UNIFIED_SLOT_MAP`] fold now enforces at COMPILE time (and
/// [`tests::every_base_window_has_exactly_one_producer`] re-checks at word and
/// label level): the 37 live
/// base windows + the `[S_MAX, D_BASE)` headroom here, the 32 drafter windows
/// one-per-id there. A row that names a drafter id is a SECOND claim on it and
/// `owner_of` reports it as such.
/// The ten rows that existed before WAVE11-P1, plus the (now empty) clear-only
/// headroom row. Split out only so [`WINDOW_OWNERS`] can concatenate the ten
/// prefill rows at compile time — the fold in `UNIFIED_SLOT_MAP` still sees ONE
/// table, and a window claimed by two rows is still a compile error.
const WINDOW_OWNERS_DECODE: [(&str, &[usize]); 10] = [
    // WAVE14 row G-TAIL narrowed `fused_args_tail` to the four windows it still
    // writes (`TAIL_OWNED_SIDS` = `[20, 31, 33, 34]`); this row used to keep 0
    // and 19 on its behalf and made the producer cross-check in
    // `every_base_window_has_exactly_one_producer` a red test.
    (P_TAIL, &[20, 31, 33, 34]),
    (P_HC, &[1, 2, 3]),
    (P_FFN, &[4]),
    (P_GDN, &[5, 6, 7, 8, 9]),
    (P_QSA, &[10, 11, 12, 15]),
    (P_ATTN, &[13, 14]),
    (P_MOE, &[16, 17, 18, 26, 32, 35, S_QUANT_SHARED]),
    (P_PLE, &[21, 22, 23, 24, 25]),
    // `P_HEAD` is the builder that actually touches 0 and 19: `clear(blob,
    // S_EMBED)` and the gated `S_HEAD` arm in `fused_args_head.rs` zero both,
    // and id 19 stays a zeroed window with a loud armed-build refusal (it is a
    // dead stage with zero call sites in the fused program — no producer is to
    // be invented for it). The cross-check below reads head's own
    // `HEAD_CLEARED_IDS`, so this row and that const cannot drift apart.
    (P_HEAD, &[0, 19, 27, 28, 29, 30]),
    (P_CLEARED, &HEADROOM_SIDS),
];
/// `(producer, windows it owns)` for all [`D_MAX`] windows: the ten decode rows,
/// the clear-only row (empty since the prefill band took its windows), and the
/// ten prefill rows of [`PREFILL_OWNER_ROWS`]. Together the three parts are a
/// partition — `[S_MAX, D_BASE)` is no longer headroom, it is owned, and an id
/// named twice or not at all is still rejected by the fold below.
const WINDOW_OWNERS_ALL: [(&str, &[usize]); WINDOW_OWNERS_DECODE.len() + PREFILL_OWNER_ROWS.len()] = {
    // The annotation is load-bearing: without it this local infers its slice
    // element type from the `&[0usize; 1]` placeholder as `&[usize; 1]`, and the
    // rows copied in below (`&[usize]`) then fail to assign.
    let mut v: [(&str, &[usize]); WINDOW_OWNERS_DECODE.len() + PREFILL_OWNER_ROWS.len()] =
        [("", &[0usize; 1]); WINDOW_OWNERS_DECODE.len() + PREFILL_OWNER_ROWS.len()];
    let mut i = 0;
    while i < WINDOW_OWNERS_DECODE.len() {
        v[i] = WINDOW_OWNERS_DECODE[i];
        i += 1;
    }
    let mut j = 0;
    while j < PREFILL_OWNER_ROWS.len() {
        v[i + j] = PREFILL_OWNER_ROWS[j];
        j += 1;
    }
    v
};
const WINDOW_OWNERS: &[(&str, &[usize])] = &WINDOW_OWNERS_ALL;

// ---------------------------------------------------------------------------
// THE WHOLE-PROGRAM BASE-OPERAND LEDGER (K11)
//
// WE-F1 (`record/fuse/sat3/WE-F1.md`) proved the PLE delta was missing by
// reading the 48 SIDs that WARNED on a served fused boot. Two of its findings
// are what this block exists to close:
//
//   * verdict 5 — "no host gate can catch it": `check_frozen_map` asserts 36
//     TABLE words, and the per-SID warning only fires for four of the ten
//     owner labels, so a hole in a `P_HC`/`P_MOE`/`P_ATTN`/`P_HEAD` window is
//     unnameable (15 of the 37 live base windows);
//   * the ledger's shape — one row per SID with the slots the port actually
//     reads. Hard-coding that row list in a report is how it went stale.
//
// So the ledger is expressed as DATA the boot checks: every blob slot that a
// stage body executed by `fused_decode` dereferences as a device pointer, plus
// the scalar slots whose OWN kernel guard tests them for `<= 0`. The lists were
// derived mechanically from `rustgpu/src/kernels/fused_st_*.rs` (every
// `cx.ap::<_>(A_X)` / `cx.a64(A_X)` in the stage files named as a `run` site in
// `fused.rs`), and each slot is the value of that file's own `A_*` const, never
// a guess. A new port, or a port that starts reading an operand it did not read
// before, must appear here in the same change — that is the contract this gate
// enforces on the future, not a snapshot of the past.
//
// Two tiers, and this gate can only reach the first:
//   tier 1 — the blob word is a live address (checked here, host-side, before
//            the single upload);
//   tier 2 — for the 9 ports that read a POINTER TABLE out of the blob and then
//            index it per layer (`*cx.ap::<u64>(A_BANK).add(l|tap)`), that ROW
//            must be live too. Only the QSA family has such a guard today
//            (`fused_args_qsa::qsa_ports_composable`, called from
//            `fused_args_attn.rs`); the rest is named in K11's report and graded
//            by the device leg, because a zero row here is a fault, not a skip.
// ---------------------------------------------------------------------------

/// `(sid, the offsets inside its window that an executed base port reads as a
/// device pointer)`. Offsets, not absolute words: `sid * ARG_STRIDE + off` is
/// [`win_lo`]'s arithmetic, so a window geometry change moves the ledger with
/// it instead of invalidating it.
const BASE_REQUIRED_POINTER_SLOTS: &[(usize, &[usize])] = &[
    (1, &[0, 1, 2]),                       // S_HC_NORM: A_RES, A_XN, A_NORM
    (2, &[0, 1, 2, 3, 4, 5, 11]),          // S_HC_DOWN: banks, x, partials, lo, ctr, ctr_head
    (3, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 12]), // S_HC_UP: banks, xn, lo, cur, inject trio, gate
    (
        5,
        &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
    ), // S_QKV
    (6, &[0]),                             // S_GDN_CONV: CONV_HIST (slot 384, conv_hist_l2)
    (7, &[0]),                             // S_GDN_HIST: A_HIST (slot 448, sess[si].hist)
    (8, &[0]),                             // S_GDN_L2: A_X
    (9, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), // S_GDN_STEP: offset 8 is the gamma TABLE POINTER
    (10, &[2, 3, 6, 7]),                   // S_QSA_Q: A_X, A_OUT, QQ_PART(6), QQ_CTR(7)
    (11, &[0, 1, 2, 3, 4, 5, 6, 10, 11]),  // S_QSA_KV: four tables, x, ko, vo, KV_PART(10), KV_CTR(11)
    (12, &[2, 3, 4, 5, 6, 7]),             // S_QSA_PREP: kv, kstage, vv, qfull, qnormed, dpos
    (15, &[0, 1, 2, 3]),                   // S_OUT_PROJ: w/s/x tables and the out buffer
    (16, &[8, 9, 13, 14, 15, 16, 17, 18, 19, 20, 21]), // S_MOE_ROUTER banks + logits
    (17, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]), // S_MOE_GU
    (18, &[2, 3, 4, 5, 7, 8, 9, 10, 11]),  // S_MOE_DOWN
    (20, &[0, 1, 2, 3, 4]),                // S_SAMPLE: lm head + scales + cur + block maxima
    (22, &[0, 1, 2]),                      // S_PLE_KEY: w, x, out
    (23, &[0, 1, 2]),                      // S_PLE_VALUE
    (24, &[0, 1, 2, 3, 4, 5, 6]),          // S_PLE_GATE: key, val, res, three norms, gated
    (25, &[0, 1, 2, 3]),                   // S_PLE_CONV: gated, hist, w, res
    (26, &[2, 3]),                         // S_MOE_SHDOWN: A_X, A_OUT
    (31, &[0, 1, 2]),                      // S_LM_REDUCE: block max val/idx, d_token
    (32, &[0, 1, 2, 3]),                   // S_COMBINE_MEGA (offset 5 is the WE-F2 bank, see below)
    (33, &[0]),                            // S_SILU_SCALE: A_X (slots 1/2 are VALUES)
    (34, &[0, 1, 2]),                      // S_COLLAPSE: xn, gate, cur
    (35, &[0, 1, 4, 5]),                   // S_MOE_GATEUP: cur, logits, moe_g, sh_m
];

/// Scalar slots an executed port tests itself: a zero here is not an unused
/// operand, it is the port taking its own refuse branch
/// (`fused_st_ple_key.rs:170`, `fused_st_ple_value.rs:181`,
/// `fused_st_ple_gate.rs:205`, `fused_st_ple_conv.rs:190` all test `<= 0`).
/// `fused_st_silu_scale.rs:142` is the fifth such port: it tests its OWN
/// `scale.to_bits() == 0 || dim <= 0`, so slots 1 and 2 of SID 33 are required
/// VALUES (`cx.a64`, `:126-127`), not unused operands.
const BASE_REQUIRED_SCALAR_SLOTS: &[(usize, &[usize])] = &[
    (22, &[3, 4]), // S_PLE_KEY: m, k
    (23, &[3, 4]), // S_PLE_VALUE: m, k
    (24, &[7]),    // S_PLE_GATE: dim
    (25, &[4]),    // S_PLE_CONV: dim
    (33, &[1, 2]), // S_SILU_SCALE: scale bits, dim
];

/// Required-looking slots that are LEGALLY null, declared with the reason, so a
/// clean ledger is a list of facts rather than an absence. Deleting one of these
/// means the operand became live; adding one without a reason is the hole this
/// whole block exists to stop.
const BASE_POINTER_EXEMPTIONS: &[(usize, usize, &str)] = &[
    (
        32,
        5,
        "S_COMBINE_MEGA A_RESFP: the WE-F2 residual-fingerprint bank, null unless          AKS_RESFP=1 (native_engine.rs passes 0 when the instrument is off, and          fused_st_combine_mega.rs only dereferences it behind that test)",
    ),
];

/// Is `(sid, off)` declared exempt?
const fn base_slot_is_exempt(sid: usize, off: usize) -> bool {
    let mut i = 0;
    let mut found = false;
    while i < BASE_POINTER_EXEMPTIONS.len() {
        found |= BASE_POINTER_EXEMPTIONS[i].0 == sid && BASE_POINTER_EXEMPTIONS[i].1 == off;
        i += 1;
    }
    found
}

/// How many slots a ledger table covers, at COMPILE time, so the count in the
/// boot line and the count in the report are the same number.
const fn ledger_slot_count(table: &[(usize, &[usize])]) -> usize {
    let mut n = 0usize;
    let mut i = 0;
    while i < table.len() {
        n += table[i].1.len();
        i += 1;
    }
    n
}

const fn ledger_ids_below_s_max(table: &[(usize, &[usize])]) -> bool {
    let mut i = 0;
    let mut ok = true;
    while i < table.len() {
        ok &= table[i].0 < S_MAX;
        i += 1;
    }
    ok
}

/// The 146 pointer operands of the base windows the executed program reads,
/// and the 8 scalar operands the ports test for zero themselves.
const _: () = assert!(
    ledger_slot_count(BASE_REQUIRED_POINTER_SLOTS) == 146,
    "K11 base-operand ledger: the required-pointer-slot count moved"
);
const _: () = assert!(
    ledger_slot_count(BASE_REQUIRED_SCALAR_SLOTS) == 8,
    "K11 base-operand ledger: the required-scalar-slot count moved"
);
const _: () = assert!(
    ledger_ids_below_s_max(BASE_REQUIRED_POINTER_SLOTS)
        && ledger_ids_below_s_max(BASE_REQUIRED_SCALAR_SLOTS),
    "K11 base-operand ledger: a required slot is named outside the live base band"
);
const _: () = assert!(
    ledger_slot_count(BASE_REQUIRED_POINTER_SLOTS) + BASE_POINTER_EXEMPTIONS.len() == 147,
    "K11 base-operand ledger: required + exempt no longer covers every pointer read"
);

// ---------------------------------------------------------------------------
// THE UNIFIED ONE-BLOB SLOT MAP (W02): ONE authority for all D_MAX window ids,
// base and drafter in one table, no duplicate slot, word 2368 provably free.
//
// [`WINDOW_OWNERS`] declares the base half by producer and
// [`DRAFT_WINDOW_OWNERS`] declares the drafter half by id. Two DECLARATION sites
// is right — the halves are produced differently — but ANSWERING "who owns
// window N" used to mean searching both tables at runtime, so a window claimed
// twice or claimed by nobody was a unit-test finding rather than a build
// finding, and the composed round had no single object to read the map out of.
//
// [`UNIFIED_SLOT_MAP`] folds the two declarations into one table of exactly
// [`D_MAX`] rows at COMPILE time: the live base ids `0..S_MAX`, the unallocated
// headroom `S_MAX..D_BASE`, and the drafter ids `D_BASE..D_MAX`, in one column
// of ids with exactly one owner each. The fold carries the no-duplicate-slot
// rule: [`slot_claim`] counts the declarations naming each id and the const
// assert rejects both 0 and >1, so a collision AND a hole are compile errors.
//
// It allocates nothing. Every row is the label the two tables already give, and
// the headroom keeps [`P_CLEARED`]. What it makes mechanical is the composed
// round's precondition: words `[win_lo(S_MAX), BASE_REGION_WORDS)` =
// `[2368, 4096)` have no producer anywhere. That is exactly the band
// `fused_args_head.rs`'s `COMPOSED_WORD_WINDOW` reserves for the derived
// composed `n_bound` (its own const assert pins the same 2368), and this file
// deliberately does NOT write it — K09 owns the first word of the reserve, not
// the orchestrator.
// ---------------------------------------------------------------------------

/// [`SlotMapRow::band`]: id `< S_MAX` — a window the 973-boundary base program
/// runs (embed through `S_QUANT_SHARED`).
const BAND_BASE_LIVE: u8 = 0;
/// [`SlotMapRow::band`]: id `S_MAX..D_BASE` — the unallocated headroom, words
/// `[2368, 4096)`, i.e. the composed round's reserve.
const BAND_BASE_UNALLOCATED: u8 = 1;
/// [`SlotMapRow::band`]: id `>= D_BASE` — a window of the drafter half.
const BAND_DRAFTER: u8 = 2;

/// Which part of the one blob window `sid` lives in, as a code rather than a
/// string so the fold can compare it in a const context (`&str` comparison is
/// not const-callable).
const fn band_of(sid: usize) -> u8 {
    if sid < S_MAX {
        BAND_BASE_LIVE
    } else if sid < D_BASE {
        BAND_BASE_UNALLOCATED
    } else {
        BAND_DRAFTER
    }
}

/// One row of [`UNIFIED_SLOT_MAP`]: the whole answer for one window id.
#[derive(Clone, Copy, Debug)]
struct SlotMapRow {
    /// The id this row is the authority for, stored in the row so the table
    /// cannot be shifted by one without tripping its own gate.
    sid: usize,
    /// One of the `BAND_*` codes.
    band: u8,
    /// How many declarations name this id. The fold asserts exactly 1.
    claims: u8,
    /// The window's single producer label, or [`P_CLEARED`] when it has none.
    owner: &'static str,
}

/// How many of the two declaration tables name window `sid`, and the label of
/// the one that does. The drafter half is one row per id, so it contributes at
/// most 1; a [`WINDOW_OWNERS`] row naming a drafter id contributes the second,
/// and a base id named by two rows contributes two — both are compile errors.
const fn slot_claim(sid: usize) -> (u8, &'static str) {
    let mut hits: u8 = 0;
    let mut owner = "<unowned: no declaration row names this id>";
    let mut p = 0;
    while p < WINDOW_OWNERS.len() {
        let (name, sids) = WINDOW_OWNERS[p];
        let mut i = 0;
        while i < sids.len() {
            if sids[i] == sid {
                hits += 1;
                owner = name;
            }
            i += 1;
        }
        p += 1;
    }
    if sid >= D_BASE && sid < D_MAX {
        hits += 1;
        owner = draft_owner(sid);
    }
    (hits, owner)
}

/// THE unified map: one row per window id of the single 6144-word blob, base
/// ids and drafter ids in ONE table, each claimed exactly once. Derived from
/// [`WINDOW_OWNERS`] + [`DRAFT_WINDOW_OWNERS`] at compile time, so the two
/// declarations stay the places a producer is written down and this is the only
/// place the answer is read from.
const UNIFIED_SLOT_MAP: [SlotMapRow; D_MAX] = {
    let mut map = [SlotMapRow {
        sid: usize::MAX,
        band: BAND_BASE_UNALLOCATED,
        claims: 0,
        owner: "<map not built>",
    }; D_MAX];
    let mut sid = 0;
    while sid < D_MAX {
        let (claims, owner) = slot_claim(sid);
        assert!(
            claims == 1,
            "one-blob slot map: a window id is claimed twice (a WINDOW_OWNERS row and the \
             by-id drafter table both name it, or two rows do) or not claimed at all — one \
             slot, one owner, no hole"
        );
        map[sid] = SlotMapRow {
            sid,
            band: band_of(sid),
            claims,
            owner,
        };
        sid += 1;
    }
    map
};

/// First word of the unallocated reserve: `win_lo(S_MAX)`, the word immediately
/// after the last live base window, and the word `fused_args_head.rs`'s
/// `COMPOSED_WORD_WINDOW.start` is made of. This file allocates nothing here.
const UNALLOCATED_FIRST_WORD: usize = win_lo(S_MAX);
/// One past the last word of the reserve: `BASE_REGION_WORDS`, i.e. the first
/// drafter word — the reserve's `end` in the same declaration.
const UNALLOCATED_LAST_WORD_PLUS: usize = BASE_REGION_WORDS;
/// The width of the reserve in words: the headroom windows nobody owns.
const UNALLOCATED_WORDS: usize = UNALLOCATED_LAST_WORD_PLUS - UNALLOCATED_FIRST_WORD;

/// THE composed-total word, DERIVED: `win_lo(S_MAX)`, the first word of the
/// unallocated reserve and the word the composed round's counter space (the
/// 1055-boundary total of the ONE composed launch) is stamped at. The typed
/// `2368` in the freeze gate above checks this derivation; it is not a second
/// authority, and no other module spells the word again — `fused_args_moe.rs`
/// used to (its `(S_QUANT_SHARED + 1) * ARG_STRIDE == 2368`), and now
/// cross-checks against this const.
pub(crate) const COMPOSED_TOTAL_WORD: usize = UNALLOCATED_FIRST_WORD;

const _: () = assert!(
    COMPOSED_TOTAL_WORD == crate::fused_args_moe::MOE_COMPOSED_HI,
    "the MoE half's composed-band high word and this file's reserve start are the same word: \
     the composed round begins exactly where the base program's live windows end"
);

/// W55-41, condition 1: this file's K11 ledger and `fused_args_moe`'s
/// `DEVICE_READ_SPAN` are the same map read from two ends. The only word a MoE
/// device port reads that the MoE fill does not write is `combine_mega::A_RESFP`
/// (2053, the WE-F2 residual-fingerprint bank), and it is legal only because it
/// is exempt BELOW. Tying the two counts means a second unwritten device read —
/// or a new exemption that names no read — is a compile error, not a word the
/// composed launch silently reuses.
const _: () = assert!(
    crate::fused_args_moe::unwritten_device_reads() == BASE_POINTER_EXEMPTIONS.len(),
    "fused_args_moe's device read span and this file's pointer exemptions no longer describe \
     the same gap: declare the read in the span map and exempt it here in the same change"
);
const _: () = assert!(
    BASE_POINTER_EXEMPTIONS.len() == 1
        && BASE_POINTER_EXEMPTIONS[0].0 == crate::fused_args_moe::S_COMBINE_MEGA
        && BASE_POINTER_EXEMPTIONS[0].1 == 5
        && win_lo(crate::fused_args_moe::S_COMBINE_MEGA) + BASE_POINTER_EXEMPTIONS[0].1
            == crate::fused_args_moe::combine_mega::A_RESFP,
    "the single exempt pointer operand must be SID 32 offset 5, absolute word 2053, \
     `combine_mega::A_RESFP` — the word W55-46's host-side residual bank is passed into"
);

const _: () = assert!(
    UNALLOCATED_FIRST_WORD == 2368,
    "word 2368 is the first unallocated word of the one blob and the base of the composed \
     reservation fused_args_head.rs declares"
);
const _: () = assert!(
    UNALLOCATED_LAST_WORD_PLUS == 4096 && UNALLOCATED_WORDS == 1728,
    "the reserve is the 27 headroom windows (27 x 64 words) between the live base program and \
     the drafter band"
);
const _: () = assert!(
    UNALLOCATED_WORDS == (D_BASE - S_MAX) * ARG_STRIDE,
    "the reserve is exactly the headroom ids, one whole window each"
);
const _: () = assert!(
    win_hi(S_QUANT_SHARED) == UNALLOCATED_FIRST_WORD,
    "the last live base window ends exactly where the reserve begins: 2368 is really free"
);
const _: () = assert!(
    S_QUANT_SHARED + 1 == S_MAX,
    "stage 36 is still the newest live base id; a base stage that consumes word 2368 must land \
     in THIS map and in fused_args_head.rs's COMPOSED_WORD_WINDOW in the same change, or the \
     composed round overwrites it"
);
const _: () = assert!(
    UNIFIED_SLOT_MAP[S_MAX].sid == S_MAX
        && UNIFIED_SLOT_MAP[S_MAX].band == BAND_BASE_UNALLOCATED
        && UNIFIED_SLOT_MAP[D_BASE].band == BAND_DRAFTER
        && UNIFIED_SLOT_MAP[S_MAX - 1].band == BAND_BASE_LIVE,
    "the reserve's first window is a headroom id, and it sits between the two live halves"
);
const _: () = assert!(
    !word_is_unallocated(A_NBOUND)
        && !word_is_unallocated(PER_TOKEN_LO)
        && !word_is_unallocated(PER_TOKEN_HI - 1),
    "the router's n_bound word and the five stamped sampler words are outside the reserve: \
     nothing this file writes lands on the composed band"
);

// ---------------------------------------------------------------------------
// ONE WINDOW-ID AUTHORITY ACROSS THE LAUNCH BOUNDARY (row W07)
//
// [`UNIFIED_SLOT_MAP`] is the single answer to "who owns window N" INSIDE this
// crate. The device answers the same question from its own table of
// `pub const S_* / D_*` ids in `rustgpu/src/kernels/fused.rs`, and every stage
// multiplies that table's id by `ARG_STRIDE` to find its window. Nothing tied
// the two, because `rustgpu/` is not in the cargo workspace: an id that moved
// on one side was not a build error, it was a stage addressing its NEIGHBOUR'S
// window with the previous stage's operands - the class ARGS-SLOT-MAP.md files
// as D-*, and this section is what closes it.
//
// The tie is a COMPILE-time one that reads the device table as TEXT:
// [`RG_WINDOW_ID_SRC`] includes the mirror, [`rg_mirror_values`] parses
// `pub const <NAME>: <ty> = <int>;` out of it in one pass, and
// [`RG_WINDOW_ID_AUTHORITY`] pairs every name with THIS crate's own value for
// the same window - the host side is always the constant of the module that
// fills that window, never a re-typed number, so no third authority appears.
// A disagreement, and any name the parse cannot resolve, FAILS the build
// (rule 8: a miss is never a skip).
// ---------------------------------------------------------------------------

/// The device's window-id mirror, as text, read at compile time.
const RG_WINDOW_ID_SRC: &str = include_str!("../../../rustgpu/src/kernels/fused.rs");

/// Does `src` start with `pat` at byte offset `off`? `&str` equality is not
/// const-callable, so the parse compares bytes.
const fn rg_at(src: &[u8], off: usize, pat: &[u8]) -> bool {
    if off + pat.len() > src.len() {
        return false;
    }
    let mut i = 0;
    while i < pat.len() {
        if src[off + i] != pat[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// The value the declaration whose name is followed by `:` at offset `at`
/// carries, or `usize::MAX` when the right-hand side is not a plain integer
/// literal. `usize::MAX` is a FAIL below, never a pass.
const fn rg_decl_value(src: &[u8], at: usize) -> usize {
    let mut k = at;
    while k < src.len() && src[k] != b'=' && src[k] != b';' {
        k += 1;
    }
    if k >= src.len() || src[k] != b'=' {
        return usize::MAX;
    }
    k += 1;
    while k < src.len() && (src[k] == b' ' || src[k] == b'\t') {
        k += 1;
    }
    let mut v: usize = 0;
    let mut digits: usize = 0;
    while k < src.len() && src[k] >= b'0' && src[k] <= b'9' {
        v = v * 10 + (src[k] - b'0') as usize;
        digits += 1;
        k += 1;
    }
    if digits == 0 {
        return usize::MAX;
    }
    while k < src.len() && (src[k] == b' ' || src[k] == b'\t') {
        k += 1;
    }
    while k < src.len() {
        let c = src[k];
        let word = (c >= b'a' && c <= b'z')
            || (c >= b'A' && c <= b'Z')
            || (c >= b'0' && c <= b'9')
            || c == b'_';
        if !word {
            break;
        }
        k += 1;
    }
    while k < src.len() && (src[k] == b' ' || src[k] == b'\t') {
        k += 1;
    }
    if k < src.len() && src[k] == b';' {
        return v;
    }
    usize::MAX
}

/// Rows of [`RG_WINDOW_ID_AUTHORITY`], spelled once so the arrays below have a
/// const length the evaluator can see.
const RG_WINDOW_ID_N: usize = RG_WINDOW_ID_AUTHORITY.len();

/// What the device mirror declares for EVERY authority name, in authority
/// order, from a SINGLE pass over the file.
///
/// One pass, not one per name: 63 rescans of a 127 KB `include_str!` blew the
/// `long_running_const_eval` step budget, so the tie that cannot be skipped
/// became a build error that cannot be read. Here a non-matching position costs
/// one byte compare, the declaration parse runs only at the ~200 real `pub
/// const ` sites, and the walk stops as soon as every row resolved. An
/// unresolvable row still walks to EOF -- that is the FAIL path, and it is
/// allowed to be slow.
const fn rg_mirror_values() -> [usize; RG_WINDOW_ID_N] {
    let src = RG_WINDOW_ID_SRC.as_bytes();
    let head: &[u8] = b"pub const ";
    let mut value = [usize::MAX; RG_WINDOW_ID_N];
    let mut seen = [false; RG_WINDOW_ID_N];
    let mut i = 0usize;
    let mut resolved = 0usize;
    while i + head.len() < src.len() {
        if src[i] != b'p' || !rg_at(src, i, head) {
            i += 1;
            continue;
        }
        let at = i + head.len();
        let mut r = 0usize;
        while r < RG_WINDOW_ID_N {
            if !seen[r] {
                let name = RG_WINDOW_ID_AUTHORITY[r].0.as_bytes();
                if rg_at(src, at, name)
                    && at + name.len() < src.len()
                    && src[at + name.len()] == b':'
                {
                    seen[r] = true;
                    value[r] = rg_decl_value(src, at + name.len());
                    resolved += 1;
                }
            }
            r += 1;
        }
        if resolved == RG_WINDOW_ID_N {
            return value;
        }
        i += 1;
    }
    value
}

/// Every window id the device addresses with, paired with the host's OWN value
/// for the same window: the authority column is this crate, and the device
/// column is checked against it, so the map has one side that can move.
const RG_WINDOW_ID_AUTHORITY: &[(&str, usize)] = &[
    ("S_HC_NORM", crate::fused_args_ffn::S_HC_NORM),
    ("S_HC_DOWN", crate::fused_args_ffn::S_HC_DOWN),
    ("S_HC_UP", crate::fused_args_ffn::S_HC_UP),
    ("S_COMBINE", crate::fused_args_ffn::S_COMBINE),
    ("S_QKV", crate::fused_args_attn::S_QKV as usize),
    ("S_GDN_CONV", crate::fused_args_attn::S_GDN_CONV as usize),
    ("S_GDN_HIST", crate::fused_args_attn::S_GDN_HIST as usize),
    ("S_GDN_L2", crate::fused_args_attn::S_GDN_L2 as usize),
    ("S_GDN_STEP", crate::fused_args_attn::S_GDN_STEP as usize),
    ("S_QSA_Q", crate::fused_args_attn::S_QSA_Q as usize),
    ("S_QSA_KV", crate::fused_args_attn::S_QSA_KV as usize),
    ("S_QSA_PREP", crate::fused_args_attn::S_QSA_PREP as usize),
    ("S_ATTN_PART", crate::fused_args_attn::S_ATTN_PART as usize),
    ("S_ATTN_MERGE", crate::fused_args_attn::S_ATTN_MERGE as usize),
    ("S_OUT_PROJ", crate::fused_args_attn::S_OUT_PROJ as usize),
    ("S_MOE_ROUTER", S_MOE_ROUTER),
    ("S_MOE_GU", crate::fused_args_moe::S_MOE_GU),
    ("S_MOE_DOWN", crate::fused_args_moe::S_MOE_DOWN),
    ("S_SAMPLE", S_SAMPLE),
    ("S_PLE_GATHER", crate::fused_args_ple::S_PLE_GATHER),
    ("S_PLE_KEY", crate::fused_args_ple::S_PLE_KEY),
    ("S_PLE_VALUE", crate::fused_args_ple::S_PLE_VALUE),
    ("S_PLE_GATE", crate::fused_args_ple::S_PLE_GATE),
    ("S_PLE_CONV", crate::fused_args_ple::S_PLE_CONV),
    ("S_MOE_SHDOWN", crate::fused_args_moe::S_MOE_SHDOWN),
    ("S_HEAD_NORM", crate::fused_args_ffn::S_HEAD_NORM),
    ("S_HEAD_DOWN", crate::fused_args_ffn::S_HEAD_DOWN),
    ("S_HEAD_UP", crate::fused_args_ffn::S_HEAD_UP),
    ("S_COMBINE_MEGA", crate::fused_args_moe::S_COMBINE_MEGA),
    ("S_MOE_GATEUP", crate::fused_args_moe::S_MOE_GATEUP),
    ("S_QUANT_SHARED", S_QUANT_SHARED),
    ("S_MAX", S_MAX),
    ("D_BASE", D_BASE),
    ("D_MAX", D_MAX),
    ("ARG_STRIDE", ARG_STRIDE),
    ("D_TAP_PROJ", crate::fused_args_draft::D_TAP_PROJ as usize),
    ("D_RMSNORM", crate::fused_args_draft::D_RMSNORM as usize),
    ("D_FINAL_NORM", crate::fused_args_draft::D_FINAL_NORM as usize),
    ("D_CONV2_STEP", crate::fused_args_draft::D_CONV2_STEP as usize),
    ("D_BLOCK_ATTN_DEV", crate::fused_args_draft::D_BLOCK_ATTN_DEV as usize),
    ("D_QKV_PREP_DEV", crate::fused_args_draft::D_QKV_PREP_DEV as usize),
    ("D_OUT_PROJ", crate::fused_args_draft::D_OUT_PROJ as usize),
    ("D_MLP_SWIGLU", crate::fused_args_draft::D_MLP_SWIGLU as usize),
    ("D_CANDIDATE_PROJ", crate::fused_args_draft::D_CANDIDATE_PROJ as usize),
    ("D_TAP_HC_MEAN_BATCH", crate::fused_args_draft::D_TAP_HC_MEAN_BATCH as usize),
    ("D_EXTRACT_STREAM0", crate::fused_args_draft::D_EXTRACT_STREAM0 as usize),
    ("D_KV_PREP_BF16", crate::fused_args_draft::D_KV_PREP_BF16 as usize),
    ("D_EMBED_BATCH", crate::fused_args_draft::D_EMBED_BATCH as usize),
    ("D_VEC_ADD", crate::fused_args_draft::D_VEC_ADD as usize),
    ("D_LM_HEAD_PART", crate::fused_args_draft::D_LM_HEAD_PART as usize),
    ("D_LM_HEAD_REDUCE", crate::fused_args_draft::D_LM_HEAD_REDUCE as usize),
];

/// What the device mirror declares for each authority row, and how many of the
/// pairs above actually tie, both counted at compile time.
const RG_WINDOW_ID_MIRROR: [usize; RG_WINDOW_ID_N] = rg_mirror_values();
const RG_WINDOW_ID_TIED: usize = {
    let mut n: usize = 0;
    let mut i: usize = 0;
    while i < RG_WINDOW_ID_AUTHORITY.len() {
        if RG_WINDOW_ID_MIRROR[i] == RG_WINDOW_ID_AUTHORITY[i].1 {
            n += 1;
        }
        i += 1;
    }
    n
};

const _: () = assert!(
    RG_WINDOW_ID_TIED == RG_WINDOW_ID_AUTHORITY.len(),
    "W07 one-map-authority: the rustgpu window-id mirror (rustgpu/src/kernels/fused.rs) and this \
     crate's slot map disagree on a stage id, or the mirror declares a name owed here in a form \
     the compile-time parse cannot read. Fix the mirror; do not delete a row here."
);

/// Is absolute blob word `word` inside the unallocated reserve
/// `[2368, 4096)` **and** not a word the prefill band has declared a producer
/// for? `true` means neither declaration table names a producer for its window
/// and no `PREFILL_WORD_CLAIMS` row names the word, so it reaches the device as
/// the zero build step (1) left it — which is what lets the composed round take
/// word 2368 without moving a base, prefill or drafter operand.
const fn word_is_unallocated(word: usize) -> bool {
    word >= UNALLOCATED_FIRST_WORD
        && word < UNALLOCATED_LAST_WORD_PLUS
        && !word_has_prefill_producer(word)
}

/// The producer that owns window `sid`, read out of [`UNIFIED_SLOT_MAP`] — the
/// one table, both halves. `"<unowned>"` and `"<two producers>"` stay as answers
/// for an id outside `0..D_MAX` and as the shape the fold now makes illegal;
/// `tests::every_base_window_has_exactly_one_producer` still asserts neither
/// ever comes back for a real id.
fn owner_of(sid: usize) -> &'static str {
    match UNIFIED_SLOT_MAP.get(sid) {
        Some(row) if row.claims == 1 => row.owner,
        Some(_) => "<two producers>",
        None => "<unowned>",
    }
}

/// The only window this file writes into is SID 16's, and only its four counter
/// words: an overlay on [`P_MOE`]'s router window, documented as last-write-wins
/// in ARGS-SLOT-MAP §4 C2 and re-checked by [`FusedArgs::check_frozen_map`].
const ORCHESTRATOR_OVERLAY_ON: usize = S_MOE_ROUTER;

/// Windows a wave-1 builder still writes even though their declared owner is a
/// fill module. Each entry is `(builder, owner, windows)`; slices 9 (`head` ->
/// `ple`/`tail`), 10 (`ffn` -> `moe`) and 11 (`attn` -> `gdn`/`qsa`) shrink this
/// list to empty by delegating, and a duplicate NOT on this list is a hard
/// failure in [`assert_slot_discipline`]. Values are the same operands, so the
/// blob is unchanged either way; the list exists to make the overlap visible.
///
/// Slice 9's PLE half of that shrink has LANDED: the
/// `("build_fused_args_head_static", P_PLE, &[21, 22, 23, 24, 25])` row this
/// list used to open with declared an overlap `fused_args_head.rs:834-840`
/// deleted, so it described a writer that no longer exists while the window it
/// named had NO producer at all — which is precisely how
/// `report_producers`' "left to the wave-1 builder that still writes it" read as
/// a clean hand-off on the served boot (record/fuse/sat3/WE-F1.md, "Next move"
/// item 3). 1344..1664 now has exactly one producer, `fill_fused_args_ple`,
/// reached because `native_engine.rs`'s `install_fused_operands` installs the
/// `ple` operand set; nothing duplicates it, so nothing belongs here.
const WAVE1_TRANSITIONAL_DUPES: &[(&str, &str, &[usize])] = &[
    // 0 and 19 left this list with their owner row: head writing them is no
    // longer a duplicate of `P_TAIL`'s claim, and `assert_slot_discipline`
    // debug_asserts that every SID named here is still in `windows_of(owner)`.
    ("build_fused_args_head_static", P_TAIL, &[20, 31, 33, 34]),
    ("build_fused_args_ffn", P_MOE, &[16, 17, 18, 26, 32, 35]),
    ("build_fused_args_attn", P_GDN, &[5, 6, 7, 8, 9]),
    ("build_fused_args_attn", P_QSA, &[10, 11, 12, 15]),
];

/// Windows claimed by `owner`, read out of the same one table: every id whose
/// single owner label is `owner`, in id order (empty when the owner label is
/// wrong — the tests treat an empty list as a declaration that vanished). A
/// drafter label names exactly the one id spelled into it;
/// [`P_DRAFT_UNWIRED`] names three.
fn windows_of(owner: &str) -> Vec<usize> {
    UNIFIED_SLOT_MAP
        .iter()
        .filter(|row| row.owner == owner)
        .map(|row| row.sid)
        .collect()
}

// ---------------------------------------------------------------------------
// Word-level ownership: who owns EACH word of a window a producer shares.
//
// `owner_of` answers "one producer per window", which is the right rule for
// SID 5's window but the wrong granularity for three cases this file used to
// describe only in prose:
//
// * SID 20 (`S_SAMPLE`), whose twelve live words come from THREE functions —
//   `fill_fused_args_tail` and `build_fused_args_head_static` both write the
//   seven static operand words 1280..1286 with the same values, and
//   `stamp_fused_args_head_token` owns the five per-token words 1287..1291
//   afterwards. Different words, so the split is declared here; the overlap is
//   declared in [`SHARED_WORD_CLAIMS`] and is the ONLY place a same-window pair
//   of base fills may co-claim.
// * SID 16, whose first four words are this file's counter overlay on the MoE
//   fill's router block.
// * every wired drafter window, where slice 42's mirror and slice 12's weight
//   band are two producers of one window and the band's extent is a per-stage
//   `[lo, hi)` the drafter module already computes.
//
// The inventory is DERIVED, never hand-copied: the drafter rows come from
// `fused_args_draft_weights::slot_class`, which is total and disjoint by its own
// test, so this file cannot drift from the partition it is describing.
// ---------------------------------------------------------------------------

/// One producer's claim on `[lo, hi)` of `sid`'s window (window-relative words).
#[derive(Clone, Copy)]
struct WordClaim {
    owner: &'static str,
    sid: usize,
    lo: usize,
    hi: usize,
}

/// A span of one window `owner` produces.
const fn span(owner: &'static str, sid: usize, lo: usize, hi: usize) -> WordClaim {
    WordClaim { owner, sid, lo, hi }
}

/// The seven static sampler words of SID 20, in window-relative words: the
/// drafter/tail-side constant `FIRST_TOKEN_SLOT` is authority (this file does
/// not restate it), and the const asserts below tie it to `PER_TOKEN_LO`.
const SAMPLER_STATIC_WORDS: usize = crate::fused_args_tail::FIRST_TOKEN_SLOT;
/// The five per-token sampler words that follow them.
const SAMPLER_TOKEN_WORDS: usize =
    crate::fused_args_tail::LAST_TOKEN_SLOT - crate::fused_args_tail::FIRST_TOKEN_SLOT + 1;
const _: () = assert!(
    win_lo(S_SAMPLE) + SAMPLER_STATIC_WORDS == PER_TOKEN_LO,
    "tail's FIRST_TOKEN_SLOT is exactly this file's PER_TOKEN_LO"
);
const _: () = assert!(
    win_lo(S_SAMPLE) + SAMPLER_STATIC_WORDS + SAMPLER_TOKEN_WORDS == PER_TOKEN_HI,
    "and its LAST_TOKEN_SLOT ends exactly at PER_TOKEN_HI"
);
/// How many words of SID 16 the MoE fill's router block covers: through the
/// last word `fused_args_ffn::router` declares (`A_ASC`).
const ROUTER_BLOCK_WORDS: usize =
    crate::fused_args_ffn::router::A_ASC + 1 - crate::fused_args_ffn::router::BASE;
const _: () = assert!(
    ROUTER_BLOCK_WORDS > ORCHESTRATOR_WRITES.len() && ROUTER_BLOCK_WORDS <= ARG_STRIDE,
    "the counter overlay is a strict prefix of the router block, which is one window"
);

/// `(a, b, sid, why)`: the pairs that may legitimately co-claim WORDS of
/// `sid`'s window. Deliberately tiny — an accidental overlap fails, which is
/// the point; adding a row here is a declaration that a window is shared, not
/// a way to switch the check off.
const SHARED_WORD_CLAIMS: &[(&str, &str, usize, &str)] = &[
    (
        P_TAIL,
        P_HEAD,
        S_SAMPLE,
        "wave-1 transitional dupe at word granularity: both write the SAME seven static \
         sampler operands with the SAME values (fused_args_tail.rs:506-512 vs \
         fused_args_head.rs:725-731), and head runs after the fills, so head wins",
    ),
    (
        P_MOE,
        P_ORCH,
        S_MOE_ROUTER,
        "the documented last-write-wins counter overlay (ARGS-SLOT-MAP §4 C2): this file's \
         four counter words sit inside the MoE fill's router block",
    ),
];

/// The full declared word inventory. Value-independent by design: the same
/// result must come out of an all-zero mirror and of a built one, so the gate
/// can run before any fill has had its operands installed.
fn word_claims() -> Vec<WordClaim> {
    // --- base: only the windows two producers genuinely share ---------------
    let mut v: Vec<WordClaim> = vec![
        span(P_TAIL, S_SAMPLE, 0, SAMPLER_STATIC_WORDS),
        span(P_HEAD, S_SAMPLE, 0, SAMPLER_STATIC_WORDS),
        span(
            P_HEAD_STAMP,
            S_SAMPLE,
            SAMPLER_STATIC_WORDS,
            SAMPLER_STATIC_WORDS + SAMPLER_TOKEN_WORDS,
        ),
        span(P_MOE, S_MOE_ROUTER, 0, ROUTER_BLOCK_WORDS),
        span(P_ORCH, S_MOE_ROUTER, 0, ORCHESTRATOR_WRITES.len()),
    ];
    // --- drafter: every word of every window, derived from the partition ----
    for sid in D_BASE..D_MAX {
        if drafter_id_is_wired(sid) {
            for off in 0..ARG_STRIDE {
                use crate::fused_args_draft_weights::SlotClass as C;
                let owner = match crate::fused_args_draft_weights::slot_class(sid, off) {
                    C::Weight => P_DRAFTW,
                    C::Slab => {
                        // Only reachable at id 95, which is NOT wired, so the
                        // partition cannot hand it to a mirror claim.
                        debug_assert_eq!(sid, D_DRAFT_OUT_SID);
                        P_DRAFT_OUT
                    }
                    // Param / Const / Stamp / Marker / Reserved: slice 42's,
                    // including the band's own padding gaps, which its zero
                    // loop writes deterministically.
                    _ => draft_owner(sid),
                };
                v.push(span(owner, sid, off, off + 1));
            }
            // Slice 42's DECLARED double writes: the words it still puts a
            // value in even though the partition owns them as weight pointers
            // (`HOST42_MOVES_OUT`). Each is an admitted collision with
            // `P_DRAFTW` and nothing else may be admitted this way.
            for (msid, lo, hi, _what) in crate::fused_args_draft_weights::HOST42_MOVES_OUT.iter() {
                if *msid == sid {
                    v.push(span(draft_owner(sid), sid, *lo, *hi));
                }
            }
        } else if sid == D_DRAFT_OUT_SID {
            v.push(span(P_DRAFT_OUT, sid, 0, D_DRAFT_OUT_WORDS));
            v.push(span(P_DRAFT_UNWIRED, sid, D_DRAFT_OUT_WORDS, ARG_STRIDE));
        } else {
            v.push(span(P_DRAFT_UNWIRED, sid, 0, ARG_STRIDE));
        }
    }
    v
}

/// True when a co-claim of `word` by the owners in `owners` is declared rather
/// than accidental. Two routes only: a [`SHARED_WORD_CLAIMS`] pair for this
/// exact window, or the weight-band double write slice 42 declares for this
/// exact id — and never three owners at once, so a third claimant on a shared
/// word is a failure even where the first two are admitted.
fn overlap_is_admitted(word: usize, owners: &[&'static str]) -> bool {
    if owners.len() != 2 {
        return false;
    }
    let sid = sid_of(word);
    let off = word - win_lo(sid);
    for (a, b, w, _why) in SHARED_WORD_CLAIMS.iter() {
        if *w == sid && owners.contains(a) && owners.contains(b) {
            return true;
        }
    }
    if owners.contains(&P_DRAFTW) && owners.contains(&draft_owner(sid)) && drafter_id_is_wired(sid)
    {
        return crate::fused_args_draft_weights::HOST42_MOVES_OUT
            .iter()
            .any(|(msid, lo, hi, _)| *msid == sid && off >= *lo && off < *hi);
    }
    false
}

/// The first undeclared two-owner word, if any, as a message. Split out of
/// [`assert_word_claims`] so `tests::two_drafter_ids_cannot_claim_one_word` can
/// feed it a synthetic inventory: the detector, not the data, is what that test
/// proves works.
fn word_claim_conflict(claims: &[WordClaim]) -> Option<String> {
    let mut pairs: Vec<(usize, &'static str)> = Vec::new();
    for c in claims.iter() {
        debug_assert!(
            c.lo < c.hi && c.hi <= ARG_STRIDE,
            "claim {} [{}, {}) is not a non-empty span of SID {}'s {ARG_STRIDE}-word window",
            c.owner,
            c.lo,
            c.hi,
            c.sid
        );
        let first = win_lo(c.sid) + c.lo;
        let last = win_lo(c.sid) + c.hi - 1;
        debug_assert!(
            sid_of(first) == c.sid && sid_of(last) == c.sid,
            "claim {} of SID {}'s [{}, {}) leaves that window",
            c.owner,
            c.sid,
            c.lo,
            c.hi
        );
        for off in c.lo..c.hi {
            pairs.push((win_lo(c.sid) + off, c.owner));
        }
    }
    pairs.sort_unstable();
    let mut i = 0;
    while i < pairs.len() {
        let word = pairs[i].0;
        let mut owners: Vec<&'static str> = Vec::new();
        while i < pairs.len() && pairs[i].0 == word {
            if !owners.contains(&pairs[i].1) {
                owners.push(pairs[i].1);
            }
            i += 1;
        }
        if owners.len() > 1 && !overlap_is_admitted(word, &owners) {
            let who = owners.join(" AND ");
            return Some(format!(
                "word {word} (SID {}, window word {}) has {} producers: {who}. One word cannot \
                 hold two operands: the blob's value for it depends on the order the producers \
                 ran in, and only a declared [`SHARED_WORD_CLAIMS`] pair or a \
                 `HOST42_MOVES_OUT` band double-write is admitted.",
                sid_of(word),
                word - win_lo(sid_of(word)),
                owners.len()
            ));
        }
    }
    None
}

/// The first drafter word with NO declared producer, if any. The drafter region
/// is where this is provable: `fill_fused_args_draft` zeroes and fills whole
/// windows, `bind_draft_weights` owns the band words, and
/// `native_engine.rs` owns id 95's slab, so a word nobody claims means a stage
/// reading a value no producer wrote — the SID 36 defect, in the drafter half.
fn drafter_words_without_producer(claims: &[WordClaim]) -> Option<String> {
    // A coverage flag per blob word, so this is linear in the claims rather
    // than in claims x words (it runs once per `build`, on 2048 drafter words).
    let mut covered = vec![false; BLOB_WORDS];
    for c in claims.iter() {
        if c.sid >= D_MAX || c.hi > ARG_STRIDE || c.lo >= c.hi {
            continue; // `word_claim_conflict` is what reports a malformed span
        }
        for off in c.lo..c.hi {
            covered[win_lo(c.sid) + off] = true;
        }
    }
    for (word, &is_covered) in covered
        .iter()
        .enumerate()
        .take(BLOB_WORDS)
        .skip(BASE_REGION_WORDS)
    {
        if !is_covered {
            return Some(format!(
                "drafter word {word} (SID {}, window word {}) has no declared producer: stage {} \
                 would read the zeros build step 1 left",
                sid_of(word),
                word - win_lo(sid_of(word)),
                sid_of(word)
            ));
        }
    }
    None
}

/// The word-level half of [`assert_slot_discipline`]: no undeclared overlap,
/// and no unproduced drafter word. Reads no blob values, so it says the same
/// thing before and after the fills have had their operands.
#[track_caller]
fn assert_word_claims() {
    let claims = word_claims();
    debug_assert!(
        !claims.is_empty(),
        "the word-claim inventory is empty: the ownership tables were deleted, not rewritten"
    );
    let conflict = word_claim_conflict(&claims);
    debug_assert!(
        conflict.is_none(),
        "{}",
        conflict.as_deref().unwrap_or("<none>")
    );
    let unproduced = drafter_words_without_producer(&claims);
    debug_assert!(
        unproduced.is_none(),
        "{}",
        unproduced.as_deref().unwrap_or("<none>")
    );
    // Every admitted overlap must stay confined to the words it was declared
    // for: a `HOST42_MOVES_OUT` row that names a non-weight word is a stale
    // declaration (slice 42 no longer duplicates there, or the band moved), and
    // a row for an unwired id has no producer at all.
    for (sid, lo, hi, what) in crate::fused_args_draft_weights::HOST42_MOVES_OUT.iter() {
        debug_assert!(
            drafter_id_is_wired(*sid),
            "HOST42_MOVES_OUT names id {sid} ({what}), which has no mirror producer"
        );
        debug_assert!(
            *lo < *hi && *hi <= ARG_STRIDE,
            "HOST42_MOVES_OUT row {sid} [{lo}, {hi}) ({what}) is not a non-empty run of window \
             words"
        );
        for off in *lo..*hi {
            debug_assert!(
                crate::fused_args_draft_weights::slot_class(*sid, off)
                    == crate::fused_args_draft_weights::SlotClass::Weight,
                "HOST42_MOVES_OUT row {sid} word {off} ({what}) is not a weight word: the \
                 declared double write lands on a word the mirror owns alone, so admitting it \
                 would hide a real conflict instead of explaining one"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Operands for the base fill modules.
//
// `hc` and `moe` are derivible from a snapshot that is ALREADY installed and
// already reachable from here — `fused_args_ffn::ffn_operands()` is
// `pub(crate)` and its `FfnBuffers`/`FfnTables`/`FfnLayer0` carry every address
// those two fills need, so this file maps them and needs no new seam.
// `gdn`, `qsa`, `ple` and `tail` are not: the attention half's `installed()` is
// private (CONTRACT.md: report the need, do not reach across a module
// boundary), and the PLE/tail operands (`cm.ple_*`, `d_ple_*`,
// `d_sess_ple_hist`, `cm.lm_head{,_s}`, `d_block_max_*`, `d_token`) exist only
// as private `NativeModel` fields. So they arrive through the one installer
// hook below, which is the seam slice 15 calls.
// ---------------------------------------------------------------------------

/// Operand sets [`FusedArgs::build`] cannot derive from an installed snapshot.
/// `None` means "not wired yet", and `build` then leaves that fill module's
/// windows to the wave-1 builder that still writes them, which
/// [`WAVE1_TRANSITIONAL_DUPES`] already declares — for a window on NO row of
/// that list (SIDs 21..25 before WE-F4, whose duplicate head.rs deleted) the
/// same `None` instead means a window nothing writes at all, which is the shape
/// a null-guarded stage refuses on in silence.
///
/// `gdn`/`qsa`/`tail`/`hc_taps` are still `None` on the served boot; `ple` and
/// `draft_weights` are installed by `native_engine.rs`'s `install_fused_operands`
/// (the latter from the `FusedDraftSide` snapshot `install_fused_draft_side`
/// returns, which is why that call runs first).
#[derive(Default)]
pub(crate) struct FusedBaseOperands {
    /// Needs the attention half's device `u64[36]`/`u64[12]` table bases
    /// (`set_fused_attn_table_dev` products) plus the GDN activation buffers.
    pub gdn: Option<crate::fused_args_gdn::GdnFusedOperands>,
    /// Needs `QsaFusedOperands::k8v4(kv8, AKS_QSA_KV)` plus the same half's
    /// table bases and the q_idx-ordered banks.
    pub qsa: Option<crate::fused_args_qsa::QsaFusedOperands>,
    /// Needs `cm.ple_key/value/norm_*/conv`, `d_ple_*`, `cm.ple_mult/offsets/
    /// vocab`, `d_ple_shard_w/s`, `d_ple_params` and `sess[si].ple`.
    /// INSTALLED (WE-F4): the serving boot passes `sess[0].ple`, because the
    /// one-launch program addresses session 0 only, exactly as `dt[71]` does —
    /// see `fused_args_head.rs:89-96` for the requirement this field inherits.
    pub ple: Option<crate::fused_args_ple::PleFusedOperands>,
    /// Needs `cm.lm_head`, `cm.lm_head_s`, `d_block_max_val/idx`, `d_token`,
    /// `d_logits` and the baked `vocab/hidden/head_lr/nb` scalars.
    pub tail: Option<crate::fused_args_tail::TailFusedOperands>,
    /// The base->drafter tap region `fill_fused_args_hc` writes the head tap
    /// into (`d_taps`, rows this launch fills, rows allocated).
    pub hc_taps: Option<crate::fused_args_hc::HcTapRegion>,
    /// The drafter weight bank, extracted once at load; `build` forwards it to
    /// `bind_draft_weights` (slice 12) inside the same single upload.
    pub draft_weights: Option<crate::fused_args_draft_weights::DraftWeightBindings>,
}

static BASE_OPERANDS: std::sync::OnceLock<FusedBaseOperands> = std::sync::OnceLock::new();

/// Install the operand sets [`FusedArgs::build`] cannot derive. Call ONCE, at
/// load, after `build_mega` and after `install_ffn_operands(..)` /
/// `set_fused_attn_sources(..)` (the two halves' own snapshots are what the
/// `hc`/`moe` fills read through this file). Once-only for the same reason the
/// FFN snapshot is: a captured graph baked the addresses these produce.
pub(crate) fn install_fused_base_operands(o: FusedBaseOperands) -> Result<()> {
    if BASE_OPERANDS.set(o).is_err() {
        bail!(
            "fused base operands are already installed (a re-bind needs a new process, \
             a new blob upload and a new graph capture)"
        );
    }
    Ok(())
}

/// The installed hook, if slice 15 has called it.
pub(crate) fn fused_base_operands() -> Option<&'static FusedBaseOperands> {
    BASE_OPERANDS.get()
}

// ---------------------------------------------------------------------------
// THE PREFILL OPERAND HOOK (WAVE11-P1 / PF02 items 3 and 5).
//
// `install_fused_base_operands` is the DECODE seam: its absence is what the
// refusal at `fill_base_regions` (site `fused_args.rs:2304`, arm=DECODE) names,
// because without it the gdn/qsa/ple/tail windows "reach the device as the zeros
// build step cleared" and a null-guarded stage refuses in silence. The prefill
// band is now writable, so it must earn the SAME loud failure: a `fused_prefill`
// launch against a band nobody installed is refused here, at the launch, by name
// and coordinates — never as a zero read.
// ---------------------------------------------------------------------------

/// What the prefill launch needs this file to bake into the band. Addresses, not
/// tiles: the tiles themselves are the existing 128-deep `Batch` lane
/// (`native_engine.rs:4301-4350`, P0-C7 item 2), so installing this hook costs
/// ZERO new device bytes.
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct FusedPrefillOperands {
    /// The frozen width law (BRIEF-P1 §2.3): must be exactly [`PRE_W`]. A chunk
    /// of 3 rows still runs the 16-row program, so a different value here is a
    /// lane that skipped rows instead of masking them.
    pub pre_w: u32,
    /// Layers the blob was built for.
    pub n_layers: u32,
    /// Boundaries the launch will execute, from `fused.rs`'s
    /// `n_bound_prefill(n_layers)` (PF01). The odometer law: if this disagrees
    /// with the mirror below, NO boundary is `last`, the epoch never turns and
    /// 376 resident CTAs hang — invisible to a bit diff (`fused.rs:1638-1649`).
    pub n_bound: u32,
    /// The counter pointers of THIS launch. They are the same allocation the
    /// decode program uses; the bank line inside it is `PREFILL_BANK`'s, which
    /// [`prefill_counters_exist`] proves is actually allocated.
    pub done: u64,
    pub grp: u64,
    pub epoch: u64,
    // WAVE12 F3: `layer_table_dev` and its allocator are DELETED. Word 3716 is the
    // router's `P_K0`; a host pointer parked there was a silent corruption.
}

static PREFILL_OPERANDS: std::sync::OnceLock<FusedPrefillOperands> = std::sync::OnceLock::new();

/// Publish the prefill hook. Call ONCE, at load, beside
/// [`install_fused_base_operands`]; once-only for the same reason (a captured
/// graph baked these addresses). The width and the boundary total are checked
/// HERE, at the seam, so a blob and a launch cannot disagree later.
pub(crate) fn install_fused_prefill_operands(o: FusedPrefillOperands) -> Result<()> {
    if o.pre_w == 0 || o.pre_w > PRE_W_MAX {
        bail!(
            "AKS_FUSED=1 refuses the PREFILL fused arm: install_fused_prefill_operands was \
             handed pre_w = {}, which is outside 1..={PRE_W_MAX} (PRE_W = {PRE_W}, \
             PRE_W_MAX = {PRE_W_MAX}).",
            o.pre_w
        );
    }
    if o.n_bound == 0 {
        bail!(
            "AKS_FUSED=1 refuses the PREFILL fused arm: n_bound = 0 means the caller wants \
             `fused_prefill` to derive its own total, which this seam cannot check. Pass \
             `n_bound_prefill(n_layers)` from rustgpu/src/kernels/fused.rs explicitly."
        );
    }
    check_prefill_n_bound(o.n_bound, o.n_layers)?;
    if PREFILL_OPERANDS.set(o).is_err() {
        bail!(
            "fused prefill operands are already installed (a re-bind needs a new process, \
             a new blob upload and a new graph capture)"
        );
    }
    Ok(())
}

/// The installed prefill hook, if PF03's seam has called it.
pub(crate) fn fused_prefill_operands() -> Option<&'static FusedPrefillOperands> {
    PREFILL_OPERANDS.get()
}

// ---------------------------------------------------------------------------
// THE PER-CHUNK PREFILL INSTALLER (WAVE12 row H — the seam of rows A..G).
//
// F2 is the whole design. `aux` is a dead parameter on every fused entry, so a
// chunk's facts cannot ride the launch: they ride the ONE blob the launch reads,
// pushed by ONE [`FusedArgs::upload`] per chunk (48 KiB — and legal, because
// `launch_prefill` launches the entry directly instead of replaying a captured
// node whose baked address is the only thing a graph would freeze). The decode
// lane already does exactly this per token (`stamp_token` then `upload`); this is
// its prefill twin, except that the per-chunk words are written by the FAMILY
// FILLS rather than by one head stamper, so what this file owns is the ORDER, the
// REFUSALS and the single PUSH — never a family's word values (F6).
//
// F4 is the calling law: every builder takes plain `u64`/`usize` values. The
// ones that are chunk facts are packed into [`FusedPrefillChunkFacts`] here; the
// device addresses arrive as [`FusedPrefillChunkInputs`], populated by
// `native_engine.rs`'s `fused_prefill_inputs` (one function per family) so this
// file still sees no engine internal. All eight call sites are unconditional: a
// family this installer skipped would reach the device as cleared zeros, which is
// the one outcome this wave calls a FAIL. Four of the eight refuse a null operand
// in a way the seam can propagate (embed / QSA / HC clear the window and let the
// stage refuse, attention returns `Err`); the three that refuse by PANIC and the
// GDN band — whose null instead reaches the device as a mid-launch `trap` that
// names no operand — are all pre-graded by
// [`prefill_panicking_operand_gaps`], because an abort after rows A..E have
// written and a killed context after the stamp are each neither a refusal nor a
// stampable band (W12-INTEGRATE, extended by N02).
// ---------------------------------------------------------------------------

/// The chunk facts the band is stamped from: the real row count, the session slot,
/// the chunk's first absolute position, the two descriptor tables and THIS launch's
/// counter triple. `w` is a MASK count, never a trip count (F5).
#[derive(Clone, Copy, Debug)]
pub(crate) struct FusedPrefillChunkFacts {
    /// Real rows in this chunk, `1..=PRE_W`.
    pub w: u64,
    /// The frozen width law the program still executes, tail masked (F5).
    pub pre_w: u64,
    /// This launch's own prefill counter bank `done` base (A9).
    pub done: u64,
    pub n_layers: u64,
}

/// One plain value per operand of the `[37, 64)` band that is NOT a chunk fact:
/// the device addresses the prefill stages dereference. Every field is a `u64`
/// device base or a `usize` count/stride, so the args layer still sees no engine
/// internal (F4). `Default` is the UNARMED shape and each family's own guard
/// turns it into a cleared window or a loud refusal — never a half-written band
/// (F6). [`crate::native_engine::fused_prefill_inputs`] owns populating it; a
/// field left at 0 there is a named gap, not a value.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FusedPrefillChunkInputs {
    pub(crate) embed: PrefillEmbedInputs,
    pub(crate) ple: PrefillPleInputs,
    pub(crate) gdn: PrefillGdnInputs,
    pub(crate) qsa: PrefillQsaInputs,
    pub(crate) attn: PrefillAttnInputs,
    pub(crate) hc: PrefillHcInputs,
    pub(crate) moe: PrefillMoeInputs,
    pub(crate) ffn: PrefillFfnInputs,
}

/// SID 37 `P_EMBED` — `fused_st_embed::run_pre` words 0/1/2; word 3 (`w`) is a
/// chunk fact, never a constant.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PrefillEmbedInputs {
    pub(crate) d_embed_table: u64,
    pub(crate) d_tok_bank: u64,
    pub(crate) d_res: u64,
}

/// SIDs 38..=42 — the five chunk tile bases plus the token bank and the packed
/// predecessor pair. The static weights and `dt[71]` ring come from the
/// installed decode snapshot, so the cross-check words agree with the launch's
/// `dt` by construction.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PrefillPleInputs {
    pub(crate) b_ple_emb: u64,
    pub(crate) b_ple_key: u64,
    pub(crate) b_ple_val: u64,
    pub(crate) b_ple_gated: u64,
    pub(crate) b_res: u64,
    pub(crate) d_tok_bank: u64,
    /// W12C-C3 — LANDED, and not as an address. The device is the authority:
    /// the prefill gather reads word 38.7 as a SCALAR (`cx.a64`, not the
    /// `cx.ap::<T>()` pointer cast the real bases get) and splits it
    /// `p1 = prev as u32` = newest predecessor (current-1),
    /// `p2 = (prev >> 32)` = oldest (current-2), at
    /// rustgpu/src/kernels/fused_st_ple_gather.rs:482-484; `mg_ple_gather`
    /// consumes them as `ctx = [tok, prev1, prev2, 0]` (`:210`, `:233-234`).
    /// It is a per-CHUNK seed, not a per-row bank: only row 0 (`prev1`, `prev2`)
    /// and row 1 (`prev2`) read it — rows >= 2 take their predecessors from
    /// `d_tok_bank` (word 38.6) at a pitch of ONE u32 per row
    /// (`toks.add(lr - 1)` / `toks.add(lr - 2)`, `:493-495`). So no `CudaSlice`
    /// predecessor bank was added: a base address here would be read as a token
    /// id, the invented-address corruption F6 refuses, and rows 2..15 of such a
    /// bank would be dead (F5). The producer supplies the packed pair for this
    /// chunk's row 0 from the `prev2: &[[u32; 2]]` slice `prefill_chunk`
    /// threads (`native_engine.rs`, `pre_inputs_ple`).
    pub(crate) prev_packed: u64,
    /// Optional verify PLE snapshot ring (`42.9`, `[VERIFY_PAD_MAX][9][10240]` f32).
    /// `(0, 0)` disables snapshot writes (`#562`).
    pub(crate) d_ple_ring: u64,
    /// Stride in f32 elements between verify rows in `d_ple_ring` (`42.10`, `>= 92_160` when armed).
    pub(crate) ple_ring_stride: u64,
    /// Session-specific `model.sess[si].ple` ring (slot 2692 = P_PLE_CONV + 4).
    pub(crate) d_sess_ple_hist: u64,
    /// Wide-`W` (`38+8`): packed-row NVFP4+UE8M0 VRAM staging buffer (`d_ple_raw[slot]`; `0` = HMM).
    pub(crate) d_ple_raw_buf: u64,
    /// Wide-`W` (`38+9`): `0` = HMM gather, `1` = packed-row VRAM dequant.
    pub(crate) ple_gather_mode: u64,
    /// Wide-`W` (`42+11`): double-buffered `sess[si].ple_alt` destination (`0` = legacy serial).
    pub(crate) d_ple_hist_dst: u64,
}

/// SIDs 43..=47 — eight per-layer activation tables, the two activation
/// vectors, the seven `PRE_W`-row chunk tiles, the history pool and the two
/// L2/residual result banks, plus the ten `P_GDN_STEP` (47) operands S47's
/// sibling builder takes (`b_qs`..`gdn_row0`; the ring pair is one optional
/// leg, `(0, 0)` = OFF). `done` and the row count are chunk facts.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PrefillGdnInputs {
    pub(crate) gdn_qkv_table: u64,
    pub(crate) gdn_qkv_s_table: u64,
    pub(crate) gdn_z_table: u64,
    pub(crate) gdn_z_s_table: u64,
    pub(crate) gdn_alpha_table: u64,
    pub(crate) gdn_alpha_s_table: u64,
    pub(crate) gdn_beta_table: u64,
    pub(crate) gdn_beta_s_table: u64,
    pub(crate) d_a_log: u64,
    pub(crate) d_dt_bias: u64,
    pub(crate) b_cur: u64,
    pub(crate) b_qkv: u64,
    pub(crate) b_z: u64,
    pub(crate) b_alpha: u64,
    pub(crate) b_beta: u64,
    pub(crate) b_decay: u64,
    pub(crate) b_beta_s: u64,
    pub(crate) b_conv: u64,
    pub(crate) b_conv_halo: u64,
    pub(crate) d_gdn_hist_pool: u64,
    pub(crate) gdn_hist_res: u64,
    pub(crate) gdn_l2_res: u64,
    // ---- the ten `P_GDN_STEP` (47) operands WAVE12B row S47 owes (W12C row C1) ----
    // One field per blob word of window 47 that 43 does not already feed; the
    // word is 47*64 + offset = 3008 + offset and the read sites are all in
    // `rustgpu/src/kernels/fused_st_gdn_step.rs::run_pre` (consts :385-414,
    // read once into `PreOps` at :718-733).
    /// 47+0 (blob 3008, `W_QS` :387, read at :722, row-walked `row * QK_STRIDE`
    /// at :571): the chunk's q bank, `model.b.qs` f32 [T][2048].
    pub(crate) b_qs: u64,
    /// 47+1 (blob 3009, `W_KS` :389, read at :723, `row * QK_STRIDE` at :570):
    /// the chunk's k bank, `model.b.ks` f32 [T][2048].
    pub(crate) b_ks: u64,
    /// 47+2 (blob 3010, `W_VS` :391, read at :724, `row * V_STRIDE` at :572):
    /// the chunk's v bank, `model.b.vs` f32 [T][6144].
    pub(crate) b_vs: u64,
    /// 47+3 (blob 3011, `W_STATE` :393, read at :726 with the in-kernel
    /// `g * STATE_SLICE` block): the per-session recurrent state pool base.
    pub(crate) d_gdn_state: u64,
    /// 47+4 (blob 3012, `W_OUT` :395, read at :727, written at :619 / poisoned
    /// at :762): this chunk's GDN result tile, `model.b.gdn_out` f32 [T][6144].
    pub(crate) b_gdn_out: u64,
    /// 47+8 (blob 3016, `W_GAMMA` :404, dereferenced at :720 + `(*gtab.add(g))`
    /// :730): the device `u64[36]` gamma-table base (attn table id 8).
    pub(crate) d_gdn_gamma_table: u64,
    /// 47+9 (blob 3017, `W_NCTR` :406, read at :731): the `u64[48]` per-head
    /// arrival counter base.
    pub(crate) d_gdn_fused_ctr: u64,
    /// 47+10 (blob 3018, `W_RING` :408, read at :732): the ring snapshot bank;
    /// 0 together with a 0 stride IS the port's documented leg-OFF state (:523).
    pub(crate) d_gdn_ring: u64,
    /// 47+11 (blob 3019, `W_RING_STRIDE` :410, read at :733): the ring row
    /// stride in f32; 0 disables the leg (`ring_stride > 0 && !ring.is_null()`).
    pub(crate) gdn_ring_stride: u64,
    /// 47+12 (blob 3020, `W_T0` :412, read at :718): this chunk's FIRST ROW
    /// inside the `[T][...]` banks above (row `t` is `row0 + t`, :568). 0 is
    /// legal; the `row0 + w <= PREFILL_CHUNK_MAX` law is asserted in
    /// `native_engine.rs::pre_inputs_gdn`, not here (F4).
    pub(crate) gdn_row0: u64,
    // ---- Wide-`W` (`WIDE_W_ABI_CONTRACT.md` §2.2) GDN TC extensions (0 = legacy) ----
    /// `43+25`: pre-quantized E4M3 `b.cur` (`b.cur_e4m3`; `0` = FP32 fallback).
    pub(crate) b_cur_e4m3: u64,
    /// `43+26`: pre-quantized UE8M0 scales for `b.cur` (`b.cur_sc`).
    pub(crate) b_cur_sc: u64,
    /// `43+27`: `PQ_FLAGS` (bit 0 `wide_tc_mxfp8`, bit 1 `dual_e4m3_residual`, bit 2 `emit_log_decay_gamma`).
    pub(crate) pq_flags: u64,
    /// `44+4` / `47+14`: BF16 conv output (`b.conv_bf16`; `0` = FP32 only).
    pub(crate) b_conv_bf16: u64,
    /// `47+15`: WY chunked GDN scratch (`b.gdn_wy`, `[ceil(W/64)][48][40 KiB]`).
    pub(crate) d_gdn_wy_scratch: u64,
    /// `47+16`: fused MXFP8 E4M3 `b.gdn_out` (`b.gdn_out_e4m3`).
    pub(crate) b_gdn_out_e4m3: u64,
    /// `47+17`: fused UE8M0 scales for `b.gdn_out` (`b.gdn_out_sc`).
    pub(crate) b_gdn_out_sc: u64,
    /// `47+18`: `PRE_SUB_BAR` done pointer (`0` auto-fills from `args.pre_sub_done_ptr()`).
    pub(crate) sub_done: u64,
    /// `47+19`: `PRE_SUB_BAR` grp pointer (`0` auto-fills from `args.pre_sub_grp_ptr()`).
    pub(crate) sub_grp: u64,
    /// `47+20`: `PS_WY_FLAGS` (bit 0 `wy_enable`, bit 1 `wy_tf32_high_prec`).
    pub(crate) wy_flags: u64,
}

/// SIDs 48..=50 — the six `PRE_W`-row tiles, the two norm table bases, the four
/// unwindowed code/scale pools and the position bank, plus the compressed-slot
/// geometry the builder turns into `si_cbase` / `kvpos` / `g`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PrefillQsaInputs {
    pub(crate) x: u64,
    pub(crate) q_out: u64,
    pub(crate) kv_out: u64,
    pub(crate) vv_out: u64,
    pub(crate) kstage: u64,
    pub(crate) qsa_out: u64,
    pub(crate) q_norm_tab: u64,
    pub(crate) k_norm_tab: u64,
    pub(crate) d_kcode: u64,
    pub(crate) d_kscale: u64,
    pub(crate) d_vcode: u64,
    pub(crate) d_vscale: u64,
    pub(crate) pos_bank: u64,
    pub(crate) cslot: usize,
    pub(crate) agents: usize,
    pub(crate) kv_pos: usize,
    pub(crate) pagetbl: u64,
    pub(crate) max_pages: usize,
    pub(crate) t0: usize,
    pub(crate) t1: usize,
    pub(crate) d_partials: u64,
    pub(crate) d_qsa_ctr: u64,
    // ---- Wide-`W` (`WIDE_W_ABI_CONTRACT.md` §2.2) QSA + Lightning Indexer (0 = legacy) ----
    /// `48+5` / `49+6`: pre-quantized E4M3 `b.cur` (`b.cur_e4m3`).
    pub(crate) b_cur_e4m3: u64,
    /// `48+6` / `49+7`: pre-quantized UE8M0 scales (`b.cur_sc`).
    pub(crate) b_cur_sc: u64,
    /// `49+8`: `u64[12]` device table `qsa_index_qk` weights.
    pub(crate) idx_qk_w_tab: u64,
    /// `49+9`: `u64[12]` device table `qsa_index_qk_s` scales.
    pub(crate) idx_qk_s_tab: u64,
    /// `49+10` / `50+23`: `b.idx_q_raw`.
    pub(crate) idx_q_raw: u64,
    /// `49+11` / `50+24`: `b.idx_k_raw`.
    pub(crate) idx_k_raw: u64,
    /// `50+25`: `u64[12]` device table `qsa_index_q_norm`.
    pub(crate) idx_qn_tab: u64,
    /// `50+26`: `u64[12]` device table `qsa_index_k_norm`.
    pub(crate) idx_kn_tab: u64,
    /// `50+27`: `b.idx_q_fp8`.
    pub(crate) idx_q_fp8: u64,
    /// `50+28`: `d_idx_k_cache`.
    pub(crate) idx_kcache: u64,
    /// `50+29`: `d_idx_tail_state`.
    pub(crate) idx_tail: u64,
    /// `50+30`: `d_idx_kscale` (`0` = unit `0x7F`).
    pub(crate) idx_kscale: u64,
}

/// SIDs 51..=53 — the attention q/out tiles, the chunk's position window and
/// the three per-layer out-proj banks plus its output tile. `rows` is a chunk
/// fact; `out_proj_x_bank` is the DEVICE base of the 48-entry image
/// [`crate::fused_args_attn::attn_pre_out_proj_x_bank`] describes, uploaded by
/// the caller, because a captured content list cannot ride the blob.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PrefillAttnInputs {
    pub(crate) q_rows: u64,
    pub(crate) out_rows: u64,
    pub(crate) prefix: u64,
    pub(crate) kv_pos: u64,
    pub(crate) out_proj_w_bank: u64,
    pub(crate) out_proj_s_bank: u64,
    /// W12-INTEGRATE GAP — this address does not exist yet and stays 0.
    /// [`crate::fused_args_attn::attn_pre_out_proj_x_bank`] returns the 48-entry
    /// content list as a HOST `Vec<u64>` (one base per layer, the chunk's x
    /// tile), and a captured content list cannot ride the blob: word 53 needs
    /// the DEVICE base of a `u64[48]` table. No such allocation exists in the
    /// engine today. The shape that would create it is the decode lane's own
    /// `FusedArgs::add_device_table` + `attn::set_fused_attn_table_dev` pattern
    /// (`native_engine.rs:14170-14179`), i.e. one upload per boot, not per
    /// chunk. `fill_fused_args_attn_pre` refuses a null here with `ensure!`, so
    /// 0 is a loud `Err` and an invented pointer is a silent corruption (F6).
    pub(crate) out_proj_x_bank: u64,
    pub(crate) out_proj_o_rows: u64,
    pub(crate) cslot: usize,
    pub(crate) agents: usize,
    pub(crate) pagetbl: u64,
    pub(crate) max_pages: usize,
    // ---- Wide-`W` (`WIDE_W_ABI_CONTRACT.md` §2.2) Attn + Indexer + OutProj (0 = legacy) ----
    /// `51+13`: `b.qfull` for fused `sigmoid(gate)` at `split_k = 1`.
    pub(crate) qfull_gate: u64,
    /// `51+14`: fused MXFP8 E4M3 attention output (`b.qsa_e4m3`).
    pub(crate) qsa_out_e4m3: u64,
    /// `51+15`: fused UE8M0 scales for attention output (`b.qsa_sc`).
    pub(crate) qsa_out_sc: u64,
    /// `51+16`: `d_idx_k_cache`.
    pub(crate) idx_kcache: u64,
    /// `51+17`: `b.idx_q_fp8`.
    pub(crate) idx_q_fp8: u64,
    /// `51+18`: `b.idx_scores`.
    pub(crate) idx_scores: u64,
    /// `51+19`: `b.idx_cand_a`.
    pub(crate) idx_cand_a: u64,
    /// `51+20`: `b.idx_cand_b`.
    pub(crate) idx_cand_b: u64,
    /// `51+21`: `b.idx_block_ids` (`[W, 512]` i32).
    pub(crate) idx_block_ids: u64,
    /// `51+22`: `b.idx_counts` (`[W]` i32).
    pub(crate) idx_counts: u64,
    /// `51+23`: `d_idx_kscale` (`0` = unit `0x7F`).
    pub(crate) idx_kscale: u64,
    /// `51+24`: `PP_FLAGS` (bit 0 `sparse_enable`, bit 1 `fused_epilogue_split1`, bit 2 `hybrid_mxfp8_qk`).
    pub(crate) pp_flags: u64,
    /// `51+25`: `PRE_SUB_BAR` done pointer (`0` auto-fills from `args.pre_sub_done_ptr()`).
    pub(crate) sub_done: u64,
    /// `51+26`: `PRE_SUB_BAR` grp pointer (`0` auto-fills from `args.pre_sub_grp_ptr()`).
    pub(crate) sub_grp: u64,
    /// `52+7`: `PM_FLAGS` (bit 0 `skip_when_part_fused`).
    pub(crate) pm_flags: u64,
    /// `53+10`: `u64[48]` device table `PO_X_E4M3_BANK`.
    pub(crate) out_proj_x_e4m3_bank: u64,
    /// `53+11`: `u64[48]` device table `PO_X_SC_BANK`.
    pub(crate) out_proj_x_sc_bank: u64,
}

/// SIDs 54..=57 — the six `b.*` buffers, the two partial banks and their
/// capacity, the three counters, the bank-2 refusal word and the six
/// `u64[97]` weight banks. `rows` and `n_layers` are chunk/boot facts.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PrefillHcInputs {
    pub(crate) res: u64,
    pub(crate) attn: u64,
    pub(crate) xn: u64,
    pub(crate) lo: u64,
    pub(crate) cur: u64,
    pub(crate) inject: u64,
    pub(crate) partials_pre: u64,
    pub(crate) partials_pre_words: u64,
    pub(crate) hc_part: u64,
    pub(crate) down_ctr: u64,
    pub(crate) inj_ctr: u64,
    pub(crate) refuse_word: u64,
    pub(crate) tables: crate::fused_args_hc::HcTables,
    // ---- Wide-`W` (`WIDE_W_ABI_CONTRACT.md` §2.2) HC fused cur MXFP8 sidecars ----
    /// `56+20`: `b.cur_e4m3`.
    pub(crate) cur_e4m3: u64,
    /// `56+21`: `b.cur_sc`.
    pub(crate) cur_sc: u64,
}

/// SID 58 + SID 62 — the router's eleven expert-index / logits / slot / rw
/// bases, the boundary-per-layer bill it prices them against, and the shared
/// expert's quant leg. Word 58.4 (`P_K0`) is deliberately absent: F3 retired the
/// host's claim on it and row G's fill proves it never writes it.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PrefillMoeInputs {
    pub(crate) logits: u64,
    pub(crate) slot: u64,
    pub(crate) rw: u64,
    pub(crate) expert_list: u64,
    pub(crate) memb_off: u64,
    pub(crate) memb_slot: u64,
    pub(crate) nk: u64,
    pub(crate) grp_off: u64,
    pub(crate) grp_cnt: u64,
    pub(crate) grp_slot: u64,
    pub(crate) ng: u64,
    pub(crate) bpl_pre: u64,
    pub(crate) qs_x: u64,
    pub(crate) qs_a8: u64,
    pub(crate) qs_a8_sc: u64,
    // ---- Wide-`W` (`WIDE_W_ABI_CONTRACT.md` §2.2) Router + QuantShared (0 = legacy) ----
    /// `58+23`: `A_TILE_BM` (`64` or `128`; `0` = legacy `16`).
    pub(crate) tile_bm: u64,
    /// `58+24`: `A_MODE_FLAGS` (bit 0 `wide_hist_tiledesc`, bit 1 `lpt_2tier_sort`, bit 2 `skip_reduce_sh_when_sk1`).
    pub(crate) mode_flags: u64,
    /// `62+8`: `QS_A4_1X` (`b.a4` `[W, 40, 32 B]`).
    pub(crate) qs_a4_1x: u64,
    /// `62+9`: `QS_ASC_1X` (`b.asc` `[W, 40, 4 B]`).
    pub(crate) qs_asc_1x: u64,
    /// `62+10`: `QS_FLAGS` (bit 0 `tok1x_nvfp4_only`).
    pub(crate) qs_flags: u64,
}

/// SIDs 59/60/61/63 — the FFN-side row tiles, activation pools and the arrival counter.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PrefillFfnInputs {
    pub(crate) tier_codes: u64,
    pub(crate) tier_scales: u64,
    pub(crate) tier_wscale: u64,
    pub(crate) slot_rows: u64,
    pub(crate) a4: u64,
    pub(crate) a4_sc: u64,
    pub(crate) a4_down: u64,
    pub(crate) asc_down: u64,
    pub(crate) down_part: u64,
    pub(crate) rw_rows: u64,
    pub(crate) hidden_out: u64,
    pub(crate) residual: u64,
    pub(crate) sh_gate: u64,
    pub(crate) sh_x_rows: u64,
    pub(crate) sh_out_rows: u64,
    pub(crate) nctr: u64,
    /// Window 61 (`P_MOE_GATEUP`) word 0: the chunk hidden tile (`b.cur`).
    pub(crate) gateup_x: u64,
    // ---- Wide-`W` (`WIDE_W_ABI_CONTRACT.md` §2.2) FFN/MoE TC flags & MXFP8 sidecars ----
    /// `59+14`: `Q_WIDE_FLAGS` (`0` = legacy/verify/batch).
    pub(crate) gu_wide_flags: u64,
    /// `60+12`: optional `R_SPK` override (`0` auto-selects `1` in Wide-`W` else `2`).
    pub(crate) down_split_k: u64,
    /// `60+15`: `R_WIDE_FLAGS` (`0` = legacy/verify/batch).
    pub(crate) down_wide_flags: u64,
    /// `61+12`: `GU_X_E4M3` (`b.cur_e4m3`).
    pub(crate) gateup_x_e4m3: u64,
    /// `61+13`: `GU_X_SC` (`b.cur_sc`).
    pub(crate) gateup_x_sc: u64,
    /// `61+14`: `GU_SH_E4M3` (`b.sh_e4m3`).
    pub(crate) gateup_sh_e4m3: u64,
    /// `61+15`: `GU_SH_SC` (`b.sh_sc`).
    pub(crate) gateup_sh_sc: u64,
    /// `61+16`: `GU_FLAGS` (bit 0 `wide_tc_sk1_fused_swiglu`).
    pub(crate) gateup_flags: u64,
    /// `63+7`: `SD_X_E4M3` (`b.sh_e4m3`).
    pub(crate) shdown_x_e4m3: u64,
    /// `63+8`: `SD_X_SC` (`b.sh_sc`).
    pub(crate) shdown_x_sc: u64,
    /// `63+9`: `SD_FLAGS` (bit 0 `wide_tc_sk1`).
    pub(crate) shdown_flags: u64,
}

/// N02: the GDN half of the prefill refusal census, split out so the self-test
/// below can fire the gate with no PLE snapshot in hand.
///
/// Membership and names are NOT invented here. They are the args layer's own
/// census — `GdnPrefillOperands::missing_operands_pre` (window 43, its 17
/// projection items) plus `pre_window_missing` for `P_GDN_CONV` /
/// `P_GDN_HIST` / `P_GDN_L2` / `P_GDN_STEP` (`fused_args_gdn.rs:1115-1290`) —
/// deduplicated into the distinct [`PrefillGdnInputs`] fields that are
/// mandatory somewhere in the band and labelled with the window(s) each one
/// arms, so `fused_args_gdn.rs` stays the single authority on which operand
/// arms which window and this list is only its host-side read (the landmine
/// this project keeps hitting is two maps that disagree).
///
/// What is deliberately ABSENT, with the reason: `d_gdn_ring` +
/// `gdn_ring_stride` (0/0 IS the documented leg-OFF pairing `pre_ring_pair_ok`
/// accepts, `:1247-1249`, and `pre_window_missing(47)` omits them) and
/// `gdn_row0` (row 0 is a legal first chunk). `done` and the row count are not
/// `gdn.*` fields at all — they are chunk facts, and the installer already
/// refuses a row count outside `1..=PRE_W` above the band.
///
/// Why the HOST has to say it: at 0 the fill early-returns and leaves the
/// window at the cleared image the band was opened with, and the port that
/// dereferences it then answers with `ptx_asm!("trap;")` INSIDE the one launch
/// — `fused_st_gdn_conv.rs:274`, `fused_st_gdn_hist.rs:280`,
/// `fused_st_gdn_l2.rs:359`. A trapped launch tears the CUDA context down and
/// the request fails with a status that names NO operand: PLAN-9 §3.3's
/// first-request death, and F5's reporting defect — loud on the device, silent
/// in the log. Refusing here costs one comparison per word before anything is
/// stamped, keeps the blob unwritten, keeps the context alive and prints the
/// operand the producer owes.
const GDN_MANDATORY_OPERANDS: usize = 26;

#[inline(always)]
fn has_gdn_operand_gaps(gdn: &PrefillGdnInputs) -> bool {
    gdn.gdn_qkv_table == 0
        || gdn.gdn_qkv_s_table == 0
        || gdn.gdn_z_table == 0
        || gdn.gdn_z_s_table == 0
        || gdn.gdn_alpha_table == 0
        || gdn.gdn_alpha_s_table == 0
        || gdn.gdn_beta_table == 0
        || gdn.gdn_beta_s_table == 0
        || gdn.d_a_log == 0
        || gdn.d_dt_bias == 0
        || gdn.b_cur == 0
        || gdn.b_qkv == 0
        || gdn.b_z == 0
        || gdn.b_alpha == 0
        || gdn.b_beta == 0
        || gdn.b_decay == 0
        || gdn.b_beta_s == 0
        || gdn.b_conv == 0
        || gdn.b_conv_halo == 0
        || gdn.d_gdn_hist_pool == 0
        || gdn.gdn_hist_res == 0
        || gdn.gdn_l2_res == 0
        || gdn.d_gdn_state == 0
        || gdn.b_gdn_out == 0
        || gdn.d_gdn_gamma_table == 0
        || gdn.d_gdn_fused_ctr == 0
}

#[inline(always)]
fn has_prefill_operand_gaps(inp: &FusedPrefillChunkInputs) -> bool {
    inp.ple.b_ple_emb == 0
        || inp.ple.b_ple_key == 0
        || inp.ple.b_ple_val == 0
        || inp.ple.b_ple_gated == 0
        || inp.ple.b_res == 0
        || inp.moe.logits == 0
        || inp.moe.slot == 0
        || inp.moe.rw == 0
        || inp.moe.expert_list == 0
        || inp.moe.memb_off == 0
        || inp.moe.memb_slot == 0
        || inp.moe.nk == 0
        || inp.moe.grp_off == 0
        || inp.moe.grp_cnt == 0
        || inp.moe.grp_slot == 0
        || inp.moe.ng == 0
        || inp.moe.qs_x == 0
        || ((inp.moe.qs_flags & 1) == 0 && (inp.moe.qs_a8 == 0 || inp.moe.qs_a8_sc == 0))
        || has_gdn_operand_gaps(&inp.gdn)
        || inp.ple.d_sess_ple_hist == 0
        || (inp.ple.d_ple_ring == 0) != (inp.ple.ple_ring_stride == 0)
        || (inp.ple.d_ple_ring != 0 && inp.ple.ple_ring_stride < 92_160)
}

fn gdn_unpopulated_operands(gdn: &PrefillGdnInputs) -> Vec<&'static str> {
    let mut out = Vec::new();
    let items: [(&'static str, u64); GDN_MANDATORY_OPERANDS] = [
        // 43 `P_QKV` — the projection the three downstream windows all read.
        ("gdn.gdn_qkv_table (word 43 P_QKV)", gdn.gdn_qkv_table),
        ("gdn.gdn_qkv_s_table (word 43 P_QKV)", gdn.gdn_qkv_s_table),
        ("gdn.gdn_z_table (word 43 P_QKV)", gdn.gdn_z_table),
        ("gdn.gdn_z_s_table (word 43 P_QKV)", gdn.gdn_z_s_table),
        ("gdn.gdn_alpha_table (word 43 P_QKV)", gdn.gdn_alpha_table),
        ("gdn.gdn_alpha_s_table (word 43 P_QKV)", gdn.gdn_alpha_s_table),
        ("gdn.gdn_beta_table (word 43 P_QKV)", gdn.gdn_beta_table),
        ("gdn.gdn_beta_s_table (word 43 P_QKV)", gdn.gdn_beta_s_table),
        ("gdn.d_a_log (word 43 P_QKV)", gdn.d_a_log),
        ("gdn.d_dt_bias (word 43 P_QKV)", gdn.d_dt_bias),
        ("gdn.b_cur (word 43 P_QKV)", gdn.b_cur),
        ("gdn.b_qkv (words 43/44/45/47)", gdn.b_qkv),
        ("gdn.b_z (words 43/47)", gdn.b_z),
        ("gdn.b_alpha (word 43 P_QKV)", gdn.b_alpha),
        ("gdn.b_beta (word 43 P_QKV)", gdn.b_beta),
        ("gdn.b_decay (words 43/47)", gdn.b_decay),
        ("gdn.b_beta_s (words 43/47)", gdn.b_beta_s),
        // 44 conv / 45 hist / 46 l2 — the three §3.3 trap sites live here.
        ("gdn.b_conv (words 44/46)", gdn.b_conv),
        ("gdn.b_conv_halo (word 44.1)", gdn.b_conv_halo),
        ("gdn.d_gdn_hist_pool (word 45.0)", gdn.d_gdn_hist_pool),
        ("gdn.gdn_hist_res (word 45.4)", gdn.gdn_hist_res),
        ("gdn.gdn_l2_res (word 46.4)", gdn.gdn_l2_res),
        // 47 `P_GDN_STEP` — the recurrent step, minus the optional ring pair.
        ("gdn.d_gdn_state (word 47.3)", gdn.d_gdn_state),
        ("gdn.b_gdn_out (word 47.4)", gdn.b_gdn_out),
        ("gdn.d_gdn_gamma_table (word 47.8)", gdn.d_gdn_gamma_table),
        ("gdn.d_gdn_fused_ctr (word 47.9)", gdn.d_gdn_fused_ctr),
    ];
    for (name, v) in items {
        if v == 0 {
            out.push(name);
        }
    }
    out
}

/// W12-INTEGRATE: the operands whose null makes a family fill ABORT the process
/// — or, since N02 added the GDN band, die on a device `trap` inside the launch
/// — instead of refusing the chunk. `fill_fused_args_ple_pre` refuses with
/// `assert_ne!`, and `fill_fused_args_router_pre` /
/// `fill_fused_args_quant_shared_pre` call `validate()` and then
/// `panic!("{e}")`. A 0 operand is a LEGAL carrier value (F6: an address nobody
/// can prove stays 0), so the seam grades those lists itself and returns
/// one `Err` before a single window is stamped: a panic would take the boot down
/// AFTER rows A..E had already written their windows in the same closure, which
/// is the half-stamped band this seam exists to refuse, and a `Result` is the
/// only shape `prefill_chunk_device` can propagate.
///
/// Embed / QSA / HC clear their windows when unarmed (the stage's own
/// `refuse_pre` / R7 refusal is the loud half) and attention returns `Err`
/// through `ensure!`, so those four need no pre-check. GDN did, and this row is
/// the reason: a withheld GDN window is not a propagated `Err` either, it is the
/// port's `ptx_asm` kill taken mid-launch — `fused_st_gdn_conv.rs:274`,
/// `fused_st_gdn_hist.rs:280`, `fused_st_gdn_l2.rs:359` — which destroys the
/// CUDA context and answers the request with a 500 that names NO operand. That
/// is PLAN-9 §3.3's first-request death, and under F5 an operand with no host
/// name is an unreported defect even when the device is loud.
///
/// Membership is NOT invented here. It mirrors, name-for-name, the args layer's
/// own census — `GdnPrefillOperands::missing_operands_pre` (window 43, 17 items)
/// and `pre_window_missing` (44/45/46/47) at `fused_args_gdn.rs:1115-1290` —
/// which stays the single authority on which operand arms which window; this
/// list is only its host-side read. Excluded on purpose: `d_gdn_ring` +
/// `gdn_ring_stride` (0/0 IS the documented leg-OFF pair, `pre_ring_pair_ok`)
/// and `gdn_row0` (row 0 is a legal first chunk), exactly as the census excludes
/// them. `done` is excluded because it is a chunk fact, never a `gdn.*` field.
fn prefill_panicking_operand_gaps(
    inp: &FusedPrefillChunkInputs,
) -> Vec<&'static str> {
    let mut gaps = Vec::new();
    for (name, v) in [
        ("ple.b_ple_emb", inp.ple.b_ple_emb),
        ("ple.b_ple_key", inp.ple.b_ple_key),
        ("ple.b_ple_val", inp.ple.b_ple_val),
        ("ple.b_ple_gated", inp.ple.b_ple_gated),
        ("ple.b_res", inp.ple.b_res),
        ("moe.logits (word 58.6)", inp.moe.logits),
        ("moe.slot (word 58.8)", inp.moe.slot),
        ("moe.rw (word 58.10)", inp.moe.rw),
        ("moe.expert_list (word 58.15)", inp.moe.expert_list),
        ("moe.memb_off (word 58.16)", inp.moe.memb_off),
        ("moe.memb_slot (word 58.17)", inp.moe.memb_slot),
        ("moe.nk (word 58.18)", inp.moe.nk),
        ("moe.grp_off (word 58.19)", inp.moe.grp_off),
        ("moe.grp_cnt (word 58.20)", inp.moe.grp_cnt),
        ("moe.grp_slot (word 58.21)", inp.moe.grp_slot),
        ("moe.ng (word 58.22)", inp.moe.ng),
        ("moe.qs_x (word 62.0)", inp.moe.qs_x),
    ] {
        if v == 0 {
            gaps.push(name);
        }
    }
    if (inp.moe.qs_flags & 1) == 0 {
        for (name, v) in [
            ("moe.qs_a8 (word 62.3)", inp.moe.qs_a8),
            ("moe.qs_a8_sc (word 62.5)", inp.moe.qs_a8_sc),
        ] {
            if v == 0 {
                gaps.push(name);
            }
        }
    }
    // ---- N02: the GDN band, windows 43..=47 -------------------------------
    // Graded by its own helper so the self-test can fire the gate without a PLE
    // snapshot; the helper's list is the census mirror, this line is its use.
    gaps.extend(gdn_unpopulated_operands(&inp.gdn));
    // Explicit per-session PLE ring (slot 2692 = P_PLE_CONV + 4), independent
    // of `ple_base.d_sess_ple_hist` (slot 1601) when `dt[71] == 0`.
    if inp.ple.d_sess_ple_hist == 0 {
        gaps.push("ple.d_sess_ple_hist (word 42.4, sess[si].ple)");
    }
    if (inp.ple.d_ple_ring == 0) != (inp.ple.ple_ring_stride == 0)
        || (inp.ple.d_ple_ring != 0 && inp.ple.ple_ring_stride < 92_160)
    {
        gaps.push("ple.d_ple_ring / ple.ple_ring_stride (words 42.9..=10)");
    }
    gaps
}

/// Head-tail verify operands written into `[32..36)` of `S_HC_NORM` (1),
/// `S_HC_DOWN` (2), and `S_HC_UP` (3) (`p2_10` / `#533` / `#542`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct VerifyHcInputs {
    pub(crate) res: u64,
    pub(crate) xn: u64,
    pub(crate) lo: u64,
    pub(crate) down_head_ctr: u64,
    pub(crate) partials_pre: u64,
    pub(crate) gate: u64,
}

impl VerifyHcInputs {
    #[inline(always)]
    fn has_gaps(&self) -> bool {
        self.res == 0
            || self.xn == 0
            || self.lo == 0
            || self.down_head_ctr == 0
            || self.partials_pre == 0
            || self.gate == 0
    }

    fn append_gaps(&self, gaps: &mut Vec<&'static str>) {
        for (name, v) in [
            ("hc_verify.res (S_HC_NORM+32)", self.res),
            ("hc_verify.xn (S_HC_NORM+33 / S_HC_DOWN+32 / S_HC_UP+33)", self.xn),
            ("hc_verify.lo (S_HC_DOWN+33 / S_HC_UP+32)", self.lo),
            ("hc_verify.down_head_ctr (S_HC_DOWN+34)", self.down_head_ctr),
            ("hc_verify.partials_pre (S_HC_DOWN+35)", self.partials_pre),
            ("hc_verify.gate (S_HC_UP+34)", self.gate),
        ] {
            if v == 0 {
                gaps.push(name);
            }
        }
    }
}

/// Full input bundle for one `fused_verify` launch (`live_rows in 1..=VERIFY_W`):
/// reuses the `[37..64)` chunk operands, adds Window `92` (`VGDN_*`), head-tail
/// HC `[32..36)`, and tail `[32..42)` verify operands.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FusedVerifyChunkInputs {
    pub(crate) prefill: FusedPrefillChunkInputs,
    pub(crate) vgdn: crate::fused_args_gdn::GdnVerifyWindowArgs,
    pub(crate) hc: VerifyHcInputs,
    pub(crate) tail: crate::fused_args_tail::TailVerifyOperands,
}

#[inline(always)]
fn has_verify_operand_gaps(inp: &FusedVerifyChunkInputs) -> bool {
    has_prefill_operand_gaps(&inp.prefill)
        || inp.hc.has_gaps()
        || inp.vgdn.v_qkv_stride == 0
        || inp.vgdn.v_conv_stride == 0
        || inp.vgdn.v_stat_stride == 0
        || inp.vgdn.hist_pool_ptr == 0
        || inp.vgdn.gdn_pool_ptr == 0
        || inp.vgdn.v_qkv_ptr == 0
        || inp.vgdn.v_conv_ptr == 0
        || inp.vgdn.v_decay_ptr == 0
        || inp.vgdn.v_beta_ptr == 0
        || inp.vgdn.accept_meta_ptr == 0
}

fn verify_operand_gaps(
    inp: &FusedVerifyChunkInputs,
) -> Vec<&'static str> {
    let mut gaps = prefill_panicking_operand_gaps(&inp.prefill);
    inp.hc.append_gaps(&mut gaps);
    for (name, v) in [
        ("vgdn.v_qkv_stride (92.0)", inp.vgdn.v_qkv_stride as u64),
        ("vgdn.v_conv_stride (92.1)", inp.vgdn.v_conv_stride as u64),
        ("vgdn.v_stat_stride (92.2)", inp.vgdn.v_stat_stride as u64),
        ("vgdn.hist_pool_ptr (92.3)", inp.vgdn.hist_pool_ptr),
        ("vgdn.gdn_pool_ptr (92.4)", inp.vgdn.gdn_pool_ptr),
        ("vgdn.v_qkv_ptr (92.5)", inp.vgdn.v_qkv_ptr),
        ("vgdn.v_conv_ptr (92.6)", inp.vgdn.v_conv_ptr),
        ("vgdn.v_decay_ptr (92.7)", inp.vgdn.v_decay_ptr),
        ("vgdn.v_beta_ptr (92.8)", inp.vgdn.v_beta_ptr),
        ("vgdn.accept_meta_ptr (92.9)", inp.vgdn.accept_meta_ptr),
    ] {
        if v == 0 {
            gaps.push(name);
        }
    }
    gaps
}

#[inline(always)]
fn clear_verify_hc_slots(blob: &mut [u64; BLOB_WORDS]) {
    blob[V_HC_NORM_RES] = 0;
    blob[V_HC_NORM_XN] = 0;
    blob[V_HC_DOWN_XN] = 0;
    blob[V_HC_DOWN_LO] = 0;
    blob[V_HC_DOWN_CTR] = 0;
    blob[V_HC_DOWN_PART] = 0;
    blob[V_HC_UP_LO] = 0;
    blob[V_HC_UP_XN] = 0;
    blob[V_HC_UP_GATE] = 0;
}

#[inline(always)]
fn fill_verify_hc_slots(blob: &mut [u64; BLOB_WORDS], hc: &VerifyHcInputs) {
    blob[V_HC_NORM_RES] = hc.res;
    blob[V_HC_NORM_XN] = hc.xn;
    blob[V_HC_DOWN_XN] = hc.xn;
    blob[V_HC_DOWN_LO] = hc.lo;
    blob[V_HC_DOWN_CTR] = hc.down_head_ctr;
    blob[V_HC_DOWN_PART] = hc.partials_pre;
    blob[V_HC_UP_LO] = hc.lo;
    blob[V_HC_UP_XN] = hc.xn;
    blob[V_HC_UP_GATE] = hc.gate;
}

/// Window `93` (`5952..=5964`, `MULTISESS_BATCH_ABI_CONTRACT.md:101-118`)
/// control descriptors stamped exclusively by [`install_fused_batch_chunk`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BatchMetaWindowArgs {
    /// `5952` (`B_ROW_META_PTR`): `*const BatchRowMeta` (`16 * 64 B = 1,024 B` device table).
    pub(crate) row_meta_ptr: u64,
    /// `5953` (`B_NUM_ROWS`): `M` in `1..=16` (total live rows: `M_dec` or `M_dec + P_pre`).
    pub(crate) num_rows: u64,
    /// `5954` (`B_NUM_DECODE_ROWS`): `M_dec` in `1..=M` (independent decode rows `[0..M_dec)`).
    pub(crate) num_decode_rows: u64,
    /// `5955` (`B_TOTAL_ATTN_CHUNKS`): `sum_{r=0..M} meta[r].attn_chunks` (`1..=1024`).
    pub(crate) total_attn_chunks: u64,
    /// `5956` (`B_TOKENS_OUT_PTR`): `*mut u32` (`u32[16] = 64 B` output tokens).
    pub(crate) tokens_out_ptr: u64,
    /// `5957` (`B_LOGITS_OUT_PTR`): optional `*mut f32` `[M, VOCAB]` logits (`0` = fast path).
    pub(crate) logits_out_ptr: u64,
    /// `5958` (`B_HEAD_MAXV_PTR`): `*mut f32` `[16, FUSED_CTAS=376]` per-CTA maxima vals.
    pub(crate) head_maxv_ptr: u64,
    /// `5959` (`B_HEAD_MAXI_PTR`): `*mut i32` `[16, FUSED_CTAS=376]` per-CTA maxima idxs.
    pub(crate) head_maxi_ptr: u64,
    /// `5960` (`B_HC_DOWN_HEAD_CTR`): `*mut u64` `[80 * 16 = 1,280]` head HC down counter.
    pub(crate) hc_down_head_ctr: u64,
    /// `5961` (`B_PENALTY_BITS`): `f32::to_bits(default_penalty)` (`0` when unused).
    pub(crate) penalty_bits: u64,
    /// `5962` (`B_MODE_FLAGS`): bit 0 `PACK_MIXED`, bit 1 `HB12_ATTN`, bit 2 `CAPTURE_TAPS_ROW0`.
    pub(crate) mode_flags: u64,
    /// `5963` (`B_PREFILL_SI`): `session_idx` of packed prefill tail `[M_dec..M)`.
    pub(crate) prefill_si: u64,
    /// `5964` (`B_HB12_THRESH`): `n_pos` threshold for `HB=12` K8V4 scan (default `8192`; `0` = force).
    pub(crate) hb12_thresh: u64,
    /// `5966` (`B_SPEC_CTRL_PTR`): `*mut BatchSpecCtrl` (`256 B`, `0` = off).
    pub(crate) spec_ctrl_ptr: u64,
    /// `5967` (`B_BATCH_TAPS_PTR`): `*mut f32` (`16 * 5 * 2560` f32 = `800 KiB`, `0` = off).
    pub(crate) batch_taps_ptr: u64,
    /// `5969` (`B_MIN_P_BITS`): `f32::to_bits(min_p)` when `0.0 < min_p < 1.0`, else `0`.
    pub(crate) min_p_bits: u64,
}

/// Full input bundle for one `fused_batch_decode` launch (`m_rows in 1..=16`):
/// reuses `[37..64)` trunk operands, adds Window `93` (`B_*`), optional Window `92` (`VGDN_*`
/// when `BATCH_MODE_MULTI_SPEC` is armed), head-tail HC `[32..36)`, and head-tail batch `[32..42)`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FusedBatchChunkInputs {
    pub(crate) prefill: FusedPrefillChunkInputs,
    pub(crate) meta: BatchMetaWindowArgs,
    pub(crate) vgdn: Option<crate::fused_args_gdn::GdnVerifyWindowArgs>,
    pub(crate) hc: VerifyHcInputs,
    pub(crate) tail: crate::fused_args_tail::TailBatchOperands,
}

#[inline(always)]
fn has_batch_operand_gaps(inp: &FusedBatchChunkInputs) -> bool {
    if has_prefill_operand_gaps(&inp.prefill)
        || inp.hc.has_gaps()
        || inp.meta.row_meta_ptr == 0
        || inp.meta.num_rows == 0
        || inp.meta.num_decode_rows == 0
        || inp.meta.total_attn_chunks == 0
        || inp.meta.tokens_out_ptr == 0
        || inp.meta.head_maxv_ptr == 0
        || inp.meta.head_maxi_ptr == 0
        || inp.meta.hc_down_head_ctr == 0
        || inp.meta.num_rows > BATCH_MAX_ROWS as u64
        || inp.meta.num_decode_rows > inp.meta.num_rows
        || inp.meta.total_attn_chunks > 1024
    {
        return true;
    }
    if (inp.meta.mode_flags & BATCH_MODE_MULTI_SPEC) != 0 {
        if inp.meta.spec_ctrl_ptr == 0 {
            return true;
        }
        match &inp.vgdn {
            Some(vgdn) => {
                if vgdn.v_qkv_stride == 0
                    || vgdn.v_conv_stride == 0
                    || vgdn.v_stat_stride == 0
                    || vgdn.v_qkv_ptr == 0
                    || vgdn.v_conv_ptr == 0
                    || vgdn.v_decay_ptr == 0
                    || vgdn.v_beta_ptr == 0
                {
                    return true;
                }
            }
            None => return true,
        }
    }
    false
}

fn batch_operand_gaps(
    inp: &FusedBatchChunkInputs,
) -> Vec<&'static str> {
    let mut gaps = prefill_panicking_operand_gaps(&inp.prefill);
    inp.hc.append_gaps(&mut gaps);
    for (name, v) in [
        ("batch.row_meta_ptr (93.0)", inp.meta.row_meta_ptr),
        ("batch.num_rows (93.1)", inp.meta.num_rows),
        ("batch.num_decode_rows (93.2)", inp.meta.num_decode_rows),
        ("batch.total_attn_chunks (93.3)", inp.meta.total_attn_chunks),
        ("batch.tokens_out_ptr (93.4)", inp.meta.tokens_out_ptr),
        ("batch.head_maxv_ptr (93.6)", inp.meta.head_maxv_ptr),
        ("batch.head_maxi_ptr (93.7)", inp.meta.head_maxi_ptr),
        ("batch.hc_down_head_ctr (93.8)", inp.meta.hc_down_head_ctr),
    ] {
        if v == 0 {
            gaps.push(name);
        }
    }
    if (inp.meta.mode_flags & BATCH_MODE_MULTI_SPEC) != 0 {
        if inp.meta.spec_ctrl_ptr == 0 {
            gaps.push("batch.spec_ctrl_ptr (93.14, required by BATCH_MODE_MULTI_SPEC)");
        }
        if let Some(ref vgdn) = inp.vgdn {
            if vgdn.v_qkv_stride == 0
                || vgdn.v_conv_stride == 0
                || vgdn.v_stat_stride == 0
                || vgdn.v_qkv_ptr == 0
                || vgdn.v_conv_ptr == 0
                || vgdn.v_decay_ptr == 0
                || vgdn.v_beta_ptr == 0
            {
                gaps.push("batch.vgdn (92.*, invalid staging ptr/stride for BATCH_MODE_MULTI_SPEC)");
            }
        } else {
            gaps.push("batch.vgdn (92.*, required by BATCH_MODE_MULTI_SPEC)");
        }
    }
    if inp.meta.num_rows > BATCH_MAX_ROWS as u64 {
        gaps.push("batch.num_rows > BATCH_MAX_ROWS (16)");
    }
    if inp.meta.num_decode_rows > inp.meta.num_rows {
        gaps.push("batch.num_decode_rows > batch.num_rows");
    }
    if inp.meta.total_attn_chunks > 1024 {
        gaps.push("batch.total_attn_chunks > 1024");
    }
    gaps
}

#[inline(always)]
pub(crate) fn clear_batch_meta_window(blob: &mut [u64; BLOB_WORDS]) {
    blob[B_META_BASE..B_META_BASE + B_META_WORDS].fill(0u64);
    blob[B_ROW_META_PTR] = 0;
    blob[B_NUM_ROWS] = 0;
    blob[B_SPEC_CTRL_PTR] = 0;
    blob[B_BATCH_TAPS_PTR] = 0;
    blob[B_DRAFT_BATCH_META_PTR] = 0;
    blob[B_MIN_P_BITS] = 0;
}

#[inline(always)]
pub(crate) fn fill_batch_meta_window(blob: &mut [u64; BLOB_WORDS], m: &BatchMetaWindowArgs) {
    blob[B_ROW_META_PTR] = m.row_meta_ptr;
    blob[B_NUM_ROWS] = m.num_rows;
    blob[B_NUM_DECODE_ROWS] = m.num_decode_rows;
    blob[B_TOTAL_ATTN_CHUNKS] = m.total_attn_chunks;
    blob[B_TOKENS_OUT_PTR] = m.tokens_out_ptr;
    blob[B_LOGITS_OUT_PTR] = m.logits_out_ptr;
    blob[B_HEAD_MAXV_PTR] = m.head_maxv_ptr;
    blob[B_HEAD_MAXI_PTR] = m.head_maxi_ptr;
    blob[B_HC_DOWN_HEAD_CTR] = m.hc_down_head_ctr;
    blob[B_PENALTY_BITS] = m.penalty_bits;
    blob[B_MODE_FLAGS] = m.mode_flags;
    blob[B_PREFILL_SI] = m.prefill_si;
    blob[B_HB12_THRESH] = m.hb12_thresh;
    blob[B_SPEC_CTRL_PTR] = m.spec_ctrl_ptr;
    blob[B_BATCH_TAPS_PTR] = m.batch_taps_ptr;
    blob[B_MIN_P_BITS] = m.min_p_bits;
}

/// Shared `[37..64)` band writer used by [`install_fused_prefill_chunk`],
/// [`install_fused_verify_chunk`], and [`install_fused_batch_chunk`].
#[allow(clippy::too_many_arguments)]
fn stamp_prefill_band_common(
    blob: &mut [u64; BLOB_WORDS],
    w: usize,
    si: usize,
    facts: &FusedPrefillChunkFacts,
    ple_base: &crate::fused_args_ple::PleFusedOperands,
    inp: &FusedPrefillChunkInputs,
    vgdn: Option<&crate::fused_args_gdn::GdnVerifyWindowArgs>,
    default_sub_done: u64,
    default_sub_grp: u64,
) -> Result<()> {
    // --- row A: P_EMBED 37 -------------------------------------------------
    let ops_a = crate::fused_args_embed::embed_pre_operands(
        inp.embed.d_embed_table,
        inp.embed.d_tok_bank,
        inp.embed.d_res,
        w,
    );
    if !ops_a.stage_armed() {
        bail!(
            "stamp_prefill_band_common: embed prefill operands unarmed (missing={:?})",
            ops_a.missing_operands()
        );
    }
    crate::fused_args_embed::fill_fused_args_embed_pre(blob, &ops_a);
    // --- row B: P_PLE_GATHER..P_PLE_CONV 38..=42 ---------------------------
    let ops_b = crate::fused_args_ple::ple_pre_operands(ple_base, facts.w, &inp.ple);
    let ops_b = crate::fused_args_ple::ple_pre_ring_operands(
        ops_b,
        inp.ple.d_ple_ring,
        inp.ple.ple_ring_stride,
    );
    let ops_b = crate::fused_args_ple::ple_pre_wide_operands(
        ops_b,
        inp.ple.d_ple_raw_buf,
        inp.ple.ple_gather_mode,
        inp.ple.d_ple_hist_dst,
    );
    crate::fused_args_ple::fill_fused_args_ple_pre(blob, &ops_b);
    // --- row C: P_QKV + P_GDN_CONV/HIST/L2/STEP 43..=47 (+ Window 92) -----
    let ops_c = crate::fused_args_gdn::gdn_pre_operands(
        inp.gdn.gdn_qkv_table,
        inp.gdn.gdn_qkv_s_table,
        inp.gdn.gdn_z_table,
        inp.gdn.gdn_z_s_table,
        inp.gdn.gdn_alpha_table,
        inp.gdn.gdn_alpha_s_table,
        inp.gdn.gdn_beta_table,
        inp.gdn.gdn_beta_s_table,
        inp.gdn.d_a_log,
        inp.gdn.d_dt_bias,
        inp.gdn.b_cur,
        inp.gdn.b_qkv,
        inp.gdn.b_z,
        inp.gdn.b_alpha,
        inp.gdn.b_beta,
        inp.gdn.b_decay,
        inp.gdn.b_beta_s,
        inp.gdn.b_conv,
        inp.gdn.b_conv_halo,
        inp.gdn.d_gdn_hist_pool,
        inp.gdn.gdn_hist_res,
        inp.gdn.gdn_l2_res,
        facts.done,
        facts.w,
    );
    let ops_c = crate::fused_args_gdn::gdn_step_pre_operands(
        ops_c,
        inp.gdn.d_gdn_state,
        inp.gdn.b_gdn_out,
        inp.gdn.d_gdn_gamma_table,
        inp.gdn.d_gdn_fused_ctr,
        inp.gdn.d_gdn_ring,
        inp.gdn.gdn_ring_stride,
        inp.gdn.gdn_row0,
    );
    let gdn_sub_done = if inp.gdn.sub_done != 0 {
        inp.gdn.sub_done
    } else {
        default_sub_done
    };
    let gdn_sub_grp = if inp.gdn.sub_grp != 0 {
        inp.gdn.sub_grp
    } else {
        default_sub_grp
    };
    let ops_c = crate::fused_args_gdn::gdn_wide_pre_operands(
        ops_c,
        inp.gdn.b_cur_e4m3,
        inp.gdn.b_cur_sc,
        inp.gdn.pq_flags,
        inp.gdn.b_conv_bf16,
        inp.gdn.d_gdn_hist_pool,
        inp.gdn.d_gdn_wy_scratch,
        inp.gdn.b_gdn_out_e4m3,
        inp.gdn.b_gdn_out_sc,
        gdn_sub_done,
        gdn_sub_grp,
        inp.gdn.wy_flags,
    );
    if !ops_c.pre_stage_armed() {
        bail!(
            "stamp_prefill_band_common: GDN P_QKV unarmed (n_row={}, missing={:?})",
            ops_c.n_row,
            ops_c.missing_operands_pre()
        );
    }
    if !ops_c.pre_conv_armed() {
        bail!(
            "stamp_prefill_band_common: GDN P_GDN_CONV unarmed (missing={:?})",
            ops_c.pre_window_missing(crate::fused_args_gdn::P_GDN_CONV)
        );
    }
    if !ops_c.pre_hist_armed() {
        bail!(
            "stamp_prefill_band_common: GDN P_GDN_HIST unarmed (missing={:?})",
            ops_c.pre_window_missing(crate::fused_args_gdn::P_GDN_HIST)
        );
    }
    if !ops_c.pre_l2_armed() {
        bail!(
            "stamp_prefill_band_common: GDN P_GDN_L2 unarmed (missing={:?})",
            ops_c.pre_window_missing(crate::fused_args_gdn::P_GDN_L2)
        );
    }
    if !ops_c.pre_step_armed() {
        bail!(
            "stamp_prefill_band_common: GDN P_GDN_STEP unarmed (ring_pair_ok={}, missing={:?})",
            ops_c.pre_ring_pair_ok(),
            ops_c.pre_window_missing(crate::fused_args_gdn::P_GDN_STEP)
        );
    }
    if let Some(vgdn) = vgdn {
        if ops_c.n_row == 0 || ops_c.n_row > crate::fused_args_gdn::VERIFY_W {
            bail!(
                "stamp_prefill_band_common: GDN verify n_row={} outside 1..={}",
                ops_c.n_row,
                crate::fused_args_gdn::VERIFY_W
            );
        }
        crate::fused_args_gdn::fill_fused_args_gdn_verify(blob, &ops_c, vgdn);
    } else {
        crate::fused_args_gdn::fill_fused_args_gdn_pre(blob, &ops_c);
        crate::fused_args_gdn::clear_gdn_verify_window(blob);
    }
    // --- row D: P_QSA_Q/KV/PREP 48..=50 ------------------------------------
    let ops_d = crate::fused_args_qsa::qsa_pre_operands(
        inp.qsa.x,
        inp.qsa.q_out,
        inp.qsa.kv_out,
        inp.qsa.vv_out,
        inp.qsa.kstage,
        inp.qsa.qsa_out,
        inp.qsa.q_norm_tab,
        inp.qsa.k_norm_tab,
        inp.qsa.d_kcode,
        inp.qsa.d_kscale,
        inp.qsa.d_vcode,
        inp.qsa.d_vscale,
        inp.qsa.pos_bank,
        facts.done,
        si,
        inp.qsa.cslot,
        inp.qsa.agents,
        inp.qsa.kv_pos,
        inp.qsa.pagetbl,
        inp.qsa.max_pages,
        inp.qsa.t0,
        inp.qsa.t1,
        inp.qsa.d_partials,
        inp.qsa.d_qsa_ctr,
    );
    let ops_d = crate::fused_args_qsa::qsa_pre_wide_operands(
        ops_d,
        inp.qsa.b_cur_e4m3,
        inp.qsa.b_cur_sc,
        inp.qsa.idx_qk_w_tab,
        inp.qsa.idx_qk_s_tab,
        inp.qsa.idx_q_raw,
        inp.qsa.idx_k_raw,
        inp.qsa.idx_qn_tab,
        inp.qsa.idx_kn_tab,
        inp.qsa.idx_q_fp8,
        inp.qsa.idx_kcache,
        inp.qsa.idx_tail,
        inp.qsa.idx_kscale,
    );
    if let Some(reason) = ops_d.check() {
        bail!("stamp_prefill_band_common: QSA prefill operands refused: {reason}");
    }
    crate::fused_args_qsa::fill_fused_args_qsa_pre(blob, &ops_d);
    // --- row E: P_ATTN_PART/MERGE 51..=52 + P_OUT_PROJ 53 -------------------
    let ops_e = crate::fused_args_attn::attn_pre_operands(
        inp.attn.q_rows,
        inp.attn.out_rows,
        inp.attn.prefix,
        facts.w,
        inp.attn.kv_pos,
        inp.attn.out_proj_w_bank,
        inp.attn.out_proj_s_bank,
        inp.attn.out_proj_x_bank,
        inp.attn.out_proj_o_rows,
        si,
        inp.attn.cslot,
        inp.attn.agents,
        inp.attn.pagetbl,
        inp.attn.max_pages,
    );
    let attn_sub_done = if inp.attn.sub_done != 0 {
        inp.attn.sub_done
    } else {
        default_sub_done
    };
    let attn_sub_grp = if inp.attn.sub_grp != 0 {
        inp.attn.sub_grp
    } else {
        default_sub_grp
    };
    let ops_e = crate::fused_args_attn::attn_pre_wide_operands(
        ops_e,
        inp.attn.qfull_gate,
        inp.attn.qsa_out_e4m3,
        inp.attn.qsa_out_sc,
        inp.attn.idx_kcache,
        inp.attn.idx_q_fp8,
        inp.attn.idx_scores,
        inp.attn.idx_cand_a,
        inp.attn.idx_cand_b,
        inp.attn.idx_block_ids,
        inp.attn.idx_counts,
        inp.attn.idx_kscale,
        inp.attn.pp_flags,
        attn_sub_done,
        attn_sub_grp,
        inp.attn.pm_flags,
        inp.attn.out_proj_x_e4m3_bank,
        inp.attn.out_proj_x_sc_bank,
    );
    crate::fused_args_attn::fill_fused_args_attn_pre(&ops_e, blob)?;
    // --- row F: P_HC_NORM/DOWN/UP 54..=56 + P_COMBINE 57 --------------------
    let ops_f = crate::fused_args_hc::hc_pre_wide_operands(
        inp.hc.res,
        inp.hc.attn,
        inp.hc.xn,
        inp.hc.lo,
        inp.hc.cur,
        inp.hc.inject,
        inp.hc.partials_pre,
        inp.hc.partials_pre_words,
        inp.hc.hc_part,
        inp.hc.down_ctr,
        inp.hc.inj_ctr,
        inp.hc.refuse_word,
        w,
        inp.hc.tables,
        facts.n_layers,
        inp.hc.cur_e4m3,
        inp.hc.cur_sc,
    );
    crate::fused_args_hc::fill_pre_hc(blob, &ops_f);
    // --- row G: P_MOE_ROUTER 58 + P_QUANT_SHARED 62 -------------------------
    let wide_moe = w > PRE_W as usize || (inp.moe.mode_flags & 1) != 0;
    let moe_rows = if wide_moe { w as u64 } else { facts.pre_w };
    let ops_g = crate::fused_args_moe::moe_router_pre_wide_operands(
        inp.moe.logits,
        inp.moe.slot,
        inp.moe.rw,
        inp.moe.expert_list,
        inp.moe.memb_off,
        inp.moe.memb_slot,
        inp.moe.nk,
        inp.moe.grp_off,
        inp.moe.grp_cnt,
        inp.moe.grp_slot,
        inp.moe.ng,
        inp.moe.bpl_pre,
        moe_rows,
        inp.moe.tile_bm,
        inp.moe.mode_flags,
    );
    crate::fused_args_moe::fill_fused_args_router_pre(blob, &ops_g);
    let ops_g1 = crate::fused_args_moe::moe_quant_shared_pre_wide_operands(
        inp.moe.qs_x,
        inp.moe.qs_a8,
        inp.moe.qs_a8_sc,
        moe_rows,
        inp.moe.qs_a4_1x,
        inp.moe.qs_asc_1x,
        inp.moe.qs_flags,
    );
    crate::fused_args_moe::fill_fused_args_quant_shared_pre(blob, &ops_g1);
    // --- row G, FFN half: P_MOE_GU/DOWN/GATEUP/SHDOWN 59/60/61/63 -----------
    let ops_g2 = crate::fused_args_ffn::ffn_gateup_pre_wide_operands(
        crate::fused_args_ffn::PreFfnOperands {
            tier_codes: inp.ffn.tier_codes,
            tier_scales: inp.ffn.tier_scales,
            tier_wscale: inp.ffn.tier_wscale,
            slot_rows: inp.ffn.slot_rows,
            a4: inp.ffn.a4,
            a4_sc: inp.ffn.a4_sc,
            a4_down: inp.ffn.a4_down,
            asc_down: inp.ffn.asc_down,
            down_part: inp.ffn.down_part,
            rw_rows: inp.ffn.rw_rows,
            hidden_out: inp.ffn.hidden_out,
            residual: inp.ffn.residual,
            sh_gate: inp.ffn.sh_gate,
            sh_x_rows: inp.ffn.sh_x_rows,
            sh_out_rows: inp.ffn.sh_out_rows,
            nctr: inp.ffn.nctr,
            rows: moe_rows,
            gu_wide_flags: inp.ffn.gu_wide_flags,
            down_split_k: inp.ffn.down_split_k,
            down_wide_flags: inp.ffn.down_wide_flags,
            shdown_x_e4m3: inp.ffn.shdown_x_e4m3,
            shdown_x_sc: inp.ffn.shdown_x_sc,
            shdown_flags: inp.ffn.shdown_flags,
            ..Default::default()
        },
        inp.ffn.gateup_x,
        inp.moe.logits,
        moe_rows,
        inp.ffn.gateup_x_e4m3,
        inp.ffn.gateup_x_sc,
        inp.ffn.gateup_sh_e4m3,
        inp.ffn.gateup_sh_sc,
        inp.ffn.gateup_flags,
    );
    crate::fused_args_ffn::fill_fused_args_ffn_pre(blob, &ops_g2);
    Ok(())
}

/// Stamp the `[37, 64)` band for ONE chunk through rows A..G's fills, then push the
/// blob exactly once. Supports both legacy (`1..=16`) and Wide-`W` (`1..=1024`).
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn install_fused_prefill_chunk(
    stream: &Arc<CudaStream>,
    args: &FusedArgs,
    w: usize,
    si: usize,
    _pos0: usize,
    _dt: u64,
    _wt: u64,
    inp: &FusedPrefillChunkInputs,
) -> Result<()> {
    let Some(p) = fused_prefill_operands() else {
        bail!(
            "AKS_FUSED=1 refuses this prefill chunk: install_fused_prefill_chunk ran with no \
             prefill operand hook installed, so the band's per-boot overlay \
             (A_DONE_P / A_GRP_P / A_EPOCH_P / A_NBOUND_P) has no values."
        );
    };
    check_prefill_n_bound(p.n_bound, p.n_layers)?;
    if w == 0 || w > PRE_W_MAX as usize {
        bail!(
            "AKS_FUSED=1 refuses this prefill chunk: {w} real rows at session {si}, outside \
             1..={PRE_W_MAX} (PRE_W_MAX)."
        );
    }
    let Some(ple_base) = fused_base_operands().and_then(|b| b.ple.as_ref()) else {
        bail!(
            "AKS_FUSED=1 refuses this prefill chunk: no PLE operand snapshot is installed \
             (`install_fused_base_operands` carries it), so SIDs 38..=42 have no static \
             weights and no `dt[71]` ring to publish."
        );
    };
    if has_prefill_operand_gaps(inp) {
        let gaps = prefill_panicking_operand_gaps(inp);
        if !gaps.is_empty() {
            let n = gaps.len();
            bail!(
                "AKS_FUSED=1 refuses this prefill chunk: {n} carrier operand(s) that the band's own \
                 fills dereference are still 0 — {gaps:?}."
            );
        }
    }
    let facts = FusedPrefillChunkFacts {
        w: w as u64,
        pre_w: (w as u64).max(PRE_W as u64),
        done: args.prefill_done_ptr(),
        n_layers: p.n_layers as u64,
    };
    let sub_done = args.pre_sub_done_ptr();
    let sub_grp = args.pre_sub_grp_ptr();
    unsafe {
        args.with_blob_mut(|blob| {
            let len = blob.len();
            let blob: &mut [u64; BLOB_WORDS] = blob.try_into().map_err(|_| {
                anyhow::anyhow!(
                    "install_fused_prefill_chunk refuses this chunk: the mapped fused-args mirror \
                     is {len} words, not {BLOB_WORDS}."
                )
            })?;
            stamp_prefill_band_common(
                blob,
                w,
                si,
                &facts,
                ple_base,
                inp,
                None,
                sub_done,
                sub_grp,
            )?;
            // Restore prefill bank 2 counters + clear any prior verify_round / batch_decode overlay.
            blob[A_DONE_P] = p.done;
            blob[A_GRP_P] = p.grp;
            blob[A_EPOCH_P] = p.epoch;
            blob[A_NBOUND_P] = p.n_bound as u64;
            blob[Q_LIVE_ROWS_SLOT] = 0;
            blob[R_LIVE_ROWS_SLOT] = 0;
            clear_verify_hc_slots(blob);
            crate::fused_args_tail::clear_fused_args_tail_verify(blob);
            clear_batch_meta_window(blob);
            blob[W94_SPEC_MODE_FLAGS_SLOT] &= !SPEC_FLAG_TREE2_VERIFY;
            Ok(())
        })
    }?;
    args.refreeze_static()?;
    args.upload(stream)
}

/// Stamp the `[37, 64)` trunk band, `VERIFY_BANK = 5` counters (`A_DONE_P..A_NBOUND_P`,
/// `196` boundaries for standalone `fused_verify`; single-launch `fused_spec_round` passes
/// `SPEC_ROUND_BANK = 7` / `198` via kernel args and no Stage-7C/7D verify stage reads
/// `A_DONE_P..A_NBOUND_P`), `Q_LIVE_ROWS`/`R_LIVE_ROWS`, Window `92` (`VGDN_*`), HC `[32..36)`,
/// and head-tail `[32..42)` slots for ONE multi-row verify round (`1 <= w <= VERIFY_W`), then push once.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn install_fused_verify_chunk(
    stream: &Arc<CudaStream>,
    args: &FusedArgs,
    w: usize,
    si: usize,
    _pos0: usize,
    _dt: u64,
    _wt: u64,
    inp: &FusedVerifyChunkInputs,
) -> Result<()> {
    let Some(p) = fused_prefill_operands() else {
        bail!(
            "AKS_FUSED=1 refuses fused_verify: no prefill operand hook installed \
             (call fused_args_build first)."
        );
    };
    check_prefill_n_bound(p.n_bound, p.n_layers)?;
    if w == 0 || w > VERIFY_W as usize {
        bail!(
            "AKS_FUSED=1 refuses fused_verify at session {si}: live_rows={w} is outside \
             1..={VERIFY_W}."
        );
    }
    let Some(ple_base) = fused_base_operands().and_then(|b| b.ple.as_ref()) else {
        bail!(
            "AKS_FUSED=1 refuses fused_verify: no PLE operand snapshot installed \
             (`install_fused_base_operands`)."
        );
    };
    if has_verify_operand_gaps(inp) {
        let gaps = verify_operand_gaps(inp);
        if !gaps.is_empty() {
            let n = gaps.len();
            bail!(
                "AKS_FUSED=1 refuses fused_verify: {n} required operand(s) are 0 — {gaps:?}."
            );
        }
    }
    inp.tail
        .validate()
        .map_err(|e| anyhow::anyhow!("AKS_FUSED=1 refuses fused_verify tail args: {e}"))?;

    let verify_done = args.verify_done_ptr();
    let verify_grp = args.verify_grp_ptr();
    let verify_epoch = args.verify_epoch_ptr();
    let verify_n_bound = n_bound_verify(p.n_layers) as u64;
    let facts = FusedPrefillChunkFacts {
        w: w as u64,
        pre_w: VERIFY_W as u64,
        done: verify_done,
        n_layers: p.n_layers as u64,
    };
    let sub_done = args.pre_sub_done_ptr();
    let sub_grp = args.pre_sub_grp_ptr();
    unsafe {
        args.with_blob_mut(|blob| {
            let len = blob.len();
            let blob: &mut [u64; BLOB_WORDS] = blob.try_into().map_err(|_| {
                anyhow::anyhow!(
                    "install_fused_verify_chunk refuses launch: mirror is {len} words, not \
                     {BLOB_WORDS}."
                )
            })?;
            stamp_prefill_band_common(
                blob,
                w,
                si,
                &facts,
                ple_base,
                &inp.prefill,
                Some(&inp.vgdn),
                sub_done,
                sub_grp,
            )?;
            // Stamp standalone `VERIFY_BANK = 5` (`196` boundaries) into `A_DONE_P..A_NBOUND_P`
            // (legacy pre-Stage-7C `run_pre_narrow` fallback only; Stage-7C/7D `run_s7c_verify_moe_unified`
            // uses `d_moe_nctr`, and single-launch `fused_spec_round` passes `SPEC_ROUND_BANK = 7` / `198`
            // directly via kernel params).
            blob[A_DONE_P] = verify_done;
            blob[A_GRP_P] = verify_grp;
            blob[A_EPOCH_P] = verify_epoch;
            blob[A_NBOUND_P] = verify_n_bound;
            // Gate MoE GU / DOWN routed-expert work on `live_rows = w`.
            blob[Q_LIVE_ROWS_SLOT] = w as u64;
            blob[R_LIVE_ROWS_SLOT] = w as u64;
            // Narrow prefill-width (16) windows whose device `run_pre` / `run_pre_w`
            // bodies already accept `VERIFY_W = 8` (`10 * VERIFY_W` for router `nsel`).
            let vw = VERIFY_W as u64;
            blob[V_ATTN_PART_WIDTH_SLOT] = vw;
            blob[V_ATTN_MERGE_WIDTH_SLOT] = vw;
            blob[V_COMBINE_ROWS_SLOT] = vw;
            blob[V_MOE_ROUTER_NSEL_SLOT] = 10 * vw;
            blob[V_MOE_ROUTER_ROWS_SLOT] = vw;
            blob[V_MOE_GU_ROWS_SLOT] = vw;
            blob[V_MOE_DOWN_ROWS_SLOT] = vw;
            blob[V_MOE_GATEUP_ROWS_SLOT] = vw;
            blob[V_QUANT_SHARED_ROWS_SLOT] = vw;
            blob[V_MOE_SHDOWN_ROWS_SLOT] = vw;
            // Stamp `[32..36)` HC verify slots and `[32..42)` head-tail verify slots.
            fill_verify_hc_slots(blob, &inp.hc);
            crate::fused_args_tail::fill_fused_args_tail_verify(blob, &inp.tail);
            // Clear Window 93 so verify never trips `B_NUM_ROWS != 0` batch branches.
            clear_batch_meta_window(blob);
            Ok(())
        })
    }?;
    args.refreeze_static()?;
    args.upload(stream)
}

/// Stamp the `[37, 64)` trunk band, `BATCH_BANK = 6` counters (`A_DONE_P..A_NBOUND_P`,
/// `356` boundaries under Stage-7E), `Q_LIVE_ROWS`/`R_LIVE_ROWS`, Window `93` (`B_*` `5952..=5964`),
/// HC `[32..36)`, and head-tail `[32..42)` slots for ONE multi-agent `fused_batch_decode`
/// round (`1 <= m_rows <= BATCH_MAX_ROWS = 16`), then push once.
pub(crate) unsafe fn install_fused_batch_chunk(
    stream: &Arc<CudaStream>,
    args: &FusedArgs,
    m_rows: usize,
    _dt: u64,
    _wt: u64,
    inp: &FusedBatchChunkInputs,
) -> Result<()> {
    let Some(p) = fused_prefill_operands() else {
        bail!(
            "AKS_FUSED=1 refuses fused_batch_decode: no prefill operand hook installed \
             (call fused_args_build first)."
        );
    };
    check_prefill_n_bound(p.n_bound, p.n_layers)?;
    if m_rows == 0 || m_rows > BATCH_MAX_ROWS as usize {
        bail!(
            "AKS_FUSED=1 refuses fused_batch_decode: m_rows={m_rows} is outside \
             1..={BATCH_MAX_ROWS}."
        );
    }
    if inp.meta.num_rows != m_rows as u64 {
        bail!(
            "AKS_FUSED=1 refuses fused_batch_decode: meta.num_rows ({}) != m_rows ({m_rows}).",
            inp.meta.num_rows
        );
    }
    let Some(ple_base) = fused_base_operands().and_then(|b| b.ple.as_ref()) else {
        bail!(
            "AKS_FUSED=1 refuses fused_batch_decode: no PLE operand snapshot installed \
             (`install_fused_base_operands`)."
        );
    };
    if has_batch_operand_gaps(inp) {
        let gaps = batch_operand_gaps(inp);
        if !gaps.is_empty() {
            let n = gaps.len();
            bail!(
                "AKS_FUSED=1 refuses fused_batch_decode: {n} required operand(s) invalid — {gaps:?}."
            );
        }
    }
    inp.tail
        .validate()
        .map_err(|e| anyhow::anyhow!("AKS_FUSED=1 refuses fused_batch_decode tail args: {e}"))?;

    let batch_done = args.batch_done_ptr();
    let batch_grp = args.batch_grp_ptr();
    let batch_epoch = args.batch_epoch_ptr();
    let batch_n_bound = n_bound_batch_decode(p.n_layers) as u64;
    let si_default = inp.meta.prefill_si as usize;
    let facts = FusedPrefillChunkFacts {
        w: m_rows as u64,
        pre_w: m_rows as u64,
        done: batch_done,
        n_layers: p.n_layers as u64,
    };
    let sub_done = args.pre_sub_done_ptr();
    let sub_grp = args.pre_sub_grp_ptr();
    unsafe {
        args.with_blob_mut(|blob| {
            let len = blob.len();
            let blob: &mut [u64; BLOB_WORDS] = blob.try_into().map_err(|_| {
                anyhow::anyhow!(
                    "install_fused_batch_chunk refuses launch: mirror is {len} words, not \
                     {BLOB_WORDS}."
                )
            })?;
            // Stamps `[37..64)` and clears Window 92 (`VGDN_*`); repopulates Window 92 when
            // `BATCH_MODE_MULTI_SPEC` provides 16-row VGDN staging buffers.
            stamp_prefill_band_common(
                blob,
                m_rows,
                si_default,
                &facts,
                ple_base,
                &inp.prefill,
                None,
                sub_done,
                sub_grp,
            )?;
            if let Some(ref vgdn) = inp.vgdn {
                crate::fused_args_gdn::fill_gdn_verify_window(blob, vgdn);
            }
            // Point the trunk router's internal barriers at BATCH_BANK = 6 (`356` boundaries under Stage-7E).
            blob[A_DONE_P] = batch_done;
            blob[A_GRP_P] = batch_grp;
            blob[A_EPOCH_P] = batch_epoch;
            blob[A_NBOUND_P] = batch_n_bound;
            // Gate MoE GU / DOWN routed-expert work on `m_rows` (`1..=16`).
            let mw = m_rows as u64;
            blob[Q_LIVE_ROWS_SLOT] = mw;
            blob[R_LIVE_ROWS_SLOT] = mw;
            blob[V_ATTN_PART_WIDTH_SLOT] = mw;
            blob[V_ATTN_MERGE_WIDTH_SLOT] = mw;
            blob[V_COMBINE_ROWS_SLOT] = mw;
            blob[V_MOE_ROUTER_NSEL_SLOT] = 10 * mw;
            blob[V_MOE_ROUTER_ROWS_SLOT] = mw;
            blob[V_MOE_GU_ROWS_SLOT] = mw;
            blob[V_MOE_DOWN_ROWS_SLOT] = mw;
            blob[V_MOE_GATEUP_ROWS_SLOT] = mw;
            blob[V_QUANT_SHARED_ROWS_SLOT] = mw;
            blob[V_MOE_SHDOWN_ROWS_SLOT] = mw;
            // Stamp `[32..36)` HC head-tap slots, `[32..42)` head-tail batch slots,
            // and Window 93 (`5952..=5964`).
            fill_verify_hc_slots(blob, &inp.hc);
            crate::fused_args_tail::fill_fused_args_tail_batch(blob, &inp.tail);
            fill_batch_meta_window(blob, &inp.meta);
            blob[W94_SPEC_MODE_FLAGS_SLOT] &= !SPEC_FLAG_TREE2_VERIFY;
            Ok(())
        })
    }?;
    args.refreeze_static()?;
    args.upload(stream)
}

/// Does the prefill line have a counter bank of its own? A9 (LEAD-ADJUDICATIONS-P1.md)
/// settled this: `PREFILL_BANK = 2` is a stage index into `stage_sync`'s addressing,
/// NOT an index into the trunk's `done` allocation, where words `[32, 48)` are the
/// participation VISIT region. So the prefill leg gets its own contiguous, never-reset
/// triple (`PRE_CTR_BANK_WORDS`), exactly the way `DRAFT_BANK` does at
/// `dflash2_runtime.rs:2390-2412`, and the widest line `stage_sync` can reach —
/// `grp.add((2 * 188 + 46) * 16 + 15)` — must be inside it. Two banks are
/// `COMPOSED_BANK` (0) and `DRAFT_BANK` (1); nothing about them moves.
const fn prefill_counters_exist() -> bool {
    PRE_CTR_BANK_WORDS
        == PRE_DONE_WORDS + PRE_GRP_WORDS + PRE_CTR_LINE_WORDS
        && PRE_GRP_WORDS > (PRE_CTR_BANK * PRE_CTR_GRP_LINES + PRE_CTR_GRP_ACTIVE - 1)
            * PRE_CTR_LINE_WORDS
        && PRE_DONE_WORDS > PRE_CTR_BANK * PRE_CTR_LINE_WORDS
}

const _: () = assert!(
    prefill_counters_exist(),
    "A9: stage_sync's widest prefill index must land inside the prefill bank — if this \
     fails, PREFILL_BANK would again be walking somebody else's counters and the launch \
     would hang at 376 resident CTAs with no trap"
);

/// Item 5's comparator: refuse a `fused_prefill` launch whose `n_bound` is not
/// the total this blob was built for, and refuse it with the composition and the
/// coordinates, never with a remedy that drops `AKS_FUSED`.
pub(crate) fn check_prefill_n_bound(nb: u32, n_layers: u32) -> Result<()> {
    let want = n_bound_prefill(n_layers);
    if nb != want {
        bail!(
            "AKS_FUSED=1 refuses the PREFILL fused arm: the launch carries n_bound = {nb} but \
             the blob was built for {} boundaries for {n_layers} layers \
             (`n_bound_prefill(48) = {N_BOUND_PREFILL_48}`, host mirror of \
             rustgpu/src/kernels/fused.rs). One of the two is wrong: a launch that executes \
             FEWER boundaries than its `n_bound` never marks a boundary `last`, so the epoch \
             never turns and {FUSED_CTAS} resident CTAs hang at 376 — invisible to a bit diff. \
             What is missing is the prefill stage count agreeing with the `b!()`/`stage_sync` \
             calls `prefill_round` actually makes (P_BPL_PRE = {P_BPL_PRE} per layer + \
             P_EMBED {P_EMBED_STAGES} + layer 1's `P_PLE_*` block {P_PLE_STAGES_PRE} + prefill \
             tail {P_HEAD_TAIL_STAGES}); it is not the decode bill — 973 / 82 / 1055 and \
             `n_rows_composed` stay byte-identical (BRIEF-P1 §3, no `n_bound` creep).",
            want
        );
    }
    Ok(())
}

/// `MoeFusedOperands` from the installed FFN snapshot. The three router counter
/// words come from THIS handle (`self.done_ptr()` and friends), not from the
/// snapshot's `done/grp/epoch`, which are installed before `FusedArgs::new` and
/// may legitimately be zero at that moment; `build` rewrites those four slots
/// last either way.
fn moe_operands(
    f: &crate::fused_args_ffn::FfnOperands,
    me: &FusedArgs,
) -> crate::fused_args_moe::MoeFusedOperands {
    use crate::fused_args_moe::MoeLayerWeights;
    let b = f.bufs;
    let t = f.tables;
    let l0 = f.l0;
    crate::fused_args_moe::MoeFusedOperands {
        cur: b.cur,
        attn_out: b.attn_out,
        res_hc: b.res_hc,
        inject: b.inject,
        router_logits: b.router_logits,
        slot_map: b.slot,
        rweights: b.rweights,
        mu_el: b.mu_el,
        mu_mo: b.mu_mo,
        mu_ms: b.mu_ms,
        mu_nk: b.mu_nk,
        mu_go: b.mu_go,
        mu_gc: b.mu_gc,
        mu_gs: b.mu_gs,
        mu_ng: b.mu_ng,
        a4: b.a4,
        asc: b.asc,
        a4_down: b.a4_down,
        asc_down: b.asc_down,
        gate_k1: b.gate_k1,
        up_k1: b.up_k1,
        down_k1: b.down_k1,
        moe_m: b.moe_m,
        moe_nctr: b.moe_nctr,
        sh_m: b.sh_m,
        sh_out: b.sh_out,
        moe_g: b.moe_g,
        tier_codes: t.tier_codes,
        tier_scales: t.tier_scales,
        tier_wscale: t.tier_wscale,
        wt_l0: MoeLayerWeights {
            gate_w: l0.gate_w,
            sh_gate: 0,
            sh_gate_s: 0,
            sh_up: 0,
            sh_up_s: 0,
            sh_down: l0.sh_down,
            sh_down_s: l0.sh_down_s,
            sh_gate_scalar: 0,
            t2_codes: l0.tier2_codes,
            t2_scales: l0.tier2_scales,
            t2_wscale: l0.tier2_wscale,
        },
        done: me.done_ptr,
        grp: me.grp_ptr,
        epoch: me.epoch_ptr,
        ks_gu: f.ks_gu,
        ks_down: f.ks_down,
        n_sel: f.n_sel,
    }
}

/// `HcFusedOperands` from the same snapshot; `taps` comes from the hook because
/// `d_taps` is a DFlash2 allocation the FFN snapshot never saw.
fn hc_operands(
    f: &crate::fused_args_ffn::FfnOperands,
    taps: crate::fused_args_hc::HcTapRegion,
    n_layers: u32,
) -> crate::fused_args_hc::HcFusedOperands {
    use crate::fused_args_hc::{HcBuffers, HcTables};
    let b = f.bufs;
    let t = f.tables;
    crate::fused_args_hc::HcFusedOperands {
        bufs: HcBuffers {
            res_hc: b.res_hc,
            xn: b.xn,
            lo: b.lo,
            cur: b.cur,
            gate: b.gate,
            inject: b.inject,
            hc_part: b.hc_part,
            inj_ctr: b.inj_ctr,
            down_ctr: b.down_ctr,
            down_ctr_head: b.down_ctr_head,
            partials: b.partials,
        },
        tables: HcTables {
            norm: t.hc_norm,
            down: t.hc_down,
            down_s: t.hc_down_s,
            up: t.hc_up,
            up_s: t.hc_up_s,
            inject: t.hc_inject,
        },
        taps,
        n_layers: n_layers as u64,
    }
}

/// Step (2) of [`FusedArgs::build`]: the base windows through the six pure fill
/// modules. Returns the producers that actually ran, so the debug gate can tell
/// a wired overlap from an unwired one. A fill whose operands are missing is
/// SKIPPED (its windows stay with the wave-1 builder that still writes them) —
/// `build` never writes a window twice on purpose and never fails a load for a
/// seam another slice has not landed yet, but it does report the skip.
fn fill_base_regions(blob: &mut [u64; BLOB_WORDS], me: &FusedArgs) -> Result<Vec<&'static str>> {
    let mut ran: Vec<&'static str> = Vec::new();
    let hook = fused_base_operands();
    let f = crate::fused_args_ffn::ffn_operands().ok_or_else(|| {
        anyhow::anyhow!(
            "AKS_FUSED=1 refuses the DECODE fused arm: `fused_args_ffn::ffn_operands()` is `None` \
             — `install_ffn_operands` must run before `FusedArgs::build` so HC and MoE windows \
             never reach the device cleared"
        )
    })?;
    {
        let taps = hook.and_then(|h| h.hc_taps).unwrap_or_default();
        let hc = hc_operands(&f, taps, me.n_layers);
        let gaps = hc.gaps();
        if gaps.is_empty() {
            crate::fused_args_hc::fill_fused_args_hc(blob, &hc);
            ran.push(P_HC);
        } else {
            bail!(
                "build: fill_fused_args_hc operands incomplete: {gaps:?} — install_ffn_operands \
                 must have run with every hc buffer and bank address"
            );
        }
        let moe = moe_operands(&f, me);
        if let Err(err) = moe.validate() {
            bail!(
                "build: fill_fused_args_moe operands incomplete: unset {:?}; profile {:?}",
                err.unset,
                err.bad_profile
            );
        }
        crate::fused_args_moe::fill_fused_args_moe(blob, &moe);
        ran.push(P_MOE);
    }
    // WAVE11 B34 CUT (site fused_args.rs:2304, arm=DECODE). The `if let Some(h) =
    // hook` wrapper that stood here WAS the non-fused route: with no
    // `install_fused_base_operands` call the four fills below were skipped,
    // `fill_base_regions` still answered `Ok(ran)`, and `build` uploaded a blob
    // whose gdn/qsa/ple/tail windows are exactly what step (1) cleared — the
    // "window nothing writes at all" shape the header at 2109-2113 says a
    // null-guarded stage refuses on in silence. The hook is now required, so an
    // unwired base half refuses the boot instead of launching on cleared words.
    //
    // A per-set `None` below stays legal ONLY where `WAVE1_TRANSITIONAL_DUPES`
    // (2390-2394) still declares that producer's windows to a wave-1
    // builder (P_GDN 5-9, P_QSA 10/11/12/15, P_TAIL 20/31/33/34 — the embed and
    // the gated head window are `P_HEAD`'s own rows now, so they are no part of
    // this hand-off) — that is a declared hand-off, not a route, and
    // `report_producers` keeps printing it. `ple` has NO wave-1 builder and is
    // strictly required.
    let h = hook.ok_or_else(|| {
        anyhow::anyhow!(
            "AKS_FUSED=1 refuses the DECODE fused arm at fused_args.rs:2304: \
             `fused_base_operands()` is `None`, so `fill_fused_args_gdn/qsa/ple/tail` were \
             skipped without error and their windows reach the device as the zeros build step \
             (1) cleared — what is missing is the BASE-region operand install: \
             `install_fused_base_operands` has not been called before `FusedArgs::build` (its \
             one production caller is `install_fused_operands` in native_engine.rs, which \
             publishes this hook at its own `crate::fused_args::install_fused_base_operands` \
             call), so the gdn/qsa/ple/tail windows of [0,4096) reach the device with no \
             operand behind them."
        )
    })?;
    if let Some(ops) = &h.gdn {
        let missing = ops.missing_operands();
        if !missing.is_empty() {
            bail!("build: gdn operands incomplete: {missing:?}");
        }
        crate::fused_args_gdn::fill_fused_args_gdn(blob, ops);
        ran.push(P_GDN);
    }
    if let Some(ops) = &h.qsa {
        if let Some(reason) = crate::fused_args_qsa::qsa_fused_operand_error(ops) {
            bail!("build: qsa operands incomplete: {reason}");
        }
        crate::fused_args_qsa::fill_fused_args_qsa(blob, ops);
        ran.push(P_QSA);
    }
    let ple_ops = h.ple.as_ref().ok_or_else(|| {
        anyhow::anyhow!(
            "AKS_FUSED=1 refuses the DECODE fused arm: `FusedBaseOperands::ple` is `None` \
             — no wave-1 builder writes PLE windows 21..=25, so leaving them cleared would \
             silently drop the per-layer PLE term"
        )
    })?;
    crate::fused_args_ple::ple_port_guard(ple_ops)
        .map_err(|e| anyhow::anyhow!("build: ple operands incomplete: {e:?}"))?;
    crate::fused_args_ple::fill_fused_args_ple(blob, ple_ops);
    ran.push(P_PLE);
    if let Some(ops) = &h.tail {
        ops.validate()
            .map_err(|e| anyhow::anyhow!("build: tail operands incomplete: {e}"))?;
        crate::fused_args_tail::fill_fused_args_tail(blob, ops);
        ran.push(P_TAIL);
    }
    // WAVE11-P1 / PF02 item 3: the PREFILL band's own words. An absent hook is
    // NOT an error here — a decode-only boot never launches `fused_prefill`, and
    // the band reaches the device exactly as step (1) cleared it, which is what
    // the claimed words are allowed to do while no producer is installed. What
    // IS refused, loudly and by name, is a `fused_prefill` LAUNCH against that
    // band: `install_fused_prefill_operands` and `check_prefill_n_bound` carry
    // the same shape of failure the DECODE arm above at site 2304 carries, so a
    // prefill window can never reach a stage as "cleared zeros" without somebody
    // being told. That decode refusal itself is untouched (R7: it must stay).
    if let Some(p) = fused_prefill_operands() {
        check_prefill_n_bound(p.n_bound, p.n_layers)?;
        blob[A_DONE_P] = p.done;
        blob[A_GRP_P] = p.grp;
        blob[A_EPOCH_P] = p.epoch;
        blob[A_NBOUND_P] = p.n_bound as u64;
        // W12-INTEGRATE: no `blob[A_PRE_W_SLOT] = p.pre_w` here. Word 2369 is
        // `A_PRE_TOKS`, this chunk's token-id bank, and window 37 is stamped per
        // chunk by `fill_fused_args_embed_pre`; a per-boot 16 in either slot is
        // the silent corruption WAVE12-CORRECTIONS §1 names.
        ran.push(P_PRE_ORCH);
    }
    Ok(ran)
}

/// Step (4) of [`FusedArgs::build`]: the drafter region — the `DraftSources`
/// snapshot slice 13 installs and the weight bank slice 12 binds, both before
/// the single upload. An absent snapshot IS an error now (K01, PLAN-7 §BATCH 1):
/// the only production caller of [`FusedArgs::build`] is `fused_args_build`, which runs
/// `install_fused_draft_side` first and refuses the boot when no checkpoint loaded, so a
/// missing snapshot here is a torn seam. What it used to return quietly — the region left
/// as step (1) cleared it — is the base-only round the batch gate counts as a FAIL.
fn fill_drafter_regions(blob: &mut [u64]) -> Result<Vec<&'static str>> {
    let mut ran: Vec<&'static str> = Vec::new();
    match crate::fused_args_draft::draft_sources_ref() {
        Ok(src) => {
            crate::fused_args_draft::fill_fused_args_draft(blob, src)?;
            ran.push(P_DRAFT);
        }
        Err(e) => bail!(
            "build: the drafter snapshot is missing ({e:#}) — `install_fused_draft_side` must \
             run before `FusedArgs::build`; leaving windows 64..95 cleared is a base-only \
             fused launch, which AKS_FUSED=1 refuses (gate: n_bound = 1055 = 973 + 82)."
        ),
    }
    // WAVE11 B34 CUT (site fused_args.rs:2354, arm=DRAFT). The nested
    // `if let Some(h) = fused_base_operands() { if let Some(b) = &h.draft_weights
    // { … } }` that stood here WAS the non-fused route: `bind_draft_weights` is
    // reached only if the hook exists AND carries `draft_weights`, so either
    // `None` skipped slice 12's weight band without error and its words reached
    // the device as the zeros build step (1) cleared — the same base-only round
    // the snapshot arm above already refuses. Both `None`s now refuse the boot;
    // `install_fused_draft_side` keeps binding the band on its own path (and runs
    // the K02 64..=70 ledger there, `native_engine.rs:14095-14111`), so closing
    // this quiet branch removes a route, not the producer.
    let h = fused_base_operands().ok_or_else(|| {
        anyhow::anyhow!(
            "AKS_FUSED=1 refuses the DRAFT fused arm at fused_args.rs:2353: no \
             `fused_base_operands()` hook is installed, so `bind_draft_weights` is unreachable \
             and the draft weight band stays as the zeros build step (1) cleared — what is \
             missing is `install_fused_base_operands` before `FusedArgs::build`: nothing \
             supplies the DRAFTER region [4096,6144) weight band."
        )
    })?;
    let b = h.draft_weights.as_ref().ok_or_else(|| {
        anyhow::anyhow!(
            "AKS_FUSED=1 refuses the DRAFT fused arm at fused_args.rs:2354: \
             `FusedBaseOperands::draft_weights` is `None`, so slice 12's weight band would be \
             skipped silently and its windows reach the device as the zeros build step (1) \
             cleared — what is missing is the published `FusedBaseOperands::draft_weights` \
             itself: no installed operand table carries the DRAFTER region [4096,6144) band."
        )
    })?;
    crate::fused_args_draft_weights::bind_draft_weights(blob, b)
        .map_err(|e| anyhow::anyhow!("build: bind_draft_weights refused: {e}"))?;
    Ok(ran)
}

/// One device-pointer word: the stage that reads it, its absolute slot, and what
/// lives behind it. The three maps below are the machine-readable form of the
/// "every table word is inside one SID window and no two windows collide" claim
/// that `tests::the_pointer_table_map` prints.
struct TableSlot {
    sid: usize,
    slot: usize,
    what: &'static str,
}

/// The FFN half's table words as `build_fused_args_ffn` writes them
/// (`fused_args_ffn.rs:1128-1230`): nine `FfnTables` fields, ten words, because
/// the `hc_norm` bank is read by two stages (SID 1 and SID 4) and must be the
/// same allocation in both.
const FFN_TABLE_MAP: [TableSlot; 10] = [
    TableSlot {
        sid: crate::fused_args_hc::hc_norm::SID,
        slot: crate::fused_args_hc::hc_norm::A_NORM,
        what: "hc_norm bank u64[97], parked by the hc fill (attn+ffn+head taps)",
    },
    TableSlot {
        sid: crate::fused_args_hc::hc_down::SID,
        slot: crate::fused_args_hc::hc_down::A_DOWN,
        what: "hc_down bank u64[97]",
    },
    TableSlot {
        sid: crate::fused_args_hc::hc_down::SID,
        slot: crate::fused_args_hc::hc_down::A_DOWN_S,
        what: "hc_down_s scale bank u64[97]",
    },
    TableSlot {
        sid: crate::fused_args_hc::hc_up::SID,
        slot: crate::fused_args_hc::hc_up::A_W,
        what: "hc_up bank u64[97]",
    },
    TableSlot {
        sid: crate::fused_args_hc::hc_up::SID,
        slot: crate::fused_args_hc::hc_up::A_SC,
        what: "hc_up_s scale bank u64[97]",
    },
    TableSlot {
        sid: crate::fused_args_hc::hc_up::SID,
        slot: crate::fused_args_hc::hc_up::A_INJW,
        what: "hc_inject bank u64[97] (entry 96 unread)",
    },
    TableSlot {
        sid: crate::fused_args_ffn::combine::SID,
        slot: crate::fused_args_ffn::combine::A_NORM,
        what: "hc_norm bank, again: same allocation as SID 1",
    },
    TableSlot {
        sid: crate::fused_args_ffn::moe_gu::SID,
        slot: crate::fused_args_ffn::moe_gu::A_CODES,
        what: "tier codes bank u64[144]",
    },
    TableSlot {
        sid: crate::fused_args_ffn::moe_gu::SID,
        slot: crate::fused_args_ffn::moe_gu::A_SCALES,
        what: "tier scales bank u64[144]",
    },
    TableSlot {
        sid: crate::fused_args_ffn::moe_gu::SID,
        slot: crate::fused_args_ffn::moe_gu::A_WSC,
        what: "tier weight-scale bank u64[144]",
    },
];

/// The stage owning attention table `i`: the table's slot comes straight from
/// the half that wrote it, so this file cannot invent a different answer. (Not
/// `const`: `fused_attn_table_slot` reads a table-metadata array, and the slot
/// only has to be right at the time the map is checked.)
fn attn_table_sid(i: usize) -> usize {
    sid_of(crate::fused_args_attn::fused_attn_table_slot(i))
}

/// A `NativeEngine` with nothing in it, so [`FusedArgs::build`] can name the
/// attention/FFN builder methods without an `eng` argument (CONTRACT.md freezes
/// the signature without one). See the module header's "why dropping `eng` is
/// possible": both builders ignore `self` — the FFN one says `let _ = self;`,
/// the attention one only reads its installed snapshot — so every field here is
/// unused. It is `None`/zero by construction and touches no driver call.
///
/// Two fragilities are deliberate: a new `NativeEngine` field breaks this
/// literal (so the seam is visible the day it changes), and a builder that ever
/// starts reading `self` would read an empty handle (which is why the header
/// asks the lead for a receiver-free entry point instead of growing this).
fn builder_receiver() -> NativeEngine {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, AtomicUsize};
    NativeEngine {
        tx: Mutex::new(None),
        queue: Arc::new(AtomicUsize::new(0)),
        max_context: 0,
        actor: Mutex::new(None),
        batch_count: Arc::new(AtomicUsize::new(0)),
        batched_requests: Arc::new(AtomicUsize::new(0)),
        batched_tokens: Arc::new(AtomicU64::new(0)),
    }
}

/// The three monotone barrier buffers. After the `alloc_zeros` in
/// [`FusedArgs::new`] no host code writes them again; `stage_sync` is the only
/// writer. The `*_slice()` accessors hand them to the launch site so nothing
/// allocates a second, disagreeing copy of the same counters.
struct BarrierBufs {
    done: crate::graph_cache::DevBuf<u64>,
    _grp: crate::graph_cache::DevBuf<u64>,
    epoch: crate::graph_cache::DevBuf<u64>,
}

/// DCTX22 — the H4 dump's pinned read-back staging, installed on the first
/// armed [`FusedArgs::we1a_dump`] and reused for the life of the stream. The
/// `usize` fields are cached page-locked pointers, the same device the D2H is
/// handed as `&mut [u64]` destinations (`dflash2_forward.rs:3172-3175` is the
/// precedent): the raw-slice form of [`cudarc::driver::HostSlice`] carries no
/// completion event of its own (cudarc 0.19.10 `core.rs:1426`), so the ONLY
/// wait on the served path is the bounded one `we1a_dump` budgets — passing
/// `&mut PinnedHostSlice` instead (core.rs:1589) would make the next token's
/// `as_slice()`/`Drop` park on the pinned slice's own event after a timeout.
struct EngageStaging {
    /// 1,280-word whole-bank destination, owned for its lifetime and its raw
    /// address (`_`-named because only `Drop` reads it — same convention as
    /// `OdoCarrier::_pin` at :661).
    _bank: PinnedHostSlice<u64>,
    bank_ptr: usize,
    /// The epoch line's destination (1 word, same site as the old `Vec`).
    _epoch: PinnedHostSlice<u64>,
    epoch_ptr: usize,
}

/// Blob + pinned mirror + barrier counters for the one-launch decode step.
///
/// `'static` by construction: it holds no reference to the model or the engine,
/// so it can live inside `FusedDecode` inside `NativeModel`. `Send` but not
/// `Sync` (the `RefCell` mirror) — one thread drives the decode loop, which is
/// how the engine actor is built (`aksie-native-engine`, native_engine.rs:3038).
pub(crate) struct FusedArgs {
    /// Pinned host mirror of the blob, [`BLOB_WORDS`] u64 (48 KiB). The builders
    /// and the stamper write it, the H2D reads it. `RefCell` because every
    /// method here is `&self` while the agreed builder ABI is
    /// `(&self, blob: &mut [u64])`.
    stage: RefCell<PinnedHostSlice<u64>>,
    /// Device blob: allocated once, re-uploaded in place forever, because a
    /// captured graph baked its address. Carved in `d_hot_arena` (`L2-B2a`) when available.
    d_args: RefCell<crate::graph_cache::DevBuf<u64>>,
    /// Monotone barrier counters. Never reset — see the invariant above.
    barriers: BarrierBufs,
    /// Pointer tables the stage builders reference by address, owned here so
    /// they cannot be freed while a replay still reads them.
    tables: RefCell<Vec<CudaSlice<u64>>>,
    /// The mirror exactly as [`FusedArgs::build`] left it, in debug builds:
    /// [`FusedArgs::stamp_token`] diffs every word outside
    /// [`is_per_token_slot`] against it, so a stamper that drifts into another
    /// stage's window fails at the first token instead of at the hash gate.
    /// Filled by [`FusedArgs::freeze_static`], read by
    /// [`FusedArgs::check_static_untouched`], and left empty by an optimised
    /// build, which pays the 24 bytes of the `Vec` and nothing else.
    static_snapshot: RefCell<Vec<u64>>,
    /// D6 — the mirror exactly as the last successful [`FusedArgs::upload`] left
    /// the DEVICE blob. Short enough to mean "unknown" (empty at boot, and again
    /// after a push that failed part way), in which case the next push publishes
    /// everything. This is what makes a partial push sound: the ranges it skips
    /// are the ranges this copy proves the device already holds, whatever wrote
    /// them and through which door.
    pushed: RefCell<Vec<u64>>,
    /// D6 + Wave-9 — completion marker for ALL fused-blob H2D pushes (full-blob,
    /// changed window spans, and `disarm_batch_meta_words`). Every push uses raw
    /// `memcpy_htod_async` from the pinned mirror instead of `stream.memcpy_htod`
    /// on `PinnedHostSlice`, so cudarc never records an internal `PinnedHostSlice`
    /// event that would cause unbounded `cuEventSynchronize` inside `as_mut_slice()`
    /// or `Drop`. Every mirror writer waits on this event via bounded
    /// [`FusedArgs::wait_segment_pushes`]. Created on the first push.
    push_inflight: RefCell<Option<CudaEvent>>,
    /// CUDA context that owns `d_args`/`pre_ctr`, retained so
    /// [`FusedArgs::wait_segment_pushes`] can launch the side-stream prefill
    /// odometer/breadcrumb diagnostic on a wedged-GPU timeout without taking a stream.
    ctx: Arc<CudaContext>,
    /// DCTX22 — the H4 dump's pinned read-back staging. `None` until the first
    /// `AKS_FUSED_ENGAGE` upload allocates it, so a rate leg that never arms
    /// the instrument pays no `malloc_host` and no pinned-pool pressure.
    engage_stage: RefCell<Option<EngageStaging>>,
    blob_ptr: u64,
    done_ptr: u64,
    grp_ptr: u64,
    epoch_ptr: u64,
    /// A9: the prefill line's own counter bank. Kept alive by this handle — the
    /// three pointers below are raw addresses into it, and a dropped slice would
    /// leave `fused_prefill` arriving on freed memory.
    pre_ctr: CudaSlice<u64>,
    /// A9: base of that bank. `prefill_grp_ptr()` = base + `PRE_DONE_WORDS` and
    /// `prefill_epoch_ptr()` = base + `PRE_DONE_WORDS` + `PRE_GRP_WORDS`, all
    /// three from one word, so none of them can drift into the trunk's
    /// allocation, where word 32 is the H2 participation visit slot.
    pre_ctr_ptr: u64,
    /// DCTX8: the ctx commit's own counter triple, kept alive by this handle for
    /// the same reason `pre_ctr` is — the `ctx_*_ptr()` accessors are raw
    /// addresses into it, and a dropped slice would leave `fused_draft_ctx`
    /// arriving on freed memory.
    _ctx_ctr: CudaSlice<u64>,
    ctx_ctr_ptr: u64,
    /// `p2_10` / `VERIFY_BANK = 5`: the multi-row verify launch's own
    /// contiguous, never-reset counter triple (`VERIFY_CTR_BANK_WORDS`), kept
    /// alive so `verify_{done,grp,epoch}_ptr()` remain valid for `fused_verify`.
    /// Carved in `d_hot_arena` (`L2-B2a`) when available.
    verify_ctr: crate::graph_cache::DevBuf<u64>,
    verify_ctr_ptr: u64,
    /// P4: the mixed launch's own counter triple (`MIXED_BANK = 3`).
    _mix_ctr: CudaSlice<u64>,
    mix_ctr_ptr: u64,
    /// Team 1 Wide-`W` (`WIDE_W_ABI_CONTRACT.md` §3.2): dedicated never-reset
    /// sub-stage barrier pair (`PRE_SUB_CTR_WORDS = 3_024` words).
    _pre_sub_ctr: CudaSlice<u64>,
    pre_sub_ctr_ptr: u64,
    /// Team 2 (`MULTISESS_BATCH_ABI_CONTRACT.md` §2.1): dedicated never-reset
    /// counter triple for `fused_batch_decode` (`BATCH_BANK = 6`, `18_928` words).
    /// Carved in `d_hot_arena` (`L2-B2a`) when available.
    _batch_ctr: crate::graph_cache::DevBuf<u64>,
    batch_ctr_ptr: u64,
    /// Stage-7D (`SPEC_ROUND_BANK = 7`): dedicated never-reset counter triple for
    /// single-launch `fused_spec_round` (`21_952` words = `175_616 B`).
    /// Carved in `d_hot_arena` (`L2-B2a`) when available.
    spec_round_ctr: crate::graph_cache::DevBuf<u64>,
    spec_round_ctr_ptr: u64,
    /// N09: the host-mapped odometer carrier's address, which is ALSO the value
    /// `launch_compose` hands to launch slot 3 (`aux`) so the device can publish
    /// through it. Zero only if the carrier was never allocated, which the
    /// device reads as "no publish requested". Process-wide and immutable,
    /// because a captured graph bakes it — see `ODO_CARRIER`.
    odo_ptr: u64,
    prefill_odo_ptr: u64,
    ring_ctl: DeviceRingCtl,
    n_layers: u32,
    n_bound: u32,
    /// Wave-6 startup-once memoization of the K18 drafter-window liveness scan in `upload()`.
    k18_draft_liveness_verified: std::cell::Cell<bool>,
    /// Wave-6 startup-once memoization of body-free drafter windows scanned in `stamp_token()`.
    draft_body_free_cache: std::cell::Cell<Option<(u32, usize)>>,
}

impl Drop for FusedArgs {
    /// D6 — never free the pinned mirror under an in-flight span copy. A
    /// whole-blob push is covered by [`PinnedHostSlice`]'s own `Drop`, which
    /// synchronizes the event cudarc records there; a span push records
    /// [`FusedArgs::push_inflight`] instead, so teardown waits on it here.
    /// Teardown only, and a refusal to wait is not something a dropping blob
    /// can do anything about.
    fn drop(&mut self) {
        let _ = self.wait_segment_pushes();
    }
}

impl FusedArgs {
    /// Allocate the blob, its pinned mirror and the counters, and zero them.
    /// Call ONCE per stream, at load — never per request. This is the only
    /// place the barrier counters are written, and the never-reset invariant
    /// above is what makes replay of a captured decode graph correct.
    ///
    /// `n_layers` is the checkpoint's layer count (48; native_engine.rs:24
    /// `const LAYERS`); `n_bound` follows from it by [`n_bound_decode`], so 48
    /// layers gives the frozen 973 and any other count gives the same formula
    /// the kernel body walks.
    pub(crate) fn new(stream: &Arc<CudaStream>, n_layers: u32) -> Result<Self> {
        Self::new_in_hot_arena(stream, n_layers, None)
    }

    /// `L2-B2a`: construct `FusedArgs` while carving the hot decode/verify/batch blob
    /// and never-reset counter banks (`d_args`, `done`, `grp`, `epoch`, `verify_ctr`,
    /// `batch_ctr`, ~364 KiB total) inside `d_hot_arena` when headroom allows, keeping
    /// them inside the Blackwell L2 persistence window with zero extra VRAM.
    pub(crate) fn new_in_hot_arena(
        stream: &Arc<CudaStream>,
        n_layers: u32,
        hot: Option<&mut crate::graph_cache::HotArena>,
    ) -> Result<Self> {
        ensure!(n_layers > 0, "fused args need a positive layer count");
        let n_bound = n_bound_decode(n_layers);
        const HOT_ARENA_FUSED_ARGS_BYTES: usize = (BLOB_WORDS
            + DONE_ALLOC_WORDS
            + GRP_WORDS
            + EPOCH_WORDS
            + VERIFY_CTR_BANK_WORDS
            + BATCH_CTR_BANK_WORDS
            + SPEC_ROUND_CTR_BANK_WORDS)
            * 8
            + 7 * 256;
        let mut hot = match hot {
            Some(a) if a.used_bytes() + HOT_ARENA_FUSED_ARGS_BYTES <= a.capacity_bytes() => Some(a),
            _ => None,
        };
        // The blob and the three counters, through `DevBuf::alloc_or_carve` into
        // `d_hot_arena` (which is zeroed once at boot and never re-written by host).
        let d_args = crate::graph_cache::DevBuf::<u64>::alloc_or_carve(
            stream,
            hot.as_deref_mut(),
            BLOB_WORDS,
        )
        .context("alloc fused args blob (48 KiB)")?;
        // H1/H5: ONE allocation for two `done` banks + the whole participation
        // bank, so `done_ptr()` — the value baked into `A_DONE` and the `done`
        // launch argument — reaches every counter the device stamps without a
        // new launch parameter. 1280 u64 = 10 KiB, allocated once per stream at
        // load and never re-written by the host (the never-reset invariant).
        let done = crate::graph_cache::DevBuf::<u64>::alloc_or_carve(
            stream,
            hot.as_deref_mut(),
            DONE_ALLOC_WORDS,
        )
        .context("alloc fused barrier done counter + participation bank")?;
        let grp = crate::graph_cache::DevBuf::<u64>::alloc_or_carve(
            stream,
            hot.as_deref_mut(),
            GRP_WORDS,
        )
        .context("alloc fused barrier group counters")?;
        let epoch = crate::graph_cache::DevBuf::<u64>::alloc_or_carve(
            stream,
            hot.as_deref_mut(),
            EPOCH_WORDS,
        )
        .context("alloc fused barrier epoch counter")?;
        // A9: the prefill line's own triple, one contiguous never-reset bank. It
        // is NOT the trunk's bank at an offset — `stage_sync` scales BOTH `done`
        // and `grp` by the stage index, so at `PREFILL_BANK = 2` the group
        // addressing alone reaches word 6,767 and would run 4,752 words past a
        // 3,008-word `grp`. 54,656 B once per stream, never re-written.
        let pre_ctr = crate::graph_cache::alloc_zeros::<u64>(stream, PRE_BANK_ALLOC_WORDS)
            .context("alloc prefill barrier counters + BC2 breadcrumb tail (A9: done + grp + epoch on PREFILL_BANK, + 376x8 u32 tail)")?;
        // DCTX8: the ctx commit's triple, one contiguous never-reset bank for the
        // same reason as the prefill bank above — a stage index whose line the
        // trunk's allocation already owns. Same shape as the draft bank
        // (30,464 B), allocated once per stream and never re-written by the host.
        let ctx_ctr = crate::graph_cache::alloc_zeros::<u64>(stream, CTX_CTR_BANK_WORDS)
            .context("alloc ctx-commit barrier counters (DCTX8: done + grp + epoch, private triple)")?;
        let verify_ctr = crate::graph_cache::DevBuf::<u64>::alloc_or_carve(
            stream,
            hot.as_deref_mut(),
            VERIFY_CTR_BANK_WORDS,
        )
        .context("alloc verify barrier counters (VERIFY_BANK = 5: done + grp + epoch, private triple)")?;
        let mix_ctr = crate::graph_cache::alloc_zeros::<u64>(stream, MIX_CTR_BANK_WORDS)
            .context("alloc mixed-step barrier counters (MIXED_BANK = 3: done + grp + epoch)")?;
        let pre_sub_ctr = crate::graph_cache::alloc_zeros::<u64>(stream, PRE_SUB_CTR_WORDS)
            .context("alloc wide-W prefill sub-stage barrier counters (PRE_SUB_BAR: done + grp)")?;
        let batch_ctr = crate::graph_cache::DevBuf::<u64>::alloc_or_carve(
            stream,
            hot.as_deref_mut(),
            BATCH_CTR_BANK_WORDS,
        )
        .context("alloc batch-decode barrier counters (BATCH_BANK = 6: done + grp + epoch)")?;
        let spec_round_ctr = crate::graph_cache::DevBuf::<u64>::alloc_or_carve(
            stream,
            hot,
            SPEC_ROUND_CTR_BANK_WORDS,
        )
        .context("alloc spec-round barrier counters (SPEC_ROUND_BANK = 7: done + grp + epoch)")?;
        // Page-locked mirror: the same `alloc_pinned` the engine uses for every
        // per-token H2D (native_engine.rs:2375, dflash2_forward.rs:1711).
        // `alloc_pinned` hands back uninitialised memory, so zero it before a
        // builder sees it — a slot no builder owns must reach the device as 0,
        // not as garbage a stage would dereference as a pointer. (0 is also
        // what makes the sampler stage take its `dt[72]/[73]` fallback rather
        // than sample from garbage, fused_st_sample.rs:56-60.)
        let stage = unsafe { stream.context().alloc_pinned::<u64>(BLOB_WORDS) }
            .context("alloc pinned fused args mirror")?;
        // The four addresses are read once and cached: `CudaSlice::device_ptr`
        // records a read event per call (cudarc core.rs:1237-1248), which has
        // no business being in a per-token path.
        let blob_ptr = d_args.device_ptr(stream).0;
        let done_ptr = done.device_ptr(stream).0;
        let grp_ptr = grp.device_ptr(stream).0;
        let epoch_ptr = epoch.device_ptr(stream).0;
        let pre_ctr_ptr = pre_ctr.device_ptr(stream).0;
        let ctx_ctr_ptr = ctx_ctr.device_ptr(stream).0;
        let verify_ctr_ptr = verify_ctr.device_ptr(stream).0;
        let mix_ctr_ptr = mix_ctr.device_ptr(stream).0;
        let pre_sub_ctr_ptr = pre_sub_ctr.device_ptr(stream).0;
        let batch_ctr_ptr = batch_ctr.device_ptr(stream).0;
        let spec_round_ctr_ptr = spec_round_ctr.device_ptr(stream).0;
        // N09: the odometer carrier. Allocated once for the process and zeroed
        // before any launch is handed its address, so the words a reader sees
        // are either a device publish or the zeros that mean "never published"
        // — never uninitialised memory (C4).
        let odo_ptr = odo_carrier_init(stream)?;
        let prefill_odo_ptr = odo_prefill_carrier_init(stream)?;
        let ring_ctl = DeviceRingCtl::alloc(stream)?;
        let me = Self {
            stage: RefCell::new(stage),
            d_args: RefCell::new(d_args),
            barriers: BarrierBufs { done, _grp: grp, epoch },
            pre_ctr,
            tables: RefCell::new(Vec::new()),
            _ctx_ctr: ctx_ctr,
            verify_ctr,
            _mix_ctr: mix_ctr,
            _pre_sub_ctr: pre_sub_ctr,
            _batch_ctr: batch_ctr,
            spec_round_ctr,
            static_snapshot: RefCell::new(Vec::new()),
            pushed: RefCell::new(Vec::new()),
            push_inflight: RefCell::new(None),
            ctx: stream.context().clone(),
            engage_stage: RefCell::new(None),
            blob_ptr,
            done_ptr,
            grp_ptr,
            epoch_ptr,
            pre_ctr_ptr,
            odo_ptr,
            prefill_odo_ptr,
            ring_ctl,
            ctx_ctr_ptr,
            verify_ctr_ptr,
            mix_ctr_ptr,
            pre_sub_ctr_ptr,
            batch_ctr_ptr,
            spec_round_ctr_ptr,
            n_layers,
            n_bound,
            k18_draft_liveness_verified: std::cell::Cell::new(false),
            draft_body_free_cache: std::cell::Cell::new(None),
        };
        me.zero_mirror()?;
        Ok(me)
    }

    /// Pinned mirror <- zeros, before the first [`FusedArgs::build`].
    fn zero_mirror(&self) -> Result<()> {
        self.wait_segment_pushes()?;
        let mut host = self.stage.borrow_mut();
        let blob = host
            .as_mut_slice()
            .context("map pinned fused args mirror")?;
        blob.fill(0u64);
        Ok(())
    }

    /// Hand the pinned mirror to a caller-side writer, for the words no fill
    /// module or builder in this crate can reach: the drafter's SID-95 window,
    /// whose out slab and counter bank are allocated by `native_engine`'s
    /// `install_fused_draft_side`, not by any operand snapshot.
    ///
    /// Ordering is the caller's burden and is the same one `build` enforces for
    /// itself: this must run BEFORE [`FusedArgs::upload`] (the copy reads the
    /// mirror) and BEFORE graph capture bakes the blob address. A caller that
    /// writes static words after `build` must follow with
    /// [`FusedArgs::refreeze_static`], or the debug-only `stamp_token` check
    /// would report its own legitimate bind as slot drift.
    ///
    /// # Safety
    /// Same precondition as `build`: the raw addresses written here are only
    /// meaningful while their owner is alive, and the mirror must not be handed
    /// out while a captured replay is reading the blob it feeds.
    pub(crate) unsafe fn with_blob_mut<R>(
        &self,
        f: impl FnOnce(&mut [u64]) -> Result<R>,
    ) -> Result<R> {
        self.wait_segment_pushes()?;
        let mut host = self.stage.borrow_mut();
        let blob = host
            .as_mut_slice()
            .context("map pinned fused args mirror")?;
        f(blob)
    }

    /// Re-freeze the debug snapshot after a legitimate post-`build` static
    /// write. No-op in release, where `freeze_static` records nothing.
    pub(crate) fn refreeze_static(&self) -> Result<()> {
        self.draft_body_free_cache.set(None);
        self.freeze_static()
    }

    /// Explicitly disarm `BatchDecode` metadata words `B_ROW_META_PTR (5952)` and
    /// `B_NUM_ROWS (5953)` in BOTH the pinned host mirror and device `d_args` (`16 B` async H2D),
    /// eliminating stale `B_NUM_ROWS` poisoning when transitioning to solo `verify`, `spec_round`,
    /// `decode`, or `prefill`.
    pub(crate) unsafe fn disarm_batch_meta_words(&self, stream: &Arc<CudaStream>) -> Result<()> {
        unsafe {
            self.with_blob_mut(|blob| {
                if blob.len() == BLOB_WORDS {
                    blob[B_ROW_META_PTR] = 0;
                    blob[B_NUM_ROWS] = 0;
                }
                Ok(())
            })?;
        }
        self.refreeze_static()?;
        let src = self.stage.borrow();
        let mirror = src
            .as_slice()
            .context("map pinned fused args mirror for batch disarm")?;
        let mut dst = self.d_args.borrow_mut();
        let mut view = dst.slice_mut(B_ROW_META_PTR..B_NUM_ROWS + 1);
        {
            let (dst_ptr, _g) = view.device_ptr_mut(stream);
            unsafe {
                cudarc::driver::result::memcpy_htod_async(
                    dst_ptr,
                    &mirror[B_ROW_META_PTR..=B_NUM_ROWS],
                    stream.cu_stream(),
                )
            }
            .context("H2D disarm B_ROW_META_PTR (5952) and B_NUM_ROWS (5953)")?;
        }
        self.record_span_event(stream)?;
        let mut shadow = self.pushed.borrow_mut();
        if shadow.len() == BLOB_WORDS {
            shadow[B_ROW_META_PTR] = 0;
            shadow[B_NUM_ROWS] = 0;
        }
        Ok(())
    }

    /// Fill the whole blob: the three stage-group builders, then the router's
    /// counter slots. Host-side only — [`FusedArgs::upload`] pushes it. Call
    /// once at load, after `install_ffn_operands(..)` and the attention
    /// half's `set_fused_attn_sources(..)` have handed the builders their
    /// device addresses.
    ///
    /// The engine handle the attention/FFN halves are method of is not an
    /// argument any more (CONTRACT.md freezes this signature as
    /// `build(&self, model)`, "// no `eng`"): both halves are `impl
    /// NativeEngine` methods that ignore `self` and read their installed
    /// snapshots, so [`builder_receiver`] supplies the namespace locally.
    /// `model` stays an argument because it is a real receiver — the head half
    /// is an `impl NativeModel` method and `FusedArgs` lives inside
    /// `NativeModel`, so it must not borrow it (see the module header).
    ///
    /// # Safety
    /// The builders write raw device addresses into the mirror, and those
    /// addresses are only meaningful while `model` (which owns every one of
    /// them) is alive and untouched by a concurrent replay — the same
    /// precondition `build_fused_args_ffn` states in its own `# Safety` block.
    /// Which siblings are `unsafe fn` is not
    /// uniform (attn and FFN are, head is not), so the blocks below are paired
    /// with `allow(unused_unsafe)`: a safe sibling costs a suppressed lint, not
    /// a build error.
    pub(crate) unsafe fn build(&self, model: &NativeModel) -> Result<()> {
        self.k18_draft_liveness_verified.set(false);
        self.draft_body_free_cache.set(None);
        self.wait_segment_pushes()?;
        let mut host = self.stage.borrow_mut();
        let blob_slice = host
            .as_mut_slice()
            .context("map pinned fused args mirror for build")?;
        if blob_slice.len() != BLOB_WORDS {
            bail!(
                "fused args mirror is {} words, expected the frozen {BLOB_WORDS} \
                 (D_MAX*ARG_STRIDE = 48 KiB)",
                blob_slice.len()
            );
        }
        // Every fill module takes the whole frozen blob as a fixed-size array
        // (`&mut [u64; 6144]`), which is the type-level form of the "no short
        // mirror" rule [`assert_slot_discipline`] checks at runtime.
        let blob: &mut [u64; BLOB_WORDS] = blob_slice.try_into().map_err(|_| {
            anyhow::anyhow!("fused args mirror is not the frozen {BLOB_WORDS} words")
        })?;
        // (1) CLEAR. All 96 windows first, so a window no producer claims —
        // the `[S_MAX, D_BASE)` headroom, or a drafter window before slice 13
        // installs its sources — reaches the device as 0 and not as the
        // uninitialised memory `alloc_pinned` handed back.
        blob.fill(0u64);
        // (2) BASE REGIONS through the six pure fill modules, each writing only
        // the windows [`WINDOW_OWNERS`] declares for it, in declaration order
        // (the fills are deterministic and idempotent, so the order between
        // them carries no information — this order is the documented one).
        let filled = fill_base_regions(blob, self)?;
        // (3) TABLES. The three wave-1 builders park the operand-table words
        // (22 attention, 10 FFN) and the windows no fill module has taken over
        // yet; where a builder still writes a window a fill module owns, the
        // two write the same values and
        // [`WAVE1_TRANSITIONAL_DUPES`] records the overlap until slices 9/10/11
        // delegate it away. attn, FFN, head: FFN zeroes 27..29, which the head
        // half then fills, so this order matters.
        let eng = builder_receiver();
        unsafe { eng.build_fused_args_attn(&mut blob[..]) }
            .context("build fused args: attention half (stages 5..15)")?;
        unsafe { eng.build_fused_args_ffn(&mut blob[..]) }
            .context("build fused args: MoE/FFN half")?;
        model
            .build_fused_args_head_static(&mut blob[..])
            .context("build fused args: head tail, static part")?;
        // (4) DRAFTER. `fill_fused_args_draft` from the sources slice 13
        // installs, then `bind_draft_weights` for slice 12's weight bank. Both
        // touch only `[BASE_REGION_WORDS, BLOB_WORDS)`.
        let drafted = fill_drafter_regions(&mut blob[..])?;
        // (5) COUNTERS — see the header: written last on purpose, so nothing a
        // builder or the MoE fill parked in SID 16's block can disagree with
        // this file's own counters, and `A_NBOUND` is `n_bound_decode(n_layers)`,
        // the same 973 the FFN half baked at `fused_args_ffn.rs:1193`.
        blob[A_DONE] = self.done_ptr;
        blob[A_GRP] = self.grp_ptr;
        blob[A_EPOCH] = self.epoch_ptr;
        blob[A_NBOUND] = self.n_bound as u64;
        // Debug builds re-check those four writes and the whole `SID*64` tiling,
        // plus the one-producer-per-window declaration and the dupe list.
        assert_slot_discipline(&blob[..]);
        // The map this file documents must be the map the mirror actually has.
        self.check_frozen_map(&blob[..])?;
        // K11: the same check as a WHOLE-PROGRAM ledger rather than a table
        // allow-list — every pointer operand the executed base program
        // dereferences, before the single upload that publishes it.
        self.check_base_operand_ledger(&blob[..], model.cm.head_fp8)?;
        self.report_producers(&filled, &drafted);
        // Nothing static changes after this point; remember the mirror so
        // `stamp_token` can prove it. Step (6) is the caller's single
        // [`FusedArgs::upload`] — `build` itself never touches the device.
        drop(host);
        self.freeze_static()
    }

    /// Which producers ran. Not a gate, a log line: an unwired fill module is a
    /// seam another slice still owes, and this is where the load-time output
    /// says so instead of leaving the reader to diff against the header.
    fn report_producers(&self, filled: &[&'static str], drafted: &[&'static str]) {
        // A drafter window's label is spelled WITH ITS ID, so the producer that
        // ran is matched by namespace, not by equality: `fill_drafter_regions`
        // reports [`P_DRAFT`], `owner_of` answers
        // `"fused_args_draft::fill_fused_args_draft[id 70]"`.
        let draft_ran = drafted.contains(&P_DRAFT);
        for sid in 0..D_MAX {
            let owner = owner_of(sid);
            let drafter_mirror = owner.starts_with(P_DRAFT);
            let ran = filled.contains(&owner)
                || drafted.contains(&owner)
                || (drafter_mirror && draft_ran);
            // WE-F1's blind spot: `P_HC` and `P_MOE` are owners that
            // `fill_base_regions` CAN push, and the old allow-list left them
            // out, so a window of SIDs 1/2/3/4/16/17/18/26/32/35/36 could go
            // unproduced without one printed line. `P_ATTN` (13,14),
            // `P_HEAD` (0/19/27..30 — `S_EMBED` and the gated `S_HEAD` are its
            // rows since WAVE14, and head is a builder, not a fill module, so it
            // always runs) and `P_CLEARED` (the headroom) stay out on purpose:
            // no fill module answers to those labels, so warning here
            // would be noise — the ledger above is what covers their windows.
            if (drafter_mirror
                || matches!(owner, P_GDN | P_QSA | P_PLE | P_TAIL | P_HC | P_MOE))
                && !ran
            {
                eprintln!(
                    "fused_args::build: SID {sid}'s owner {owner} has no operands installed \
                     yet (install_fused_base_operands / install_draft_sources); the window is \
                     left to the wave-1 builder that still writes it, or cleared"
                );
            }
        }
    }

    /// The pointer-table map, checked against the filled mirror: every table
    /// word sits inside exactly one stage window, no two name the same slot,
    /// all of them are below the drafter region, and all of them hold a non-null
    /// device address now that the three builders have run. Then the four words
    /// this file owns are checked to name *this* handle's counters, which is the
    /// condition for the router's internal barriers and the launch arguments
    /// being the same barrier.
    ///
    /// 22 attention words (`fused_args_attn::fused_attn_table_slot`, SIDs
    /// 5/9/11/12/15) + 10 FFN words ([`FFN_TABLE_MAP`], SIDs 1/2/3/4/17) + 4
    /// router words ([`A_DONE`]..[`A_NBOUND`], SID 16) = 36 words, 32 distinct
    /// operands. `tests::the_pointer_table_map` prints the same map as a table
    /// in the pure-Rust build.
    fn check_frozen_map(&self, blob: &[u64]) -> Result<()> {
        let mut seen: Vec<usize> = Vec::new();
        let mut check = |slot: usize, sid: usize, what: &str| -> Result<()> {
            ensure!(
                in_window(slot, sid),
                "table word {what} is at slot {slot}, outside SID {sid}'s window [{}, {})",
                win_lo(sid),
                win_hi(sid)
            );
            ensure!(
                sid < S_MAX,
                "table word {what} names SID {sid}, past the base program's S_MAX"
            );
            ensure!(
                region_of(slot) == "base",
                "table word {what} at slot {slot} is in the {} region: the drafter windows \
                 [{BASE_REGION_WORDS}, {BLOB_WORDS}) belong to wave D",
                region_of(slot)
            );
            ensure!(
                blob[slot] != 0,
                "table word {what} at slot {slot} (SID {sid}) is null: the operand table was \
                 never uploaded, so that stage dereferences 0"
            );
            ensure!(
                !seen.contains(&slot),
                "two table words name slot {slot} ({what}): one stage window cannot hold two \
                 different operands"
            );
            seen.push(slot);
            Ok(())
        };
        for i in 0..crate::fused_args_attn::ATTN_TABLE_COUNT {
            let slot = crate::fused_args_attn::fused_attn_table_slot(i);
            check(
                slot,
                attn_table_sid(i),
                crate::fused_args_attn::fused_attn_table_name(i),
            )?;
        }
        for t in FFN_TABLE_MAP.iter() {
            check(t.slot, t.sid, t.what)?;
        }
        check(A_DONE, S_MOE_ROUTER, "A_DONE: the `done` counter base")?;
        check(A_GRP, S_MOE_ROUTER, "A_GRP: the `grp` counter base")?;
        check(
            A_EPOCH,
            S_MOE_ROUTER,
            "A_EPOCH: the launch-index (epoch) base",
        )?;
        check(
            A_NBOUND,
            S_MOE_ROUTER,
            "A_NBOUND: n_bound, the same value as the launch argument",
        )?;
        // The four values, not just their slots: a router that spins on a
        // different `done` than the one `stage_sync` bumps never wakes up.
        for (slot, want, name) in [
            (A_DONE, self.done_ptr, "done"),
            (A_GRP, self.grp_ptr, "grp"),
            (A_EPOCH, self.epoch_ptr, "epoch"),
            (A_NBOUND, self.n_bound as u64, "n_bound"),
        ] {
            ensure!(
                blob[slot] == want,
                "SID {S_MOE_ROUTER}'s {name} word at slot {slot} holds {}, this handle's is \
                 {want} — two copies of the same counter",
                blob[slot]
            );
        }
        if self.n_bound == N_BOUND_DECODE_48 {
            ensure!(
                blob[A_NBOUND] == crate::fused_args_ffn::FUSED_N_BOUND,
                "this is the 48-layer program, but the frozen A_NBOUND ({}) is not the FFN \
                 half's baked boundary count ({})",
                blob[A_NBOUND],
                crate::fused_args_ffn::FUSED_N_BOUND
            );
        }
        // A smaller checkpoint is not a bug: the FFN half bakes 973 for its own
        // 48-layer constant, this file writes the slot last with
        // `n_bound_decode(n_layers)`, and the launch argument is that same
        // value, so slot and argument still agree.
        Ok(())
    }

    /// [`BASE_REQUIRED_POINTER_SLOTS`] against the mirror: the whole-program
    /// execution proof in host terms, one line at boot, and a refusal when a
    /// port would read a null operand. Runs AFTER [`Self::check_frozen_map`]
    /// (the 36 table words are its own subset) and BEFORE
    /// [`Self::report_producers`] can be mistaken for a gate — that function
    /// logs, this one decides.
    fn check_base_operand_ledger(&self, blob: &[u64], head_fp8: bool) -> Result<()> {
        ensure!(
            head_fp8,
            "B35 AKS_FUSED=1 refuses BOOT: native MXFP8 lm_head (head_fp8=true) is required (BF16 head fallback retired)"
        );
        let mut nulls: Vec<String> = Vec::new();
        let mut checked = 0usize;
        for (sid, slots) in BASE_REQUIRED_POINTER_SLOTS {
            for off in *slots {
                if base_slot_is_exempt(*sid, *off) {
                    continue;
                }
                let slot = sid * ARG_STRIDE + off;
                checked += 1;
                if blob[slot] == 0 {
                    nulls.push(format!("SID {sid} word {slot} (owner {})", owner_of(*sid)));
                }
            }
        }
        for (sid, slots) in BASE_REQUIRED_SCALAR_SLOTS {
            for off in *slots {
                let slot = sid * ARG_STRIDE + off;
                checked += 1;
                if blob[slot] == 0 {
                    nulls.push(format!(
                        "SID {sid} word {slot} shape scalar (owner {})",
                        owner_of(*sid)
                    ));
                }
            }
        }
        eprintln!(
            "[fused] BASE-OPERAND LEDGER: {checked} required operands over {} windows checked against the mirror, {} null; {} exempt slot(s) declared; gate=B35 refuse-at-boot (AKS_FUSED_ARGS_GATE=warn route deleted at 2891)",
            BASE_REQUIRED_POINTER_SLOTS.len(),
            nulls.len(),
            BASE_POINTER_EXEMPTIONS.len(),
        );
        for n in &nulls {
            eprintln!("[fused] BASE-OPERAND LEDGER: NULL {n}");
        }
        ensure!(
            nulls.is_empty(),
            "B35 AKS_FUSED=1 refuses BOOT arm at crates/engine/src/fused_args.rs:2891: K11 \
             base-operand ledger found null operands {nulls:?} — the port that reads them either \
             takes its own refuse branch (the stage contributes NOTHING and the boundary is still \
             paid) or dereferences 0. The AKS_FUSED_ARGS_GATE=warn bisect route is DELETED here; \
             what is missing is the BASE-region operand install behind every null slot named \
             above — a required pointer or shape scalar window of [0,4096) was never published."
        );
        Ok(())
    }

    /// Copy the mirror into [`FusedArgs::static_snapshot`] — the "static part
    /// is finished" marker. No-op in an optimised build.
    fn freeze_static(&self) -> Result<()> {
        if !cfg!(debug_assertions) {
            return Ok(());
        }
        let host = self.stage.borrow();
        let blob = host
            .as_slice()
            .context("map pinned fused args mirror for the static snapshot")?;
        *self.static_snapshot.borrow_mut() = blob.to_vec();
        Ok(())
    }

    /// Every word outside the per-token window must still hold the value
    /// `build` froze. Called on the per-token path in debug builds.
    ///
    /// The message names the drift rather than panicking, because the failure
    /// this catches is a builder or stamper bug in another module: the honest
    /// report is "SID N's slot M moved", and it is a hard error, since a moved
    /// static slot under a captured graph means the graph reads operands it was
    /// never captured with.
    fn check_static_untouched(&self, blob: &[u64]) -> Result<()> {
        if !cfg!(debug_assertions) {
            return Ok(());
        }
        let snap = self.static_snapshot.borrow();
        if snap.len() != blob.len() {
            bail!(
                "fused args has no static snapshot ({} mirrored words vs {} in the \
                 mirror) — `build` must run before `stamp_token`",
                snap.len(),
                blob.len()
            );
        }
        for (i, (now, was)) in blob.iter().zip(snap.iter()).enumerate() {
            if now != was
                && !is_per_token_slot(i)
                && !is_per_session_base_slot(i)
                && !is_per_step_grammar_slot(i)
                && !is_per_step_sampler_filter_slot(i)
                && !crate::fused_args_draft::is_per_session_draft_slot(i)
            {
                bail!(
                    "stamp_token moved a static slot: [{}] (SID {}, {} region, offset {}) \
                     went from {:#018x} to {:#018x}; the only words that may change per token \
                     are slots {}..={} (S_SAMPLE's five sampler words) and the drafter's \
                     per-round set (each wired window's slots {}..={} plus its KERNEL_STAMPS \
                     offsets, fused_args_draft::is_draft_stamp_word)",
                    i,
                    sid_of(i),
                    region_of(i),
                    i - win_lo(sid_of(i)),
                    was,
                    now,
                    PER_TOKEN_LO,
                    PER_TOKEN_HI - 1,
                    crate::fused_args_draft::S_BLOCK_LEN,
                    crate::fused_args_draft::S_MARKER,
                );
            }
        }
        Ok(())
    }

    /// Rewrite the per-token words of the mirror: the head tail's five sampler
    /// words (slots 1287..1291, read from `mega_step`/`mega_last`/`mega_seed`/
    /// `mega_temp` by `stamp_fused_args_head_token`) and, when this blob carries
    /// a drafter, every per-round word of the 28 drafter windows
    /// (`stamp_draft_token`, driven by `model.fused_draft_round_token()`).
    /// Host-side only: both halves reach the device in the
    /// [`FusedArgs::upload`] that follows, one copy per token.
    ///
    /// This is the only per-token writer into the mirror, and the graph-replay
    /// invariant says nothing else may move after [`FusedArgs::build`] — a
    /// captured launch baked the whole blob's contents, so a static word that
    /// drifts is a launch that silently reads operands it was not captured
    /// with. Debug builds enforce that here, over every word outside
    /// [`is_per_token_slot`], against the snapshot `build` froze.
    ///
    /// The draft stamp is the SECOND stamper in this one method, never a second
    /// call site: `upload` copies the whole blob once, and the captured
    /// `cudaMemcpyAsync` node is the only thing that can hand a replay new
    /// per-round scalars without re-instantiating the graph. A caller that
    /// stamped the drafter somewhere else and uploaded again would add a second
    /// copy node for the same 48 KiB, and one that stamped it after `upload`
    /// would write words the launch never sees.
    ///
    /// Skipping is not an error: a blob built without the drafter half has no
    /// round to describe, so `fused_draft_round_token()` returns `None` and the
    /// base stamp runs alone (`draft_installed()` is the same predicate
    /// `build`'s step (4) used to decide whether to fill these windows at all).
    ///
    /// Stamping cannot race the previous token's still-in-flight copy: taking
    /// the mirror mutably waits on the pinned buffer's completion event, which
    /// `memcpy_htod` recorded (cudarc core.rs:1544-1573 for `as_mut_slice`,
    /// :1574-1600 for the record side). In practice that event has already
    /// fired — the token being stamped came out of the launch that consumed the
    /// previous upload, so the wait is a no-op and costs one driver call.
    ///
    /// # Safety
    /// Forwards to the two stampers, which are safe, but keeps this file's
    /// staging discipline in one place: the mirror must not be handed out while
    /// a captured replay is reading the blob it feeds.
    pub(crate) unsafe fn stamp_token(&self, model: &NativeModel) -> Result<()> {
        self.wait_segment_pushes()?;
        let mut host = self.stage.borrow_mut();
        let blob = host
            .as_mut_slice()
            .context("map pinned fused args mirror for stamp")?;
        model
            .stamp_fused_args_head_token(blob)
            .context("stamp fused args: head per-token slots")?;
        // Multi-session GDN/PLE rebinding: bind [384, 448, 579, 1601] to
        // `model.sess[model.mega_si]`. Same-session consecutive tokens write the
        // identical values so `changed_region_spans` emits zero extra H2D windows.
        let si = model.mega_si;
        let sess = model.sess.get(si).with_context(|| {
            format!(
                "stamp_token refuses out-of-range session {si} (pool={})",
                model.sess.len()
            )
        })?;
        let sess_gdn = sess.gdn.device_ptr(&model.stream).0;
        let sess_hist = sess.hist.device_ptr(&model.stream).0;
        let sess_ple = sess.ple.device_ptr(&model.stream).0;
        ensure!(
            sess_gdn != 0 && sess_hist != 0 && sess_ple != 0,
            "stamp_token refuses session {si}: zero session ring pointer \
             (gdn={sess_gdn:#x}, hist={sess_hist:#x}, ple={sess_ple:#x})"
        );
        blob[384] = sess_hist; // S_GDN_CONV + 0
        blob[448] = sess_hist; // S_GDN_HIST + 0
        blob[579] = sess_gdn; // S_GDN_STEP + 3
        blob[1601] = sess_ple; // S_PLE_CONV + 1
        // The drafter half, on the SAME pinned borrow, so the single `upload`
        // that follows carries both. `None` = no fused draft round in this
        // process (base-only boot): nothing to stamp, nothing refused.
        const _: () = assert!(crate::fused_args_draft::DRAFT_IDS.len() <= 32);
        if let Some(tok) = model.fused_draft_round_token() {
            // K07 STAMP ORDERING, step 1 — ask BEFORE stamping, using a stack
            // u32 bitmask memoized once per blob freeze (zero per-token 28-window scans).
            let (body_free_mask, body_free_count) = match self.draft_body_free_cache.get() {
                Some(cached) => cached,
                None => {
                    let mut mask: u32 = 0;
                    let mut count: usize = 0;
                    for (idx, &sid) in crate::fused_args_draft::DRAFT_IDS.iter().enumerate() {
                        if draft_window_is_body_free(blob, sid) {
                            mask |= 1u32 << idx;
                            count += 1;
                        }
                    }
                    self.draft_body_free_cache.set(Some((mask, count)));
                    (mask, count)
                }
            };
            // B36 CUT — the all-legs-body-free SKIP ROUTE IS REMOVED.
            if body_free_count == crate::fused_args_draft::DRAFT_IDS.len() {
                eprintln!(
                    "[fused] LADDER GUARD tag=AKS_FUSED_DRAFT_BODY_FREE_SKIP \
                     site=stamp_token arm=DRAFT verdict=REFUSE"
                );
                bail!(
                    "AKS_FUSED=1 refuses the DRAFT arm at crates/engine/src/fused_args.rs:3022: \
                     all {} legs of DRAFT_IDS are body-free, so this blob carries no draft \
                     window to stamp and skipping the stamp would serve the first composed \
                     token off zeros — what is missing is the draft twin's bodies: no leg of \
                     DRAFT_IDS has a wired window to stamp, so this blob cannot serve a \
                     composed round.",
                    crate::fused_args_draft::DRAFT_IDS.len(),
                );
            }
            model
                .rebind_draft_session_blob(si, blob)
                .with_context(|| format!("rebind drafter buffers for session {si}"))?;
            crate::fused_args_draft::stamp_draft_token(blob, &tok).with_context(|| {
                format!(
                    "stamp fused args: drafter per-round slots (round {}, block_len {}, \
                     blk_pos_base {}, n_ctx {}, ctx_pos_base {}, ring_tail {})",
                    tok.round,
                    tok.block_len,
                    tok.blk_pos_base,
                    tok.n_ctx,
                    tok.ctx_pos_base,
                    tok.ring_tail,
                )
            })?;
            // K07 STAMP ORDERING, step 2 — clear body-free windows via stack bitmask (iterate set bits only).
            let mut mask = body_free_mask;
            while mask != 0 {
                let idx = mask.trailing_zeros() as usize;
                clear_stamped_body_free_window(blob, crate::fused_args_draft::DRAFT_IDS[idx]);
                mask &= mask - 1;
            }
        }
        // Last, so it validates BOTH stampers: every word outside the per-token
        // set (the five sampler words and the drafter's per-round table) must
        // still hold what `build` froze.
        self.check_static_untouched(blob)
    }

    /// Wave-9 Wide-`W=2048` bounded drain default (in ms) for
    /// [`FusedArgs::wait_segment_pushes`], aligned with
    /// `PrefillPingPongStaging::DRAIN_BUDGET_DEFAULT_MS` (`15_000` ms) and
    /// overridable via `AKS_PREFILL_DRAIN_BUDGET_MS`.
    const SEGMENT_PUSH_BUDGET_DEFAULT_MS: u64 = 15_000;

    /// D6 + Wave-9 — wait until the last fused-blob H2D push (`self.push_inflight`)
    /// has drained out of the pinned mirror, bounded by `AKS_PREFILL_DRAIN_BUDGET_MS`
    /// (default [`Self::SEGMENT_PUSH_BUDGET_DEFAULT_MS`] = `15_000` ms).
    ///
    /// Fast-paths immediately via one non-blocking `try_is_complete()` when the
    /// event has already retired (decode hot path). On timeout or CUDA driver fault,
    /// clears `self.push_inflight` and `self.pushed` so `abort_prefill` / teardown
    /// never re-hang or leak the slot, triggers the side-stream prefill odometer and
    /// breadcrumb dump via [`Self::engage_dump_self_diag_ctx`], and returns a clear
    /// error naming the hung `push_inflight` event.
    fn wait_segment_pushes(&self) -> Result<()> {
        let wait_err = {
            let slot = self.push_inflight.borrow();
            let Some(ev) = slot.as_ref() else {
                return Ok(());
            };
            match ev.try_is_complete() {
                Ok(true) => return Ok(()),
                Ok(false) => {
                    let budget_ms = crate::engine_driver::host_budget_ms(
                        "AKS_PREFILL_DRAIN_BUDGET_MS",
                        Self::SEGMENT_PUSH_BUDGET_DEFAULT_MS,
                    );
                    Self::wait_event_bounded(ev, budget_ms)
                        .err()
                        .map(|fault| (budget_ms, fault))
                }
                Err(e) => {
                    let budget_ms = crate::engine_driver::host_budget_ms(
                        "AKS_PREFILL_DRAIN_BUDGET_MS",
                        Self::SEGMENT_PUSH_BUDGET_DEFAULT_MS,
                    );
                    Some((budget_ms, (0, Some(e.to_string()))))
                }
            }
        };
        if let Some((budget_ms, (elapsed_ms, driver_err))) = wait_err {
            // Drop the hung event and invalidate the host pushed shadow BEFORE
            // returning so `abort_prefill` and teardown never re-block on the
            // same wedged event or assume partial H2D state landed.
            let _ = self.push_inflight.borrow_mut().take();
            self.pushed.borrow_mut().clear();
            let reason = match driver_err.as_deref() {
                Some(err) => format!("driver_error={err}"),
                None => "timeout".to_string(),
            };
            eprintln!(
                "[fused][prefill] tag=AKS_FUSED_PUSH_INFLIGHT_TIMEOUT \
                 event=FusedArgs::push_inflight elapsed_ms={elapsed_ms} \
                 budget_ms={budget_ms} reason={reason}"
            );
            self.engage_dump_self_diag_ctx(&self.ctx);
            match driver_err {
                Some(err) => bail!(
                    "FusedArgs::wait_segment_pushes failed on hung `FusedArgs::push_inflight` \
                     event after {elapsed_ms} ms (budget {budget_ms} ms, \
                     AKS_PREFILL_DRAIN_BUDGET_MS): CUDA driver error: {err}"
                ),
                None => bail!(
                    "FusedArgs::wait_segment_pushes timed out after {elapsed_ms} ms \
                     (budget {budget_ms} ms, AKS_PREFILL_DRAIN_BUDGET_MS) waiting on hung \
                     `FusedArgs::push_inflight` H2D blob push event"
                ),
            }
        }
        Ok(())
    }

    /// Discontiguous changed window spans within `[0..S_MAX)` and `[S_MAX..D_MAX)`,
    /// avoiding copying the immutable middle gap between SID 20 (`S_SAMPLE`) and SID 64..95.
    /// Uses bidirectional early-exit scanning (forward for `first`, backward for `last`) to
    /// skip comparing interior windows on pinned host memory.
    #[inline]
    fn changed_region_spans(shadow: &[u64], mirror: &[u64]) -> (Option<WindowSpan>, Option<WindowSpan>) {
        if shadow.len() != BLOB_WORDS || mirror.len() != BLOB_WORDS {
            return (Some(FULL_BLOB), None);
        }
        let scan = |win_lo_idx: usize, win_hi_idx: usize| -> Option<WindowSpan> {
            let mut first = usize::MAX;
            for win in win_lo_idx..win_hi_idx {
                let lo = win * ARG_STRIDE;
                let hi = lo + ARG_STRIDE;
                if mirror[lo..hi] != shadow[lo..hi] {
                    first = win;
                    break;
                }
            }
            if first == usize::MAX {
                return None;
            }
            let mut last = first;
            for win in (first + 1..win_hi_idx).rev() {
                let lo = win * ARG_STRIDE;
                let hi = lo + ARG_STRIDE;
                if mirror[lo..hi] != shadow[lo..hi] {
                    last = win;
                    break;
                }
            }
            Some((first * ARG_STRIDE, (last + 1) * ARG_STRIDE))
        };
        let a = scan(0, S_MAX);
        let b = scan(S_MAX, D_MAX);
        if a.is_none() && b.is_none() {
            (Some(FULL_BLOB), None)
        } else {
            (a, b)
        }
    }

    fn copy_span_only(
        &self,
        stream: &Arc<CudaStream>,
        mirror: &[u64],
        dst: &mut crate::graph_cache::DevBuf<u64>,
        span: (usize, usize),
    ) -> Result<()> {
        let (lo, hi) = span;
        let mut view = dst.slice_mut(lo..hi);
        let copy_res = {
            let (dst_ptr, _g) = view.device_ptr_mut(stream);
            unsafe {
                cudarc::driver::result::memcpy_htod_async(
                    dst_ptr,
                    &mirror[lo..hi],
                    stream.cu_stream(),
                )
            }
        };
        copy_res.with_context(|| {
            format!(
                "H2D fused args blob words [{lo}, {hi}) \
                 ({} KiB of the {} KiB blob)",
                (hi - lo) * 8 / 1024,
                BLOB_BYTES / 1024
            )
        })?;
        Ok(())
    }

    fn record_span_event(&self, stream: &Arc<CudaStream>) -> Result<()> {
        let mut slot = self.push_inflight.borrow_mut();
        if slot.is_none() {
            *slot = Some(
                stream
                    .context()
                    .new_event(None)
                    .context("create the fused blob span-push event")?,
            );
        }
        if let Some(ev) = slot.as_ref() {
            ev.record(stream)
                .context("record the fused blob span push")?;
        }
        Ok(())
    }

    /// Publish up to two discontiguous changed window spans (base head vs drafter band),
    /// falling back to full-blob H2D when uninitialized or unchanged (F2).
    ///
    /// Both the full-blob and partial-span paths use raw `memcpy_htod_async` +
    /// [`Self::record_span_event`] rather than `stream.memcpy_htod(&PinnedHostSlice, ...)`,
    /// ensuring `PinnedHostSlice::as_mut_slice()` / `Drop` never enter an unbounded
    /// `cuEventSynchronize` on cudarc's internal pinned-slice event.
    fn push_changed_segments(
        &self,
        stream: &Arc<CudaStream>,
        mirror: &[u64],
        dst: &mut crate::graph_cache::DevBuf<u64>,
    ) -> Result<()> {
        let (a, b) = {
            let shadow = self.pushed.borrow();
            Self::changed_region_spans(&shadow, mirror)
        };
        let res = (|| -> Result<()> {
            if let Some(sa) = a {
                self.copy_span_only(stream, mirror, dst, sa)?;
            }
            if let Some(sb) = b {
                self.copy_span_only(stream, mirror, dst, sb)?;
            }
            self.record_span_event(stream)?;
            Ok(())
        })();
        match res {
            Ok(()) => {
                if let Some(sa) = a {
                    self.commit_pushed(mirror, sa);
                }
                if let Some(sb) = b {
                    self.commit_pushed(mirror, sb);
                }
                Ok(())
            }
            Err(e) => {
                self.pushed.borrow_mut().clear();
                Err(e)
            }
        }
    }

    /// D6 — the device holds `mirror` over `span` now; publish that fact to the
    /// shadow the next [`FusedArgs::push_span`] diffs against.
    fn commit_pushed(&self, mirror: &[u64], span: (usize, usize)) {
        let (lo, hi) = span;
        let mut shadow = self.pushed.borrow_mut();
        if shadow.len() != BLOB_WORDS {
            shadow.resize(BLOB_WORDS, 0u64);
        }
        shadow[lo..hi].copy_from_slice(&mirror[lo..hi]);
    }

    /// `#1291` #3: invalidate the host `pushed` shadow for one 64-word operand window `sid`
    /// (`[sid * ARG_STRIDE .. (sid + 1) * ARG_STRIDE)`) after device-side code mutates GPU
    /// `d_args` in place (e.g., `fused_step_advance` mutating `d_args[1287..1288]` `SM_STEP`/
    /// `SM_LAST` inside `run_pipelined_decode_loop`). Idempotent and zero-sync (never borrows
    /// `PinnedHostSlice`): fills the window's shadow with `u64::MAX` sentinel words (no valid
    /// operand window has all 64 words equal to `u64::MAX`), forcing [`FusedArgs::changed_region_spans`]
    /// to republish the window on the next [`FusedArgs::upload`].
    pub(crate) fn invalidate_pushed_window(&self, sid: usize) {
        let lo = sid * ARG_STRIDE;
        let hi = lo + ARG_STRIDE;
        let mut shadow = self.pushed.borrow_mut();
        if shadow.len() == BLOB_WORDS && hi <= BLOB_WORDS {
            shadow[lo..hi].fill(u64::MAX);
        }
    }

    /// Invalidate SID 20 (`S_SAMPLE`, words `1280..1344`) in the host `pushed` shadow.
    pub(crate) fn invalidate_sample_window_shadow(&self) {
        self.invalidate_pushed_window(S_SAMPLE);
    }

    /// One stream-ordered H2D per call, pinned mirror -> device blob: the whole
    /// [`BLOB_BYTES`]-byte blob while the device's contents are unknown or
    /// nothing differs, and the changed span per token after that.
    ///
    /// Call once after [`FusedArgs::build`] (that is the static part, uploaded
    /// once) and once per token after [`FusedArgs::stamp_token`]. The copy is
    /// stream-ordered, so a `fused_decode` enqueued afterwards on the same
    /// stream sees the new operands.
    ///
    /// One copy, but no longer always of everything: the mirror is diffed
    /// against [`FusedArgs::pushed`] — the blob as the device last held it — and
    /// only the window-aligned span around the difference moves. Never a partial
    /// window, so a stage still cannot observe half an operand window applied
    /// (the argument that made this copy whole-blob, and the reason the span is
    /// padded to [`ARG_STRIDE`] at both ends). Unknown or unchanged contents
    /// fall back to the whole blob, so a push never publishes less than the
    /// previous one did, and F2's one upload per chunk survives as one copy per
    /// chunk (module header has the cost).
    ///
    /// # K18: this is the last host point that can still refuse
    /// Every drafter window the served round dispatches reaches the device only
    /// through here — `install_fused_draft_side` -> `bind_fused_draft_windows`
    /// (through [`FusedArgs::with_blob_mut`]) -> this one copy, and the same
    /// copy again on every per-token stamp. Before this gate the check existed
    /// only (a) inside `native_engine`'s bind closure, which the per-token path
    /// never re-enters, and (b) in `check_static_untouched`, which
    /// `freeze_static` makes a no-op in the shipped optimised build. So a
    /// re-order that moved the upload ahead of the bind, an `install_fused_draft_side`
    /// that came back `Ok(None)` and skipped the bind, or a stamper that zeroed
    /// a bound window, all reached `fused_decode` as a NULL operand window: the
    /// port takes its refuse branch or dereferences 0, and the launch still
    /// reports the composed boundary count. Absence is FAIL, so it now refuses.
    ///
    /// What it owes is derived, never typed: `PART_SLOTS` is this blob's own
    /// bank width and it is `fused_profile::n_bound_composed`, so
    /// `PART_SLOTS == N_BOUND_DECODE_48` is exactly "no draft leg was composed
    /// into this launch" and the drafter region is legitimately all zeros.
    /// Anything above it means the launch dispatches draft boundaries, and then
    /// the windows the file's single authority marks wired
    /// ([`drafter_id_is_wired`], the `DRAFT_WINDOW_OWNERS` band up to
    /// `D_LAST_WIRED`) must carry a body — measured with the existing
    /// [`draft_window_is_body_free`], the same static-half test K07 uses, so a
    /// MIXED twin's deliberately body-free windows are NOT refused: only a
    /// drafter band that is dead all the way through is. Plus the one window
    /// with no producer but this file's `with_blob_mut` door — SID
    /// [`D_DRAFT_OUT_SID`]'s draft-out slab, whose [`D_DRAFT_OUT_WORDS`] mirror
    /// words `fill_fused_draft_windows` writes and `build` cannot reach.
    ///
    /// Cost: one pass over the wired drafter windows on the mirror that the
    /// 48 KiB copy is about to read anyway, with no logging on the happy path
    /// because this runs once per token. Since WAVE11 B37 the refusal is
    /// UNCONDITIONAL: the `AKS_FUSED_ARGS_GATE=warn` downgrade, which printed
    /// one line and uploaded the dead drafter band anyway, is deleted here.
    pub(crate) fn upload(&self, stream: &Arc<CudaStream>) -> Result<()> {
        let mut dst = self.d_args.borrow_mut();
        let src = self.stage.borrow();
        ensure!(
            src.len() == BLOB_WORDS && dst.len() == BLOB_WORDS,
            "fused args mirror/blob are {} / {} words, expected the frozen {BLOB_WORDS}",
            src.len(),
            dst.len()
        );
        let mirror = src
            .as_slice()
            .context("map pinned fused args mirror for the K18 drafter liveness gate")?;
        if PART_SLOTS != N_BOUND_DECODE_48 as usize && !self.k18_draft_liveness_verified.get() {
            let slab_lo = win_lo(D_DRAFT_OUT_SID);
            let slab_live = mirror[slab_lo..slab_lo + D_DRAFT_OUT_WORDS]
                .iter()
                .any(|&w| w != 0);
            let any_wired_live = slab_live
                && (D_BASE..D_MAX).any(|sid| {
                    drafter_id_is_wired(sid) && !draft_window_is_body_free(mirror, sid as u32)
                });
            if !any_wired_live {
                let mut n_live: usize = 0;
                let mut sid = D_BASE;
                while sid < D_MAX {
                    if drafter_id_is_wired(sid) && !draft_window_is_body_free(mirror, sid as u32) {
                        n_live += 1;
                    }
                    sid += 1;
                }
                let slab_end = slab_lo + D_DRAFT_OUT_WORDS;
                let copula = if n_live == 1 { "is" } else { "are" };
                let why = if n_live == 0 && !slab_live {
                    "no wired drafter window carries a body AND the draft-out slab is zero"
                        .to_string()
                } else if n_live == 0 {
                    format!(
                        "not one wired drafter window in [D_BASE {D_BASE}, D_LAST_WIRED \
                         {D_LAST_WIRED}] carries a body — the whole drafter band reaches the \
                         device as the zeros `build` cleared, so this is a base-only blob under \
                         a composed bank ({PART_SLOTS} boundaries vs the base's \
                         {N_BOUND_DECODE_48})"
                    )
                } else {
                    format!(
                        "SID {D_DRAFT_OUT_SID}'s {D_DRAFT_OUT_WORDS} draft-out slab words \
                         [{slab_lo}, {slab_end}) are all zero (owner: {P_DRAFT_OUT}, reachable \
                         ONLY through `FusedArgs::with_blob_mut`, so a skipped \
                         `bind_fused_draft_windows` leaves them NULL) while {n_live} wired \
                         window(s) {copula} live"
                    )
                };
                // WAVE11 B37 (CUT): the `AKS_FUSED_ARGS_GATE=warn` downgrade is
                // deleted. It was the only route by which a dead drafter band
                // reached the device under AKS_FUSED=1 — the composed launch
                // dispatches the draft legs off the uploaded boundary count
                // whatever the ledger flag says — so this gate now refuses.
                eprintln!(
                    "[fused] LADDER GUARD tag=AKS_FUSED_K18_DRAFT_LIVENESS \
                     site=upload_drafter_band verdict=REFUSE arm=DRAFT"
                );
                bail!(
                    "AKS_FUSED=1 refuses the DRAFT arm at \
                     crates/engine/src/fused_args.rs:3157: K18 drafter-window liveness \
                     — {why} — and the composed launch dispatches the draft legs anyway, \
                     so their ports dereference 0. What is missing is a wired drafter window: \
                     no window of the DRAFTER region [4096,6144) carries a body, because \
                     `install_fused_draft_side` never bound one before this upload ran."
                );
            }
            self.k18_draft_liveness_verified.set(true);
        }
        // ---- D6: publish the changed base/draft window segments ------------
        self.push_changed_segments(stream, mirror, &mut dst)?;
        // H4 (`we1a_dump` under `AKS_FUSED_ENGAGE`) moved out of per-token `upload()`
        // to `dump_we1a_at_request_end(&stream)` once per request after drain.
        Ok(())
    }

    /// H4 — read the WHOLE participation bank back and write the `WE1A` dump.
    ///
    /// What today's read side does is two `slice(0..1)` copies (`native_engine.rs`
    /// `fused_regions_run`'s `AKS_FUSED_ENGAGE` block): 16 bytes of a 10 240-byte
    /// allocation, i.e. hole 3 of WE-F1-ALL.md — the odometer words, and nothing
    /// addressable. This is one D2H of all `DONE_ALLOC_WORDS` (1280) words plus
    /// the epoch line, serialised in the exact byte layout
    /// `tools/we_f1_all.py`'s `HDR2` unpacks, so the reader can grade H1..H5 from
    /// the artefact alone and never has to trust a number this file re-typed.
    ///
    /// Why the fields belong in the header and not in a log line: the reader
    /// prices `we_f1_all_count_consistent` as `visits[k] == launches`, and the
    /// only defensible definition of `launches` is the one that comes OUT of the
    /// bank (`epoch`), because the stamp count and the epoch are read in the same
    /// drained instant. A log-carried epoch would be a second authority.
    ///
    /// Where it runs, and what that costs: [`FusedArgs::upload`] is the only
    /// place in this file that is reached once per token with the counters alive
    /// (`native_engine.rs:14638` via `fused_args_token`, plus the one-time static
    /// push at `:13646` and the draft round's `:11855`), and it is never inside a
    /// graph capture — the capture happens after it returns. The record's
    /// canonical site is AFTER the launch (`native_engine.rs`'s engage block,
    /// not this row's file), so this dump is one launch stale: it describes the
    /// bank as of the end of token N-1 while `[fused_engage] tok=N` describes the
    /// odometer as of token N. The staleness is invisible to every verdict,
    /// because visits and epoch come from the same instant, and the last token's
    /// launch is simply not in the file — which the reader reports as `epoch` one
    /// lower, never as a wrong SID. Moving the call one statement later is a
    /// one-line change in `native_engine.rs`, DEFERed in this row's report.
    fn we1a_dump(&self, stream: &Arc<CudaStream>) -> Result<usize> {
        // DCTX22 — pinned staging, armed once: the old `vec![0u64; n]`
        // destinations made `CudaStream::memcpy_dtoh` (cudarc 0.19.10
        // `core.rs:1737` -> `result::memcpy_dtoh_async`, `:1746`) an implicit
        // whole-stream sync — a DtoH into pageable memory returns "only once
        // the copy has completed" — and the 11:12 stack (WAVE16-DCTX-H §0)
        // shows THIS call parked in the driver 150+ s on a wedged boot while
        // printing nothing. `alloc_pinned` is `core.rs:1483`.
        if self.engage_stage.borrow().is_none() {
            let mut bank = unsafe { stream.context().alloc_pinned::<u64>(DONE_ALLOC_WORDS) }
                .context("alloc pinned H4 bank staging (1280 u64 words)")?;
            let mut epoch = unsafe { stream.context().alloc_pinned::<u64>(1) }
                .context("alloc pinned H4 epoch staging")?;
            // A fresh pinned slice's event is never recorded, so these
            // `as_mut_ptr()` reads (`core.rs:1554`) return without waiting.
            let bank_ptr = bank.as_mut_ptr().context("map pinned H4 bank staging")? as usize;
            let epoch_ptr = epoch.as_mut_ptr().context("map pinned H4 epoch staging")? as usize;
            *self.engage_stage.borrow_mut() =
                Some(EngageStaging { _bank: bank, bank_ptr, _epoch: epoch, epoch_ptr });
        }
        let (bank_ptr, epoch_ptr) = {
            let stage = self.engage_stage.borrow();
            let st = stage.as_ref().expect("H4 staging installed just above");
            (st.bank_ptr, st.epoch_ptr)
        };
        // SAFETY: both addresses are page-locked allocations this field owns
        // for the process lifetime, and these two D2Hs are their only writers.
        // The `&mut [u64]` destination form is the crate's pinned-readback
        // precedent (`dflash2_forward.rs:3172-3175`) and carries no `HostSlice`
        // event of its own (`core.rs:1426`), so these calls only ENQUEUE.
        let bank_dst =
            unsafe { std::slice::from_raw_parts_mut(bank_ptr as *mut u64, DONE_ALLOC_WORDS) };
        stream
            .memcpy_dtoh(self.done_slice(), bank_dst)
            .context("D2H the whole barrier bank (1280 u64 words)")?;
        let epoch_dst = unsafe { std::slice::from_raw_parts_mut(epoch_ptr as *mut u64, 1) };
        stream
            .memcpy_dtoh(&self.epoch_slice().slice(0..1), epoch_dst)
            .context("D2H the epoch line")?;
        // DCTX22 — bounded completion. The D3 drain that lived here was one
        // UNTIMED full-stream wait per token on top of the pageable copy's
        // implicit sync; it is replaced by one recorded event plus the
        // budgeted poll copied from `prefill_plan.rs:1637-1655`, named by the
        // prefill-style env `AKS_FUSED_ENGAGE_DRAIN_BUDGET_MS`. On expiry the
        // dump SKIPS itself with one loud line, wakes the prefill odometer,
        // and the token continues — the instrument can no longer stall or
        // refuse a served token, and a wedged `ENGAGE=1` boot now diagnoses
        // itself instead of printing silence (§0's hole 2).
        let dump_done = stream
            .record_event(None)
            .context("record the H4 bank-dump completion event")?;
        let budget_ms = crate::engine_driver::host_budget_ms(
            "AKS_FUSED_ENGAGE_DRAIN_BUDGET_MS",
            Self::ENGAGE_DUMP_BUDGET_DEFAULT_MS,
        );
        if Self::wait_event_bounded(&dump_done, budget_ms).is_err() {
            eprintln!(
                "[fused][H4] tag=AKS_ENGAGE_DUMP_TIMEOUT verdict=SKIPPED budget_ms={budget_ms} \
                 words={}",
                DONE_ALLOC_WORDS + 1
            );
            self.engage_dump_self_diag(stream);
            return Ok(0);
        }
        // D3's census (read side `native_engine::served_fence_census`) counts
        // the fence only once the wait above actually retired. Not deleted,
        // not narrowed: row N09 still owns making the dump itself per-request.
        crate::native_engine::served_engage_fence_observed();
        // SAFETY: the bounded wait proved both copies retired, so every word
        // below is a device byte, not the initialiser — the all-zero-bank race
        // the old comment warned about is impossible after a retired event.
        let bank = unsafe { std::slice::from_raw_parts(bank_ptr as *const u64, DONE_ALLOC_WORDS) };
        let epoch = unsafe { *(epoch_ptr as *const u64) };
        let buf = Self::we1a_encode(bank, epoch)?;
        let path = std::env::var_os("WE_F1_ALL_DUMP")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from(WE1A_DEFAULT_PATH));
        std::fs::write(&path, &buf).with_context(|| format!("write WE1A bank dump {path:?}"))?;
        static ARMED: std::sync::Once = std::sync::Once::new();
        ARMED.call_once(|| {
            eprintln!(
                "[fused][H4] WE1A bank dump armed: {} B ({} visits + {} work + {} refuse, \
                 epoch={}) -> {path:?}; unset AKS_FUSED_ENGAGE to keep this off a rate leg",
                buf.len(),
                PART_SLOTS,
                PART_WORK_WORDS,
                PART_REFUSE_WORDS,
                epoch,
            );
        });
        Ok(buf.len())
    }

    /// DCTX22 + Wave-9 — default bound for one H4 completion wait, in ms. Aligned
    /// with Wide-`W=2048` prefill's `DRAIN_BUDGET_DEFAULT_MS` (`15_000` ms);
    /// overridable via `AKS_FUSED_ENGAGE_DRAIN_BUDGET_MS`.
    const ENGAGE_DUMP_BUDGET_DEFAULT_MS: u64 = 15_000;

    /// DCTX22 — bounded stand-in for an unbounded drain, copied from
    /// `prefill_plan.rs:1637-1655` (private there): poll the non-blocking
    /// `try_is_complete` (cudarc 0.19.10 `core.rs:625`; `:596` is the blocking
    /// `synchronize` this replaces, and this cudarc has no timed form) on the
    /// same 128 µs cadence, and keep prefill's distinction between a
    /// never-retiring event `(elapsed, None)` and a driver fault
    /// `(elapsed, Some(err))`.
    fn wait_event_bounded(
        event: &CudaEvent,
        budget_ms: u64,
    ) -> std::result::Result<(), (u64, Option<String>)> {
        let started = std::time::Instant::now();
        let budget = std::time::Duration::from_millis(budget_ms);
        loop {
            match event.try_is_complete() {
                Ok(true) => return Ok(()),
                Ok(false) => {}
                Err(e) => return Err((started.elapsed().as_millis() as u64, Some(e.to_string()))),
            }
            let elapsed = started.elapsed();
            if elapsed >= budget {
                return Err((elapsed.as_millis() as u64, None));
            }
            std::thread::sleep(std::time::Duration::from_micros(128));
        }
    }

    /// DCTX22 — make a wedged `ENGAGE=1` boot self-diagnosing: on an H4 wait
    /// expiry, read the PREFILL counter bank on a SIDE stream and print the
    /// `verdict=PRE_ODOM` line that produced `done=846` (`native_engine.rs:4145`).
    /// That file's `dump_prefill_odometer` (`native_engine.rs:4078-4153`) is a
    /// private `unsafe fn` taking a `&NativeModel`, which `FusedArgs` cannot
    /// name, so the arithmetic is mirrored here word-for-word instead of
    /// editing outside the anchor — the row report carries the `pub(crate)`
    /// seam that would remove the duplication. Once per process: one wedge
    /// must print the odometer once, not once per expiry. The side stream
    /// never touches the wedged default one, the destination is pinned so the
    /// enqueue cannot implicit-sync, and the wait is bounded: every failure
    /// path here prints and returns.
    fn engage_dump_self_diag(&self, stream: &Arc<CudaStream>) {
        self.engage_dump_self_diag_ctx(stream.context());
    }

    fn engage_dump_self_diag_ctx(&self, ctx: &Arc<CudaContext>) {
        static DIAGNOSED: std::sync::Once = std::sync::Once::new();
        DIAGNOSED.call_once(|| {
            let Ok(side) = ctx.new_stream() else {
                eprintln!(
                    "[prefill] verdict=PRE_ODOM_UNAVAILABLE reason=side_stream_create_failed"
                );
                return;
            };
            let bank = self.prefill_ctr_slice();
            let words = bank.len();
            let mut pin = match unsafe { side.context().alloc_pinned::<u64>(words) } {
                Ok(p) => p,
                Err(e) => {
                    eprintln!(
                        "[prefill] verdict=PRE_ODOM_UNAVAILABLE reason=pinned_alloc_failed err={e}"
                    );
                    return;
                }
            };
            let addr = match pin.as_mut_ptr() {
                Ok(p) => p,
                Err(e) => {
                    eprintln!(
                        "[prefill] verdict=PRE_ODOM_UNAVAILABLE reason=pinned_map_failed err={e}"
                    );
                    return;
                }
            };
            let bank_dst = unsafe { std::slice::from_raw_parts_mut(addr, words) };
            if side.memcpy_dtoh(bank, bank_dst).is_err() {
                eprintln!("[prefill] verdict=PRE_ODOM_UNAVAILABLE reason=d2h_enqueue_failed");
                return;
            }
            let Ok(done) = side.record_event(None) else {
                eprintln!("[prefill] verdict=PRE_ODOM_UNAVAILABLE reason=event_record_failed");
                return;
            };
            // 5_000 ms mirrors the odometer's own deadline
            // (`native_engine.rs:4094`); it is deliberately not an env knob.
            if Self::wait_event_bounded(&done, 5_000).is_err() {
                // The copy is still live and its destination is `pin`'s
                // memory: freeing pinned storage under a running copy is the
                // failure this path must never introduce, so this one path
                // leaks the staging instead.
                let _ = std::mem::ManuallyDrop::new(pin);
                eprintln!(
                    "[prefill] verdict=PRE_ODOM_COPY_STALLED \
                     reason=side_stream_d2h_never_completed \
                     note=copy_engine_also_blocked_or_stream_not_independent"
                );
                return;
            }
            // SAFETY: the bounded wait proved the D2H retired, so these words
            // are bank bytes, not uninitialised pinned memory.
            let host = unsafe { std::slice::from_raw_parts(addr as *const u64, words) };
            let stride = crate::fused_args_ffn::STAGE_STRIDE;
            let stage = PRE_CTR_BANK;
            let grp_base = PRE_DONE_WORDS;
            let done_i = stage * stride;
            let epoch_i = grp_base + PRE_GRP_WORDS;
            let stage_groups = crate::fused_profile::SM_COUNT as usize;
            let lines = (crate::fused_profile::CTAS / crate::fused_profile::FOLD) as usize;
            let fold = crate::fused_profile::FOLD as u64;
            let inc = crate::fused_profile::FUSED_INC as u64;
            let nb = n_bound_prefill(self.n_layers) as u64;
            let (done, epoch) = (host[done_i], host[epoch_i]);
            let arrived = done / inc;
            let partial = done % inc;
            let mut lag: Vec<usize> = Vec::new();
            let mut odd: Vec<String> = Vec::new();
            for l in 0..lines {
                // Same line-by-line rule as `dump_prefill_odometer`: every CTA
                // of a line fetch_adds once per boundary, so count / FOLD is
                // the boundaries that line reported.
                let w = grp_base + (stage * stage_groups + l) * stride;
                let g = host.get(w).copied().unwrap_or(u64::MAX) / fold;
                if g == arrived {
                    lag.push(l);
                } else if g != arrived + 1 {
                    odd.push(format!("{l}:{g}"));
                }
            }
            let done_1hop_i = done_i + 8;
            let done_1hop = host.get(done_1hop_i).copied().unwrap_or(0);
            let ctas = crate::fused_profile::CTAS as u64;
            let arrived_1hop = done_1hop / ctas;
            let partial_1hop = done_1hop % ctas;
            let k_in_epoch = arrived_1hop.saturating_sub(epoch * nb);
            let done_nz: Vec<String> = host
                .iter()
                .take(PRE_DONE_WORDS)
                .enumerate()
                .filter(|&(_, &v)| v != 0)
                .map(|(i, v)| format!("{i}:{v}"))
                .collect();
            let shown: Vec<String> = lag.iter().take(24).map(|l| l.to_string()).collect();
            eprintln!(
                "[prefill] verdict=PRE_ODOM bank_words={words} done_word={done_i} done={done} \
                 done_1hop_word={done_1hop_i} done_1hop={done_1hop} arrived_1hop={arrived_1hop} \
                 k_in_epoch={k_in_epoch}/{nb} arrivals_1hop={partial_1hop}/{ctas} done_nz=[{}] \
                 n_bound={nb} target_last={} boundaries_arrived={arrived} arrivals_at_next={partial} \
                 epoch={epoch} lag_lines={} lag_idx={} odd={}",
                done_nz.join(","),
                nb * inc,
                lag.len(),
                shown.join(","),
                odd.join(",")
            );
            // BRC1 (SK1-G): the door-internal breadcrumb, one u64 per CTA at grp
            // LINE == `blockIdx_x`, i.e. bank word `PRE_DONE_WORDS + bx * STAGE_STRIDE`
            // = 48..6048. `stage_sync` indexes this bank at line
            // `PREFILL_BANK * STAGE_GROUPS + bx / FOLD` >= 376, and the odometer loop
            // above reads from word 6064, so those 376 lines are in-bounds, already in
            // the D2H this function just did, and written by nothing else. No new
            // readback, no new allocation, no bank growth.
            // `tag` is the MAXIMUM over CTAs - the furthest point inside the
            // `cx.tid < 128` door that ANY CTA's tid 0 reported, which is what
            // separates "the publish arm completed" from "the requant arm did not".
            // All zeros means either the instrument is disarmed (`SK1_VARIANT < 10`,
            // the shipped generation) or the door warps died before the door body,
            // i.e. in the entry `cp_wait(0)`/`sync_n(128)` pair; the device-side
            // variant is what tells those apart.
            let mut brc_tag = 0u64;
            let mut brc_cta = 0usize;
            for bx in 0..crate::fused_profile::CTAS as usize {
                let t = host.get(grp_base + bx * stride).copied().unwrap_or(0);
                if t > brc_tag {
                    brc_tag = t;
                    brc_cta = bx;
                }
            }
            eprintln!(
                "[prefill] verdict=PRE_DOOR_BREADCRUMB tag={brc_tag} max_cta={brc_cta}"
            );
            // WAVE18-BC2: the counter bank can only say WHO DID NOT BILL. This says
            // whether the warps of a block even reached its entry barrier, which is
            // the question the 18-crossed/19-uncrossed signature cannot answer.
            eprintln!("{}", prefill_bc_summary(host, inc, done));
        });
    }

    /// The pure half of [`FusedArgs::we1a_dump`]: bank words in, dump bytes out.
    /// Split out so the byte format — the one contract this file and
    /// `tools/we_f1_all.py` share — is testable with no device and no stream
    /// (`we1a_dump`'s own half needs a live `CudaStream` and is therefore only
    /// reachable on a boot).
    fn we1a_encode(bank: &[u64], epoch: u64) -> Result<Vec<u8>> {
        /// The two little-endian writers `struct.pack` would do for us.
        fn put32(buf: &mut Vec<u8>, v: u32) {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        fn put64(buf: &mut Vec<u8>, v: u64) {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        ensure!(
            bank.len() == DONE_ALLOC_WORDS,
            "H4 was handed {} bank words, expected the whole {DONE_ALLOC_WORDS}-word \
             `done` allocation: a partial bank is hole 3 again",
            bank.len()
        );
        let mut buf: Vec<u8> = Vec::with_capacity(WE1A_BYTES);
        // ---- header, 88 B, in `HDR2`'s field order -------------------------
        buf.extend_from_slice(WE1A_MAGIC);
        buf.push(WE1A_VERSION);
        buf.push(WE1A_FLAGS);
        // `H` = the 2-byte reserved field at offset 6, so `n_bound` lands at 8 —
        // the `<` in HDR2 means UNPADDED, and a 4-byte write here would shift
        // every field after it and make the reader grade garbage as counts_len.
        buf.extend_from_slice(&0u16.to_le_bytes());
        put32(&mut buf, PART_SLOTS as u32); // n_bound: the bank's own slot count
        put32(&mut buf, FUSED_INC as u32);
        put64(&mut buf, epoch);
        put64(&mut buf, CONFIG_N_LAYERS as u64);
        put32(&mut buf, CONFIG_DRAFT_LAYERS);
        put32(&mut buf, N_BOUND_DECODE_48); // n_bound_base
        put64(&mut buf, crate::fused_profile::n_bound_draft(CONFIG_DRAFT_LAYERS) as u64);
        put64(&mut buf, PART_SLOTS as u64); // counts_len, must equal n_bound
        // The §4.1 geometry block, in `GEOM_FIELDS` order: the bank testifying to
        // its own allocation, which is what turns H1/H3/H5 from "the reader
        // re-typed a number" into "the producer declared it".
        for word in [
            PART_OFF_VISIT,
            PART_OFF_WORK,
            PART_OFF_REFUSE,
            PART_VISIT_WORDS,
            PART_PORT_SLOTS,
            DONE_BANKS,
            DONE_ALLOC_WORDS,
            STAGE_STRIDE,
        ] {
            put32(&mut buf, word as u32);
        }
        ensure!(
            buf.len() == WE1A_HDR_BYTES,
            "WE1A header is {} B here, expected {WE1A_HDR_BYTES}: a field width or order \
             drifted against tools/we_f1_all.py's HDR2, and every byte after the header \
             would be read at the wrong offset",
            buf.len()
        );
        // ---- the three regions -------------------------------------------
        for w in &bank[PART_OFF_VISIT..PART_OFF_VISIT + PART_SLOTS] {
            put64(&mut buf, *w);
        }
        // H3's two regions are u64 words in the bank and u32 in the format
        // (`<%dI`, `we_f1_all.py:301,308`); the narrowing saturates, so a port
        // that retired 4.3e9 tiles reports as a port that retired work, not as
        // zero. Today both regions are every-zero, because the stamps that would
        // fill them are in the stage bodies (another row) — see `WE1A_FLAGS`.
        for w in &bank[PART_OFF_WORK..PART_OFF_WORK + PART_WORK_WORDS] {
            put32(&mut buf, u32::try_from(*w).unwrap_or(u32::MAX));
        }
        for w in &bank[PART_OFF_REFUSE..PART_OFF_REFUSE + PART_REFUSE_WORDS] {
            put32(&mut buf, u32::try_from(*w).unwrap_or(u32::MAX));
        }
        ensure!(
            buf.len() == WE1A_BYTES,
            "WE1A dump serialised {} B, expected the {WE1A_BYTES} B the reader's HDR2 \
             + 8*{PART_SLOTS} + 4*{PART_WORK_WORDS} + 4*{PART_REFUSE_WORDS} prices",
            buf.len()
        );
        Ok(buf)
    }

    /// Allocate and fill one device `u64[]` side table, return its address, and
    /// keep it alive as long as this blob does.
    ///
    /// The builders' per-layer pointer banks are exactly this: operands the
    /// blob can only reference by address, so the array must outlive every
    /// replay that reads it — which is why the orchestrator, not a builder's
    /// local, owns them (fused_args_attn.rs header: "TABLES THE ORCHESTRATOR
    /// MUST OWN"). Allocation and copy are the pair `build_mega` uses for its
    /// `wt` table: `graph_cache::alloc_zeros` + `stream.memcpy_htod`.
    ///
    /// What the caller does with the address is fixed by the geometry, not by
    /// choice: each table's base is parked by a builder in exactly one stage
    /// window, so every one of these allocations ends up as the value of one
    /// slot `SID*64 + off` with `off < 64` — the attention half's 22 pointer
    /// words (one packed `fused_attn_table_image` upload, SIDs 5, 9, 11, 12, 15),
    /// the FFN half's 9 banks reaching 10 words (SIDs 1, 2, 3, 4, 17; see
    /// [`FFN_TABLE_MAP`]) and the head-tap counter bank SID 2 reads.
    /// [`FusedArgs::check_frozen_map`] asserts, at the end of every
    /// [`FusedArgs::build`], that those windows are disjoint and that none of
    /// the words is still null, so a table that was uploaded but never parked —
    /// or parked twice in one window — fails at load instead of making a stage
    /// dereference garbage.
    pub(crate) fn add_device_table(&self, stream: &Arc<CudaStream>, words: &[u64]) -> Result<u64> {
        ensure!(!words.is_empty(), "fused args side table is empty");
        ensure!(
            words.len() <= BLOB_WORDS,
            "fused args side table is {} words, longer than the blob itself ({BLOB_WORDS}): a \
             pointer bank is addressed by one slot, so it cannot be this big",
            words.len()
        );
        let mut d = crate::graph_cache::alloc_zeros::<u64>(stream, words.len())
            .context("alloc fused args side table")?;
        stream
            .memcpy_htod(words, &mut d)
            .context("H2D fused args side table")?;
        let ptr = d.device_ptr(stream).0;
        self.tables.borrow_mut().push(d);
        Ok(ptr)
    }

    /// `args` of `fused_decode(dt, wt, args, aux, n_layers, n_bound, done, grp, epoch)`.
    #[inline(always)]
    pub(crate) fn args_ptr(&self) -> u64 {
        self.blob_ptr
    }
    /// `done` of the same call, and the value baked into `A_DONE`.
    #[inline(always)]
    pub(crate) fn done_ptr(&self) -> u64 {
        self.done_ptr
    }
    /// `grp` of the same call, and the value baked into `A_GRP`.
    #[inline(always)]
    pub(crate) fn grp_ptr(&self) -> u64 {
        self.grp_ptr
    }
    /// `epoch` of the same call, and the value baked into `A_EPOCH`.
    #[inline(always)]
    pub(crate) fn epoch_ptr(&self) -> u64 {
        self.epoch_ptr
    }
    /// `done` of `fused_prefill(dt, wt, args, aux, n_layers, n_bound, done, grp,
    /// epoch)` — the base of the prefill line's OWN counter bank (A9). It is not
    /// [`FusedArgs::done_ptr`]: at `PREFILL_BANK = 2`, `stage_sync`'s
    /// `done.add(stage * STAGE_STRIDE)` would land that odometer on the trunk's
    /// participation visit word, where no boundary is ever `last`.
    #[inline(always)]
    pub(crate) fn prefill_done_ptr(&self) -> u64 {
        self.pre_ctr_ptr
    }
    /// `grp` of the same call, `PRE_DONE_WORDS` u64 words into the one prefill
    /// allocation — the same derivation `dflash2_runtime.rs:3464` uses for the
    /// draft bank (`grp_ptr = done_ptr + DRAFT_DONE_WORDS * 8`).
    #[inline(always)]
    pub(crate) fn prefill_grp_ptr(&self) -> u64 {
        self.pre_ctr_ptr + (PRE_DONE_WORDS * 8) as u64
    }
    /// `epoch` of the same call, past both regions of the one allocation.
    #[inline(always)]
    pub(crate) fn prefill_epoch_ptr(&self) -> u64 {
        self.pre_ctr_ptr + ((PRE_DONE_WORDS + PRE_GRP_WORDS) * 8) as u64
    }
    /// The prefill counter slice itself, for a launch site that passes `.arg()`
    /// by slice. The three accessors above are offsets into THIS allocation, so
    /// a launch cannot mix the trunk's `done` with the prefill `grp`.
    #[inline(always)]
    pub(crate) fn prefill_ctr_slice(&self) -> &CudaSlice<u64> {
        &self.pre_ctr
    }
    /// DCTX8: `done` of `fused_draft_ctx(dt, wt, args, aux, n_layers, n_bound,
    /// done, grp, epoch)` — the base of the ctx commit's OWN counter triple. Not
    /// [`FusedArgs::done_ptr`], whose bank-1 line the standalone draft round owns
    /// (11 boundaries on the 82-boundary epoch hangs), and not
    /// `dflash2_runtime.rs`'s draft bank, which is that round's allocation.
    #[inline(always)]
    pub(crate) fn ctx_done_ptr(&self) -> u64 {
        self.ctx_ctr_ptr
    }
    /// `grp` of the same call, `CTX_DONE_WORDS` u64 words into the one ctx
    /// allocation — the same derivation `prefill_grp_ptr` uses.
    #[inline(always)]
    pub(crate) fn ctx_grp_ptr(&self) -> u64 {
        self.ctx_ctr_ptr + (CTX_DONE_WORDS * 8) as u64
    }
    /// `epoch` of the same call, past both regions of the one allocation. The ctx
    /// leg's `base = epoch * n_bound_draft_ctx(n_layers)` odometer lives here and
    /// nowhere else.
    #[inline(always)]
    pub(crate) fn ctx_epoch_ptr(&self) -> u64 {
        self.ctx_ctr_ptr + ((CTX_DONE_WORDS + CTX_GRP_WORDS) * 8) as u64
    }
    /// `p2_10` / `VERIFY_BANK = 5`: `done` of `fused_verify` / `fused_verify_barrier`
    /// — base of the verify allocation (zeroed once at load, never reset).
    #[inline(always)]
    pub(crate) fn verify_done_ptr(&self) -> u64 {
        self.verify_ctr_ptr
    }
    /// `grp` of `fused_verify`, `VERIFY_DONE_WORDS` u64 words into the verify bank.
    #[inline(always)]
    pub(crate) fn verify_grp_ptr(&self) -> u64 {
        self.verify_ctr_ptr + (VERIFY_DONE_WORDS * 8) as u64
    }
    /// `epoch` of `fused_verify`, past both regions of the verify bank.
    #[inline(always)]
    pub(crate) fn verify_epoch_ptr(&self) -> u64 {
        self.verify_ctr_ptr + ((VERIFY_DONE_WORDS + VERIFY_GRP_WORDS) * 8) as u64
    }
    /// The verify counter slice itself, for launch sites passing `.arg()` by slice.
    #[inline(always)]
    pub(crate) fn verify_ctr_slice(&self) -> &crate::graph_cache::DevBuf<u64> {
        &self.verify_ctr
    }
    /// `done` of `fused_mixed` on `MIXED_BANK = 3`.
    #[inline(always)]
    pub(crate) fn mixed_done_ptr(&self) -> u64 {
        self.mix_ctr_ptr
    }
    /// Team 1 Wide-`W` (`WIDE_W_ABI_CONTRACT.md` §3.2): `sub_done` base (`16` u64).
    #[inline(always)]
    pub(crate) fn pre_sub_done_ptr(&self) -> u64 {
        self.pre_sub_ctr_ptr
    }
    /// Team 1 Wide-`W`: `sub_grp` base (`188 * 16` u64), offset `PRE_SUB_DONE_WORDS` into `pre_sub_ctr`.
    #[inline(always)]
    pub(crate) fn pre_sub_grp_ptr(&self) -> u64 {
        self.pre_sub_ctr_ptr + (PRE_SUB_DONE_WORDS * 8) as u64
    }
    /// Team 2 (`BATCH_BANK = 6`): `done` base of `fused_batch_decode` / `fused_batch_decode_barrier`.
    #[inline(always)]
    pub(crate) fn batch_done_ptr(&self) -> u64 {
        self.batch_ctr_ptr
    }
    /// Team 2 (`BATCH_BANK = 6`): `grp` base, `BATCH_DONE_WORDS` u64 words into `batch_ctr`.
    #[inline(always)]
    pub(crate) fn batch_grp_ptr(&self) -> u64 {
        self.batch_ctr_ptr + (BATCH_DONE_WORDS * 8) as u64
    }
    /// Team 2 (`BATCH_BANK = 6`): `epoch` base, past both regions of `batch_ctr`.
    #[inline(always)]
    pub(crate) fn batch_epoch_ptr(&self) -> u64 {
        self.batch_ctr_ptr + ((BATCH_DONE_WORDS + BATCH_GRP_WORDS) * 8) as u64
    }
    /// Stage-7D (`SPEC_ROUND_BANK = 7`): `done` base of single-launch `fused_spec_round`.
    #[inline(always)]
    pub(crate) fn spec_round_done_ptr(&self) -> u64 {
        self.spec_round_ctr_ptr
    }
    /// Stage-7D (`SPEC_ROUND_BANK = 7`): `grp` base, `SPEC_ROUND_DONE_WORDS` u64 words into `spec_round_ctr`.
    #[inline(always)]
    pub(crate) fn spec_round_grp_ptr(&self) -> u64 {
        self.spec_round_ctr_ptr + (SPEC_ROUND_DONE_WORDS * 8) as u64
    }
    /// Stage-7D (`SPEC_ROUND_BANK = 7`): `epoch` base, past both regions of `spec_round_ctr`.
    #[inline(always)]
    pub(crate) fn spec_round_epoch_ptr(&self) -> u64 {
        self.spec_round_ctr_ptr + ((SPEC_ROUND_DONE_WORDS + SPEC_ROUND_GRP_WORDS) * 8) as u64
    }
    /// Stage-7D (`SPEC_ROUND_BANK = 7`): counter slice itself, for odometer readback / launch `.arg()`.
    #[inline(always)]
    pub(crate) fn spec_round_ctr_slice(&self) -> &crate::graph_cache::DevBuf<u64> {
        &self.spec_round_ctr
    }
    /// The counter buffers themselves, for a launch site that passes `.arg()` by
    /// slice. Borrowing these instead of owning a second allocation is the only
    /// way the kernel arguments and the blob's `A_DONE`/`A_GRP`/`A_EPOCH` cannot
    /// end up naming different counters.
    #[inline(always)]
    pub(crate) fn done_slice(&self) -> &crate::graph_cache::DevBuf<u64> {
        &self.barriers.done
    }
    /// See [`FusedArgs::done_slice`].
    #[inline(always)]
    pub(crate) fn epoch_slice(&self) -> &crate::graph_cache::DevBuf<u64> {
        &self.barriers.epoch
    }
    /// N09: the value for launch slot 3 (`aux`) of the decode/compose launch —
    /// the host-mapped odometer carrier's address, so the kernel can publish
    /// its own odometer instead of the host paying a `memcpy_dtoh` per token.
    /// `launch_compose`'s fourth argument, and the ONLY thing the device does
    /// with it (no other reader of `Ctx::aux` exists).
    #[inline(always)]
    pub(crate) fn odo_aux(&self) -> u64 {
        self.odo_ptr
    }
    /// Prefill carrier UVA address for launch slot 3 (`aux`) of `launch_prefill`.
    #[inline(always)]
    pub(crate) fn prefill_odo_aux(&self) -> u64 {
        self.prefill_odo_ptr
    }
    /// Mode A `Q = 4` pipelined decode host-mapped ring control block (`384 B`).
    #[inline(always)]
    pub(crate) fn ring_ctl(&self) -> &DeviceRingCtl {
        &self.ring_ctl
    }
    /// H4 whole-bank readback deferred to request end (zero overhead inside token `upload()`).
    pub(crate) fn dump_we1a_at_request_end(&self, stream: &Arc<CudaStream>) -> Result<usize> {
        static ENGAGE_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ENGAGE_ON.get_or_init(|| std::env::var_os("AKS_FUSED_ENGAGE").is_some()) {
            self.we1a_dump(stream)
        } else {
            Ok(0)
        }
    }
    /// `n_bound`: the boundaries this launch executes, `n_bound_decode(n_layers)`
    /// — 973 at this checkpoint's 48 layers. The same value is baked into
    /// `A_NBOUND`, so the launch argument and the router's internal arithmetic
    /// are one number ([`N_BOUND_DECODE_48`]).
    #[inline(always)]
    pub(crate) fn n_bound(&self) -> u32 {
        self.n_bound
    }
    /// `n_layers` of the same call.
    #[inline(always)]
    pub(crate) fn n_layers(&self) -> u32 {
        self.n_layers
    }
}

// ---------------------------------------------------------------------------
// The frozen host API, spelled as types (CONTRACT.md, "Host API (frozen
// signatures)"). These are gates, not documentation: if any of the ten shapes
// below drifts — an argument added back, a `&self` lost, a return type widened
// — this file stops compiling instead of handing the launch site a call nobody
// checked. `build` is the `// no eng` entry point; the two `stamp`/`build`
// receivers are `(&self, &NativeModel)` and nothing else.
// ---------------------------------------------------------------------------

const _: fn(&Arc<CudaStream>, u32) -> Result<FusedArgs> = FusedArgs::new;
const _: unsafe fn(&FusedArgs, &NativeModel) -> Result<()> = FusedArgs::build;
const _: unsafe fn(&FusedArgs, &NativeModel) -> Result<()> = FusedArgs::stamp_token;
const _: fn(&FusedArgs, &Arc<CudaStream>) -> Result<()> = FusedArgs::upload;
const _: fn(&FusedArgs) -> u64 = FusedArgs::args_ptr;
const _: fn(&FusedArgs) -> u64 = FusedArgs::done_ptr;
const _: fn(&FusedArgs) -> u64 = FusedArgs::grp_ptr;
const _: fn(&FusedArgs) -> u64 = FusedArgs::epoch_ptr;
const _: fn(&FusedArgs) -> u32 = FusedArgs::n_bound;
const _: fn(&FusedArgs) -> u32 = FusedArgs::n_layers;

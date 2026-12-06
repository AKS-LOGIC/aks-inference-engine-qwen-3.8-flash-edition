//! crates/engine/src/fused_args_head.rs — host-side builder for the HEAD HALF of
//! the single-launch decode argument blob.
//!
//! One launch replays one decode token (`fused_decode`,
//! rustgpu/src/kernels/fused.rs). Every stage reads its operands out of
//! ONE host-built device blob of u64 slots: stage `SID` owns the disjoint window
//! `[SID*ARG_STRIDE, SID*ARG_STRIDE+ARG_STRIDE)` with `ARG_STRIDE = 64`
//! (fused.rs:131), and the blob is `D_MAX * ARG_STRIDE` = 96 * 64 = **6144 u64
//! = 48 KiB** (record/fuse/CONTRACT.md "Stage ids and the blob"): base ids
//! `0..S_MAX-1` with `S_MAX = 37` (`S_QUANT_SHARED = 36` is the new base id) and
//! drafter windows `64..96` owned by the draft builders. A base stage's absolute
//! slots do not move when the blob grows — windows are keyed by `SID`, not by
//! the blob length — only the length checks change. `FusedArgs`
//! (crates/engine/src/fused_args.rs) allocates the blob and pinned staging;
//! THIS file only ever writes the windows
//! of the stages named below, which is what makes the three sibling builders
//! (attn / ffn / head) order-independent.
//!
//! Stages owned here, with the ARG PLAN each stage file declares:
//!
//! | stage | id | window | source of the plan |
//! |---|---|---|---|
//! | `S_EMBED` | 0 | 0..64 | fused_st_embed.rs:31-35 "This stage needs NO host-filled slots" — dt only. Its PREFILL twin `P_EMBED` (id 37, words 2368..2431; slot consts :407-417, `run_pre` reads :549-552) is claimed and filled by `fused_args_embed.rs:183-186`, never here: `slot()` refuses every id >= S_MAX |
//! | `S_HEAD` | 19 | 1216..1280 | fused_st_head.rs:23-31 (ARG PLAN), 122-128 (slot consts), 181-186 (the six `cx.ap`/`cx.a64` reads) — gated OFF by `head_logits_armed()`; `fused_st_head::run` has ZERO call sites in `fused.rs` |
//! | `S_SAMPLE` | 20 | 1280..1344 | fused_st_sample.rs:24-39 (plan), 154-170 + 376-395 (read list). Written here: 1280..1286 static, **1292 `SM_POSBANK` static (the `d_pos_bank` base; W15-B, consumer row W15-A)**, 1287..1291 per-token. The census must not call 1292 free. |
//! | `S_PLE_*` | 21..25 | **1344..1664** | NOT written here — `fused_args_ple` owns the whole range (see "1344..1664" below) |
//! | `S_HEAD_NORM` | 27 | 1728..1792 | MUST STAY EMPTY (head-taps.md §3; window cleared here) |
//! | `S_HEAD_DOWN` | 28 | 1792..1856 | MUST STAY EMPTY (head-taps.md §3; window cleared here) |
//! | `S_HEAD_UP` | 29 | 1856..1920 | MUST STAY EMPTY (head-taps.md §3; window cleared here) |
//! | `S_HEAD_COLLAPSE` | 30 | 1920..1984 | MUST STAY EMPTY (tail runs `S_COLLAPSE`, head-taps.md §5) |
//! | `S_LM_REDUCE` | 31 | 1984..2048 | fused_st_lm_reduce.rs:150-154 + 162-165 (read list) |
//! | `S_SILU_SCALE` | 33 | 2112..2176 | fused_st_silu_scale.rs:43-46 + 125-127 (read list) |
//! | `S_COLLAPSE` | 34 | 2176..2240 | fused_st_collapse.rs:43-47 + 62-65 (read list) |
//!
//! The three head-tap stages `S_HEAD_NORM`/`S_HEAD_DOWN`/`S_HEAD_UP` (27/28/29)
//! and `S_HEAD_COLLAPSE` (30) are program/barrier ids only: `fused.rs`'s tail
//! calls `fused_st_hc_norm/down/up::run(cx, HEAD_TAP = 96)` and
//! `fused_st_collapse::run`, whose bodies address their slots off the `S_HC_*`
//! SID bases (64/128/192), so the 27..30 windows carry no operands and are
//! cleared here to stay provably empty (head-taps.md §7.8: filling them would
//! leave the taps reading layer pointers — a silent wrong-weight tap; a null
//! deref beats that). The actual head-tap binding — the `u64[97]` norm/down/up
//! banks with entry `[96] = cm.hc_head_*`, `A_KS_HEAD` (slot 138) = 10,
//! `A_CTR_HEAD` (139) and `A_GATE` (204) — lives in the `S_HC_*` windows and is
//! `fused_args_ffn.rs`'s job (PLAN §2 row 6, "u64[97] hc banks"); the kernels
//! are slices 14-16. What this half owns is that the buffers the taps chain
//! through match what it binds: `d_xn` (65 = 2176 `CO_XN`), `d_lo` (132 = 2112
//! `SS_X`), `d_gate` (204 = 2177 `CO_GATE`), `d_cur` (196 unused by the head
//! arm, = 2178 `CO_CUR` = 1282 `SM_X`).
//!
//! # 1344..1664 is PLE-owned: this builder writes NOTHING there
//!
//! PLAN-WAVE2.md §0 listed "`fused_args_head` and `fused_args_ple` both fill
//! 1344..1664" as an open defect and §1 freezes one-file-one-owner; the lead
//! decision is that `fused_args_ple::fill_fused_args_ple` owns windows
//! 21..25 (`PLE_RANGE` below, 1344..1664 inclusive-exclusive). All 23 operand
//! words and the gather window's 64 zeros are therefore deleted here.
//!
//! The deletion is only legal because the two fills agreed word for word. The
//! comparison (this file's `put` list vs `fused_args_ple`'s `ple_slot_values`,
//! 23/23 equal, in `PLE_SLOTS_READ` order):
//!
//! | word | head wrote | ple wrote | equal |
//! |---|---|---|---|
//! | 1408 | `device_ptr(cm.ple_key)` (u8 slice) | `cm_ple_key` | yes — the address is slice-independent |
//! | 1409 | `device_ptr(d_ple_emb)` | `d_ple_emb` | yes |
//! | 1410 | `device_ptr(d_ple_key)` | `d_ple_key` | yes |
//! | 1411 | `HC_DIM` = 10240 | `ple_key_m` (`PLE_HC_DIM`, assert-pinned 10240) | yes |
//! | 1412 | `HIDDEN` = 2560 | `ple_key_k` (2560) | yes |
//! | 1472 | `device_ptr(cm.ple_value)` | `cm_ple_value` | yes |
//! | 1473 | `device_ptr(d_ple_emb)` | `d_ple_emb` | yes |
//! | 1474 | `device_ptr(d_ple_val)` | `d_ple_val` | yes |
//! | 1475 | `HIDDEN` = 2560 | `ple_value_m` (2560) | yes |
//! | 1476 | `HIDDEN` = 2560 | `ple_value_k` (2560) | yes |
//! | 1536 | `device_ptr(d_ple_key)` | `d_ple_key` | yes |
//! | 1537 | `device_ptr(d_ple_val)` | `d_ple_val` | yes |
//! | 1538 | `device_ptr(d_res_hc)` | `d_res_hc` | yes |
//! | 1539 | `device_ptr(cm.ple_norm_key)` | `cm_ple_norm_key` | yes |
//! | 1540 | `device_ptr(cm.ple_norm_query)` | `cm_ple_norm_query` | yes |
//! | 1541 | `device_ptr(cm.ple_norm_conv)` | `cm_ple_norm_conv` | yes |
//! | 1542 | `device_ptr(d_ple_gated)` | `d_ple_gated` | yes |
//! | 1543 | `HIDDEN` = 2560 | `ple_gate_dim` (2560) | yes |
//! | 1600 | `device_ptr(d_ple_gated)` | `d_ple_gated` | yes |
//! | 1601 | `device_ptr(sess[0].ple)` | `d_sess_ple_hist` | yes **only for si = 0** — see below |
//! | 1602 | `device_ptr(cm.ple_conv)` | `cm_ple_conv` | yes |
//! | 1603 | `device_ptr(d_res_hc)` | `d_res_hc` | yes |
//! | 1604 | `HC_DIM` = 10240 | `ple_conv_dim` (10240) | yes |
//!
//! One caveat travels with the ownership transfer, for slice 8: 1601 is
//! session-bound. This builder baked `sess[0].ple` because the decode region
//! bakes `si = 0`; `PleFusedOperands.d_sess_ple_hist` is a plain field, so the
//! caller that builds it must keep passing `sess[0].ple` (or re-stamp per
//! session if a multi-session blob ever exists). Everything else is
//! layer/step-invariant. The 63 unwritten words of window 21 and the 41
//! unwritten words of each of 22..25 are zeroed by `fill_fused_args_ple`, which
//! is total over 1344..1664, so this file not touching them loses no clearing.
//!
//! # Entry points
//!
//! * `build_fused_args_head_static` — every operand that never moves: device
//!   pointers of buffers allocated once, and the baked geometry/scale constants.
//!   Called from `FusedArgs::build()` (fused_args.rs, the third builder call in
//!   the sequence attn -> ffn -> head), once per engine
//!   lifetime. Re-run it exactly when `mega_plan_sig` (native_engine.rs)
//!   would change, i.e. whenever a buffer moves.
//! * `stamp_fused_args_head_token` — the per-token words only, taken from the
//!   same host values `mega_regions_run` stages into the descriptor table today
//!   (native_engine.rs, `mega_stage_inputs`). Called from `FusedArgs::stamp_token()`
//!   (fused_args.rs:4372-4378) once per token; it touches no CUDA handle at all,
//!   because a per-token `device_ptr()` records a read event per call.
//!
//! # STATIC vs PER-TOKEN
//!
//! STATIC (`build_fused_args_head_static`; 19 operand words, all listed in
//! [`HEAD_STATIC_SLOTS`], plus the zero fills):
//!
//! ```text
//! 1280 lm_head (E4M3) 1281 lm_head_s (UE8M0) 1282 d_cur 1283 d_block_max_val
//! 1284 d_block_max_idx 1285 248320 1286 2560
//! 1292 d_pos_bank base (i32[rows][2]; the same value word 3211 carries)
//! 1984 d_block_max_val 1985 d_block_max_idx 1986 d_token 1987 31040
//! 2112 d_lo 2113 bits(0.25) 2114 320
//! 2176 d_xn 2177 d_gate 2178 d_cur 2179 2560
//! 0..64 zero (S_EMBED has no slots)
//! 1216..1280 zero (S_HEAD: gated off by `head_logits_armed()`, see below)
//! 1344..1664 NOT TOUCHED AT ALL (PLE-owned, slice 9)
//! 1728..1984 zero (S_HEAD_NORM/DOWN/UP/S_HEAD_COLLAPSE: program ids, the
//!              hc bodies read the S_HC_* bases 64/128/192 instead)
//! ```
//!
//! PER-TOKEN (`stamp_fused_args_head_token`; 5 words, all in `S_SAMPLE`):
//!
//! ```text
//! 1287 step (mega_step)     1288 last token (mega_last)   1289 seed (mega_seed)
//! 1290 bits(temperature)    1291 bits(penalty) = bits(0.0)  <- constant in serving
//! ```
//!
//! 1292 is in NEITHER list and sits in the STATIC half, deliberately. The packet
//! asks for the call, so here it is: word 1292 is a device ADDRESS, not a
//! per-round value. `d_pos_bank` is allocated once at boot
//! (`alloc_zeros::<i32>(&stream, PREFILL_CHUNK_MAX * 2)`, native_engine.rs:4293)
//! and every round refills THAT buffer in place (`memcpy_htod` into the same
//! `CudaSlice`, native_engine.rs:17020 and :18479; sub-slice writes at
//! prefill_plan.rs:769), so the base cannot go stale across a round and a static
//! home is the correct one — the packet's "a pointer that moves between rounds
//! must not sit in the static part" is satisfied by the pointer not moving, not
//! by moving the word. Putting it in `stamp` would instead (a) add a
//! `device_ptr()` read event to the per-token path, which that function's doc
//! forbids on purpose, and (b) stage the same pointer a second time next to the
//! one `FusedArgs::build` already takes (F2), while leaving the word unset for
//! every build that has not stamped yet — the C4 window W15-A refuses on.
//!
//! i.e. 40 bytes at byte offset 10296. `FusedArgs::upload` pushes the whole
//! 48 KiB, so no partial copy is needed; the window above is what a cheap
//! per-token copy would be limited to.
//!
//! # dt vs blob
//!
//! The descriptor table `dt` (built once by `build_mega`,
//! native_engine.rs:7915-8013) ALREADY carries every pointer this file stamps —
//! `d_tokpos` 0, `d_res_hc` 1, `d_cur` 2, `d_xn` 3, `d_lo` 4, `d_gate` 7,
//! `d_ple_emb` 41, `d_ple_key` 42, `d_ple_val` 43, `d_ple_gated` 44, `d_token`
//! 45, block maxima 46/47, `lm_head` 49, `lm_head_s` 50, the six PLE weights
//! 56..61, `sess[0].ple` 71 — and it already carries the five sampler scalars
//! (`samp_u32` = 72 = `[step, last, seed, 0]`, `samp_f32` = 73 =
//! `[temperature, penalty, 0, 0]`, which is how the pre-fusion `s_head_sample`
//! read them: fused_st_sample.rs:223-236 is the dt fallback this mirrors). So where dt already has the value,
//! dt is the better home: it is one 808-byte table for the whole program, it is
//! already step-invariant inside the captured region, and re-reading a pointer
//! through it costs nothing. The blob is only *required* for what dt lacks: the
//! per-launch geometry that the eager path passes as launch arguments and
//! `build_mega` never stores (vocab/dim/nb/320 and the 0.25 SiLU scale — six
//! words now that the PLE geometry belongs to `fused_args_ple`). Those 6 words
//! are the blob's irreplaceable content here.
//!
//! This file therefore does not change where truth lives: it fills the slots the
//! ports declare, in the one place a fused stage can read them, and its debug
//! build asserts slot-by-slot equality against `dt` so the two staging points
//! cannot drift (`check_head_blob_against_dt`). There is no second route to
//! switch back to: the blob is the sampler's only served home. The all-zero-word
//! arm at `fused_st_sample.rs:396-400`, which re-reads `dt[MG_D_SAMP_U32]` /
//! `dt[MG_D_SAMP_F32]` (the pre-fusion eager pair) whenever the five words are
//! zero, is a defect for row `D-SAMPLE` to delete — not an end state to aim at,
//! and not something this builder may keep arming. From the host side the fix is
//! total: NOTHING in this file writes 1287..1291 any more (see the S_SAMPLE
//! section), so the sentinel that selects that arm is never produced here, and
//! `stamp` runs before every upload.
//!
//! # Position: read device-side, never a blob word
//!
//! `mega_regions_run` writes `[tok, pos, pos+1, 0]` into pinned `pos_stage` and
//! H2Ds it to `d_tokpos` before every replay (native_engine.rs:8803-8810); the
//! PLE trigram goes to `mb.ple_ctx` the same way (:8822-8823). Both buffers are
//! reached through `dt`, so:
//!
//! * `S_EMBED` reads the token id via `dt[MG_D_TOKPOS]` (fused_st_embed.rs:67)
//!   and `S_PLE_GATHER` the n-gram context via `dt[MG_D_PLE_CTX]`
//!   (fused_st_ple_gather.rs:120) — neither owns a slot, so neither is stamped.
//! * `S_QSA_PREP` takes `A_DPOS` = slot 775 = `d_tokpos + 4` (i.e. `&d_tokpos[1]`,
//!   fused_st_qsa_prep.rs:36-37) and `S_ATTN_PART`/`S_ATTN_MERGE` read
//!   `d_tokpos[2]` (n_pos) straight out of `dt`
//!   (fused_st_attn_part.rs:118-120, fused_st_attn_merge.rs:58-59), exactly as
//!   PROGRAM-ORDER.md §6 records ("position is read device-side as
//!   `d_tokpos[1]`/`[2]`... the fused launch takes `dt` only").
//!
//! Slot 775 is a POINTER, so it is static; the position VALUE is refreshed by
//! the `d_tokpos` copy that stays in `mega_regions_run`. Conclusion: no blob word
//! in this half carries the token id or the position, and `stamp` rewrites only
//! 1287..1291 — the token/pos/ple_ctx staging (three 16-byte pinned H2Ds) is not
//! replaced by anything here and must survive the fusion.
//!
//! Word 1292 (`SM_POSBANK`, W15-B) is the rule's shape, not an exception to it:
//! it carries the `d_pos_bank` BASE — an address, so static — while the position
//! VALUES it points at keep arriving by the same device-side H2D. What changes
//! is who reads them: with one shared `A_STEP` (word 1287) every live row of a
//! multi-row round keyed its Gumbel draw on the same number; row W15-A keys each
//! row on `posb[2 * row]` off this base instead.
//!
//! # S_HEAD (19) is dead on serving — gated by `head_logits_armed()`
//!
//! `S_HEAD` is the port of `lm_head_logits_fp8` (main.rs:2353), the FULL-vocab
//! logits write used by the eager/advanced tail (native_engine.rs:4224-4226), the
//! `AKS_STEP_DEBUG` dump (:4200-4203) and the spec-anchor fallback (:6387-6390).
//! Serving sets `AKS_MEGA=1` (docs/SERVING-DEFAULTS-AUDIT.md:141-155), so the
//! decode region's head tail is `s_head_sample` -> `lm_head_reduce`, i.e.
//! `S_SAMPLE` + `S_LM_REDUCE`: the logits never leave the device and only the
//! per-block maxima do. PROGRAM-ORDER.md §4 says the stage "must **not** be
//! wired", and `fused_decode` indeed never calls it (the tail calls
//! `fused_st_hc_norm/down/up::run(cx, HEAD_TAP)` and `fused_st_collapse` —
//! fused.rs:350-369; `fused_st_head::run` is in NO interval — see that call
//! site before wiring anything). Zeroing rather than filling is the safe choice: a
//! zeroed `A_W` makes an accidental wiring fail as a null dereference in the
//! stage that owns the window instead of silently reading the live FP8 head and
//! writing 993 KB of logits nobody consumes.
//!
//! Slice 44 priced exactly what that accidental wiring costs, and it is now an
//! explicit gate rather than a comment: [`head_logits_armed`] is a compile-time
//! `const bool` that is FALSE in every build this crate ships, so the arm
//! cannot "silently run in serving" even if someone adds the launch site.
//! Leaving it armed would cost, per decode token,
//! `HEAD_LOGITS_READ_BYTES` = VOCAB x HIDDEN x 1 B (E4M3) = **635,699,200 B
//! read** plus `HEAD_LOGITS_WRITE_BYTES` = VOCAB x 4 B (f32 logits) = **993,280
//! B written** = 636,692,480 B/token of DRAM nobody consumes — on top of the
//! frozen 2.6685 ms DRAM floor for the whole rest of the token (PLAN-WAVE2 §0:
//! the 993 KB alone is ~20x the whole 48 KiB blob). With the gate false this
//! file binds NOTHING for id 19: the six operand words 1216 `cm.lm_head`,
//! 1217 `cm.lm_head_s`, 1218 `d_cur` (eager — the spec call site passes
//! `b.cur`, a different buffer, so a spec run needs its own blob), 1219
//! `d_logits`, 1220 `VOCAB`, 1221 `HIDDEN` (all static, none per-token, plan
//! in fused_st_head.rs:22-31, 62-68) are the oracle's job, and flipping
//! `HEAD_LOGITS_ARMED` to true makes this builder *refuse* (`build_fused_args_
//! head_static` bails) until those six words are actually bound somewhere.
//!
//! # Wiring seam (who calls this, and the mismatches the lead must close)
//!
//! `mod fused_args_head;` is declared at the crate root (lib.rs:60) and
//! `FusedArgs` calls both entry points on the frozen CONTRACT.md shapes:
//! `build(&self, model)` forwards the blob to
//! `model.build_fused_args_head_static(blob)` and `stamp_token(&self, model)`
//! (fused_args.rs:4372-4378) forwards to `model.stamp_fused_args_head_token(blob)`.
//! The entry points stay `impl NativeModel` because `NativeEngine` is only the
//! actor handle and cannot see a single buffer; only `NativeModel` owns them.
//! Seams OUTSIDE this file: 0 and 3 remain; 1 and 2 have LANDED, and this
//! note previously stated them as open defects — a wrong answer about the
//! served tree — so they are re-anchored to the wiring that exists:
//!
//! 0. **The PLE window has exactly one producer, `fused_args_ple::fill_fused_args_ple`.**
//!    It is reached through the base-operand hook, not by a call from this file:
//!    `install_fused_base_operands` is now called by
//!    `native_engine.rs::install_fused_operands`, which builds `ops` from the same
//!    `cm`/`d_*`/`sess[0]` buffers this builder reads. Before that call landed
//!    (pre-WE-F4) this builder had already stopped writing 1344..1664, so the
//!    window stayed at the step-(1) `fill(0)` value and each PLE port refused at
//!    its own REFUSE-IF-ZERO guard (`fused_st_ple_key.rs:170`,
//!    `fused_st_ple_value.rs:181`, `fused_st_ple_gate.rs:205`,
//!    `fused_st_ple_conv.rs:190`) — a silent missing addition, NOT the null deref
//!    this note previously predicted, because each port's poison target was itself
//!    a zero slot. Order still does not matter: the windows are disjoint.
//! 1. LANDED: `fused_args.rs` sizes the blob at `BLOB_WORDS = D_MAX *
//!    ARG_STRIDE = 6144` (fused_args.rs:349; const-pinned to 6144 at
//!    :568-569), so the `blob.len() == 6144` demand both entry points make
//!    is met at boot — the resize this bullet used to demand IS the code on
//!    disk, and `FusedArgs::build` no longer fails here for length.
//! 2. LANDED: `native_engine.rs` calls the contract shapes only.
//!    `FusedArgs::new(&stream, LAYERS)` (:14667); the boot build + the
//!    single static upload in `fused_args_build` — `args.build(model)`
//!    (:13441; inside `FusedArgs::build`, fused_args.rs:4012, the head
//!    builder runs third, attn :4048 -> ffn :4050 -> head :4053) then
//!    `args.upload(&model.stream)` (:13484); and per token
//!    `fused_args_token` (:14455) runs `fd.args.stamp_token(model)`
//!    (:14466; head half forwarded at fused_args.rs:4378) ->
//!    `fd.args.upload(stream)` (:14476) -> launch. The old
//!    `build(model, done, grp, epoch)` / 6-argument
//!    `stamp_token(tok, pos, step, last, seed, temp)` seam is gone, so no
//!    route described here offers anything but the fused path (F6).
//! 3. `stamp` reads `mega_step/mega_last/mega_seed/mega_temp` off the model, so
//!    the per-token sequence must be: update those fields -> `stamp_token` ->
//!    `upload` -> launch, and `build_fused_args_head_static` runs once, after
//!    `build_mega` and both attn/ffn install hooks.

use crate::native_engine::NativeModel;
use crate::native_engine::{HC_DIM, HIDDEN, VOCAB};
use anyhow::Context;

// ---------------------------------------------------------------------------
// Mirrored ABI: rustgpu is a separate workspace, so the ids and the stride are
// duplicated here and asserted rather than imported (same rule `build_mega`
// follows for MG_D_*). `S_MAX = 37` / `D_MAX = 96` / blob 6144 are the frozen
// CONTRACT.md numbers; fused.rs itself still declares `S_MAX = 36` (slice 2
// lands `S_QUANT_SHARED = 36`, `S_MAX = 37`), and that drift is asserted here
// against the CONTRACT value on purpose: when fused.rs catches up, the mirrored
// constant already agrees with it.
// ---------------------------------------------------------------------------
/// u64 slots per stage (`ARG_STRIDE`, fused.rs:131).
const ARG_STRIDE: usize = 64;
/// Highest base stage id + 1 (`S_MAX`, CONTRACT.md; fused.rs awaits slice 2).
const S_MAX: usize = 37;
/// Drafter id bound + blob capacity in stages (`D_MAX`, CONTRACT.md: the blob
/// is `D_MAX * ARG_STRIDE`, base ids `0..S_MAX`, drafter windows `64..D_MAX`).
const D_MAX: usize = 96;
/// Blob length in u64 words: 96 * 64 = 6144. `fused_args.rs` agrees: its
/// `BLOB_WORDS = D_MAX * ARG_STRIDE` is the same product (fused_args.rs:349)
/// and a const assert pins it to 6144 (:568-569).
const BLOB_U64: usize = D_MAX * ARG_STRIDE;

const S_EMBED: usize = 0;
const S_HEAD: usize = 19;
const S_SAMPLE: usize = 20;
/// Windows 21..25 (1344..1664) belong to `fused_args_ple`, not here: no id in
/// this range may ever reach `put`/`get`/`clear`.
const PLE_ID_LO: usize = 21;
const PLE_ID_HI: usize = 25;
/// Program/barrier ids of the head taps: their windows stay EMPTY; the bodies
/// read the `S_HC_*` bases instead (head-taps.md §3).
const S_HEAD_NORM: usize = 27;
const S_HEAD_DOWN: usize = 28;
const S_HEAD_UP: usize = 29;
const S_HEAD_COLLAPSE: usize = 30;
const S_LM_REDUCE: usize = 31;
const S_SILU_SCALE: usize = 33;
const S_COLLAPSE: usize = 34;

/// The flat blob range this builder must never read or write, and the drafter
/// region it must never address (`DRAFT-ORDER`/CONTRACT: base ids `0..S_MAX`,
/// drafter windows `64..D_MAX`). `slot()` enforces both.
const PLE_RANGE: std::ops::Range<usize> = PLE_ID_LO * ARG_STRIDE..(PLE_ID_HI + 1) * ARG_STRIDE;
/// Lowest drafter stage id. A base builder has no business addressing it.
const DRAFT_ID_LO: usize = 64;
/// The head-tap weight banks are `u64[97]` with the head tap at index 96
/// (head-taps.md §2/§3); they live in the `S_HC_*` windows, so 97 words cannot
/// fit one 64-word window — proof they are not this file's to write.
const HC_BANK_WORDS: usize = 97;
const HC_BANK_TAP_INDEX: usize = 96;
/// Frozen base boundary count (PLAN-WAVE2 §1). `S_LM_REDUCE`'s four words are
/// the operands of the last base stage of that 973-boundary program.
const BASE_N_BOUND: usize =
    crate::fused_profile::n_bound_decode(crate::fused_profile::LAYERS) as usize;
/// K09 — the router's barrier parameterisation, the triple
/// `(base, k, n_bound_total)`.
///
/// `fused_st_moe_router::run` prices its OWN two internal barriers per layer
/// (`ROUTER_INTERNAL = 2`, so `ROUTER_B_TOTAL = 2 * 48 = 96`, billed into the
/// SAME monotone `done[0]` stream as the lead's 877 `b!()` calls) out of the
/// blob word `A_NBOUND` = `S_MOE_ROUTER * ARG_STRIDE + 3` = slot **1027**:
///
/// ```text
/// base        = epoch_at_entry * n_bound_total   fused_st_moe_router.rs:397
///                                                (lead copy: fused.rs:536)
/// k_global(j) = k_base + j,  j = 1..=2           k_base = the lead's RUNNING k
/// target(j)   = (base + k_global(j)) * FUSED_INC FUSED_INC = 376 / 8 = 47
/// ```
///
/// `n_bound_total` is the count THIS launch executes, not the base program's.
/// A composed draft+decode launch (`base = epoch * 1055`, draft leg `k = 1..=82`,
/// decode leg `k = 83..=1055`, COMPOSE.md §2.3 item 2 and §2.4) that enters with
/// the router still pricing off `973` mis-targets its first internal interval
/// (absolute `k = 82 + 16`) against a counter value the stream can never reach:
/// a HANG on replay 2 at 376 resident CTAs, invisible to a bit diff. So the
/// composed total is a SECOND value with its own word — the base entry's
/// `A_NBOUND` stays 973 (`fused_args.rs:1849`, `fused_args_ffn.rs:1230`,
/// `fused_args_moe.rs:1052`) and `A_NBOUND_COMPOSED` lands in the unallocated
/// padding window below. 1055 is DERIVED here, never written as a literal
/// (COMPOSE.md §2.3 rule 1: sum the two existing device authorities).
///
/// K07 LANDED THE OTHER ARM (plan7 batch 1, patch 40). COMPOSE.md §7's closing
/// directive — "name the composed total explicitly and pass `(base, k,
/// n_bound_total)` into the router as parameters" — is what executes today:
/// `fused_st_moe_router::run` takes a FOURTH argument, the LAUNCH's total, and
/// reads `A_NBOUND` only when it arrives as 0, which is the standalone base
/// entry. So the two-value-slot hazard this paragraph names is resolved without
/// allocating anything: `A_NBOUND` keeps meaning 973 to exactly one reader, and
/// `A_NBOUND_COMPOSED` stays unallocated — `COMPOSED_WORD_WINDOW` below remains
/// a window nobody writes and `fused_args.rs`'s W02 reserve scan keeps refusing
/// anything stamped into ids 37..63. That is deliberate: allocating the word
/// needs `UNALLOCATED_FIRST_WORD`/`UNALLOCATED_WORDS`/`win_hi(S_QUANT_SHARED)`
/// and the unified slot-map band moved in ONE change (a K06-owned ledger), and a
/// launch parameter needs none of it. The word becomes MANDATORY again only if
/// COMPOSE.md §3.3's Option B / F-e degrade path is taken, because then the
/// prefix and the total have to cross two entries and a tenth argument does not
/// exist (§2.3 item 1). Do not "tidy" this comment by stamping the word.
const DRAFT_N_BOUND: usize =
    crate::fused_profile::n_bound_draft(crate::fused_profile::DRAFT_LAYERS) as usize;
const N_BOUND_TOTAL_COMPOSED: usize = BASE_N_BOUND + DRAFT_N_BOUND;
/// The router's two internal barriers per layer, and their round total: the
/// 96 that ride inside the base 973 and therefore inside the composed total too.
const ROUTER_INTERNAL: usize = crate::fused_profile::ROUTER_INTERNAL as usize;
const ROUTER_B_TOTAL: usize = ROUTER_INTERNAL * crate::fused_profile::LAYERS as usize;
/// Arrivals folded into one published bump per boundary (`FUSED_INC`, fused.rs:56).
const ROUTER_FUSED_INC: u64 = crate::fused_profile::FUSED_INC as u64;
/// Where a composed launch's `n_bound_total` word would go: ids `S_MAX(37) ..
/// DRAFT_ID_LO(64)` = slots `2368..4096`, which since WAVE11-P1 is the PREFILL
/// BAND and NOT padding (`fused.rs:1079-1105` `P_EMBED = 37 .. P_MOE_SHDOWN = 63`,
/// WAVE13 §1.3); window 37 already has a producer (`fused_args_embed.rs:183-186`
/// writes 2368..2371). What the band leaves unclaimed is the reserve
/// `fused_args.rs` polices, and its W02 scan no longer refuses the whole band —
/// it skips every word with a declared prefill producer (`word_has_prefill_producer`,
/// fused_args.rs:976-978) and demands zero only of the rest (:980-991). This
/// builder writes NOTHING in the band either way: `slot()` rejects every id
/// `>= S_MAX`, the head half owns no word in it, and 1024..1028 stays
/// `S_MOE_ROUTER`'s window.
const COMPOSED_WORD_WINDOW: std::ops::Range<usize> = S_MAX * ARG_STRIDE..DRAFT_ID_LO * ARG_STRIDE;

// The triple is pinned to the two existing authorities, so composition cannot
// invent a third number and the base entry cannot be edited to 1055.
const _: () = assert!(
    BASE_N_BOUND == crate::fused_profile::N_BOUND as usize,
    "the head half's copy of the base boundary count must be the profile's own"
);
const _: () = assert!(
    DRAFT_N_BOUND
        == crate::dflash2_runtime::n_bound_draft_host(crate::fused_profile::DRAFT_LAYERS) as usize,
    "the composed total's draft leg must be the number the draft launch carries"
);
const _: () = assert!(
    N_BOUND_TOTAL_COMPOSED == BASE_N_BOUND + DRAFT_N_BOUND && N_BOUND_TOTAL_COMPOSED > BASE_N_BOUND
);
const _: () = assert!(
    ROUTER_INTERNAL == 0 && ROUTER_B_TOTAL == 0 && ROUTER_B_TOTAL < BASE_N_BOUND,
    "the router's internal boundaries are consolidated under M1"
);
const _: () = assert!(
    ROUTER_FUSED_INC == 47,
    "a smaller grid changes the barrier arithmetic"
);
const _: () = assert!(COMPOSED_WORD_WINDOW.start == 2368 && COMPOSED_WORD_WINDOW.end == 4096);

// W06 — read-site census for the two `n_bound` words (re-verified at HEAD
// 2780b47, anchored on literals; COMPOSE.md 2.3 items 2-3 and 2.4).
//
// `A_NBOUND` (slot 1027 = `S_MOE_ROUTER * ARG_STRIDE + 3`) — the BASE entry,
// 973, never edited to 1055:
//   * SOLE device reader: `fused_st_moe_router.rs::run` — `let n_bound =
//     cx.a64(A_NBOUND);` — feeding BOTH internal `boundary(..., j, n_bound)`
//     calls (j = 1 at :724, j = 2 at :739). The lead's own copy in `fused.rs`
//     prices the base launch off the `n_bound` ARGUMENT, same value.
//   * Host value-reads (mirror check / tests only): `fused_args.rs`
//     `check_frozen_map` (`blob[A_NBOUND] == crate::fused_args_ffn::FUSED_N_BOUND`,
//     priced only when `self.n_bound == N_BOUND_DECODE_48`);
//     `fused_args_moe.rs` tests (`a[router::A_NBOUND]` vs literal 973, and vs
//     `FUSED_N_BOUND`); `fused_args_ffn.rs` test (the word vs its own bake).
//   * Writers (last wins — NOT readers): `fused_args_ffn.rs` and
//     `fused_args_moe.rs` bake `router::A_NBOUND, FUSED_N_BOUND`; then
//     `fused_args.rs` stores `self.n_bound as u64` (`n_bound_decode(48)`).
//     This file asserts the words exist but writes NOTHING into them.
// `A_NBOUND_COMPOSED` — the COMPOSED entry, to carry 1055: ZERO readers and
// ZERO writers in code today — a planned word, not a slot symbol; allocation
// into `COMPOSED_WORD_WINDOW` and the router's retarget are S5's (COMPOSE.md
// S5 row). What this file CAN pin is the value that word must carry, derived
// from the same two existing authorities, never as a third literal.
// K07 UPDATE: the router's retarget LANDED (patch 40 —
// `run(cx, l, k_base, n_bound_total)`), and it landed as §7's parameter route
// rather than as this word. The census sentence above therefore stays TRUE
// (ZERO readers, ZERO writers) for a NEW reason: the word is not needed any
// more. Nobody should allocate it to make this comment match a plan; allocate
// it only if F-e / Option B forces the blob channel (§3.3). The
// `COMPOSED_WORD_WINDOW` pin below is unchanged and still refuses a writer.
const _: () = assert!(
    crate::fused_args_ffn::FUSED_N_BOUND == BASE_N_BOUND as u64,
    "the base entry: the FFN half's baked word IS the profile's 973, one authority"
);
// K04's `router_intervals_nested` closes every layer's two internal boundaries
// inside its own 20-boundary block and layer 47's at-or-below the base 973. In
// the composed stream the SAME 96 bill inside the decode leg shifted by the
// draft's 82, so layer 47's last router target stays at-or-below the composed
// total: the epoch flips exactly once, at k == N_BOUND_TOTAL_COMPOSED.
const _: () = assert!(
    DRAFT_N_BOUND as u64
        + crate::fused_args_ffn::fused_router_k_base(crate::fused_profile::LAYERS as u64 - 1)
        + ROUTER_INTERNAL as u64
        <= N_BOUND_TOTAL_COMPOSED as u64,
    "the 96 router internals bill INSIDE the composed stream, never past the total"
);
/// The four barrier counter words (`A_DONE/A_GRP/A_EPOCH/A_NBOUND`, stage 16 =
/// `S_MOE_ROUTER`, owned by `fused_args.rs`): zeroed once, NEVER reset, and
/// never addressed by anything in this file.
const COUNTER_WORDS: [usize; 4] = [
    16 * ARG_STRIDE,
    16 * ARG_STRIDE + 1,
    16 * ARG_STRIDE + 2,
    16 * ARG_STRIDE + 3,
];
const _: () = assert!(COUNTER_WORDS[0] == 1024 && COUNTER_WORDS[3] == 1027);

/// `d_lo`'s width, i.e. the head-down out / head-up in dimension the eager tail
/// passes as `m320` (native_engine.rs:8932-8936). `HC_LR` is private there, so
/// the value is restated and asserted against `d_lo`'s real length.
const HC_LR: usize = 320;
/// Sample/reduce block count: one CTA per 8 vocab rows (fused_st_sample.rs:81).
const NB: usize = VOCAB / 8;
/// The head tail's SiLU scale, `s25` at native_engine.rs:8931.
const SILU_SCALE_BITS: u64 = 0.25f32.to_bits() as u64;

// Slot offsets inside each window, named exactly as in the stage files.
// (The PLE stages' slot names are gone with the 1344..1664 overlap: they live
// in `fused_args_ple` as `PLE_SLOTS_READ`.)
const SM_W: usize = 0;
const SM_S: usize = 1;
const SM_X: usize = 2;
const SM_BMAXV: usize = 3;
const SM_BMAXI: usize = 4;
const SM_VOCAB: usize = 5;
const SM_DIM: usize = 6;
const SM_STEP: usize = 7;
const SM_LAST: usize = 8;
const SM_SEED: usize = 9;
const SM_TEMP: usize = 10;
const SM_PENALTY: usize = 11;
/// Word 1292 — the `d_pos_bank` base, `i32[rows][2]` with word `2 * row` = that
/// row's absolute position. The served fused sampler keys its PER-ROW Gumbel
/// draw on it (row W15-A, `fused_st_sample.rs` `BASE + 12`); before this word
/// existed the consumer read a null and `rc_sample_rows` trapped (WAVE14
/// G-RCSAMPLE NEEDS-LEAD b). NOT a fifth sampler scalar: it is a static device
/// address, the same value word 3211 carries (`put(blob, P_QSA_PREP,
/// PP_POSBANK, ops.pos_bank)`, fused_args_qsa.rs:2330, whose input is
/// `model.d_pos_bank.device_ptr(&stream).0`, native_engine.rs:17658) — one
/// staging per pointer (F2/F3), no re-derived expression.
const SM_POSBANK: usize = 12;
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
const HD_W: usize = 0;
const HD_DIM: usize = 5;

// Geometry invariants: a wrong baked shape is a silent wrong answer, so it is
// checked at compile time where the compiler can see it.
const _: () = assert!(ARG_STRIDE == 64 && S_MAX == 37 && D_MAX == 96);
const _: () = assert!(BLOB_U64 == 6144);
const _: () = assert!(S_MAX * ARG_STRIDE == 2368, "base half ends at 2368");
const _: () = assert!(D_MAX * ARG_STRIDE == BLOB_U64);
const _: () = assert!(HIDDEN == 2560 && HC_DIM == 10240);
const _: () = assert!(VOCAB == 248320 && VOCAB.is_multiple_of(8) && NB == 31040 && crate::fused_profile::FUSED_CTAS == 376);
const _: () = assert!(S_COLLAPSE < S_MAX && S_COLLAPSE * ARG_STRIDE + CO_DIM < BLOB_U64);
const _: () = assert!(S_SAMPLE * ARG_STRIDE + SM_PENALTY < BLOB_U64);
// The five sampler words are exactly absolute slots 1287..=1291, the numbers
// `fused_st_sample.rs:99-103` reads (its BASE is 20 * 64).
const _: () = assert!(S_SAMPLE * ARG_STRIDE + SM_STEP == 1287);
const _: () = assert!(S_SAMPLE * ARG_STRIDE + SM_PENALTY == 1291);
const _: () = assert!(SM_PENALTY - SM_STEP == 4);

// ---- Head scale port, pinned as a DESCRIPTOR WORD INDEX (native MXFP8 only).
pub(crate) const HEAD_A_LM_HEAD_S: usize = S_SAMPLE * ARG_STRIDE + SM_S;
const _: () = assert!(HEAD_A_LM_HEAD_S == 1281, "S_SAMPLE scale port is word 1281");
const _: () = assert!(HEAD_A_LM_HEAD_S - S_SAMPLE * ARG_STRIDE == SM_S);
const _: () = assert!(HEAD_A_LM_HEAD_S - S_SAMPLE * ARG_STRIDE < ARG_STRIDE,
    "the head stamp stays inside stage 20's own window");
// Word 1292 is the positions-bank base the sampler reads at `BASE + 12`.
const _: () = assert!(S_SAMPLE * ARG_STRIDE + SM_POSBANK == 1292);
const _: () = assert!(SM_POSBANK - SM_PENALTY == 1);

const _: () = assert!(HC_BANK_WORDS == HC_BANK_TAP_INDEX + 1);
// A 97-word bank cannot live inside one 64-word window, so the head-tap banks
// are structurally NOT this file's to write (they are in S_HC_* 64/128/192).
const _: () = assert!(HC_BANK_WORDS > ARG_STRIDE);
const _: () = assert!(BASE_N_BOUND == crate::fused_profile::N_BOUND as usize && BASE_N_BOUND == 195);
const _: () = assert!(
    S_MAX <= DRAFT_ID_LO,
    "base ids must stay below the drafter ids"
);
const _: () = assert!(PLE_RANGE.start == 1344 && PLE_RANGE.end == 1664);

/// The complete static write ledger of this builder: every `(sid, n)` word
/// `build_fused_args_head_static` stores besides its zero fills. It is the
/// machine-readable form of "which words I now own" for the lead, and the
/// compile-time proof that none of them is a PLE word or a drafter window.
const HEAD_STATIC_SLOTS: [(usize, usize); 19] = [
    (S_SAMPLE, SM_W),
    (S_SAMPLE, SM_S),
    (S_SAMPLE, SM_X),
    (S_SAMPLE, SM_BMAXV),
    (S_SAMPLE, SM_BMAXI),
    (S_SAMPLE, SM_VOCAB),
    (S_SAMPLE, SM_DIM),
    // 1292: the positions-bank base. In the STATIC ledger, not in
    // `HEAD_TOKEN_SLOTS` — see the `SM_POSBANK` note and the STATIC vs PER-TOKEN
    // section of the header for why a pointer that never moves belongs here.
    (S_SAMPLE, SM_POSBANK),
    (S_LM_REDUCE, LR_VALS),
    (S_LM_REDUCE, LR_IDX),
    (S_LM_REDUCE, LR_OUT),
    (S_LM_REDUCE, LR_N),
    (S_SILU_SCALE, SS_X),
    (S_SILU_SCALE, SS_SCALE),
    (S_SILU_SCALE, SS_DIM),
    (S_COLLAPSE, CO_XN),
    (S_COLLAPSE, CO_GATE),
    (S_COLLAPSE, CO_CUR),
    (S_COLLAPSE, CO_DIM),
];
/// The five per-token words `stamp_fused_args_head_token` owns (1287..1291).
const HEAD_TOKEN_SLOTS: [(usize, usize); 5] = [
    (S_SAMPLE, SM_STEP),
    (S_SAMPLE, SM_LAST),
    (S_SAMPLE, SM_SEED),
    (S_SAMPLE, SM_TEMP),
    (S_SAMPLE, SM_PENALTY),
];
/// Whose whole windows this builder zeroes: S_EMBED (no slots), the gated
/// S_HEAD, and the four empty head-tap program ids. No PLE id is in it.
///
/// This is the SINGLE authority for `P_HEAD`'s row in the owner table:
/// `fused_args.rs`'s `every_base_window_has_exactly_one_producer` compares
/// `windows_of(P_HEAD)` to this list, so the ledger and the builder that zeroes
/// the windows cannot drift. Do not add a `HEAD_OWNED_SIDS` twin next to it —
/// that would be a third list able to disagree with both.
pub(crate) const HEAD_CLEARED_IDS: [usize; 6] = [
    S_EMBED,
    S_HEAD,
    S_HEAD_NORM,
    S_HEAD_DOWN,
    S_HEAD_UP,
    S_HEAD_COLLAPSE,
];

/// Flat blob index of a `(sid, n)` pair, with the two ownership fences of this
/// builder spelled as one compile-time check: no PLE word (1344..1664, slice 9)
/// and no drafter window (id >= 64, slice 37).
const fn owned_index(sid: usize, n: usize) -> usize {
    let i = slot(sid, n);
    assert!(
        i < PLE_RANGE.start || i >= PLE_RANGE.end,
        "this builder writes a word inside the PLE-owned range 1344..1664"
    );
    assert!(sid < DRAFT_ID_LO, "a drafter id reached slot()");
    i
}

const _: () = {
    let mut i = 0;
    while i < HEAD_STATIC_SLOTS.len() {
        let (sid, n) = HEAD_STATIC_SLOTS[i];
        assert!(owned_index(sid, n) < BLOB_U64);
        i += 1;
    }
    i = 0;
    while i < HEAD_TOKEN_SLOTS.len() {
        let (sid, n) = HEAD_TOKEN_SLOTS[i];
        assert!(owned_index(sid, n) < BLOB_U64);
        i += 1;
    }
    i = 0;
    while i < HEAD_CLEARED_IDS.len() {
        let sid = HEAD_CLEARED_IDS[i];
        assert!(sid < DRAFT_ID_LO, "a drafter id reached clear()");
        assert!(
            (sid + 1) * ARG_STRIDE <= PLE_RANGE.start || sid * ARG_STRIDE >= PLE_RANGE.end,
            "a cleared window overlaps the PLE-owned range"
        );
        i += 1;
    }
};

/// Absolute index of slot `n` in stage `sid`'s window. The asserts are the
/// `[SID*64, SID*64+64)` contract of fused.rs (STAGE CONTRACT, "each stage owns
/// a disjoint 64-slot block") spelled out; a stage that
/// wrote outside its window would overwrite another stage's operands, and the
/// windows here are non-contiguous, so the check is per access, not per loop.
const fn slot(sid: usize, n: usize) -> usize {
    assert!(sid < S_MAX, "stage id past S_MAX");
    // Slice 37 (cert/host-windows-27-30.md): this is a BASE builder, so a
    // drafter id (>= DRAFT_ID_LO = 64) is never legal here, even though the
    // blob is long enough to hold one. Redundant with the check above while
    // S_MAX(37) <= DRAFT_ID_LO(64), and kept as its own assertion so the two
    // facts cannot drift when S_MAX grows.
    assert!(
        sid < DRAFT_ID_LO,
        "a drafter id was passed to a base builder's slot()"
    );
    assert!(n < ARG_STRIDE, "slot index past ARG_STRIDE");
    sid * ARG_STRIDE + n
}

/// The window `sid` owns.
fn window(sid: usize) -> std::ops::Range<usize> {
    slot(sid, 0)..slot(sid, 0) + ARG_STRIDE
}

#[inline]
fn put(blob: &mut [u64], sid: usize, n: usize, v: u64) {
    let i = slot(sid, n);
    assert!(
        i < blob.len(),
        "slot {i} is past the {}-word blob",
        blob.len()
    );
    assert!(
        !PLE_RANGE.contains(&i),
        "fused_args_head must not write PLE-owned word {i} (1344..1664 belongs to fused_args_ple)"
    );
    blob[i] = v;
}

#[inline]
fn get(blob: &[u64], sid: usize, n: usize) -> u64 {
    let i = slot(sid, n);
    assert!(
        i < blob.len(),
        "slot {i} is past the {}-word blob",
        blob.len()
    );
    assert!(
        !PLE_RANGE.contains(&i),
        "fused_args_head must not read PLE-owned word {i} either (single-owner rule)"
    );
    blob[i]
}

/// Zero one stage's whole window (stages with no host operands, and the gated
/// `S_HEAD`).
fn clear(blob: &mut [u64], sid: usize) {
    let w = window(sid);
    assert_eq!(w.end - w.start, ARG_STRIDE);
    assert!(w.end <= blob.len());
    assert!(
        w.end <= PLE_RANGE.start || w.start >= PLE_RANGE.end,
        "clear() would zero the PLE-owned window of stage {sid}"
    );
    blob[w].fill(0u64);
}

/// The five per-token sampler words, pure (unit-tested): step, last, seed, raw
/// temperature bits, penalty. The penalty is the constant `0.0` bits — serving
/// has no host-side previous-token penalty (`samp_f32[1]` is the same 0.0),
/// but it is written every token so the stamp stays the single staging point.
fn sampler_words(step: u32, last: u32, seed: u32, temp_bits: u32) -> [u64; 5] {
    [
        u64::from(step),
        u64::from(last),
        u64::from(seed),
        u64::from(temp_bits),
        0.0f32.to_bits() as u64,
    ]
}

/// Write the five sampler words to absolute slots 1287..=1291. Plain stores:
/// `stamp_fused_args_head_token` is idempotent (same inputs -> same words, no
/// accumulation anywhere) and touches nothing else — it never writes a counter
/// (`done`/`grp`/`epoch` are owned by `fused_args.rs`, mirrored in stage 16's
/// window at 1024..1028, which no function in this file may address), because
/// the CONTRACT freezes "counters are zeroed once and NEVER reset".
fn put_sampler_words(blob: &mut [u64], words: [u64; 5]) {
    // Counter-safe by construction, and re-asserted per call: the five stores
    // land in 1287..=1291 only, which is neither the counter block
    // (1024..1028, fused_args.rs's `A_DONE/A_GRP/A_EPOCH/A_NBOUND`) nor the
    // PLE range. `debug_assert`s, so the per-token path pays nothing.
    for (n, w) in words.iter().enumerate() {
        let i = owned_index(S_SAMPLE, SM_STEP + n);
        debug_assert!(
            !COUNTER_WORDS.contains(&i),
            "stamp reached a counter word {i}"
        );
        debug_assert!(!PLE_RANGE.contains(&i));
        put(blob, S_SAMPLE, SM_STEP + n, *w);
    }
}

impl NativeModel {
    /// Fill every never-moving operand of the head half: pointers to buffers
    /// allocated once for the life of the model, plus the baked geometry.
    /// Host-side only — `FusedArgs::upload()` pushes the result once.
    pub(crate) fn build_fused_args_head_static(&self, blob: &mut [u64]) -> anyhow::Result<()> {
        anyhow::ensure!(
            blob.len() == BLOB_U64,
            "the fused args blob is D_MAX*ARG_STRIDE = {BLOB_U64} u64 words (CONTRACT.md), got {}",
            blob.len()
        );
        anyhow::ensure!(
            self.mega.is_some(),
            "the fused stage program reads the megakernel's operand buffers; it needs \
             `build_mega` (native_engine.rs:7915) to have run first"
        );
        // The decode region bakes session 0 (`attn_stages(.., si = 0, ..)`,
        // native_engine.rs:685, dt[71] in build_mega), and the PLE history that
        // used to make that a precondition HERE — `sess[0].ple`, blob word
        // 1601 — is now bound by `fused_args_ple` (slice 9 ownership transfer).
        // So this builder no longer touches `self.sess` at all; the si = 0 bake
        // survives as a requirement on slice 8's PleFusedOperands construction.

        // Address lookups, the same form build_mega uses (:7951-7956). Once per
        // engine, never in the per-token path.
        let stream = self.stream.clone();
        let u8p = |s: &dyn cudarc::driver::DevicePtr<u8>| -> u64 { s.device_ptr(&stream).0 };
        let f32p = |s: &dyn cudarc::driver::DevicePtr<f32>| -> u64 { s.device_ptr(&stream).0 };
        let i32p = |s: &dyn cudarc::driver::DevicePtr<i32>| -> u64 { s.device_ptr(&stream).0 };
        let u32p = |s: &dyn cudarc::driver::DevicePtr<u32>| -> u64 { s.device_ptr(&stream).0 };

        // Native MXFP8 lm_head only (BF16 head fallback retired in Wave-8).
        anyhow::ensure!(
            self.cm.head_fp8 && self.cm.lm_head_s.is_some(),
            "S_SAMPLE requires native MXFP8 lm_head (head_fp8=true) with UE8M0 scales"
        );
        let head_s_word: u64 = self
            .cm
            .lm_head_s
            .as_ref()
            .context("S_SAMPLE slot 1281 needs the lm_head UE8M0 scale tensor")
            .map(|s| u8p(s))?;

        debug_assert_eq!(self.d_lo.len(), HC_LR, "d_lo is the 320-wide head-down out");
        debug_assert_eq!(self.d_cur.len(), HIDDEN);
        debug_assert_eq!(self.d_xn.len(), 4 * HIDDEN);
        debug_assert_eq!(self.d_gate.len(), 4 * HIDDEN);
        debug_assert_eq!(self.d_block_max_val.len(), NB);
        debug_assert_eq!(self.d_block_max_idx.len(), NB);

        // ---- S_EMBED (0): no host slots.
        clear(blob, S_EMBED);

        // ---- S_HEAD (19): unwired in serving; window stays zeroed unconditionally.
        clear(blob, S_HEAD);
        debug_assert!(
            blob[slot(S_HEAD, HD_W)..=slot(S_HEAD, HD_DIM)]
                .iter()
                .all(|&v| v == 0),
            "S_HEAD must stay zeroed: serving has no full-vocab logits stage"
        );

        // ---- S_HEAD_NORM/DOWN/UP (27/28/29) and S_HEAD_COLLAPSE (30):
        // program/barrier ids of the tail. head-taps.md §3 freezes them EMPTY
        // — `fused.rs:355-360` runs `fused_st_hc_norm/down/up::run(cx, 96)`
        // and `fused_st_collapse::run`, whose bodies address their slots off
        // the S_HC_* bases 64/128/192 (the `u64[97]` banks, `A_KS_HEAD` = 138
        // and `A_CTR_HEAD` = 139 that `fused_args_ffn.rs` binds, and `A_GATE`
        // = 204). Filling 1728..1984 would be the §7.8 mistake: the taps would
        // keep reading the S_HC_* side, and whatever landed here is inert. So
        // the fill for these four stages IS the zeroing (and it makes this
        // builder, not the FFN comment in `fused_args.rs`, the owner PLAN §2
        // row 7 gives it). Slice 37 (cert/host-windows-27-30.md) certifies the
        // pair "windows 27..30 empty + `slot()` rejects drafter ids", so the
        // clear loop asserts the latter on every id it uses: 27..30 are base
        // ids, and if any of them ever became a drafter id the clear would be
        // wiping wave-D's operands.
        for sid in [S_HEAD_NORM, S_HEAD_DOWN, S_HEAD_UP, S_HEAD_COLLAPSE] {
            assert!(
                sid < DRAFT_ID_LO,
                "head-tap clear: stage id {sid} is a drafter id (>= {DRAFT_ID_LO})"
            );
            assert!(
                sid < S_MAX,
                "head-tap clear: stage id {sid} is past S_MAX ({S_MAX})"
            );
            clear(blob, sid);
        }
        debug_assert!(
            blob[slot(S_HEAD_NORM, 0)..slot(S_LM_REDUCE, 0)]
                .iter()
                .all(|&v| v == 0),
            "the head-tap windows 27..30 must stay empty (head-taps.md §3)"
        );

        // ---- S_SAMPLE (20) static half: fused_st_sample.rs:556-566, the exact
        // operand list of the region launch at native_engine.rs:8948-8956.
        put(blob, S_SAMPLE, SM_W, u8p(&self.cm.lm_head));
        put(blob, S_SAMPLE, SM_S, head_s_word); // ARMH1: HEAD_A_LM_HEAD_S == 1281, both arms
        put(blob, S_SAMPLE, SM_X, f32p(&self.d_cur));
        put(blob, S_SAMPLE, SM_BMAXV, f32p(&self.d_block_max_val));
        put(blob, S_SAMPLE, SM_BMAXI, i32p(&self.d_block_max_idx));
        put(blob, S_SAMPLE, SM_VOCAB, VOCAB as u64);
        put(blob, S_SAMPLE, SM_DIM, HIDDEN as u64);
        // ---- word 1292 (W15-B): the positions-bank base the served sampler
        // keys each LIVE ROW on (consumer: row W15-A, `fused_st_sample.rs`
        // `BASE + 12`; without it that read is a null and WAVE14 G-RCSAMPLE's
        // trap fires on every round). This is the SAME expression the tree
        // already uses for the pointer that feeds word 3211 —
        // `pos_bank: model.d_pos_bank.device_ptr(&stream).0`
        // (native_engine.rs:17658) -> `PrefillQsaInputs.pos_bank` ->
        // `put(blob, P_QSA_PREP, PP_POSBANK, ops.pos_bank)`
        // (fused_args_qsa.rs:2330) — reached as `i32p(&self.d_pos_bank)`, i.e.
        // `device_ptr(&stream).0` on the identical `CudaSlice<i32>`, so one
        // staging per pointer (F2/F3) and no re-derived address. Reachable from
        // this file's own `self`: `build_fused_args_head_static` is a method on
        // `impl NativeModel` in this file (imported at the `use
        // crate::native_engine::NativeModel` near the head of it), the struct
        // opens at native_engine.rs:2405 and the field is
        // `pub(crate) d_pos_bank: CudaSlice<i32>` at native_engine.rs:2519 —
        // so this half carries NO NEEDS-LEAD.
        // Loud, never silent (F5): a zero base IS the null word the device
        // refuses on, so the build that cannot name the bank refuses here
        // instead of uploading the word and letting the round pass.
        let pos_bank = i32p(&self.d_pos_bank);
        anyhow::ensure!(
            pos_bank != 0,
            "S_SAMPLE word {SM_POSBANK} (absolute {}) has no producer: `d_pos_bank` resolved \
             to 0, so the fused sampler would key every live row off a null positions bank and \
             the round would consume stale bytes (C4) — `build_mega` must have run and the \
             chunk-position bank must be allocated (native_engine.rs:4293)",
            S_SAMPLE * ARG_STRIDE + SM_POSBANK
        );
        debug_assert!(
            self.d_pos_bank.len() >= 2,
            "d_pos_bank must hold at least one (pos, pos+1) pair; row 0's key is word 0 of it"
        );
        put(blob, S_SAMPLE, SM_POSBANK, pos_bank);
        // ---- GAP-LMHEAD-SIDE (WAVE14): the side half of the shared head
        // plane. The draft-leg `lm_head_*` ports address THESE operands:
        // `fused_st_dq_lm_head.rs:219-240` reads id 90's words 0..7 (blob
        // 5760..5767, A_L_HEADW/A_L_HEADS = 5760/5761) and id 91's words 0..5
        // (5824..5829), and the K26/W01 share proof
        // (`fused_st_dq_lm_head.rs:178-193`) makes them ONE allocation with
        // the base pair stamped two lines above: the side table is published
        // by `install_draft_lm_head_side` (boot bind native_engine.rs:13916,
        // refuse gate fused_args_draft.rs:1269-1289, stamp from
        // `draft_lm_head_side()` fused_args_draft.rs:2520-2525) from the same
        // `cm.lm_head`/`cm.lm_head_s` — one staging per value, plain-valued
        // (F2/F3). What was MISSING is the share's CONDITION: the ports walk
        // the full plane only while `local_to_global == 0`
        // (`fused_st_dq_lm_head.rs:192-198`, "the current host binding mixes
        // the two configs"). Both break modes are refused LOUDLY at boot,
        // here, before the window's first upload:
        // * a side table that has DRIFTED from the base half — F3's
        //   half-installed operand, two staging sites over one plane;
        // * the MIXED sliced config: a non-zero LUT while 5760 still names the
        //   FULL `cm.lm_head` plane, where the logits interval would
        //   E4M3-decode the wrong rows and retire stale bytes as fresh — the
        //   C4 class the device refusal
        //   (`fused_st_dq_lm_head.rs:385-393`/`:584`, `refuse_if_served` with
        //   the `is_barrier_walk` exemption) does not cover, because it only
        //   catches the NULL scale row, never a misnamed plane.
        // A correct future sliced binding names the compact plane
        // (`slice_target_head_for_draft_vocab`, dflash2_forward.rs:1784) and
        // passes the second arm; "full plane + non-zero LUT" is the one state
        // that must never boot. The binding itself lives in native_engine.rs,
        // which is NOT this row's file: its exact replacement text travels as
        // NEEDS-LEAD.
        if crate::fused_args_draft::lm_head_side_installed() {
            let side = crate::fused_args_draft::draft_lm_head_side();
            if side.local_to_global == 0 {
                anyhow::ensure!(
                    side.lm_head == get(blob, S_SAMPLE, SM_W)
                        && side.lm_head_s == get(blob, S_SAMPLE, SM_S),
                    "the lm_head side table (words 5760/5761, stamped from `draft_lm_head_side()`) \
                     disagrees with the base head half written at 1280/1281: the K26/W01 share \
                     proof (fused_st_dq_lm_head.rs:178-193) requires ONE allocation for the \
                     full-head config, and a half-installed plane is the F3 defect class"
                );
            } else {
                anyhow::ensure!(
                    side.lm_head != get(blob, S_SAMPLE, SM_W),
                    "mixed head config: the draft side table carries the sliced-head LUT (word \
                     5826, `rt.sliced_head.d_local_to_global`) while its GEMV operand 5760 is \
                     still the FULL `cm.lm_head` plane — under `new_sliced` the draft head is a \
                     SEPARATE allocation (fused_st_dq_lm_head.rs:192-198), so the logits \
                     interval would E4M3-decode the wrong rows and the round would consume \
                     stale bytes as fresh (C4). Bind `LmHeadSide.lm_head`/`.lm_head_s` from \
                     `rt.sliced_head` at native_engine.rs:13916 (NEEDS-LEAD)."
                );
            }
        }
        // 1287..1291 are per-token and are written by NOTHING here (word 1292,
        // one past them, IS written here — statically, see `SM_POSBANK` above).
        // This builder used to `put(.., 0u64)` all five, and that zero-fill was
        // the bug, not
        // a safety net: `fused_st_sample.rs:396-400` treats an all-zero
        // `w_step|w_last|w_seed|w_temp|w_pen` as "the blob was never stamped" and
        // silently re-reads the eager descriptor pair `dt[MG_D_SAMP_U32]` /
        // `dt[MG_D_SAMP_F32]` instead of the blob. Stamping zeros here was
        // therefore arming a second, non-fused route (F5 silent zero, F6
        // non-fused route) on every build-once window. The single writer of the
        // five words is now `stamp_fused_args_head_token`, which runs before
        // every upload (`fused_args.rs:4378` -> `native_engine.rs:14476`) and
        // writes the model's live `mega_step/mega_last/mega_seed/mega_temp`
        // (native_engine.rs:2656-2659); an unbuilt blob still fails the sentinel
        // check in `stamp` (`get(blob, S_SAMPLE, SM_VOCAB)` == VOCAB and
        // `get(blob, S_LM_REDUCE, LR_N)` == NB), so nothing that reaches the
        // device got here on a zero-fill.

        // ---- S_PLE_GATHER/KEY/VALUE/GATE/CONV (21..25), 1344..1664: WRITES
        // DELETED (wave-2 slice 9). `fused_args_ple::fill_fused_args_ple` is
        // the single owner of the range; the 23 operand words it publishes are
        // the same 23 this builder used to put here (word-by-word table in the
        // header), and its fill is total over the range, so this builder now
        // neither writes nor clears a single word of it. Slice 8 has to call
        // that fill from `FusedArgs::build`.

        // ---- S_LM_REDUCE (31): (1,1)x256, the last launch of the decode region
        // (native_engine.rs:8958-8961). nb = VOCAB/8 = 31040 maxima.
        put(blob, S_LM_REDUCE, LR_VALS, f32p(&self.d_block_max_val));
        put(blob, S_LM_REDUCE, LR_IDX, i32p(&self.d_block_max_idx));
        put(blob, S_LM_REDUCE, LR_OUT, u32p(&self.d_token));
        put(blob, S_LM_REDUCE, LR_N, crate::fused_profile::FUSED_CTAS as u64);

        // ---- S_SILU_SCALE (33): (2,1)x256 in place over d_lo
        // (native_engine.rs:8933-8936): args [d_lo, 0.25f32, 320i32].
        put(blob, S_SILU_SCALE, SS_X, f32p(&self.d_lo));
        put(blob, S_SILU_SCALE, SS_SCALE, SILU_SCALE_BITS);
        put(blob, S_SILU_SCALE, SS_DIM, HC_LR as u64);

        // ---- S_COLLAPSE (34): (10,1)x256, args [d_xn, d_gate, d_cur, 2560]
        // (native_engine.rs:8943-8945).
        put(blob, S_COLLAPSE, CO_XN, f32p(&self.d_xn));
        put(blob, S_COLLAPSE, CO_GATE, f32p(&self.d_gate));
        put(blob, S_COLLAPSE, CO_CUR, f32p(&self.d_cur));
        put(blob, S_COLLAPSE, CO_DIM, HIDDEN as u64);

        // Every window written above must be fully inside the blob. The five
        // per-token words carry no write from here at all: the two ledgers being
        // disjoint IS the machine-readable form of "stamp owns 1287..1291", and
        // it replaces the old `debug_assert_eq!(get(blob, S_SAMPLE, SM_TEMP), 0)`
        // that only proved the zero-fill had run.
        debug_assert!(
            HEAD_STATIC_SLOTS
                .iter()
                .all(|a| !HEAD_TOKEN_SLOTS.contains(a)),
            "a per-token sampler word sits in the static ledger"
        );
        #[cfg(debug_assertions)]
        self.check_head_blob_against_dt(blob)?;
        Ok(())
    }

    /// Rewrite the per-token words of the head half — 1287..1291, nothing else.
    /// Sources are the same four host values `mega_regions_run` stages into
    /// `samp_u32`/`samp_f32` before every replay (native_engine.rs:8811-8821):
    /// `samp_u32 = [mega_step, mega_last, mega_seed, 0]` and
    /// `samp_f32 = [mega_temp, 0.0, 0.0, 0.0]`. The 0.0 is not an oversight:
    /// `samp_f32[1]` is the additive previous-token penalty, which serving has no
    /// host-side value for (comment at :8818-8820), so slot 1291 is written from
    /// the same constant and stays 0 for every token.
    ///
    /// No CUDA calls here on purpose: the token id, the position and the PLE
    /// n-gram context are NOT blob words (they ride on `d_tokpos`/`ple_ctx`,
    /// see the header), and a per-token `device_ptr()` would add a read event to
    /// the hot path.
    pub(crate) fn stamp_fused_args_head_token(&self, blob: &mut [u64]) -> anyhow::Result<()> {
        anyhow::ensure!(
            blob.len() == BLOB_U64,
            "the fused args blob is D_MAX*ARG_STRIDE = {BLOB_U64} u64 words (CONTRACT.md), got {}",
            blob.len()
        );
        // Refuse to stamp a blob nobody built: the geometry words are the
        // cheapest possible sentinel for `build_fused_args_head_static`.
        anyhow::ensure!(
            get(blob, S_SAMPLE, SM_VOCAB) == VOCAB as u64
                && get(blob, S_LM_REDUCE, LR_N) == crate::fused_profile::FUSED_CTAS as u64,
            "stamp_fused_args_head_token ran on an unbuilt blob: call \
             build_fused_args_head_static (and upload) first"
        );
        // 1291 stays a constant 0.0 bits in serving; written per token anyway so
        // that the blob's one sampler staging point stays the single source.
        // The write is a plain store of the five words -> calling this twice
        // for the same token is a no-op (idempotent), it accumulates nothing,
        // and it never touches a counter window (see `put_sampler_words`).
        put_sampler_words(
            blob,
            sampler_words(
                self.mega_step,
                self.mega_last,
                self.mega_seed,
                self.mega_temp.to_bits(),
            ),
        );
        // Wave-7: stamp dynamic GPU top-K / top-P / min-P sampler extension slots
        // `1332..=1335` (`SM_LOGITS_SCRATCH`, `SM_TOPK`, `SM_TOPP`, `SM_MINP`) from
        // cached `d_logits_ptr` and per-request sampling scalars (zero CUDA calls).
        crate::fused_args_tail::stamp_decode_top_filter(
            blob,
            self.d_logits_ptr,
            self.mega_temp,
            self.mega_top_k as usize,
            self.mega_top_p,
            self.mega_min_p,
        );
        Ok(())
    }

    /// Debug-only: this file's pointers are all already descriptors in `dt`.
    /// Reading the table back and comparing proves the blob and the captured
    /// descriptor table describe the same buffers — if they ever diverge, the
    /// fused launch dereferences a stale address while `mega_plan_sig` still
    /// hits, which is a wrong-token bug with no error. Build-time only (one
    /// 808-byte D2H), never on the per-token path.
    #[cfg(debug_assertions)]
    fn check_head_blob_against_dt(&self, blob: &[u64]) -> anyhow::Result<()> {
        let Some(mb) = self.mega.as_ref() else {
            return Ok(());
        };
        let stream = self.stream.clone();
        let mut dt = vec![0u64; mb.dt.len()];
        stream
            .memcpy_dtoh(&mb.dt, &mut dt)
            .context("dt readback for the fused args-blob check")?;
        // (what, blob slot, dt descriptor) — indices per rustgpu/src/main.rs
        // :7913-7977 and build_mega's fills at native_engine.rs:7952-8013. The
        // 16 PLE pairs that used to be here travelled with the 1344..1664
        // ownership transfer (slice 9): they checked words this builder no
        // longer writes, and `fused_args_ple` publishes its own read/write gate
        // (`PLE_SLOTS_READ`). Everything left is a word in `HEAD_STATIC_SLOTS`.
        let pairs: [(&str, usize, usize); 10] = [
            ("lm_head", slot(S_SAMPLE, SM_W), 49),
            ("lm_head_s", slot(S_SAMPLE, SM_S), 50),
            ("d_cur", slot(S_SAMPLE, SM_X), 2),
            ("block_max_val", slot(S_SAMPLE, SM_BMAXV), 46),
            ("block_max_idx", slot(S_SAMPLE, SM_BMAXI), 47),
            ("d_lo", slot(S_SILU_SCALE, SS_X), 4),
            ("d_xn", slot(S_COLLAPSE, CO_XN), 3),
            ("d_gate", slot(S_COLLAPSE, CO_GATE), 7),
            ("d_cur (collapse)", slot(S_COLLAPSE, CO_CUR), 2),
            ("d_token", slot(S_LM_REDUCE, LR_OUT), 45),
        ];
        for (name, bi, di) in pairs {
            assert_eq!(
                blob[bi], dt[di],
                "args-blob slot {bi} ({name}) diverges from dt[{di}]: the blob was built \
                 against different buffers than the descriptor table the fused launch gets"
            );
        }
        // d_gate (7), d_cur (2), d_token (45) are now explicit rows above; what
        // no descriptor carries are the six baked shapes (VOCAB, HIDDEN, NB,
        // the SiLU scale bits, HC_LR, HIDDEN again) — which is exactly the
        // blob's reason to exist. `HEAD_STATIC_SLOTS` is the machine-readable
        // ledger of the words checked here, and `owned_index` is the compile-
        // time fence that keeps it out of 1344..1664 and out of the drafter.
        Ok(())
    }
}

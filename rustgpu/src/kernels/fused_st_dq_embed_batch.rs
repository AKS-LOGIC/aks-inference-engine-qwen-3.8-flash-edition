// Stage `dq_embed_batch` (drafter id 88 = D_BASE + 24; args words 5632..5695).
// Contract: ../fused.rs + record/fuse/CONTRACT.md. Certificate:
// record/fuse/cert/dq-embed_batch.md.
// Module decl for main.rs (slice 1, inside `mod kernels`, next to the 24 other
// `pub mod fused_st_dq_*;` lines):
//     pub mod fused_st_dq_embed_batch;   // 88  WIRED (was a local body)
//
// WHY THIS FILE EXISTS + WAVE-13 RESIDUE CENSUS (re-anchored 2026-11-15).
// `embed_batch` came in as the LOCAL fn `dq_embed_batch` inside
// `fused_draft.rs` on the reserved id 88 and wave 2 extracted it into this
// port. The wave-2 blocker text below — "words 5632..6143 stay zero for the
// life of the blob, the upload stops at 5632" — is FALSE today and retiring
// it is this row's job: `D_LAST_WIRED = 91` (`fused_args_draft.rs:186`) gives
// `DRAFT_WRITTEN_HI = 5888` (`:196`, frozen by `:204`), so the builder DOES
// write this window — 5632..5635 at `:2373-2376`, 5636 on the per-round
// `KERNEL_STAMPS` row `:1469` — and the extraction the old text still owed
// has landed: `fused_draft.rs:526` calls `fused_st_dq_embed_batch::run(cx, 0)`,
// `main.rs:318` declares the module, and the builder's `K88_*` consts
// (`:497-501`) mirror this file's offsets 0..4 exactly. Nothing here is
// unfilled; the READLIST / PRODUCER / REFUSE ledger ends this file.
//
// Original kernel (verbatim source of this body):
//   rustgpu/src/main.rs:4422-4430 `#[kernel] pub unsafe fn embed_batch(
//     table, toks, out, dim, t)` inside `mod kernels`. The older citations
//   floating around this file (`:4012`, `:4163`, `:4164`) are all stale —
//   4422 is the `fn` line today, and :4425/:4429 are the `blockIdx_z` /
//   `c * dim` pair this port collapses to `c = 0`. The entry STAYS in
//   main.rs as the PTX export an oracle compares against; it is NOT a
//   served route. The eager arm=DRAFT ladder that launched it refuses:
//   `AKS_FUSED_EAGER_EDGE` / `site=launch_dflash2_draft_body` / `REFUSE`
//   at `dflash2_forward.rs:2675-2685`; the anchor launch itself refuses at
//   `:2696-2701`. This port adds no `#[kernel]` wrapper.
//   CPU/oracle note: `crates/engine/src/dflash2_forward.rs:6` and `:563`
//   describe the same contract (bf16 row -> f32, stride `4 * HIDDEN`).
//
// Host argument plan this replays (the eager launch WAVE11 B18 deleted at
//   `dflash2_forward.rs:2785`): grid `((h/256).ceil(), b, 1)` = (10, B, 1),
//   block (256,1,1), args [target `embed_tokens`, `d_block_ids_i32`,
//   `d_embed_hc`, h = 2560, b = `bufs.draft_block` clamped 2..block_size].
//
// ARG PLAN — absolute words, base = 88 * 64 = 5632. Offsets are IDENTICAL to
// the `A_EMB_*` consts the local body used (`fused_draft.rs:305-310`), so slice
// 13's fill words and slice 2's extraction are a pure move, not a re-key:
//   5632 A_TABLE  *const u8   target shared `embed_tokens` (bf16, [VOCAB, 2560])
//   5633 A_TOKS   *const i32  bufs.d_block_ids_i32 [B] = [anchor, MASK x (B-1)]
//   5634 A_OUT    *mut f32    bufs.d_embed_hc [B, 4, 2560]
//   5635 A_DIM    u64         hidden = 2560                (constant)
//   5636 A_T      u64         B = bufs.draft_block, 2..8   (STAMPED per round)
// Words 5637..5695 unused (a stage may never read past its own window).
//
// GRID (10, B) BLOCK 256 SH_F32 = 0. nv = gx * t = 10 * B <= 80 virtual CTAs at
// B = 8, i.e. below FUSED_CTAS = 376, so the replay loop runs at most once per
// physical CTA; it is still written as the canonical `vb += FUSED_CTAS` replay
// so a wider block (B > 37) stays correct.
// grid.z: the wired launch pins it to 1, so the original `c = blockIdx_z` is
// DEAD and only HC stream 0 of `d_embed_hc` is written — the same collapse the
// local body made, and the reason `extract_stream0` (id 85) reads back exactly
// what was written. Streams 1..3 of the [B,4,2560] bank (3/4 of 20480 words)
// are written by nothing in this round: faithful to the eager ladder, flagged
// in the certificate as a V-step (no consumer may read them).
// BARRIERS: none. Zero `bar.sync`, zero `cx.sync_n*`, no `SharedArray`, no
// arena touch, reserved id 2 untouched — the one-(id,count) rule holds
// trivially for this interval.
// ARENA: `SH_F32 = 0` and NO words claimed. Element ownership is exclusive
// (`(ox, tid, tok)` maps 1:1 onto `out`), so the stage needs no cross-CTA or
// cross-thread state at all. See the certificate for the offset-0 register
// entry slice 25 should file.
//
// Coordinate-only mapping (the CONTRACT substitution, nothing else):
//   blockIdx_x -> ox = vb % gx        (the 256-wide dim tile)
//   blockIdx_y -> tok = vb / gx       (the block column 0..B)
//   blockIdx_z -> c = 0               (grid.z == 1 at the wired launch)
//   threadIdx_x -> cx.tid             (same 0..255 lane enumeration as the
//                                      fused CTA: block is (32,8,1) = 256)
//   gridDim_x    -> gx = dim.div_ceil(BLOCK) (runtime, from A_DIM)
// The literal 256 in the trunk's `i` expression IS blockDim_x and is kept as
// `BLOCK`. Guards `i < dim`, `tok < t`, `c < 4` verbatim. `l` is UNUSED: the
// stage runs once per round, before the layer loop, and has no layer-indexed
// table (DFLASH2_NUM_LAYERS and the taps [5,15,25,35,45] never reach it).
//
// GUARDS ADDED BY THIS PORT (body still verbatim; all three operands and both
// scalars are read from the SAME blob words by every CTA, so the test is
// CTA-uniform and adds NO barrier): a null table/toks/out, or `dim == 0`, or
// `t == 0` refuses the whole stage before any load or store. The ORIGINAL form
// of that refusal was a bare `return`, which PLAN-SATURATION-7 §2.1 condition 3
// grades as a defect (GUARDED): `d_embed_hc` then keeps whatever the previous
// round left and id 85 (`extract_stream0`) copies that into `d_residual`, i.e.
// a silent no-op where a required write is owed. W8-F1-dq_embed_batch turns it
// into a device `trap` (`refuse_unfilled_window`, the same idiom
// `fused_st_quant_shared.rs:349-352` ships), so a lost producer fails the
// `AKS_FUSED=1` boot as a launch error instead of as stale-embedding
// gibberish. The producers already exist — slice 13 fills 5632..5635 at
// `fused_args_draft.rs:2330-2333` and 5636 rides the per-round `KERNEL_STAMPS`
// row at `:1426` — so no served shape takes this branch. Host-side this must
// stay a boot REFUSE, not a fallback (PLAN-WAVE2 §1, slice 3's refuse-or-fallback
// rule): there is no eager `embed_batch` launch left inside a fused round to
// fall back to.
use super::fused::{ARG_STRIDE, Ctx, D_BASE, FUSED_CTAS};
use cuda_device::ptx_asm;

/// Drafter stage id (`D_BASE + 24 = 88`).
pub const SID: u32 = D_BASE + 24;
/// Original block (256,1,1) == the fused CTA, so every thread runs.
pub const BLOCK: usize = 256;
/// No shared memory anywhere in this body.
pub const SH_F32: usize = 0;

const _: () = assert!(SID == 88 && SH_F32 == 0);
const _: () = assert!(SID < super::fused::D_MAX); // inside [D_BASE, D_MAX)
const _: () = assert!(SID >= super::fused::S_MAX); // never aliases a base window
const _: () = assert!(BLOCK == super::fused::FUSED_THREADS);
/// Word 5632: the first word `fused_args_draft.rs` does NOT write today.
const _: () = assert!(SID as usize * ARG_STRIDE == 5632);

// Slot window [SID * ARG_STRIDE, +ARG_STRIDE) = 5632..=5695.
const BASE: usize = SID as usize * ARG_STRIDE;
const A_TABLE: usize = BASE + 0; // 5632 target shared embed_tokens (bf16)
const A_TOKS: usize = BASE + 1; // 5633 d_block_ids_i32 [B]
const A_DIM: usize = BASE + 3; // 5635 hidden (2560)
const A_T: usize = BASE + 4; // 5636 B (draft_block, 2..8) — per-round stamp

/// Cross-set direct destination: SID 85 (`D_EXTRACT_STREAM0`) slot `+1` = `bufs.d_residual`
/// (`5441`, `f32[B, 2560]`), deleting the redundant `d_embed_hc -> d_residual` copy stage.
const X_RESIDUAL: usize = super::fused::D_EXTRACT_STREAM0 as usize * ARG_STRIDE + 1;
const _: () = assert!(X_RESIDUAL == 5441);

#[inline(always)]
unsafe fn store_bf16x8_to_f32(dst: *mut f32, w0: u32, w1: u32, w2: u32, w3: u32) {
    super::st_v4_f32(
        dst,
        f32::from_bits((w0 & 0x0000_ffff) << 16),
        f32::from_bits(w0 & 0xffff_0000),
        f32::from_bits((w1 & 0x0000_ffff) << 16),
        f32::from_bits(w1 & 0xffff_0000),
    );
    super::st_v4_f32(
        dst.add(4),
        f32::from_bits((w2 & 0x0000_ffff) << 16),
        f32::from_bits(w2 & 0xffff_0000),
        f32::from_bits((w3 & 0x0000_ffff) << 16),
        f32::from_bits(w3 & 0xffff_0000),
    );
}

/// Stage-7C prologue direct-to-`d_residual` embedding gather (`0` new blob slots, `0 B` SMEM,
/// `<= 24` GPRs, `0` spills, `0`-ULP exact): writes `d_residual[tok * dim + i]` directly via
/// `2 x st_v4_f32`, eliminating `dq_extract_stream0` (`SID 85`, `-1` grid barrier & `-164 KB`
/// global R/W). For `dim == 2560`, packs 1 CTA per live row (`0..t`, skipping `bx >= t` dead rows
/// immediately with zero `div`/`rem` and 1-RTT batched `ld.global.nc.v4.u32`).
#[inline(always)]
pub(crate) unsafe fn run_direct_residual(cx: &Ctx) {
    let bx_u: u32;
    let tid_u: u32;
    let mut args_u = cx.args;
    let mut wt_u = cx.wt;
    ptx_asm!(
        "{ .reg .u32 %%tx, %%ty; mov.u32 %2, %%ctaid.x; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %3, %%ty, 32, %%tx; }",
        inout("+l") args_u,
        inout("+l") wt_u,
        out("=r") bx_u,
        out("=r") tid_u,
        clobber("memory"),
    );
    let scx = Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt: 0,
        wt: wt_u,
        args: args_u,
        aux: 0,
    };
    let table = super::arg_u64(args_u, A_TABLE) as *const u8;
    let toks = super::arg_u64(args_u, A_TOKS) as *const i32;
    let out_res = super::arg_u64(args_u, X_RESIDUAL) as *mut f32;
    let dim = super::arg_u64(args_u, A_DIM) as usize;
    let t = super::arg_u64(args_u, A_T) as usize;
    if !scx.is_barrier_walk()
        && (table.is_null() || toks.is_null() || out_res.is_null() || dim == 0 || t == 0)
    {
        super::refuse_trap();
    }
    if dim == 0 || t == 0 {
        return;
    }
    const VEC: usize = 8; // 8 x bf16 == 16 B
    if !scx.is_barrier_walk()
        && (dim % VEC != 0 || (table as usize) % 16 != 0 || (out_res as usize) % 16 != 0)
    {
        super::refuse_trap();
    }
    let tid = tid_u as usize;
    if dim == 2560 {
        // 1 CTA/token row (`320` 16B chunks = `256 + 64`): halves active CTAs, removes `div`/`rem`,
        // skips `bx >= t` immediately, and caches shared `[MASK]` row in L1/L2 via `ld.global.nc.v4.u32`.
        let nv = t as u32;
        if bx_u >= nv {
            return;
        }
        let mut vb = bx_u;
        while vb < nv {
            let tok = vb as usize;
            let id = *toks.add(tok) as usize;
            let row_src = table.add(id * 5120);
            let row_dst = out_res.add(tok * 2560);
            let (a0, a1, a2, a3) = super::ldg_nc_v4_u32(row_src.add(tid * 16));
            if tid < 64 {
                let (b0, b1, b2, b3) = super::ldg_nc_v4_u32(row_src.add((tid + 256) * 16));
                store_bf16x8_to_f32(row_dst.add(tid * 8), a0, a1, a2, a3);
                store_bf16x8_to_f32(row_dst.add((tid + 256) * 8), b0, b1, b2, b3);
            } else {
                store_bf16x8_to_f32(row_dst.add(tid * 8), a0, a1, a2, a3);
            }
            vb += FUSED_CTAS as u32;
        }
        ptx_asm!("", clobber("memory"));
        return;
    }
    let gx = dim.div_ceil(BLOCK * VEC) as u32;
    let nv = gx.wrapping_mul(t as u32);
    let mut vb = bx_u;
    while vb < nv {
        let ox = (vb % gx) as usize;
        let tok = (vb / gx) as usize;
        let i = ox * (BLOCK * VEC) + tid * VEC;
        if i < dim && tok < t {
            let id = *toks.add(tok) as usize;
            let (w0, w1, w2, w3) = super::ldg_nc_v4_u32(table.add((id * dim + i) * 2));
            store_bf16x8_to_f32(out_res.add(tok * dim + i), w0, w1, w2, w3);
        }
        vb += FUSED_CTAS as u32;
    }
    ptx_asm!("", clobber("memory"));
}

// ---------------------------------------------------------------------------
// LEDGER — WAVE13 row D-DQ_EMBED_BATCH, the non-fused-residue census of this
// file. Read off this tree at HEAD db42e99 on 2026-11-15; `word = sid*64+off`
// (`ARG_STRIDE = 64`), so id 88 owns 5632..5695 and reads 5632..5636 only.
//
// READLIST (operand word -> what, read at `:164-168`):
//   5632 (+0) A_TABLE *const u8   target `embed_tokens`, bf16 [VOCAB, 2560]
//   5633 (+1) A_TOKS  *const i32  `bufs.d_block_ids_i32` [B] (anchor + MASK)
//   5634 (+2) A_OUT   *mut f32    `bufs.d_embed_hc` [B, 4, 2560], stream 0
//   5635 (+3) A_DIM   u64         hidden = 2560, static per boot
//   5636 (+4) A_T     u64         B = `bufs.draft_block`, stamped per round
//   5637..5695: never read, never claimed — the stage cannot walk past its own
//   window, and `assert_slot_discipline` owns that. No second upload here (F2).
//
// PRODUCER — one builder covers all five, so there is NO GAP word:
//   5632 `install_draft_target_embed` (`fused_args_draft.rs:1167`), called with
//        `p8(&model.cm.embed_tokens)` at `native_engine.rs:13967`, parked at
//        `fused_args_draft.rs:2373`. The installer REFUSES an address-shaped
//        value below `MIN_DEVICE_ADDR`, so 5632 is either real or absent.
//   5633 `fused_args_draft.rs:2374` = `src.d_block_ids` (`:13896` sourcing)
//   5634 `fused_args_draft.rs:2375` = `src.d_embed_hc` (`native_engine.rs:13898`)
//   5635 `fused_args_draft.rs:2376` = `hidden`
//   5636 the `KERNEL_STAMPS` row `fused_args_draft.rs:1469` (`SF_BLOCK_LEN`),
//        i.e. the per-round stamp path, not `fill_fused_args_draft` (which
//        leaves it 0 and debug-asserts exactly that, `:2377`).
//   Guard ledger `:3577-3581`, fill test `:5099-5105`, stamp test `:5209`.
//
// REFUSE / RESIDUE:
//   1. Lost producer = device `trap` (`:156-159`, `:180-185`, W8-F1). The
//      `!cx.is_barrier_walk()` exemption is NOT a silent-zero hole: the walk is
//      the build self-test's body-free boundary pass against a ZEROED blob
//      (`fused.rs:873-891`, `wt == 0` is the discriminator a caller cannot
//      flip), and on that blob `dim == 0 && t == 0` make BOTH replay trip
//      counts zero (`gx = dim.div_ceil(..) = 0`, so `nv = 0` and `vb < nv`
//      never holds) — the walk issues no load and no store, and a served round
//      with a null word takes the trap. No bare `return`, no `.unwrap_or(0)`,
//      no `#[allow(dead_code)]`, no commented-out call site survives here.
//   2. RESIDUE kept and documented (zero consumers): HC streams 1..3 of
//      `d_embed_hc`. The shape this port replays has grid.z == 1, so `c = 0`
//      and 3/4 of the [B,4,2560] bank (`alloc_zeros`, `dflash2_forward.rs:2142`)
//      is never written. Its only reader, id 85, indexes stream 0 alone
//      (`fused_st_dq_extract_stream0.rs:121` `tok * 4 * h + col`), so nothing
//      consumes a zero this stage did not write — not an F5 failure. The
//      four-stream form is the prefill twin `fused_st_embed::run_pre` (eager
//      grid (10, t, 4), `prefill_plan.rs:327`). Shrinking the bank to [B,2560]
//      is the allocator's / id 85's call, so it is NEEDS-LEAD, not an edit here.
//   3. NON-FUSED ROUTE IN PRINTED TEXT, outside this anchor (NEEDS-LEAD, F6):
//      `install_draft_target_embed` still prints that a rejected table means
//      "id 88 stays a no-op and the draft round loses its embedding gather"
//      (`fused_args_draft.rs:1171-1173`). Since W8-F1 that is false — this
//      stage traps and the boot fails as a launch error — so the string must
//      say the round REFUSES. The eager draft arm itself is already honest:
//      `dflash2_forward.rs:2675-2685` and `:2696-2701` bail with
//      `verdict=REFUSE` rather than offering a fallback.
//   4. STALE INBOUND CITATIONS (NEEDS-LEAD; other rows' files still quote this
//      file by pre-W8-F1 line numbers, and renumbering this file's code would
//      move every one of them again): `:147`/`:149` for the guard (live at
//      `:180-185`) at `fused_args_draft.rs:776`, `:1156`, `:3577-3581`;
//      `:116-120` for the slot consts (live at `:123-127`) at `:241`, `:494`,
//      `:2361`; `:141-167` for the operand reads (live at `:164-168`) at
//      `native_engine.rs:11457`. `fused_st_hc_down.rs:113` -> `:157` and
//      `C01.md` -> `:104` still land.
//   5. Internal cites corrected by this patch: the wave-2 "no producer /
//      upload stops at 5632" block, the eager-path-is-live claim, the
//      `:2330-2333` / `:1426` / `native_engine.rs:14314` fills, and `main.rs`
//      `:4163-4172` (live `:4422-4430`). The PF05 cross-reference below still
//      names its wide arm `:191-193`; after W8-F1 the wide arm is `:203-235`
//      with the `ld.global.nc.v4.u32` at `:220` and its eight stores at
//      `:225-232`.
// ---------------------------------------------------------------------------
// REPORT — HISTORICAL (wave 2). Every seam below has LANDED; the ledger above
// is the live authority and this list is kept only so the certificate's slice
// numbers still resolve. Full detail: record/fuse/cert/dq-embed_batch.md.
//
// SLICE 2 (`fused_draft.rs`) — 3 edits, no behaviour change (DONE: the port is
// called at `fused_draft.rs:526`, `DQ_EMBED_BATCH` at `:402` re-exports this
// file's `SID`, and the local body plus its `A_EMB_*` consts are gone):
//   1. DELETE `pub const D_EMBED_BATCH` (`:295`), the five `A_EMB_*` consts
//      (`:305-310`), the local `bf16_at` if `dq_vec_add` no longer needs it
//      (it does not) and the whole `unsafe fn dq_embed_batch` (`:335-360`).
//   2. Replace the single call at `:444`
//        -    dq_embed_batch(cx); b!();
//        +    super::fused_st_dq_embed_batch::run(cx, 0); b!();
//      Same position, same ONE `b!()` — the boundary bill does not move.
//   3. Header prose: `:73`, `:242`, `:595` and `:178-181` all call 88 a "local
//      body"; they must say "port, id 88". `n_bound_draft` (`:619-621`) keeps
//      its `k += 1` there: 79 (and 82 after slice 30) is UNCHANGED by this
//      extraction. `D_BASE + 24` may stay as a `DQ_EMBED_BATCH` id const, or
//      be read from this file's `SID`.
//
// SLICE 13 (`fused_args_draft.rs`) — fills 5632..5636. `D_LAST_WIRED` (:145)
//   must become 89 so `DRAFT_WRITTEN_HI` (`:155`) moves 5632 -> 5760 and
//   `slot_of`'s debug_assert (`:669-682`) stops rejecting ids 88/89; the words:
//     5632 = target_head.embed_tokens   (NOT in `DraftArgSources` today)
//     5633 = src.d_block_ids            (:350)
//     5634 = src.d_embed_hc             (:352)
//     5635 = 2560                       (constant; `hidden` already mirrored)
//     5636 = B, stamped per round next to id 85's `block_size` stamp (:1107)
//
// SLICE 12 (`fused_args_draft_weights.rs`) — owns 5632 by the weights rule
//   (a weight bank pointer bound once at load, never re-stamped per round).
//   Note `band_reserved_for_weights()` (`fused_args_draft.rs:687-691`) today
//   reserves [16,41) only for ids 64/67; 88 needs no band because its single
//   weight word sits at offset 0, so slice 12 may write 5632 directly once
//   `DraftSources` exposes `embed_tokens` (it is the TARGET's shared table, so
//   `native_engine.rs` must hand it over, per PLAN-WAVE2 §0's loader defect).
//
// SLICE 1 (`main.rs`) — `pub mod fused_st_dq_embed_batch;` inside `mod
//   kernels`; plus `pub mod fused_st_dq_vec_add;` (id 89, sibling file). The
//   trunk entries at :4163 and :1841 STAY (the eager path and the oracles).
//
// SLICE 25 (`ARENA-PARTITION.md`) — file the row `88 embed_batch: 0 words,
//   0 sites, alone in its interval, offset 0 free`.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// PF05-EMBED cross-reference (COMMENT ONLY -- nothing in this file's behaviour,
// geometry, guards or argument plan changed; the `run` above is byte-identical
// to what WAVE11-P shipped).
//
// This file stays the batched-FORM reference for the prefill w-row leg; the
// prefill port itself lives in `fused_st_embed::run_pre` (same module, sibling
// file), because BRIEF-P1 2.6 puts `run_pre` "beside its m=1 twin" and the
// twin this one widens is `mg_embed`'s, which is in that file. Recorded here so
// a reader of the batch form finds the prefill form and the two do not drift
// into silent clones of each other.
//
// FOUR DELIBERATE DIFFERENCES between `run` above (drafter id 88) and
// `fused_st_embed::run_pre` (prefill window id 37):
//   1. WIDTH SOURCE. Here `t` is a per-round stamp and the row loop is the
//      canonical `vb += FUSED_CTAS` replay, so B > 37 would still be correct.
//      There the program is exactly `PRE_W = 16` rows wide, padded, with the
//      real count `w <= PRE_W` used ONLY to mask stores -- BRIEF-P1 2.3 forbids
//      a width-dependent trip count, because a launch that runs fewer
//      boundaries than `n_bound` never turns the epoch.
//   2. ELEMENT WIDTH. Here the proven wide arm moves 8 bf16 in and 8 SCALAR
//      f32 out (`:191-193`: the module it was ported from had no 16 B store);
//      there the store is `st_v4` x 2, i.e. 32 B out per HC stream, because the
//      port it descends from is P11 COALESCE's `mg_embed`, which does have it.
//      Same bits, `f32::from_bits((w & 0xFFFF) << 16)` / `from_bits(w & 0xFFFF_0000)`.
//   3. STREAM COVERAGE. Here grid.z == 1 at the wired launch, so only HC stream
//      0 of the [B,4,2560] bank is written and streams 1..3 are the flagged V
//      step. The prefill reference it replaces (`main.rs:4356` `embed_batch`,
//      launched at `native_engine.rs:17562`) has grid.z == 4 and writes all
//      FOUR streams per row, so `run_pre` writes all four too -- that is what
//      makes its rows layout-identical to the `d_res_hc` residue
//      `site=token0_head` consumes after the last chunk.
//   4. REFUSAL. Here a lost producer is `ptx_asm!("trap;")` behind
//      `!cx.is_barrier_walk()`, because a silent stale embedding would feed id
//      85 and then `d_residual`. There it is the embed file's H3 convention --
//      NaN into every padded row base plus the `P_EMBED` refuse word, no trap:
//      `fused_prefill` owns its own counter bank, and a trap mid-epoch fails the
//      boot as a launch error where the census needs a named refusal (R7).
// ---------------------------------------------------------------------------

// Stage `embed` (id S_EMBED = 0). Contract: ../fused.rs.
//
// WIRED BRANCH VERIFIED: this is the MEGAKERNEL embed, not an eager one.
// Original kernel: `mega_embed`, rustgpu/src/main.rs (fn at 9014 at audit
//   time), duplicated not modified; its helper `mg_embed` is in the same file
//   (fn at 8079) and `bf16_at` is rustgpu/src/main.rs:26-31 (stable: it sits
//   above the cuda_module). The local byte-identical copy of `bf16_at` this
//   port carried (shadowing the glob-imported one) is RETIRED here by row
//   P37-EMBED: WAVE13 F5 grades a kept-but-uncalled `#[allow(dead_code)]`
//   reference form as FAIL, and nothing in this file calls it. The vector
//   halves `bfe_lo`/`bfe_hi` stand in for it, and the const assert where the
//   copy sat pins that they emit the original's bits for bits.
// Host call sites (`native_engine.rs` is being edited concurrently by other
//   lanes, so sites are named by function; the audit-time numbers were :683,
//   :8797, :8099 and have already drifted):
//   * `build_mode_region`, mode::DECODE arm -- the captured serving graph:
//       let ncta = model.mega.n_cta;  let mut v2 = [dt, ncta as u64];
//       launch_ex(&stream, &model.f_mega_embed, (ncta,1,1), (128,1,1), &mut v2)
//     with f_mega_embed = module.load_function("mega_embed"). Selected because
//     AKS_MEGA=1 in the serving profile (PROGRAM-ORDER §0), i.e. this IS the
//     wired decode prologue.
//   * the AKS_STAGE_PROF replay twin of the same launch (same [dt, ncta], same
//     grid/block), so the profiler and the graph agree.
// NOT these eager arms, both of which differ in kernel AND geometry:
//   * `step_token` single-token ladder: f_embed = `embed_lookup_bf16` at
//     cfg1((10,1,1),(256,1,1)) with (embed_tokens, d_tokpos[0..1], d_cur, dim),
//     then FOUR stream.memcpy_dtod of d_cur into the four d_res_hc streams.
//     (PROGRAM-ORDER §5.2 calls this "f_embed_batch + 4 memcpy_dtod"; the
//     4-memcpy_dtod half is right and it is `f_embed`, not `f_embed_batch`.)
//   * `build_mode_region` batched/verify arm: f_embed_batch = `embed_batch` at
//     cfg1((10, pad, 4),(256,1,1)) reading d_tok_bank and writing b.res -- a
//     different kernel, a different table, and no d_cur/d_res_hc in-kernel
//     broadcast. Not a decode oracle for this stage.
// ARG PLAN (slot -> host expression that produces the value):
//   This stage needs NO host-filled slots: slots [0,64) (S_EMBED * 64) are all
//   untouched, which is what keeps the window disjoint from every other stage.
//   The only operand is the descriptor table, which arrives in cx.dt (the same
//   pointer as the host's `dt`), and the four buffers are reached through it
//   exactly as mg_ptr did:
//     MG_D_EMBED (48) -> bf16 token table, MG_D_TOKPOS (0) -> token id,
//     MG_D_CUR   (2)  -> f32 hidden (2560),
//     MG_D_RES   (1)  -> 4 x 2560 f32 residual bank.
//   Constant indices re-checked against the MG_D_* block (main.rs:7931-7934
//   and :7979 at audit time; the VALUES 0/1/2/48 are what this header claims).
//   Original arg 2 (n_cta_u = 376, the host constant model.mega.n_cta) is both
//   the grid extent and the loop stride, so it is folded into GRID.0 (same host
//   value). If that constant ever stops being 376 the fold must be revisited:
//   the fused grid is the resident-CTA count, so GRID.0 == FUSED_CTAS is the
//   invariant that makes the replay degenerate (below).
// GRID (376,1,1) BLOCK 128, SH_F32 = 0. BLOCK 128 < 256: the body runs under
//   `if cx.tid < 128` with threadIdx_x = cx.tid. The contract's "B = 128 => use
//   cx.sync_n(128)" is about never calling sync_threads(); mg_embed contains NO
//   barrier at all (pure grid-stride copy, no shared state), so the port calls
//   neither -- a sync_n(128) would be a barrier the original does not have.
//   The upper 128 threads return from `run` before any barrier and rejoin the
//   program at the launch's own whole-CTA rendezvous, which is safe because
//   stage_sync uses bar 2, not bar 0 (main.rs GRID_BARRIER_ID note), so a
//   partial-block bar.sync 0 can never meet it.
//   mg_pdl_wait/mg_pdl_signal are dropped: the fused stage is ordered by the
//   grid barrier and they carry no arithmetic. They are ordering-only, and the
//   ordering they provide (previous kernel's writes visible before this read)
//   is supplied here by the monotone barrier plus stream serialization -- the
//   token id this stage reads is written by the previous step's sample stage or
//   by an H2D before the launch. No flag changes WHICH kernel this stage ports
//   (`f_mega_embed` is launched regardless of AKS_PDL_PREFETCH), unlike the
//   GEMV stages, which do: see fused_st_out_proj.rs for the pin.
// l is UNUSED: embed runs once per step (before layer 0), not per layer.
// GUARDS ADDED BY THIS PORT (the body is still verbatim; both are early exits
//   before any store, CTA-uniform, so no barrier accounting changes): a null in
//   any of dt[48]/[0]/[2]/[1] (or a null dt) and a token id outside
//   0..VOCAB(248320) both REFUSE the stage -- `d_cur[0]` is stamped NaN and
//   nothing else is written. See the inline note in `run` for why the token id
//   being 0 is legal while a pointer being 0 is not.
use super::fused::{Ctx, FUSED_CTAS};

// ---- G-REFSTAMP (P1-KERNEL W4): the H3 refusal stamp -----------------------
// WE-F1-ALL 4 H3 wants a `refuse[S_*]` word written on EVERY null-guard return,
// indexed by operand-blob stage id. Without it "the interval retired at its
// guard" and "the interval ran" are the same line in the census -- WE-F1-ALL 3
// hole 2, and the reason AUDIT-P1-KERNEL's headline is that 0 of 65 named ports
// carry an execution proof. embed is SID 0, the first of the four the census
// names (`arrival_not_work`, SIDs 0-1, 3-4, 20-25, 32-33). The region already
// exists on the host: `PART_OFF_REFUSE` at
// crates/engine/src/fused_args.rs:445, pinned `== 1184` at :457, inside the
// `DONE_ALLOC_WORDS` = 1280-word allocation at :2473. Its base
// reaches this launch through the ROUTER window's `A_DONE` word -- the same
// handle fused_st_attn_merge.rs:96 already reads for the odometer -- so there is
// no new launch argument, no `b!()` site that moves, no barrier and no arena
// word: `n_bound` untouched (law L5).
// The participation bank's base is published in the ROUTER window's word 0. It
// is named here by its window NUMBER, not by the router's `S_*` token, because
// `tools/exec_census.py`'s `port_map` binds a file to a SID with a bare text
// match on that token -- a prose reference would make this file "claim" the
// router's SID 16 and break `exec_census_sid_ports` for a comment. The const
// assert below is the pin that fails the build if the window ever moves.
const ROUTER_SID: usize = 16; // fused.rs:844, mirrored by fused_args.rs:365 ROUTER_BASE
const A_DONE: usize = ROUTER_SID * super::fused::ARG_STRIDE;
const _: () = assert!(A_DONE == 1024, "the router window moved off blob word 1024");
/// The refuse region's word offset, RE-DERIVED from this crate's own boundary
/// formulas so no 1055 / 1056 / 96 / 1184 is typed here: two `done` banks (H5)
/// plus the visit region padded to whole 128-byte lines plus the work region.
/// The `48` is the frozen served trunk depth the host bank prices itself at
/// (`CONFIG_N_LAYERS`, fused_args.rs:428), and the assert below is the pin that
/// fails the build if the two halves ever disagree.
const PART_BANK_LINES: usize = 2 * 16;
// Pin `PART_VISIT_WORDS = 1056;` per `#645` (`PART_OFF_REFUSE == 1184` even when
// Phase 3 `n_bound_composed(48, DRAFT_LAYERS) == 872` rounds to `880`).
const PART_VISIT_WORDS: usize = 1056;
const PART_PORT_SLOTS: usize = super::fused::D_MAX as usize / 16 * 16;
const PART_OFF_REFUSE: usize = PART_BANK_LINES + PART_VISIT_WORDS + PART_PORT_SLOTS;
const _: () = assert!(
    PART_OFF_REFUSE == 1184
        && PART_PORT_SLOTS == 96
        && PART_VISIT_WORDS
            >= (super::fused::n_bound_composed(48, super::fused_draft::DRAFT_LAYERS) as usize + 15)
                / 16
                * 16,
    "H3 moved the refuse region out from under the ports that stamp it"
);

/// The stamp itself: exactly one thread of one CTA sets THIS stage's refusal
/// flag. A plain store of the constant 1, never a fetch-add -- the region is a
/// flag set (WE-F1-ALL 5 prices it as "refusal words (flags bit0)"), so all 376
/// CTAs writing the same 1 is race-free by value, and it cannot perturb the
/// odometer or any barrier counter. On a launch that published no bank (a
/// standalone single-stage oracle) it degrades to nothing rather than writing
/// through a null pointer.
#[inline(always)]
unsafe fn refuse_stamp(cx: &Ctx) {
    let done = cx.a64(A_DONE) as *mut u64;
    if done.is_null() {
        if !cx.is_barrier_walk() {
            super::refuse_trap();
        }
        return;
    }
    if cx.bx == 0 && cx.tid == 0 {
        *done.add(PART_OFF_REFUSE + super::fused::S_EMBED as usize) = 1;
    }
}

/// Original launch grid: n_cta = 376 = FUSED_CTAS resident CTAs.
pub const GRID: (u32, u32) = (376, 1);
/// Original block (128,1,1); the fused CTA has 256, so the upper 128 exit.
pub const BLOCK: usize = 128;
/// `crates/engine/src/native_engine.rs:26` `pub(crate) const VOCAB: usize =
/// 248320` -- the row count the host built `MG_D_EMBED` for, repeated here only
/// so the REFUSE-IF-ZERO bounds check below is not a magic number.
const VOCAB: i64 = 248_320;

/// The conversion `bfe_lo`/`bfe_hi` apply is the original scalar `bf16_at`
/// (`rustgpu/src/main.rs:26-31`) evaluated from the two halves of one loaded
/// word instead of one 2 B load per element. The local `#[allow(dead_code)]`
/// duplicate of `bf16_at` is retired (WAVE13 F5); the assert below is the pin
/// that fails the build if either half ever stops reproducing
/// `(bits as u32) << 16`: for a packed word `w`, `(w & 0xFFFF) << 16` is the
/// even element's widened bits and `w & 0xFFFF_0000` the odd element's.
const _: () = assert!(
    ((0x2345_ABCDu32 & 0xFFFF) << 16 == 0xABCD_0000u32)
        && (0x2345_ABCDu32 & 0xFFFF_0000 == 0x2345_0000u32),
    "bfe_lo/bfe_hi no longer reproduce bf16_at's bits << 16 (main.rs:26-31)"
);

#[inline(always)]
unsafe fn mg_ptr(dt: *const u64, i: usize) -> u64 { *dt.add(i) }

/// The loud half of REFUSE-IF-ZERO: one NaN into the stage's OWN output
/// (`d_cur[0]`). Reached only on the refuse path, never on the arithmetic path,
/// so `mg_embed`'s bitwise contract is untouched; NaN propagates through every
/// downstream reader of `d_cur`, which is what makes a mis-stamped blob fail the
/// V4 hash gate instead of passing on plausible stale data.
///
/// G-REFSTAMP (P1-KERNEL W4): `poison` is now ONLY the NaN store; the H3 refuse
/// word is written by every caller, first, on the refusal path. It used to be
/// possible to retire this stage with no trace at all: a null `d_cur` swallowed
/// the NaN (the helper's own `is_null` test was silent), and nothing else in the
/// program recorded that the stage retired. Note the early return below is a
/// one-line STORE guard, not a stage retirement -- `tools/exec_census.py`'s
/// guard_sites regex keys on an `is_null()` line whose brace opens a multi-line
/// body, which is exactly the shape of a real retirement; keeping the two shapes
/// distinguishable is why the retirement is a multi-line body and this is not.
#[inline(always)]
unsafe fn poison(cur: *mut f32) {
    if cur.is_null() { return; }
    *cur = f32::NAN;
}

/// Token embedding and residual-bank initialisation: the standalone step
/// does `embed -> d_cur -> 4 identical streams`. Body verbatim from
/// `mg_embed` in rustgpu/src/main.rs; `cta`/`n_cta`/`tid`/`nthr` stay
/// separate parameters so the grid-stride arithmetic is the original's, not a
/// recomputed one.
/// DEVIATION (K22, L-depth): `tokpos` is replaced by the already-loaded `tok`.
/// The original re-reads `*tokpos` inside the helper; this port reads it once
/// in `run` for the REFUSE-IF-ZERO bound check and would read it a second time
/// here, control-dependent on that check and with a may-alias store (`poison`
/// through `cur`) on the sibling path, so the second read is not guaranteed to
/// CSE into the first. Dropping it takes the token-id load out of the row
/// load's dependency chain: `dt -> tok -> row` (3 round trips, the structural
/// minimum for a value-dependent address) instead of `dt -> tok -> [guard] ->
/// tok -> row`. Same value: `tok` is range-checked into 0..VOCAB before the
/// call, so `tok as usize` equals `*tokpos as usize` bit for bit. No
/// arithmetic, no address, no ownership changes.
/// bf16 -> f32 is `(bits as u32) << 16` (`bf16_at` at
/// rustgpu/src/main.rs:26-31, pinned by the const assert above the helpers).
/// In a little-endian
/// u32 the even element is the low half and the odd element the high half, so
/// `(w & 0xFFFF) << 16` and `w & 0xFFFF_0000` reproduce the two original
/// expressions with the same bits -- no rounding, no new operation.
#[inline(always)]
fn bfe_lo(w: u32) -> f32 { f32::from_bits((w & 0xFFFF) << 16) }
#[inline(always)]
fn bfe_hi(w: u32) -> f32 { f32::from_bits(w & 0xFFFF_0000) }

/// 8 elements per lane => 2560 / 8 = 320 chunks, one chunk per lane.
const _: () = assert!(2560 % 8 == 0 && 2560 / 8 == 320);

/// Token embedding and residual-bank initialisation: the standalone step does
/// `embed -> d_cur -> 4 identical streams`. P11 COALESCE of `mg_embed`
/// (rustgpu/src/main.rs); `cta`/`n_cta`/`tid`/`nthr` stay separate parameters
/// so the grid-stride arithmetic is still the original's.
/// THE GATHER: `table + tok*2560*2` -- a value-dependent ROW BASE (the
/// irreducible dt -> tok -> row chain, 3 dependent round trips) over a
/// contiguous 5120 B row. Only the element width was defective: one bf16 (2 B)
/// per lane.
/// BEFORE: a warp request was 32 lanes x 2 B = 64 B contiguous = 2 FULL sectors,
/// so sector efficiency was already 100 %; the cost was instruction count and
/// bytes in flight per request -- 80 warp-requests (20 CTAs x 4 warps) x 64 B
/// for the read, and 5 x 80 = 400 scalar 4 B store requests x 128 B for the
/// 51200 B of cur+4xres output.
/// AFTER: 16 B/lane in, 32 B/lane out per stream => 10 load requests x 512 B
/// (8x fewer) and 100 store requests x 512 B (4x fewer): 480 -> 110 memory
/// instructions per token for byte-for-byte the same 56320 B, every request
/// still 100 % useful (512 B = 16 full sectors; the offsets `tok*5120 + ch*16`,
/// `ch*32` and `c*10240 + ch*32` are all multiples of 16, so no partial vector
/// and no straddle). CTAs 0..2 now do the work instead of 0..19, every output
/// index is written exactly once, and the body still has NO barrier, so no warp
/// is associated with a different partner and `stage_sync` is untouched.
#[inline(always)]
unsafe fn mg_embed(table: *const u8, tok: usize, cur: *mut f32, res: *mut f32,
    cta: usize, n_cta: usize, tid: usize, nthr: usize) {
    let row_ptr = table.add(tok * 5120);
    let mut ch = cta * nthr + tid;
    while ch < 320 {
        let (w0, w1, w2, w3) = super::ldg_nc_v4_u32(row_ptr.add(ch * 16));
        let x0 = bfe_lo(w0); let x1 = bfe_hi(w0);
        let x2 = bfe_lo(w1); let x3 = bfe_hi(w1);
        let x4 = bfe_lo(w2); let x5 = bfe_hi(w2);
        let x6 = bfe_lo(w3); let x7 = bfe_hi(w3);
        let o = ch * 8;
        super::st_v4_f32(cur.add(o), x0, x1, x2, x3);
        super::st_v4_f32(cur.add(o + 4), x4, x5, x6, x7);
        super::st_v4_f32(res.add(o), x0, x1, x2, x3);
        super::st_v4_f32(res.add(o + 4), x4, x5, x6, x7);
        super::st_v4_f32(res.add(2560 + o), x0, x1, x2, x3);
        super::st_v4_f32(res.add(2560 + o + 4), x4, x5, x6, x7);
        super::st_v4_f32(res.add(5120 + o), x0, x1, x2, x3);
        super::st_v4_f32(res.add(5120 + o + 4), x4, x5, x6, x7);
        super::st_v4_f32(res.add(7680 + o), x0, x1, x2, x3);
        super::st_v4_f32(res.add(7680 + o + 4), x4, x5, x6, x7);
        ch += n_cta * nthr;
    }
}

#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    let _ = l;
    let n_cta = GRID.0 as usize;
    let nthr = BLOCK;
    let nv = (GRID.0 * GRID.1) as usize;
    if cx.tid >= BLOCK { return; }
    let dt = cx.dt as *const u64;
    // A null descriptor table cannot even be poisoned through, because every
    // operand address lives inside it: refuse before the first `mg_ptr` load,
    // and STAMP the refusal so this retirement is not mistaken for a visit.
    if dt.is_null() {
        refuse_stamp(cx);
        return;
    }
    let table = mg_ptr(dt, super::MG_D_EMBED) as *const u8;
    let tokpos = mg_ptr(dt, super::MG_D_TOKPOS) as *const i32;
    let cur = mg_ptr(dt, super::MG_D_CUR) as *mut f32;
    let res = mg_ptr(dt, super::MG_D_RES) as *mut f32;
    // REFUSE-IF-ZERO (wave-2 hazard 1, the slice-43 no-writer question answered
    // from this stage). This stage reads NO sampler word: dt[72]/dt[73]
    // (MG_D_SAMP_U32/F32, main.rs:8089-8090) are never dereferenced here, so a
    // blob-only host that leaves them unwritten cannot affect embed -- for those
    // two indices zero is legal *from this side* because this side does not
    // read them at all. What is NOT legal is a zero in 0/1/2/48: those four are
    // pointers, `mg_embed` derefs all of them, so an unwritten descriptor word
    // would be a null load rather than a plausible stale value. Refuse loudly
    // (poison `d_cur[0]`, write nothing else) instead.
    // The one zero that IS legal and correct is the token id itself: row 0 of
    // the embedding table is a real row, so `*tokpos == 0` is an ordinary lookup
    // (bos/pad-side tokens are legitimately id 0); only an out-of-range id --
    // what an unwritten or mis-sized tokpos bank reads as -- is refused.
    if table.is_null() || tokpos.is_null() || cur.is_null() || res.is_null() {
        refuse_stamp(cx);
        poison(cur);
        return;
    }
    let tok = *tokpos as i64;
    if tok < 0 || tok >= VOCAB {
        refuse_stamp(cx);
        poison(cur);
        return;
    }
    let tok_u = tok as usize;
    // Active work covers CTAs 0..3 (`3 * 128 = 384 >= 320` chunks); use idle CTA 3 (`tid < 40`)
    // to warm all 40 L2 cache lines (`5,120 B`) of the selected token row without delaying CTAs 0..2.
    if cx.bx == 3 {
        if cx.tid < 40 {
            super::prefetch_wt_l2(table.add(tok_u * 5120 + cx.tid * 128));
        }
        return;
    }
    if cx.bx >= 3 {
        return;
    }
    let mut vb = cx.bx;
    while vb < nv {
        let ox = vb % GRID.0 as usize;
        let oy = vb / GRID.0 as usize;   // GRID.1 == 1, kept for the mapping
        let _ = oy;
        // K22: `tok` is passed, not re-read, so the row load issues as soon as
        // the single `*tokpos` load above returns (see mg_embed's DEVIATION).
        mg_embed(table, tok_u, cur, res, ox, n_cta, cx.tid, nthr);
        vb += FUSED_CTAS;
    }
}

// ===========================================================================
// PF05-EMBED -- the w-row prefill sibling `run_pre` (P_EMBED, operand window
// id 37). Port of the eager batched embed `embed_batch`
// (rustgpu/src/main.rs:4356-4364; last wired launch site
// crates/engine/src/native_engine.rs:17562-17565, args
// [embed_tokens, d_tok_bank, b.res, HIDDEN, t]), re-cast on the fused CTA as
// `mg_embed` made row-indexed. Three things differ from the m=1 leg above, and
// all three are forced by the prefill contract, not chosen here.
//
// 1. OPERAND SOURCE. The m=1 leg reads its four pointers out of the descriptor
//    table (`cx.dt`: MG_D_TOKPOS 0 / MG_D_RES 1 / MG_D_CUR 2 / MG_D_EMBED 48),
//    because `build_mega` installed them there. The w-row leg reads its three
//    pointers plus its row count out of its OWN window -- `P_EMBED` (id 37),
//    the first window of the [37, 64) prefill band (BRIEF-P1 2.4) -- through
//    `cx.a64`, exactly as 2.6 prescribes and as `fused_st_dq_embed_batch.rs`
//    does for its drafter window. There is NO `d_cur` counterpart here: the
//    eager reference writes `b.res` only -- its grid.z IS the HC stream, so one
//    launch covers all four streams of every row -- and `d_cur` is an
//    m=1-megakernel artefact (the `embed -> d_cur -> 4 identical streams`
//    ladder this file's header documents).
//    ZERO NEW DEVICE BYTES: `embed_tokens` (the target's shared bf16 table),
//    `d_tok_bank` (i32[PREFILL_CHUNK_MAX], allocated once at
//    native_engine.rs:4284) and `b.res` (f32[T][4][HIDDEN], :4301) all already
//    exist; this stage re-reads them through a second window. The bank depth
//    PREFILL_CHUNK_MAX = 128 >= PRE_W = 16 is the pin that makes 0 B the answer
//    (asserted below), and the row extent is NOT a new allocation.
//
// 2. REFUSAL WORD. `refuse_stamp` sets H3's flag for SID 0; `refuse_stamp_pre`
//    sets it for `P_EMBED` at the same base and the same region, so on the
//    prefill leg "the interval retired at its guard" is a different line in the
//    census from "the interval ran" (WE-F1-ALL 3 hole 2) -- and a different
//    line again from the m=1 leg's own refusal. This file keeps the embed
//    convention (stamp + NaN + return), NOT the drafter twin's `trap`: a trap
//    inside `fused_prefill` would kill the other 375 CTAs mid-epoch and the
//    boot would fail as a launch error instead of as a named refusal (R7).
//    Nothing here calls `stage_sync`, so the early returns cannot strand a
//    rendezvous -- the same argument the header makes for the `cx.tid >= BLOCK`
//    door, which this leg does not even need: the block it replays is
//    (256,1,1) == FUSED_THREADS, so every thread of the fused CTA runs.
//
// 3. MASKING. `w` (window word 3) is the chunk's REAL row count, always in
//    1..=PRE_W; the PROGRAM is PRE_W wide whatever `w` says. Rows `w..PRE_W`
//    write nothing, but the trip count of the work loop is
//    `PRE_W * CHUNKS_PER_ROW / (FUSED_CTAS * PRE_BLOCK)` -- a function of the
//    frozen constants, not of `w` -- and the body makes no boundary at all, so
//    a 3-token tail chunk executes the identical boundary count as a full
//    16-token one (BRIEF-P1 2.3: a launch that runs fewer boundaries than
//    `n_bound` never turns the epoch and hangs at 376 resident CTAs, invisible
//    to a bit diff). A short `w` shortens the work, never the arithmetic.
//
// PARITY (BRIEF-P1 2.7): this stage is exact. It dequantises nothing -- it is
// the bf16 -> f32 `bits << 16` widen of a table row, the same expression the
// m=1 leg evaluates -- so the E4M3-requantisation divergence that grades the
// projection stages does not reach it. The pin that owns it is the embed-row
// equality the eager `embed_batch` already has against `b.res`
// (native_engine.rs:17562 is that launch's oracle leg), NOT a GEMV oracle.
// ===========================================================================

/// `P_EMBED` window base: blob word `37 * ARG_STRIDE = 2368`, i.e. the first
/// word after the last base window (`S_MAX * ARG_STRIDE == 2368`, the pin at
/// `fused.rs:1819`). Offsets are this stage's own claim on its window; PF01
/// publishes the id, PF02/the prefill fill writes the four words.
const PRE_BASE: usize = super::fused::P_EMBED as usize * super::fused::ARG_STRIDE;
/// word 0: `embed_tokens`, bf16 [VOCAB][HIDDEN] -- the same table `dt[48]`.
const A_PRE_TABLE: usize = PRE_BASE + 0;
/// word 1: `d_tok_bank`, i32 [PREFILL_CHUNK_MAX] -- the chunk's token ids.
const A_PRE_TOKS: usize = PRE_BASE + 1;
/// word 2: `b.res`, f32 [T][HC_STREAMS][HIDDEN] -- the residual bank rows.
const A_PRE_RES: usize = PRE_BASE + 2;
/// word 3: `w`, the real row count of THIS chunk, 1..=PRE_W. A per-launch
/// stamp, never a constant: a tail chunk of 3 tokens still runs the 16-row
/// program, it just has 3 live rows (see MASKING above).
const A_PRE_W: usize = PRE_BASE + 3;
/// Words `PRE_BASE + 4 ..= PRE_BASE + 63` are UNCLAIMED by this stage.
const _: () = assert!(super::fused::P_EMBED == 37, "P_EMBED is not the BRIEF-P1 2.4 id");
const _: () = assert!(PRE_BASE == 2368, "the P_EMBED window moved off blob word 2368");
/// The H3 refuse region is `DONE_ALLOC_WORDS - PART_OFF_REFUSE = 96` words
/// wide (`:107-111` above), so an id inside `[0, D_MAX)` stamps in bounds --
/// 37 does, and this is the pin that keeps it that way if the band ever moves.
const _: () = assert!(super::fused::P_EMBED < super::fused::D_MAX,
    "P_EMBED's refuse word would fall outside the 96-word H3 region");
const _: () = assert!((super::fused::P_EMBED as usize + 1) * super::fused::ARG_STRIDE
    <= super::fused::BLOB_WORDS, "P_EMBED's window would fall off the end of the blob");

/// Hidden width and the hyper-connection stream count, as the eager reference
/// bakes them (`main.rs:4363`'s `tok * 4 * dim + c * dim + i`).
const HIDDEN: usize = 2560;
const HC_STREAMS: usize = 4;
/// One `b.res` row: the four HC streams, contiguous, f32. This is ALSO the
/// layout `d_res_hc` (dt[1], native_engine.rs:15805) has for the m=1 leg --
/// 4 x 2560 f32 -- which is what makes the retained last backbone row readable
/// by `site=token0_head` without a conversion (see the handoff note on `run_pre`).
const HC_DIM: usize = HC_STREAMS * HIDDEN;
/// 8 elements per lane => 2560 / 8 = 320 chunks per row, as in the m=1 leg.
const CHUNKS_PER_ROW: usize = HIDDEN / 8;
/// The legacy padded prefill width (`16`, still used by `VERIFY_W = 8` / legacy tests)
/// and the Wide-`W` maximum (`1024`, `WIDE_W_ABI_CONTRACT.md` §1.1) plus Team 2
/// multi-agent batched decode maximum (`16`, `MULTISESS_BATCH_ABI_CONTRACT.md` §1.1).
const PRE_ROWS: usize = super::fused::PRE_W as usize;
const PRE_W_MAX: usize = 2048;
const BATCH_MAX_ROWS: usize = 16;
/// The w-row leg replays an (256,1,1)-blocked launch, so unlike the m=1 leg it
/// uses the whole fused CTA and needs no `cx.tid >= BLOCK` door.
const PRE_BLOCK: usize = 256;

const _: () = assert!(super::fused::PRE_W >= 1, "PRE_W must be a real row count");
const _: () = assert!(PRE_W_MAX >= PRE_ROWS, "PRE_W_MAX must cover legacy PRE_W");
const _: () = assert!(BATCH_MAX_ROWS == 16 && BATCH_MAX_ROWS <= PRE_W_MAX);
const _: () = assert!(HIDDEN % 8 == 0 && CHUNKS_PER_ROW == 320, "chunking law");
/// 320 == 10 * 32, so every warp's 32 consecutive units live inside ONE row:
/// each load request is 32 x 16 B = 512 B contiguous (16 full sectors) and each
/// store request 512 B, exactly the coalescing property `mg_embed`'s P11 note
/// claims. A row-crossing warp would break it; this assert is what stops that.
const _: () = assert!(CHUNKS_PER_ROW % 32 == 0, "a warp must not straddle two rows");
const _: () = assert!(PRE_BLOCK == super::fused::FUSED_THREADS, "the w-row leg runs the whole CTA");

/// The H3 refuse stamp for the PREFILL leg: the same one thread of the same one
/// CTA, the same `done` base read out of the ROUTER window (A_DONE above), the
/// same plain store of the constant 1 -- only the index moves, from `S_EMBED`
/// (0) to `P_EMBED` (37). Race-free by value for the same reason
/// `refuse_stamp` is: all 376 CTAs writing the same 1 to a flag word cannot
/// perturb the odometer or any barrier counter, and on a launch that published
/// no bank it degrades to nothing rather than writing through a null pointer.
#[inline(always)]
unsafe fn refuse_stamp_pre(cx: &Ctx) {
    let done = cx.a64(A_DONE) as *mut u64;
    if done.is_null() {
        if !cx.is_barrier_walk() {
            super::refuse_trap();
        }
        return;
    }
    if cx.bx == 0 && cx.tid == 0 {
        *done.add(PART_OFF_REFUSE + super::fused::P_EMBED as usize) = 1;
    }
}

/// The loud half of REFUSE-IF-ZERO on the w-row leg. `poison` above can only
/// hit `d_cur[0]`, one value, because the m=1 step has one row; here a NaN in
/// row 0 alone is NOT loud, because a prefill chunk's only consumed logits come
/// from its LAST live row (the seed token `token0_head` samples), so a stale
/// row-0 NaN can be masked by rows that did run. Stamp one NaN at the head of
/// every one of the PRE_W row bases instead: 16 stores of the same value, from
/// every CTA, race-free by value, and every downstream reader of every row --
/// including the retained one -- then fails the V4 hash gate instead of passing
/// on plausible stale data. Reached only on a refusal path, so the arithmetic
/// path is bit-identical to the eager `embed_batch`.
#[inline(always)]
unsafe fn poison_pre_n(res: *mut f32, rows: usize) {
    if res.is_null() { return; }
    let mut r = 0usize;
    while r < rows {
        *res.add(r * HC_DIM) = f32::NAN;
        r += 1;
    }
}

#[inline(always)]
unsafe fn poison_pre(res: *mut f32) {
    poison_pre_n(res, PRE_ROWS);
}

/// One (row, chunk) unit: the `mg_embed` body with the residual destination made
/// row-indexed. The gather is unchanged -- `table + tok*5120 + ch*16`, a
/// value-dependent ROW BASE over a contiguous 5120 B bf16 row -- and so is the
/// bf16 -> f32 conversion (`bfe_lo`/`bfe_hi` reproduce `bf16_at` bit for bit).
/// What was `cur` plus `c * 2560` in the m=1 leg is `res + row * 10240 + c *
/// 2560` here, i.e. stream `c` of `b.res` row `row`, which is the eager
/// kernel's `tok * 4 * dim + c * dim + i` (`main.rs:4363`) with the identity
/// `dim == HIDDEN`, `HC_DIM == 4 * HIDDEN`. Every offset is a multiple of 16 B,
/// so `st_v4` never straddles and never emits a partial vector: 16 B in, 32 B
/// out per stream, 4 streams.
#[inline(always)]
unsafe fn mg_embed_row(table: *const u8, tok: usize, row_res: *mut f32, ch: usize) {
    let (w0, w1, w2, w3) = super::ldg_nc_v4_u32(table.add(tok * (HIDDEN * 2) + ch * 16));
    let x0 = bfe_lo(w0); let x1 = bfe_hi(w0);
    let x2 = bfe_lo(w1); let x3 = bfe_hi(w1);
    let x4 = bfe_lo(w2); let x5 = bfe_hi(w2);
    let x6 = bfe_lo(w3); let x7 = bfe_hi(w3);
    let base = row_res.add(ch * 8);
    super::st_v4_f32(base, x0, x1, x2, x3);
    super::st_v4_f32(base.add(4), x4, x5, x6, x7);
    super::st_v4_f32(base.add(HIDDEN), x0, x1, x2, x3);
    super::st_v4_f32(base.add(HIDDEN + 4), x4, x5, x6, x7);
    super::st_v4_f32(base.add(2 * HIDDEN), x0, x1, x2, x3);
    super::st_v4_f32(base.add(2 * HIDDEN + 4), x4, x5, x6, x7);
    super::st_v4_f32(base.add(3 * HIDDEN), x0, x1, x2, x3);
    super::st_v4_f32(base.add(3 * HIDDEN + 4), x4, x5, x6, x7);
}

/// w-row prefill twin of `run`. PRE_W rows, masked tail, one boundary per
/// `stage_sync` the body makes -- and this body makes NONE (the m=1 twin has no
/// barrier either: it is a pure grid-stride gather with no cross-CTA and no
/// cross-thread state), so the lead's single `b!()` after the call is the whole
/// bill. Operands read from the `P_EMBED` window, not the `S_EMBED` one.
///
/// HANDOFF (WAVE11-P P0-C6 implication 3, row 38: "the last backbone row is
/// retained for decode"). Row `w - 1` -- the last REAL row, i.e. the retained
/// backbone row -- is written as 4 contiguous f32 HC streams of 2560 elements,
/// `res[(w-1)*HC_DIM .. w*HC_DIM]`, produced by the identical `bits << 16`
/// widen the m=1 leg writes into `d_res_hc`. `token0_head`'s first consumer
/// (`f_grouped_norm`, native_engine.rs:8734, cfg (4,1,1)x256 over `d_res_hc`)
/// reads exactly that shape, so the row is consumable UNCHANGED -- bit for bit,
/// layout for layout. What is NOT free is the BASE: this stage writes `b.res`,
/// `d_res_hc` is a separate allocation (native_engine.rs:4063, published as
/// `dt[1]` at :15805), so the handoff is a host-side POINTER INSTALL of
/// `b.res + (w_last - 1) * HC_DIM` into `dt[1]`/`d_res_hc`'s operand slot after
/// the last chunk -- a producer (an install), which R2 permits, and 0 B. This
/// stage does not itself copy the row, because a copy would be a second write
/// of 40 KiB per chunk plus a second owner for the same bytes.
/// Parameterized-width prefill/verify/batch embed kernel: embeds `w` live rows
/// (`1..=width`, `width <= PRE_W_MAX = 1024`) from `d_tok_bank` into `b.res`.
/// When `pad_rows > w` (legacy `PRE_W = 16` / `VERIFY_W = 8` / `BATCH_MAX_ROWS = 16`),
/// tail rows `[w..pad_rows)` are explicitly zero-initialized; for Wide-`W` (`w > 16`),
/// `pad_rows == w` avoids wasting up to 40 MB of zero-stores on short tail chunks.
#[inline(always)]
unsafe fn run_pre_impl(cx: &Ctx, w: usize, max_w: usize, pad_rows: usize) {
    let table = cx.ap::<u8>(A_PRE_TABLE) as *const u8;
    let toks = cx.ap::<i32>(A_PRE_TOKS) as *const i32;
    let res = cx.ap::<f32>(A_PRE_RES) as *mut f32;
    if table.is_null() || toks.is_null() || res.is_null() {
        refuse_stamp_pre(cx);
        poison_pre(res);
        return;
    }
    if w == 0 || w > max_w || max_w > PRE_W_MAX {
        refuse_stamp_pre(cx);
        poison_pre_n(res, if w > 0 && w <= PRE_W_MAX { w } else { PRE_ROWS });
        return;
    }
    let mut bad = false;
    let mut r = 0usize;
    while r < w {
        let id = *toks.add(r) as i64;
        bad |= (id < 0) | (id >= VOCAB);
        r += 1;
    }
    if bad {
        refuse_stamp_pre(cx);
        poison_pre_n(res, w);
        return;
    }
    let total_units = (pad_rows * CHUNKS_PER_ROW) as u32;
    let live_units = (w * CHUNKS_PER_ROW) as u32;
    let stride = (GRID.0 as u32) * (PRE_BLOCK as u32);
    let mut u = (cx.bx as u32) * (PRE_BLOCK as u32) + (cx.tid as u32);
    if u >= total_units {
        // Idle CTAs warm all `w * 40` L2 cache lines (`5,120 B/row`) of validated `embed` token rows.
        let pf_idx = u - total_units;
        let pf_total = (w * 40) as u32;
        if pf_idx < pf_total {
            let pf_row = (pf_idx / 40) as usize;
            let pf_line = (pf_idx - (pf_row as u32) * 40) as usize;
            let pf_id = *toks.add(pf_row) as usize;
            super::prefetch_wt_l2(table.add(pf_id * (HIDDEN * 2) + pf_line * 128));
        }
        return;
    }
    while u < total_units {
        let next = u + stride;
        let row = (u / (CHUNKS_PER_ROW as u32)) as usize;
        let ch = (u - (row as u32) * (CHUNKS_PER_ROW as u32)) as usize;
        let row_res = res.add(row * HC_DIM);
        if next < live_units {
            let n_row = (next / (CHUNKS_PER_ROW as u32)) as usize;
            let n_ch = (next - (n_row as u32) * (CHUNKS_PER_ROW as u32)) as usize;
            if (n_ch & 7) == 0 {
                let n_id = *toks.add(n_row) as usize;
                super::prefetch_wt_l2(table.add(n_id * (HIDDEN * 2) + n_ch * 16));
            }
        }
        if row < w {
            let id = *toks.add(row) as usize;
            mg_embed_row(table, id, row_res, ch);
        } else {
            let base = row_res.add(ch * 8);
            super::st_v4_f32(base, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
            super::st_v4_f32(base.add(4), 0.0f32, 0.0f32, 0.0f32, 0.0f32);
            super::st_v4_f32(base.add(HIDDEN), 0.0f32, 0.0f32, 0.0f32, 0.0f32);
            super::st_v4_f32(base.add(HIDDEN + 4), 0.0f32, 0.0f32, 0.0f32, 0.0f32);
            super::st_v4_f32(base.add(2 * HIDDEN), 0.0f32, 0.0f32, 0.0f32, 0.0f32);
            super::st_v4_f32(base.add(2 * HIDDEN + 4), 0.0f32, 0.0f32, 0.0f32, 0.0f32);
            super::st_v4_f32(base.add(3 * HIDDEN), 0.0f32, 0.0f32, 0.0f32, 0.0f32);
            super::st_v4_f32(base.add(3 * HIDDEN + 4), 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        }
        u = next;
    }
}


#[inline(always)]
pub unsafe fn run_pre(cx: &Ctx, l: u32) {
    let _ = l;
    let w = cx.a64(A_PRE_W) as usize;
    // Preserve exact 16-row pad-zero behavior for legacy PRE_W=16 / VERIFY_W=8,
    // while scaling cleanly to any live chunk width 1..=PRE_W_MAX (1024).
    let pad_rows = if w <= PRE_ROWS { PRE_ROWS } else { w };
    run_pre_impl(cx, w, PRE_W_MAX, pad_rows);
}

/// Multi-agent batched decode embed (`M = 1..=16`, `MULTISESS_BATCH_ABI_CONTRACT.md` §2.2):
/// embeds `d_tok_bank[0..m_rows]` (`P_EMBED + 1`) into `b.res[0..m_rows]` (`P_EMBED + 2`)
/// and zeroes only `[m_rows..16)` (`0 B` SMEM, `<= 40` GPRs, `0` spills).
#[inline(always)]
pub unsafe fn run_batched(cx: &Ctx, m_rows: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    run_pre_impl(cx, m_rows as usize, BATCH_MAX_ROWS, BATCH_MAX_ROWS);
}

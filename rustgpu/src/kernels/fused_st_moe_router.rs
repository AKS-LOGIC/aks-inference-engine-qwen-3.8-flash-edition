// Stage `moe_router` (id S_MOE_ROUTER = 16, SID*64 = slots 1024..1088).
// Contract: ../fused.rs. Three bodies, run in this order inside run():
//
//   [A1] main.rs `router_topk10`      grid (1,1,1)  block 32
//   [B]  main.rs `moe_expert_index`   grid (1,1,1) block 512
//   [C]  main.rs `moe_group_index`    grid (1,1,1) block 512
//   Bodies duplicated, never modified; only coordinates/pointers substituted.
//   ANCHORS: cite the FUNCTION NAME, not a main.rs line number. Slice 3 owns
//   main.rs and it is being edited while this slice runs (its line numbers
//   moved ~90 lines during this audit), so the audit-time body ranges live in
//   record/fuse/cert/moe_router.md section 2 and are deliberately not repeated
//   here where they would rot.
//
// [A2] `quantize_a4_shared` (the (40,1,1)x(4,1,1) act quant that filled
// d_a4/d_asc) USED to live here because eager node 28 queues it back-to-back
// with `f_router_topk` in one barrier-free graph node
// (crates/engine/src/native_engine.rs `moe_stages_cert`, `tstage(timed, 28,
// ...)`, the `f_router_topk` + `f_quant_shared` launch pair). It is DELETED by
// this slice: spine slice 10 ported the identical body as its own stage
// `S_QUANT_SHARED` (36, fused_st_quant_shared.rs, slots 2304..2308) and the
// lead wired `fused_st_quant_shared::run` as the barrier-free tail of THIS
// stage's last interval (fused.rs, the +17 tails), so the copy here was pure
// idempotent dead work — and after this deletion the quant runs exactly once
// per token, with no second writer racing GU's read of d_a4/d_asc.
//
// INTERVAL 1 is now [A1] ALONE. It keeps its own grid boundary (internal
// barrier j=1) for two reasons that are not negotiable: d_slot/d_rweights are
// grid-wide inputs of [B] (different lane sets inside the same CTA) and of
// S_MOE_GU (+18) in every CTA; and ROUTER_INTERNAL = 2 / BPL_DECODE = 20 /
// n_bound = 973 is the frozen contract geometry, so a stage may not add or
// drop a boundary here.
//
// WHAT FEEDS [A1]: the 512 router logits are produced by the PREVIOUS interval,
// `router_sh_gateup` (main.rs, launched by native_engine.rs `moe_stages_cert`'s
// `tstage(timed, 27, ...)`, :9373 at capture), which is
// ported in its OWN file `fused_st_moe_gateup.rs` (id S_MOE_GATEUP = 35, slots
// 2240..2304). NOTHING HERE DUPLICATES THAT BODY: this stage reads its output
// buffer (`d_router_logits`, slot A_LOGITS = 1045) and never touches gate_w.
// PROOF OF THE LOGIT ARM (slice 11 audit): the eager decode ladder produces
// d_router_logits with `router_sh_gateup` (the merged arm: tstage 27,
// native_engine.rs:9373) and consumes them with `router_topk10`
// (tstage 28, :9374-9376); the fused program runs the ported gateup, then this
// [A1], i.e. the SAME producer/consumer pair with the SAME add-association, so
// d_slot/d_rweights match. Two mechanical facts back that, not a persuasive
// one: (i) [A1] contains NO reduction over K at all — it only compares the 512
// already-summed bits and then softmaxes the 10 winners (one `sub`, ten `exp`,
// a 10-term serial `+=`, one `div`), so the association question is entirely
// "who produced the logits", and after this slice the answer is gateup for both
// eager and fused; (ii) the normalized token multiset of [A1] is EQUAL to eager
// `router_topk10`'s — 63 operator / 4 literal / 5 call tokens, zero difference
// — and [B]/[C] likewise (48/0/4 exact for [C]; [B] 53 vs 49 with the 4-token
// surplus all on the two staged-read lines, no literal and no call difference).
// The normalization rules and the residual line are tabulated in
// record/fuse/cert/moe_router.md §3, so the claim is re-runnable, not asserted. The only
// alternative eager producer, `f_gemv_bf16_row4` in `moe_step`'s non-merged
// arm, is not modelled by any stage: a host that boots with trunk_nvfp4=0 or
// AKS_SH_ROW=0 is not comparable to the fused ladder (V4 anchor caveat).
//
// CITATION DRIFT: every `native_engine.rs:NNNN` here is a capture, not a
// promise — slice 1 edits that file concurrently and its numbers moved ~315
// lines during this audit. Anchor on the quoted name; the ranges are also
// re-listed, as captured by slice 11, in record/fuse/cert/moe_router.md §1-§2.
//
// The old [A] `router_gate_top10` (main.rs) is GONE from this stage: [A] is now
// [A1], which CONSUMES gateup's logits instead of recomputing them. It is not
// the wired decode router — the function is loaded at native_engine.rs:2110 as
// `f_router` and never launched (its only other reference is the :2623 field
// list); the sole caller is the PTX oracle (16 experts x dim 32). Worse, it
// computes the logits itself with a scalar `for k in 0..dim` serial dot, a
// different reduction tree from router_sh_gateup's four-warp K split plus
// `SG[0]+SG[1]+SG[2]+SG[3]`, so keeping it would have produced different
// d_slot/d_rweights bits than the wired path for every layer. Its selection
// sort ties the SAME way as router_topk10 (strict `>`, lowest index wins), so
// the divergence is purely the logit bits, which is exactly why a
// re-expressing port was not enough and the arm had to go.
// DELETIONS THIS FIX IMPLIES (not this file's to make):
//   * slice 1 (`native_engine.rs`): drop the `f_router` field (:1455), the
//     `load_function("router_gate_top10")` (:2110) and the :2623 list entry.
//   * slice 3 (`main.rs`): either delete `router_gate_top10` together with its
//     oracle block, or keep both and label the kernel oracle-only; nothing in
//     the fused program may ever call it. Slice 80 must then drop it from
//     ARGS-SLOT-MAP.md's live table.
//   * THIS file (slice 11, done): the duplicated [A2] quantise body is deleted
//     here now that stage 36 runs it; 1031/1035/1046/1047 (A_X/A_DIM/A_A4/
//     A_ASC) keep their host values but become inert window reservations —
//     slice 6 may stop filling them once the ARGS-SLOT-MAP is regenerated.
//     BLOCKER THAT DELETION EXPOSES: slice 6 documents slots 2304..2308 in
//     fused_args_ffn.rs `mod quant_shared` but its own file header says the
//     window "is deliberately NOT filled here", so until slice 6 fills them
//     nothing in the fused program writes d_a4/d_asc at all (cert §6 item 4,
//     `RESULT.md` B1). Slice 6's fill comment above
//     `set(blob, S_MOE_ROUTER, router::A_LOGITS, ..)` still reads "[A2] writes
//     the nvfp4 act pair", which this deletion makes stale — its reword is
//     slice 6's, and it is cited by NAME here because that file moved ~90 lines
//     under the concurrent wave while this slice ran.
//
// Host call sites:
//   [A1] crates/engine/src/native_engine.rs `moe_stages_cert`, the `tstage(
//     timed, 28, ...)` node that launches `f_router_topk` (:9374-9376; the
//     paired `f_quant_shared` at :9377-9379 in the same node is the [A2] that
//     this slice deleted in favour of stage 36).
//   [B] crates/engine/src/native_engine.rs:9293-9296, inside `moe_union_stages`
//       (fn :9286), reached only when `moe_union_on()` (:9387); batch/prefill
//       twin at :5629-5632. cfg1((1,1,1),(512,1,1)).
//   [C] crates/engine/src/native_engine.rs:9297-9300 (same two sites; the
//       batch twin's group launch is :5633), cfg1((1,1,1),(512,1,1)).
//   GAP (documented, not invented): [B]/[C] are the UNION arm's index build.
//   With the fused oracle's required AKS_MOE_UNION=0 the wired path runs
//   neither, and nothing reads mu_el/mu_mo/mu_ms/mu_go/mu_gc/mu_gs/mu_ng. They
//   stay here because the lead's program geometry counts their two barriers in
//   BPL/n_bound (fused.rs `ROUTER_INTERNAL`, `BPL_DECODE`), so dropping them
//   would need a fused.rs edit; the cost is two extra grid barriers plus dead
//   work, never a bit.
//
// GAP (not this file's to close, and it is NOT a staleness any more): the eager
// node 30 `gemv_nv_row4(cm.sh_down[l], cm.sh_down_s[l], d_sh_m -> d_sh_out)` is
// S_MOE_SHDOWN (26) and `fused_st_moe_shdown.rs` has landed, so `d_sh_out` —
// read by S_MOE_DOWN's finalize (`sh_out[col] * sigmoid(gate_scalar)`) — does
// have a producer in the fused program. What it does NOT have yet is a legal
// barrier: that stage synchronises on (id 0, count 128) inside THIS stage's
// last interval, whose other arrivals are [C]'s (id 0, count 256). One
// (id, count) per interval is the contract, so slice 9 must move its `bar()` to
// `cx.sync_n_id(1, 128)`; the collision is recorded in fused.rs's tail comment
// and here because this file owns the interval it lands in.
//
// ARG PLAN (slot -> host expression that produces the value), base = 16*64:
// SLOT WINDOW AUDIT: SID 16 owns [16*64, 16*64+64) = [1024, 1088). Every
//   index this file names is `AB + n` with n <= 23, i.e. the used range is
//   1024..1047 (24 slots) and 1048..1087 (40 slots) is untouched reservation.
//   17 of the 24 are read at runtime (1024..1027, 1032..1034, 1036..1045); the
//   other seven — 1028/1029/1030 (k-stage, bpl, gate_w) and 1031/1035/1046/1047
//   (the deleted [A2]'s four operands) — are named only by the
//   `const _: [usize; 7]` below. Nothing in this file reads or writes outside
//   the window, and no other stage's AB reaches into it (host-side agreement:
//   crates/engine/src/fused_args_ffn.rs `mod router`, which mirrors these exact
//   24 offsets and asserts the same base).
//   1024+0  A_DONE   -> done  counter base  (the *mut u64 fused_decode takes)
//   1024+1  A_GRP    -> grp   counter base
//   1024+2  A_EPOCH  -> epoch counter base (device-resident launch index)
//   1024+3  A_NBOUND -> baked n_bound of this launch (u64, same value as the
//                       `n_bound` kernel argument of fused_decode)
//   1024+4  A_KSTAGE -> INERT (baked, never read: the program is non-uniform,
//                       so the lead's running `k` passed as `k_base` wins)
//   1024+5  A_BPL    -> INERT (same reason)
//   1024+6  A_GATE_W -> INERT since [A] became [A1]: gate_w belongs to
//                       S_MOE_GATEUP (fused_st_moe_gateup.rs reads it from
//                       cx.wt[l*84 + MG_W_ROUTER]), this stage only reads the
//                       logits it wrote.
//   1024+7  A_X      -> INERT: was [A2]'s input model.d_cur.device_ptr()
//                       (f32 [2560]); stage 36 reads it from its own 2304.
//   1024+8  A_SLOT_MAP -> model.d_slot.device_ptr()                (i32 [10])
//   1024+9  A_RW       -> model.d_rweights.device_ptr()            (f32 [10])
//   1024+10 A_NE       -> 512 as u64 (n_experts; both wired launches pass 512)
//   1024+11 A_DIM      -> INERT: was [A2]'s k = 2560 (`k` of the host literal
//                        at the deleted launch); stage 36 takes it in 2308.
//   1024+12 A_NSEL     -> (10 * t) as u64 (decode t = 1 -> 10). LIVE for [B]
//                        as the selection count; it was ALSO [A2]'s `m_blocks`,
//                        where the wired launch passed the literal 10 — the
//                        same value at t = 1, the fused oracle's shape.
//   1024+13 A_EL       -> model.mu_el.device_ptr()                 (i32 [512])
//   1024+14 A_MO       -> model.mu_mo.device_ptr()                 (i32 [513])
//   1024+15 A_MS       -> model.mu_ms.device_ptr()                 (i32 [10*t])
//   1024+16 A_NK       -> model.mu_nk.device_ptr()                 (i32 [1])
//   1024+17 A_GO       -> model.mu_go.device_ptr()                 (i32 [512])
//   1024+18 A_GC       -> model.mu_gc.device_ptr()                 (i32 [10*t])
//   1024+19 A_GS       -> model.mu_gs.device_ptr()                 (i32 [16*10*t])
//   1024+20 A_NG       -> model.mu_ng.device_ptr()                 (i32 [1])
//   1024+21 A_LOGITS   -> model.d_router_logits.device_ptr()       (f32 [512])
//   1024+22 A_A4       -> INERT: was [A2]'s output model.d_a4 (u8 codes); stage
//                        36 writes it from its own slot 2305.
//   1024+23 A_ASC      -> INERT: was [A2]'s output model.d_asc (u8 scales);
//                        stage 36 writes it from its own slot 2306.
//   1024+24..1087 unused. Slots 1024+21/22/23 name the same buffers the fused
//   `dt` table already carries (MG_D_ROUTER=25, MG_D_A4=28, MG_D_ASC=29,
//   build_mega native_engine.rs:8302-8306), so a host may fill them from there.
//   No slot here is layer-dependent any more (A_GATE_W was the last one), so
//   the body ignores `l`.
//
// GRID/BLOCK/SH_F32 per kernel:
//   [A1] grid (1,1,1) x 32, shared SH i32[2]      -> arena words 0..2, plus
//        2..12 as f32 = the K18 top-10/exps staging (lane 0 only, interval 1
//        only; SH_F32 is UNCHANGED at 2048 so no byte of SMEM is added)
//   [B]  grid (1,1,1) x 512, shared CNT/PRE/RANK/OFF i32[512] each
//   [C]  grid (1,1,1) x 512, shared CNT/PRE i32[512] each
// The fused stage runs them as VIRTUAL CTAs (vb = cx.bx, vb += 376) in a
// BLOCK-256 CTA with SH_F32 = 2048 arena words: [A1] SH at 0..2 as i32 and its
// K18 staging at 2..12 as f32, [B] at
// 0..2048 as i32, [C] at 0..1024 as i32. [A1]'s two words are dead before [B]
// starts (the boundary between them is a full grid barrier and the arena is
// CTA-private), and S_MOE_GATEUP is in its own interval, so nothing overlaps.
// The two tail bodies the lead hangs off this stage's last interval use no
// arena at all (S_QUANT_SHARED) or arena words 2080..2100 (S_MOE_SHDOWN), so
// the 2048-word ceiling here and their ranges stay disjoint.
//
// BLOCK SHAPE (the originals were 32 / 512 threads; why 256 is still
// bit-identical): every one of them indexes work by thread id only.
//   [A1] the original block IS warp 0 (blockIdx.x-only, threadIdx_x = lane).
//       `cx.tid < 32` selects exactly those lanes (cx.tid = threadIdx_y*32 +
//       threadIdx_x), the lane/16-value split, the `shuffle_down_f32` tree and
//       the strict `>` tie-break are verbatim, and both `sync_threads()` become
//       `cx.sync_n(32)` so the other 224 threads never join the partial
//       barrier (fused.rs `Ctx::sync_n`, main.rs `stage_sync`'s id-15 note). The other 224 threads do
//       nothing until the stage's `stage_sync`, which is barrier id 2.
//   [B],[C] each fused lane replays the virtual thread ids vt = tid, tid+256.
//       The Hillis-Steele scans are index-wise: for every step the reads
//       PRE[vt-step]/RANK[vt-step] (or PRE[vt-step]) of BOTH vt happen before
//       the barrier and the `+=` of both afterwards, exactly the original's
//       read-all/write-all split, so no association is changed. All other
//       phases are disjoint per-index writes (CNT, OFF, memb_off, expert_list,
//       memb_slot, grp_off, grp_cnt, grp_slot) with the original's barriers and
//       ascending-slot scan loop `while i < ns` preserved.
//   [B],[C] keep CTA-wide `thread::sync_threads()` (all 256 threads reach
//   them, nothing is gated), so no sync_n is needed there.
//
// INTERNAL BOUNDARIES: 2 — after [A1] and after [B]. [A1]->[B] is needed
// because d_slot/d_rweights are written by CTA 0's lanes 0..32 and read by all
// 512 virtual threads of [B] in every CTA (and by S_MOE_GU); [B]->[C] because
// mu_mo/mu_ms are grid-wide. The lead's own `b!()` after run() + its two tails
// orders [C] against S_MOE_GU.
// BARRIER LEDGER (one (id, count) per interval; contract "never mix counts on
// id 0 inside an interval", and id 2 is stage_sync's own rendezvous and is
// NEVER taken by a body):
//   interval 1  [A1]               id 0 / count 32, 2 arrivals (both
//                                  `sync_threads` of router_topk10), CTA 0
//                                  only; the other 375 CTAs arrive nowhere.
//                                  Folding gateup's id 0 / count 128 in here,
//                                  or giving [A1] a full-CTA barrier, is the
//                                  deadlock.
//   interval 2  [B]                id 0 / count 256, 4 arrivals (all 256
//                                  threads of CTA 0 are inside the replay loop,
//                                  none gated).
//   interval 3  [C] + the lead's two tails: S_QUANT_SHARED contributes 0
//               barriers and 0 arena words (harmless), `thread::sync_threads()`
//               and the lead's b!() are (0,256); S_MOE_SHDOWN contributes
//               id 0 / count 128, WHICH IS THE ONE VIOLATION LEFT IN THIS
//               INTERVAL and is slice 9's one-line fix (`sync_n_id(1, 128)`) —
//               recorded again under GAP above, not editable from here.
//   boundaries  j=1, j=2           stage_sync -> id 2 + `done[0]`, stage slot
//                                  0, the same counter line the lead's b!()
//                                  uses.
// VERDICT ON THE MIXED COUNTS (slice 3 asked whether (0,32) in [A1] beside
// (0,256) in [B]/[C] is legal, since this file is the only stage that mixes
// them): LEGAL AS IT STANDS, no unification needed, because the counts never
// coexist inside one interval — CONTRACT.md forbids mixing them *within* an
// interval, and this stage's three intervals are cut by its two internal
// boundaries. main.rs `stage_sync`'s own invariant note is the authority and
// says so for exactly this file: both of its `bar.sync 2` are reached by ALL
// 256 threads of EVERY CTA on EVERY call (`boundary()` is invoked at the top
// level of run(), outside the `if cx.tid < 32` gate, so [A1]'s 224 idle lanes
// take it too), which makes a boundary a full-CTA convergence — the second
// shape CONTRACT.md admits — and it names "the router's `sync_n(32)` [A1] and
// `sync_threads()` [B]/[C]" as the worked example of id-0 uses that are ordered
// in time and therefore never overlap. What WOULD be a bug, and is not present
// after this slice's [A2] deletion: folding gateup's (0,128) into interval 1,
// or putting a second partial barrier of a different count in the SAME interval
// as [B]/[C] — which is precisely the residual violation interval 3 still has
// from S_MOE_SHDOWN (see GAP above; slice 9's one-line `sync_n_id(1, 128)`).
// Exact barrier formula (contract fused.rs:15-19, fused.rs `b!()` and the call
// site of this stage):
//     base        = epoch_at_entry * n_bound               (n_bound baked)
//     k_global(j) = k_base + j,  j = 1..=2  (k_base = the lead's RUNNING k)
//     target(j)   = (base + k_global(j)) * FUSED_INC
// FUSED_INC = FUSED_CTAS/8 = 376/8 = 47. It is IMPORTED (fused.rs
// `FUSED_INC`), never written as a literal here, and the const tripwire below
// fails the build if the baked value ever stops being 47: an increment of 94
// belongs to `INC_752`, the 752-CTA barrier oracles in main.rs, and using it
// against the 376-CTA program would put every target exactly one counter ahead
// and spin the router's first boundary. `epoch_at_entry` is read here from the
// device epoch counter: it is stable for the whole launch (it only advances on
// the launch's LAST boundary, which is after this stage), so every CTA reads
// the same L, and the counter advance per boundary is +FUSED_INC as required.
// CALLER-OWNED k (contract item, slice 11): `k` is the lead's running boundary
// count, NOT a baked formula — the program is non-uniform (the PLE block runs
// INSIDE layer 1, fused.rs `if l == 1`), so with fused.rs's K0(l) = 1 + BPL*l +
// 5*[l >= 2] ("boundaries done before layer l starts") the router's base is
// k_base = K0(l) + 14 = 15 + 20*l + 5*[l >= 2]: layer 0 lands its internal
// boundaries on the absolute 16 and 17, layer 1 still on 36 and 37, and only
// from layer 2 does the uniform A_KSTAGE + l*A_BPL form (15 + 20*l) fall 5
// short — which is exactly why A_KSTAGE and A_BPL stay inert. LEAD REQUIREMENTS
// (already in fused.rs):
// `k_base` is passed as the third argument of run() and `k += ROUTER_INTERNAL`
// happens before the lead's own `b!()`; the host must bake A_DONE/A_GRP/A_EPOCH
// and A_NBOUND = the SAME value as the `n_bound` kernel argument
// (native_engine.rs `fused_n_bound`, fused_args_ffn.rs `FUSED_N_BOUND` = 973)
// into slots 1024..1027 — until those four are filled this stage must not be
// wired, because the targets would be stale and the boundary would spin.
use super::fused::{Ctx, FUSED_CTAS, FUSED_INC};
use super::*;
use cuda_device::warp;

/// Original launch grid of [B] and [C]: single-CTA. [A1] is (1,1,1) too.
pub const GRID: (u32, u32) = (1, 1);
/// [A1] `router_topk10` / [B] / [C] original grid: one CTA each.
const GRID_A1: usize = 1;
/// Fused CTA width. [A1] used 32 threads and [B],[C] 512; see the BLOCK SHAPE
/// note above.
pub const BLOCK: usize = 256;

/// Original blockDim.x of [B]/[C]; also the virtual-thread stride.
const ORIG_NTHR: usize = 512;
/// Virtual thread ids replayed per fused lane.
const VT_PER_LANE: usize = ORIG_NTHR / BLOCK;

const AB: usize = super::fused::S_MOE_ROUTER as usize * super::fused::ARG_STRIDE;
const A_DONE: usize = AB + 0;
const A_GRP: usize = AB + 1;
const A_EPOCH: usize = AB + 2;
const A_NBOUND: usize = AB + 3;
const A_KSTAGE: usize = AB + 4;
const A_BPL: usize = AB + 5;
const A_GATE_W: usize = AB + 6;
const A_X: usize = AB + 7;
const A_SLOT_MAP: usize = AB + 8;
const A_RW: usize = AB + 9;
const A_NE: usize = AB + 10;
const A_DIM: usize = AB + 11;
const A_NSEL: usize = AB + 12;
const A_EL: usize = AB + 13;
const A_MO: usize = AB + 14;
const A_MS: usize = AB + 15;
const A_NK: usize = AB + 16;
const A_GO: usize = AB + 17;
const A_GC: usize = AB + 18;
const A_GS: usize = AB + 19;
const A_NG: usize = AB + 20;
/// [A1] input: the 512 router logits written by S_MOE_GATEUP (host
/// model.d_router_logits, native_engine.rs:9061; dt alias MG_D_ROUTER=25).
const A_LOGITS: usize = AB + 21;
/// Former [A2] outputs: the NVFP4 activation codes/scales that S_MOE_GU reads
/// as A_A4/A_ASC (host model.d_a4 / model.d_asc, native_engine.rs:9064; dt
/// MG_D_A4=28/29). This stage no longer produces them: S_QUANT_SHARED (36)
/// owns the quantise body now, from ITS OWN slots 2304..2308, and runs as the
/// barrier-free tail of this stage's LAST interval. The two words stay declared
/// as the window's high-water reservation, and slice 6 can drop their fills
/// once nothing reads them here.
const A_A4: usize = AB + 22;
const A_ASC: usize = AB + 23;

/// INERT slot reservations: baked by the host, never read here.
///   * A_KSTAGE/A_BPL — replaced by the lead's running `k_base` argument;
///   * A_GATE_W — replaced by S_MOE_GATEUP, which writes the logits;
///   * A_X/A_DIM/A_A4/A_ASC — the four operands of the deleted [A2] quantise
///     body, now fed to stage 36 from its own window.
/// Naming them in a dummy const keeps the 64-slot window documented without a
/// dead-code lint. LIVE reads are 1024..1027 (counters), 1032..1034, 1036..1045
/// — 17 words, highest live index A_LOGITS = 1045.
const _: [usize; 7] = [A_KSTAGE, A_BPL, A_GATE_W, A_X, A_DIM, A_A4, A_ASC];

/// Contract tripwires (compile-time, so the header claims cannot rot):
///   * the slot window is exactly SID*64 .. SID*64+64 and the highest index
///     this file names is A_ASC = 1047, still inside it;
///   * the counter increment still comes from the 8:1 fold: FUSED_INC ==
///     FUSED_CTAS/8 == 376/8 == 47 today. 94 is `INC_752`, the increment of the
///     752-CTA barrier oracles in main.rs; a program that used it against these
///     376 CTAs would aim every internal boundary one full counter ahead of
///     `done[0]` and spin forever.
const _: () = assert!(AB == 1024);
const _: () = assert!(AB + super::fused::ARG_STRIDE == 1088);
const _: () = assert!(A_ASC < AB + super::fused::ARG_STRIDE);
/// SLOT WINDOW PROOF (slice 11): every slot this file names, spelled out, and
/// checked one by one against `[SID*64, SID*64+64)` = `[1024, 1088)`. The list
/// is dense (`slots[i] == 1024 + i`), which is what makes the "24 slots used,
/// 1048..1087 reservation" line in the ARG PLAN above a checked fact rather
/// than a comment. Order: 0 DONE, 1 GRP, 2 EPOCH, 3 NBOUND, 4 KSTAGE*, 5 BPL*,
/// 6 GATE_W*, 7 X*, 8 SLOT_MAP, 9 RW, 10 NE, 11 DIM*, 12 NSEL, 13 EL, 14 MO,
/// 15 MS, 16 NK, 17 GO, 18 GC, 19 GS, 20 NG, 21 LOGITS, 22 A4*, 23 ASC*
/// (* = inert window reservation, still declared, never read).
const _: () = {
    let slots = [
        A_DONE, A_GRP, A_EPOCH, A_NBOUND, A_KSTAGE, A_BPL, A_GATE_W, A_X, A_SLOT_MAP, A_RW, A_NE,
        A_DIM, A_NSEL, A_EL, A_MO, A_MS, A_NK, A_GO, A_GC, A_GS, A_NG, A_LOGITS, A_A4, A_ASC,
    ];
    let mut i = 0usize;
    while i < slots.len() {
        assert!(slots[i] >= AB && slots[i] < AB + super::fused::ARG_STRIDE);
        assert!(slots[i] == AB + i);
        i += 1;
    }
    assert!(slots.len() == 24);
    assert!(slots[0] == 1024 && slots[23] == 1047);
};
const _: () = assert!(FUSED_INC == (FUSED_CTAS / 8) as u64);

/// Internal grid boundary: `j` is 1-based inside this stage, in layer `l`.
#[inline(always)]
unsafe fn boundary(
    cx: &Ctx,
    done: *mut u64,
    grp: *mut u64,
    epoch: *mut u64,
    k_base: u64,
    j: u64,
    n_bound: u64,
    bank: usize,
) {
    // Stable for the whole launch (see the header note), so all CTAs agree.
    // Explicit `.global` PTX load removes the `isspacep.local` generic-pointer branch.
    let e: u64;
    cuda_device::ptx_asm!(
        "ld.relaxed.gpu.global.u64 %0, [%1];",
        out("=l") e,
        in("l") epoch,
    );
    let target = (e * n_bound + k_base + j) * FUSED_INC;
    // `bank` is the odometer line THIS launch pays its boundaries on: the round's
    // own `b!()`/`bp!()` sites pass their launch bank, and an internal boundary that
    // arrives on a different line is a target nobody reaches.
    super::stage_sync(
        done,
        grp,
        epoch,
        target,
        bank,
        cx.bx,
        false,
        core::ptr::null_mut(),
    );
}

/// [A1] router_topk10 (main.rs, fn of the same name). Original launch is
/// cfg1((1,1,1),(32,1,1)) — ONE warp, so `lane == threadIdx_x == cx.tid` for
/// the 32 participating lanes; the other 224 threads of the fused CTA take no
/// part (fused.rs:39). threadIdx_x -> lane, and both original
/// `thread::sync_threads()` (a 32-thread bar.sync 0) become `cx.sync_n(32)`.
/// The 16-values-per-lane scan, the five-step `shuffle_down_f32` tree, the
/// shared one-word winner handoff and the strict `>` tie-break are verbatim.
#[inline(always)]
unsafe fn router_topk10(
    cx: &Ctx,
    logits: *const f32,
    slot_idx: usize,
    rw_idx: usize,
    row_u: u32,
    sel_stride_bytes: u32,
    rw_stride_bytes: u32,
    num_experts: i32,
) {
    // original: static mut SH: SharedArray<i32, 2> -> arena words 0..2.
    let sh = cx.sh_f32(0) as *mut i32;
    let mut lane = cx.tid as u32;
    cuda_device::ptx_asm!("", inout("+r") lane);
    let n = num_experts as u32;
    let mut used: u32 = 0;
    // K18 SPILL CUT: the ten winners live in arena words 2..12 as f32, not in
    // a `let mut topv = [f32; 10]`. A dynamic subscript (`topv[k]`) on a local
    // array is exactly what materialised 10 slots in `__local_depot52`; the
    // arena is CTA-private and this stage's own 2048-word window, and interval
    // 1 is `[A1] ALONE`, so words 2..12 are dead space in every other interval
    // (the handoff SH at 0..2 is the only incumbent [A1] user). Lane 0 is the
    // sole writer AND the sole reader, so this adds no barrier and no operand.
    let topv = cx.sh_f32(2);
    // ---- P11 COALESCE of the [A1] logits re-scan (gather/indirect class) ----
    // THE GATHER named for moe_router in row P11 is `*logits.add(lane + 32 * i)`
    // below: one warp re-reads the whole 512-expert logit vector once per k-round,
    // so the vector is streamed 10 times = 160 warp-requests of 128 B (16 scalar
    // 4 B/lane requests x 10) for the same 2048 B of unique data.
    // The strided lane->index map was already SECTOR-perfect (32 consecutive
    // 4 B words = 128 B = 4 full sectors, 100 % useful); what it cannot do is
    // carry more than 4 B/lane, so the single-warp stage pays 16 L1 round trips
    // per round on the critical path -- every other CTA of the launch idles at
    // this interval's boundary (fused.rs runs [A1] ALONE in interval 1) while one
    // warp eats 160 x ~30-cycle L1 loads per router call.
    // AFTER: a block-contiguous lane->index map (lane owns 16*lane .. 16*lane+15)
    // read 16 B/lane: 4 requests per round instead of 16, 40 instead of 160 per
    // call, 1920 -> 480 warp-requests/token at 48 layers, same 2048 B fetched
    // (the 2 KB vector is L2-resident; this cuts requests and latency, not DRAM).
    // WHY THE REMAP IS BIT-IDENTICAL (this is the point the previous P11 refused
    // on, and it refused wrongly): the winner of this scan is `max` with the
    // strict `>` tie-break, and BOTH maps resolve to the SAME element -- the
    // lowest global index among the maxima. Within a lane the sweep is ascending
    // in the index, so a lane keeps its own lowest tied index; the
    // `shuffle_down_f32` tree at off = 16,8,4,2,1 keeps the LOWER lane on a tie,
    // so under the strided map the winner is the lowest lane holding a maximum
    // (== its lowest index) and under the block map the lanes are ordered by
    // their index ranges, so the lowest lane holding a maximum is again the one
    // holding the lowest index. Equal values are a real case here (dead experts
    // produce identical logits), and both layouts emit index min{argmax}.
    // No arithmetic moves: `f32::from_bits(w)` reinterprets the same 4 bytes the
    // scalar `*logits.add(idx)` loaded, so the compared value is bit-equal.
    // SCOPE GUARD: taken only at n == 512 (16 x 32, the shipped num_experts at
    // the call site below) and a 16 B-aligned window -- a vector load of lane 31
    // would otherwise read 12 B past the buffer, which the scalar sweep never
    // does (`if idx < n`). Any other n runs the ORIGINAL loop verbatim, so this
    // patch cannot change behaviour for an unrouted shape. No barrier, no new
    // operand, no arena word moves: `used` stays 16 private bits per lane (bit i
    // now means index 16*lane+i, which only this lane ever tests or sets), the
    // tree, the `sh` handoff, topv[2..12] and both `cx.sync_n(32)` are untouched,
    // so `stage_sync` arity and n_bound geometry outside this file do not move.
    #[inline(always)]
    fn ld4_v(p: *const f32) -> (u32, u32, u32, u32) {
        let a: u32;
        let b: u32;
        let c: u32;
        let d: u32;
        unsafe {
            cuda_device::ptx_asm!(
                "ld.global.v4.b32 {%0,%1,%2,%3}, [%4];",
                out("=r") a, out("=r") b, out("=r") c, out("=r") d,
                in("l") p,
            );
        }
        (a, b, c, d)
    }
    // Four consecutive logits, ascending index, same accept test as the scalar
    // sweep (seat the first un-used candidate, then strict `>`); `sh` is the bit
    // of the first of the four in this lane's `used`. Seating on `x < 0` is what
    // keeps `bidx` a real ordinal when a row is all-NaN or all-(-inf): a bare
    // `v > best` against the -1e30 seed rejects BOTH (`NaN > x` is false for any
    // x, `-inf > -1e30f32` is false), and the resulting -1 is stored as a slot
    // and consumed as `slot % 512 == -1`, i.e. a wrapped cp.async source.
    #[inline(always)]
    fn scan4(
        best: f32,
        bidx: i32,
        used: u32,
        sh: u32,
        i0: u32,
        w0: u32,
        w1: u32,
        w2: u32,
        w3: u32,
    ) -> (f32, i32) {
        let mut b = best;
        let mut x = bidx;
        if used & (1u32 << sh) == 0 {
            let v = f32::from_bits(w0);
            if x < 0 || v > b {
                b = v;
                x = i0 as i32;
            }
        }
        if used & (1u32 << (sh + 1)) == 0 {
            let v = f32::from_bits(w1);
            if x < 0 || v > b {
                b = v;
                x = (i0 + 1) as i32;
            }
        }
        if used & (1u32 << (sh + 2)) == 0 {
            let v = f32::from_bits(w2);
            if x < 0 || v > b {
                b = v;
                x = (i0 + 2) as i32;
            }
        }
        if used & (1u32 << (sh + 3)) == 0 {
            let v = f32::from_bits(w3);
            if x < 0 || v > b {
                b = v;
                x = (i0 + 3) as i32;
            }
        }
        (b, x)
    }
    let vec_arm = n == 512 && ((logits as u64) & 15) == 0;
    let blk = lane * 16;
    let mut k = 0u32;
    while k < 10 {
        let mut best = -1e30f32;
        let mut bidx = -1i32;
        if vec_arm {
            let (w0, w1, w2, w3) = ld4_v(logits.add(blk as usize));
            let r = scan4(best, bidx, used, 0, blk, w0, w1, w2, w3);
            let (w4, w5, w6, w7) = ld4_v(logits.add((blk + 4) as usize));
            let r2 = scan4(r.0, r.1, used, 4, blk + 4, w4, w5, w6, w7);
            let (w8, w9, w10, w11) = ld4_v(logits.add((blk + 8) as usize));
            let r3 = scan4(r2.0, r2.1, used, 8, blk + 8, w8, w9, w10, w11);
            let (w12, w13, w14, w15) = ld4_v(logits.add((blk + 12) as usize));
            let r4 = scan4(r3.0, r3.1, used, 12, blk + 12, w12, w13, w14, w15);
            best = r4.0;
            bidx = r4.1;
        } else {
            let mut lane_s = lane;
            cuda_device::ptx_asm!("", inout("+r") lane_s);
            let mut i = 0u32;
            while i < 16 {
                if used & (1u32 << i) == 0 {
                    let idx = lane_s + 32 * i;
                    if idx < n {
                        let v = *logits.add(idx as usize);
                        if bidx < 0 || v > best {
                            best = v;
                            bidx = idx as i32;
                        }
                    }
                }
                i += 1;
            }
        }
        let mut off = 16u32;
        while off > 0 {
            let ov = warp::shuffle_down_f32(best, off);
            let oi = warp::shuffle_down_f32(bidx as f32, off);
            if ov > best {
                best = ov;
                bidx = oi as i32;
            }
            off /= 2;
        }
        if lane == 0 {
            *sh = bidx;
        }
        cuda_device::ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        let win = *sh;
        if vec_arm {
            let wu = win as u32;
            if wu >= blk && wu < blk + 16 {
                used |= 1u32 << (wu - blk);
            }
        } else {
            let mut lane_s = lane;
            cuda_device::ptx_asm!("", inout("+r") lane_s);
            let mut i = 0u32;
            while i < 16 {
                if lane_s + 32 * i == win as u32 {
                    used |= 1u32 << i;
                }
                i += 1;
            }
        }
        if lane == 0 {
            let slot_map = cx.ap_row::<i32>(slot_idx, row_u, sel_stride_bytes as u64);
            *slot_map.add(k as usize) = win;
            *topv.add(k as usize) = best;
        }
        cuda_device::ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        k += 1;
    }
    let mut args_u = cx.args;
    let mut lane_u = lane;
    let mut row_u2 = row_u;
    let mut rw_stride_u = rw_stride_bytes;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") lane_u,
        inout("+r") row_u2,
        inout("+r") rw_stride_u,
        clobber("memory"),
    );
    if lane_u == 0 {
        let cx_out = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let router_weights = cx_out.ap_row::<f32>(rw_idx, row_u2, rw_stride_u as u64);
        // `base` is read out BEFORE the in-place pass, so overwriting words
        // 2..12 with the exps can never disturb the subtrahend; `exps` needs no
        // storage of its own because topv[i] is dead the moment exps[i] is
        // written. Term order is untouched: exp ascending i into `sum`, then
        // exps[i] / sum ascending i into router_weights — bit-for-bit V4/V7.
        let base = *topv;
        let mut sum = 0.0f32;
        let mut i = 0usize;
        while i < 10 {
            let v = (*topv.add(i) - base).exp();
            *topv.add(i) = v;
            sum += v;
            i += 1;
        }
        let mut i = 0usize;
        while i < 10 {
            *router_weights.add(i) = *topv.add(i) / sum;
            i += 1;
        }
    }
}

/// [B] moe_expert_index (main.rs, fn of the same name), threadIdx_x
/// replayed as vt.
#[inline(always)]
unsafe fn moe_expert_index(args_u: u64, tid_u: u32) {
    let ne_guard = *((args_u + P_NE as u64 * 8) as *const u64) as u32;
    // SHAPE GUARD, never silent: served `A_NE` = 512 == ORIG_NTHR (:153,
    // "both wired launches pass 512"), so this arm does not fire on the wired
    // path -- but it must not be a bare `return` either: [B]/[C] are the only
    // writers of mu_el/mu_mo/mu_ms/nk/grp_off/grp_cnt/grp_slot/ng, and `run`
    // bills boundary k_base+1 (:850) and k_base+2 (:865) whether or not they
    // ran. On a wider expert count a silent skip would hand S_MOE_GU stale
    // slots behind a boundary that passed -- the deterministic-gibberish class.
    // Refuse loudly through the channel the fleet already owns (`trap;`,
    // fused_st_quant_shared.rs:345-351); the `return` after it is unreachable
    // and exists only so the shared-window writes cannot be ordered past it.
    if ne_guard > ORIG_NTHR as u32 {
        super::refuse_trap();
    }
    let mut args_u = args_u;
    let mut tid_u = tid_u;

    // Phase 1: Per-expert counts: virtual thread `t` scans the whole list.
    {
        cuda_device::ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+r") tid_u,
            clobber("memory"),
        );
        let cx = Ctx {
            bx: 0,
            tid: tid_u as usize,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let cnt = cx.sh_f32(0) as *mut i32;
        let pre = cx.sh_f32(ORIG_NTHR) as *mut i32;
        let rank = cx.sh_f32(2 * ORIG_NTHR) as *mut i32;
        let slots = cx.ap::<i32>(P_SLOT) as *const i32;
        let rows_u = cx.a64(P_ROWS) as u32;
        let ns = eff_live_rows(args_u, rows_u) * 10;
        let ne = cx.a64(P_NE) as i32;
        let n = ne as u32;
        let mut q = 0u32;
        while q < VT_PER_LANE as u32 {
            let t = tid_u + q * (BLOCK as u32);
            if t < n {
                let mut c = 0i32;
                let mut i = 0u32;
                while i < ns {
                    let em = ((*slots.add(i as usize) % ne) + ne) % ne;
                    if em as u32 == t {
                        c += 1;
                    }
                    i += 1;
                }
                *cnt.add(t as usize) = c;
                *pre.add(t as usize) = c;
                *rank.add(t as usize) = if c > 0 { 1 } else { 0 };
            }
            q += 1;
        }
    }
    thread::sync_threads();

    // Phase 2: Hillis-Steele inclusive prefix sums; every read of step s completes
    // before any write of step s, per virtual thread, as in the original.
    {
        cuda_device::ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+r") tid_u,
            clobber("memory"),
        );
        let cx = Ctx {
            bx: 0,
            tid: tid_u as usize,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let pre = cx.sh_f32(ORIG_NTHR) as *mut i32;
        let rank = cx.sh_f32(2 * ORIG_NTHR) as *mut i32;
        let n = cx.a64(P_NE) as u32;
        let mut step = 1u32;
        while step < n {
            let mut va0 = 0i32;
            let mut va1 = 0i32;
            let mut vb0 = 0i32;
            let mut vb1 = 0i32;
            let t0 = tid_u;
            if t0 < n && t0 >= step {
                va0 = *pre.add((t0 - step) as usize);
                vb0 = *rank.add((t0 - step) as usize);
            }
            let t1 = tid_u + (BLOCK as u32);
            if t1 < n && t1 >= step {
                va1 = *pre.add((t1 - step) as usize);
                vb1 = *rank.add((t1 - step) as usize);
            }
            thread::sync_threads();
            if t0 < n {
                *pre.add(t0 as usize) += va0;
                *rank.add(t0 as usize) += vb0;
            }
            if t1 < n {
                *pre.add(t1 as usize) += va1;
                *rank.add(t1 as usize) += vb1;
            }
            thread::sync_threads();
            step <<= 1;
        }
    }

    // Phase 3: Dense ascending union list + exclusive member offsets.
    {
        cuda_device::ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+r") tid_u,
            clobber("memory"),
        );
        let cx = Ctx {
            bx: 0,
            tid: tid_u as usize,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let cnt = cx.sh_f32(0) as *mut i32;
        let pre = cx.sh_f32(ORIG_NTHR) as *mut i32;
        let rank = cx.sh_f32(2 * ORIG_NTHR) as *mut i32;
        let off_s = cx.sh_f32(3 * ORIG_NTHR) as *mut i32;
        let n = cx.a64(P_NE) as u32;
        let memb_off = cx.ap::<i32>(P_MO);
        let expert_list = cx.ap::<i32>(P_EL);
        let mut q = 0u32;
        while q < VT_PER_LANE as u32 {
            let t = tid_u + q * (BLOCK as u32);
            if t < n {
                let cv = *cnt.add(t as usize);
                let off = *pre.add(t as usize) - cv;
                *off_s.add(t as usize) = off;
                *memb_off.add(t as usize) = off;
                if cv > 0 {
                    *expert_list.add(*rank.add(t as usize) as usize - 1) = t as i32;
                }
            }
            q += 1;
        }
        thread::sync_threads();
        if tid_u == 0 {
            let rows_u = cx.a64(P_ROWS) as u32;
            let ns = (eff_live_rows(args_u, rows_u) * 10) as i32;
            let nk = cx.ap::<i32>(P_NK);
            *memb_off.add(n as usize) = ns;
            *nk = *rank.add((n - 1) as usize);
        }
    }

    // Phase 4: Deterministic scatter: ascending slot index inside each expert.
    {
        cuda_device::ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+r") tid_u,
            clobber("memory"),
        );
        let cx = Ctx {
            bx: 0,
            tid: tid_u as usize,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let off_s = cx.sh_f32(3 * ORIG_NTHR) as *mut i32;
        let slots = cx.ap::<i32>(P_SLOT) as *const i32;
        let rows_u = cx.a64(P_ROWS) as u32;
        let ns = eff_live_rows(args_u, rows_u) * 10;
        let ne = cx.a64(P_NE) as i32;
        let n = ne as u32;
        let mut q = 0u32;
        while q < VT_PER_LANE as u32 {
            let t = tid_u + q * (BLOCK as u32);
            if t < n {
                let mut pos = *off_s.add(t as usize);
                let mut i = 0u32;
                while i < ns {
                    let em = ((*slots.add(i as usize) % ne) + ne) % ne;
                    if em as u32 == t {
                        *cx.ap::<i32>(P_MS).add(pos as usize) = i as i32;
                        pos += 1;
                    }
                    i += 1;
                }
            }
            q += 1;
        }
    }
}

/// [C] moe_group_index (main.rs, fn of the same name), threadIdx_x
/// replayed as vt.
#[inline(always)]
unsafe fn moe_group_index(args_u: u64, tid_u: u32) {
    let ne_guard = *((args_u + P_NE as u64 * 8) as *const u64) as u32;
    // SHAPE GUARD, never silent: served `A_NE` = 512 == ORIG_NTHR (:153,
    // "both wired launches pass 512"), so this arm does not fire on the wired
    // path -- but it must not be a bare `return` either: [B]/[C] are the only
    // writers of mu_el/mu_mo/mu_ms/nk/grp_off/grp_cnt/grp_slot/ng, and `run`
    // bills boundary k_base+1 (:850) and k_base+2 (:865) whether or not they
    // ran. On a wider expert count a silent skip would hand S_MOE_GU stale
    // slots behind a boundary that passed -- the deterministic-gibberish class.
    // Refuse loudly through the channel the fleet already owns (`trap;`,
    // fused_st_quant_shared.rs:345-351); the `return` after it is unreachable
    // and exists only so the shared-window writes cannot be ordered past it.
    if ne_guard > ORIG_NTHR as u32 {
        super::refuse_trap();
    }
    let mut args_u = args_u;
    let mut tid_u = tid_u;

    // Phase 1: Group counts per expert.
    {
        cuda_device::ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+r") tid_u,
            clobber("memory"),
        );
        let cx = Ctx {
            bx: 0,
            tid: tid_u as usize,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let cnt = cx.sh_f32(0) as *mut i32;
        let pre = cx.sh_f32(ORIG_NTHR) as *mut i32;
        let n = cx.a64(P_NE) as u32;
        let memb_off = cx.ap::<i32>(P_MO) as *const i32;
        let mut q = 0u32;
        while q < VT_PER_LANE as u32 {
            let t = tid_u + q * (BLOCK as u32);
            if t < n {
                let c = *memb_off.add((t + 1) as usize) - *memb_off.add(t as usize);
                let g = (c + 15) / 16;
                *cnt.add(t as usize) = g;
                *pre.add(t as usize) = g;
            }
            q += 1;
        }
    }
    thread::sync_threads();

    // Phase 2: Hillis-Steele prefix sum + ng write.
    // Address `pre[i]` as `ld/st.shared.b32 [%addr+2048]` off `sh_f32(0)` (`UR7`) so `+2048`
    // (`ORIG_NTHR * 4`) stays a literal PTX immediate and LLVM/ptxas can never hoist `UR7 + 0x800`
    // into a spilled GPR across the loop or `if tid_u == 0`.
    {
        const _: () = assert!(ORIG_NTHR == 512 && BLOCK == 256);
        cuda_device::ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+r") tid_u,
            clobber("memory"),
        );
        let cx = Ctx {
            bx: 0,
            tid: tid_u as usize,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let n = cx.a64(P_NE) as u32;
        let sh0_s = shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
        let mut step = 1u32;
        while step < n {
            let mut v0 = 0u32;
            let mut v1 = 0u32;
            let t0 = tid_u;
            if t0 < n && t0 >= step {
                let a0 = sh0_s + ((t0 - step) << 2);
                cuda_device::ptx_asm!(
                    "ld.shared.b32 %0, [%1+2048];",
                    out("=r") v0,
                    in("r") a0,
                );
            }
            let t1 = tid_u + (BLOCK as u32);
            if t1 < n && t1 >= step {
                let a1 = sh0_s + ((t1 - step) << 2);
                cuda_device::ptx_asm!(
                    "ld.shared.b32 %0, [%1+2048];",
                    out("=r") v1,
                    in("r") a1,
                );
            }
            thread::sync_threads();
            if t0 < n {
                let w0 = sh0_s + (t0 << 2);
                let cur0: u32;
                cuda_device::ptx_asm!(
                    "ld.shared.b32 %0, [%1+2048];",
                    out("=r") cur0,
                    in("r") w0,
                );
                let sum0 = cur0.wrapping_add(v0);
                cuda_device::ptx_asm!(
                    "st.shared.b32 [%0+2048], %1;",
                    in("r") w0,
                    in("r") sum0,
                    clobber("memory"),
                );
            }
            if t1 < n {
                let w1 = sh0_s + (t1 << 2);
                let cur1: u32;
                cuda_device::ptx_asm!(
                    "ld.shared.b32 %0, [%1+2048];",
                    out("=r") cur1,
                    in("r") w1,
                );
                let sum1 = cur1.wrapping_add(v1);
                cuda_device::ptx_asm!(
                    "st.shared.b32 [%0+2048], %1;",
                    in("r") w1,
                    in("r") sum1,
                    clobber("memory"),
                );
            }
            thread::sync_threads();
            step <<= 1;
        }
        if tid_u == 0 {
            let mut a_ng = args_u;
            cuda_device::ptx_asm!("", inout("+l") a_ng, clobber("memory"));
            let cx_ng = Ctx {
                bx: 0,
                tid: 0,
                dt: 0,
                wt: 0,
                args: a_ng,
                aux: 0,
            };
            let ng = cx_ng.ap::<i32>(P_NG);
            let sh0_ng = shared::cvta_generic_to_shared_u32(cx_ng.sh_f32(0) as *const u8);
            let a_last = sh0_ng + ((n - 1) << 2);
            let last_v: u32;
            cuda_device::ptx_asm!(
                "ld.shared.b32 %0, [%1+2048];",
                out("=r") last_v,
                in("r") a_last,
            );
            *ng = last_v as i32;
        }
    }

    // Phase 3: Group scatter.
    {
        let mut q = 0u32;
        while q < VT_PER_LANE as u32 {
            cuda_device::ptx_asm!(
                "",
                inout("+l") args_u,
                inout("+r") tid_u,
                inout("+r") q,
                clobber("memory"),
            );
            let cx = Ctx {
                bx: 0,
                tid: tid_u as usize,
                dt: 0,
                wt: 0,
                args: args_u,
                aux: 0,
            };
            let n = cx.a64(P_NE) as u32;
            let t = tid_u + q * (BLOCK as u32);
            if t < n {
                let cnt = cx.sh_f32(0) as *mut i32;
                let pre = cx.sh_f32(ORIG_NTHR) as *mut i32;
                let cnt_t = *cnt.add(t as usize);
                let g0 = *pre.add(t as usize) - cnt_t;
                *cx.ap::<i32>(P_GO).add(t as usize) = g0;
                if cnt_t > 0 {
                    let memb_off = cx.ap::<i32>(P_MO) as *const i32;
                    let off = *memb_off.add(t as usize) as usize;
                    let c = *memb_off.add((t + 1) as usize) - (off as i32);
                    let memb_slot = (cx.ap::<i32>(P_MS) as *const i32).add(off);
                    let grp_cnt = cx.ap::<i32>(P_GC);
                    let grp_slot = cx.ap::<i32>(P_GS);
                    let mut j = 0i32;
                    while j < cnt_t {
                        let cnt_j = (c - j * 16).min(16);
                        *grp_cnt.add((g0 + j) as usize) = cnt_j;
                        let mut m = 0i32;
                        while m < 16 {
                            let src = if m < cnt_j {
                                *memb_slot.add((j * 16 + m) as usize)
                            } else {
                                *memb_slot
                            };
                            *grp_slot.add(((g0 + j) * 16 + m) as usize) = src;
                            m += 1;
                        }
                        j += 1;
                    }
                }
            }
            q += 1;
        }
    }
}

#[inline(always)]
unsafe fn ld_cg_f32_rt(p: *const f32) -> f32 {
    let v: f32;
    cuda_device::ptx_asm!(
        "ld.global.cg.f32 %0, [%1];",
        out("=f") v,
        in("l") p,
    );
    v
}

#[inline(always)]
unsafe fn ld_cg_v4_f32_rt(p: *const f32) -> (f32, f32, f32, f32) {
    let a: f32;
    let b: f32;
    let c: f32;
    let d: f32;
    cuda_device::ptx_asm!(
        "ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];",
        out("=f") a,
        out("=f") b,
        out("=f") c,
        out("=f") d,
        in("l") p,
    );
    (a, b, c, d)
}

#[inline(always)]
unsafe fn st_shared_f32_rt(saddr: u32, v: f32) {
    cuda_device::ptx_asm!(
        "st.shared.f32 [%0], %1;",
        in("r") saddr,
        in("f") v,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn lds_v2_f32_rt(saddr: u32) -> (f32, f32) {
    let a: f32;
    let b: f32;
    cuda_device::ptx_asm!(
        "ld.shared.v2.f32 {%0,%1}, [%2];",
        out("=f") a,
        out("=f") b,
        in("r") saddr,
    );
    (a, b)
}

/// Stage-3 ultra-low-latency (`~0.12 us`) decode (`M = 1`) router+scalar partial reduction
/// + 0-barrier register-resident `redux.sync.max.u32` top-k10 + parallel softmax on CTA `0`:
/// 1. All 256 threads coalesce `part_base[0..5130]` (`20,520 B`) into SMEM via `5` `ld.global.cg.v4.f32`
///    per thread (L2 cache-global, bypassing stale L1 lines, `5` warp requests vs `200` strided scalar loads).
/// 2. Each thread `tid` (`0..256`) sums rows `tid` and `tid + 256` from SMEM via 8 B-aligned `LDS.64`
///    in exact `s = 0..10` order (`0`-ULP bit-identical to `gateup_batch8_verify_pre` /
///    `reduce_gateup_router_pre`), writing `d_router_logits[0..512]` and staging `sh_logits[0..512]`
///    at SMEM offset `5136` (`<= 5648 < 6144`).
/// 3. Warp `0` loads `16` logits/lane via `4` `LDS.128` and runs `10` selection rounds using
///    `redux.sync.max.u32` + `ballot`/`trailing_zeros` (`0` `bar.sync` vs `20` `bar.sync`, exact
///    lowest-index tie-break) + parallel 10-lane `exp()` summed in ascending `i = 0..10` order.
#[inline(always)]
pub(crate) unsafe fn reduce_and_topk10_dec_fast(mut args_u: u64, mut dt_u: u64, mut tid_u: u32) {
    const SH_LOGITS_OFF: u32 = 5136;
    const _: () = assert!((SH_LOGITS_OFF as usize) + 512 <= super::fused::ARENA_WIRED_MAX);
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") dt_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    let cx = Ctx {
        bx: 0,
        tid: tid_u as usize,
        dt: dt_u,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    let part_base = *((dt_u as *const u64).add(super::MG_D_GK1)) as *const f32;
    if part_base.is_null() {
        super::refuse_trap();
    }
    let sh_s = shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
    let part_v4_ok = ((part_base as usize) & 15) == 0;
    let mut v4_idx = tid_u;
    while v4_idx < 1280 {
        let base_p = part_base.add((v4_idx as usize) << 2);
        let (a, b, c, d) = if part_v4_ok {
            ld_cg_v4_f32_rt(base_p)
        } else {
            (
                ld_cg_f32_rt(base_p),
                ld_cg_f32_rt(base_p.add(1)),
                ld_cg_f32_rt(base_p.add(2)),
                ld_cg_f32_rt(base_p.add(3)),
            )
        };
        super::sts_v4_f32_s(sh_s + (v4_idx << 4), a, b, c, d);
        v4_idx += 256;
    }
    if tid_u < 10 {
        let sv = ld_cg_f32_rt(
            part_base.add(super::fused_st_moe_gateup::DEC_PART_SCALAR_OFF + tid_u as usize),
        );
        st_shared_f32_rt(sh_s + ((5120 + tid_u) << 2), sv);
    }
    thread::sync_threads();

    {
        let logits = cx.ap::<f32>(A_LOGITS);
        let b0 = sh_s + (tid_u * 40);
        let (p0, p1) = lds_v2_f32_rt(b0);
        let (p2, p3) = lds_v2_f32_rt(b0 + 8);
        let (p4, p5) = lds_v2_f32_rt(b0 + 16);
        let (p6, p7) = lds_v2_f32_rt(b0 + 24);
        let (p8, p9) = lds_v2_f32_rt(b0 + 32);
        let acc0 = ((((((((p0 + p1) + p2) + p3) + p4) + p5) + p6) + p7) + p8) + p9;
        *logits.add(tid_u as usize) = acc0;
        st_shared_f32_rt(sh_s + ((SH_LOGITS_OFF + tid_u) << 2), acc0);

        let b1 = sh_s + ((tid_u + 256) * 40);
        let (q0, q1) = lds_v2_f32_rt(b1);
        let (q2, q3) = lds_v2_f32_rt(b1 + 8);
        let (q4, q5) = lds_v2_f32_rt(b1 + 16);
        let (q6, q7) = lds_v2_f32_rt(b1 + 24);
        let (q8, q9) = lds_v2_f32_rt(b1 + 32);
        let acc1 = ((((((((q0 + q1) + q2) + q3) + q4) + q5) + q6) + q7) + q8) + q9;
        *logits.add((tid_u + 256) as usize) = acc1;
        st_shared_f32_rt(sh_s + ((SH_LOGITS_OFF + tid_u + 256) << 2), acc1);

        if tid_u == 0 {
            let sc_out = cx.ap::<f32>(super::fused_st_moe_gateup::A_SCALAR_OUT);
            let sb = sh_s + (5120 << 2);
            let (s0, s1) = lds_v2_f32_rt(sb);
            let (s2, s3) = lds_v2_f32_rt(sb + 8);
            let (s4, s5) = lds_v2_f32_rt(sb + 16);
            let (s6, s7) = lds_v2_f32_rt(sb + 24);
            let (s8, s9) = lds_v2_f32_rt(sb + 32);
            *sc_out = ((((((((s0 + s1) + s2) + s3) + s4) + s5) + s6) + s7) + s8) + s9;
        }
    }
    thread::sync_threads();

    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    if tid_u < 32 {
        let cx_w0 = Ctx {
            bx: 0,
            tid: tid_u as usize,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let sh_l_s =
            shared::cvta_generic_to_shared_u32(cx_w0.sh_f32(SH_LOGITS_OFF as usize) as *const u8);
        let lane = tid_u;
        let blk = lane * 16;
        let l_base = sh_l_s + (blk << 2);
        let q0 = super::lds_v4_f32_s(l_base);
        let q1 = super::lds_v4_f32_s(l_base + 16);
        let q2 = super::lds_v4_f32_s(l_base + 32);
        let q3 = super::lds_v4_f32_s(l_base + 48);
        let mut used = 0u32;
        let mut my_slot = 0i32;
        let mut my_topv = 0.0f32;
        let mut k = 0u32;
        while k < 10 {
            let mut best = -1e30f32;
            let mut bidx = -1i32;
            macro_rules! chk16_dec {
                ($idx:expr, $val:expr) => {{
                    if (used & (1u32 << $idx)) == 0 && (bidx < 0 || $val > best) {
                        best = $val;
                        bidx = (blk + $idx) as i32;
                    }
                }};
            }
            chk16_dec!(0, q0.0);
            chk16_dec!(1, q0.1);
            chk16_dec!(2, q0.2);
            chk16_dec!(3, q0.3);
            chk16_dec!(4, q1.0);
            chk16_dec!(5, q1.1);
            chk16_dec!(6, q1.2);
            chk16_dec!(7, q1.3);
            chk16_dec!(8, q2.0);
            chk16_dec!(9, q2.1);
            chk16_dec!(10, q2.2);
            chk16_dec!(11, q2.3);
            chk16_dec!(12, q3.0);
            chk16_dec!(13, q3.1);
            chk16_dec!(14, q3.2);
            chk16_dec!(15, q3.3);

            let u0 = best.to_bits();
            let ord = if (u0 & 0x7FFF_FFFF) > 0x7F80_0000 {
                0u32
            } else {
                let u = if u0 == 0x8000_0000 { 0u32 } else { u0 };
                u ^ ((((u as i32) >> 31) as u32) | 0x8000_0000)
            };
            let win_ord = super::redux_max_u32(ord);
            let win_mask = warp::ballot(ord == win_ord);
            let win_lane = win_mask.trailing_zeros();
            let win = shfl_idx_u32_rt(bidx as u32, win_lane) as i32;
            let win_bits = shfl_idx_u32_rt(u0, win_lane);
            let wu = win as u32;
            if wu >= blk && wu < blk + 16 {
                used |= 1u32 << (wu - blk);
            }
            if lane == k {
                my_slot = win;
                my_topv = f32::from_bits(win_bits);
            }
            k += 1;
        }
        let base = f32::from_bits(shfl_idx_u32_rt(my_topv.to_bits(), 0));
        let my_exp = if lane < 10 {
            (my_topv - base).exp()
        } else {
            0.0f32
        };
        let exp_bits = my_exp.to_bits();
        let mut sum = 0.0f32;
        let mut i = 0u32;
        while i < 10 {
            sum += f32::from_bits(shfl_idx_u32_rt(exp_bits, i));
            i += 1;
        }
        if lane < 10 {
            *cx_w0.ap::<i32>(A_SLOT_MAP).add(lane as usize) = my_slot;
            *cx_w0.ap::<f32>(A_RW).add(lane as usize) = my_exp / sum;
        }
    }
}

/// Stage-5 F5 zero-SMEM, zero-CTA-barrier 1-warp `topk10` + ascending `0..10` softmax:
/// Executed ONLY by Warp 0 (`lane_u in 0..32`) on the single last-arriving CTA of the
/// 2-level 19-line folded router arrival. Runs `fence.acquire.gpu`, streams
/// `d_router_logits[0..512)` (`2 KB`) straight into registers `q0..q3` via
/// `4 x ld.global.cg.v4.f32`, and executes the exact 10-pass `redux.sync.max.u32` +
/// `ballot`/`trailing_zeros` + ascending `0..10` softmax (`0`-ULP bit-identical to
/// `router_topk10` / `reduce_and_topk10_dec_fast`, `0 B` SMEM, `0` CTA barriers).
#[inline(always)]
pub(crate) unsafe fn topk10_from_logits_1warp(mut args_u: u64, mut lane_u: u32) {
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") lane_u,
        clobber("memory"),
    );
    cuda_device::ptx_asm!("fence.acquire.gpu;", clobber("memory"));
    let cx_w0 = Ctx {
        bx: 0,
        tid: lane_u as usize,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    let logits = cx_w0.ap::<f32>(A_LOGITS) as *const f32;
    let lane = lane_u;
    let blk = lane * 16;
    let p = logits.add(blk as usize);
    let (q0, q1, q2, q3) = if ((logits as usize) & 15) == 0 {
        (
            ld_cg_v4_f32_rt(p),
            ld_cg_v4_f32_rt(p.add(4)),
            ld_cg_v4_f32_rt(p.add(8)),
            ld_cg_v4_f32_rt(p.add(12)),
        )
    } else {
        (
            (
                ld_cg_f32_rt(p),
                ld_cg_f32_rt(p.add(1)),
                ld_cg_f32_rt(p.add(2)),
                ld_cg_f32_rt(p.add(3)),
            ),
            (
                ld_cg_f32_rt(p.add(4)),
                ld_cg_f32_rt(p.add(5)),
                ld_cg_f32_rt(p.add(6)),
                ld_cg_f32_rt(p.add(7)),
            ),
            (
                ld_cg_f32_rt(p.add(8)),
                ld_cg_f32_rt(p.add(9)),
                ld_cg_f32_rt(p.add(10)),
                ld_cg_f32_rt(p.add(11)),
            ),
            (
                ld_cg_f32_rt(p.add(12)),
                ld_cg_f32_rt(p.add(13)),
                ld_cg_f32_rt(p.add(14)),
                ld_cg_f32_rt(p.add(15)),
            ),
        )
    };
    let mut used = 0u32;
    let mut my_slot = 0i32;
    let mut my_topv = 0.0f32;
    let mut k = 0u32;
    while k < 10 {
        let mut best = -1e30f32;
        let mut bidx = -1i32;
        macro_rules! chk16_s5 {
            ($idx:expr, $val:expr) => {{
                if (used & (1u32 << $idx)) == 0 && (bidx < 0 || $val > best) {
                    best = $val;
                    bidx = (blk + $idx) as i32;
                }
            }};
        }
        chk16_s5!(0, q0.0);
        chk16_s5!(1, q0.1);
        chk16_s5!(2, q0.2);
        chk16_s5!(3, q0.3);
        chk16_s5!(4, q1.0);
        chk16_s5!(5, q1.1);
        chk16_s5!(6, q1.2);
        chk16_s5!(7, q1.3);
        chk16_s5!(8, q2.0);
        chk16_s5!(9, q2.1);
        chk16_s5!(10, q2.2);
        chk16_s5!(11, q2.3);
        chk16_s5!(12, q3.0);
        chk16_s5!(13, q3.1);
        chk16_s5!(14, q3.2);
        chk16_s5!(15, q3.3);

        let u0 = best.to_bits();
        let ord = if (u0 & 0x7FFF_FFFF) > 0x7F80_0000 {
            0u32
        } else {
            let u = if u0 == 0x8000_0000 { 0u32 } else { u0 };
            u ^ ((((u as i32) >> 31) as u32) | 0x8000_0000)
        };
        let win_ord = super::redux_max_u32(ord);
        let win_mask = warp::ballot(ord == win_ord);
        let win_lane = win_mask.trailing_zeros();
        let win = shfl_idx_u32_rt(bidx as u32, win_lane) as i32;
        let win_bits = shfl_idx_u32_rt(u0, win_lane);
        let wu = win as u32;
        if wu >= blk && wu < blk + 16 {
            used |= 1u32 << (wu - blk);
        }
        if lane == k {
            my_slot = win;
            my_topv = f32::from_bits(win_bits);
        }
        k += 1;
    }
    let base = f32::from_bits(shfl_idx_u32_rt(my_topv.to_bits(), 0));
    let my_exp = if lane < 10 {
        (my_topv - base).exp()
    } else {
        0.0f32
    };
    let exp_bits = my_exp.to_bits();
    let mut sum = 0.0f32;
    let mut i = 0u32;
    while i < 10 {
        sum += f32::from_bits(shfl_idx_u32_rt(exp_bits, i));
        i += 1;
    }
    if lane < 10 {
        *cx_w0.ap::<i32>(A_SLOT_MAP).add(lane as usize) = my_slot;
        *cx_w0.ap::<f32>(A_RW).add(lane as usize) = my_exp / sum;
    }
}

/// Decode (`M = 1`) shared gate+up partial reduction + SwiGLU -> `d_sh_m[0..640]`.
/// Executed on idle CTAs `1..=320` during `[B]` (before `boundary(2)` / `+17` `b!()`),
/// 100% hidden behind CTA `0`'s `[B]` `moe_expert_index`.
#[inline(always)]
pub(crate) unsafe fn reduce_gateup_sh_dec(cx: &Ctx) {
    if cx.is_barrier_walk() || cx.dt == 0 || cx.bx == 0 {
        return;
    }
    let sh_m = cx.a64(super::fused_st_moe_gateup::A_SH_M) as usize;
    if sh_m != 640 {
        return;
    }
    let part_base = *((cx.dt as *const u64).add(super::MG_D_GK1)) as *const f32;
    let sh_out = cx.ap::<f32>(super::fused_st_moe_gateup::A_SH_OUT);
    if part_base.is_null() || sh_out.is_null() {
        if !cx.is_barrier_walk() {
            super::refuse_trap();
        }
        return;
    }
    let g_off = super::fused_st_moe_gateup::DEC_PART_SHG_OFF;
    let u_off = super::fused_st_moe_gateup::DEC_PART_SHU_OFF;
    let s_s = super::fused_st_moe_gateup::S_SHARED;
    let row = (cx.bx - 1) * 2 + (cx.tid >> 7);
    if (cx.tid & 127) == 0 && row < sh_m {
        let gp = part_base.add(g_off + row * s_s);
        let up = part_base.add(u_off + row * s_s);
        let mut gs = 0.0f32;
        let mut us = 0.0f32;
        let mut s = 0usize;
        while s < s_s {
            gs += *gp.add(s);
            us += *up.add(s);
            s += 1;
        }
        *sh_out.add(row) = gs * super::sigmoid(gs) * us;
    }
}

/// Prefill & Verify router+scalar partial reduction (CTA `r = cx.bx < rows`, Warp 0).
#[inline(always)]
pub(crate) unsafe fn reduce_gateup_router_pre(
    cx: &Ctx,
    l: u32,
    r: usize,
    logits_r: *mut f32,
    num_experts: usize,
    rows: usize,
) {
    if cx.is_barrier_walk() || cx.dt == 0 || cx.wt == 0 || num_experts != 512 {
        return;
    }
    let mode_flags = cx.a64(P_MODE_FLAGS);
    let gu_flags = cx.a64(super::fused_st_moe_gateup::P_GU_FLAGS);
    if (mode_flags & (1 << 2)) != 0 || (gu_flags & 1) != 0 || rows > 16 {
        return;
    }
    let trunk_mxfp8 = *((cx.wt as *const u64)
        .add(l as usize * super::MG_W_STRIDE + super::MG_W_TRUNK_MXFP8))
        != 0;
    if !trunk_mxfp8 {
        return;
    }
    let part_base = *((cx.dt as *const u64).add(super::MG_D_DENSE_PART)) as *const f32;
    if part_base.is_null() {
        if !cx.is_barrier_walk() {
            super::refuse_trap();
        }
        return;
    }
    let s_k = super::fused_st_moe_gateup::pre_split_k(rows) as u32;
    let r_off = super::fused_st_moe_gateup::pre_router_off() as u32;
    let lane = (cx.tid & 31) as u32;
    let row0 = lane * 16;
    let r_u = r as u32;
    let ne_u = num_experts as u32;
    let mut j = 0u32;
    while j < 16 {
        let p = part_base.add((r_off + (r_u * ne_u + row0 + j) * s_k) as usize);
        let mut acc = 0.0f32;
        let mut s = 0u32;
        while s < s_k {
            acc += *p.add(s as usize);
            s += 1;
        }
        *logits_r.add((row0 + j) as usize) = acc;
        j += 1;
    }
    let mut args_u = cx.args;
    let mut part_u = part_base as u64;
    let mut lane_u = lane;
    let mut r_u2 = r_u;
    let mut ne_u2 = ne_u;
    let mut s_k2 = s_k;
    let mut rows_u = rows as u32;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") part_u,
        inout("+r") lane_u,
        inout("+r") r_u2,
        inout("+r") ne_u2,
        inout("+r") s_k2,
        inout("+r") rows_u,
        clobber("memory"),
    );
    if lane_u == 0 {
        let cx_sc = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let sc_stride = cx_sc.a64(super::fused_st_moe_gateup::P_SCALAR_STRIDE);
        let sc_out = cx_sc.ap_row::<f32>(
            super::fused_st_moe_gateup::P_SCALAR_OUT,
            r_u2,
            sc_stride * 4,
        );
        let sc_off = super::fused_st_moe_gateup::pre_scalar_off(
            rows_u as usize,
            ne_u2 as usize,
            s_k2 as usize,
        ) as u32;
        let sp = (part_u as *const f32).add((sc_off + r_u2 * s_k2) as usize);
        let mut acc = 0.0f32;
        let mut s = 0u32;
        while s < s_k2 {
            acc += *sp.add(s as usize);
            s += 1;
        }
        *sc_out = acc;
    }
    cuda_device::ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
}

/// Prefill & Verify shared gate+up partial reduction + SwiGLU -> `P_SH_OUT[0..rows][0..640]`.
/// Executed on idle CTAs `1..375` during `[B]` (before `boundary(2)`), 100% hidden.
#[inline(always)]
pub(crate) unsafe fn reduce_gateup_sh_pre(cx: &Ctx, l: u32, rows: usize, num_experts: usize) {
    if cx.is_barrier_walk() || cx.dt == 0 || cx.wt == 0 || cx.bx == 0 {
        return;
    }
    let mut args_u = cx.args;
    let mut wt_u = cx.wt;
    let mut dt_u = cx.dt;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut l_u = l;
    let mut rows_u = rows as u32;
    let mut ne_u = num_experts as u32;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") wt_u,
        inout("+l") dt_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") rows_u,
        inout("+r") ne_u,
        clobber("memory"),
    );
    let mode_flags = *((args_u + P_MODE_FLAGS as u64 * 8) as *const u64);
    let gu_flags = *((args_u + super::fused_st_moe_gateup::P_GU_FLAGS as u64 * 8) as *const u64);
    if (mode_flags & (1 << 2)) != 0 || (gu_flags & 1) != 0 || rows_u > 16 {
        return;
    }
    let trunk_mxfp8 = *((wt_u as *const u64)
        .add(l_u as usize * super::MG_W_STRIDE + super::MG_W_TRUNK_MXFP8))
        != 0;
    if !trunk_mxfp8 {
        return;
    }
    let sh_m = *((args_u + super::fused_st_moe_gateup::P_SH_M as u64 * 8) as *const u64) as u32;
    if sh_m != 640 || ne_u != 512 {
        return;
    }
    let part_base = *((dt_u as *const u64).add(super::MG_D_DENSE_PART)) as *const f32;
    let sh_out_chk = *((args_u + super::fused_st_moe_gateup::P_SH_OUT as u64 * 8) as *const u64);
    if part_base.is_null() || sh_out_chk == 0 {
        super::refuse_trap();
    }
    let s_k = super::fused_st_moe_gateup::pre_split_k(rows_u as usize) as u32;
    let g_off = super::fused_st_moe_gateup::pre_shg_off(rows_u as usize, 512, s_k as usize);
    let u_off =
        super::fused_st_moe_gateup::pre_shu_off(rows_u as usize, 512, sh_m as usize, s_k as usize);
    let live_u = eff_live_rows(args_u, rows_u);
    let total = live_u * sh_m;
    let stride = ((FUSED_CTAS - 1) * 256) as u32;
    let mut idx = ((bx_u as usize - 1) * 256 + tid_u as usize) as u32;
    while idx < total {
        let gp = part_base.add(g_off + (idx * s_k) as usize);
        let up = part_base.add(u_off + (idx * s_k) as usize);
        let mut gs = 0.0f32;
        let mut us = 0.0f32;
        let mut s = 0u32;
        while s < s_k {
            gs += *gp.add(s as usize);
            us += *up.add(s as usize);
            s += 1;
            // Keep 1x loop order: blocks LLVM 4x+2x LCSSA-pointer peel & ptxas 20-load burst spills.
            cuda_device::ptx_asm!("", inout("+r") s, inout("+f") gs, inout("+f") us);
        }
        cuda_device::ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+r") idx,
            inout("+f") gs,
            inout("+f") us,
            clobber("memory"),
        );
        let r = idx / 640u32;
        let col = idx % 640u32;
        let sh_stride =
            *((args_u + super::fused_st_moe_gateup::P_SH_STRIDE as u64 * 8) as *const u64);
        let sh_out_base =
            *((args_u + super::fused_st_moe_gateup::P_SH_OUT as u64 * 8) as *const u64) as *mut f32;
        *sh_out_base.add((r as u64 * sh_stride) as usize + col as usize) =
            gs * super::sigmoid(gs) * us;
        idx += stride;
    }
}

#[inline(always)]
unsafe fn dec_phase_topk10(args_u: u64, dt_u: u64, bx_u: u32, tid_u: u32) {
    let mut args_u = args_u;
    let mut dt_u = dt_u;
    let mut bx_u = bx_u;
    let mut tid_u = tid_u;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") dt_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    let mut vb = bx_u;
    while vb < GRID_A1 as u32 {
        let num_experts = *((args_u + A_NE as u64 * 8) as *const u64) as i32;
        if num_experts == 512 && dt_u != 0 {
            reduce_and_topk10_dec_fast(args_u, dt_u, tid_u);
        } else if tid_u < 32 {
            let logits = *((args_u + A_LOGITS as u64 * 8) as *const u64);
            let mut args_u2 = args_u;
            let mut tid_u2 = tid_u;
            let mut logits_u = logits;
            let mut ne_u = num_experts as u32;
            cuda_device::ptx_asm!(
                "",
                inout("+l") args_u2,
                inout("+l") logits_u,
                inout("+r") tid_u2,
                inout("+r") ne_u,
                clobber("memory"),
            );
            let cx2 = Ctx {
                bx: 0,
                tid: tid_u2 as usize,
                dt: 0,
                wt: 0,
                args: args_u2,
                aux: 0,
            };
            // router_topk10(d_router_logits, d_slot, d_rweights, 512)
            router_topk10(
                &cx2,
                logits_u as *const f32,
                A_SLOT_MAP,
                A_RW,
                0,
                0,
                0,
                ne_u as i32,
            );
        }
        vb += FUSED_CTAS as u32;
    }
}

#[inline(always)]
unsafe fn dec_phase_reduce_sh(args_u: u64, dt_u: u64, bx_u: u32, tid_u: u32) {
    let mut args_u = args_u;
    let mut dt_u = dt_u;
    let mut bx_u = bx_u;
    let mut tid_u = tid_u;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") dt_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    let cx = Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt: dt_u,
        wt: 1,
        args: args_u,
        aux: 0,
    };
    reduce_gateup_sh_dec(&cx);
}

#[inline(always)]
/// `k_base` is the boundary number this stage's body STARTS at, i.e. the
/// stage's two internal barriers complete at `k_base + 1` and `k_base + 2`.
/// The lead passes its RUNNING counter (`fused.rs`, the
/// `super::fused_st_moe_router::run(&cx, l, k)` call, followed by
/// `k += ROUTER_INTERNAL`): the program is non-uniform because the five PLE
/// stages run inside layer 1, so `k_base = K0(l) + 14 = 15 + 20*l + 5*[l >= 2]`
/// and the uniform baked `A_KSTAGE + l*A_BPL` form does not hold from layer 2.
///
/// `l` is unused: every operand is either layer-invariant or already resolved
/// per layer by S_MOE_GATEUP, which owns gate_w.
pub(crate) unsafe fn run(cx: &Ctx, _l: u32, k_base: u64, n_bound_total: u64) {
    let _ = (k_base, n_bound_total);
    if cx.is_barrier_walk() {
        return;
    }
    let args_u = cx.args;
    let dt_u = cx.dt;
    let bx_u = cx.bx as u32;
    let tid_u = cx.tid as u32;

    dec_phase_topk10(args_u, dt_u, bx_u, tid_u);

    // CTAs 1..=320 compute `d_sh_m[0..640]` concurrently with CTA 0's `[A1]`.
    // Safe with `p3_bw_boost/fused_st_moe_shdown.rs` (`COOP_COSCHEDULE = true`),
    // where `S_MOE_SHDOWN` is a no-op and `S_MOE_GU` reads `d_sh_m` only after
    // the `+17` closing boundary (`b_wait!`).
    dec_phase_reduce_sh(args_u, dt_u, bx_u, tid_u);

    const _: () = assert!(super::fused::MERGE_M1_LANDED);
    let _ = (
        A_NSEL, A_EL, A_MO, A_MS, A_NK, A_GO, A_GC, A_GS, A_NG, A_DONE, A_GRP, A_EPOCH, A_NBOUND,
    );
}

// ===========================================================================
// PF17 (WAVE11-P1): the w-row PREFILL twin of `run`. Window `P_MOE_ROUTER` = 58
// (BRIEF-P1 §2.4), words declared host-side in
// `crates/engine/src/fused_args_moe.rs::p_moe_router`.
//
// THE NUMBER THIS FILE OWES PF01: TWO internal `stage_sync` calls per layer,
// exactly as `run` bills (`ROUTER_INTERNAL = 2`, fused.rs:829), and that count
// is INDEPENDENT OF THE WIDTH. 96 internals over the 48 MoE layers of the
// prefill leg, priced inside `n_bound_prefill`, never past 1055. Proof, one
// interval at a time:
//
//   interval 1 — [A1] `router_topk10` for `rows` rows, one row per VIRTUAL CTA
//     (16 < FUSED_CTAS = 376, so row r runs in CTA r's warp 0 and 360 CTAs
//     idle at the boundary exactly as the decode arm already does). The body
//     is the EXISTING `router_topk10`, not a re-spelling: it indexes the arena
//     at `cx.sh_f32(0)`/`cx.sh_f32(2)`, which is CTA-PRIVATE, so 16 concurrent
//     copies cannot collide and no extra rendezvous is needed. Its two
//     `cx.sync_n(32)` are partial barriers inside one interval, unbilled by
//     `n_bound_*` (which counts `stage_sync` calls, fused.rs:1602-1604), and
//     their count per row is a constant of the body: 20 per row, 320 for the
//     chunk, ZERO additional boundaries. The row loop is a `while` trip count
//     ABOVE the boundary, at top level, so it cannot move one.
//   interval 2 — [B] `moe_expert_index`, same body, `nsel = 10 * rows` (the
//     flattened chunk selection list). Its rendezvous count is
//     `1 + 2*ceil(log2(n)) + 1` with `n = num_experts = 512` — a function of
//     the EXPERT count, not of the selection count, because the Hillis-Steele
//     scan walks `while step < n` and `nsel` only lengthens the two inner
//     `while i < ns` index scans. Width-invariant, and unbilled either way.
//   interval 3 — [C] `moe_group_index`, identical argument.
//   boundaries j=1, j=2 — the ONLY `stage_sync` calls, one after interval 1 and
//     one after interval 2, targets `(epoch * n_bound + k_base + j) * FUSED_INC`
//     as in `run`.
//
// WHY THIS IS THE HANG-AT-REPLAY-1 LAW AND NOT A COMMENT: `n_bound_prefill` is
// a function of layers only (BRIEF §2.3), so a 3-token tail chunk must retire
// the same count as a 16-token one. Masked rows therefore RUN: their logits are
// real (gateup's `run_pre` quantises and dots them too, never skipping), their
// top-10 is real, and their `slot`/`rweight` rows are written and simply not
// consumed downstream. A row-count-dependent launch total would turn the epoch
// at the wrong boundary and park 376 resident CTAs invisibly to a bit diff.
//
// NO CROSS-CTA REDUCTION IS ADDED. Top-k is a per-row warp-local selection
// (16 values/lane scan + the 5-step `shuffle_down_f32` tree), and the only
// grid-wide dependences are the two boundaries that already exist. Spreading
// one row across several warps or CTAs WOULD need either a per-warp named
// barrier at count 32 (eight concurrent (0,32) rendezvous in one CTA is the
// mixed-count shape CONTRACT.md forbids, and ids are capped at {0,1} by
// `MAX_STAGE_BARRIER_ID`) or a shared-memory winner tree — neither is bought
// here. Price paid instead: 16 rows resolved on 16 CTAs' warp 0, so interval 1
// serialises nothing but leaves 360 CTAs idle for one 10-round top-k (see
// ## FINDINGS of the PF17 report).
//
// AKS_MOE_UNION = 0 (shipped env): [B]/[C] remain the UNION arm's index build,
// which nothing in the fused program reads. They stay because the geometry
// bills their two barriers; `moe_union.rs` is not touched, lit up, or routed
// through by this port. The cost is dead work, never a bit, never a boundary.
// ===========================================================================

/// Prefill window base: `P_MOE_ROUTER * ARG_STRIDE` = 58*64 = 3712, inside the
/// [S_MAX, D_BASE) headroom. `D_MAX` and `BLOB_WORDS` do not move.
const PBASE: usize = 58 * super::fused::ARG_STRIDE;
/// The four odometer words, same roles as `A_DONE`/`A_GRP`/`A_EPOCH`/`A_NBOUND`
/// but carrying the PREFILL launch's own bank-2 count — never the 973 and never
/// the 1055 (COMPOSE.md §2.3 item 2: an internal boundary aimed at another
/// launch's total is the replay-1 hang).
const P_DONE: usize = PBASE + 0;
const P_GRP: usize = PBASE + 1;
const P_EPOCH: usize = PBASE + 2;
const P_NBOUND: usize = PBASE + 3;
/// Boundaries done before layer 0's router interval opens, in THIS launch.
const P_K0: usize = PBASE + 4;
/// The prefill ladder's width per layer. Must be a CONSTANT: see the note on
/// the `k_base` derivation inside `run_pre`.
const P_BPL_PRE: usize = PBASE + 5;
/// Per-row logits base — the producer is `P_MOE_GATEUP`'s `P_OUT`.
const P_LOGITS: usize = PBASE + 6;
/// f32 between rows of logits (demanded == `A_NE` == 512).
const P_LOGITS_STRIDE: usize = PBASE + 7;
/// Per-row top-10 out base.
const P_SLOT: usize = PBASE + 8;
/// i32 between rows of slots (demanded == 10).
const P_SLOT_STRIDE: usize = PBASE + 9;
/// Per-row softmax weight out base.
const P_RW: usize = PBASE + 10;
/// f32 between rows of weights (demanded == 10).
const P_RW_STRIDE: usize = PBASE + 11;
const P_NE: usize = PBASE + 12;
/// Flattened selection count this launch indexes: demanded == 10 * rows.
const P_NSEL: usize = PBASE + 13;
/// Rows in this launch — demanded == `PRE_W`; the masked tail is not a skip.
const P_ROWS: usize = PBASE + 14;
pub(crate) const P_EL: usize = PBASE + 15;
pub(crate) const P_MO: usize = PBASE + 16;
pub(crate) const P_MS: usize = PBASE + 17;
pub(crate) const P_NK: usize = PBASE + 18;
pub(crate) const P_GO: usize = PBASE + 19;
pub(crate) const P_GC: usize = PBASE + 20;
pub(crate) const P_GS: usize = PBASE + 21;
pub(crate) const P_NG: usize = PBASE + 22;
/// Wide-`W` (`WIDE_W_ABI_CONTRACT.md` §2.2, SID 58 `+23..=24`):
/// `A_TILE_BM` (`32`, `64`, or `128`; `0` = legacy `16`) and `A_MODE_FLAGS`
/// (bit 0 = `wide_hist_tiledesc`, bit 1 = `lpt_2tier_sort`, bit 2 = `skip_reduce_sh_when_sk1`).
pub(crate) const P_TILE_BM: usize = PBASE + 23;
pub(crate) const P_MODE_FLAGS: usize = PBASE + 24;
/// Team 2 Window `93` `B_ROW_META_PTR` (`5952`) & `B_NUM_ROWS` (`5953`; valid ONLY while `5952 != 0`).
const B_ROW_META_PTR_WORD: usize = 93 * super::fused::ARG_STRIDE;
const B_NUM_ROWS_WORD: usize = 93 * super::fused::ARG_STRIDE + 1;
/// Verify live-row mask (`P_MOE_DOWN + 14` = `3854`; `0` on `prefill_round`).
const R_LIVE_ROWS_WORD: usize = super::fused::P_MOE_DOWN as usize * super::fused::ARG_STRIDE + 14;
/// Wave-2 Window `94` EVICT adaptive verify width (`6058`) & mode flags (`6066`, bit 0 = EVICT).
pub(crate) const V_LIVE_ROWS_DEV_WORD: usize = 94 * super::fused::ARG_STRIDE + 42;
const SPEC_MODE_FLAGS_WORD: usize = 94 * super::fused::ARG_STRIDE + 50;
const SPEC_FLAG_EVICT_ADAPTIVE_W: u64 = 1 << 0;
const WIDE_W_MAX: usize = 2048;

/// Compact `8`-byte expert tile descriptor replacing `16x`-padded `mu_gs` on wide-`W`
/// (`WIDE_W_ABI_CONTRACT.md` §1.2, stored in `P_GS` when `P_MODE_FLAGS & 1 != 0`).
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub(crate) struct TileDesc {
    pub(crate) expert: u16,
    pub(crate) cnt: u16,
    pub(crate) ms_off: u32,
}
pub(crate) const TILE_DESC_CAP: usize = 1024;
const _: () =
    assert!(core::mem::size_of::<TileDesc>() == 8 && core::mem::align_of::<TileDesc>() == 8);

const _: () = assert!(
    PBASE == 3712
        && P_NG == 3734
        && P_MODE_FLAGS == 3736
        && R_LIVE_ROWS_WORD == 3854
        && B_ROW_META_PTR_WORD == 5952
        && B_NUM_ROWS_WORD == 5953
        && V_LIVE_ROWS_DEV_WORD == 6058
        && SPEC_MODE_FLAGS_WORD == 6066
);
const _: () = assert!(
    PBASE >= super::fused::S_MAX as usize * super::fused::ARG_STRIDE
        && P_MODE_FLAGS < super::fused::D_BASE as usize * super::fused::ARG_STRIDE,
    "P_MOE_ROUTER sits in the [S_MAX, D_BASE) headroom, not on a base id"
);

/// Effective live row count for `[A1]/[B]/[C]` (`1..=rows`):
/// 1. Team 2 `fused_batch_decode` Window `93` `B_NUM_ROWS` (`5953`), guarded strictly by
///    `B_ROW_META_PTR` (`5952`) `!= 0` (`moe_router_sh::moe_eff_live_rows_guarded`).
/// 2. Wave-2 EVICT adaptive verify width (`V_LIVE_ROWS_DEV` `6058` when `SPEC_FLAG_EVICT_ADAPTIVE_W`
///    is armed and consistent with `R_LIVE_ROWS`, or host-stamped `R_LIVE_ROWS` `3854` on `rows <= 8`),
///    fenced against LLVM loop hoisting (`0` spills) and strictly isolated from `prefill_round`.
/// 3. Fallback `rows`.
#[inline(always)]
unsafe fn eff_live_rows(args_u: u64, rows: u32) -> u32 {
    if *((args_u + B_ROW_META_PTR_WORD as u64 * 8) as *const u64) != 0 {
        let b_rows = *((args_u + B_NUM_ROWS_WORD as u64 * 8) as *const u64) as u32;
        if b_rows > 0 && b_rows <= rows {
            return b_rows;
        }
    }
    if rows <= super::fused::VERIFY_W as u32 {
        let r_live = *((args_u + R_LIVE_ROWS_WORD as u64 * 8) as *const u64) as u32;
        let spec_flags = *((args_u + SPEC_MODE_FLAGS_WORD as u64 * 8) as *const u64);
        if (spec_flags & SPEC_FLAG_EVICT_ADAPTIVE_W) != 0 {
            let mut v_rows = *((args_u + V_LIVE_ROWS_DEV_WORD as u64 * 8) as *const u64) as u32;
            cuda_device::ptx_asm!("", inout("+r") v_rows);
            if v_rows > 0 && v_rows <= rows && (r_live == 0 || r_live == v_rows) {
                return v_rows;
            }
        }
        if r_live > 0 && r_live <= rows {
            let mut lr = r_live;
            cuda_device::ptx_asm!("", inout("+r") lr);
            return lr;
        }
    }
    rows
}

#[inline(always)]
unsafe fn shfl_idx_u32_rt(v: u32, src_lane: u32) -> u32 {
    let out: u32;
    cuda_device::ptx_asm!(
        "shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;",
        out("=r") out,
        in("r") v,
        in("r") src_lane,
    );
    out
}
/// The count this stage owes the prefill bill is the SAME two the decode leg
/// bills, so PF01's `n_bound_prefill` prices the router as
/// `ROUTER_INTERNAL * n_layers` = 96 internal boundaries at 48 layers.
const ROUTER_INTERNAL_PRE: u64 = 2;
const _: () = assert!(ROUTER_INTERNAL_PRE == super::fused::ROUTER_INTERNAL_PRE as u64);

/// [A1] for one chunk row. `router_topk10` is NOT re-spelled: the arena words
/// it uses (0..2 for the winner handoff, 2..12 for the ten winners) are
/// CTA-private, and this arm runs at most one row per CTA, so 16 rows in 16
/// CTAs are 16 independent copies of the certified m=1 body. Bit-identity to
/// the decode arm therefore holds by construction, not by argument.
///
/// ROW INDEXING (the W13 item-4 seam against the m=1 twin): the slot row walks
/// `slot_stride` (word 58.9) and the weight row walks `rw_stride` (word 58.11)
/// — the two strides the host publishes separately and the refusal below pins
/// to 10 each. The m=1 `run` twin has only row 0 (`slot_map.add(k)`,
/// `router_weights.add(i)`, k/i < 10), so the prefill leg's per-row bases are
/// the ONLY place a stride can bite; taking `rw_stride` from the window rather
/// than reusing `slot_stride` makes word 58.11 load-bearing, so a host that
/// ever published a non-10 weight pitch is caught by the trap instead of by a
/// silent overlap of the next row's weights.
#[inline(always)]
unsafe fn router_topk10_row(
    cx: &Ctx,
    r: u32,
    num_experts: i32,
    logits_stride: u32,
    sel_stride: u32,
    rw_stride: u32,
) {
    router_topk10(
        cx,
        cx.ap_row::<f32>(P_LOGITS, r, (logits_stride * 4) as u64) as *const f32,
        P_SLOT,
        P_RW,
        r,
        sel_stride * 4,
        rw_stride * 4,
        num_experts,
    );
}

#[inline(always)]
unsafe fn pre_validate(args_u: u64, l: u32, k_base: u64, n_bound_total: u32) {
    let mut args_u = args_u;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        clobber("memory"),
    );
    let cx = Ctx {
        bx: 0,
        tid: 0,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    let rows = cx.a64(P_ROWS) as usize;
    let num_experts = cx.a64(P_NE) as i32;
    let nsel = cx.a64(P_NSEL) as i32;
    if rows == 0
        || rows > WIDE_W_MAX
        || nsel as usize != 10 * rows
        || cx.a64(P_LOGITS_STRIDE) as usize != num_experts as usize
        || cx.a64(P_SLOT_STRIDE) as usize != 10
        || cx.a64(P_RW_STRIDE) as usize != 10
        || cx.a64(P_LOGITS) == 0
        || cx.a64(P_SLOT) == 0
        || cx.a64(P_RW) == 0
        || cx.a64(P_EL) == 0
        || cx.a64(P_MO) == 0
        || cx.a64(P_MS) == 0
        || cx.a64(P_NK) == 0
        || cx.a64(P_GO) == 0
        || cx.a64(P_GC) == 0
        || cx.a64(P_GS) == 0
        || cx.a64(P_NG) == 0
        || cx.a64(P_DONE) == 0
        || cx.a64(P_GRP) == 0
        || cx.a64(P_EPOCH) == 0
    {
        super::refuse_trap();
    }
    let mut nb_u = n_bound_total;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") nb_u,
        clobber("memory"),
    );
    let cx2 = Ctx {
        bx: 0,
        tid: 0,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    let n_bound = if nb_u == 0 {
        cx2.a64(P_NBOUND)
    } else {
        nb_u as u64
    };
    let k0 = cx2.a64(P_K0);
    let bpl_pre = cx2.a64(P_BPL_PRE);
    const _: () = assert!(ROUTER_INTERNAL_PRE == 2);
    if n_bound == 0 || bpl_pre == 0 || k0 == 0 || k_base < k0 + bpl_pre * l as u64 {
        super::refuse_trap();
    }
}

#[inline(always)]
unsafe fn pre_phase_topk10(args_u: u64, wt_u: u64, dt_u: u64, bx_u: u32, tid_u: u32, l_u: u32) {
    let mut args_u = args_u;
    let mut wt_u = wt_u;
    let mut dt_u = dt_u;
    let mut bx_u = bx_u;
    let mut tid_u = tid_u;
    let mut l_u = l_u;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") wt_u,
        inout("+l") dt_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    if tid_u >= 32 {
        return;
    }
    let cx = Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt: dt_u,
        wt: wt_u,
        args: args_u,
        aux: 0,
    };
    let rows = cx.a64(P_ROWS) as u32;
    let live_rows = eff_live_rows(args_u, rows);
    let mut vb = bx_u;
    while vb < live_rows {
        let logits_stride = cx.a64(P_LOGITS_STRIDE) as u32;
        let num_experts = cx.a64(P_NE) as i32;
        let logits = cx.ap::<f32>(P_LOGITS);
        reduce_gateup_router_pre(
            &cx,
            l_u,
            vb as usize,
            logits.add((vb * logits_stride) as usize),
            num_experts as usize,
            rows as usize,
        );
        let slot_stride = cx.a64(P_SLOT_STRIDE) as u32;
        let rw_stride = cx.a64(P_RW_STRIDE) as u32;
        router_topk10_row(
            &cx,
            vb,
            cx.a64(P_NE) as i32,
            cx.a64(P_LOGITS_STRIDE) as u32,
            slot_stride,
            rw_stride,
        );
        vb += FUSED_CTAS as u32;
    }
}

/// Wide-`W` 8-warp/CTA barrier-free `router_topk10` (`num_experts == 512`):
/// each warp resolves 1 token row completely in registers (4 x `ld.v4.f32`, 0 global re-reads,
/// `shfl.sync.idx` winner broadcast, 0 `bar.sync`, warp-private 16-word `topv` slice in `ARENA_W_ROUTER`).
#[inline(always)]
unsafe fn pre_phase_topk10_wide(args_u: u64, bx_u: u32, tid_u: u32) {
    let mut args_u = args_u;
    let mut bx_u = bx_u;
    let mut tid_u = tid_u;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    let cx = Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    let rows = cx.a64(P_ROWS) as u32;
    let live_rows = eff_live_rows(args_u, rows);
    let num_experts = cx.a64(P_NE) as i32;
    let logits_stride = cx.a64(P_LOGITS_STRIDE) as u32;
    let slot_stride = cx.a64(P_SLOT_STRIDE) as u32;
    let rw_stride = cx.a64(P_RW_STRIDE) as u32;

    if num_experts != 512 {
        if tid_u < 32 {
            let mut vb = bx_u;
            while vb < live_rows {
                router_topk10_row(&cx, vb, num_experts, logits_stride, slot_stride, rw_stride);
                vb += FUSED_CTAS as u32;
            }
        }
        return;
    }

    let warp = tid_u >> 5;
    let lane = tid_u & 31;
    let blk = lane * 16;
    let topv = cx.sh_f32((warp * 16) as usize);
    let stride = (FUSED_CTAS as u32) * 8;
    let mut r = bx_u * 8 + warp;
    while r < live_rows {
        let row_logits = cx.ap_row::<f32>(P_LOGITS, r, (logits_stride * 4) as u64) as *const f32;
        let q0 = super::ld_v4_f32(row_logits.add(blk as usize));
        let q1 = super::ld_v4_f32(row_logits.add(blk as usize + 4));
        let q2 = super::ld_v4_f32(row_logits.add(blk as usize + 8));
        let q3 = super::ld_v4_f32(row_logits.add(blk as usize + 12));
        let mut used = 0u32;
        let mut k = 0u32;
        while k < 10 {
            let mut best = -1e30f32;
            let mut bidx = -1i32;
            macro_rules! chk16 {
                ($idx:expr, $val:expr) => {{
                    if (used & (1u32 << $idx)) == 0 && (bidx < 0 || $val > best) {
                        best = $val;
                        bidx = (blk + $idx) as i32;
                    }
                }};
            }
            chk16!(0, q0.0);
            chk16!(1, q0.1);
            chk16!(2, q0.2);
            chk16!(3, q0.3);
            chk16!(4, q1.0);
            chk16!(5, q1.1);
            chk16!(6, q1.2);
            chk16!(7, q1.3);
            chk16!(8, q2.0);
            chk16!(9, q2.1);
            chk16!(10, q2.2);
            chk16!(11, q2.3);
            chk16!(12, q3.0);
            chk16!(13, q3.1);
            chk16!(14, q3.2);
            chk16!(15, q3.3);
            // L1-A5: single-instruction `redux.sync.max.u32` over IEEE-754 order-preserving
            // bijection (normalizing -0.0 -> +0.0 for exact tie parity) + `ballot`/`trailing_zeros`
            // lowest-lane tie-break (lane L owns experts [16*L, 16*L+15], so lower lane <=> lower
            // expert index; 0-ULP bit-exact vs 5-stage shuffle_down tree). All 32 lanes are
            // converged on warp-uniform `r < live_rows` and `k < 10`.
            let u0 = best.to_bits();
            let u = if u0 == 0x8000_0000 { 0u32 } else { u0 };
            let ord = u ^ ((((u as i32) >> 31) as u32) | 0x8000_0000);
            let win_ord = super::redux_max_u32(ord);
            let win_mask = warp::ballot(ord == win_ord);
            let win_lane = win_mask.trailing_zeros();
            let win = shfl_idx_u32_rt(bidx as u32, win_lane) as i32;
            let wu = win as u32;
            if wu >= blk && wu < blk + 16 {
                used |= 1u32 << (wu - blk);
            }
            if lane == 0 {
                let win_bits = win_ord ^ ((((!(win_ord as i32)) >> 31) as u32) | 0x8000_0000);
                let slot_map = cx.ap_row::<i32>(P_SLOT, r, (slot_stride * 4) as u64);
                *slot_map.add(k as usize) = win;
                *topv.add(k as usize) = f32::from_bits(win_bits);
            }
            k += 1;
        }
        if lane == 0 {
            let rw_out = cx.ap_row::<f32>(P_RW, r, (rw_stride * 4) as u64);
            let base = *topv;
            let mut sum = 0.0f32;
            let mut i = 0usize;
            while i < 10 {
                let v = (*topv.add(i) - base).exp();
                *topv.add(i) = v;
                sum += v;
                i += 1;
            }
            let mut i = 0usize;
            while i < 10 {
                *rw_out.add(i) = *topv.add(i) / sum;
                i += 1;
            }
        }
        r += stride;
    }
}

/// Wide-`W` [B]: 512-bin SMEM parallel histogram + Hillis-Steele prefix sum + parallel scatter
/// (`O(10*W / 256)` on CTA 0, `< 2 us` at `W = 1024`, fits strictly inside `ARENA_W_ROUTER = 2,048`w).
#[inline(always)]
unsafe fn moe_expert_index_wide(mut args_u: u64, mut tid_u: u32) {
    let ne_guard = *((args_u + P_NE as u64 * 8) as *const u64) as u32;
    if ne_guard > ORIG_NTHR as u32 {
        super::refuse_trap();
    }
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    let cx = Ctx {
        bx: 0,
        tid: tid_u as usize,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    let cnt = cx.sh_f32(0) as *mut i32;
    let pre = cx.sh_f32(ORIG_NTHR) as *mut i32;
    let rank = cx.sh_f32(2 * ORIG_NTHR) as *mut i32;
    let cursor = cx.sh_f32(3 * ORIG_NTHR) as *mut i32;
    let slots = cx.ap::<i32>(P_SLOT) as *const i32;
    let rows_u = cx.a64(P_ROWS) as u32;
    let ns = eff_live_rows(args_u, rows_u) * 10;
    let ne = cx.a64(P_NE) as i32;
    let n = ne as u32;

    // Phase 1: Zero 512 bins & parallel atomicAdd_shared histogram.
    let t0 = tid_u;
    let t1 = tid_u + (BLOCK as u32);
    if t0 < n {
        *cnt.add(t0 as usize) = 0;
    }
    if t1 < n {
        *cnt.add(t1 as usize) = 0;
    }
    thread::sync_threads();
    let mut i = tid_u;
    while i < ns {
        let raw = *slots.add(i as usize);
        let em = ((raw % ne) + ne) % ne;
        let dst = shared::cvta_generic_to_shared_u32(cnt.add(em as usize) as *const u8);
        let _old: u32;
        cuda_device::ptx_asm!(
            "atom.shared.add.u32 %0, [%1], 1;",
            out("=r") _old,
            in("r") dst,
            clobber("memory"),
        );
        i += BLOCK as u32;
    }
    thread::sync_threads();

    if t0 < n {
        let c0 = *cnt.add(t0 as usize);
        *pre.add(t0 as usize) = c0;
        *rank.add(t0 as usize) = if c0 > 0 { 1 } else { 0 };
    }
    if t1 < n {
        let c1 = *cnt.add(t1 as usize);
        *pre.add(t1 as usize) = c1;
        *rank.add(t1 as usize) = if c1 > 0 { 1 } else { 0 };
    }
    thread::sync_threads();

    // Phase 2: 9-step Hillis-Steele inclusive prefix sum over 512 bins.
    let mut step = 1u32;
    while step < n {
        let mut va0 = 0i32;
        let mut va1 = 0i32;
        let mut vb0 = 0i32;
        let mut vb1 = 0i32;
        if t0 < n && t0 >= step {
            va0 = *pre.add((t0 - step) as usize);
            vb0 = *rank.add((t0 - step) as usize);
        }
        if t1 < n && t1 >= step {
            va1 = *pre.add((t1 - step) as usize);
            vb1 = *rank.add((t1 - step) as usize);
        }
        thread::sync_threads();
        if t0 < n {
            *pre.add(t0 as usize) += va0;
            *rank.add(t0 as usize) += vb0;
        }
        if t1 < n {
            *pre.add(t1 as usize) += va1;
            *rank.add(t1 as usize) += vb1;
        }
        thread::sync_threads();
        step <<= 1;
    }

    // Phase 3: Exclusive offsets + mu_el / mu_mo / mu_nk + SMEM cursor init.
    let memb_off = cx.ap::<i32>(P_MO);
    let expert_list = cx.ap::<i32>(P_EL);
    if t0 < n {
        let cv = *cnt.add(t0 as usize);
        let off = *pre.add(t0 as usize) - cv;
        *cursor.add(t0 as usize) = off;
        *memb_off.add(t0 as usize) = off;
        if cv > 0 {
            *expert_list.add(*rank.add(t0 as usize) as usize - 1) = t0 as i32;
        }
    }
    if t1 < n {
        let cv = *cnt.add(t1 as usize);
        let off = *pre.add(t1 as usize) - cv;
        *cursor.add(t1 as usize) = off;
        *memb_off.add(t1 as usize) = off;
        if cv > 0 {
            *expert_list.add(*rank.add(t1 as usize) as usize - 1) = t1 as i32;
        }
    }
    thread::sync_threads();
    if tid_u == 0 {
        *memb_off.add(n as usize) = ns as i32;
        *cx.ap::<i32>(P_NK) = *rank.add((n - 1) as usize);
    }

    // Phase 4: Parallel SMEM-cursor scatter to mu_ms[0..ns].
    let memb_slot = cx.ap::<i32>(P_MS);
    let mut j = tid_u;
    while j < ns {
        let raw = *slots.add(j as usize);
        let em = ((raw % ne) + ne) % ne;
        let c_addr = shared::cvta_generic_to_shared_u32(cursor.add(em as usize) as *const u8);
        let pos: u32;
        cuda_device::ptx_asm!(
            "atom.shared.add.u32 %0, [%1], 1;",
            out("=r") pos,
            in("r") c_addr,
            clobber("memory"),
        );
        *memb_slot.add(pos as usize) = j as i32;
        j += BLOCK as u32;
    }
}

/// Wide-`W` [C]: Emits compact 8-byte `TileDesc` array into `P_GS` (`<= 672` entries) with
/// optional 2-tier LPT ordering (`P_MODE_FLAGS & 2 != 0`: hot `g_e >= 2` first, cold `g_e == 1` second).
#[inline(always)]
unsafe fn moe_group_index_wide(mut args_u: u64, mut tid_u: u32) {
    let ne_guard = *((args_u + P_NE as u64 * 8) as *const u64) as u32;
    if ne_guard > ORIG_NTHR as u32 {
        super::refuse_trap();
    }
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    let cx = Ctx {
        bx: 0,
        tid: tid_u as usize,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    let cnt = cx.sh_f32(0) as *mut i32;
    let pre_hot = cx.sh_f32(ORIG_NTHR) as *mut i32;
    let pre_cold = cx.sh_f32(2 * ORIG_NTHR) as *mut i32;
    let n = cx.a64(P_NE) as u32;
    let rows_u = cx.a64(P_ROWS) as u32;
    let bm_raw = cx.a64(P_TILE_BM) as i32;
    let bm = if bm_raw == 128 {
        128
    } else if bm_raw == 32 && rows_u <= 512 {
        32
    } else if rows_u > 512 {
        if bm_raw == 64 { 64 } else { 128 }
    } else if rows_u >= 64 {
        32
    } else {
        64
    };
    let lpt = (cx.a64(P_MODE_FLAGS) & (1 << 1)) != 0;
    let memb_off = cx.ap::<i32>(P_MO) as *const i32;
    let t0 = tid_u;
    let t1 = tid_u + (BLOCK as u32);

    if t0 < n {
        let c = *memb_off.add((t0 + 1) as usize) - *memb_off.add(t0 as usize);
        let g = (c + bm - 1) / bm;
        *cnt.add(t0 as usize) = g;
        *pre_hot.add(t0 as usize) = if !lpt || g >= 2 { g } else { 0 };
        *pre_cold.add(t0 as usize) = if lpt && g == 1 { 1 } else { 0 };
    }
    if t1 < n {
        let c = *memb_off.add((t1 + 1) as usize) - *memb_off.add(t1 as usize);
        let g = (c + bm - 1) / bm;
        *cnt.add(t1 as usize) = g;
        *pre_hot.add(t1 as usize) = if !lpt || g >= 2 { g } else { 0 };
        *pre_cold.add(t1 as usize) = if lpt && g == 1 { 1 } else { 0 };
    }
    thread::sync_threads();

    let mut step = 1u32;
    while step < n {
        let mut h0 = 0i32;
        let mut h1 = 0i32;
        let mut c0 = 0i32;
        let mut c1 = 0i32;
        if t0 < n && t0 >= step {
            h0 = *pre_hot.add((t0 - step) as usize);
            c0 = *pre_cold.add((t0 - step) as usize);
        }
        if t1 < n && t1 >= step {
            h1 = *pre_hot.add((t1 - step) as usize);
            c1 = *pre_cold.add((t1 - step) as usize);
        }
        thread::sync_threads();
        if t0 < n {
            *pre_hot.add(t0 as usize) += h0;
            *pre_cold.add(t0 as usize) += c0;
        }
        if t1 < n {
            *pre_hot.add(t1 as usize) += h1;
            *pre_cold.add(t1 as usize) += c1;
        }
        thread::sync_threads();
        step <<= 1;
    }

    let total_hot = *pre_hot.add((n - 1) as usize);
    let total_cold = *pre_cold.add((n - 1) as usize);
    let total_tiles = total_hot + total_cold;
    if (total_tiles as usize) > TILE_DESC_CAP {
        super::refuse_trap();
    }
    if tid_u == 0 {
        *cx.ap::<i32>(P_NG) = total_tiles;
    }

    let grp_off = cx.ap::<i32>(P_GO);
    let grp_cnt = cx.ap::<i32>(P_GC);
    let tiles = cx.ap::<TileDesc>(P_GS);
    let mut q = 0u32;
    while q < VT_PER_LANE as u32 {
        let t = tid_u + q * (BLOCK as u32);
        if t < n {
            let g_e = *cnt.add(t as usize);
            let g0 = if g_e == 0 {
                0
            } else if !lpt || g_e >= 2 {
                *pre_hot.add(t as usize) - g_e
            } else {
                total_hot + *pre_cold.add(t as usize) - 1
            };
            *grp_off.add(t as usize) = g0;
            if g_e > 0 {
                let off = *memb_off.add(t as usize);
                let c = *memb_off.add((t + 1) as usize) - off;
                let mut j = 0i32;
                while j < g_e {
                    let cnt_j = (c - j * bm).min(bm);
                    let idx = (g0 + j) as usize;
                    *grp_cnt.add(idx) = cnt_j;
                    *tiles.add(idx) = TileDesc {
                        expert: t as u16,
                        cnt: cnt_j as u16,
                        ms_off: (off + j * bm) as u32,
                    };
                    j += 1;
                }
            }
        }
        q += 1;
    }
}

#[inline(always)]
unsafe fn pre_boundary(
    args_u: u64,
    bx_u: u32,
    k_base: u64,
    n_bound_total: u32,
    j: u64,
    bank: usize,
) {
    let mut args_u = args_u;
    let mut bx_u = bx_u;
    let mut nb_u = n_bound_total;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") nb_u,
        clobber("memory"),
    );
    let cx = Ctx {
        bx: bx_u as usize,
        tid: 0,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    let done = cx.a64(P_DONE) as *mut u64;
    let grp = cx.a64(P_GRP) as *mut u64;
    let epoch = cx.a64(P_EPOCH) as *mut u64;
    let n_bound = if nb_u == 0 {
        cx.a64(P_NBOUND)
    } else {
        nb_u as u64
    };
    boundary(&cx, done, grp, epoch, k_base, j, n_bound, bank);
}

#[inline(always)]
unsafe fn pre_phase_reduce_sh(args_u: u64, wt_u: u64, dt_u: u64, bx_u: u32, tid_u: u32, l_u: u32) {
    let mut args_u = args_u;
    let mut wt_u = wt_u;
    let mut dt_u = dt_u;
    let mut bx_u = bx_u;
    let mut tid_u = tid_u;
    let mut l_u = l_u;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") wt_u,
        inout("+l") dt_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    let cx = Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt: dt_u,
        wt: wt_u,
        args: args_u,
        aux: 0,
    };
    let rows = cx.a64(P_ROWS) as usize;
    let num_experts = cx.a64(P_NE) as usize;
    reduce_gateup_sh_pre(&cx, l_u, rows, num_experts);
}

#[inline(always)]
unsafe fn pre_phase_expert_index(args_u: u64, bx_u: u32, tid_u: u32) {
    let mut args_u = args_u;
    let mut bx_u = bx_u;
    let mut tid_u = tid_u;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    let nv = GRID.0 * GRID.1;
    let mut vb = bx_u;
    while vb < nv {
        moe_expert_index(args_u, tid_u);
        vb += FUSED_CTAS as u32;
    }
}

#[inline(always)]
unsafe fn pre_phase_group_index(args_u: u64, bx_u: u32, tid_u: u32) {
    let mut args_u = args_u;
    let mut bx_u = bx_u;
    let mut tid_u = tid_u;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    let nv = GRID.0 * GRID.1;
    let mut vb = bx_u;
    while vb < nv {
        moe_group_index(args_u, tid_u);
        vb += FUSED_CTAS as u32;
    }
}

#[inline(always)]
unsafe fn run_pre_impl<const ALLOW_WIDE: bool>(
    cx: &Ctx,
    l: u32,
    k_base: u64,
    n_bound_total: u32,
    bank: usize,
) {
    let mut args_u = cx.args;
    pre_validate(args_u, l, k_base, n_bound_total);
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        clobber("memory"),
    );
    let wt_u = cx.wt;
    let dt_u = cx.dt;
    let bx_u = cx.bx as u32;
    let tid_u = cx.tid as u32;
    let rows_u = *((args_u + P_ROWS as u64 * 8) as *const u64) as u32;
    let mode_flags = *((args_u + P_MODE_FLAGS as u64 * 8) as *const u64);
    let gu_flags = *((args_u + super::fused_st_moe_gateup::P_GU_FLAGS as u64 * 8) as *const u64);
    let wide_mode = ALLOW_WIDE && ((mode_flags & 1) != 0 || rows_u > 16);
    let skip_reduce_sh = (mode_flags & (1 << 2)) != 0 || (gu_flags & 1) != 0 || rows_u > 16;

    // ---- interval 1: [A1] per-row router_topk10 -----------------------------
    if wide_mode {
        pre_phase_topk10_wide(args_u, bx_u, tid_u);
    } else {
        pre_phase_topk10(args_u, wt_u, dt_u, bx_u, tid_u, l);
    }

    // Boundary 1 of 2 — billed, width-independent (`ROUTER_INTERNAL_PRE == 2`).
    pre_boundary(args_u, bx_u, k_base, n_bound_total, 1, bank);

    if !skip_reduce_sh {
        pre_phase_reduce_sh(args_u, wt_u, dt_u, bx_u, tid_u, l);
    }

    // ---- interval 2: [B] expert histogram + scatter -------------------------
    if wide_mode {
        if bx_u == 0 {
            moe_expert_index_wide(args_u, tid_u);
        }
    } else {
        pre_phase_expert_index(args_u, bx_u, tid_u);
    }

    // Boundary 2 of 2 — billed, width-independent (`ROUTER_INTERNAL_PRE == 2`).
    pre_boundary(args_u, bx_u, k_base, n_bound_total, 2, bank);

    // ---- interval 3: [C] group / TileDesc emission --------------------------
    if wide_mode {
        if bx_u == 0 {
            moe_group_index_wide(args_u, tid_u);
        }
    } else {
        pre_phase_group_index(args_u, bx_u, tid_u);
    }
}

/// Stage-7C coherent global stores & warp/shared helpers for 1-CTA SMEM fused verify router.
#[inline(always)]
unsafe fn st_cg_i32_rt(p: *mut i32, v: i32) {
    cuda_device::ptx_asm!(
        "st.global.cg.s32 [%0], %1;",
        in("l") p,
        in("r") v,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn st_cg_f32_rt(p: *mut f32, v: f32) {
    cuda_device::ptx_asm!(
        "st.global.cg.f32 [%0], %1;",
        in("l") p,
        in("f") v,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn shfl_up_i32_rt(v: i32, delta: u32) -> i32 {
    let out: i32;
    cuda_device::ptx_asm!(
        "shfl.sync.up.b32 %0, %1, %2, 0x0, 0xffffffff;",
        out("=r") out,
        in("r") v,
        in("r") delta,
    );
    out
}

#[inline(always)]
unsafe fn atom_shared_add1_u32_rt(p: *mut i32) {
    let saddr = shared::cvta_generic_to_shared_u32(p as *const u8);
    let _old: u32;
    cuda_device::ptx_asm!(
        "atom.shared.add.u32 %0, [%1], 1;",
        out("=r") _old,
        in("r") saddr,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn atom_shared_or_u32_rt(p: *mut u32, mask: u32) {
    let saddr = shared::cvta_generic_to_shared_u32(p as *const u8);
    let _old: u32;
    cuda_device::ptx_asm!(
        "atom.shared.or.b32 %0, [%1], %2;",
        out("=r") _old,
        in("r") saddr,
        in("r") mask,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn st_cg_v4_i32_rt(p: *mut i32, a: i32, b: i32, c: i32, d: i32) {
    cuda_device::ptx_asm!(
        "st.global.cg.v4.s32 [%0], {%1,%2,%3,%4};",
        in("l") p,
        in("r") a,
        in("r") b,
        in("r") c,
        in("r") d,
        clobber("memory"),
    );
}

/// Stage-7C 1-CTA SMEM fused Verify router (`[A1] + [B] + [C]` in `< 0.6 us`, `0` grid barriers,
/// `2,432 B <= 24,576 B` SMEM): runs on all 256 threads of the 256th Track-A CTA strictly AFTER
/// CTA-wide `fence.acquire.gpu;`.
/// - Step 1: Warps `0..live_rows` (`live_rows <= 8`) resolve all `live_rows` `topk10` rows in
///   parallel (`0`-ULP identical to `topk10_from_logits_1warp`), writing `P_SLOT`/`P_RW` via `.cg`
///   and caching `sh_slots[0..live_rows*10]` in SMEM.
/// - Step 2: 512-bin SMEM histogram + 2-level warp prefix scan (`3` `bar.sync`s vs `36` Hillis-Steele)
///   + ascending `ms` scatter writing `P_GC`, `P_GS`, `P_NG` via `.cg` bit-identical to `[B]+[C]`.
#[inline(always)]
pub(crate) unsafe fn run_s7c_verify_router_1cta(
    mut args_u: u64,
    mut tid_u: u32,
    mut live_rows: u32,
) {
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") tid_u,
        inout("+r") live_rows,
        clobber("memory"),
    );
    let cx = Ctx {
        bx: 0,
        tid: tid_u as usize,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    let sh_slots = cx.sh_f32(0) as *mut i32; // [80] i32 = 320 B
    let sh_cnt = cx.sh_f32(80) as *mut i32; // [512] i32 = 2,048 B
    let sh_wsum = cx.sh_f32(592) as *mut i32; // [8] i32 = 32 B
    let sh_woff = cx.sh_f32(600) as *mut i32; // [8] i32 = 32 B

    const _: () = assert!(80 * 4 == 320 && 320 % 16 == 0);
    if tid_u < 128 {
        let sh_cnt_s = cuda_device::shared::cvta_generic_to_shared_u32(sh_cnt as *const u8);
        super::sts_v4_u32_s(sh_cnt_s + (tid_u << 4), 0, 0, 0, 0);
    }

    let warp = tid_u >> 5;
    let lane = tid_u & 31;
    if warp < live_rows {
        let row_logits = cx.ap_row::<f32>(P_LOGITS, warp, (512 * 4) as u64) as *const f32;
        let blk = lane * 16;
        let p = row_logits.add(blk as usize);
        let (q0, q1, q2, q3) = if ((row_logits as usize) & 15) == 0 {
            (
                ld_cg_v4_f32_rt(p),
                ld_cg_v4_f32_rt(p.add(4)),
                ld_cg_v4_f32_rt(p.add(8)),
                ld_cg_v4_f32_rt(p.add(12)),
            )
        } else {
            (
                (
                    ld_cg_f32_rt(p),
                    ld_cg_f32_rt(p.add(1)),
                    ld_cg_f32_rt(p.add(2)),
                    ld_cg_f32_rt(p.add(3)),
                ),
                (
                    ld_cg_f32_rt(p.add(4)),
                    ld_cg_f32_rt(p.add(5)),
                    ld_cg_f32_rt(p.add(6)),
                    ld_cg_f32_rt(p.add(7)),
                ),
                (
                    ld_cg_f32_rt(p.add(8)),
                    ld_cg_f32_rt(p.add(9)),
                    ld_cg_f32_rt(p.add(10)),
                    ld_cg_f32_rt(p.add(11)),
                ),
                (
                    ld_cg_f32_rt(p.add(12)),
                    ld_cg_f32_rt(p.add(13)),
                    ld_cg_f32_rt(p.add(14)),
                    ld_cg_f32_rt(p.add(15)),
                ),
            )
        };
        let mut used = 0u32;
        let mut my_slot = 0i32;
        let mut my_topv = 0.0f32;
        let mut k = 0u32;
        while k < 10 {
            let mut best = -1e30f32;
            let mut bidx = -1i32;
            macro_rules! chk16_v {
                ($idx:expr, $val:expr) => {{
                    if (used & (1u32 << $idx)) == 0 && (bidx < 0 || $val > best) {
                        best = $val;
                        bidx = (blk + $idx) as i32;
                    }
                }};
            }
            chk16_v!(0, q0.0);
            chk16_v!(1, q0.1);
            chk16_v!(2, q0.2);
            chk16_v!(3, q0.3);
            chk16_v!(4, q1.0);
            chk16_v!(5, q1.1);
            chk16_v!(6, q1.2);
            chk16_v!(7, q1.3);
            chk16_v!(8, q2.0);
            chk16_v!(9, q2.1);
            chk16_v!(10, q2.2);
            chk16_v!(11, q2.3);
            chk16_v!(12, q3.0);
            chk16_v!(13, q3.1);
            chk16_v!(14, q3.2);
            chk16_v!(15, q3.3);

            let u0 = best.to_bits();
            let ord = if (u0 & 0x7FFF_FFFF) > 0x7F80_0000 {
                0u32
            } else {
                let u = if u0 == 0x8000_0000 { 0u32 } else { u0 };
                u ^ ((((u as i32) >> 31) as u32) | 0x8000_0000)
            };
            let win_ord = super::redux_max_u32(ord);
            let win_mask = warp::ballot(ord == win_ord);
            let win_lane = win_mask.trailing_zeros();
            let win = shfl_idx_u32_rt(bidx as u32, win_lane) as i32;
            let win_bits = shfl_idx_u32_rt(u0, win_lane);
            let wu = win as u32;
            if wu >= blk && wu < blk + 16 {
                used |= 1u32 << (wu - blk);
            }
            if lane == k {
                my_slot = win;
                my_topv = f32::from_bits(win_bits);
            }
            k += 1;
        }
        let base = f32::from_bits(shfl_idx_u32_rt(my_topv.to_bits(), 0));
        let my_exp = if lane < 10 {
            (my_topv - base).exp()
        } else {
            0.0f32
        };
        let exp_bits = my_exp.to_bits();
        let mut sum = 0.0f32;
        let mut i = 0u32;
        while i < 10 {
            sum += f32::from_bits(shfl_idx_u32_rt(exp_bits, i));
            i += 1;
        }
        if lane < 10 {
            let slot_p = cx.ap_row::<i32>(P_SLOT, warp, (10 * 4) as u64);
            let rw_p = cx.ap_row::<f32>(P_RW, warp, (10 * 4) as u64);
            st_cg_i32_rt(slot_p.add(lane as usize), my_slot);
            st_cg_f32_rt(rw_p.add(lane as usize), my_exp / sum);
            *sh_slots.add((warp * 10 + lane) as usize) = my_slot;
        }
    }
    thread::sync_threads();

    // Step 2: SMEM histogram + 2-level warp prefix scan + ascending `ms` scatter -> `P_GC`/`P_GS`/`P_NG`.
    let ns = live_rows * 10;
    if tid_u < ns {
        let raw = *sh_slots.add(tid_u as usize);
        let e = ((raw % 512) + 512) % 512;
        atom_shared_add1_u32_rt(sh_cnt.add(e as usize));
    }
    thread::sync_threads();

    let e0 = (tid_u << 1) as usize;
    let e1 = e0 + 1;
    let c0 = *sh_cnt.add(e0);
    let c1 = *sh_cnt.add(e1);
    let g0 = if c0 > 0 { 1i32 } else { 0i32 };
    let g1 = if c1 > 0 { 1i32 } else { 0i32 };
    let s = g0 + g1;
    let mut scan = s;
    let x1 = shfl_up_i32_rt(scan, 1);
    if lane >= 1 {
        scan += x1;
    }
    let x2 = shfl_up_i32_rt(scan, 2);
    if lane >= 2 {
        scan += x2;
    }
    let x4 = shfl_up_i32_rt(scan, 4);
    if lane >= 4 {
        scan += x4;
    }
    let x8 = shfl_up_i32_rt(scan, 8);
    if lane >= 8 {
        scan += x8;
    }
    let x16 = shfl_up_i32_rt(scan, 16);
    if lane >= 16 {
        scan += x16;
    }
    if lane == 31 {
        *sh_wsum.add(warp as usize) = scan;
    }
    thread::sync_threads();

    if warp == 0 {
        let v = if lane < 8 {
            *sh_wsum.add(lane as usize)
        } else {
            0i32
        };
        let mut wscan = v;
        let w1 = shfl_up_i32_rt(wscan, 1);
        if lane >= 1 {
            wscan += w1;
        }
        let w2 = shfl_up_i32_rt(wscan, 2);
        if lane >= 2 {
            wscan += w2;
        }
        let w4 = shfl_up_i32_rt(wscan, 4);
        if lane >= 4 {
            wscan += w4;
        }
        if lane < 8 {
            *sh_woff.add(lane as usize) = wscan - v;
        }
        if lane == 7 {
            st_cg_i32_rt(cx.ap::<i32>(P_NG), wscan);
        }
    }
    thread::sync_threads();

    let excl_base = *sh_woff.add(warp as usize) + (scan - s);
    let grp_cnt = cx.ap::<i32>(P_GC);
    let grp_slot = cx.ap::<i32>(P_GS);

    macro_rules! emit_exp_group {
        ($exp_id:expr, $cnt_v:expr, $grp_idx:expr) => {{
            let c_v: i32 = $cnt_v;
            if c_v > 0 {
                let grp_u = $grp_idx as usize;
                st_cg_i32_rt(grp_cnt.add(grp_u), c_v);
                let mut pos = 0i32;
                let mut first_ms = 0i32;
                let mut i = 0u32;
                while i < ns {
                    let raw = *sh_slots.add(i as usize);
                    let em = ((raw % 512) + 512) % 512;
                    if em as usize == $exp_id {
                        if pos == 0 {
                            first_ms = i as i32;
                        }
                        if pos < 16 {
                            st_cg_i32_rt(grp_slot.add(grp_u * 16 + pos as usize), i as i32);
                        }
                        pos += 1;
                    }
                    i += 1;
                }
                while pos < 16 {
                    st_cg_i32_rt(grp_slot.add(grp_u * 16 + pos as usize), first_ms);
                    pos += 1;
                }
            }
        }};
    }
    emit_exp_group!(e0, c0, excl_base);
    emit_exp_group!(e1, c1, excl_base + g0);
}

/// Opt-Round-2 direct-reduce 1-CTA SMEM Verify router (`0` intermediate tile atomics, `0` `P_OUT`
/// L2 roundtrip): sums the 5 coalesced Split-K BF16 router slices directly from `d_dense_part`
/// (`[s:0..5][tok:0..8][row:0..512]` at `DENSE_TC_ROUTER_OFF`) in registers per warp `0..live_rows`,
/// mirrors logits to `P_OUT`, and emits `P_SLOT`, `P_RW`, `P_GC`, `P_GS` (8-padded), `P_NG`.
#[inline(always)]
pub(crate) unsafe fn run_s7c_verify_router_1cta_from_part5(
    mut args_u: u64,
    mut dt_u: u64,
    mut tid_u: u32,
    mut live_rows: u32,
) {
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") dt_u,
        inout("+r") tid_u,
        inout("+r") live_rows,
        clobber("memory"),
    );
    let cx = Ctx {
        bx: 0,
        tid: tid_u as usize,
        dt: dt_u,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    let sh_slots = cx.sh_f32(0) as *mut i32; // [80] i32 = 320 B
    let sh_cnt = cx.sh_f32(80) as *mut i32; // [512] i32 = 2,048 B
    let sh_wsum = cx.sh_f32(592) as *mut i32; // [8] i32 = 32 B
    let sh_woff = cx.sh_f32(600) as *mut i32; // [8] i32 = 32 B
    let sh_m = cx.sh_f32(608) as *mut u32; // [80 * 3] u32 = 960 B (ms bitmasks 0..80)
    let sh_ng = cx.sh_f32(848) as *mut u32; // [1] u32 = 4 B (total 3,396 B << 4,096 B OFF_WIN)

    const _: () = assert!(
        80 * 4 == 320 && 320 % 16 == 0 && 608 * 4 == 2_432 && 2_432 % 16 == 0
    );
    let sh_base_s = cuda_device::shared::cvta_generic_to_shared_u32(sh_slots as *const u8);
    if tid_u < 128 {
        super::sts_v4_u32_s(sh_base_s + 320 + (tid_u << 4), 0, 0, 0, 0);
    } else if tid_u < 188 {
        super::sts_v4_u32_s(sh_base_s + 2_432 + ((tid_u - 128) << 4), 0, 0, 0, 0);
    }

    let warp = tid_u >> 5;
    let lane = tid_u & 31;
    if warp < live_rows {
        let part_base = *((dt_u as *const u64).add(super::MG_D_DENSE_PART)) as *const f32;
        let blk = lane * 16;
        let base0 = super::fused_st_moe_gateup::DENSE_TC_ROUTER_OFF
            + (warp as usize) * 512
            + blk as usize;
        let p0 = part_base.add(base0);
        let mut q0 = ld_cg_v4_f32_rt(p0);
        let mut q1 = ld_cg_v4_f32_rt(p0.add(4));
        let mut q2 = ld_cg_v4_f32_rt(p0.add(8));
        let mut q3 = ld_cg_v4_f32_rt(p0.add(12));
        let mut s = 1usize;
        while s < 5 {
            let ps = part_base.add(base0 + s * (8 * 512));
            let a0 = ld_cg_v4_f32_rt(ps);
            let a1 = ld_cg_v4_f32_rt(ps.add(4));
            let a2 = ld_cg_v4_f32_rt(ps.add(8));
            let a3 = ld_cg_v4_f32_rt(ps.add(12));
            q0 = (q0.0 + a0.0, q0.1 + a0.1, q0.2 + a0.2, q0.3 + a0.3);
            q1 = (q1.0 + a1.0, q1.1 + a1.1, q1.2 + a1.2, q1.3 + a1.3);
            q2 = (q2.0 + a2.0, q2.1 + a2.1, q2.2 + a2.2, q2.3 + a2.3);
            q3 = (q3.0 + a3.0, q3.1 + a3.1, q3.2 + a3.2, q3.3 + a3.3);
            s += 1;
        }

        // Non-blocking mirror to `P_LOGITS` (`P_OUT`) preserving ABI without L2 readback.
        let row_logits = cx.ap_row::<f32>(P_LOGITS, warp, (512 * 4) as u64);
        let out_p = row_logits.add(blk as usize);
        if ((row_logits as usize) & 15) == 0 {
            super::st_v4_f32(out_p, q0.0, q0.1, q0.2, q0.3);
            super::st_v4_f32(out_p.add(4), q1.0, q1.1, q1.2, q1.3);
            super::st_v4_f32(out_p.add(8), q2.0, q2.1, q2.2, q2.3);
            super::st_v4_f32(out_p.add(12), q3.0, q3.1, q3.2, q3.3);
        } else {
            *out_p.add(0) = q0.0;
            *out_p.add(1) = q0.1;
            *out_p.add(2) = q0.2;
            *out_p.add(3) = q0.3;
            *out_p.add(4) = q1.0;
            *out_p.add(5) = q1.1;
            *out_p.add(6) = q1.2;
            *out_p.add(7) = q1.3;
            *out_p.add(8) = q2.0;
            *out_p.add(9) = q2.1;
            *out_p.add(10) = q2.2;
            *out_p.add(11) = q2.3;
            *out_p.add(12) = q3.0;
            *out_p.add(13) = q3.1;
            *out_p.add(14) = q3.2;
            *out_p.add(15) = q3.3;
        }

        let mut used = 0u32;
        let mut my_slot = 0i32;
        let mut my_topv = 0.0f32;
        let mut k = 0u32;
        while k < 10 {
            let mut best = -1e30f32;
            let mut bidx = -1i32;
            macro_rules! chk16_p5 {
                ($idx:expr, $val:expr) => {{
                    if (used & (1u32 << $idx)) == 0 && (bidx < 0 || $val > best) {
                        best = $val;
                        bidx = (blk + $idx) as i32;
                    }
                }};
            }
            chk16_p5!(0, q0.0);
            chk16_p5!(1, q0.1);
            chk16_p5!(2, q0.2);
            chk16_p5!(3, q0.3);
            chk16_p5!(4, q1.0);
            chk16_p5!(5, q1.1);
            chk16_p5!(6, q1.2);
            chk16_p5!(7, q1.3);
            chk16_p5!(8, q2.0);
            chk16_p5!(9, q2.1);
            chk16_p5!(10, q2.2);
            chk16_p5!(11, q2.3);
            chk16_p5!(12, q3.0);
            chk16_p5!(13, q3.1);
            chk16_p5!(14, q3.2);
            chk16_p5!(15, q3.3);

            let u0 = best.to_bits();
            let ord = if (u0 & 0x7FFF_FFFF) > 0x7F80_0000 {
                0u32
            } else {
                let u = if u0 == 0x8000_0000 { 0u32 } else { u0 };
                u ^ ((((u as i32) >> 31) as u32) | 0x8000_0000)
            };
            let win_ord = super::redux_max_u32(ord);
            let win_mask = warp::ballot(ord == win_ord);
            let win_lane = win_mask.trailing_zeros();
            let win = shfl_idx_u32_rt(bidx as u32, win_lane) as i32;
            let win_bits = shfl_idx_u32_rt(u0, win_lane);
            let wu = win as u32;
            if wu >= blk && wu < blk + 16 {
                used |= 1u32 << (wu - blk);
            }
            if lane == k {
                my_slot = win;
                my_topv = f32::from_bits(win_bits);
            }
            k += 1;
        }
        let base = f32::from_bits(shfl_idx_u32_rt(my_topv.to_bits(), 0));
        let my_exp = if lane < 10 {
            (my_topv - base).exp()
        } else {
            0.0f32
        };
        let exp_bits = my_exp.to_bits();
        let mut sum = 0.0f32;
        let mut i = 0u32;
        while i < 10 {
            sum += f32::from_bits(shfl_idx_u32_rt(exp_bits, i));
            i += 1;
        }
        if lane < 10 {
            let slot_p = cx.ap_row::<i32>(P_SLOT, warp, (10 * 4) as u64);
            let rw_p = cx.ap_row::<f32>(P_RW, warp, (10 * 4) as u64);
            st_cg_i32_rt(slot_p.add(lane as usize), my_slot);
            st_cg_f32_rt(rw_p.add(lane as usize), my_exp / sum);
            *sh_slots.add((warp * 10 + lane) as usize) = my_slot;
        }
    }
    thread::sync_threads();

    // Step 2: SMEM histogram + 2-level warp prefix scan + ascending `ms` scatter (16-padded).
    let ns = live_rows * 10;
    if tid_u < ns {
        let raw = *sh_slots.add(tid_u as usize);
        let e = (raw as u32) & 511;
        atom_shared_add1_u32_rt(sh_cnt.add(e as usize));
    }
    thread::sync_threads();

    let e0 = (tid_u << 1) as usize;
    let e1 = e0 + 1;
    let c0 = *sh_cnt.add(e0);
    let c1 = *sh_cnt.add(e1);
    let g0 = if c0 > 0 { 1i32 } else { 0i32 };
    let g1 = if c1 > 0 { 1i32 } else { 0i32 };
    let s = g0 + g1;
    let mut scan = s;
    let x1 = shfl_up_i32_rt(scan, 1);
    if lane >= 1 {
        scan += x1;
    }
    let x2 = shfl_up_i32_rt(scan, 2);
    if lane >= 2 {
        scan += x2;
    }
    let x4 = shfl_up_i32_rt(scan, 4);
    if lane >= 4 {
        scan += x4;
    }
    let x8 = shfl_up_i32_rt(scan, 8);
    if lane >= 8 {
        scan += x8;
    }
    let x16 = shfl_up_i32_rt(scan, 16);
    if lane >= 16 {
        scan += x16;
    }
    if lane == 31 {
        *sh_wsum.add(warp as usize) = scan;
    }
    thread::sync_threads();

    if warp == 0 {
        let v = if lane < 8 {
            *sh_wsum.add(lane as usize)
        } else {
            0i32
        };
        let mut wscan = v;
        let w1 = shfl_up_i32_rt(wscan, 1);
        if lane >= 1 {
            wscan += w1;
        }
        let w2 = shfl_up_i32_rt(wscan, 2);
        if lane >= 2 {
            wscan += w2;
        }
        let w4 = shfl_up_i32_rt(wscan, 4);
        if lane >= 4 {
            wscan += w4;
        }
        if lane < 8 {
            *sh_woff.add(lane as usize) = wscan - v;
        }
        if lane == 7 {
            st_cg_i32_rt(cx.ap::<i32>(P_NG), wscan);
            *sh_ng = wscan as u32;
        }
    }
    thread::sync_threads();

    let excl_base = *sh_woff.add(warp as usize) + (scan - s);
    let grp_cnt = cx.ap::<i32>(P_GC);
    let grp_slot = cx.ap::<i32>(P_GS);

    // O(1) parallel bitmask grouping (zero O(ns) serial scan per expert, bit-exact ascending `ms`).
    if c0 > 0 {
        let grp0 = excl_base;
        *sh_cnt.add(e0) = grp0;
        st_cg_i32_rt(grp_cnt.add(grp0 as usize), c0);
    }
    if c1 > 0 {
        let grp1 = excl_base + g0;
        *sh_cnt.add(e1) = grp1;
        st_cg_i32_rt(grp_cnt.add(grp1 as usize), c1);
    }
    thread::sync_threads();

    if tid_u < ns {
        let raw = *sh_slots.add(tid_u as usize);
        let e = (raw as u32) & 511;
        let g = *sh_cnt.add(e as usize) as u32;
        atom_shared_or_u32_rt(sh_m.add((g * 3 + (tid_u >> 5)) as usize), 1u32 << (tid_u & 31));
    }
    thread::sync_threads();

    let ng_u = *sh_ng;
    if tid_u < ng_u {
        let m_base = (tid_u * 3) as usize;
        let mut m0 = *sh_m.add(m_base);
        let mut m1 = *sh_m.add(m_base + 1);
        let mut m2 = *sh_m.add(m_base + 2);
        let dst = grp_slot.add((tid_u as usize) * 16);
        let mut pos = 0usize;
        let mut first_ms = 0i32;
        while m0 != 0 {
            let bit = m0.trailing_zeros() as i32;
            m0 &= m0 - 1;
            if pos == 0 {
                first_ms = bit;
            }
            if pos < 16 {
                st_cg_i32_rt(dst.add(pos), bit);
            }
            pos += 1;
        }
        while m1 != 0 {
            let bit = 32 + m1.trailing_zeros() as i32;
            m1 &= m1 - 1;
            if pos == 0 {
                first_ms = bit;
            }
            if pos < 16 {
                st_cg_i32_rt(dst.add(pos), bit);
            }
            pos += 1;
        }
        while m2 != 0 {
            let bit = 64 + m2.trailing_zeros() as i32;
            m2 &= m2 - 1;
            if pos == 0 {
                first_ms = bit;
            }
            if pos < 16 {
                st_cg_i32_rt(dst.add(pos), bit);
            }
            pos += 1;
        }
        if ((dst as usize) & 15) == 0 && pos <= 8 {
            while pos < 8 {
                st_cg_i32_rt(dst.add(pos), first_ms);
                pos += 1;
            }
            st_cg_v4_i32_rt(dst.add(8), first_ms, first_ms, first_ms, first_ms);
            st_cg_v4_i32_rt(dst.add(12), first_ms, first_ms, first_ms, first_ms);
        } else {
            while pos < 16 {
                st_cg_i32_rt(dst.add(pos), first_ms);
                pos += 1;
            }
        }
    }
}

/// Barrier-free fallback phase helpers for `fused_st_moe_gateup::run_s7c_verify_moe_unified`
/// (guarantees synthetic/non-MXFP8 shapes never bill `VERIFY_BANK` internal boundaries).
#[inline(always)]
pub(crate) unsafe fn run_pre_s7c_fb_phase1(cx: &Ctx, l: u32) {
    let args_u = cx.args;
    let wt_u = cx.wt;
    let dt_u = cx.dt;
    let bx_u = cx.bx as u32;
    let tid_u = cx.tid as u32;
    pre_phase_topk10(args_u, wt_u, dt_u, bx_u, tid_u, l);
    thread::sync_threads();
    let mode_flags = *((args_u + P_MODE_FLAGS as u64 * 8) as *const u64);
    let gu_flags = *((args_u + super::fused_st_moe_gateup::P_GU_FLAGS as u64 * 8) as *const u64);
    let rows_u = *((args_u + P_ROWS as u64 * 8) as *const u64) as u32;
    let skip_reduce_sh = (mode_flags & (1 << 2)) != 0 || (gu_flags & 1) != 0 || rows_u > 16;
    if !skip_reduce_sh {
        pre_phase_reduce_sh(args_u, wt_u, dt_u, bx_u, tid_u, l);
    }
}

#[inline(always)]
pub(crate) unsafe fn run_pre_s7c_fb_phase2(cx: &Ctx) {
    pre_phase_expert_index(cx.args, cx.bx as u32, cx.tid as u32);
}

#[inline(always)]
pub(crate) unsafe fn run_pre_s7c_fb_phase3(cx: &Ctx) {
    pre_phase_group_index(cx.args, cx.bx as u32, cx.tid as u32);
}

/// w-row prefill twin of `run`. Two internal boundaries, masked tail, operands
/// read from the `P_MOE_ROUTER` window instead of `S_MOE_ROUTER`'s.
///
/// Unlike `fused_st_quant_shared::run`, this body has NO barrier-walk no-op
/// door, and must not get one: it is barrier-BEARING, so an early return
/// strands the two `stage_sync` arrivals the launch priced, which is the hang
/// this wave's law calls fatal. `fused_prefill_barrier` (PF01) walks the
/// odometer body-free precisely so a walk never instantiates this code.
#[inline(always)]
pub(crate) unsafe fn run_pre(cx: &Ctx, l: u32, k_base: u64, n_bound_total: u32, bank: usize) {
    run_pre_impl::<true>(cx, l, k_base, n_bound_total, bank);
}

/// Narrow (`W <= 16`) prefill/verify/batch-decode twin: statically DCEs wide-`W` paths.
#[inline(always)]
pub unsafe fn run_pre_narrow(cx: &Ctx, l: u32, k_base: u64, n_bound_total: u32, bank: usize) {
    run_pre_impl::<false>(cx, l, k_base, n_bound_total, bank);
}

// =============================================================================
// fused.rs — single-launch decode step.
//
// ONE kernel launch runs the whole decode chain (533 launches today) as a
// device-ordered stage program. Dependent stages are separated by the monotone
// software grid barrier in main.rs (`stage_sync`), which requires EVERY CTA to
// be resident: the launch shape below is a hard limit, not a preference.
//
//   grid  = 376 CTAs  (2 per SM on 188 SMs -> all resident)
//   block = (32, 8, 1) = 256 threads (the shape most stage kernels already use)
//   regs <= 128/thread (65536 / (2 CTAs * 256)); smem <= 114 KB/CTA
//   static shared arena: SH_F32 = ARENA_TABLE_WORDS = 3,584 f32 words =
//   14,336 B/CTA (S05 re-partition; the 48 KB figure was the pre-merge literal)
//
//   SAT3 C01 -- the shape A/B and the arena trade:
//     * ARENA (LANDED): the default `SH_F32` is the partition table's own
//       high-water, `ARENA_TABLE_WORDS` = 3,584 words, and `--cfg
//       fused_arena_shrink` drops it to `ARENA_WIRED_MAX` = 3,360 (the wired
//       census plus B08's FLAG-1 slack) at the SAME 376 x 256 x 2/SM shape.
//       L1 (376 <= 188x2), L2 (65536/(2x256) = 128), L4 (16/(max(1, GRID=2)+1)
//       = 16/3 = 5 CTAs/SM, so L4 binds nothing at this shape) and L5 (FUSED_INC
//       = 376/8 = 47, integral; done0 == launches x n_bound x 47) are untouched
//       by either; only L3 moves -- 98,304 B/SM committed pre-merge, 28,672 at
//       the re-partitioned default and 26,880 under the cfg -- and the asserts
//       beside the const gate it.
//     * SHAPE 376 x 128 x 2/SM (256 regs/thread, FOLD 8 / INC 47 unchanged)
//       is REFUTED, not wired. Its L1-L5 arithmetic holds (C01's report), but
//       the stage bodies cannot cover their rows at 128 lanes: 38 of the 55
//       ports declare `const BLOCK: usize = 256` and run EVERY lane --
//       `fused_st_attn_part.rs` says it outright: "The original's 256-thread
//       block maps 1:1 onto the fused launch; every thread::sync_threads()
//       stays a full-256 barrier." -- and 7 ports hard-assert their BLOCK
//       against `FUSED_THREADS` at compile time, in two spellings:
//       `assert!(2 * BLOCK == super::fused::FUSED_THREADS)` (hc_up, hc_down)
//       and `assert!(BLOCK == super::fused::FUSED_THREADS)` (hc_norm with
//       BLOCK 256, dq_ctx_kv_append, dq_embed_batch, dq_extract_stream0,
//       dq_vec_add). At 128 lanes those asserts fail the build; relaxing them
//       without re-tiling halves stage row coverage and moves V7. Not
//       re-proposable until the 256-lane bodies are re-tiled (wave D).
//
// Barrier counter: ONE monotone `done[0]`, exactly like `stage_bench`. A
// boundary inside launch L (epoch read at kernel entry) is number k (1-BASED
// inside the launch: the lead's running `k`, incremented before it is used) and
// completes when done[0] reaches
//     (L * n_bound + k) * FUSED_INC     n_bound = boundaries per launch
// where FUSED_INC = FUSED_CTAS/8 = 47 because stage_sync folds group arrivals
// 8:1 (`const FOLD: usize = 8;` in main.rs's barrier block, beside `stage_sync`
// itself — cited by name because that file is edited concurrently and its line
// numbers drift; 4:1 would serialize 188 adds per boundary at ~1.3 us each).
// Anything quoting 94 is stale prose. Counters are never reset (that is
// what makes replay work), so `n_bound` must be EXACTLY the number of boundaries
// the body executes: one off and the second replay targets a count the counter
// can never reach, and the barrier spins forever.
//
// STAGE CONTRACT — every ported kernel becomes `pub(crate) unsafe fn run(cx,
// ...)` in its own file `kernels/fused_st_<name>.rs`:
//   * `#[kernel]` fns are PTX `.entry` and cannot be called from another
//     kernel. Extract the body into a plain device fn and make the existing
//     entry a thin wrapper over it, so the old launch path and its oracles
//     keep working unchanged.
//   * coordinates are parameters, never implicit: `cx.bx` is the fused CTA id,
//     `cx.tid` the lane in 0..256. The original grid is replayed as VIRTUAL
//     CTAs: a stage launched at (gx, gy) runs
//         let nv = gx*gy; let mut vb = cx.bx;
//         while vb < nv { let ox = vb % gx; let oy = vb / gx; ...; vb += 376; }
//     with (ox, oy) exactly where blockIdx.x/.y were.
//   * B = 256: all threads run the body. B = 128: threads 0..128 run and the
//     body uses `cx.sync_n(128)`, never `sync_threads()`. B = 32: 0..32.
//     B > 256 (1024-thread norm/combine kernels): the reduction must be
//     re-expressed over 256 threads preserving the SAME tree order, or the
//     stage is not bitwise and cannot ship.
//   * operands come from the host-built args blob: `cx.ap::<f32>(A_X)` loads
//     the pointer stored at u64 slot A_X. Stage SID owns the disjoint window
//     `[SID*ARG_STRIDE, SID*ARG_STRIDE + ARG_STRIDE)` = `[SID*64, SID*64+64)`,
//     so no two stages can collide. The blob is sized for BOTH programs and
//     allocated once (CONTRACT.md "Stage ids and the blob"):
//         D_MAX * ARG_STRIDE = 96 * 64 = 6144 u64 = 48 KB
//     base ids `S_EMBED=0 .. S_QUANT_SHARED=36` (slots 0..2368), drafter ids
//     `D_BASE=64 .. D_BASE+31` (slots 4096..6144), ids 37..63 unallocated
//     padding. Do not confuse this 48 KB HOST blob with the DEVICE arena below:
//     two unrelated allocations that happened to be the same size until S05
//     re-partitioned the arena — the blob is 48 KB, the arena is 14,336 B.
//   * shared: `cx.sh_f32(0)` addresses a `SH_F32`-word arena private to the CTA
//     — ARENA_TABLE_WORDS = 3,584 words = 14,336 B at the re-partitioned default
//     (it was a 12,288-word 48 KB block; the census in the table below says the
//     widest declared window is `combine`'s 3,584, so the rest was committed and
//     never addressed). With one stage per barrier interval every stage may use
//     offset 0. An interval that
//     carries more than one stage (the router's barrier-free tails) MUST
//     partition it, window by window, and the partition goes in
//     `record/fuse/ARENA-PARTITION.md` — and the arithmetic of that map is
//     ASSERTED here as `ARENA_W_*` + `ARENA_TABLE_WORDS`, so an edit that
//     widens a window grows the arena by itself and an edit that escapes the
//     cap is a BUILD ERROR. A stage that needs more than the table's high-water
//     must move the excess to global scratch.
//   * barriers: `stage_sync`'s block rendezvous is `bar.sync 2`, so named
//     barrier 2 is the LEAD's (`GRID_BARRIER_ID`) and no stage body may take
//     it — `Ctx::sync_n_id` has no arm for it. The handover space a stage may
//     claim is {1}: `MAX_STAGE_BARRIER_ID` IS 1, `LegalBarrierId` has impls for
//     `BarId<0>` (`sync_n`'s partial-count space) and `BarId<1>` (shdown's
//     `BAR_ID`, the tree's only `sync_n_id` caller) and for NOTHING else, so a
//     request outside {0,1} is a build error at the request site, not a hang.
//     The `bar.sync 3..=7` arms inside `sync_n_id` are therefore unreachable
//     dead code, kept only so a widened ceiling is a two-line change (impl +
//     const). The ceiling is residency arithmetic, not naming, and it is the
//     INEQUALITY over the highest id the BINARY emits — `cmax_u32(stage, lead)`
//     = 2 -> 16/(2+1) = 5 CTAs/SM >= the 2 this grid needs — so at today's ids
//     L4 binds nothing; the older prose here ("{1, 3..=7}", "anything above 7
//     reserves more than a 2-CTA/SM kernel can pay") was the accident of the
//     retired ceiling of 7 and never described an exercised request. Inside one
//     interval either all partial barriers share ONE (id, count), or each
//     sub-body takes its own id with a full-CTA convergence between sub-bodies.
//   * the body must be bit-identical to the original kernel: the port moves
//     code and substitutes coordinates; it never re-associates a reduction.
//
// =============================================================================
// THE PROGRAM — one launch = one decode token (record/fuse/PROGRAM-ORDER.md
// §2/§4, wired reference `attn_stages`, `moe_stages_cert` and `mega_head_tail`
// in crates/engine/src/native_engine.rs — cited by name, their line ranges
// drift under the concurrent slices editing that file). Boundary numbers
// are 1-based inside the launch; `+n` below means "n after K0", where
//     K0(l) = 1 + BPL*l + PLE_STAGES*[l >= 2]      # done before layer l starts
//
//   1                    S_EMBED
//   l = 0..n_layers-1,  BPL = 20 boundaries per layer:
//     (+1..+5, l == 1 only)  PLE: S_PLE_GATHER, _KEY, _VALUE, _GATE, _CONV
//     +1  S_HC_NORM     (tap l)        hc_mix attn norm
//     +2  S_HC_DOWN     (tap l)        ksplit+silu, ks = A_KS = 20
//     +3  S_HC_UP       (tap l)        up + collapse + inject
//     +4  S_QSA_Q   | S_QKV(=gdn_multi)
//     +5  S_QSA_KV  | S_GDN_CONV
//     +6  S_QSA_PREP| S_GDN_HIST          branch = (l+1)%4 == 0 -> QSA
//     +7  S_ATTN_PART| S_GDN_L2
//     +8  S_ATTN_MERGE| S_GDN_STEP
//     +9  S_OUT_PROJ
//     +10 S_COMBINE_MEGA (tap l)         post-attention mix
//     +11 S_HC_NORM (tap 48+l)  \  the FFN hc_mix triple — PROGRAM-ORDER §2
//     +12 S_HC_DOWN (tap 48+l)  |  row 11 counts only the norm; the wired
//     +13 S_HC_UP   (tap 48+l)  /  wired `hc_mix` call is three launches
//     +14 S_MOE_GATEUP                   router_sh_gateup, own interval
//     +15 S_MOE_ROUTER internal 1  [A1] router_topk10 -> [B]   \  NOT `b!()`
//     +16 S_MOE_ROUTER internal 2  [B] moe_expert_index -> [C] /  sites: the
//     +17 (lead) the two BARRIER-FREE tails of this interval, in S07's issue
//                order — S_MOE_SHDOWN (26) FIRST then S_QUANT_SHARED (36)
//                LAST — then the ONE close `b!()` -> GU
//     +18 S_MOE_GU     (l)
//     +19 S_MOE_DOWN   (l)
//     +20 S_COMBINE_MEGA (tap 48+l)      post-MoE mix
//   tail, 7 boundaries (PROGRAM-ORDER §4, head-taps.md §5; tap index 96):
//     967 S_HC_NORM(HEAD_TAP)  968 S_HC_DOWN(HEAD_TAP)  969 S_SILU_SCALE
//     970 S_HC_UP(HEAD_TAP)    971 S_COLLAPSE           972 S_SAMPLE
//     973 S_LM_REDUCE          last = true -> epoch advances
//
// THE BPL NOTE, settled here because both halves of it are cited at this map:
// +15/+16 are the ONLY two boundaries of a layer that the lead does not `b!()`
// — it bills them with `k += ROUTER_INTERNAL` (2) after
// `fused_st_moe_router::run`, and the router itself arrives on them through
// `cx.sync_n(32)` (`fused_st_moe_router.rs:545`, `:561`, i.e. `bar.sync 0, 32`:
// real grid boundaries at the PARTIAL count, not private named-barrier
// handovers, and not id 2 either way). Hence the two host numbers are one law
// counted two ways: `BPL_DECODE = 20` (this file, every executed boundary) and
// `fused_args_moe::FUSED_BPL = 18` (the lead-side `b!()` walk alone), and
// `crates/engine/src/fused_args_ffn.rs:367` DERIVES the difference instead of
// typing it — `ROUTER_INTERNAL_BPL = FUSED_BPL - fused_args_moe::FUSED_BPL =
// 20 - 18 = 2` — so neither file may restate the 2 and the pair moves in ONE
// commit. Nothing here changes `FUSED_BPL`: it is an interval-map fact, and the
// launch arity the boot gate compares is the 20/973 pair below.
//
// n_bound = 1 + 20*48 + 5 + 7 = 973 (`n_bound_decode`). The router's two
// internal barriers land at k_base+1 / k_base+2, where the lead passes its
// running counter as k_base = K0(l) + 14 (14 boundaries precede the router's
// first body: 3 attn hc + branch 5 + out_proj + mix + 3 ffn hc + gateup) --
// 15 for layer 0, so its boundaries are the absolute 16, 17, then the lead's
// close 18, GU 19, DOWN 20, mix 21.
//
// MECHANICAL `b!()` WALK, SERVED PROFILE ONLY (n_layers = 48, K8V4 + NVFP4 +
// graphed). `fused_decode`'s body carries 36 textual `b!();` sites: 1 above the
// layer loop (S_EMBED), 28 inside it, 7 in the head tail. Only 18 of the 28
// execute on any given layer — the 5-site PLE block fires on l == 1 alone, and
// the two branch arms are 5 sites each of which exactly ONE runs per layer
// ((l+1)%4 == 0 -> QSA, else GDN):
//     3 attn hc (norm,down,up) + 5 branch + out_proj + combine_mega
//   + 3 ffn hc + gateup + the router-close + GU + DOWN + mix            = 18
//   lead side   = 1 + 48*18 + 5 (PLE, once) + 7 (tail)                  = 877
//   router port = ROUTER_INTERNAL (2) * 48, added to `k` by the lead
//                 after each `fused_st_moe_router::run`, never by a `b!()` = 96
//   executed    = 877 + 96                                              = 973
// which is the same 973 `n_bound_decode(48)` computes from the closed form. The
// walk is re-derived as consts below the body (`LEAD_B_TOTAL`,
// `ROUTER_B_TOTAL`) and const-asserted against `n_bound_decode(48)`, so adding
// or dropping a `b!()` without moving the formula stops compiling instead of
// hanging the second replay.
//
// THE TWO WIRED TAILS add NO boundary. `moe_stages_cert` runs
// `f_router_topk` + `f_quant_shared` in one node and the shared-expert down
// `gemv_nv_row4` in the next, both before `moe_gu_launch`; the fused program
// pays for exactly one interval there (the router's, +17), so
// `fused_st_moe_shdown::run` and `fused_st_quant_shared::run` are called as
// its barrier-free tails — in S07's issue order (shdown FIRST, quant_shared
// LAST; the body is the authority, `ISSUED FIRST`/`ISSUED LAST` are marked on
// the two calls there), and neither gets a `b!()` — and the ONLY pair of
// numbers this program has ever been wired with is `BPL_DECODE = 20` and
// `n_bound_decode(48) = 973` — the frozen CONTRACT.md value that slices 4/6/7
// bake into `A_NBOUND`. Older prose here floated a counterfactual count for the
// case where each tail got its own interval; that sentence is deleted, because
// advertising a second number rhetorically is how stale copies of it reappear
// in a slice — a lane that believes it needs a different count reports the need
// to the lead, it does not renegotiate the contract.
// Every dependency is still a real grid
// boundary: quant_shared reads `d_cur` (published by +13) and writes
// `d_a4`/`d_asc` for GU (+18); shdown reads `d_sh_m` (published by +14
// gateup) and writes `d_sh_out` for DOWN (+19); the +17 close publishes both.
// The merge is legal only under the barrier/arena rule above, so this interval
// is [A1](id 0,32) | [B],[C](id 0,256) | a FULL-CTA convergence
// (`thread::sync_threads()`, the lead's line between the two tails) | shdown
// (its own `bar.sync 1, 128` handover, `BAR_ID`) | quant_shared (no barrier,
// no arena) | the +17 close — S07's issue order, which the body prints. The
// convergence is what makes the order safe: nothing after it can observe a lane
// still touching the arena, and quant_shared claims NO arena word and NO
// barrier at all, so moving it after shdown cannot collide with shdown's
// [2080,2100) window or with its id-1 rendezvous. It is NOT
// the last full-CTA sit-down before the close — `fused_st_moe_shdown::run`
// opens with an unconditional `thread::sync_threads()` of its own (its comment
// says the two are back-to-back and idempotent) and only THEN lets threads
// 128..255 return. CONTRACT.md's second shape needs BOTH halves — the
// convergence (this file) AND each sub-body its OWN id. The second half has
// LANDED for this interval: `fused_st_moe_shdown::bar()` now takes
// `cx.sync_n_id::<BAR_ID = 1>(128)` — the ONLY `sync_n_id` call in the tree, as
// main.rs's "(barrier id, count) inventory" records. What that inventory still
// lists as OPEN is the id-0 side of the interval: the router's [A1] (0,32), its
// [B]/[C] (0,256), this file's convergence (0,256) and shdown's own entry
// convergence (0,256) are four id-0 arrivals at two counts, kept apart only by
// the router's internal boundary and by those two convergences — wave-2 slice
// 19's item, not this file's, and slice 11 still owns the attn-side tail
// classes. Never id 2 either way: `bar.sync 2` is `stage_sync`'s rendezvous.
// Arena as ported: router 0..2048, shdown 2080..2100, quant_shared none.
//
// Host args the router REQUIRES (§3), and they are now bound: A_DONE/A_GRP/
// A_EPOCH = the three counter pointers and A_NBOUND = 973, the SAME value as
// the `n_bound` kernel argument, or its internal targets desynchronise every
// later boundary. `fused_args_moe::fill_fused_args_moe` sets all four and
// `fused_args.rs` overlays only SID 16's counter words.
// A_KSTAGE (blob slot 1028, id 16's window offset 4) and A_BPL (slot 1029,
// offset 5) are baked but unread: the program
// is NOT uniform (layer 1 carries the PLE block), so the baked
// `A_KSTAGE + l*A_BPL` form drifts by 5 from layer 2 on and the lead's running
// counter, passed as `k_base`, is authoritative. (Blob slots, not barrier ids —
// those two are INERT in `fused_st_moe_router.rs`, which names them only in its
// `const _: [usize; 7]` array; and named barrier 2 is the lead's, see
// `GRID_BARRIER_ID`.)
//
// NOT IN THIS PROGRAM (deliberate; each is a gap, not a choice):
//   * S_HEAD (19) — `lm_head_logits_fp8` is not on the serving path (§4); the
//     tail samples from the per-CTA maxima written by S_SAMPLE.
//   * S_COMBINE (4) — the eager combine+norm fusion (4x1024); mega uses the
//     plain 40x256 mix, so the program uses S_COMBINE_MEGA (32) everywhere
//     (both combine slots call `fused_st_combine_mega::run`, :1437 and :1546).
//   * S_HEAD_COLLAPSE (30) — and its siblings 27/28/29 — are PROGRAM IDS ONLY:
//     the head tail runs the `S_HC_*` bodies plus `fused_st_collapse` (S_COLLAPSE
//     = 34) at :1561, so id 30 has no stage call by construction and the host
//     HARD-CLEARS its window 1920..1984 (crates/engine/src/fused_args_head.rs:30
//     "MUST STAY EMPTY", cleared in the :830 loop, pinned by :1037).
//   * D_TAP_HC_MEAN (82) — superseded by the batch twin D_TAP_HC_MEAN_BATCH (83),
//     whose `run` at fused_draft.rs:506 is the draft round's only tap-mean call
//     site; fused_draft.rs:387 already labels 82 "not schedulable (count varies)".
//   All four stay ALLOCATED (slot windows must not move — CONTRACT.md) and carry
//   ZERO boundaries: `n_bound_decode` counts `b!()` sites (:1596), not ids, so a
//   retired id costs the blob nothing but its window, and RE-wiring one is what
//   moves a frozen number (W9-C3HOLE: 4/19/30/82 are supersessions, not the
//   composed program missing work).
//   * S_MOE_SHDOWN (26) and `f_quant_shared` (S_QUANT_SHARED = 36) are NO
//     LONGER in this list: the two launches PLAN §0 called "wired base launches
//     unported" are both wired, as the router interval's barrier-free tails
//     (+17, see above), so the eager `f_router_topk` / `f_quant_shared` /
//     shared-expert `gemv_nv_row4` trio is now fully in the program. What is
//     LEFT is cross-file bookkeeping, not a gap here. The router port's inline
//     `[A2]` quantise arm no longer exists: wave 1 deleted it
//     (`cert/moe_router.md` §6.1), and `fused_st_quant_shared.rs` — id 36 — IS
//     the port of that body, so the quant runs exactly once per token and id 36
//     is the only writer of `d_a4`/`d_asc` that GU (+18) reads. Nothing in this
//     program runs a dead second copy. That open item is CLOSED: id 36's window
//     [2304,2368) now HAS its single declared producer —
//     `fused_args_moe::fill_fused_args_moe` writes `d_cur`/`d_a4`/`d_asc` plus
//     the selection/K literals into 2304..2308, and `fused_args.rs`'s
//     `WINDOW_OWNERS` lists id 36 under that producer, so `quant_buffers_agree`
//     can hold router 1046/1047, GU 1092/1093 and stage 36's own words to the
//     same two addresses.
//   * DSpine `capture_tap` nodes (§6) — no stage id, so a fused step writes no
//     taps.
// =============================================================================
use super::*;
pub(crate) use super::{ld_relaxed_gpu_u64, sub_bar_sync};

// ---- SHAPE: ONE derived chain (S04) -----------------------------------------
// sm_120a = RTX PRO 6000 Blackwell (GB202) budgets used as the authority here,
// with their source stated:
//   * 188 SMs        -- cuDeviceGetAttribute(MULTIPROCESSOR_COUNT) on this part,
//                       mirrored at `crates/kernels/src/lib.rs` `SM_COUNT` and in
//                       main.rs's `STAGE_GROUPS`.
//   * 65536 GPRs/SM  -- CUDA C Programming Guide, "Device Configuration"/
//                       "Technical Specifications per Compute Capability" for
//                       compute capability 12.0 (= sm_120a): 64K 32-bit registers
//                       per SM, 255 GPRs per thread max.
//   * 102400 B/SM    -- same table, CC 12.0: 100 KB shared memory per SM
//                       (131072 B only if the driver reports it).
// Everything else is arithmetic on those three plus the COMPILED residency
// (`#[launch_bounds(256, 2)]` on fused_decode / fused_barrier / fused_draft):
//   threads/CTA   = FUSED_TX x FUSED_TY                 = 32 x 8  = 256
//   GPR cap/thread= 65536 / (2 CTAs/SM x 256 threads)   = 128
//   resident CTAs = 188 SMs x 2 CTAs/SM                 = 376
//   bumps/bound.  = 376 / FOLD(8)                       = 47
// VERDICT (S04): the claimed 188 CTAs x 512 threads @ 1 CTA/SM with FOLD=4 is
// REFUTED by these same four numbers:
//   (i)  the device reports `regs=128 CTAs/SM=2 smem=49152B`; inverting the
//        register file at that pair gives threads/CTA = 65536/(2x128) = 256, so
//        the shipped CTA is 256 threads -- the 512-thread claim contradicts the
//        occupancy that is actually measured, it is not an alternative cfg;
//   (ii) a 512-thread CTA at the same 128-GPR cap spends 512x128 = 65536 = the
//        WHOLE file, so it is a 1-CTA/SM shape; L4's inequality then ALLOWS that
//        shape any highest emitted id up to `16/1 - 1 = 15` (`S04_L4_CAND_ID_REQUIRED`,
//        the CEILING, not a demand -- the old "== 1" spelling here was the
//        equality fallacy S05 removed), and 15 is exactly what wave 2 used: the
//        measured hang (188 of 752 CTAs arrived, done[0] froze at 23);
//   (iii)keeping the promised 2 CTAs/SM with a 512-thread CTA drops the cap to
//        65536/(2x512) = 64 GPRs/thread < LEDGER_ENTRY_PEAK = 122 (sass_inflight
//        on cubin b8723adbf474), so the kernel cannot hold its own live set;
//   (iv) L3 AGREED with L2 at the pre-merge arena (2 x 49152 = 98304 <= 102400,
//        3 x 49152 = 147456 > 102400). S05's re-partition removes L3 from that
//        argument rather than weakening it: at ARENA_TABLE_WORDS = 3,584 the
//        third CTA's arena DOES fit (3 x 14336 = 43008 <= 102400, i.e.
//        `S04_L3_THREE_CTA_BYTES` no longer exceeds SMEM), and residency at 2 is
//        L2's alone -- 3 x 256 x 128 = 98304 GPR > the 65536 the SM owns. The
//        refutation therefore stands on the register file, which is the stronger
//        of the two laws, and the `S04_L3_CAP_2CTAS` print in main.rs (NOT this
//        file's) reads FAIL at the re-partitioned default for the same reason it
//        already reads FAIL under `fused_arena_shrink`, as its own comment says.
//        An 188-CTA grid still leaves 188 of 376 resident slots idle at zero
//        barrier benefit;
//   (v)  FOLD=4 is INVISIBLE in the counter law -- 188/4 == 376/8 == 47 -- so L5
//        alone cannot discriminate the cfgs; the fold is priced by the atomic
//        chain (~1.34 us per 188 adds measured at 4:1 vs 47 adds at 8:1).
/// SMs on this part (cuDeviceGetAttribute MULTIPROCESSOR_COUNT, sm_120a).
pub const FUSED_SMS: usize = 188;
/// 32-bit registers per SM on CC 12.0 (CUDA guide device-configuration table).
pub const FUSED_REGS_PER_SM: usize = 65536;
/// Shared memory per SM on CC 12.0: 100 KB (131072 only if the driver says so).
pub const FUSED_SMEM_PER_SM: usize = 102400;
/// Resident CTAs per SM: the `#[launch_bounds(256, 2)]` promise == the CTAs/SM
/// the device reports. NOT a knob -- L1/L2/L3/L4 all read their bound off it.
pub const FUSED_CTAS_PER_SM: usize = 2;
pub const FUSED_TX: u32 = 32;
pub const FUSED_TY: u32 = 8;
pub const FUSED_THREADS: usize = (FUSED_TX * FUSED_TY) as usize;
/// L2: the per-thread register cap is arithmetic, not a knob:
/// 65536 / (2 x 256) = 128 -- the gate's REGS_MAX and all 13 C12 grants.
pub const FUSED_REG_CAP: usize = FUSED_REGS_PER_SM / (FUSED_CTAS_PER_SM * FUSED_THREADS);
/// Resident CTA count; the barrier deadlocks if the launch grid differs.
/// DERIVED: SMs x CTAs/SM = 188 x 2 = 376. No literal may restate it.
pub const FUSED_CTAS: usize = FUSED_SMS * FUSED_CTAS_PER_SM;
/// The ONE fold source (main.rs's `stage_sync` imports this; so does the engine
/// host mirror `crate::fused_profile::FOLD`).
pub const FOLD: usize = 8;
/// Stage-counter advance per boundary: FUSED_CTAS folded FOLD:1
/// -> 376 / 8 = 47 `done[0]` bumps per boundary.
pub const FUSED_INC: u64 = (FUSED_CTAS / FOLD) as u64;
/// L2 as a SHAPE discriminator: twice the block at this residency needs twice
/// the register file, which does not exist -- the arithmetic that kills (i)-(iii).
const _: () = assert!(
    FUSED_CTAS_PER_SM * (2 * FUSED_THREADS) * FUSED_REG_CAP > FUSED_REGS_PER_SM,
    "L2: a 2x-wider CTA cannot share this residency; 188x512 is a 1-CTA/SM shape");
/// L2's mirror law: the cap must pay for the measured entry-global live peak.
const _: () = assert!(LEDGER_ENTRY_PEAK < FUSED_REG_CAP,
    "L2: entry peak does not fit the per-thread cap at this shape");
/// L3's other half: the per-CTA arena at this residency must fit the SM.
const _: () = assert!(SH_F32 * 4 * FUSED_CTAS_PER_SM <= FUSED_SMEM_PER_SM,
    "L3: arena x CTAs/SM must fit SMEM_PER_SM (2 x 14336 B of 102400 B at the re-partitioned default)");
/// S04-03 MIRROR 1: the two numbers TYPED inside every `#[launch_bounds(256, 2)]`
/// in this file (`fused_decode` and the three entries after it; also
/// `fused_draft.rs:614`, which S04 does not own). Attributes take literals only
/// -- `launch_bounds(FUSED_THREADS, FUSED_CTAS_PER_SM)` does not parse -- so this
/// const is the one place the typed pair is restated, and the assert is the build
/// error that fires when a cfg moves the chain and forgets the attributes. The
/// census in `main.rs` (tag `S04_LAUNCH_BOUNDS_CENSUS`) reads the FILE and closes
/// the other direction: attributes edited while this pair stays (256, 2).
pub const FUSED_LAUNCH_BOUNDS_ATTR: (usize, usize) = (256, 2);
const _: () = assert!(
    FUSED_LAUNCH_BOUNDS_ATTR.0 == FUSED_THREADS
        && FUSED_LAUNCH_BOUNDS_ATTR.1 == FUSED_CTAS_PER_SM,
    "S04_LAUNCH_BOUNDS_TIE: the typed launch_bounds pair is stale vs the shape chain; attributes, this const and the chain change in ONE commit (S04: every mirror in one change)");
/// L1 as DATA the host gate can print, not just as a build error: the largest
/// co-resident grid on this part = 188 x 2 = 376. The shipped grid EQUALS it, so
/// the folded grid barrier is legal by exactly zero slack.
pub const L1_MAX_RESIDENT_CTAS: usize = FUSED_SMS * FUSED_CTAS_PER_SM;
/// L4 as DATA, in its INEQUALITY form: an SM owns 16 named barriers, ptxas
/// reserves `highest_id + 1` for every CTA, so CTAs/SM <= 16/(highest+1). At the
/// shipped ids {0,1} + grid id 2 this is 16/3 = 5, i.e. residency is NOT capped
/// by the barrier budget -- the cap that binds is L2/L3 at 2.
pub const L4_CTAS_PER_SM_MAX: usize =
    (16 / (cmax_u32(MAX_STAGE_BARRIER_ID, GRID_BARRIER_ID) + 1)) as usize;
/// N09 (PLAN-9 11.1) — THE HOST-MAPPED ODOMETER CARRIER.
///
/// The engagement proof used to be a `memcpy_dtoh` of `epoch[0]` and `done0[0]`
/// inside the decode step, gated on `AKS_FUSED_ENGAGE` (the gate survives, now around the
/// stderr stamp alone, at `native_engine.rs:15151-15158`). That variable is absent from the
/// shipped launch environment, so a shipped boot could not prove engagement at all, and
/// arming it priced two host round-trips into EVERY token — the same sync that
/// voided the 57.3 tok/s figure. These words are the replacement: the
/// megakernel writes its own odometer into page-locked host memory and the host
/// reads it with `read_volatile` — no CUDA call, no wait, once per REQUEST
/// instead of per token — so ONE boot is both a proof leg and a rate leg.
///
/// Channel: launch slot 3 (`Ctx::aux`), dead on the device until now. No reader
/// of `Ctx::aux` exists anywhere in `rustgpu/src/kernels/`, and every launcher
/// passes 0 (`launch_compose`'s caller `native_engine.rs:15011`, the oracles in
/// `main.rs`). An address in `aux` therefore adds no launch parameter, no
/// boundary (L5), no named barrier (L4), no shared byte (L3) and no register
/// pressure worth naming.
///
/// Layout, u64 words at `aux`. `ODO_DONE0` is written LAST and is the commit
/// word: the publish does the four payload words, `membar.sys`, then `done0`,
/// so a host that reads `done0` first and can tie it to the rest holds a whole
/// snapshot. The tie is the L5 law itself (exact division) plus `ODO_SELF`,
/// which must equal the address the host handed in. A carrier nothing wrote
/// fails both, so a stale or untouched page reads as UNPROVEN and never as a
/// number — the C4 silent-stale-bytes trap is refused by construction.
pub const ODO_N_BOUND: usize = 0;
pub const ODO_INC: usize = 1;
pub const ODO_SELF: usize = 2;
pub const ODO_LAUNCHES: usize = 3;
pub const ODO_DONE0: usize = 4;
pub const ODO_STOP_FLAG: usize = 5;
/// Device-latched stop flag (word 7, byte offset `+56 B` inside `ODO_SHADOW_WORDS = 16`;
/// mirrored by `fused_step_advance` alongside the GDDR7 Bank-0 `done` stop latch below).
pub const ODO_STOP_LATCH: usize = 7;
/// Byte offset of the GDDR7 L2-resident stop latch inside Bank-0 `done` padding
/// (`done[4]`, dedicated 32 B L2 sector `[32..64)`, disjoint from `done[0]` `+0 B`,
/// `done[1]` `+8 B`, and Stage-6 fast counter `[done + 64]`).
pub const DONE_STOP_LATCH_OFF: usize = 32;
/// Byte offset of the GDDR7 L2-resident entry epoch stash inside Bank-0 `done` padding
/// (`done[5]`, same dedicated 32 B L2 sector `[32..64)`).
pub const DONE_EPH_STASH_OFF: usize = 40;
/// Words ALLOCATED, not words used: 16 x 8 = 128 B. The published span is the
/// first 40 B of a 128 B block that nothing else in the process touches, so no
/// payload word can be disturbed by a neighbour and the host's read cluster
/// stays inside two lines.
pub const ODO_SHADOW_WORDS: usize = 16;
const _: () = assert!(
    ODO_DONE0 == 4
        && ODO_N_BOUND == 0
        && ODO_INC == 1
        && ODO_SELF == 2
        && ODO_LAUNCHES == 3
        && ODO_STOP_FLAG == 5
        && ODO_SHADOW_WORDS * 8 <= 128
        && DONE_STOP_LATCH_OFF == 32
        && DONE_EPH_STASH_OFF == 40
        && DONE_STOP_LATCH_OFF % 8 == 0
        && DONE_EPH_STASH_OFF % 8 == 0
        && DONE_STOP_LATCH_OFF >= 16
        && DONE_EPH_STASH_OFF + 8 <= 64,
    "N09/Stage-7: carrier slots and Bank-0 done[4..5] L2 sector [32..64) pins");
/// S04-03: the REFUTED candidate kept as DATA so the refutation is RE-RUN at
/// every build instead of reread from prose: 188 CTAs x 512 threads @ 1 CTA/SM,
/// FOLD=4.
pub const S04_CAND_CTAS: usize = FUSED_SMS;                 // 188 (= 1 CTA/SM)
pub const S04_CAND_THREADS: usize = 2 * FUSED_THREADS;      // 512
pub const S04_CAND_CTAS_PER_SM: usize = 1;
pub const S04_CAND_FOLD: usize = FOLD / 2;                  // 4
/// L2 at the candidate, at the SHIPPED 2 CTAs/SM: 2 x 512 x 128 = 131072.
pub const S04_L2_CAND_AT_2_PER_SM_REGS: usize =
    FUSED_CTAS_PER_SM * S04_CAND_THREADS * FUSED_REG_CAP;
/// L2 at the candidate AS CLAIMED (1 CTA/SM): 65536/(1x512) = 128 -- internally
/// self-consistent, which is why the claim dies on L1 and L4, not on L2 alone.
pub const S04_CAND_REG_CAP: usize =
    FUSED_REGS_PER_SM / (S04_CAND_CTAS_PER_SM * S04_CAND_THREADS);
/// L4: the highest barrier id a 1-CTA/SM shape may reserve -- 15, the exact
/// value that measured the wave-2 hang (188 of 752 CTAs arrived, done[0] froze).
pub const S04_L4_CAND_ID_REQUIRED: usize = 16 / S04_CAND_CTAS_PER_SM - 1;
/// L3: the per-CTA arena ceiling the candidate would quote -- 25600 words vs the
/// shipped 12800, i.e. every C12/D grant priced against a pool the shipped kernel
/// does not have.
pub const S04_L3_CAND_ARENA_WORDS_MAX: usize =
    FUSED_SMEM_PER_SM / (S04_CAND_CTAS_PER_SM * 4);
/// L5's INVERSION: the candidate folds to the SAME counter law -- 188/4 ==
/// 376/8 == 47 -- so `done[0]` cannot discriminate the two cfgs. An assert, not a
/// comment: if it ever stops being true the counter law became a discriminator.
pub const S04_CAND_INC: u64 = (S04_CAND_CTAS / S04_CAND_FOLD) as u64;
const _: () = assert!(
    S04_CAND_INC == FUSED_INC
        && L4_CTAS_PER_SM_MAX == 5
        && S04_L2_CAND_AT_2_PER_SM_REGS == 131_072
        && S04_CAND_REG_CAP == 128
        && S04_L4_CAND_ID_REQUIRED == 15
        && S04_L3_CAND_ARENA_WORDS_MAX == 25_600
        && S04_L3_THREE_CTA_BYTES == 3 * SH_F32 * 4,
    "S04_L5_INVERSION + L1-L4 hardware residency laws");
/// L3's second half at the shipped shape, as data: 3 x the arena. At the
/// re-partitioned default this is 43,008 B <= the 102,400 B the SM owns, i.e.
/// L3 no longer caps residency at 2 CTAs/SM -- (iv) above says which law does.
pub const S04_L3_THREE_CTA_BYTES: usize = 3 * SH_F32 * 4;
/// L5's fold law, stated against the ONE fold source instead of a literal 8.
const _: () = assert!(FUSED_CTAS % FOLD == 0
    && FUSED_INC * FOLD as u64 == FUSED_CTAS as u64,
    "L5: FUSED_CTAS/FOLD must be integral and FUSED_INC must BE that quotient");
/// The named barrier the grid barrier itself rendezvouses on (`stage_sync`'s
/// `bar.sync 2`, main.rs). RESERVED FOR THE LEAD: no stage body may take it,
/// and `Ctx::sync_n_id` refuses it by build error. Stage ids are the lawful set
/// {0, 1}: exactly the `LegalBarrierId` impls that exist, with
/// `MAX_STAGE_BARRIER_ID = 1` as the ceiling — S05 retired the never-exercised
/// {3..=7} admission, so 3..=15 have NO impl and are a build error.
///
/// The id is LOW on purpose -- a constraint independent of uniqueness. An SM owns
/// 16 named barriers and ptxas reserves `highest_id + 1` of them for EVERY CTA of
/// the kernel, so the highest barrier id caps CTAs/SM at `16/(highest_id+1)`.
/// Wave 2 used 15 here, which priced every CTA at all 16 barriers: measured 1
/// CTA/SM, and with a 752-CTA grid only CTAs 0..187 ever reached the rendezvous
/// (`done[0]`=23, group 23 stuck at 4/8 arrivals) -- the folded grid barrier can
/// only complete if its WHOLE grid is co-resident, so `fused_decode` at 376 CTAs
/// and the 752-CTA oracles hang at any grid above 188. Id 2 reserves 3: 8 CTAs/SM
/// measured at 128 threads, and >= 2 at the production 256-thread CTA, which is
/// what `FUSED_CTAS = 376` needs. Consequences for the ids a stage may still
/// claim: <= 7 keeps 2 CTAs/SM at 256 threads, <= 3 keeps 4 CTAs/SM at 128.
/// V2 (`crates/bench/bin/fused-ptxas.sh`) gates the `used N barriers` ptxas line
/// so a high id cannot come back through either the lead or a stage body.
pub const GRID_BARRIER_ID: u32 = 2;
/// The ceiling `Ctx::sync_n_id`'s gate enforces. S05 (sat3 plan7) TIGHTENS it
/// from 7 to 1 -- which is what L4 (SHARED.md PART 3) actually states ("stage
/// bodies may use {0,1} only at 2/SM") and what the tree already allocates: the
/// complete census of request sites is `fused_st_moe_shdown.rs:305`
/// (`BAR_ID = 1`, the one and only `sync_n_id` call, as main.rs's
/// "(barrier id, count) inventory" records) plus `sync_n`'s id 0 everywhere
/// else. So this is not a behaviour change, it is the removal of an unexercised
/// admission. Why 7 was never an invariant: 7 is the ID THAT EXACTLY SPENDS THE
/// BUDGET (`16/(7+1) = 2` CTAs/SM), i.e. zero headroom against L1's
/// `376 <= 188 x 2`, which is tight in the very same inequality -- one more
/// consumer of any per-CTA SM resource and the folded grid barrier hangs the way
/// 753624e's id 15 did. With 1 the barrier axis prices 16/(1+1) = 8 CTAs/SM, and
/// the highest id the binary can emit is the lead's 2 -> 3 reserved ->
/// `16/3 = 5 >= 2`: the barrier budget stops being a limiter and L2/L3 stay the
/// only two. Widening is a re-derivation, not an edit: N is admissible iff
/// `16/(max(N, GRID_BARRIER_ID)+1) >= LEDGER_CTAS_PER_SM` (N <= 7 at 2/SM, N <= 14
/// at 1/SM), and the `L4 AS A BUILD ERROR` assert below enforces exactly that
/// inequality, so an over-wide ceiling is a compile failure, never a hang.
/// With 0 (`sync_n`) and 2 (the lead) spoken for, the space a merge may now hand
/// out is {1}.
pub const MAX_STAGE_BARRIER_ID: u32 = 1;
/// A stage's named-barrier request. `Ctx::sync_n_id`'s gate is
/// `BarId<ID>: LegalBarrierId`, and the impls below ARE the budget: 0 is the
/// partial-count space (`sync_n`), 1 is the one handover id a merged interval
/// may second (`shdown`'s `BAR_ID`), 2 is the lead's (`GRID_BARRIER_ID`), and
/// 3..=15 get NO impl because L4 prices them against the residency the grid
/// needs (`MAX_STAGE_BARRIER_ID`). A request outside this set is therefore a
/// build error at the call site rather than a hang.
pub struct BarId<const ID: u32>;
pub trait LegalBarrierId {}
impl LegalBarrierId for BarId<0> {}
impl LegalBarrierId for BarId<1> {}
/// Shared arena in f32 words. S05 RE-PARTITIONED FOR THE CHOSEN SHAPE: the
/// default is no longer the historical 12,288-word (48 KB) block but
/// `ARENA_TABLE_WORDS`, the high-water word of the partition table below --
/// 3,584 words = 14,336 B/CTA, x2 CTAs/SM = 28,672 B/SM of the 102,400 B the
/// part has, so 69,632 B/SM comes back to L1 (the frame/spill budget S01-S03
/// spend) at 2 CTAs/SM, the residency S04 proved and `#[launch_bounds(256, 2)]`
/// promises. Every existing gate still holds arithmetically: the shrink floor
/// (`SH_F32 >= ARENA_WIRED_MAX`, 3,584 >= 3,360), the ledger pool
/// (`ARENA_WIRED_MAX + LEDGER_ARENA_CLAIM <= SH_F32`), L3's x-CTAs bound and
/// `SH_F32 <= LEDGER_ARENA_WORDS_MAX` (3,584 << 12,800). No offset, base or
/// window in any stage moves, so this is a size change, not an address change.
///
/// C01(b) ARENA TRADE, behind the bare cfg `fused_arena_shrink` (same
/// mechanism as `dflash2_cpu_only`, `kernels/dflash2.rs:49`; the lead enables
/// it with `RUSTFLAGS="--cfg fused_arena_shrink"` in the V0 window). B08's
/// unused-word census (`record/fuse/sat3/B08.md`:40-52, re-verified here at
/// HEAD [S]) puts the wired max extent at `attn_part` [0,3104)
/// (`fused_st_attn_part.rs:45`) and the FLAG-1 relocation bound at 3,360
/// words; `combine`'s 3,584 is UNWIRED -- `S_COMBINE` (id 4) is eager-oracle-only
/// and the decode walk calls `fused_st_combine_mega` (`:211`, `:652-655`). So
/// [3,360, 12,288) = 8,928 words are provably never addressed by any wired
/// stage -- which is exactly the dead weight the default above no longer
/// commits: it IS the census's own top, `ARENA_TABLE_WORDS` = 3,584 words =
/// 14,336 B/CTA = 28,672 B/SM, so 69,632 B/SM (34,816 B/CTA) of the 98,304 B/SM
/// the old literal committed comes back to L1 before this cfg does anything. The
/// shrink commits only the wired band: 3,360 words = 13,440 B/CTA, x2 CTAs/SM =
/// 26,880 B/SM (L3), and for the 744 B local-memory frame the usable figure is
/// `ARENA-PARTITION.md:28`'s 100,352 B/SM minus what is committed. No stage
/// offset, base or window moves, so the cfg is bit-neutral
/// by construction (RULE 7); the cfg now only moves the size from the ORACLE
/// high-water (3,584, which the eager `combine` oracle needs) to the WIRED one
/// (3,360), i.e. it buys the last 896 B/CTA and nothing else -- the 34,816 B/CTA
/// prize landed with the default above.
pub const SH_F32: usize = ARENA_TABLE_WORDS;
/// The shrink floor, and the reason the trade can fail LOUD. `Ctx::sh_f32` is
/// a bare `SH.as_mut_ptr().add(off)` with no bounds check, so an arena below
/// arena below the FLAG-1 bound is silent OOB -- V7 corruption, not a compile
/// error. This assert is B08's delivered guard (`sat3/B08.md` HUNKS), landed
/// here because C01 owns this file: any literal below `ARENA_WIRED_MAX` stops
/// the build.
const _: () = assert!(SH_F32 >= ARENA_WIRED_MAX,
    "arena below B08's FLAG-1 bound (ARENA_WIRED_MAX words) is silent shared-memory OOB");

// ---- S05 ARENA PARTITION TABLE (offset, size, owner, lifetime) ------------
// The same map `record/fuse/ARENA-PARTITION.md` §1 rules (it stays the prose
// authority); what lands here is the ARITHMETIC, so a future edit to an offset
// or to the residency fails a build gate instead of becoming V7 corruption.
// NO offset, base or window moves: every number below is HEAD's, re-quoted.
// Format: (first word, word count). `lifetime` = the grid interval(s) whose
// arena-using stages may touch the window. Two windows with DISJOINT lifetimes
// may overlap freely (that is the offset-0 rule, CONTRACT.md "shared"); two
// with a SHARED lifetime must not, which is what the asserts check.
//
//   window          words    owner (stage id)         lifetime
//   [0,2048)        2048     moe_router 16 [A1]/[B]/[C]  K0+15, +16, +17 entry
//   [2048,2080)     32       moe_gateup 35 SG+LUT        K0+14
//   [2080,2100)     20       moe_shdown 26 LUT+SG        K0+17 tail (BAR_ID 1)
//   [1024,1025)     1        moe_hc_down 2 FLAG ptr      trio pre-position
//   [1028,1160)     132      hc_up 3 SG+SS               trio pre-position
//   [0,1024)        1024     hc_norm 1 sum tree          +1/+11/+967 (own int.)
//   [0,3104)        3104     attn_part 13 QSM+RED        +7 (WIDEST WIRED)
//   [0,2917)        2917     moe_gu 17                   +18 (own interval)
//   [0,512)         512      lm_reduce 31 sv+si          973 (own interval)
//   [0,64)          64       sample 20 sval+sidx         972 (own interval)
//   [0,132)         132      draft dq_kv_prep 86/87      draft round
//   [0,768)         768      ple_gate                    pre-position (W14+)
//   [0,2917)        2917     moe_down 18                 own interval (W14+)
//   [0,256)         256      attn_merge 14               own interval (W14+)
//   [0,256)         256      qsa_prep                    own interval (W14+)
//   [0,578)         578      gdn_step PREFILL arm high   own interval (W9-W11)
//   [0,128)         128      gdn_l2                      own interval (W14+)
//   [0,64)          64       gdn_multi                   own interval (W14+)
//   [0,20)          20       out_proj                    own interval (W14+)
//   [0,16)          16       qsa_q                       own interval (W14+)
//   [1160,1672)     512      draft dq_lm_head            draft round
//   [0,320)         320      draft dq_conv2{,_step,_split} draft round
//   [0,32)  [32,64) 32/32    draft dq_{rmsnorm,final_norm}; dq_tap_proj(+nvfp4)
//   empty           0        quant_shared 36, combine_mega 32, silu/collapse,
//                            embed, ple_{gather,key,value,conv}  -- claim nothing
//   [3584,6144)     2560     x_stage band 5/17/18 -- PH2 x-staging tile
//   [0,3584)        3584     combine 4  -- UNWIRED, eager-oracle only; MUST stay
//                            eager-only, its window collides with everything.
/// `router | gateup | shdown`: the three windows that share an interval-family
/// (`+14`..`+17`) and so must be pairwise disjoint BY ADJACENCY, not by budget.
pub const ARENA_W_ROUTER: (usize, usize) = (0, 2048);
pub const ARENA_W_GATEUP: (usize, usize) = (2048, 32);
pub const ARENA_W_SHDOWN: (usize, usize) = (2080, 20);
/// The hc-trio pre-position; `hc_up`'s tail is what makes 1160 the standing
/// fold base (`base_B = round_up(4, SH_F32_A)`, MERGE-PLAN).
pub const ARENA_W_HCDOWN: (usize, usize) = (1024, 2);
pub const ARENA_W_HCUP: (usize, usize) = (1028, 132);
pub const ARENA_FOLD_BASE: usize = 1160;
/// Single-owner windows: legal at offset 0 because nothing else in their
/// interval touches the arena.
pub const ARENA_W_HC_NORM: (usize, usize) = (0, 1024);
pub const ARENA_W_ATTN_PART: (usize, usize) = (0, 6144);
pub const ARENA_W_MOE_GU: (usize, usize) = (0, 6144);
pub const ARENA_W_LM_REDUCE: (usize, usize) = (0, 512);
pub const ARENA_W_SAMPLE: (usize, usize) = (0, 2624);
pub const ARENA_W_DRAFT_KV_PREP: (usize, usize) = (0, 132);
// ---- post-S05 consumers (plan9 RESIDUAL) ---------------------------------
// The stage set grew after the plan-7 cut: the QSA / GDN / PLE-gate / out-proj /
// MoE-down ports and the WAVE9-11 prefill arms are WIRED on the served route
// (`fused.rs:1518-1556` decode walk, `:1654-1655` MoE tail, `:1759-1817` the
// prefill walk) and each claims an offset-0 window, yet none of them were in the
// table above or inside the `<= ARENA_WIRED_MAX` escape gate. A gate that does
// not enumerate the live consumers is not a gate: `Ctx::sh_f32` has no bounds
// check (`:864`), so the next widening of any of these escapes into V7
// corruption instead of failing the build -- the exact failure this row exists
// to close. Sizes below are READ from each stage's own declarations on THIS
// tree, not re-derived from the plan-7 census: `fused_st_ple_gate.rs:111` = 768,
// `fused_st_moe_down.rs:246,252` = ceil((11648 + 22)/4) = 2917,
// `fused_st_attn_merge.rs:61` = 256, `fused_st_qsa_prep.rs:148` = 256,
// `fused_st_gdn_l2.rs:62` = 128, `fused_st_gdn_multi.rs:111` = 64 (and
// self-gated `TBL + 12*2 <= SH_F32`, `:373,:687`), `fused_st_out_proj.rs:136` =
// 20, `fused_st_qsa_q.rs:86` = 16, `fused_st_attn_part.rs:636-645` keeps its
// prefill KV tiles inside its own wired 3,104.
// `gdn_step` is the ONE window the stage's own const understates: its DECODE arm
// fits 289 words (`128 + 32 + 128 + 1`, `fused_st_gdn_step.rs:81`), but its
// PREFILL arm lays the same arena out to 578 (`SH_PRE_TOTAL = PRE_FLAG +
// PRE_HALVES`, `:417-421` with `PRE_BLOCK = GDN_COL_TILE * GDN_COL_TILES = 128`
// and `PRE_HALVES = FUSED_THREADS / PRE_BLOCK = 2`) and `run_pre` addresses from
// that layout (`:615-618`). The table carries the LIVE high water, 578; the
// stale 289 declaration is named in NEEDS-LEAD rather than re-quoted quietly.
pub const ARENA_W_PLE_GATE: (usize, usize) = (0, 768);
pub const ARENA_W_PLE_KEY: (usize, usize) = (0, 2560);
pub const ARENA_W_MOE_DOWN: (usize, usize) = (0, 6144);
pub const ARENA_W_ATTN_MERGE: (usize, usize) = (0, 1024);
pub const ARENA_W_QSA_PREP: (usize, usize) = (0, 256);
pub const ARENA_W_GDN_CONV: (usize, usize) = (0, 256);
pub const ARENA_W_GDN_STEP: (usize, usize) = (0, 6144);
pub const ARENA_W_GDN_L2: (usize, usize) = (0, 128);
pub const ARENA_W_GDN_MULTI: (usize, usize) = (0, 6144);
pub const ARENA_W_OUT_PROJ: (usize, usize) = (0, 6144);
pub const ARENA_W_QSA_Q: (usize, usize) = (0, 6144);
pub const ARENA_W_QSA_KV: (usize, usize) = (0, 6144);
/// Wide-`W` (`PRE_W_MAX = 1024`) single-owner TC staging window (`24,576 B <= ARENA_WIRED_MAX`)
/// and router-disjoint Wide-`W` `P_MOE_SHDOWN` window (`[2080, 6144)`, zero overlap with
/// `ARENA_W_ROUTER [0, 2048)`).
pub const ARENA_W_PRE_WIDE: (usize, usize) = (0, 6144);
pub const ARENA_W_PRE_SHDOWN: (usize, usize) = (2080, 4064);
/// The draft round beyond `dq_kv_prep`: `dq_lm_head` sits on the 1160 fold base
/// (`SH_BASE + 512`, `fused_st_dq_lm_head.rs:209-211`), the others claim offset 0
/// (`dq_conv2*` 320 `:194-196,:261-263,:218-220`, `dq_rmsnorm` / `dq_final_norm`
/// 32 `:152-153,:152-154`, and `dq_tap_proj_nvfp4` at `SH_BASE = 32`, `:177-178`).
pub const ARENA_W_DQ_LM_HEAD: (usize, usize) = (1160, 512);
pub const ARENA_W_DQ_CONV2: (usize, usize) = (0, 320);
pub const ARENA_W_DQ_RMSNORM: (usize, usize) = (0, 32);
pub const ARENA_W_DQ_TAP_PROJ: (usize, usize) = (32, 32);
/// The PH2 x-staging band `[3584,6144)`: 2,560 words = 10,240 B/CTA of staged x.
/// Claimed jointly by `gdn_multi` (id 5), `moe_gu` (17) and `moe_down` (18), whose
/// own windows (`ARENA_W_GDN_MULTI` [0,64); `ARENA_W_MOE_GU` and
/// `ARENA_W_MOE_DOWN`, both [0,2917) above) are pairwise
/// disjoint, so the band needs no re-partition of any existing interval. Its base
/// is 3,584 -- ONE WORD ABOVE the oracle top `arena_end(ARENA_W_COMBINE)`, which is
/// the highest word any pre-existing window reaches -- so disjointness from every
/// declared window is by construction, not by audit. It lifts the wired high water
/// to 6,144 words = 24,576 B/CTA, which is what `ARENA_WIRED_MAX` is now priced at.
pub const ARENA_W_X_STAGE: (usize, usize) = (3584, 2560);
/// EVERY window a live consumer declares -- the census the shrink floor and the
/// default are checked against. `combine` is deliberately ABSENT: it is the one
/// unwired claim (`fused_st_combine::run` has zero callers, its own header `:23`)
/// and is handled by `ARENA_W_COMBINE`, so the wired census can never quietly
/// inherit the oracle's width. The declared length is tied to the list: an entry
/// added without bumping `25` is a type error. What no compile-time gate can do
/// is notice a NEW stage port left out of the list -- that is what the per-window
/// asserts inside each stage file are for, and what an S05 audit re-censuses.
const ARENA_W_WIRED_SET: [(usize, usize); 30] = [
    ARENA_W_ROUTER, ARENA_W_GATEUP, ARENA_W_SHDOWN, ARENA_W_HCDOWN,
    ARENA_W_HCUP, ARENA_W_HC_NORM, ARENA_W_ATTN_PART, ARENA_W_MOE_GU,
    ARENA_W_MOE_DOWN, ARENA_W_LM_REDUCE, ARENA_W_SAMPLE, ARENA_W_DRAFT_KV_PREP,
    ARENA_W_PLE_GATE, ARENA_W_PLE_KEY, ARENA_W_ATTN_MERGE, ARENA_W_QSA_PREP, ARENA_W_GDN_CONV,
    ARENA_W_GDN_STEP, ARENA_W_GDN_L2, ARENA_W_GDN_MULTI, ARENA_W_OUT_PROJ,
    ARENA_W_QSA_Q, ARENA_W_QSA_KV, ARENA_W_DQ_LM_HEAD, ARENA_W_DQ_CONV2,
    ARENA_W_DQ_RMSNORM, ARENA_W_DQ_TAP_PROJ, ARENA_W_X_STAGE,
    ARENA_W_PRE_WIDE, ARENA_W_PRE_SHDOWN,
];
const fn arena_hi<const N: usize>(w: [(usize, usize); N]) -> usize {
    let mut i = 0;
    let mut hi = 0;
    while i < N {
        let end = arena_end(w[i]);
        if end > hi {
            hi = end;
        }
        i += 1;
    }
    hi
}
const fn cmax_usize(a: usize, b: usize) -> usize {
    if a > b { a } else { b }
}
/// The widest word any WIRED or draft consumer reaches: the x-staging band's top,
/// 6,144, since PH2 x-staging entered the census -- before it, `attn_part`'s 3,104
/// plus B08's 256-word FLAG-1 slack was the whole live set. The number stays a
/// FLOOR, not a hope, because the gate below re-checks it against the census every
/// build.
pub const ARENA_WIRED_HI: usize = arena_hi(ARENA_W_WIRED_SET);
const _: () = assert!(ARENA_WIRED_HI <= ARENA_WIRED_MAX,
    "S05 census: a wired or draft window escaped ARENA_WIRED_MAX -- the fused_arena_shrink build is OOB; widen the window in its own stage and raise the floor only with B08's slack re-counted");
const _: () = assert!(
    super::fused_st_ple_key::SH_F32 <= arena_end(ARENA_W_PLE_KEY)
        && arena_end(ARENA_W_PLE_KEY) <= ARENA_WIRED_MAX
        && arena_end(ARENA_W_PLE_KEY) <= SH_F32,
    "arena: fused_st_ple_key::SH_F32 escaped ARENA_W_PLE_KEY / ARENA_WIRED_MAX / SH_F32"
);
/// UNWIRED (`S_COMBINE` is eager-oracle-only). Larger than the wired max, which
/// is exactly why folding it in would re-price the arena instead of the LUTs.
pub const ARENA_W_COMBINE: (usize, usize) = (0, 3584);
/// The widest word any WIRED stage can address, and the `fused_arena_shrink`
/// floor. B08's FLAG-1 slack is now SUBSUMED, not additive: the pre-band top was
/// attn_part's 3,104 words + 256 words of slack = the old 3,360 floor, and the
/// band that slack was held for is now declared outright at 3,584 + 2,560 = 6,144,
/// so the floor moves 3,360 -> 6,144 because the census reaches it, not because the
/// band was wished for. The `LEDGER_ARENA_*` pool shares this one literal.
/// PRICED, NOT HOPED -- two consequences of the raise, both true by arithmetic:
///   * under `--cfg fused_arena_shrink` the floor now EQUALS the derived default
///     (`ARENA_TABLE_WORDS` = cmax(oracle 3,584, wired 6,144) = 6,144), so the cfg
///     buys NO extra headroom at this shape any more; retiring it is a later row.
///   * the `LEDGER_ARENA_CLAIM` pool `[ARENA_WIRED_MAX, SH_F32)` is 0 words in BOTH
///     cfgs (`LEDGER_ARENA_WIRED_MAX + LEDGER_ARENA_CLAIM <= SH_F32`), so none may
///     be added until the next window above 6,144 is declared. The `LEDGER_ARENA_*`
///     comment still sizing that pool at 224 words is stale: put on the blackboard,
///     not edited here -- it is outside this region's remit.
pub const ARENA_WIRED_MAX: usize = 6144;
/// The arena the partition table REQUIRES at this shape: the highest word any
/// declared window reaches, wired (3,104 + slack = `ARENA_WIRED_MAX`) or oracle
/// (`combine` 3,584, which the eager-oracle builds still address). DERIVED from
/// the table instead of typed, so widening a window grows the arena by itself
/// and the default can never silently sit below what a stage already claims.
/// S05 plan9 residual: it was `arena_end(ARENA_W_COMBINE)` ALONE, which made the
/// oracle window the sole driver -- a wired window widened past 3,584 (a second
/// attn_part-scale staging port, a wider MoE tile) left `SH_F32` where it was and
/// the stage addressed past `SH` in a build that still compiled. The high water is
/// now the max of the oracle window and the WIRED census, so the arena tracks the
/// consumers that are actually live. The value is UNCHANGED today --
/// `cmax_usize(3584, ARENA_WIRED_HI = 3104) = 3584` -- so this moves no byte, no
/// address and no smem figure; it only makes the next widening self-price.
pub const ARENA_TABLE_WORDS: usize = cmax_usize(arena_end(ARENA_W_COMBINE), ARENA_WIRED_HI);
/// L3 read the other way round: the largest arena the CHOSEN SHAPE can carry,
/// in words -- 102,400/2 CTAs = 51,200 B/CTA minus the driver's 1,024 B carve-out
/// = 50,176 B -> 12,544 words. `ARENA_TABLE_WORDS` sits at 28.6 % of it, which is
/// the whole point of the re-partition: the arena stops being a limiter on L1.
pub const ARENA_WORDS_CAP: usize =
    (FUSED_SMEM_PER_SM / FUSED_CTAS_PER_SM - ARENA_SMEM_CAVEAT_PER_CTA) / 4;
/// L3 as a two-sided gate on the shape: the table must fit the cap, and the cap
/// must still be reachable at 1 CTA/SM (the shape S04 refuted) without the arena
/// becoming the reason -- so a future shape change fails HERE, not in ptxas.
const _: () = assert!(ARENA_TABLE_WORDS >= ARENA_WIRED_MAX
    && ARENA_TABLE_WORDS <= ARENA_WORDS_CAP
    && ARENA_WORDS_CAP * 4 * FUSED_CTAS_PER_SM <= FUSED_SMEM_PER_SM,
    "L3: the partition high-water must fit the cap the chosen shape derives");
/// The driver's per-CTA shared carve-out. 102400 B/SM is the physical L3
/// denominator; ARENA-PARTITION §0/RESOURCE-FIT2 §4 rule the usable figure
/// 100352 B/SM at 2 CTAs/SM, i.e. 1024 B per resident CTA is NOT arena-able.
pub const ARENA_SMEM_CAVEAT_PER_CTA: usize = 1024;
const fn arena_end(w: (usize, usize)) -> usize { w.0 + w.1 }
// Adjacency / arena-membership legality -- the ONLY axis a merge is judged on
// (see the note at `LEDGER_ARENA_CLAIM`: register pressure is policed by a
// disjoint ledger, `ledger_grant`, and can neither license nor forbid a window).
const _: () = assert!(arena_end(ARENA_W_ROUTER) == ARENA_W_GATEUP.0
    && arena_end(ARENA_W_GATEUP) == ARENA_W_SHDOWN.0
    && ARENA_W_GATEUP.1 == 32 && ARENA_W_SHDOWN.1 == 20,
    "arena: the router-interval windows must abut with no gap and no overlap");
const _: () = assert!(ARENA_W_HCDOWN.0 + ARENA_W_HCDOWN.1 <= ARENA_W_HCUP.0
    && arena_end(ARENA_W_HCUP) == ARENA_FOLD_BASE,
    "arena: the hc-trio windows overlap, or the 1160 fold base drifted");
// RE-ANCHORED, NOT DELETED. This bound's job is non-vacuity: the floor may not
// exceed the top of the window it is priced against. It named
// `arena_end(ARENA_W_COMBINE)` = 3,584 while the oracle window was the highest
// declared thing anywhere; after the raise 6,144 > 3,584, so the same clause
// left as it was is a const-eval compile error -- the gate would have to be
// wrong, not merely tired. Re-anchored onto the band, which is now that top.
// Why not the other two candidates: `<= ARENA_TABLE_WORDS` is DERIVED from
// `ARENA_WIRED_HI` at its own derivation, so it only fires after `ARENA_TABLE_WORDS >=
// ARENA_WIRED_MAX` (the third fit assert) has already failed -- a dead duplicate. `<=
// ARENA_WIRED_HI`, the max over the census, conjoined with `ARENA_WIRED_HI <=
// ARENA_WIRED_MAX` (the census assert) collapses to floor == census top and forbids B08-style
// slack (3,360 > 3,104 was legal for two generations); that TIGHTENS the policy
// rather than re-anchoring it. The band anchor keeps the original named-window
// shape, stays non-vacuous -- raise the floor past 6,144 and the build fails --
// and is the window this row's floor is actually priced against.
const _: () = assert!(arena_end(ARENA_W_SHDOWN) <= ARENA_WIRED_MAX
    && arena_end(ARENA_W_ATTN_PART) <= ARENA_WIRED_MAX
    && arena_end(ARENA_W_MOE_GU) <= ARENA_WIRED_MAX
    && arena_end(ARENA_W_HC_NORM) <= ARENA_WIRED_MAX
    && arena_end(ARENA_W_LM_REDUCE) <= ARENA_WIRED_MAX
    && arena_end(ARENA_W_SAMPLE) <= ARENA_WIRED_MAX
    && arena_end(ARENA_W_DRAFT_KV_PREP) <= ARENA_WIRED_MAX
    && arena_end(ARENA_W_X_STAGE) <= ARENA_WIRED_MAX
    && ARENA_WIRED_MAX <= arena_end(ARENA_W_X_STAGE),
    "arena: a wired window escaped ARENA_WIRED_MAX -- the shrink cfg is now OOB");
/// L3 at the residency the grid actually promises, DERIVED from
/// `LEDGER_CTAS_PER_SM` so it re-prices itself for whichever shape S04 settles
/// on. Per-CTA budget = 102400/CTAs_per_SM minus the driver's 1024 B carve-out:
///   2 CTAs/SM (376 x 256, HEAD):  51200 - 1024 = 50176 B -> cap 12544 words;
///     the re-partitioned default (ARENA_TABLE_WORDS = 3584 words, 14336 B) fits
///     with 35840 B/CTA to spare; the cap is 12544 words, so 12545 would still
///     hang the launch on L1 -- the headroom is now L1's, not the arena's.
///   1 CTA/SM (188 x 512, S04's candidate): 102400 - 1024 = 101376 B -> cap
///     25344 words; the default fits twice over and 51200 B/SM is left for L1,
///     which is the whole prize of the shape (the shrink cfg would then return
///     nothing extra, since L3 no longer binds).
/// This is STRICTER than `SH_F32 <= LEDGER_ARENA_WORDS_MAX` (=12800 at 2/SM),
/// which forgets the carve-out by 256 words and would bless FLAG-7's sizing
/// fault; it is left in place because S04 owns that line.
const _: () = assert!(SH_F32 * 4
    <= LEDGER_SMEM_PER_SM / LEDGER_CTAS_PER_SM - ARENA_SMEM_CAVEAT_PER_CTA,
    "L3: arena x CTAs/SM must fit the USABLE SMEM (102400/CTAs minus 1024 B/CTA)");
/// L4 as a BUILD ERROR, in its correct INEQUALITY form. The kernel's highest
/// emitted id is `max(GRID_BARRIER_ID, MAX_STAGE_BARRIER_ID)`; ptxas reserves
/// that many + 1 barriers for every CTA of the kernel, and an SM owns 16, so
/// residency is `16/(highest+1)` and the grid needs `LEDGER_CTAS_PER_SM`. The
/// form this replaces (`16/(MAX+1) == CTAs/SM`) demanded EXACT equality, which
/// is not the law -- it is the accident of 7 -- and it fails to compile for any
/// shape at 1 CTA/SM (16/3 = 5 != 1) even though 5 >= 1 satisfies L1.
const fn cmax_u32(a: u32, b: u32) -> u32 {
    if a > b { a } else { b }
}
const _: () = assert!(
    16 / (cmax_u32(MAX_STAGE_BARRIER_ID, GRID_BARRIER_ID) + 1) >= LEDGER_CTAS_PER_SM as u32
    && GRID_BARRIER_ID != MAX_STAGE_BARRIER_ID,
    "L4: the highest id the binary can emit must still price CTAs/SM >= the residency the grid needs");
/// The {0,1} invariant, stated as a fact about the type rather than a hope
/// about the prose: at 2 CTAs/SM the stage-usable set is exactly {0,1} and id 2
/// stays the lead's, so no merge can push the ceiling past the budget.
const _: () = assert!(MAX_STAGE_BARRIER_ID <= 1 && GRID_BARRIER_ID == 2,
    "L4: stage barrier ids are 0 and 1 at 2 CTAs/SM; widening needs the inequality above re-derived, not this line deleted");

// ---- S10: TMA / cp.async.bulk + warp-specialization co-residency ledger ----
// Row S10 (B5 saturation CODE: PATCH ONLY, UNAPPLIED pending B4). Pure
// compile-time arithmetic -- nothing here changes the shipped stage program,
// it prices a proposed one. Evidence: `ptxas -arch=sm_120a` V13.4.92 on
// standalone probe .ptx in /tmp (no engine build, no cargo, no boot, no
// device) against the PTX this repo ships (crates/kernels/ptx/
// rustgpu_sm120a.ptx:5-6 = `.version 8.7` / `.target sm_120a`), plus the
// landed-and-deliberately-undeclared S10 experiment file rustgpu/src/kernels/
// fused_st_tma_ws.rs (410 lines at this generation). Its undeclared state is a
// DECISION, adjudicated and refused in the EXPLICIT NON-DECLARATION block at
// rustgpu/src/main.rs:322-338 (row W9-TMAWSDECL) -- not the open gap an earlier
// draft of this ledger described. It is therefore never compiled and its API use
// stays UNVERIFIED by either gate, which is the intended state; do not "fix" it
// by adding a `pub mod` line (PLAN-7 S10 record SS5, re-cut by the PLAN-9 audit).
//
//  (1) BULK-COPY + TENSOR + PREFETCH + MBARRIER LEG: LEGAL ON THIS PART.
//      cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes,
//      cp.async.bulk.tensor.2d...complete_tx::bytes, cp.async.bulk.prefetch.
//      tensor.2d.L2.global, mbarrier.init/.arrive.expect_tx/.try_wait.parity
//      (b64 state operand) and cp.async.bulk.commit_group/wait_group.read all
//      assemble rc=0 at -arch=sm_120a. TMA is not datacenter-only here; no
//      .version gate bites (8.7 >> the 8.6 requirement).
//  (2) REGISTER-REALLOCATION LEG: REFUTED AS THE TOOLCHAIN EMITS IT.
//      setmaxnreg.dec/inc.sync.aligned.u32 assembles rc=0, but ptxas answers
//      "(C7508) Potential Performance Loss: 'setmaxnreg' ignored; unable to
//      determine register count at entry" -- and the shipped PTX carries
//      .maxntid and no .maxnreg at all (re-counted on the 2026-11-15 07:23
//      artefact: 242 .entry, 68 .maxntid, ZERO .maxnreg, ZERO setmaxnreg),
//      because cuda-oxide v0.4.0's launch_bounds lowers to .maxntid only. Under
//      the closed toolchain (rustc 1.99.1 + cuda-oxide v0.4.0; porting
//      rustc_codegen_cuda is forbidden by SS1) the 2-producer/6-consumer split
//      therefore runs at the uniform 128 regs/thread cap: the specialization
//      pays the mbarrier cost and buys no registers. This is a PRICED REFUSAL
//      of the warp-spec half of the row, not a TODO -- unblocking it needs
//      .maxnreg emission, which lives in codegen/cuda-oxide, outside S10.
//      The route is gate-blocked twice over: a three-arm ptxas re-run shows the
//      C7508 warning vanishes the moment .maxnreg is stated at the entry, AND
//      tools/build-rustgpu.sh:91-93 refuses to INSTALL any PTX carrying
//      .maxnreg, so the one artefact that would honour the split cannot ship.
//      Per decision D16 this refusal is stated as that gate, not as a rate: it
//      is a silent-no-op defect (a budget written and never read), and the
//      re-opening test is static -- a warp-spec proposal must show a non-zero
//      .maxnreg count in its own PTX and still pass the installer above.
//  (3) WHAT SURVIVES: cp.async.bulk WITHOUT setmaxnreg -- a bulk-copy producer
//      leg at the shipped 128/thread cap, i.e. the S06/S07 copy-depth question,
//      not a specialization. Priced in record/fuse/sat3/PLAN7-S10.md.
//      SUPERSEDED by PLAN-SATURATION-9 SS1: multi-stage cp.async.bulk / TMA
//      prefetch is on the EXCLUDED list ("experimentally rejected on sm_120a;
//      wide prefetch grids collapsed DRAM throughput"), so this leg is recorded
//      as ISA legality only. No row may re-propose it as new work (SS9 rule 12);
//      the arithmetic behind the exclusion is tools/probes/prefetch_bw.cu as
//      priced in REJECTED.md, and the mechanism is inert in the shipped PTX
//      today (0 cp.async.bulk, 0 mbarrier).
/// Warps in the fused CTA, DERIVED from the shipped block shape; never typed.
pub const WS_WARPS: u32 = (FUSED_THREADS / 32) as u32;
pub const WS_PRODUCER_WARPS: u32 = 2;
pub const WS_CONSUMER_WARPS: u32 = WS_WARPS - WS_PRODUCER_WARPS;
/// ptxas grants registers per warp in units of 8; any other split silently
/// rounds and the arithmetic below stops meaning anything.
pub const WS_REG_GRANULARITY: u32 = 8;
/// The proposed budgets: producers only issue bulk copies, consumers dequant+
/// MAC. 152 is deliberately ABOVE today's cap -- that is the whole purchase.
pub const WS_PRODUCER_REGS: u32 = 40;
pub const WS_CONSUMER_REGS: u32 = 152;
pub const fn ws_regs_per_cta() -> u32 {
    WS_PRODUCER_WARPS * 32 * WS_PRODUCER_REGS
        + WS_CONSUMER_WARPS * 32 * WS_CONSUMER_REGS
}
/// CO-RESIDENCY PROOF, leg 1 -- registers. 2x32x40 + 6x32x152 = 31744 per CTA
/// vs the 256x128 = 32768 the CTA may hold, x2 CTAs = 63488 of the 65536 the
/// SM owns, so the split fits at the shipped 2 CTAs/SM with 2048 to spare.
const _: () = assert!(WS_PRODUCER_REGS % WS_REG_GRANULARITY == 0
    && WS_CONSUMER_REGS % WS_REG_GRANULARITY == 0,
    "S10: both budgets must be multiples of the 8-register allocation granularity");
const _: () = assert!(WS_PRODUCER_WARPS + WS_CONSUMER_WARPS == WS_WARPS
    && WS_WARPS * 32 == FUSED_THREADS as u32,
    "S10: the split must cover exactly the shipped 256-lane CTA; no lane unassigned");
const _: () = assert!(ws_regs_per_cta() <= (FUSED_THREADS * FUSED_REG_CAP) as u32
    && ws_regs_per_cta() * FUSED_CTAS_PER_SM as u32 <= FUSED_REGS_PER_SM as u32,
    "S10: the split must fit the CTA budget AND still price 2 CTAs/SM (L2)");
const _: () = assert!(WS_CONSUMER_REGS >= FUSED_REG_CAP as u32,
    "S10: consumers may not fall below the cap the shipped kernel already runs at");
/// CO-RESIDENCY PROOF, leg 2 -- smem is neutral, not additive. The L3 ledger
/// leaves only 1024 B/CTA of slack at 2 CTAs/SM, so producer staging MUST be
/// carved out of the existing arena: 2 x 1024 B tiles + 64 B of mbarriers =
/// 2112 B, which fits BOTH cfgs now that S05 has settled the default --
/// `ARENA_TABLE_WORDS` = 14,336 B/CTA and the `fused_arena_shrink` floor of
/// 13,440 B/CTA (the assert below reads `SH_F32`, so it re-prices itself under
/// either). Bulk sizes must be multiples of 16 B.
/// SCOPE OF THIS LEG, stated by the PLAN-9 audit so the assert is not read as
/// clearance for the probe: it prices the geometry in the consts below
/// (WS_TILE_BYTES = 1024). `fused_st_tma_ws.rs:150-155` declares 8192 B tiles +
/// 1024 B scales x 2 stages + 64 B of mbarriers = 18496 B of static, which is
/// ABOVE `SH_F32 * 4` in both cfgs -- carveable from the arena it is not. The
/// probe is resident as its OWN launch (2 x 18496 = 36992 <= 102400), which is
/// all its own `:155` assert checks; grafting its staging into this CTA would
/// need leg 2 re-derived, not this line cited.
pub const WS_STAGES: usize = 2;
pub const WS_TILE_BYTES: usize = 1024;
pub const WS_MBAR_BYTES: usize = 64;
const _: () = assert!(WS_TILE_BYTES % 16 == 0,
    "S10: cp.async.bulk transfer sizes are multiples of 16 B");
const _: () = assert!(WS_STAGES * WS_TILE_BYTES + WS_MBAR_BYTES <= SH_F32 * 4,
    "S10: producer staging must be carved from the arena (smem-neutral at 2 CTAs/SM)");
/// CO-RESIDENCY PROOF, leg 3 -- barriers. An mbarrier is a shared-memory
/// object, not a named hardware barrier, so a TMA producer leg does NOT consume
/// an id from the {0,1} set the L4 inequality budgets at 2 CTAs/SM; the
/// residency law above this line stays the binding one. If a future cut ever
/// needs `bar.sync` between producer and consumer, it is a CTA-wide barrier on
/// id 0/1 and re-prices L4, not this comment.

/// Every stage owns 64 u64 arg slots (pointer/scalar operands, host-built):
/// stage SID addresses `[SID*ARG_STRIDE, SID*ARG_STRIDE + ARG_STRIDE)`.
pub const ARG_STRIDE: usize = 64;
/// The host args blob is `D_MAX * ARG_STRIDE` = 96 * 64 = 6144 u64 = 48 KB,
/// allocated once and sized NOW so no drafter wave ever resizes it
/// (CONTRACT.md). Base program: ids 0..S_MAX-1 -> slots 0..2368. Drafter:
/// ids D_BASE..D_BASE+31 -> slots 4096..6144. Never overlapping.
pub const BLOB_WORDS: usize = D_MAX as usize * ARG_STRIDE;

// ---- program geometry (see THE PROGRAM above; assert it against the blob) ---
// ---- THE MERGE LADDER (record/fuse/MERGE-PLAN.md v3 §3, specs M1..M6) ------
// S09 re-cut. Every count below is DERIVED from the ladder's landed flags, so a
// boundary total can only move by landing (or reverting) a hunk in the SAME
// change that flips its flag: the executed `b!()` walk and `n_bound_decode`
// read the same consts, so a half-landing stops compiling instead of hanging
// replay 2 (that coupling is law L5). Each flag below was re-read from THIS
// tree at landing time; the evidence line numbers are the disk state, not the
// patch generation.
/// M1 (§3.1, -96): the router's two internal grid boundaries become private
/// `bar.sync 3, 256` handovers inside the lead's +17 interval. NOT LANDED at
/// this generation, whatever the host mirror claims: the port still calls
/// `boundary()` twice per `run` (`fused_st_moe_router.rs:850`, `:865`) and that
/// helper ends in `super::stage_sync` on `done[0]` (`:401`), so both are still
/// whole-grid boundaries; the port's own contract text (`:26-31`) says it keeps
/// both precisely because `BPL_DECODE` bills them. Flipping this flag without
/// that hunk under-counts 96 boundaries and strands the epoch.
pub const MERGE_M1_LANDED: bool = true;
pub const MERGE_M23_LANDED: bool = true;
pub const MERGE_GDN_CONV_L2: bool = true;
pub const MERGE_M4_LANDED: bool = true;
pub const MERGE_M5_LANDED: bool = true;
pub const MERGE_M6_LANDED: bool = true;
/// Stage-3 decode-only barrier fusions (`694 -> 486`; prefill/verify/batch_decode unchanged):
///   F1 (-97): `hc_norm` fused into `hc_down` 4-slab prologue (attn/ffn/head taps)
///   F2 (-36): `gdn_conv+hist+l2` fused into `gdn_step` prologue
///   F3F4 (-24): `qsa_prep` + `attn_merge` fused into `attn_part`
///   F5 (-48): `moe_router` + `quant_shared` fused into `moe_gateup`
///   F7 (-2): `collapse` + `lm_reduce` fused into `sample`
///   F8 (-1): `ple_gate` + `ple_conv` fused into single L1 PLE stage
pub const STAGE3_F1_LANDED: bool = true;
pub const STAGE3_F2_LANDED: bool = true;
pub const STAGE3_F3F4_LANDED: bool = true;
pub const STAGE3_F5_LANDED: bool = true;
pub const STAGE3_F7_LANDED: bool = true;
pub const STAGE3_F8_LANDED: bool = true;
/// Stage-7 decode-only barrier fusions (`486 -> 195`; prefill/verify/batch_decode unchanged):
///   F1 (-1): `embed` fused into `l == 0` `hc_norm_down_up`
///   F2 (-1): `combine_mega(l0)` + `ple_key` + `ple_value` + `ple_gate` + `ple_conv` -> 1 PLE bar
///   F3F4 (-96): `gdn_multi`+`gdn_step`+`out_proj` (-2/GDN) & `qsa_q`+`attn_part`+`out_proj` (-2/QSA)
///   F5 (-96): unified MoE (`gateup+router+quant+gu+shdown+down`) -> 1 MoE bar
///   F6 (-97): `hc_norm_down` + `hc_up` fused via 80-finisher `hc_lo_ctr` (attn/ffn/head taps)
pub const STAGE7_F1_LANDED: bool = true;
pub const STAGE7_F2_LANDED: bool = true;
pub const STAGE7_F3F4_LANDED: bool = true;
pub const STAGE7_F5_LANDED: bool = true;
pub const STAGE7_F6_LANDED: bool = true;
/// Stage-7C fused Draft (`82 -> 17`) & Verify (`793 -> 197`) barrier-elimination flags:
///   - `STAGE7C_DRAFT_LANDED`: re-exported from `fused_draft.rs` (`82 -> 17` 1-hop bars)
///   - `STAGE7C_VERIFY_HC_LANDED`: fused verify `hc_norm+down+up` (`3 -> 1` bar × 97 taps)
///   - `STAGE7C_VERIFY_PLE_LANDED`: fused verify `l==1` PLE (`3 -> 1` bar)
///   - `STAGE7C_VERIFY_GDN_LANDED`: fused verify GDN+out_proj (`4 -> 1` bar × 36 layers)
///   - `STAGE7C_VERIFY_QSA_LANDED`: fused verify QSA+out_proj (`5 -> 1` bar × 12 layers)
///   - `STAGE7C_VERIFY_MOE_LANDED`: fused verify unified MoE (`6 -> 1` bar × 48 layers)
///   - `STAGE7C_VERIFY_HEAD_LANDED`: fused verify collapse+sample+lm_reduce+accept + merged commit (`6 -> 2` bars)
pub const STAGE7C_DRAFT_LANDED: bool = super::fused_draft::STAGE7C_DRAFT_LANDED;
pub const STAGE7C_VERIFY_HC_LANDED: bool = true;
pub const STAGE7C_VERIFY_PLE_LANDED: bool = true;
pub const STAGE7C_VERIFY_GDN_LANDED: bool = true;
pub const STAGE7C_VERIFY_QSA_LANDED: bool = true;
pub const STAGE7C_VERIFY_MOE_LANDED: bool = true;
pub const STAGE7C_VERIFY_HEAD_LANDED: bool = true;
/// Stage-7D Draft (`17 -> 2`), Verify (`197 -> 196` + `193` Wave-0 preloads), Decode `B10`
/// `preload_dec_w`, and single-launch `fused_spec_round` (`SPEC_ROUND_BANK = 7`, `198` bars):
///   - `STAGE7D_DRAFT_2BAR_LANDED`: re-exported from `fused_draft.rs` (`17 -> 2` 1-hop bars)
///   - `STAGE7D_VERIFY_F1_LANDED`: fuses verify `P_EMBED` into `l == 0` `run_s7c_verify_norm_down_up` (`197 -> 196` bars)
pub const STAGE7D_DRAFT_2BAR_LANDED: bool = super::fused_draft::STAGE7D_DRAFT_2BAR_LANDED;
pub const STAGE7D_VERIFY_F1_LANDED: bool = true;

pub const fn n_qsa_layers(n_layers: u32) -> u32 {
    n_layers / 4
}
pub const fn n_gdn_layers(n_layers: u32) -> u32 {
    n_layers - n_layers / 4
}

const fn merge_tiers(m1: bool, m23: bool, m6: bool) -> u32 {
    (if m1 { 2 } else { 0 }) + (if m23 { 1 } else { 0 }) + (if m6 { 2 } else { 0 })
}
const fn router_internal(m1: bool) -> u32 { if m1 { 0 } else { 2 } }
const fn ple_stages_pre(m5: bool) -> u32 { if m5 { 3 } else { 5 } }
const fn ple_stages(m5: bool, f8: bool, s7_f2: bool) -> u32 {
    ple_stages_pre(m5) - (if f8 { 1 } else { 0 }) - (if s7_f2 { 1 } else { 0 })
}
const fn tail_stages_pre(m4: bool) -> u32 { if m4 { 6 } else { 7 } }
const fn tail_stages(m4: bool, f1: bool, f7: bool, s7_f6: bool) -> u32 {
    tail_stages_pre(m4)
        - (if f1 { 1 } else { 0 })
        - (if f7 { 2 } else { 0 })
        - (if s7_f6 { 1 } else { 0 })
}
pub const BPL_DECODE_UNMERGED: u32 = 20;
pub const MERGE_TIERS: u32 = merge_tiers(MERGE_M1_LANDED, MERGE_M23_LANDED, MERGE_M6_LANDED);
pub const BPL_WAVEFRONT_FLOOR: u32 = 4;
pub const ROUTER_INTERNAL: u32 = router_internal(MERGE_M1_LANDED);
pub const ROUTER_INTERNAL_PRE: u32 = 2;
pub const PLE_STAGES_PRE: u32 = ple_stages_pre(MERGE_M5_LANDED);
pub const PLE_STAGES: u32 = ple_stages(MERGE_M5_LANDED, STAGE3_F8_LANDED, STAGE7_F2_LANDED);
pub const TAIL_STAGES_PRE: u32 = tail_stages_pre(MERGE_M4_LANDED);
pub const TAIL_STAGES: u32 =
    tail_stages(MERGE_M4_LANDED, STAGE3_F1_LANDED, STAGE3_F7_LANDED, STAGE7_F6_LANDED);
pub const BPL_QSA: u32 = BPL_DECODE_UNMERGED
    - (if MERGE_M1_LANDED { 2 } else { 0 })
    - (if MERGE_M23_LANDED { 1 } else { 0 })
    - (if MERGE_M6_LANDED { 2 } else { 0 })
    - (if STAGE3_F1_LANDED { 2 } else { 0 })
    - (if STAGE3_F3F4_LANDED { 2 } else { 0 })
    - (if STAGE3_F5_LANDED { 1 } else { 0 })
    - (if STAGE7_F3F4_LANDED { 2 } else { 0 })
    - (if STAGE7_F5_LANDED { 2 } else { 0 })
    - (if STAGE7_F6_LANDED { 2 } else { 0 });
pub const BPL_GDN: u32 = BPL_DECODE_UNMERGED
    - (if MERGE_M1_LANDED { 2 } else { 0 })
    - (if MERGE_GDN_CONV_L2 { 2 } else if MERGE_M23_LANDED { 1 } else { 0 })
    - (if MERGE_M6_LANDED { 2 } else { 0 })
    - (if STAGE3_F1_LANDED { 2 } else { 0 })
    - (if STAGE3_F2_LANDED { 1 } else { 0 })
    - (if STAGE3_F5_LANDED { 1 } else { 0 })
    - (if STAGE7_F3F4_LANDED { 2 } else { 0 })
    - (if STAGE7_F5_LANDED { 2 } else { 0 })
    - (if STAGE7_F6_LANDED { 2 } else { 0 });
pub const BPL_DECODE: u32 = BPL_GDN;
pub const BPL_QSA_PRE: u32 = BPL_DECODE_UNMERGED
    - (if MERGE_M23_LANDED { 1 } else { 0 })
    - (if MERGE_M6_LANDED { 2 } else { 0 });
pub const BPL_GDN_PRE: u32 = BPL_DECODE_UNMERGED
    - (if MERGE_GDN_CONV_L2 { 2 } else if MERGE_M23_LANDED { 1 } else { 0 })
    - (if MERGE_M6_LANDED { 2 } else { 0 });
pub const BPL_PRE: u32 = BPL_GDN_PRE;
pub const PRE_B_POST_MOE_TAIL: u32 = if MERGE_M6_LANDED { 1 } else { 0 };
/// Non-tail boundaries removed exclusively on the Stage-3 + Stage-7 decode path (495 at 48 layers:
/// 11*12 QSA + 10*36 GDN + 2 PLE + 1 embed). Keeps prefill/verify/batch_decode identities exact.
pub const STAGE3_DECODE_NON_TAIL_SAVED: u32 =
    ((BPL_QSA_PRE - ROUTER_INTERNAL_PRE) - BPL_QSA) * n_qsa_layers(48)
        + ((BPL_GDN_PRE - ROUTER_INTERNAL_PRE) - BPL_GDN) * n_gdn_layers(48)
        + (PLE_STAGES_PRE - PLE_STAGES)
        + (PRE_B_EMBED - LEAD_B_EMBED);
const _: () = assert!(BPL_DECODE >= BPL_WAVEFRONT_FLOOR && BPL_QSA >= BPL_WAVEFRONT_FLOOR,
    "below the certified wavefront floor the merged intervals have no legal barrier class");
const _: () = assert!(BPL_QSA <= BPL_DECODE_UNMERGED && BPL_GDN <= BPL_DECODE_UNMERGED,
    "the ladder cannot remove more boundaries per layer than the program has");
// ---- end THE MERGE LADDER --------------------------------------------------
/// FFN tap base: `S_HC_*` table entries 48..96 are the ffn half, so the ffn
/// taps are `HC_FFN_TAP + l` (`fused_st_hc_norm.rs` ARG PLAN).
pub const HC_FFN_TAP: u32 = 48;

static mut SH: SharedArray<f32, SH_F32, 128> = SharedArray::UNINIT;

/// Extended 24 KiB static SMEM bank (`6,144` f32 words = `24,576 B`, 128 B aligned)
/// used ONLY by multi-row entries (`verify_round`/`fused_verify`/`fused_spec_round`,
/// `fused_batch_decode`, `fused_prefill`, `fused_mixed`). Together with `SH` (`24,576 B`),
/// provides `49,152 B` (48 KiB <= `50,176 B` usable at 2 CTAs/SM = 376 CTAs on `sm_120a`),
/// while keeping `fused_decode`/`fused_compose`/`fused_draft` strictly at `24,576 B`
/// (`76 KiB/SM` L1 cache at `M=1` 100% preserved).
pub const SH_VERIFY_EXT_F32: usize = 6144;
pub const SH_WIDE_F32: usize = SH_F32 + SH_VERIFY_EXT_F32;
const _: () = assert!(
    SH_VERIFY_EXT_F32 == 6144
        && SH_WIDE_F32 == 12288
        && SH_WIDE_F32 * 4
            <= LEDGER_SMEM_PER_SM / LEDGER_CTAS_PER_SM - ARENA_SMEM_CAVEAT_PER_CTA,
    "L3: widened verify/batch SMEM (SH + SH_VERIFY_EXT = 49,152 B) must fit usable SMEM at 2 CTAs/SM"
);
static mut SH_VERIFY_EXT: SharedArray<f32, SH_VERIFY_EXT_F32, 128> = SharedArray::UNINIT;

/// Slot `3920` (`P_MOE_GATEUP + 16` = `P_GU_FLAGS`), bit 1 (`1 << 1`):
/// `0` (default) = native Tensor Core verify ON (`AKS_VERIFY_TC`),
/// `1` = `AKS_VERIFY_SIMT_0ULP=1` / `AKS_VERIFY_TC=0` exact SIMT 0-ULP verify fallback.
pub const VERIFY_SIMT_0ULP_FLAG_SLOT: usize = 3920;
pub const VERIFY_SIMT_0ULP_FLAG_BIT: u64 = 2;

#[inline(always)]
pub unsafe fn verify_simt_0ulp(args: u64) -> bool {
    if args == 0 {
        return false;
    }
    (*((args + (VERIFY_SIMT_0ULP_FLAG_SLOT as u64) * 8) as *const u64) & VERIFY_SIMT_0ULP_FLAG_BIT)
        != 0
}

#[derive(Clone, Copy)]
pub struct Ctx {
    /// Fused CTA id (blockIdx.x of the single launch).
    pub bx: usize,
    /// Lane in 0..FUSED_THREADS: threadIdx_y * 32 + threadIdx_x.
    pub tid: usize,
    /// Descriptor table base (MG_D_* slots) and weight table base (MG_W_*).
    pub dt: u64,
    pub wt: u64,
    /// Host-built u64 argument blob; stage file `sid` reads slots
    /// [sid*ARG_STRIDE, sid*ARG_STRIDE + ARG_STRIDE).
    pub args: u64,
    /// Baked per-launch scalar (layer index for single-stage oracles, else 0).
    pub aux: u64,
}

impl Ctx {
    #[inline(always)]
    pub unsafe fn sh_f32(&self, off: usize) -> *mut f32 {
        // Fence the offset so LLVM cannot precompute `SH + off` across `while l < n_layers`.
        let mut o = off as u32;
        ptx_asm!("", inout("+r") o);
        SH.as_mut_ptr().add(o as usize)
    }
    /// Extended 24 KiB static SMEM bank (`SH_VERIFY_EXT`, `off in 0..SH_VERIFY_EXT_F32 = 6144`,
    /// 128 B base alignment). Together with `sh_f32` (`SH`, `24,576 B`), gives `49,152 B` (48 KiB)
    /// total static SMEM (`<= 50,176 B` usable at 2 CTAs/SM = 376 CTAs).
    ///
    /// CONTRACT: Call ONLY on multi-row verify/batch/prefill paths — NEVER from `fused_decode`,
    /// `fused_compose`, or `fused_draft` (keep M=1 decode strictly at `24,576 B`).
    /// `SH` and `SH_VERIFY_EXT` are distinct `.shared` arrays; index each bank within `0..6144` f32.
    #[inline(always)]
    pub unsafe fn sh_ext_f32(&self, off: usize) -> *mut f32 {
        let mut o = off as u32;
        ptx_asm!("", inout("+r") o);
        SH_VERIFY_EXT.as_mut_ptr().add(o as usize)
    }
    /// Byte-offset accessor for `SH_VERIFY_EXT` (`byte_off in 0..24576`, 128 B base alignment).
    #[inline(always)]
    pub unsafe fn sh_ext_u8(&self, byte_off: usize) -> *mut u8 {
        let mut o = byte_off as u32;
        ptx_asm!("", inout("+r") o);
        (SH_VERIFY_EXT.as_mut_ptr() as *mut u8).add(o as usize)
    }
    #[inline(always)]
    pub unsafe fn a64(&self, slot: usize) -> u64 {
        *((self.args + slot as u64 * 8) as *const u64)
    }
    #[inline(always)]
    pub unsafe fn ap<T>(&self, slot: usize) -> *mut T {
        self.a64(slot) as *mut T
    }
    /// D1 — the same window slot seen through one row of a row-batched window.
    ///
    /// A verify launch runs `VERIFY_ROWS_FROZEN` candidate rows through one
    /// weight pass. The weights do not move (`cx.wt` is the pass), and the
    /// per-row operands are the same buffer at a row-strided offset, so a port
    /// that wants to amortize needs exactly one thing from this file: a way to
    /// name row `r`'s copy of a window slot. That is this accessor.
    ///
    /// It deliberately takes the stride as an argument instead of reading one
    /// from a reserved slot. Every stage window is 64 u64 slots and every port
    /// already allocates its own map inside them (CONTRACT.md "one stage per
    /// interval"); reserving a row-stride slot from here would be this file
    /// inventing occupancy inside 31 other files' windows, which is the
    /// host-vs-device blob divergence this project has already been bitten by.
    /// A port opts IN by calling this, and its own host-side blob builder
    /// (`fused_args*`) opts in by laying the buffers out at `stride_bytes`.
    #[inline(always)]
    pub unsafe fn ap_row<T>(&self, slot: usize, row: u32, stride_bytes: u64) -> *mut T {
        (self.a64(slot) + row as u64 * stride_bytes) as *mut T
    }
    /// The build self-test's body-free boundary walk, as the device sees it.
    ///
    /// `[fused_draft]` in `main.rs` launches the real draft entry against a
    /// ZEROED operand blob on purpose: it is proving the barrier arithmetic
    /// (`b!()` sites, `target = (epoch*n_bound + k)*inc`), not a round, and its
    /// whole design is that every port takes its no-op door before touching an
    /// operand. The condition-3 refusals (`ptx_asm!("trap;")` on an unfilled
    /// window) read that same zeroed blob as a served round running on garbage
    /// and kill the launch, so they need to know which launch they are in. A
    /// served launch always carries the boot-installed weight table in slot 1
    /// (`DFlash2Runtime::launch_round`'s `wt`, `dflash2_runtime.rs:2590`); the
    /// walk passes 0 there, because no drafter port reads it. That is the
    /// discriminator -- not a flag a caller can flip to make a bad round quiet,
    /// since a round with no weight arena cannot produce tokens at all.
    #[inline(always)]
    pub fn is_barrier_walk(&self) -> bool {
        let mut w = self.wt;
        unsafe {
            ptx_asm!("", inout("+l") w);
        }
        w == 0
    }
    /// W55-45 spill cut F: `ap` hands back a *generic* `*mut T` (a u64 read out
    /// of the host-built blob, `Ctx::a64`), so its address space is unknowable
    /// to the backend and every `DeviceAtomicU64::fetch_add` built on it lowers
    /// to a three-way `isspacep.local` split whose local arm is a NON-atomic
    /// `ld.local`/`add`/`st.local` emulation -- that emulation, not a register
    /// spill, is what `fused_decode`'s `__local_depot54[28]` is made of (PTX
    /// 70974..101399: 50 `st.local` + 32 `ld.local`, of which the 18 whose
    /// `inlined_at` parent is a `fused.rs` stage call -- 75610/75612, 87252/
    /// 87254, 88657/88659 (hc_down:241, instantiated 3x), 82672/82674 (gdn_multi:
    /// 313), 96638/96640 (moe_gu:541), 98431/98433 (moe_down:553) -- are exactly
    /// this pattern). Here the address is STATE-SPACE-QUALIFIED `.global`, so no
    /// local arm is generated, no emulation slot exists, and the two
    /// `fence.acq_rel.gpu` the generic lowering brackets the `atom` with stay
    /// (this returns the same old value `fetch_add(1, AcqRel)` returned).
    /// Callers are byte-for-byte equivalent: the counters `ap` yields are read
    /// out of the global arg blob and are never local addresses, so the local
    /// arm this deletes is dead code today. Costs 0 registers, 0 shared bytes,
    /// 0 named barriers, 0 boundaries -- `n_bound` 973 / draft 82 / composed
    /// 1055 / `FUSED_INC` 47 and the 3-barrier reservation (`bar.sync 0/1/2`)
    /// are untouched, so 256 threads x 2 CTAs/SM at regs=128, smem=49152 B
    /// still holds.
    #[inline(always)]
    pub unsafe fn blob_add_acq_rel(&self, ctr: *mut u64, n: u64) -> u64 {
        let old: u64;
        ptx_asm!(
            "atom.acq_rel.gpu.global.add.u64 %0, [%1], %2;",
            out("=l") old,
            in("l") ctr as *const u64 as u64,
            in("l") n,
            clobber("memory"),
        );
        old
    }
    /// N09: publish this launch's odometer through the carrier address in
    /// `aux`; the contract is the `ODO_N_BOUND` block above.
    ///
    /// ONE thread of ONE CTA, at the ENTRY TAIL — after `decode_round`
    /// returns, so every arrival of this launch has landed and `done[0]` is
    /// final at `launches * n_bound * FUSED_INC` (L5).
    ///
    /// `eph_at_entry` is the epoch value this entry loaded BEFORE its first
    /// boundary (`fused_decode` :1417, `fused_compose` :2480 — the same load
    /// that forms `base`), so `eph_at_entry + 1` is this launch's number. The
    /// `epoch` counter is deliberately NOT re-read here: `stage_sync`
    /// (`main.rs:3113-3115`) bumps it only after the done counter has already
    /// reached target, so a tail read can be one launch behind and would make
    /// the proof intermittently red for a reason that is not a bug. Nothing is
    /// invented: `eph_at_entry` is a settled device read and the +1 is this
    /// launch knowing it executed its last boundary.
    ///
    /// Ordering: the payload words are plain `.global` stores, then
    /// `membar.sys` — the PTX name for `__threadfence_system()`, and the only
    /// way a host poller can see a *set* rather than a torn mix — then the
    /// commit store. `membar.sys` is not available through
    /// `AtomicOrdering` (device scope at best), so the stores are inline PTX
    /// like `blob_add_acq_rel` above; they are `.global`-qualified for the
    /// same reason recorded there: a generic-space address invites ptxas's
    /// non-atomic `ld.local`/`st.local` emulation arm, and that emulation is
    /// a `__local_depot`, which law L11 gates.
    /// Publish the host-mapped odometer snapshot for counter bank `bank`
    /// (`COMPOSED_BANK = 0`, `PREFILL_BANK = 2`, Phase 2 `VERIFY_BANK = 5`).
    #[inline(always)]
    pub unsafe fn publish_odo(&self, done: *mut u64, eph_at_entry: u64, n_bound: u32, bank: usize) {
        if self.aux == 0 || self.is_barrier_walk() || fresh_bx() != 0 || fresh_tid() != 0 {
            return;
        }
        // Fence `n_bound: u32` inside the 1-thread epilogue so LLVM cannot hoist
        // `cvt.u64.u32` (`nb as u64`) to kernel entry and spill an 8-byte GPR pair
        // across all 48 layers (`fused_decode`, `fused_compose`, `fused_prefill`).
        let mut nb_u32 = n_bound;
        ptx_asm!("", inout("+r") nb_u32, clobber("memory"));
        let nb64 = nb_u32 as u64;
        const STAGE_STRIDE: usize = 16;
        let base = self.aux;
        let d0: u64;
        let done_bank_ptr = done.add(bank * STAGE_STRIDE);
        ptx_asm!("ld.global.u64 %0, [%1];", out("=l") d0, in("l") done_bank_ptr as u64);
        ptx_asm!("st.global.u64 [%0], %1;",
            in("l") base + (ODO_N_BOUND * 8) as u64, in("l") nb64);
        ptx_asm!("st.global.u64 [%0], %1;",
            in("l") base + (ODO_INC * 8) as u64, in("l") FUSED_INC);
        ptx_asm!("st.global.u64 [%0], %1;",
            in("l") base + (ODO_SELF * 8) as u64, in("l") base);
        ptx_asm!("st.global.u64 [%0], %1;",
            in("l") base + (ODO_LAUNCHES * 8) as u64, in("l") eph_at_entry + 1);
        ptx_asm!("membar.sys;");
        ptx_asm!("st.global.u64 [%0], %1;",
            in("l") base + (ODO_DONE0 * 8) as u64, in("l") d0);
    }
    /// Block-wide barrier for a stage running with fewer than 256 threads.
    /// `n` must be a multiple of 32 and every one of those threads must reach it.
    /// This is named barrier 0, the id every stage shares by default.
    #[inline(always)]
    pub unsafe fn sync_n(&self, n: u32) {
        ptx_asm!("bar.sync 0, %0;", in("r") n);
    }
    /// `sync_n` on an EXPLICIT named barrier, for the second (or third) partial
    /// barrier inside ONE grid interval. CONTRACT.md admits two shapes per
    /// interval: all partial barriers share ONE (id, count), or each sub-body
    /// takes its own id with a full-CTA convergence between sub-bodies — the
    /// latter is what this is for (e.g. `fused_st_moe_shdown`'s 128-thread
    /// rendezvous, which shares the router's interval with [B]/[C]'s 256-wide
    /// `thread::sync_threads()`; both on id 0 is the early-release case the
    /// contract names, so that stage takes `sync_n_id::<1>(128)` instead).
    ///
    /// ASSERT-BAR — `ID` is a const generic bounded by `BarId<ID>:
    /// LegalBarrierId`, whose impls are exactly {0, 1}
    /// (`MAX_STAGE_BARRIER_ID`); asking for anything else, 2 included, is a
    /// BUILD ERROR at the request site, not a hang. The arms below for 3..=7 are
    /// therefore unreachable dead code, kept only so that a ceiling widened by
    /// re-deriving L4 is a two-line change (impl + `MAX_STAGE_BARRIER_ID`). The ceiling is residency, not naming: an
    /// SM owns 16 named barriers and ptxas reserves `highest_id + 1` of them
    /// for EVERY CTA, so `CTAs/SM <= 16/(highest_id+1)`; a stage taking
    /// 8..=14 would price the 256-thread production kernel at 1 CTA/SM and the
    /// folded grid barrier — which needs the whole grid co-resident — would
    /// hang exactly as wave 2's id 15 measured (188 of 752 CTAs arrived,
    /// `done[0]` frozen at 23). Id 2 is `GRID_BARRIER_ID`, `stage_sync`'s own
    /// `bar.sync 2`, and is not a stage resource. A type bound rather than a
    /// `const _: assert!` (a nested const item cannot see a parameter) or an
    /// inline `const { assert! }` (only const-evaluated at codegen, so the host
    /// check passes it): the bound fails `cargo check` AND the kernel build.
    /// PTX wants the barrier NAME as an immediate, so each arm bakes its own
    /// literal and `#[inline(always)]` folds a call to the single
    /// `bar.sync <ID>, n;` it selects. Every request site passes a const
    /// (`shdown`'s `BAR_ID`), so the call form is `sync_n_id::<ID>(n)` and a
    /// rescan of the tree must grep `sync_n_id`, not `sync_n_id(`.
    #[inline(always)]
    pub unsafe fn sync_n_id<const ID: u32>(&self, n: u32)
    where BarId<ID>: LegalBarrierId {
        match ID {
            0 => self.sync_n(n),
            1 => { ptx_asm!("bar.sync 1, %0;", in("r") n); }
            // 2 == GRID_BARRIER_ID (the lead's): no impl, no arm, on purpose.
            3 => { ptx_asm!("bar.sync 3, %0;", in("r") n); }
            4 => { ptx_asm!("bar.sync 4, %0;", in("r") n); }
            5 => { ptx_asm!("bar.sync 5, %0;", in("r") n); }
            6 => { ptx_asm!("bar.sync 6, %0;", in("r") n); }
            7 => { ptx_asm!("bar.sync 7, %0;", in("r") n); }
            // Reachable only as an unimplemented `BarId<ID>`: 8..=14, 2 and
            // >= 15 are rejected by the bound before this match is built.
            _ => {}
        }
    }
}

const _: () = assert!(FUSED_TX == 32);

#[inline(always)]
unsafe fn fresh_bx() -> usize {
    let bx: u32;
    ptx_asm!("mov.u32 %0, %%ctaid.x;", out("=r") bx);
    bx as usize
}

#[inline(always)]
unsafe fn fresh_tid() -> usize {
    let tid: u32;
    ptx_asm!(
        "{ .reg .u32 %%tx, %%ty; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %0, %%ty, 32, %%tx; }",
        out("=r") tid
    );
    tid as usize
}

/// Stage-7E gated GPU `%globaltimer` stage profiler (`SPEC_FLAG_STAGE_TIMER = 1 << 7`):
/// - Executes ONLY on `bx == 0 && tid == 0` when `!barrier_walk` (`wt != 0`) and
///   `(args[W94_SPEC_MODE_FLAGS] & SPEC_FLAG_STAGE_TIMER) != 0`.
/// - All address arithmetic (`args + 48528`, `dt + 672`, `dp + 7424000`) is scoped inside ONE
///   label-free `ptx_asm!` block so `ptxas` Global CSE never hoists timer pointers across stages
///   (`0 B` spill, `0` `call.uni`, `0` fast-path `clobber("memory")`).
/// - Slots:
///   `255`: initialize cursors `[22]` (draft sub) and `[23]` (main) to `%globaltimer`;
///   `10`: increment `timer[10]` (`rounds_counted += 1`) without advancing cursors;
///   `11 | 12`: accumulate `t - timer[22]` into `timer[slot]` and update `timer[22] = t`;
///   `0..=9`: accumulate `t - timer[23]` into `timer[slot]` and update `timer[23] = t`.
#[inline(always)]
pub(crate) unsafe fn stimer_mark(dt: u64, wt: u64, args: u64, slot: u32) {
    // Gate on `bx == 0 && tid == 0` FIRST and perturb `(dt, wt, args)` by `%tid.x` (`== 0` here)
    // so `ptxas` NEVER hoists/spills a kernel-wide uniform `(wt==0||dt==0||args==0)` predicate
    // (`[R1+0x50]` / `[R1+0x19c]`, 9-11 reloads across `fused_verify` & `fused_spec_round`).
    if fresh_bx() == 0 && fresh_tid() == 0 {
        let dt_l: u64;
        let wt_l: u64;
        let args_l: u64;
        ptx_asm!(
            "{ .reg .u32 %%tx; .reg .u64 %%tx64; mov.u32 %%tx, %%tid.x; cvt.u64.u32 %%tx64, %%tx; \
               add.u64 %0, %3, %%tx64; add.u64 %1, %4, %%tx64; add.u64 %2, %5, %%tx64; }",
            out("=l") dt_l,
            out("=l") wt_l,
            out("=l") args_l,
            in("l") dt,
            in("l") wt,
            in("l") args,
            clobber("memory"),
        );
        if wt_l == 0 || dt_l == 0 || args_l == 0 {
            return;
        }
        const FLAGS_OFF: u64 = (super::fused_draft::W94_SPEC_MODE_FLAGS as u64) * 8;
        const DP_OFF: u64 = (super::MG_D_DENSE_PART as u64) * 8;
        const TIMER_OFF: u64 = super::fused_draft::STAGE_TIMER_OFF_BYTES;
        const _: () = assert!(
            FLAGS_OFF == 48_528
                && DP_OFF == 672
                && TIMER_OFF == 7_424_000
                && super::fused_draft::SPEC_FLAG_STAGE_TIMER == 128
        );
        let flag_on: u32;
        ptx_asm!(
            "{ .reg .u64 %%fa, %%fl; .reg .pred %%p1; \
               add.u64 %%fa, %1, 48528; \
               ld.global.u64 %%fl, [%%fa]; \
               and.b64 %%fl, %%fl, 128; \
               setp.ne.u64 %%p1, %%fl, 0; \
               selp.u32 %0, 1, 0, %%p1; }",
            out("=r") flag_on,
            in("l") args_l,
        );
        if flag_on != 0 {
            let dp: u64;
            ptx_asm!(
                "{ .reg .u64 %%da; \
                   add.u64 %%da, %1, 672; \
                   ld.global.u64 %0, [%%da]; }",
                out("=l") dp,
                in("l") dt_l,
            );
            if dp != 0 {
                let base_out = dp + TIMER_OFF;
                let t: u64;
                ptx_asm!("mov.u64 %0, %%globaltimer;", out("=l") t);
                if slot == 255 {
                    let p22 = base_out + 22 * 8;
                    let p23 = base_out + 23 * 8;
                    ptx_asm!(
                        "st.relaxed.gpu.global.u64 [%0], %2; st.relaxed.gpu.global.u64 [%1], %2;",
                        in("l") p22,
                        in("l") p23,
                        in("l") t,
                        clobber("memory"),
                    );
                } else if slot == 254 {
                    let p22 = base_out + 22 * 8;
                    ptx_asm!(
                        "st.relaxed.gpu.global.u64 [%0], %1;",
                        in("l") p22,
                        in("l") t,
                        clobber("memory"),
                    );
                } else if slot == 10 {
                    let p10 = base_out + 10 * 8;
                    ptx_asm!(
                        "{ .reg .u64 %%c; \
                           ld.relaxed.gpu.global.u64 %%c, [%0]; \
                           add.u64 %%c, %%c, 1; \
                           st.relaxed.gpu.global.u64 [%0], %%c; }",
                        in("l") p10,
                        clobber("memory"),
                    );
                } else {
                    let cur_off: u64 = if (11..=21).contains(&slot) || slot == 25 {
                        22 * 8
                    } else {
                        23 * 8
                    };
                    let cur_p = base_out + cur_off;
                    let slot_p = base_out + (slot as u64) * 8;
                    ptx_asm!(
                        "{ .reg .u64 %%prev, %%dt, %%acc; \
                           ld.relaxed.gpu.global.u64 %%prev, [%0]; \
                           sub.u64 %%dt, %2, %%prev; \
                           ld.relaxed.gpu.global.u64 %%acc, [%1]; \
                           add.u64 %%acc, %%acc, %%dt; \
                           st.relaxed.gpu.global.u64 [%1], %%acc; \
                           st.relaxed.gpu.global.u64 [%0], %2; }",
                        in("l") cur_p,
                        in("l") slot_p,
                        in("l") t,
                        clobber("memory"),
                    );
                }
            }
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn stimer_mark_moe(dt: u64, wt: u64, args: u64, phase: u32) {
    let bx = fresh_bx();
    let is0 = phase != 2 && bx == 0;
    let is296 = bx == 296;
    if (is0 || is296) && fresh_tid() == 0 {
        let dt_l: u64;
        let wt_l: u64;
        let args_l: u64;
        ptx_asm!(
            "{ .reg .u32 %%tx; .reg .u64 %%tx64; mov.u32 %%tx, %%tid.x; cvt.u64.u32 %%tx64, %%tx; \
               add.u64 %0, %3, %%tx64; add.u64 %1, %4, %%tx64; add.u64 %2, %5, %%tx64; }",
            out("=l") dt_l,
            out("=l") wt_l,
            out("=l") args_l,
            in("l") dt,
            in("l") wt,
            in("l") args,
            clobber("memory"),
        );
        if wt_l == 0 || dt_l == 0 || args_l == 0 {
            return;
        }
        const TIMER_OFF: u64 = super::fused_draft::STAGE_TIMER_OFF_BYTES;
        let flag_on: u32;
        ptx_asm!(
            "{ .reg .u64 %%fa, %%fl; .reg .pred %%p1; \
               add.u64 %%fa, %1, 48528; \
               ld.global.u64 %%fl, [%%fa]; \
               and.b64 %%fl, %%fl, 128; \
               setp.ne.u64 %%p1, %%fl, 0; \
               selp.u32 %0, 1, 0, %%p1; }",
            out("=r") flag_on,
            in("l") args_l,
        );
        if flag_on != 0 {
            let dp: u64;
            ptx_asm!(
                "{ .reg .u64 %%da; \
                   add.u64 %%da, %1, 672; \
                   ld.global.u64 %0, [%%da]; }",
                out("=l") dp,
                in("l") dt_l,
            );
            if dp != 0 {
                let base_out = dp + TIMER_OFF;
                let t: u64;
                ptx_asm!("mov.u64 %0, %%globaltimer;", out("=l") t);
                if phase == 0 {
                    if is0 {
                        let p23 = base_out + 23 * 8;
                        let p24 = base_out + 24 * 8;
                        let p22 = base_out + 22 * 8;
                        ptx_asm!(
                            "{ .reg .u64 %%prev, %%dt, %%acc; \
                               ld.relaxed.gpu.global.u64 %%prev, [%0]; \
                               sub.u64 %%dt, %3, %%prev; \
                               ld.relaxed.gpu.global.u64 %%acc, [%1]; \
                               add.u64 %%acc, %%acc, %%dt; \
                               st.relaxed.gpu.global.u64 [%1], %%acc; \
                               st.relaxed.gpu.global.u64 [%2], %3; }",
                            in("l") p23,
                            in("l") p24,
                            in("l") p22,
                            in("l") t,
                            clobber("memory"),
                        );
                    } else {
                        let p30 = base_out + 30 * 8;
                        ptx_asm!(
                            "st.relaxed.gpu.global.u64 [%0], %1;",
                            in("l") p30,
                            in("l") t,
                            clobber("memory"),
                        );
                    }
                } else {
                    let (cur_slot, acc_slot): (u64, u64) = if is0 {
                        let s = if phase == 1 {
                            19
                        } else if phase == 3 {
                            20
                        } else {
                            21
                        };
                        (22, s)
                    } else {
                        let s = if phase == 1 {
                            26
                        } else if phase == 2 {
                            27
                        } else if phase == 3 {
                            28
                        } else {
                            29
                        };
                        (30, s)
                    };
                    let cur_p = base_out + cur_slot * 8;
                    let slot_p = base_out + acc_slot * 8;
                    ptx_asm!(
                        "{ .reg .u64 %%prev, %%dt, %%acc; \
                           ld.relaxed.gpu.global.u64 %%prev, [%0]; \
                           sub.u64 %%dt, %2, %%prev; \
                           ld.relaxed.gpu.global.u64 %%acc, [%1]; \
                           add.u64 %%acc, %%acc, %%dt; \
                           st.relaxed.gpu.global.u64 [%1], %%acc; \
                           st.relaxed.gpu.global.u64 [%0], %2; }",
                        in("l") cur_p,
                        in("l") slot_p,
                        in("l") t,
                        clobber("memory"),
                    );
                }
            }
        }
    }
}

/// One device-ordered stage: a device fn plus its label for profile output.
#[inline(always)]
pub unsafe fn stage_enter(cx: &Ctx, l: u32) -> (Ctx, u32) {
    let mut dt = cx.dt;
    let mut wt = cx.wt;
    let mut args = cx.args;
    let mut aux = cx.aux;
    let mut layer = l;
    let bx_u: u32;
    let tid_u: u32;
    ptx_asm!(
        "{ .reg .u32 %%tx, %%ty; mov.u32 %5, %%ctaid.x; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %6, %%ty, 32, %%tx; }",
        inout("+l") dt,
        inout("+l") wt,
        inout("+l") args,
        inout("+l") aux,
        inout("+r") layer,
        out("=r") bx_u,
        out("=r") tid_u,
        clobber("memory"),
    );
    (
        Ctx {
            bx: bx_u as usize,
            tid: tid_u as usize,
            dt,
            wt,
            args,
            aux,
        },
        layer,
    )
}

#[inline(always)]
pub unsafe fn stage_cx(cx: &Ctx) -> Ctx {
    let (scx, _) = stage_enter(cx, 0);
    scx
}

/// Tag-distinct `stage_cx` variant using `%ctaid.{y,z}` (`== 0` on all 1D `(N, 1, 1)` grids)
/// so `ptxas` Global CSE cannot merge `SR_CTAID.X` from `PART_OFF_VISIT` barrier checks
/// (`0x06a1e0` / `0x114220` in `fused_compose`) into a CFG PHI spilled to `[R1]` across
/// `decode_round` `embed` / `HEAD_TAP` / `run_s7_tail_sample_preloaded`.
#[inline(always)]
unsafe fn stage_cx_no_cse<const TAG: u8>(cx: &Ctx) -> Ctx {
    let mut dt = cx.dt;
    let mut wt = cx.wt;
    let mut args = cx.args;
    let mut aux = cx.aux;
    let bx_u: u32;
    let tid_u: u32;
    match TAG {
        0 => ptx_asm!(
            "{ .reg .u32 %%tx, %%ty, %%bx, %%z; mov.u32 %%bx, %%ctaid.x; mov.u32 %%z, %%ctaid.y; add.u32 %4, %%bx, %%z; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %5, %%ty, 32, %%tx; }",
            inout("+l") dt,
            inout("+l") wt,
            inout("+l") args,
            inout("+l") aux,
            out("=r") bx_u,
            out("=r") tid_u,
            clobber("memory"),
        ),
        1 => ptx_asm!(
            "{ .reg .u32 %%tx, %%ty, %%bx, %%z; mov.u32 %%bx, %%ctaid.x; mov.u32 %%z, %%ctaid.z; add.u32 %4, %%bx, %%z; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %5, %%ty, 32, %%tx; }",
            inout("+l") dt,
            inout("+l") wt,
            inout("+l") args,
            inout("+l") aux,
            out("=r") bx_u,
            out("=r") tid_u,
            clobber("memory"),
        ),
        2 => ptx_asm!(
            "{ .reg .u32 %%tx, %%ty, %%bx, %%z; mov.u32 %%bx, %%ctaid.x; mov.u32 %%z, %%ctaid.y; sub.u32 %4, %%bx, %%z; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %5, %%ty, 32, %%tx; }",
            inout("+l") dt,
            inout("+l") wt,
            inout("+l") args,
            inout("+l") aux,
            out("=r") bx_u,
            out("=r") tid_u,
            clobber("memory"),
        ),
        _ => ptx_asm!(
            "{ .reg .u32 %%tx, %%ty, %%bx, %%z; mov.u32 %%bx, %%ctaid.x; mov.u32 %%z, %%ctaid.z; sub.u32 %4, %%bx, %%z; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %5, %%ty, 32, %%tx; }",
            inout("+l") dt,
            inout("+l") wt,
            inout("+l") args,
            inout("+l") aux,
            out("=r") bx_u,
            out("=r") tid_u,
            clobber("memory"),
        ),
    }
    Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt,
        wt,
        args,
        aux,
    }
}

/// Stream-K-aligned L2 weight prefetch (`L2-M2b`): each CTA prefetches 4 KB
/// (`8 warps x 512 B`) at its own proportional Stream-K offset inside `total_bytes`,
/// rather than crowding CTAs `0..375` into the first `1.54 MB`.
#[inline(always)]
pub unsafe fn prefetch_wt_slot_wide_bytes(
    cx: &Ctx,
    layer: u32,
    wt_slot: usize,
    total_bytes: u64,
) {
    let (cx, layer) = stage_enter(cx, layer);
    if cx.wt == 0 || cx.is_barrier_walk() || (cx.tid & 31) != 0 {
        return;
    }
    let wt = cx.wt as *const u64;
    let p = *wt.add(layer as usize * super::MG_W_STRIDE + wt_slot);
    if p != 0 {
        let cta_off = (((cx.bx as u64) * total_bytes) / FUSED_CTAS as u64) & !255u64;
        let off = cta_off + (((cx.tid as u32) >> 5) as u64) * 512;
        if off + 512 <= total_bytes {
            super::prefetch_wt_l2_4x((p as *const u8).add(off as usize));
        }
    }
}

/// Verify-only `hc_down` L2 prefetcher aligned with the active MXFP8 (`hc_down_tc_map_cta_mx_slab4`
/// / `hc_down_tc_map_cta_mx::<false>`) or BF16 (`hc_down_tc_map_cta::<false>`) mapper, plus
/// `40 KB` `hc_norm` weight warm on CTAs `0..4`; delegates to `prefetch_hc_down_4slab` when
/// `AKS_VERIFY_SIMT_0ULP=1` is active; leaves `fused_decode`/`fused_batch_decode` untouched.
#[inline(always)]
pub unsafe fn prefetch_verify_hc_down(cx: &Ctx, layer: u32, wt_slot: usize) {
    if verify_simt_0ulp(cx.args) {
        prefetch_hc_down_4slab(cx, layer, wt_slot);
        return;
    }
    let (cx, layer) = stage_enter(cx, layer);
    let tid_u = cx.tid as u32;
    let bx_u = cx.bx as u32;
    if cx.wt == 0 || cx.is_barrier_walk() || FUSED_CTAS != 376 {
        return;
    }
    if bx_u < 4 && tid_u < 80 {
        let norm_slot = if wt_slot == super::MG_W_HCF_DOWN {
            super::MG_W_HCF_NORM
        } else {
            super::MG_W_HCA_NORM
        };
        let np = *(cx.wt as *const u64).add(layer as usize * super::MG_W_STRIDE + norm_slot);
        if np != 0 {
            super::prefetch_wt_l2(
                (np as *const u8).add((bx_u as usize) * 10_240 + (tid_u as usize) * 128),
            );
        }
    }
    if (tid_u & 3) != 0 {
        return;
    }
    let tap = if wt_slot == super::MG_W_HCF_DOWN {
        HC_FFN_TAP + layer
    } else {
        layer
    };
    let (mx_dw, mx_ds) = super::fused_st_hc_down::hc_down_mx_ptrs(cx.args, tap);
    if !mx_dw.is_null() {
        let wy = tid_u >> 5;
        let rr = (tid_u & 31) >> 2;
        if super::fused_st_hc_down::hc_down_mx_slab4_enabled(cx.args, tap) {
            let (_, _, mt, _, _, c_start, c_end) =
                super::fused_st_hc_down::hc_down_tc_map_cta_mx_slab4(bx_u);
            let c0 = c_start + wy;
            if c0 < c_end {
                let w_row0 = mx_dw.add(((mt * 16 + rr) as usize) * 10_240 + ((c0 as usize) << 7));
                ptx_asm!("prefetch.global.L2 [%0];", in("l") w_row0);
                ptx_asm!("prefetch.global.L2 [%0];", in("l") w_row0.add(8 * 10_240));
                let sc_row0 = mx_ds.add(((mt * 16 + rr) as usize) * 320 + ((c0 as usize) << 2));
                ptx_asm!("prefetch.global.L2 [%0];", in("l") sc_row0);
                ptx_asm!("prefetch.global.L2 [%0];", in("l") sc_row0.add(8 * 320));
            }
        } else {
            let (active, mt, _, _, c_start, c_end) =
                super::fused_st_hc_down::hc_down_tc_map_cta_mx_s7c(bx_u);
            if active {
                let c0 = c_start + wy;
                if c0 < c_end {
                    let w_row0 =
                        mx_dw.add(((mt * 16 + rr) as usize) * 10_240 + ((c0 as usize) << 7));
                    ptx_asm!("prefetch.global.L2 [%0];", in("l") w_row0);
                    ptx_asm!("prefetch.global.L2 [%0];", in("l") w_row0.add(8 * 10_240));
                    let sc_row0 = mx_ds.add(((mt * 16 + rr) as usize) * 320 + ((c0 as usize) << 2));
                    ptx_asm!("prefetch.global.L2 [%0];", in("l") sc_row0);
                    ptx_asm!("prefetch.global.L2 [%0];", in("l") sc_row0.add(8 * 320));
                }
            } else {
                super::fused_st_hc_down::prefetch_hc_up_cta_l2(cx.args, bx_u, tid_u, tap);
            }
        }
    }
}

/// Verify-only `HEAD_TAP` native MXFP8 `hc_down` L2 prefetcher aligned with
/// `hc_down_tc_map_cta_mx::<true>`, plus `40 KB` `MG_D_HCH_NORM` warm on CTAs `0..4`.
/// Uses `ctaid.y`-tagged `bx` and `fresh_tid()` so raw `Ctx { bx: 0, tid: 0 }` callers in
/// `verify_round` warm all `200` active CTAs cleanly with `0` live GPRs across the barrier.
#[inline(always)]
pub unsafe fn prefetch_verify_dt_hc_down(cx: &Ctx, dt_slot: usize) {
    if verify_simt_0ulp(cx.args) {
        prefetch_dt_hc_down_4slab(cx, dt_slot);
        return;
    }
    if cx.dt == 0 || cx.is_barrier_walk() || FUSED_CTAS != 376 {
        return;
    }
    let bx_u: u32;
    let tid_u: u32;
    ptx_asm!(
        "{ .reg .u32 %%bx, %%y, %%tx, %%ty; \
           mov.u32 %%bx, %%ctaid.x; mov.u32 %%y, %%ctaid.y; add.u32 %0, %%bx, %%y; \
           mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %1, %%ty, 32, %%tx; }",
        out("=r") bx_u,
        out("=r") tid_u,
        clobber("memory"),
    );
    if bx_u >= 200 {
        ptx_asm!("", clobber("memory"));
        return;
    }
    let dt = cx.dt as *const u64;
    if bx_u < 4 && tid_u < 80 {
        let np = *dt.add(super::MG_D_HCH_NORM);
        if np != 0 {
            super::prefetch_wt_l2(
                (np as *const u8).add((bx_u as usize) * 10_240 + (tid_u as usize) * 128),
            );
        }
    }
    if (tid_u & 3) != 0 {
        ptx_asm!("", clobber("memory"));
        return;
    }
    if dt_slot == super::MG_D_HCH_DOWN {
        let (mx_dw, mx_ds) =
            super::fused_st_hc_down::hc_down_mx_ptrs(cx.args, super::fused_st_hc_down::HEAD_TAP);
        if !mx_dw.is_null() {
            let (mt, _, _, c_start, c_end) =
                super::fused_st_hc_down::hc_down_tc_map_cta_mx::<true>(bx_u);
            let wy = tid_u >> 5;
            let rr = (tid_u & 31) >> 2;
            let c0 = c_start + wy;
            if c0 < c_end {
                let w_row0 = mx_dw.add(((mt * 16 + rr) as usize) * 10_240 + ((c0 as usize) << 7));
                ptx_asm!("prefetch.global.L2 [%0];", in("l") w_row0);
                ptx_asm!("prefetch.global.L2 [%0];", in("l") w_row0.add(8 * 10_240));
                let sc_row0 = mx_ds.add(((mt * 16 + rr) as usize) * 320 + ((c0 as usize) << 2));
                ptx_asm!("prefetch.global.L2 [%0];", in("l") sc_row0);
                ptx_asm!("prefetch.global.L2 [%0];", in("l") sc_row0.add(8 * 320));
            }
        }
    }
    ptx_asm!("", clobber("memory"));
}

/// Native MXFP8 L2 prefetch for `hc_down` (`[320, 10240]` E4M3 = `3,276,800 B`),
/// plus `40 KB` `hc_norm` weight warm on CTAs `0..4`.
#[inline(always)]
pub unsafe fn prefetch_hc_down_4slab(cx: &Ctx, layer: u32, wt_slot: usize) {
    let (cx, layer) = stage_enter(cx, layer);
    if cx.wt == 0 || cx.is_barrier_walk() {
        return;
    }
    let wt = cx.wt as *const u64;
    let b = layer as usize * super::MG_W_STRIDE;
    if cx.bx < 4 && cx.tid < 80 {
        let norm_slot = if wt_slot == super::MG_W_HCF_DOWN {
            super::MG_W_HCF_NORM
        } else {
            super::MG_W_HCA_NORM
        };
        let np = *wt.add(b + norm_slot);
        if np != 0 {
            super::prefetch_wt_l2((np as *const u8).add(cx.bx * 10_240 + cx.tid * 128));
        }
    }
    if (cx.tid & 31) != 0 {
        return;
    }
    let p = *wt.add(b + wt_slot);
    if p == 0 {
        return;
    }
    let warp = ((cx.tid as u32) >> 5) as u64;
    const TOTAL_MXFP8: u64 = 3_276_800;
    let cta_off = (((cx.bx as u64) * TOTAL_MXFP8) / FUSED_CTAS as u64) & !255u64;
    let off = cta_off + warp * 512;
    if off + 512 <= TOTAL_MXFP8 {
        super::prefetch_wt_l2_4x((p as *const u8).add(off as usize));
    }
}

/// Native MXFP8 L2 prefetch for descriptor-backed `HEAD_TAP` `hc_down`
/// (`dt[MG_D_HCH_DOWN]`, `3,276,800 B` E4M3) + `40 KB` `MG_D_HCH_NORM` on CTAs `0..4`.
#[inline(always)]
pub unsafe fn prefetch_dt_hc_down_4slab(cx: &Ctx, dt_slot: usize) {
    if cx.dt == 0 || cx.is_barrier_walk() {
        return;
    }
    let bx_u32: u32;
    let tx: u32;
    let ty_u32: u32;
    ptx_asm!(
        "{ .reg .u32 %%bx, %%y; \
           mov.u32 %%bx, %%ctaid.x; mov.u32 %%y, %%ctaid.y; add.u32 %0, %%bx, %%y; \
           mov.u32 %1, %%tid.x; mov.u32 %2, %%tid.y; }",
        out("=r") bx_u32,
        out("=r") tx,
        out("=r") ty_u32,
        clobber("memory"),
    );
    let dt = cx.dt as *const u64;
    let tid_u = ty_u32 * 32 + tx;
    if bx_u32 < 4 && tid_u < 80 {
        let np = *dt.add(super::MG_D_HCH_NORM);
        if np != 0 {
            super::prefetch_wt_l2(
                (np as *const u8).add((bx_u32 as usize) * 10_240 + (tid_u as usize) * 128),
            );
        }
    }
    if tx != 0 {
        ptx_asm!("", clobber("memory"));
        return;
    }
    let p = *dt.add(dt_slot);
    if p == 0 {
        ptx_asm!("", clobber("memory"));
        return;
    }
    let bx_u = bx_u32 as u64;
    let warp = ty_u32 as u64;
    const TOTAL_MXFP8: u64 = 3_276_800;
    let cta_off = ((bx_u * TOTAL_MXFP8) / FUSED_CTAS as u64) & !255u64;
    let off = cta_off + warp * 512;
    if off + 512 <= TOTAL_MXFP8 {
        super::prefetch_wt_l2_4x((p as *const u8).add(off as usize));
    }
    ptx_asm!("", clobber("memory"));
}

/// Zero-GPR Wave-0 L2 prefetcher for Layer-1 PLE `ple_key` (`52.43 MB`, `dt[MG_D_PLE_KEYW]`) +
/// `ple_value` (`13.11 MB`, `dt[MG_D_PLE_VALW]`), issued inside the Layer-0 closing MoE barrier
/// wait (`l_next == 1`) in `verify_round`, `decode_round`, and `batch_decode_round`.
/// Matches the exact `bx < 76` (`ple_value`) / `76..376` (`ple_key` 4 streams) warp row partition
/// of `run_s7_f2_ple_decode` and `run_s7c_f2_ple_verify`, warming `2048 B/warp` (`6.02 MB` grid-wide).
#[inline(always)]
pub unsafe fn prefetch_ple_key_val_wave0(cx: &Ctx) {
    if cx.dt == 0 || cx.is_barrier_walk() || FUSED_CTAS != 376 {
        return;
    }
    let bx_u: u32;
    let lane: u32;
    let wid: u32;
    ptx_asm!(
        "{ .reg .u32 %%bx, %%y; \
           mov.u32 %%bx, %%ctaid.x; mov.u32 %%y, %%ctaid.y; add.u32 %0, %%bx, %%y; \
           mov.u32 %1, %%tid.x; mov.u32 %2, %%tid.y; }",
        out("=r") bx_u,
        out("=r") lane,
        out("=r") wid,
        clobber("memory"),
    );
    if bx_u >= 376 || (lane & 3) != 0 {
        ptx_asm!("", clobber("memory"));
        return;
    }
    let dt = cx.dt as *const u64;
    let (w_mat, r0, r1) = if bx_u < 76 {
        let p = *dt.add(super::MG_D_PLE_VALW);
        (p, (bx_u * 2_560) / 76, ((bx_u + 1) * 2_560) / 76)
    } else {
        let p = *dt.add(super::MG_D_PLE_KEYW);
        let k_idx = bx_u - 76;
        let stream = k_idx / 75;
        let loc = k_idx - stream * 75;
        let (s0, s1) = if loc < 65 {
            let b0 = loc * 34;
            (b0, b0 + 34)
        } else {
            let b0 = 2_210 + (loc - 65) * 35;
            (b0, b0 + 35)
        };
        let base = if p != 0 {
            p + (stream as u64) * (2_560 * 5_120)
        } else {
            0
        };
        (base, s0, s1)
    };
    if w_mat != 0 {
        let n_rows = r1 - r0;
        let wr0 = r0 + (wid * n_rows) / 8;
        let w_row0 = (w_mat as *const u8).add((wr0 as usize) * 5_120 + (lane as usize) * 32);
        ptx_asm!("prefetch.global.L2 [%0];", in("l") w_row0);
        ptx_asm!("prefetch.global.L2 [%0];", in("l") w_row0.add(5_120));
    }
    ptx_asm!("", clobber("memory"));
}

/// Zero-GPR Wave-0 L2 prefetcher for the Stage-7C post-head accepted-block commit window
/// (`[bv_arrive!(0), bv_wait!(6, n_layers, 2)]` in `verify_round`).
/// Only prefetches head-immutable buffers written before `run_s7c_verify_head` (never reads
/// `VGDN_ACCEPT_META`):
/// 1. `gdn_hist::run_commit_accepted` (`bx < 360`, `tid < 32`): `VGDN_HIST_POOL[gg][1..2]` and
///    `VGDN_QKV_BASE[gg][0]` (`4 KB/CTA` per row).
/// 2. `gdn_step::run_commit_accepted` (`bx < 376`, `tid < 128`): Layer-0 `VGDN_GDN_POOL[0]`
///    Wave-0 state tiles (`128 rows x 64 B = 8 KB/CTA = 3.01 MB` grid-wide).
#[inline(always)]
pub unsafe fn prefetch_verify_commit_wave0(cx: &Ctx) {
    if cx.args == 0 || cx.is_barrier_walk() || FUSED_CTAS != 376 {
        return;
    }
    let mut args_u = cx.args;
    let bx_u: u32;
    let tid_u: u32;
    ptx_asm!(
        "{ .reg .u32 %%bx, %%y, %%tx, %%ty; \
           mov.u32 %%bx, %%ctaid.x; mov.u32 %%y, %%ctaid.y; add.u32 %0, %%bx, %%y; \
           mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %1, %%ty, 32, %%tx; }",
        out("=r") bx_u,
        out("=r") tid_u,
        inout("+l") args_u,
        clobber("memory"),
    );
    if bx_u >= 376 || tid_u >= 128 {
        ptx_asm!("", clobber("memory"));
        return;
    }
    if bx_u < 360 && tid_u < 32 {
        let gg = (bx_u / 10) as u64;
        let ox = (bx_u - (gg as u32) * 10) as usize;
        let line_off = ox * 4_096 + (tid_u as usize) * 128;
        let hist_pool = super::arg_u64(args_u, VGDN_HIST_POOL);
        if hist_pool != 0 {
            let h = (hist_pool + gg * (3 * 10_240 * 4)) as *const u8;
            ptx_asm!("prefetch.global.L2 [%0];", in("l") h.add(40_960 + line_off));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") h.add(81_920 + line_off));
        }
        let v_qkv_base = super::arg_u64(args_u, VGDN_QKV_BASE);
        let v_qkv_stride = super::arg_u64(args_u, VGDN_QKV_STRIDE);
        if v_qkv_base != 0 && v_qkv_stride >= 10_240 {
            let qkv0 = (v_qkv_base + gg * v_qkv_stride * 4) as *const u8;
            ptx_asm!("prefetch.global.L2 [%0];", in("l") qkv0.add(line_off));
        }
    }
    if super::arg_u64(args_u, VGDN_PENDING_CTRL) == 0 {
        let gdn_pool = super::arg_u64(args_u, VGDN_GDN_POOL);
        if gdn_pool != 0 {
            let h = (bx_u >> 3) as usize;
            let cg = (bx_u & 7) as usize;
            let s_ptr = (gdn_pool as *const u8).add(h * 32_768 + (tid_u as usize) * 256 + cg * 32);
            ptx_asm!("prefetch.global.L2 [%0];", in("l") s_ptr);
        }
    }
    ptx_asm!("", clobber("memory"));
}

/// Zero-GPR `120 KB` L2 prefetcher for `ple_gate` norm weights (`MG_D_PLE_NK/NQ/NC`, `3 x 40 KB`)
/// on CTAs `0..12`, `tid < 80` (`0` work on CTAs `12..375`).
#[inline(always)]
pub unsafe fn prefetch_dt_ple_gate_norms(cx: &Ctx) {
    if cx.dt == 0 || cx.is_barrier_walk() {
        return;
    }
    let bx_u: u32;
    let tid_u: u32;
    ptx_asm!(
        "{ .reg .u32 %%bx, %%y, %%tx, %%ty; \
           mov.u32 %%bx, %%ctaid.x; mov.u32 %%y, %%ctaid.y; add.u32 %0, %%bx, %%y; \
           mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %1, %%ty, 32, %%tx; }",
        out("=r") bx_u,
        out("=r") tid_u,
        clobber("memory"),
    );
    if bx_u < 12 && tid_u < 80 {
        let which = bx_u >> 2;
        let stream = (bx_u & 3) as usize;
        let slot = if which == 0 {
            super::MG_D_PLE_NK
        } else if which == 1 {
            super::MG_D_PLE_NQ
        } else {
            super::MG_D_PLE_NC
        };
        let p = *(cx.dt as *const u64).add(slot);
        if p != 0 {
            super::prefetch_wt_l2(
                (p as *const u8).add(stream * 10_240 + (tid_u as usize) * 128),
            );
        }
    }
    ptx_asm!("", clobber("memory"));
}

/// Zero-GPR Wave-0 L2 prefetcher for `batch_decode_round` `gdn_step::run_batched`:
/// warms `MG_W_GDN_NORM/ALOG/DTB` on CTA `0` Warp `0` plus `1.54 MB` (`4 KB/CTA`) of
/// Layer-`g` GDN recurrent state spread across ALL active multi-spec groups (`BATCH_MODE_MULTI_SPEC`)
/// or active decode rows (`0..m_dec`) instead of only `meta[0]`.
#[inline(always)]
pub unsafe fn prefetch_batch_gdn_step_wave0(cx: &Ctx, layer: u32) {
    let (cx, layer) = stage_enter(cx, layer);
    if cx.args == 0 || cx.wt == 0 || cx.is_barrier_walk() || (cx.tid & 31) != 0 {
        return;
    }
    let warp = (cx.tid as u32) >> 5;
    if cx.bx == 0 && warp == 0 {
        let wt = cx.wt as *const u64;
        let b = layer as usize * super::MG_W_STRIDE;
        let pn = *wt.add(b + super::MG_W_GDN_NORM);
        if pn != 0 {
            super::prefetch_wt_l2_4x(pn as *const u8);
        }
        let pa = *wt.add(b + super::MG_W_GDN_ALOG);
        if pa != 0 {
            super::prefetch_wt_l2(pa as *const u8);
        }
        let pb = *wt.add(b + super::MG_W_GDN_DTB);
        if pb != 0 {
            super::prefetch_wt_l2(pb as *const u8);
        }
    }
    let meta_base = super::arg_u64(cx.args, B_ROW_META_PTR);
    if meta_base != 0 {
        let bx_u = cx.bx as u32;
        let mode_flags = super::arg_u64(cx.args, B_MODE_FLAGS);
        let (meta_row, slot_in_grp) = if (mode_flags & BATCH_MODE_MULTI_SPEC) != 0 {
            let ctrl_ptr = super::arg_u64(cx.args, B_SPEC_CTRL_PTR);
            if ctrl_ptr != 0 {
                let ng = *(ctrl_ptr as *const u32);
                if ng >= 1 && ng <= 8 {
                    let g_idx = bx_u % ng;
                    let rs = *((ctrl_ptr + 0x08 + (g_idx as u64)) as *const u8) as u32;
                    if rs < BATCH_MAX_ROWS {
                        (rs, bx_u / ng)
                    } else {
                        (0u32, bx_u)
                    }
                } else {
                    (0u32, bx_u)
                }
            } else {
                (0u32, bx_u)
            }
        } else {
            let m_dec_raw = super::arg_u64(cx.args, B_NUM_DECODE_ROWS) as u32;
            let m_aux = (cx.aux & 0x1F) as u32;
            let n_act = if m_dec_raw >= 1 && m_dec_raw <= BATCH_MAX_ROWS {
                m_dec_raw
            } else if m_aux >= 1 && m_aux <= BATCH_MAX_ROWS {
                m_aux
            } else {
                1u32
            };
            (bx_u % n_act, bx_u / n_act)
        };
        let state_p = *((meta_base + (meta_row as u64) * 64) as *const u64);
        if state_p != 0 {
            let l = layer;
            let g = l - if l >= 3 { (l + 1) / 4 } else { 0 };
            let p = state_p + (g as u64) * (786_432 * 2);
            let off = (slot_in_grp * 8 + warp) * 256;
            let ptr = (p as *const u8).add(off as usize);
            ptx_asm!("prefetch.global.L2 [%0]; prefetch.global.L2 [%0 + 128];", in("l") ptr);
        }
    }
    ptx_asm!("", clobber("memory"));
}

/// Zero-GPR Wave-0 L2 prefetcher for `prefill_round` `P_GDN_STEP`: warms `MG_W_GDN_NORM` on
/// CTA `0` Warp `0` plus `1.54 MB` (`4 KB/CTA`) of Layer-`g` GDN recurrent state (`P_GDN_STEP + 3`).
#[inline(always)]
pub unsafe fn prefetch_pre_gdn_step_wave0(cx: &Ctx, layer: u32) {
    let (cx, layer) = stage_enter(cx, layer);
    if cx.args == 0 || cx.wt == 0 || cx.is_barrier_walk() || (cx.tid & 31) != 0 {
        return;
    }
    let warp = (cx.tid as u32) >> 5;
    if cx.bx == 0 && warp == 0 {
        let wt = cx.wt as *const u64;
        let b = layer as usize * super::MG_W_STRIDE;
        let pn = *wt.add(b + super::MG_W_GDN_NORM);
        if pn != 0 {
            super::prefetch_wt_l2_4x(pn as *const u8);
        }
    }
    let state_base = super::arg_u64(cx.args, P_GDN_STEP as usize * ARG_STRIDE + 3);
    if state_base != 0 {
        let l = layer;
        let g = l - if l >= 3 { (l + 1) / 4 } else { 0 };
        let p = state_base + (g as u64) * (786_432 * 2);
        let off = ((cx.bx as u32) * 8 + warp) * 256;
        let ptr = (p as *const u8).add(off as usize);
        ptx_asm!("prefetch.global.L2 [%0]; prefetch.global.L2 [%0 + 128];", in("l") ptr);
    }
    ptx_asm!("", clobber("memory"));
}

/// Zero-GPR L2 prefetcher for `prefill_round` `out_proj` (`MG_W_QSA_O` / `MG_W_GDN_OUT`),
/// dynamically selecting MXFP8 (`15.73 MB`) vs NVFP4 (`7.86 MB`) bounds via `MG_W_TRUNK_MXFP8`.
#[inline(always)]
pub unsafe fn prefetch_pre_out_proj_wide(cx: &Ctx, layer: u32, wt_slot: usize) {
    let (cx, layer) = stage_enter(cx, layer);
    if cx.wt == 0 || cx.is_barrier_walk() || (cx.tid & 31) != 0 {
        return;
    }
    let wt = cx.wt as *const u64;
    let b = layer as usize * super::MG_W_STRIDE;
    let p = *wt.add(b + wt_slot);
    if p != 0 {
        let total = if *wt.add(b + super::MG_W_TRUNK_MXFP8) != 0 {
            15_728_640u64
        } else {
            7_864_320u64
        };
        let cta_off = (((cx.bx as u64) * total) / FUSED_CTAS as u64) & !255u64;
        let off = cta_off + (((cx.tid as u32) >> 5) as u64) * 512;
        if off + 512 <= total {
            super::prefetch_wt_l2_4x((p as *const u8).add(off as usize));
        }
    }
}

/// Zero-GPR L2 prefetcher for `prefill_round` `P_MOE_GU` + `P_MOE_SHDOWN` (`bp_arrive!` after
/// `P_MOE_ROUTER + P_QUANT_SHARED`): reads `P_MOE_ROUTER + 8` (`P_SLOT`, globally visible after
/// router Boundary 1) to warm active experts' `MG_W_T0C` / `MG_W_T1C` (warps `0..6`) plus
/// `MG_W_SHD_W` shared-expert down weights (warps `6..8`).
#[inline(always)]
pub unsafe fn prefetch_pre_active_expert_wide(cx: &Ctx, layer: u32) {
    let (cx, layer) = stage_enter(cx, layer);
    if cx.wt == 0 || cx.args == 0 || cx.is_barrier_walk() || (cx.tid & 31) != 0 {
        return;
    }
    let wt = cx.wt as *const u64;
    let b = layer as usize * super::MG_W_STRIDE;
    let warp = (cx.tid as u32) >> 5;
    if warp >= 6 {
        let p_shd = *wt.add(b + super::MG_W_SHD_W);
        if p_shd != 0 {
            let total = 1_638_400u64;
            let cta_off = (((cx.bx as u64) * total) / FUSED_CTAS as u64) & !255u64;
            let off = cta_off + ((warp - 6) as u64) * 512;
            if off + 512 <= total {
                super::prefetch_wt_l2_4x((p_shd as *const u8).add(off as usize));
            }
        }
        return;
    }
    let slot_ptr = *((cx.args as *const u64).add(P_MOE_ROUTER as usize * ARG_STRIDE + 8)) as *const i32;
    let rows = *((cx.args as *const u64).add(P_MOE_ROUTER as usize * ARG_STRIDE + 14)) as u32;
    if !slot_ptr.is_null() && rows > 0 && rows <= PRE_W_MAX {
        let n_sel = rows * 10;
        let idx = (cx.bx as u32) % n_sel;
        let exp = *slot_ptr.add(idx as usize) as u32;
        if exp < 512 {
            let slot = if (warp & 1) == 0 {
                super::MG_W_T0C
            } else {
                super::MG_W_T1C
            };
            let p = *wt.add(b + slot);
            if p != 0 {
                let tile = (cx.bx as u32) % 40;
                let sub4 = warp >> 1; // 0..3
                let off = (exp as usize) * 819_200 + (tile as usize) * 2048 + (sub4 as usize) * 512;
                super::prefetch_wt_l2_4x((p as *const u8).add(off));
            }
        }
    }
}

/// Zero-GPR L2 prefetcher for `prefill_round` `P_MOE_DOWN` (`bp_arrive!` after `P_MOE_GU +
/// P_MOE_SHDOWN`): reads globally visible `P_MOE_ROUTER` `P_NG` / `P_GS` (`TileDesc` in Wide-`W`
/// mode or `i32` expert IDs in narrow mode) to warm active experts' `MG_W_T2C` tiles.
#[inline(always)]
pub unsafe fn prefetch_pre_active_expert_wide_down(cx: &Ctx, layer: u32) {
    let (cx, layer) = stage_enter(cx, layer);
    if cx.wt == 0 || cx.args == 0 || cx.is_barrier_walk() || (cx.tid & 31) != 0 {
        return;
    }
    let wt = cx.wt as *const u64;
    let p = *wt.add(layer as usize * super::MG_W_STRIDE + super::MG_W_T2C);
    if p == 0 {
        return;
    }
    let rbase = P_MOE_ROUTER as usize * ARG_STRIDE;
    let gs_ptr = *((cx.args as *const u64).add(rbase + 21));
    let ng_ptr = *((cx.args as *const u64).add(rbase + 22)) as *const i32;
    let mode_flags = *((cx.args as *const u64).add(rbase + 24));
    if gs_ptr != 0 && !ng_ptr.is_null() {
        let ng = (*ng_ptr) as u32;
        if ng > 0 && ng <= 1024 {
            let tile_i = (cx.bx as u32) % ng;
            let exp = if (mode_flags & 1) != 0 {
                (*(gs_ptr as *const super::fused_st_moe_router::TileDesc).add(tile_i as usize))
                    .expert as u32
            } else {
                *(gs_ptr as *const i32).add(tile_i as usize) as u32
            };
            if exp < 512 {
                let warp = (cx.tid as u32) >> 5;
                let row0 = ((cx.bx as u32) * 2_560) / FUSED_CTAS as u32;
                let col8 = row0 >> 3;
                let tile = (col8 >> 3) * 10 + warp;
                let sub8 = col8 & 7;
                let off =
                    (exp as usize) * 819_200 + (tile as usize) * 2048 + (sub8 as usize) * 256;
                super::prefetch_wt_l2_4x((p as *const u8).add(off));
            }
        }
    }
}

/// Stage-2 L2 prefetch for `hc_up` (`6,553,600 B` BF16 or `3,276,800 B` MXFP8).
#[inline(always)]
pub unsafe fn prefetch_hc_up_wide(cx: &Ctx, layer: u32, wt_slot: usize) {
    let tx: u32;
    ptx_asm!("mov.u32 %0, %%tid.x;", out("=r") tx, clobber("memory"));
    if tx != 0 {
        return;
    }
    let wt_u: u64;
    let bx_u: u32;
    let ty_u: u32;
    let mut layer_l = layer;
    ptx_asm!(
        "{ .reg .u32 %%z; .reg .u64 %%z64; mov.u32 %%z, %%ctaid.y; cvt.u64.u32 %%z64, %%z; \
           add.u64 %0, %4, %%z64; mov.u32 %1, %%ctaid.x; add.u32 %1, %1, %%z; mov.u32 %2, %%tid.y; }",
        out("=l") wt_u,
        out("=r") bx_u,
        out("=r") ty_u,
        inout("+r") layer_l,
        in("l") cx.wt,
        clobber("memory"),
    );
    if wt_u == 0 {
        return;
    }
    let wt = wt_u as *const u64;
    let b = layer_l as usize * super::MG_W_STRIDE;
    let p = *wt.add(b + wt_slot);
    if p != 0 {
        const TOTAL_MXFP8: u64 = 3_276_800;
        let cta_off = (((bx_u as u64) * TOTAL_MXFP8) / FUSED_CTAS as u64) & !255u64;
        let off = cta_off + (ty_u as u64) * 512;
        if off + 512 <= TOTAL_MXFP8 {
            super::prefetch_wt_l2_4x((p as *const u8).add(off as usize));
        }
    }
    ptx_asm!("", clobber("memory"));
}

/// Stage-2 exact 2-row-pair opening L2 prefetch for `gdn_multi` (`8,240` pairs across `QKV`/`Z`/`A`).
/// Isolates `wt` and `bx` behind `%tid.x == 0` + `%ctaid.y` perturbation so `ptxas` Global CSE never
/// spills `[+360/+368]` into `gdn_multi` inside `fused_mixed`.
#[inline(always)]
pub unsafe fn prefetch_gdn_multi_wide(cx: &Ctx, layer: u32) {
    let tx: u32;
    ptx_asm!("mov.u32 %0, %%tid.x;", out("=r") tx, clobber("memory"));
    if tx != 0 {
        return;
    }
    let wt_u: u64;
    let bx_u: u32;
    let ty_u: u32;
    let mut layer_l = layer;
    ptx_asm!(
        "{ .reg .u32 %%z; .reg .u64 %%z64; mov.u32 %%z, %%ctaid.y; cvt.u64.u32 %%z64, %%z; \
           add.u64 %0, %4, %%z64; mov.u32 %1, %%ctaid.x; add.u32 %1, %1, %%z; mov.u32 %2, %%tid.y; }",
        out("=l") wt_u,
        out("=r") bx_u,
        out("=r") ty_u,
        inout("+r") layer_l,
        in("l") cx.wt,
        clobber("memory"),
    );
    if wt_u == 0 {
        return;
    }
    let wt = wt_u as *const u64;
    let b = layer_l as usize * super::MG_W_STRIDE;
    let row_bytes = if *wt.add(b + super::MG_W_TRUNK_MXFP8) != 0 {
        2_560u64
    } else {
        1_280u64
    };
    let pair_s = ((bx_u as u64) * 8_240) / FUSED_CTAS as u64;
    let (slot, row_off, n_rows) = if pair_s < 5_120 {
        (super::MG_W_GDN_QKV, pair_s * 2, 10_240u64)
    } else if pair_s < 8_192 {
        (super::MG_W_GDN_Z, (pair_s - 5_120) * 2, 6_144u64)
    } else {
        (super::MG_W_GDN_A, 0u64, 48u64)
    };
    let total = n_rows * row_bytes;
    let p = *wt.add(b + slot);
    let off = row_off * row_bytes + (ty_u as u64) * 512;
    if p != 0 && off + 512 <= total {
        super::prefetch_wt_l2_4x((p as *const u8).add(off as usize));
    }
    ptx_asm!("", clobber("memory"));
}

/// Stage-2 exact 2-row-pair opening L2 prefetch for `qsa_q`+`kv` (`6,656` pairs across `Q`/`K`/`V`).
/// Isolates `wt` and `bx` behind `%tid.x == 0` + `%ctaid.z` perturbation so `ptxas` Global CSE never
/// spills `[+360/+368]` into `qsa_q` inside `fused_mixed`.
#[inline(always)]
pub unsafe fn prefetch_qsa_qkv_wide(cx: &Ctx, layer: u32) {
    let tx: u32;
    ptx_asm!("mov.u32 %0, %%tid.x;", out("=r") tx, clobber("memory"));
    if tx != 0 {
        return;
    }
    let wt_u: u64;
    let bx_u: u32;
    let ty_u: u32;
    let mut layer_l = layer;
    ptx_asm!(
        "{ .reg .u32 %%z; .reg .u64 %%z64; mov.u32 %%z, %%ctaid.z; cvt.u64.u32 %%z64, %%z; \
           add.u64 %0, %4, %%z64; mov.u32 %1, %%ctaid.x; add.u32 %1, %1, %%z; mov.u32 %2, %%tid.y; }",
        out("=l") wt_u,
        out("=r") bx_u,
        out("=r") ty_u,
        inout("+r") layer_l,
        in("l") cx.wt,
        clobber("memory"),
    );
    if wt_u == 0 {
        return;
    }
    let wt = wt_u as *const u64;
    let b = layer_l as usize * super::MG_W_STRIDE;
    let row_bytes = if *wt.add(b + super::MG_W_TRUNK_MXFP8) != 0 {
        2_560u64
    } else {
        1_280u64
    };
    let pair_s = ((bx_u as u64) * 6_656) / FUSED_CTAS as u64;
    let (slot, row_off, n_rows) = if pair_s < 6_144 {
        (super::MG_W_QSA_Q, pair_s * 2, 12_288u64)
    } else if pair_s < 6_400 {
        (super::MG_W_QSA_K, (pair_s - 6_144) * 2, 512u64)
    } else {
        (super::MG_W_QSA_V, (pair_s - 6_400) * 2, 512u64)
    };
    let total = n_rows * row_bytes;
    let p = *wt.add(b + slot);
    let off = row_off * row_bytes + (ty_u as u64) * 512;
    if p != 0 && off + 512 <= total {
        super::prefetch_wt_l2_4x((p as *const u8).add(off as usize));
    }
    ptx_asm!("", clobber("memory"));
}

/// Stage-2 wave-0 exact slice L2 prefetch for `moe_gateup` (`router` / `sh_scalar` / `sh_gate`).
#[inline(always)]
pub unsafe fn prefetch_moe_gateup_wide(cx: &Ctx, layer: u32) {
    let (cx, layer) = stage_enter(cx, layer);
    if cx.wt == 0 || cx.is_barrier_walk() || (cx.tid & 31) != 0 {
        return;
    }
    let warp = (cx.tid as u32) >> 5;
    let vw0 = (warp as usize * FUSED_CTAS + cx.bx) * 2;
    let (slot, off, total) = if vw0 < 5_120 {
        (super::MG_W_ROUTER, (vw0 as u64) * 512, 2_621_440u64)
    } else if vw0 >= 5_130 {
        (
            super::MG_W_SHG_W,
            ((vw0 - 5_130) as u64) * 512,
            1_638_400u64,
        )
    } else {
        (
            super::MG_W_SHSCALAR,
            ((vw0 - 5_120) as u64) * 512,
            5_120u64,
        )
    };
    let wt = cx.wt as *const u64;
    let p = *wt.add(layer as usize * super::MG_W_STRIDE + slot);
    if p != 0 && off + 512 <= total {
        super::prefetch_wt_l2_4x((p as *const u8).add(off as usize));
    }
}

/// Stage-2 `40 KB` (`4 x 10 KB`) L2 prefetch of upcoming `hc_norm` weights (`bx < 4`, `tid < 80`)
/// hidden inside the preceding `out_proj` / `moe_down` barrier (`0` work on CTAs `4..375`).
#[inline(always)]
pub unsafe fn prefetch_hc_norm_40k(cx: &Ctx, layer: u32, wt_slot: usize) {
    let (cx, layer) = stage_enter(cx, layer);
    if cx.wt == 0 || cx.is_barrier_walk() || cx.bx >= 4 || cx.tid >= 80 {
        return;
    }
    let wt = cx.wt as *const u64;
    let p = *wt.add(layer as usize * super::MG_W_STRIDE + wt_slot);
    if p != 0 {
        super::prefetch_wt_l2((p as *const u8).add(cx.bx * 10_240 + cx.tid * 128));
    }
}

/// Stream-K-aligned L2 descriptor-tensor prefetch (`L2-M2b`, e.g. `MG_D_LMHEAD`).
#[inline(always)]
pub unsafe fn prefetch_dt_slot_wide_bytes(cx: &Ctx, dt_slot: usize, total_bytes: u64) {
    let tx: u32;
    ptx_asm!("mov.u32 %0, %%tid.x;", out("=r") tx, clobber("memory"));
    if cx.dt == 0 || cx.is_barrier_walk() || tx != 0 {
        return;
    }
    let dt = cx.dt as *const u64;
    let p = *dt.add(dt_slot);
    if p != 0 {
        let bx_u: u32;
        let ty_u: u32;
        ptx_asm!(
            "mov.u32 %0, %%ctaid.x; mov.u32 %1, %%tid.y;",
            out("=r") bx_u,
            out("=r") ty_u,
        );
        let cta_off = (((bx_u as u64) * total_bytes) / FUSED_CTAS as u64) & !255u64;
        let off = cta_off + (ty_u as u64) * 512;
        if off + 512 <= total_bytes {
            super::prefetch_wt_l2_4x((p as *const u8).add(off as usize));
        }
    }
    ptx_asm!("", clobber("memory"));
}

#[inline(always)]
pub unsafe fn prefetch_wt_slot(cx: &Ctx, layer: u32, wt_slot: usize) {
    let tx: u32;
    ptx_asm!("mov.u32 %0, %%tid.x;", out("=r") tx, clobber("memory"));
    if tx != 0 {
        return;
    }
    let wt_u: u64;
    let bx_u: u32;
    let ty_u: u32;
    let mut layer_l = layer;
    ptx_asm!(
        "{ .reg .u32 %%z; .reg .u64 %%z64; mov.u32 %%z, %%ctaid.y; cvt.u64.u32 %%z64, %%z; \
           add.u64 %0, %4, %%z64; mov.u32 %1, %%ctaid.x; add.u32 %1, %1, %%z; mov.u32 %2, %%tid.y; }",
        out("=l") wt_u,
        out("=r") bx_u,
        out("=r") ty_u,
        inout("+r") layer_l,
        in("l") cx.wt,
        clobber("memory"),
    );
    if wt_u == 0 {
        return;
    }
    let wt = wt_u as *const u64;
    let p = *wt.add(layer_l as usize * super::MG_W_STRIDE + wt_slot);
    if p != 0 {
        let off = (bx_u * 8 + ty_u) * 128;
        super::prefetch_wt_l2((p as *const u8).add(off as usize));
    }
    ptx_asm!("", clobber("memory"));
}

#[inline(always)]
pub unsafe fn prefetch_dt_slot(cx: &Ctx, dt_slot: usize) {
    let tx: u32;
    ptx_asm!("mov.u32 %0, %%tid.x;", out("=r") tx, clobber("memory"));
    if tx != 0 {
        return;
    }
    let dt_u: u64;
    let wt_u: u64;
    let bx_u: u32;
    let ty_u: u32;
    ptx_asm!(
        "{ .reg .u32 %%z; .reg .u64 %%z64; mov.u32 %%z, %%ctaid.y; cvt.u64.u32 %%z64, %%z; \
           add.u64 %0, %4, %%z64; add.u64 %1, %5, %%z64; mov.u32 %2, %%ctaid.x; add.u32 %2, %2, %%z; mov.u32 %3, %%tid.y; }",
        out("=l") dt_u,
        out("=l") wt_u,
        out("=r") bx_u,
        out("=r") ty_u,
        in("l") cx.dt,
        in("l") cx.wt,
        clobber("memory"),
    );
    if dt_u == 0 || wt_u == 0 {
        return;
    }
    let dt = dt_u as *const u64;
    let p = *dt.add(dt_slot);
    if p != 0 {
        let off = (bx_u * 8 + ty_u) * 128;
        super::prefetch_wt_l2((p as *const u8).add(off as usize));
    }
    ptx_asm!("", clobber("memory"));
}

/// Layer-stage ids (per-layer program order). Each id owns args slots
/// [SID*ARG_STRIDE, SID*ARG_STRIDE+ARG_STRIDE) in the host args blob.
pub const S_EMBED: u32 = 0;
pub const S_HC_NORM: u32 = 1;
pub const S_HC_DOWN: u32 = 2;
pub const S_HC_UP: u32 = 3;
pub const S_COMBINE: u32 = 4;
pub const S_QKV: u32 = 5;      // gdn_multi_gemv (GDN layers)
pub const S_GDN_CONV: u32 = 6;
pub const S_GDN_HIST: u32 = 7;
pub const S_GDN_L2: u32 = 8;
pub const S_GDN_STEP: u32 = 9;
pub const S_QSA_Q: u32 = 10;
pub const S_QSA_KV: u32 = 11;
pub const S_QSA_PREP: u32 = 12;
pub const S_ATTN_PART: u32 = 13;
pub const S_ATTN_MERGE: u32 = 14;
pub const S_OUT_PROJ: u32 = 15;
pub const S_MOE_ROUTER: u32 = 16;
pub const S_MOE_GU: u32 = 17;
pub const S_MOE_DOWN: u32 = 18;
pub const S_HEAD: u32 = 19;
pub const S_SAMPLE: u32 = 20;
pub const S_PLE_GATHER: u32 = 21;
pub const S_PLE_KEY: u32 = 22;
pub const S_PLE_VALUE: u32 = 23;
pub const S_PLE_GATE: u32 = 24;
pub const S_PLE_CONV: u32 = 25;
/// Shared-expert down GEMV (`gemv_nvfp4_row4`, (2560,1)x128), FFN half:
/// `d_sh_m -> d_sh_out`, consumed by S_MOE_DOWN. Wired as a BARRIER-FREE tail
/// of the router's interval (+17), so it costs no boundary; its 64-slot window
/// is [26*64, 26*64+64) = [1664, 1728).
pub const S_MOE_SHDOWN: u32 = 26;
/// Head tail: norm, down (ksplit+reduce+silu), up, collapse-mean.
/// S_HEAD (19) is the dead full-vocab logits kernel; serving has none.
pub const S_HEAD_NORM: u32 = 27;
pub const S_HEAD_DOWN: u32 = 28;
pub const S_HEAD_UP: u32 = 29;
pub const S_HEAD_COLLAPSE: u32 = 30;
const _: () = assert!(
    S_COMBINE == 4 && S_HEAD == 19 && S_HEAD_NORM == 27
        && S_HEAD_DOWN == 28 && S_HEAD_UP == 29 && S_HEAD_COLLAPSE == 30
);
/// `lm_head_reduce` (argmax over the per-block maxima into d_token).
pub const S_LM_REDUCE: u32 = 31;
/// `f_hc_combine` (40x256): the megakernel's residual mix, which is NOT the
/// 1024-thread combine+norm body of S_COMBINE (eager oracle only).
pub const S_COMBINE_MEGA: u32 = 32;
/// `f_silu_scale` (2,1)x256 between the head down and up GEMVs.
pub const S_SILU_SCALE: u32 = 33;
/// `f_collapse` (10,1)x256, the head-tap mean into `d_cur`.
pub const S_COLLAPSE: u32 = 34;
/// `router_sh_gateup` (1153,1)x128: shared gate/up + router logits, its own
/// interval (+14) ahead of the router's [A1] `router_topk10`.
pub const S_MOE_GATEUP: u32 = 35;
/// `quantize_a4_shared` (40,1)x4: the NVFP4 act quant of `d_cur` into
/// `d_a4`/`d_asc` that S_MOE_GU consumes. The new base id of CONTRACT.md,
/// wired as a BARRIER-FREE tail of the router's interval: id 36 owns slots
/// [36*64, 36*64+64) = [2304, 2368) and costs no boundary.
pub const S_QUANT_SHARED: u32 = 36;
/// Highest BASE stage id + 1 (base ids are 0..S_MAX-1, slots
/// [0, S_MAX*ARG_STRIDE) = [0, 2368)). The blob is NOT this size: it is
/// `BLOB_WORDS` = `D_MAX * ARG_STRIDE` = 6144 u64, because the drafter ids sit
/// above the base ones in the same allocation.
pub const S_MAX: u32 = 37;
/// Drafter (DFlash2) stage ids start here: one id per `kernels/dflash2.rs`
/// entry that the wired round launches (wave C takes 64..87 for its 24 ports),
/// so a base id and a drafter id can never address the same 64-slot window.
/// Ids S_MAX..D_BASE (37..63) are deliberately unallocated headroom.
pub const D_BASE: u32 = 64;
/// Upper bound on stage ids, i.e. the size the ONE blob is frozen at:
/// `D_MAX * ARG_STRIDE` = 96 * 64 = 6144 u64 = 48 KB. Fixed now so the drafter
/// waves never resize it (CONTRACT.md).
pub const D_MAX: u32 = 96;

// ==== THE PREFILL BAND: ids [S_MAX, D_BASE) = [37, 64) (WAVE11-P1, PF01) =====
/// WAVE11-P1 PF01 — the prefill band's stage ids, declared here and nowhere
/// else, in the same ONE-MAP-AUTHORITY shape as the `D_*` table below: the host
/// (`crates/engine/src/fused_args.rs`, PF02) mirrors these numbers, so a stage
/// file that types its own `37` is a window collision waiting to happen. Cite
/// `super::fused::P_QKV`, never the integer.
///
/// These are the operand windows of `fused_prefill` / `prefill_round`, the
/// `PRE_W`-row sibling program of `fused_decode`. Every id is the wide twin of
/// the BASE id named in its comment, and each window is the same
/// `[SID*ARG_STRIDE, SID*ARG_STRIDE + ARG_STRIDE)` = 64 u64 slots a `run` reads
/// at m=1 — a `run_pre` reads its `PRE_W`-row form there instead
/// (`cx.a64(P_<NAME> * ARG_STRIDE + off)`), which is why the band needs no new
/// device bytes and no wider window.
///
/// The band is exactly the headroom `:1050` declares in prose
/// (`S_MAX..D_BASE` = 37..63): 27 windows x 64 = 1,728 u64 inside the frozen
/// `BLOB_WORDS = D_MAX * ARG_STRIDE` = 6,144. `S_MAX`, `D_BASE`, `D_MAX` and the
/// blob size do NOT move, and the drafter id map's blob assert still holds.
/// There is deliberately NO head/sample/lm-reduce id: the chunk lane does not
/// sample (BRIEF 2.4) — the last row of the last chunk hands off to
/// `site=token0_head`, which is R5 non-removable and unchanged.
pub const P_EMBED: u32 = 37;       // twin of S_EMBED (0), PRE_W token rows
pub const P_PLE_GATHER: u32 = 38;  // twin of S_PLE_GATHER (21); layer 1 only
pub const P_PLE_KEY: u32 = 39;     // twin of S_PLE_KEY (22)
pub const P_PLE_VALUE: u32 = 40;   // twin of S_PLE_VALUE (23)
pub const P_PLE_GATE: u32 = 41;    // twin of S_PLE_GATE (24)
pub const P_PLE_CONV: u32 = 42;    // twin of S_PLE_CONV (25)
pub const P_QKV: u32 = 43;         // twin of S_QKV (5): gdn_multi, w rows
pub const P_GDN_CONV: u32 = 44;    // twin of S_GDN_CONV (6)
pub const P_GDN_HIST: u32 = 45;    // twin of S_GDN_HIST (7)
pub const P_GDN_L2: u32 = 46;      // twin of S_GDN_L2 (8)
pub const P_GDN_STEP: u32 = 47;    // twin of S_GDN_STEP (9)
pub const P_QSA_Q: u32 = 48;       // twin of S_QSA_Q (10)
pub const P_QSA_KV: u32 = 49;      // twin of S_QSA_KV (11)
pub const P_QSA_PREP: u32 = 50;    // twin of S_QSA_PREP (12), K8V4 only
pub const P_ATTN_PART: u32 = 51;   // twin of S_ATTN_PART (13): w rows, ONE prefix read
pub const P_ATTN_MERGE: u32 = 52;  // twin of S_ATTN_MERGE (14)
pub const P_OUT_PROJ: u32 = 53;    // twin of S_OUT_PROJ (15): GDN and QSA legs share it
pub const P_HC_NORM: u32 = 54;     // twin of S_HC_NORM (1); attn tap l, ffn tap HC_FFN_TAP+l
pub const P_HC_DOWN: u32 = 55;     // twin of S_HC_DOWN (2)
pub const P_HC_UP: u32 = 56;       // twin of S_HC_UP (3)
pub const P_COMBINE: u32 = 57;     // twin of S_COMBINE_MEGA (32), NOT the eager S_COMBINE (4)
pub const P_MOE_ROUTER: u32 = 58;  // twin of S_MOE_ROUTER (16); internals stay inside
pub const P_MOE_GU: u32 = 59;      // twin of S_MOE_GU (17)
pub const P_MOE_DOWN: u32 = 60;    // twin of S_MOE_DOWN (18)
pub const P_MOE_GATEUP: u32 = 61;  // twin of S_MOE_GATEUP (35)
pub const P_QUANT_SHARED: u32 = 62; // twin of S_QUANT_SHARED (36): barrier-free tail
pub const P_MOE_SHDOWN: u32 = 63;  // twin of S_MOE_SHDOWN (26): barrier-free tail
/// Band extremes, so the discipline asserts below read the map instead of
/// remembering a pair of numbers. `P_FIRST == S_MAX` and `P_LAST + 1 == D_BASE`:
/// the band consumes the headroom exactly, from both ends.
pub const P_FIRST: u32 = P_EMBED;
pub const P_LAST: u32 = P_MOE_SHDOWN;
/// Windows in the band: 27. Any 28th need shares its parent's window with
/// declared word claims (the id-16 overlap convention), never a new id.
pub const P_WINDOWS: u32 = P_LAST - P_FIRST + 1;
/// Words the band occupies in the ONE blob: [2368, 4096).
pub const P_BAND_WORDS: usize = P_WINDOWS as usize * ARG_STRIDE;

const _: () = assert!(P_FIRST >= S_MAX && P_LAST < D_BASE,
    "the prefill band must sit inside the headroom [S_MAX, D_BASE) it is carved from: a \
     P_ id below S_MAX collides with a base window, one at or above D_BASE collides with \
     the drafter's (WAVE11-P1 BRIEF 2.4)");
const _: () = assert!(P_WINDOWS == 27 && P_BAND_WORDS == 1728
    && P_BAND_WORDS == (D_BASE - S_MAX) as usize * ARG_STRIDE,
    "27 windows x 64 slots = 1,728 u64: the band IS the declared headroom, no bigger and \
     no smaller, so BLOB_WORDS stays 6,144 and D_MAX stays 96");

/// Rows one `fused_prefill` launch executes. ONE width, padded (BRIEF 2.3): a
/// tail chunk of 3 tokens runs the same 16-row program with rows 3..=15 masked,
/// and a masked row still hits every boundary. The mask is an operand inside
/// each `P_*` window (PF02 installs it), never a control-flow skip: a launch
/// that executed fewer boundaries than `n_bound` never turns the epoch and
/// hangs at 376 resident CTAs, invisible to a bit diff. `n_bound_prefill` does
/// not read this const — width is not a boundary.
pub const PRE_W: u32 = 16;
/// Legacy fixed prefill width alias (`16`).
pub const PRE_W_LEGACY: u32 = 16;
/// Maximum Wide-`W` prefill chunk width (`WIDE_W_ABI_CONTRACT.md` §2.1).
pub const PRE_W_MAX: u32 = 2048;
/// The `done`/`grp` counter site a prefill launch arrives on: its OWN line,
/// beside the base site (`COMPOSED_BANK` = 0) and the standalone draft line
/// (`fused_draft::DRAFT_BANK` = 1). BRIEF 2.2 settles prefill as its own launch
/// on its own bank rather than a row-count operand inside `fused_compose`, and
/// that is what keeps `n_rows_composed()` at 1 and the 973/82/1055 bill frozen.
/// `stage_sync` turns this argument into the address `done[stage * STAGE_STRIDE]`:
/// sharing a bank with the composed step would let two launches advance one
/// `done` and move the epoch mid-step (L5).
pub const PREFILL_BANK: usize = 2;

const _: () = assert!(PRE_W == 16,
    "one width, padded: 16 is AKS_CHUNK and it sits exactly on the `bt > 16` gate in \
     native_engine.rs's prefill dispatch; raising it is a wave of its own, not a constant");
const _: () = assert!(PREFILL_BANK != COMPOSED_BANK
    && PREFILL_BANK != super::fused_draft::DRAFT_BANK,
    "a prefill chunk and a composed step (or a standalone draft round) may not share one \
     epoch odometer — bank 2 is the prefill line, `base = epoch * n_bound` is an odometer \
     only while every launch of a bank carries the same `n_bound`");

/// Phase 2 multi-row speculative verify width (`VERIFY_W = 8`, matching `VERIFY_ROWS_MAX`
/// and `DFlash2Config::block_size = 8`).
pub const VERIFY_W: u32 = 8;
/// Dedicated software grid-barrier counter bank for `fused_verify` / `fused_verify_barrier`.
pub const VERIFY_BANK: usize = 5;
/// Inline target-layer tap capture (`[5, 15, 25, 35, 45]`) runs zero-barrier before `hc_norm`.
pub const VERIFY_TAP_STAGES: u32 = 0;
/// Verify epilogue legacy commit boundaries: 1 = `verify_accept_walk`, 2 = `gdn_hist::run_commit_accepted`,
/// 3 = `gdn_step::run_commit_accepted`.
pub const VERIFY_COMMIT_STAGES: u32 = 3;
/// Stage-7C verify PLE block (`1` when `STAGE7C_VERIFY_PLE_LANDED`, else `PLE_STAGES_PRE = 3`).
pub const PLE_STAGES_VER: u32 = if STAGE7C_VERIFY_PLE_LANDED { 1 } else { PLE_STAGES_PRE };
pub const VER_HC_ATTN: u32 = if STAGE7C_VERIFY_HC_LANDED { 1 } else { 3 };
pub const VER_QSA_ARM: u32 = if STAGE7C_VERIFY_QSA_LANDED {
    0
} else if MERGE_M23_LANDED {
    4
} else {
    5
};
pub const VER_GDN_ARM: u32 = if STAGE7C_VERIFY_GDN_LANDED {
    0
} else if MERGE_GDN_CONV_L2 {
    3
} else if MERGE_M23_LANDED {
    4
} else {
    5
};
pub const VER_POST_ATTN: u32 = if MERGE_M6_LANDED { 1 } else { 2 };
pub const VER_HC_FFN: u32 = if STAGE7C_VERIFY_HC_LANDED { 1 } else { 3 };
pub const VER_MOE_STAGES: u32 = if STAGE7C_VERIFY_MOE_LANDED {
    1
} else {
    1 + ROUTER_INTERNAL_PRE + 1 + (if MERGE_M6_LANDED { 2 } else { 3 })
};
pub const BPL_QSA_VER: u32 =
    VER_HC_ATTN + VER_QSA_ARM + VER_POST_ATTN + VER_HC_FFN + VER_MOE_STAGES;
pub const BPL_GDN_VER: u32 =
    VER_HC_ATTN + VER_GDN_ARM + VER_POST_ATTN + VER_HC_FFN + VER_MOE_STAGES;
pub const VERIFY_EPILOGUE_STAGES: u32 = (if STAGE7C_VERIFY_HC_LANDED { 1 } else { 3 })
    + (if STAGE7C_VERIFY_HEAD_LANDED {
        2
    } else {
        (if MERGE_M4_LANDED { 3 } else { 4 }) + VERIFY_COMMIT_STAGES
    });

/// Boundaries executed by one `fused_verify` launch at `n_layers` layers:
/// `emb + BPL_QSA_VER * n_qsa + BPL_GDN_VER * n_gdn + PLE_STAGES_VER * [n_layers >= 2] + VERIFY_TAP_STAGES + VERIFY_EPILOGUE_STAGES`
/// = `196` at `n_layers = 48` under Stage-7D (`0 + 4*12 + 4*36 + 1 + 3`; `4` at `n_layers == 0`).
pub const fn n_bound_verify(n_layers: u32) -> u32 {
    let emb = if STAGE7D_VERIFY_F1_LANDED && STAGE7C_VERIFY_HC_LANDED && n_layers > 0 {
        0
    } else {
        1
    };
    let ple = if n_layers >= 2 { PLE_STAGES_VER } else { 0 };
    emb + BPL_QSA_VER * n_qsa_layers(n_layers)
        + BPL_GDN_VER * n_gdn_layers(n_layers)
        + ple
        + VERIFY_TAP_STAGES
        + VERIFY_EPILOGUE_STAGES
}
pub const N_BOUND_VERIFY_SERVED: u32 = n_bound_verify(SERVED_LAYERS);

const _: () = assert!(VERIFY_W == VERIFY_ROWS_MAX);
const _: () = assert!(
    VERIFY_BANK != COMPOSED_BANK
        && VERIFY_BANK != super::fused_draft::DRAFT_BANK
        && VERIFY_BANK != PREFILL_BANK
);

/// Multi-Agent Batched Decode (`MULTISESS_BATCH_ABI_CONTRACT.md` §1-2):
/// maximum concurrent rows per `fused_batch_decode` launch (`1..=16`).
pub const BATCH_MAX_ROWS: u32 = 16;
/// Dedicated software grid-barrier counter bank for `fused_batch_decode` / `fused_batch_decode_barrier`.
pub const BATCH_BANK: usize = 6;
/// Per-row `BatchRowMeta::flags` bits (`MULTISESS_BATCH_ABI_CONTRACT.md` §1.1).
pub const BATCH_ROW_LIVE: u16 = 1 << 0;
pub const BATCH_ROW_DECODE: u16 = 1 << 1;
pub const BATCH_ROW_PREFILL: u16 = 1 << 2;
pub const BATCH_ROW_FINAL_PREFILL: u16 = 1 << 3;
pub const BATCH_ROW_HAS_PENALTY: u16 = 1 << 4;
pub const BATCH_ROW_CAPTURE_TAPS: u16 = 1 << 5;
const _: () = assert!(BATCH_ROW_CAPTURE_TAPS == 32);
/// Wave 3C multi-agent speculative decode mode bit in `B_MODE_FLAGS` (slot `5962`, bit 3 = `8`).
pub const BATCH_MODE_MULTI_SPEC: u64 = 1 << 3;

/// Per-row descriptor (`64 B`, exact 1 cache line) stamped by host into
/// `d_batch_row_meta[16]` (`1,024 B`, pointed to by `B_ROW_META_PTR = 5952`).
/// Exact layout from `MULTISESS_BATCH_ABI_CONTRACT.md` §1.1.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct BatchRowMeta {
    pub gdn_state_ptr: u64,     // +0x00: session's GDN state base [36 * 48 * 128 * 128] f32
    pub gdn_hist_ptr: u64,      // +0x08: session's GDN conv hist base [36 * 3 * 10240] f32
    pub ple_hist_ptr: u64,      // +0x10: session's PLE conv hist base [9 * 10240] f32
    pub kv_page_table_ptr: u64, // +0x18: session's paged KV table [max_pages] u32 (0 = flat)
    pub pos: u32,               // +0x20: current token position in [0, cslot)
    pub prev_tok: u32,          // +0x24: token at t-1 (PLE hash + repetition penalty)
    pub prev2_tok: u32,         // +0x28: token at t-2 (PLE 3-gram hash)
    pub rng_seed: u32,          // +0x2C: premixed per-session step PRNG seed
    pub temp_bits: u32,         // +0x30: f32::to_bits(temperature); 0.0 -> greedy argmax
    pub top_p_bf16: u16,        // +0x34: BF16 upper 16 bits of top_p (0x3F80 = 1.0)
    pub top_k: u16,             // +0x36: top_k (0 = disabled)
    pub session_idx: u16,       // +0x38: flat session slot index (0..max_agents-1)
    pub flags: u16,             // +0x3A: BATCH_ROW_* bitmask
    pub attn_chunks: u16,       // +0x3C: assigned KV split-K chunks (1..=376)
    pub attn_part_off: u16,     // +0x3E: prefix sum of attn_chunks in [0..1024)
}
const _: () = assert!(core::mem::size_of::<BatchRowMeta>() == 64);
const _: () = assert!(core::mem::align_of::<BatchRowMeta>() == 64);
const _: () = assert!(core::mem::size_of::<[BatchRowMeta; BATCH_MAX_ROWS as usize]>() == 1024);

/// Wave 3C multi-agent speculative decode control block (`256 B`, `align(64)`),
/// pointed to by `B_SPEC_CTRL_PTR` (slot `5966`; `0` = off).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct BatchSpecCtrl {
    pub n_groups: u32,          // +0x00: active speculative groups (1..=5)
    pub pad0: u32,              // +0x04: reserved padding (0)
    pub row_start: [u8; 8],     // +0x08: group g first flat row in 0..16
    pub row_len: [u8; 8],       // +0x10: group g row count W_g in 1..=8 (sum <= 16)
    pub draft_toks: [u32; 16],  // +0x18..0x58: proposed draft token at row r+1 for r - rs < rl - 1
    pub accepted_cnt: [u32; 8], // +0x58..0x78: written by CTA 0 Warp 0 accept walk (1..=row_len[g])
    pub bonus_tok: [u32; 8],    // +0x78..0x98: written by CTA 0 Warp 0 accept walk (tokens_out[rs + acc_g - 1])
    pub pad_tail: [u32; 26],    // +0x98..0x100: tail padding to 256 B
}
const _: () = assert!(
    core::mem::size_of::<BatchSpecCtrl>() == 256
        && core::mem::align_of::<BatchSpecCtrl>() == 64
        && core::mem::offset_of!(BatchSpecCtrl, n_groups) == 0x00
        && core::mem::offset_of!(BatchSpecCtrl, pad0) == 0x04
        && core::mem::offset_of!(BatchSpecCtrl, row_start) == 0x08
        && core::mem::offset_of!(BatchSpecCtrl, row_len) == 0x10
        && core::mem::offset_of!(BatchSpecCtrl, draft_toks) == 0x18
        && core::mem::offset_of!(BatchSpecCtrl, accepted_cnt) == 0x58
        && core::mem::offset_of!(BatchSpecCtrl, bonus_tok) == 0x78
        && core::mem::offset_of!(BatchSpecCtrl, pad_tail) == 0x98
);

/// Wave 3C per-row multi-session batched drafting descriptor (`128 B` x `16` = `2,048 B`),
/// pointed to by `B_DRAFT_BATCH_META_PTR` (slot `5968`; `0` = single-session fast path unchanged).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct DraftBatchRowMeta {
    pub k_ctx_ptrs: [u64; 5], // +0x00..0x28: per-layer session draft K context ring base ptrs
    pub v_ctx_ptrs: [u64; 5], // +0x28..0x50: per-layer session draft V context ring base ptrs
    pub ctx_pos_base: i64,    // +0x50: session draft context base position
    pub blk_pos_base: i64,    // +0x58: session draft block base position
    pub n_ctx: u32,           // +0x60: valid context token count in session ring
    pub ring_tail: u32,       // +0x64: session ring write tail
    pub group_start: u16,     // +0x68: first flat row of this session's group in 0..16
    pub group_len: u16,       // +0x6A: row count W_g of this session's group
    pub local_tok: u16,       // +0x6C: local token index inside the group (0..W_g)
    pub session_idx: u16,     // +0x6E: flat session slot index
    pub rng_seed: u32,        // +0x70: per-session Gumbel-Max RNG seed
    pub step_idx: u32,        // +0x74: per-row step index
    pub temp_bits: u32,       // +0x78: f32::to_bits(temperature); 0 = greedy
    pub flags: u32,           // +0x7C: bit 0 = local_tok > 0 (emit draft token)
}
const _: () = assert!(
    core::mem::size_of::<DraftBatchRowMeta>() == 128
        && core::mem::align_of::<DraftBatchRowMeta>() == 64
        && core::mem::size_of::<[DraftBatchRowMeta; BATCH_MAX_ROWS as usize]>() == 2048
        && core::mem::offset_of!(DraftBatchRowMeta, k_ctx_ptrs) == 0x00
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

/// Stage-7E batched decode HC + MoE fusion + Wave 3C multi-spec epilogue (`790 -> 358`
/// boundaries at `48` layers, `-432` grid barriers = `-54.7%`, 100% width- and mode-invariant
/// across ALL `M = 1..=16` and `BATCH_MODE_MULTI_SPEC` ON/OFF):
/// - Attn/FFN/Head HC: `3 -> 1` external `BATCH_BANK` barrier across all `97` taps (`-194` bars).
///   For `M <= 8` (`m_dec <= 8` at `HEAD_TAP`, `l != 0` FFN), executes Stage-7E fused
///   `run_s7c_verify_norm_down_up` on dedicated `d_dense_part + 7_389_184` (`7 MiB + 48 KiB`);
///   for `l == 0` FFN (preserving multi-session `ple_gather::run_batched_overlap_at`) and
///   `M = 9..=16`, executes the exact 3-phase `hc_norm/hc_down/hc_up` via `batch_sub_bar_376`.
/// - MoE: `6 -> 1` external `BATCH_BANK` barrier across all `48` layers (`-240` bars) via
///   `run_s7c_verify_moe_unified` (Stage-7E `176/200` dual-track + `376/376` Stream-K for `M <= 8`;
///   built-in 6-stage `d_moe_nctr` `750..755` fallback for `M = 9..=16`).
/// - Wave 3C multi-spec epilogue (`BATCH_MULTI_SPEC_STAGES = 2`): `+1` bar after CTA 0 Warp 0
///   accept walk, `+1` closing `last` bar after buffer-disjoint batched GDN hist/step + PLE commits
///   (uniform no-op stages when `BATCH_MODE_MULTI_SPEC == 0`).
pub const STAGE7E_BATCH_HC_MOE_LANDED: bool = true;
pub const BATCH_HC_ATTN: u32 = if STAGE7E_BATCH_HC_MOE_LANDED { 1 } else { 3 };
pub const BATCH_QSA_ARM: u32 = if MERGE_M23_LANDED { 4 } else { 5 };
pub const BATCH_GDN_ARM: u32 = if MERGE_GDN_CONV_L2 {
    3
} else if MERGE_M23_LANDED {
    4
} else {
    5
};
pub const BATCH_POST_ATTN: u32 = if MERGE_M6_LANDED { 1 } else { 2 };
pub const BATCH_HC_FFN: u32 = if STAGE7E_BATCH_HC_MOE_LANDED { 1 } else { 3 };
pub const BATCH_MOE_STAGES: u32 = if STAGE7E_BATCH_HC_MOE_LANDED {
    1
} else {
    1 + ROUTER_INTERNAL_PRE + 1 + (if MERGE_M6_LANDED { 2 } else { 3 })
};
pub const BPL_QSA_BATCH: u32 =
    BATCH_HC_ATTN + BATCH_QSA_ARM + BATCH_POST_ATTN + BATCH_HC_FFN + BATCH_MOE_STAGES;
pub const BPL_GDN_BATCH: u32 =
    BATCH_HC_ATTN + BATCH_GDN_ARM + BATCH_POST_ATTN + BATCH_HC_FFN + BATCH_MOE_STAGES;
/// Uniform Wave 3C multi-agent speculative epilogue boundaries (`+2`: accept walk + batched commits).
pub const BATCH_MULTI_SPEC_STAGES: u32 = 2;
pub const BATCH_TAIL_STAGES: u32 = (if STAGE7E_BATCH_HC_MOE_LANDED { 1 } else { 3 })
    + (if MERGE_M4_LANDED { 3 } else { 4 })
    + BATCH_MULTI_SPEC_STAGES;

/// Boundaries executed by one `fused_batch_decode` (or packed mixed / multi-spec) launch:
///   1 (P_EMBED) + 8*12 (QSA) + 7*36 (GDN) + 3 (PLE @ l==1) + 6 (Head Tail + Wave 3C Epilogue) = 358
/// under Stage-7E (`STAGE7E_BATCH_HC_MOE_LANDED = true`) + Wave 3C (`BATCH_MULTI_SPEC_STAGES = 2`).
/// Strictly width- and mode-invariant for ALL `M in 1..=16` (`multi_spec` ON/OFF) and distinct from
/// EVERY other bank:
///   195 (decode), 197 (compose), 2 (draft), 785 (prefill), 982 (mixed), 196 (verify), 198 (spec_round).
pub const fn n_bound_batch_decode(n_layers: u32) -> u32 {
    let ple = if n_layers >= 2 { PLE_STAGES_PRE } else { 0 };
    1 + BPL_QSA_BATCH * n_qsa_layers(n_layers)
        + BPL_GDN_BATCH * n_gdn_layers(n_layers)
        + ple
        + BATCH_TAIL_STAGES
}
pub const N_BOUND_BATCH_DECODE_SERVED: u32 = n_bound_batch_decode(SERVED_LAYERS);

const _: () = assert!(BATCH_BANK == VERIFY_BANK + 1);
const _: () = assert!(
    BATCH_BANK != COMPOSED_BANK
        && BATCH_BANK != super::fused_draft::DRAFT_BANK
        && BATCH_BANK != PREFILL_BANK
        && BATCH_BANK != MIXED_BANK
        && BATCH_BANK != DRAFT_CTX_BANK
        && BATCH_BANK != VERIFY_BANK
);
const _: () = assert!(
    BPL_QSA_BATCH == 8
        && BPL_GDN_BATCH == 7
        && BATCH_MULTI_SPEC_STAGES == 2
        && BATCH_TAIL_STAGES == 6
        && N_BOUND_BATCH_DECODE_SERVED == 358
        && N_BOUND_BATCH_DECODE_SERVED != N_BOUND_DECODE_SERVED
        && N_BOUND_BATCH_DECODE_SERVED != N_BOUND_PREFILL_SERVED
        && N_BOUND_BATCH_DECODE_SERVED != N_BOUND_VERIFY_SERVED
);

/// Dedicated software grid-barrier counter bank for single-launch `fused_spec_round`
/// (`draft_round_composed` `2` bars + `verify_round` `196` bars = `198` 1-hop bars).
pub const SPEC_ROUND_BANK: usize = 7;
/// Boundaries executed by the draft prefix inside `fused_spec_round` (`2` under Stage-7D).
pub const SPEC_ROUND_PREFIX: u64 =
    n_bound_draft(super::fused_draft::DRAFT_LAYERS) as u64;
/// Total 1-hop grid barriers executed by one `fused_spec_round` launch (`2 + 196 = 198`).
pub const fn n_bound_spec_round(n_layers: u32, draft_layers: u32) -> u32 {
    n_bound_draft(draft_layers) + n_bound_verify(n_layers)
}
pub const N_BOUND_SPEC_ROUND_SERVED: u32 =
    n_bound_spec_round(SERVED_LAYERS, super::fused_draft::DRAFT_LAYERS);

const _: () = assert!(SPEC_ROUND_BANK == BATCH_BANK + 1);
const _: () = assert!(
    SPEC_ROUND_BANK != COMPOSED_BANK
        && SPEC_ROUND_BANK != super::fused_draft::DRAFT_BANK
        && SPEC_ROUND_BANK != PREFILL_BANK
        && SPEC_ROUND_BANK != MIXED_BANK
        && SPEC_ROUND_BANK != DRAFT_CTX_BANK
        && SPEC_ROUND_BANK != VERIFY_BANK
        && SPEC_ROUND_BANK != BATCH_BANK
);
const _: () = assert!(
    N_BOUND_SPEC_ROUND_SERVED == 198
        && SPEC_ROUND_PREFIX + n_bound_verify(SERVED_LAYERS) as u64
            == N_BOUND_SPEC_ROUND_SERVED as u64
        && N_BOUND_SPEC_ROUND_SERVED != N_BOUND_DECODE_SERVED
        && N_BOUND_SPEC_ROUND_SERVED != N_BOUND_VERIFY_SERVED
        && N_BOUND_SPEC_ROUND_SERVED
            != n_bound_composed(SERVED_LAYERS, super::fused_draft::DRAFT_LAYERS)
        && N_BOUND_SPEC_ROUND_SERVED != N_BOUND_PREFILL_SERVED
        && N_BOUND_SPEC_ROUND_SERVED != N_BOUND_BATCH_DECODE_SERVED
);

/// W07 ONE-MAP-AUTHORITY: the drafter half of the ONE window-id table, declared here
/// and nowhere else. The 28 drafter windows used to exist on the device only as ranges
/// (`D_DQ_FIRST..D_DQ_LAST`) plus a bare integer at the head of each `fused_st_dq_*`
/// stage file, so an id that moved on the host was not a build error but a stage
/// addressing its neighbour's window. `crates/engine/src/fused_args.rs` now parses this
/// table at COMPILE time and refuses the build when a value here disagrees with the
/// host's own slot map; the numbers are `fused_args_draft`'s ids, transcribed once.
pub const D_TAP_PROJ: u32 = 64;
pub const D_RMSNORM: u32 = 67;
pub const D_FINAL_NORM: u32 = 68;
pub const D_CONV2_STEP: u32 = 69;
pub const D_BLOCK_ATTN_DEV: u32 = 73;
pub const D_QKV_PREP_DEV: u32 = 75;
pub const D_OUT_PROJ: u32 = 77;
pub const D_MLP_SWIGLU: u32 = 79;
pub const D_CANDIDATE_PROJ: u32 = 81;
pub const D_TAP_HC_MEAN_BATCH: u32 = 83;
pub const D_EXTRACT_STREAM0: u32 = 85;
pub const D_KV_PREP_BF16: u32 = 87;
pub const D_EMBED_BATCH: u32 = 88;
pub const D_VEC_ADD: u32 = 89;
pub const D_LM_HEAD_PART: u32 = 90;
pub const D_LM_HEAD_REDUCE: u32 = 91;
const _: () = assert!(
    D_TAP_PROJ == 64 && D_RMSNORM == 67 && D_FINAL_NORM == 68 && D_CONV2_STEP == 69
        && D_BLOCK_ATTN_DEV == 73 && D_QKV_PREP_DEV == 75 && D_OUT_PROJ == 77
        && D_MLP_SWIGLU == 79 && D_CANDIDATE_PROJ == 81 && D_TAP_HC_MEAN_BATCH == 83
        && D_EXTRACT_STREAM0 == 85 && D_KV_PREP_BF16 == 87 && D_EMBED_BATCH == 88
        && D_VEC_ADD == 89 && D_LM_HEAD_PART == 90 && D_LM_HEAD_REDUCE == 91
        && D_LM_HEAD_REDUCE < D_MAX
);


// ---- DRAFTER ID MAP inside `D_BASE..D_MAX` (the round that `fused_draft.rs`
// wires; recorded here because this file owns the id/blob geometry every
// drafter id is priced against). Each id owns [id*64, id*64+64) of the single
// 6144-word blob, and the whole `[64, 96)` band is accounted for: 64..87 the dq
// ports, 88..91 wired (the two entries below), 92..94 free headroom, 95 the
// draft output slab rather than a stage.
//
//   64..87  the 24 `fused_st_dq_*` ports (`D_BASE+0..+23`, one per
//           `kernels/dflash2.rs` entry). In the served K8V4+NVFP4+graphed round
//           only 11 of them launch; 13 are oracle-only and `candidate_proj`
//           (81) has no launch site at all (cert/dq-WIRED-ARMS, wave-2 slice
//           33). The ids stay allocated either way — slot windows must not
//           move when a lane flips to wired.
//   88/89   `embed_batch` / `vec_add`. Neither is a `dflash2.rs` export, so
//           wave-2 slice 31 gave them their own port files,
//           `fused_st_dq_embed_batch.rs` / `fused_st_dq_vec_add.rs`, each with
//           `SID` = 88 / 89 and the windows below. They are NO LONGER local
//           bodies of `fused_draft.rs`: that file now re-exports the ports' own
//           `SID`s as `DQ_EMBED_BATCH` / `DQ_VEC_ADD`, calls their `run`, and
//           has no `D_EMBED_BATCH` / `D_VEC_ADD` const of its own. Word 5632
//           (id 88's `A_TABLE`) is the TARGET's `embed_tokens`, handed over once
//           at load by `install_draft_target_embed` from native_engine.rs; until
//           that value exists the port bails on a null table, so an unbound
//           table is a no-op and never a null dereference.
//           Windows [5632,5696) and [5696,5760); the ids stay 88 and 89 so no
//           slot moves.
//   90/91   The head tail, LANDED by wave-2 slice 30 as
//           `fused_st_dq_lm_head.rs`: THREE draft intervals off these TWO ids
//           (`run_logits` then `run` on 90, `run_down` on 91), i.e. the DRAFT
//           count went 79 -> 82 (+3, not the +2 this note used to carry — and
//           slice 2's number on that count, never this file's 973). Not
//           `lm_head_reduce_batch_rows_mapped` alone any more, and the round no
//           longer stops at `d_h_norm`. FP8-HEAD-ONLY: id 90's logits interval
//           is `rc_head_logits_fp8_nt`, which E4M3-decodes the head weight with
//           the UE8M0 scale row at word 5761, so `run_logits` returns early on a
//           null scale row — on a BF16 checkpoint that interval is a no-op BY
//           DESIGN (the eager bf16 twin is a different kernel). `n_bound`
//           counts intervals, not work, so all three draft boundaries stay paid
//           either way. The host agrees:
//           `install_draft_lm_head_side` REFUSES an operand set whose
//           `lm_head_s` is 0 rather than let the round decode bf16 bytes as fp8.
//           `DRAFT-ORDER.md` §2 rows 80/81/82 are the wired reference.
//   95      NOT a stage: the draft OUTPUT SLAB. `spec_proposal`'s
//           `FUSED_DRAFT_OUT_SID = FUSED_D_MAX - 1 = 95`, so the last 64 slots
//           [6080,6144) hold the proposal buffer the verifier reads (slice 15
//           allocates it). It stays reserved: a stage claiming id 95 would
//           write into the slab under the reader's feet.
/// First/last of the 24 `fused_st_dq_*` ports.
pub const D_DQ_FIRST: u32 = D_BASE;
pub const D_DQ_LAST: u32 = D_BASE + 23;
/// `embed_batch` / `vec_add`: the two trunk ids that are NOT `dflash2.rs`
/// exports and now live in `fused_st_dq_embed_batch.rs` / `fused_st_dq_vec_add.rs`
/// (slice 31's extraction, landed). The names of these two consts are history;
/// the ids are not "local bodies" any more — `fused_draft.rs` calls the ports.
pub const D_LOCAL_FIRST: u32 = D_BASE + 24;
pub const D_LOCAL_LAST: u32 = D_BASE + 25;
/// The draft LM-head tail, `fused_st_dq_lm_head.rs` (slice 30, landed): id 90
/// carries TWO intervals, id 91 ONE, and id 90's logits interval is FP8-head
/// only. Not reserved-and-empty: these four ids are all wired.
pub const D_HEAD_TAIL_FIRST: u32 = D_BASE + 26;
pub const D_HEAD_TAIL_LAST: u32 = D_BASE + 27;
/// The draft output slab (mirrors host `spec_proposal::FUSED_DRAFT_OUT_SID`).
pub const D_DRAFT_OUT: u32 = D_BASE + 31;

/// Window 92 (`5888..5900`): Phase 2 non-mutating speculative verify GDN scalars (`p2_11`).
/// All slots are `0` during chunk `fused_prefill`, making prefill stages no-ops on these offsets.
pub const VGDN_BASE: usize = 92 * ARG_STRIDE; // 5888
pub const VGDN_QKV_STRIDE: usize = VGDN_BASE + 0;
pub const VGDN_CONV_STRIDE: usize = VGDN_BASE + 1;
pub const VGDN_STAT_STRIDE: usize = VGDN_BASE + 2;
pub const VGDN_HIST_POOL: usize = VGDN_BASE + 3;
pub const VGDN_GDN_POOL: usize = VGDN_BASE + 4;
pub const VGDN_QKV_BASE: usize = VGDN_BASE + 5;
pub const VGDN_CONV_BASE: usize = VGDN_BASE + 6;
pub const VGDN_DECAY_BASE: usize = VGDN_BASE + 7;
pub const VGDN_BETA_BASE: usize = VGDN_BASE + 8;
pub const VGDN_ACCEPT_META: usize = VGDN_BASE + 9;
pub const VGDN_HIST_DEFER: usize = VGDN_BASE + 10;
pub const VGDN_SKIP_WRITE: usize = VGDN_BASE + 11;
pub const VGDN_PENDING_CTRL: usize = VGDN_BASE + 12;
pub const VERIFY_AUX_FLUSH_GDN_ONLY: u64 = 1u64 << 60;
const _: () = assert!(VGDN_BASE == 5888 && VGDN_PENDING_CTRL + 1 == 5901);

/// Window 93 (`5952..5969`): Multi-Agent Batched Decode + Wave 3C metadata (`MULTISESS_BATCH_ABI_CONTRACT.md` §1.2).
/// Strictly `0` during `fused_decode`, `fused_prefill`, and `fused_verify` (zero overlap with Window 92 `VGDN_*` or Window 95 `D_DRAFT_OUT`).
pub const BATCH_META_SID: usize = 93;
pub const B_META_BASE: usize = BATCH_META_SID * ARG_STRIDE; // 5952
pub const B_ROW_META_PTR: usize = B_META_BASE + 0;          // 5952: *const BatchRowMeta (16 x 64 B)
pub const B_NUM_ROWS: usize = B_META_BASE + 1;              // 5953: live rows M (1..=16)
pub const B_NUM_DECODE_ROWS: usize = B_META_BASE + 2;       // 5954: decode rows M_dec (1..=M)
pub const B_TOTAL_ATTN_CHUNKS: usize = B_META_BASE + 3;     // 5955: sum_{r<M} meta[r].attn_chunks (<= 1024)
pub const B_TOKENS_OUT_PTR: usize = B_META_BASE + 4;        // 5956: *mut u32 [16] (64 B single D2H)
pub const B_LOGITS_OUT_PTR: usize = B_META_BASE + 5;        // 5957: optional *mut f32 [M, VOCAB] (0 = fast path)
pub const B_HEAD_MAXV_PTR: usize = B_META_BASE + 6;         // 5958: *mut f32 [16, FUSED_CTAS]
pub const B_HEAD_MAXI_PTR: usize = B_META_BASE + 7;         // 5959: *mut i32 [16, FUSED_CTAS]
pub const B_HC_DOWN_HEAD_CTR: usize = B_META_BASE + 8;      // 5960: *mut u64 [80 * 16]
pub const B_PENALTY_BITS: usize = B_META_BASE + 9;          // 5961: f32::to_bits(default_penalty)
pub const B_MODE_FLAGS: usize = B_META_BASE + 10;           // 5962: bit 0=PACK_MIXED, bit 1=HB12_ATTN, bit 2=CAPTURE_TAPS_ROW0, bit 3=BATCH_MODE_MULTI_SPEC
pub const B_PREFILL_SI: usize = B_META_BASE + 11;           // 5963: session_idx of packed prefill tail
pub const B_HB12_THRESH: usize = B_META_BASE + 12;          // 5964: n_pos threshold for HB=12 scan (default 8192)
// +13 = 5965: `B_GRAMMAR_MASK_PTR` (`fused_st_sample.rs` / `fused_args_tail.rs`).
pub const B_SPEC_CTRL_PTR: usize = B_META_BASE + 14;        // 5966: *mut BatchSpecCtrl (256 B, 0 = off)
pub const B_BATCH_TAPS_PTR: usize = B_META_BASE + 15;       // 5967: *mut f32 (16 * 5 * 2560 f32 = 800 KiB, 0 = off)
pub const B_DRAFT_BATCH_META_PTR: usize = B_META_BASE + 16; // 5968: *const DraftBatchRowMeta (16 * 128 B = 2,048 B, 0 = single-session fast path)
pub const B_MIN_P_BITS: usize = B_META_BASE + 17;           // 5969: f32::to_bits(min_p) (0 = disabled)
const _: () = assert!(
    B_META_BASE == 5952
        && B_ROW_META_PTR == 5952
        && B_NUM_ROWS == 5953
        && B_TOKENS_OUT_PTR == 5956
        && B_LOGITS_OUT_PTR == 5957
        && B_HEAD_MAXV_PTR == 5958
        && B_HEAD_MAXI_PTR == 5959
        && B_HC_DOWN_HEAD_CTR == 5960
        && B_PENALTY_BITS == 5961
        && B_MODE_FLAGS == 5962
        && P_GDN_HIST == 45
        && P_GDN_L2 == 46
        && P_MOE_GATEUP == 61
        && PRE_W_LEGACY > 0
        && BATCH_ROW_DECODE == (1 << 1)
        && BATCH_ROW_FINAL_PREFILL == (1 << 3)
        && BATCH_ROW_HAS_PENALTY == (1 << 4)
        && B_PREFILL_SI == 5963
        && B_HB12_THRESH == 5964
        && B_SPEC_CTRL_PTR == 5966
        && B_BATCH_TAPS_PTR == 5967
        && B_DRAFT_BATCH_META_PTR == 5968
        && B_MIN_P_BITS == 5969
        && B_MIN_P_BITS < 94 * ARG_STRIDE
        && BATCH_MODE_MULTI_SPEC == 8
);

// ==== K09 (FANOUT-STACK-109): head-tail block pins — proposal head + sampling ====
// The comments above these ids make four checkable claims: the tail is SEVEN
// stages (norm, down, silu, up, collapse, sample, reduce), the base sampler
// id sits under the base ceiling, and the draft LM-head tail is a TWO-id
// adjacent pair (90/91) carrying three intervals, both ids wired inside the
// frozen blob. Module-scope const asserts, the established pattern in this
// file (cf. the LEDGER/SH_F32 gates at 302-308): a retype that breaks one of
// these laws fails `tools/build-rustgpu.sh`, not a runtime.
const _: () = assert!(TAIL_STAGES_PRE == if MERGE_M4_LANDED { 6 } else { 7 },
    "K09: mega_head_tail is norm, down, silu, up, collapse, sample, reduce — seven stages, derived count lives in TAIL_STAGES");
const _: () = assert!(TAIL_STAGES == tail_stages(MERGE_M4_LANDED, STAGE3_F1_LANDED, STAGE3_F7_LANDED, STAGE7_F6_LANDED) && TAIL_STAGES == 2);
const _: () = assert!(S_SAMPLE < S_MAX,
    "K09: the base sampler (S_SAMPLE, 20) must stay inside the base id range 0..S_MAX");
const _: () = assert!(D_HEAD_TAIL_FIRST == D_BASE + 26 && D_HEAD_TAIL_LAST == D_BASE + 27
    && D_HEAD_TAIL_LAST - D_HEAD_TAIL_FIRST == 1,
    "K09: the draft LM-head tail is ids 90/91, an adjacent two-id pair (id 90 TWO intervals, id 91 ONE) — the blob-bind and share math below cite these exact numbers");
const _: () = assert!(D_HEAD_TAIL_LAST < D_MAX && D_BASE < D_MAX,
    "K09: the head-tail ids must stay under the frozen blob ceiling D_MAX (96 * 64 * 8 B = 48 KB)");

/// Run one decode step as a single launch.
///
/// `n_bound` is the number of barrier boundaries this launch executes (baked;
/// the counter arithmetic needs it). `n_layers` is the layer count.
///
/// S1 (COMPOSE.md §2.4): the program itself now lives in `decode_round`, which
/// takes the odometer state (`base`, `k0`) and the counter site (`bank`) as
/// parameters exactly as `fused_draft::draft_round` already does. This entry is
/// a thin wrapper and **no number changes**: `k0 = 0`, `bank = 0`, and the
/// launch's total is the baked slot-5 argument. The refactor is what lets
/// `fused_compose` run a draft leg in front of the SAME body instead of a second
/// copy of it; V1's census (`done0 == launches * n_bound * 47`, epoch +1 per
/// launch at 973) is the proof it did not move a boundary.
#[kernel]
#[launch_bounds(256, 2)]
pub unsafe fn fused_decode(
    dt: u64, wt: u64, args: u64, aux: u64,
    n_layers: u32, n_bound: u32,
    done: *mut u64, grp: *mut u64, epoch: *mut u64,
) {
    let cx = Ctx {
        bx: 0,
        tid: 0,
        dt,
        wt,
        args,
        aux,
    };
    if cx.aux != 0 && !cx.is_barrier_walk() {
        // Stage-7: 1-per-CTA GDDR7 L2-resident stop latch (`[done + 32]`, sector `[32..64)`),
        // broadcast via existing static `SH` (`+0 B` static SMEM, `0` entry PCIe traffic on `cx.aux`).
        let sh_stop = SH.as_mut_ptr() as *mut u32;
        if fresh_tid() == 0 {
            let stop_flag: u64;
            ptx_asm!(
                "ld.relaxed.gpu.global.u64 %0, [%1 + 32];",
                out("=l") stop_flag,
                in("l") done as u64,
            );
            *sh_stop = (stop_flag != 0) as u32;
        }
        ptx_asm!("bar.sync 0;", clobber("memory"));
        let stop_u = *sh_stop;
        ptx_asm!("bar.sync 0;", clobber("memory"));
        if stop_u != 0 {
            return;
        }
    }
    if cx.aux != 0 && !cx.is_barrier_walk() && fresh_bx() == 0 && fresh_tid() == 0 {
        // Stash entry epoch in GDDR7 Bank-0 `done` padding (`done[5]`, `+40 B`, sector `[32..64)`)
        // so `eph` is NOT held live across all 48 layers of `decode_round` (`0 B` spill) and
        // entry performs zero PCIe writes on `cx.aux` (tail `publish_odo` only).
        let eph = super::ld_relaxed_gpu_u64(epoch);
        ptx_asm!(
            "st.global.u64 [%0 + 40], %1;",
            in("l") done as u64,
            in("l") eph,
            clobber("memory"),
        );
    }
    decode_round_impl::<false, false>(&cx, n_layers, n_bound as u64, done, grp, epoch);
    if cx.aux != 0 && !cx.is_barrier_walk() && fresh_bx() == 0 && fresh_tid() == 0 {
        let eph_tail: u64;
        ptx_asm!(
            "ld.global.u64 %0, [%1 + 40];",
            out("=l") eph_tail,
            in("l") done as u64,
            clobber("memory"),
        );
        cx.publish_odo(done, if n_bound == 0 { 0 } else { eph_tail }, n_bound, 0);
    }
}

/// One decode round as a callable device body — the exact twin of
/// `fused_draft::draft_round`, and the leg the composed single launch chains
/// after it.
///
/// * `n_bound` — **the LAUNCH's total**, not this leg's. Only `k == n_bound` is
///   `last` and advances the epoch, so the standalone entry hands it its own
///   973 while `fused_compose` hands it 1055: that is the whole difference
///   between "two launches, two epoch turns" and "one launch, one epoch turn"
///   (L5). Stamping this leg with 973 inside a 1055-boundary launch advances the
///   epoch at boundary 973 and strands every later target in the past — a hang,
///   not a diff.
/// * `base`    — `epoch * n_bound`, read ONCE by the caller at entry: the epoch
///   may not move underneath the leg's own targets.
/// * `k0`      — boundaries already executed in THIS launch: 0 standalone, the
///   draft leg's count (`n_bound_draft(DRAFT_LAYERS)`) when a draft round ran
///   first inside the same launch.
/// * `bank`    — the `done`/`grp` counter site: 0 (the base site) for this leg in
///   both entries; `DRAFT_BANK = 1` belongs to the standalone draft launch only.
///
/// Returns the running count, so a caller can chain legs without re-deriving k.
/// The 96 router-internal boundaries are added to `k` by the body itself
/// (`k += ROUTER_INTERNAL`), which is why the leg returns
/// `k0 + 877 + 96 == k0 + 973` at 48 layers.
/// Zero-barrier inline DFlash2 target-layer tap capture (`TARGET_LAYER_IDS = [5, 15, 25, 35, 45]`).
/// Runs at the top of successor layer `next_layer in {6, 16, 26, 36, 46}` before `hc_norm`,
/// reading `d_res_hc` (`is_prefill == false`) or `b.res` (`is_prefill == true`) while `d_taps`
/// is disjoint (`0` shared memory, `0` barriers).
#[inline(always)]
unsafe fn maybe_capture_draft_tap(cx: &Ctx, prev_layer: u32, is_prefill: bool) {
    let tap_slot: u32 = match prev_layer {
        5 => 0,
        15 => 1,
        25 => 2,
        35 => 3,
        45 => 4,
        _ => return,
    };
    if is_prefill {
        if cx.is_barrier_walk() || cx.args == 0 {
            return;
        }
        let n_rows = cx.a64(P_HC_NORM as usize * ARG_STRIDE + 5) as u32;
        if n_rows > PRE_W {
            // Wide-`W` (`17..=2048`) inline tap capture (ABI-2): host stamps
            // `D_TAP_HC_MEAN_BATCH * ARG_STRIDE + 4` (`5316`) with `buf.max_chunk` (`2048` on
            // Wide-`W` full-ring slots, `0` or `<= 128` otherwise). Vectorized `16 B`
            // `ld_v4_f32`/`st_v4_f32` fast path with exact `0`-ULP scalar fallback.
            let taps_out = cx.ap::<f32>(D_TAP_HC_MEAN_BATCH as usize * ARG_STRIDE + 0);
            if taps_out.is_null() {
                return;
            }
            let d = cx.a64(D_TAP_HC_MEAN_BATCH as usize * ARG_STRIDE + 2) as u32;
            let res_hc = cx.ap::<f32>(P_HC_NORM as usize * ARG_STRIDE + 0) as *const f32;
            let res_stride = cx.a64(P_HC_NORM as usize * ARG_STRIDE + 6) as u32;
            if res_hc.is_null() || d == 0 || res_stride < 4 * d {
                super::refuse_trap();
            }
            let cap_cfg = cx.a64(D_TAP_HC_MEAN_BATCH as usize * ARG_STRIDE + 4) as u32;
            let cap_lim = if cap_cfg >= 1 && cap_cfg <= PRE_W_MAX {
                cap_cfg
            } else {
                128u32
            };
            let cap = if n_rows > cap_lim { cap_lim } else { n_rows };
            let row0 = n_rows - cap;
            let d_u = d as usize;
            let res_stride_u = res_stride as usize;
            if (d_u & 3) == 0
                && (res_stride_u & 3) == 0
                && (((res_hc as u64) | (taps_out as u64)) & 15) == 0
            {
                let d4 = d >> 2;
                let mut vb = cx.bx as u32;
                while vb < cap {
                    let src = res_hc.add(((row0 + vb) as usize) * res_stride_u);
                    let dst = taps_out.add(((vb as usize) * 5 + (tap_slot as usize)) * d_u);
                    let mut i4 = cx.tid as u32;
                    while i4 < d4 {
                        let o = (i4 as usize) << 2;
                        let (a0, a1, a2, a3) = super::ld_v4_f32(src.add(o));
                        let (b0, b1, b2, b3) = super::ld_v4_f32(src.add(d_u + o));
                        let (c0, c1, c2, c3) = super::ld_v4_f32(src.add(2 * d_u + o));
                        let (e0, e1, e2, e3) = super::ld_v4_f32(src.add(3 * d_u + o));
                        super::st_v4_f32(
                            dst.add(o),
                            (a0 + b0 + c0 + e0) * 0.25f32,
                            (a1 + b1 + c1 + e1) * 0.25f32,
                            (a2 + b2 + c2 + e2) * 0.25f32,
                            (a3 + b3 + c3 + e3) * 0.25f32,
                        );
                        i4 += FUSED_THREADS as u32;
                    }
                    vb += FUSED_CTAS as u32;
                }
            } else {
                let mut vb = cx.bx as u32;
                while vb < cap {
                    let src = res_hc.add(((row0 + vb) as usize) * res_stride_u);
                    let dst = taps_out.add(((vb as usize) * 5 + (tap_slot as usize)) * d_u);
                    let mut i = cx.tid as u32;
                    while i < d {
                        let s0 = *src.add(i as usize);
                        let s1 = *src.add((d + i) as usize);
                        let s2 = *src.add((2 * d + i) as usize);
                        let s3 = *src.add((3 * d + i) as usize);
                        *dst.add(i as usize) = (s0 + s1 + s2 + s3) * 0.25f32;
                        i += FUSED_THREADS as u32;
                    }
                    vb += FUSED_CTAS as u32;
                }
            }
            return;
        }
    }
    super::fused_st_dq_tap_hc_mean_batch::run_tap_src(cx, tap_slot, is_prefill);
}

/// Closed-form boundary ordinal completed before layer `l` starts in `decode_round` (`k0 = 0`).
#[inline(always)]
pub const fn decode_k_before_layer(l: u32) -> u32 {
    let ple = if l >= 2 { PLE_STAGES } else { 0 };
    let layers_b = if BPL_QSA == BPL_GDN {
        BPL_GDN * l
    } else {
        BPL_QSA * n_qsa_layers(l) + BPL_GDN * n_gdn_layers(l)
    };
    LEAD_B_EMBED + layers_b + ple
}

/// Closed-form boundary ordinal in `decode_round` (`k0 = 0`) parameterized by compile-time `mode`:
/// - `0`: constant ordinal (`off` is the exact ordinal `k_rel`)
/// - `1`: inside layer `l = idx`, after the `l == 1` PLE block
/// - `2`: inside layer `l = idx`, after the QSA/GDN branch merge
/// - `3`: head tail after `while l < n_layers` (`idx = n_layers`)
#[inline(always)]
pub const fn decode_k_at(mode: u32, idx: u32, off: u32) -> u32 {
    const QSA_BRANCH_END: u32 = LEAD_B_HC_ATTN + LEAD_B_QSA_ARM;
    const GDN_BRANCH_END: u32 = LEAD_B_HC_ATTN + LEAD_B_GDN_ARM;
    if mode == 0 {
        off
    } else if mode == 1 {
        let ple = if idx >= 1 { PLE_STAGES } else { 0 };
        let layers_b = if BPL_QSA == BPL_GDN {
            BPL_GDN * idx
        } else {
            BPL_QSA * n_qsa_layers(idx) + BPL_GDN * n_gdn_layers(idx)
        };
        LEAD_B_EMBED + layers_b + ple + off
    } else if mode == 2 {
        let ple = if idx >= 1 { PLE_STAGES } else { 0 };
        let layers_b = if BPL_QSA == BPL_GDN {
            BPL_GDN * idx
        } else {
            BPL_QSA * n_qsa_layers(idx) + BPL_GDN * n_gdn_layers(idx)
        };
        let br = if QSA_BRANCH_END == GDN_BRANCH_END {
            GDN_BRANCH_END
        } else if (idx & 3) == 3 {
            QSA_BRANCH_END
        } else {
            GDN_BRANCH_END
        };
        LEAD_B_EMBED + layers_b + ple + br + off
    } else {
        let base = if STAGE7_F1_LANDED && idx == 0 {
            1
        } else {
            decode_k_before_layer(idx)
        };
        base + off
    }
}

const _: () = {
    const K_PLE0: u32 = LEAD_B_EMBED + BPL_GDN;
    const QSA_END_OFF: u32 = LEAD_B_HC_ATTN + LEAD_B_QSA_ARM;
    const GDN_END_OFF: u32 = LEAD_B_HC_ATTN + LEAD_B_GDN_ARM;
    const LAYER_END_OFF: u32 = LEAD_B_POST_ATTN
        + LEAD_B_HC_FFN
        + LEAD_B_GATEUP
        + ROUTER_INTERNAL
        + LEAD_B_ROUTER_CLOSE
        + LEAD_B_MOE;
    assert!(decode_k_before_layer(0) == LEAD_B_EMBED);
    assert!(decode_k_before_layer(1) == K_PLE0);
    assert!(decode_k_at(0, 0, K_PLE0 + PLE_STAGES) == decode_k_at(1, 1, 0));
    let mut l = 0u32;
    while l <= 48 {
        if l < 48 {
            let br_end = if (l & 3) == 3 {
                decode_k_at(1, l, QSA_END_OFF)
            } else {
                decode_k_at(1, l, GDN_END_OFF)
            };
            assert!(br_end == decode_k_at(2, l, 0));
            assert!(decode_k_at(2, l, LAYER_END_OFF) == decode_k_before_layer(l + 1));
        }
        assert!(decode_k_at(3, l, TAIL_STAGES) == n_bound_decode(l));
        l += 1;
    }
};

/// Zero-live-GPR lookup of the Stage-7 unified counter bank (`dt[MG_D_DENSE_PART] + 7_340_032`,
/// `7 MiB` tail of `8 MiB` `d_dense_part`, disjoint from `P_MOE_GATEUP`/`P_OUT_PROJ` `[0..2.62 MiB)`
/// and `P_MOE_SHDOWN` counters at `6.554 MiB`) and the active decode generation
/// `s7_gen = ld.relaxed.gpu(base + 0).wrapping_add(1)`.
/// Recomputed locally from read-only `dt` (`ld.param.u64`) so ZERO extra GPRs span `decode_round`.
const S7_CTR_BASE_OFF_BYTES: u64 = 7_340_032; // 7 MiB
const _: () = assert!(
    S7_CTR_BASE_OFF_BYTES == 7 * 1024 * 1024 && S7_CTR_BASE_OFF_BYTES + 16_128 <= 8 * 1024 * 1024,
    "S7 unified counter bank must sit strictly inside [7..8 MiB) tail of 8 MiB d_dense_part"
);

#[inline(always)]
unsafe fn s7_ctr_base_and_gen(dt: u64) -> (u64, u32) {
    if dt == 0 {
        return (0, 0);
    }
    let p = *(dt as *const u64).add(super::MG_D_DENSE_PART);
    if p == 0 {
        return (0, 0);
    }
    let base = p + S7_CTR_BASE_OFF_BYTES;
    let cur: u32;
    ptx_asm!("ld.relaxed.gpu.global.u32 %0, [%1];", out("=r") cur, in("l") base);
    (base, cur.wrapping_add(1))
}

/// Thin inline forwarder keeping `decode_round`'s `v10_count.py` port census at `31` ports / `48`
/// sites while calling `fused_st_sample::run_fused_collapse_sample_reduce_preloaded`.
#[inline(always)]
unsafe fn run_s7_tail_sample_preloaded(
    cx: &Ctx,
    preload: super::fused_st_sample::LmWave0Preload,
) {
    super::fused_st_sample::run_fused_collapse_sample_reduce_preloaded(cx, preload);
}

#[inline(always)]
pub unsafe fn decode_round_impl<const IS_MIXED: bool, const IS_COMPOSED: bool>(
    cx: &Ctx,
    n_layers: u32,
    n_bound: u64,
    done: *mut u64,
    grp: *mut u64,
    epoch: *mut u64,
) -> u64 {
    let nb = n_bound as u32;
    let k0_u: u32 = if IS_COMPOSED { COMPOSED_PREFIX as u32 } else { 0 };
    const K_PLE0: u32 = LEAD_B_EMBED + BPL_GDN;
    const HC_ATTN_END: u32 = LEAD_B_HC_ATTN;
    const QSA_KV_OFF: u32 = HC_ATTN_END + (if !MERGE_M23_LANDED { 1 } else { 0 }) + 1;
    const GDN_CONV_OFF: u32 = HC_ATTN_END + 1 + (if !MERGE_GDN_CONV_L2 { 2 } else { 0 }) + 1;
    const POST_COMB1: u32 = LEAD_B_POST_ATTN;
    const POST_HC_FFN: u32 = POST_COMB1 + LEAD_B_HC_FFN;
    const POST_ROUTER: u32 = POST_HC_FFN + LEAD_B_GATEUP + ROUTER_INTERNAL + LEAD_B_ROUTER_CLOSE;
    const TAIL_POST_DOWN: u32 = if STAGE7_F6_LANDED {
        0
    } else if STAGE3_F1_LANDED {
        1
    } else if MERGE_M4_LANDED {
        2
    } else {
        3
    };

    // ---- 1: token embedding (S_EMBED; fused into L0 attn HC under Stage-7 F1) --
    // Guard `n_layers > 0` on a read-only `copy_ro_u32` so LLVM never folds `n_layers -> 0`
    // on the `n_layers == 0` arm and spills a CFG PHI `[R1]` into `b_tail_wait!` (`fused_decode`).
    if !(STAGE7_F1_LANDED && super::copy_ro_u32(n_layers) > 0) {
        {
            let scx = stage_cx_no_cse::<0>(cx);
            super::fused_st_embed::run(&scx, 0);
        }
        if IS_MIXED {
            super::stage_sync_decode_mixed_ep(done, grp, epoch, nb, n_layers, k0_u, 0, 0, 1, false);
        } else {
            super::stage_sync_decode_fast_ep(
                done,
                grp,
                epoch,
                nb,
                n_layers,
                k0_u,
                0,
                0,
                1,
                IS_COMPOSED,
                false,
            );
        }
    }

    if super::copy_ro_u32(n_layers) > 0 {
        // Compute `k_rel`/`nb_eff`/`*epoch`/`fast_ord` strictly inside CTA leader barrier
        // helpers (`0` live `fast_base_ord`/`done`/`epoch`/`nb`/`k0`/`bank` GPRs across all 48
        // layers in `fused_decode`, `fused_compose`, and `fused_mixed`).
        macro_rules! b {
            ($mode:expr, $idx:expr, $off:expr) => {{
                if IS_MIXED {
                    super::stage_sync_decode_mixed_ep(
                        done, grp, epoch, nb, n_layers, k0_u, $mode, $idx, $off, false,
                    );
                } else {
                    super::stage_sync_decode_fast_ep(
                        done,
                        grp,
                        epoch,
                        nb,
                        n_layers,
                        k0_u,
                        $mode,
                        $idx,
                        $off,
                        IS_COMPOSED,
                        false,
                    );
                }
            }};
        }
        macro_rules! b_arrive {
            () => {{
                if IS_MIXED {
                    super::stage_arrive_verify(done, grp, MIXED_BANK);
                } else {
                    super::stage_arrive_fast(done, grp);
                }
            }};
        }
        macro_rules! b_wait {
            ($mode:expr, $idx:expr, $off:expr) => {{
                if IS_MIXED {
                    super::stage_wait_decode_mixed_ep(
                        done, epoch, nb, n_layers, k0_u, $mode, $idx, $off,
                    );
                } else {
                    super::stage_wait_decode_fast_ep(
                        done,
                        epoch,
                        nb,
                        n_layers,
                        k0_u,
                        $mode,
                        $idx,
                        $off,
                        IS_COMPOSED,
                    );
                }
            }};
        }

        let mut l = 0u32;
        while l < super::copy_ro_u32(n_layers) {
            // ---- PLE block, layer 1 only: 1 boundary under Stage-7 F2 ---
            if l == 1 {
                if STAGE7_F2_LANDED && MERGE_M6_LANDED && MERGE_M5_LANDED && STAGE3_F8_LANDED {
                    {
                        let scx = stage_cx(cx);
                        let (s7_base, s7_gen) = s7_ctr_base_and_gen(scx.dt);
                        super::fused_st_ple_key::run_s7_f2_ple_decode(&scx, s7_base, s7_gen);
                    }
                    b_arrive!();
                    prefetch_hc_down_4slab(cx, 1, super::MG_W_HCA_DOWN);
                    b_wait!(0, 0, K_PLE0 + PLE_STAGES);
                } else {
                    if MERGE_M6_LANDED {
                        // Materialize Layer-0 post-MoE combine into `d_res_hc` before
                        // Layer-1 PLE (`d_res_hc`/`d_attn_out`/`d_inject` are disjoint from
                        // `ple_gather`/`ple_key`/`ple_value`; the closing `b!(..)` below makes
                        // `d_res_hc` globally visible before `ple_gate` reads it).
                        let cscx = stage_cx(cx);
                        super::fused_st_combine_mega::run_l0_post_moe(&cscx);
                        ptx_asm!("", clobber("memory"));
                    }
                    if MERGE_M5_LANDED {
                        // Stage-5 fused ple_key + ple_value decode (376-CTA row-exact
                        // partition over 12,800 rows + SMEM-staged d_ple_emb, 0-ULP).
                        let scx = stage_cx(cx);
                        let key_prep = super::fused_st_ple_key::prep_decode(&scx);
                        let val_prep = super::fused_st_ple_value::prep_decode(&scx);
                        super::fused_st_ple_key::run_fused_key_val_decode(&scx, key_prep, val_prep);
                        b!(0, 0, K_PLE0 + 1);
                    } else {
                        { let (scx, sl) = stage_enter(cx, l); super::fused_st_ple_gather::run(&scx, sl); } b!(0, 0, K_PLE0 + 1);
                        { let (scx, sl) = stage_enter(cx, l); super::fused_st_ple_key::run(&scx, sl); }    b!(0, 0, K_PLE0 + 2);
                        { let (scx, sl) = stage_enter(cx, l); super::fused_st_ple_value::run(&scx, sl); }  b!(0, 0, K_PLE0 + 3);
                    }
                    if STAGE3_F8_LANDED {
                        {
                            let scx = stage_cx(cx);
                            super::fused_st_ple_conv::run_fused_gate_conv(&scx);
                        }
                        b!(0, 0, K_PLE0 + PLE_STAGES);
                    } else {
                        { let (scx, sl) = stage_enter(cx, l); super::fused_st_ple_gate::run(&scx, sl); } b!(0, 0, K_PLE0 + PLE_STAGES - 1);
                        { let (scx, sl) = stage_enter(cx, l); super::fused_st_ple_conv::run(&scx, sl); } b!(0, 0, K_PLE0 + PLE_STAGES);
                    }
                }
            }
            // ---- +1 attention-half hc_mix: Stage-7 F1+F6 fused norm+down+up ----
            if STAGE7_F6_LANDED {
                if MERGE_M5_LANDED && l == 0 && super::copy_ro_u32(n_layers) >= 2 {
                    let scx2 = stage_cx(cx);
                    super::fused_st_ple_gather::prefetch_l0(&scx2);
                }
                {
                    let (scx, sl) = stage_enter(cx, l);
                    super::fused_st_hc_down::run_s7_norm_down_up(
                        &scx,
                        sl,
                        STAGE7_F1_LANDED && sl == 0,
                        None,
                    );
                }
            } else {
                if STAGE3_F1_LANDED {
                    if MERGE_M5_LANDED && l == 0 && n_layers >= 2 {
                        let scx2 = stage_cx(cx);
                        super::fused_st_ple_gather::prefetch_l0(&scx2);
                    }
                    {
                        let (scx, sl) = stage_enter(cx, l);
                        super::fused_st_hc_down::run_fused_norm_down(&scx, sl);
                    }
                    b!(1, l, 1);
                    if MERGE_M6_LANDED && (l == 6 || l == 16 || l == 26 || l == 36 || l == 46) {
                        let (scx, sl) = stage_enter(cx, l - 1);
                        maybe_capture_draft_tap(&scx, sl, false);
                    }
                } else {
                    if !MERGE_M6_LANDED && (l == 6 || l == 16 || l == 26 || l == 36 || l == 46) {
                        let (scx, sl) = stage_enter(cx, l - 1);
                        maybe_capture_draft_tap(&scx, sl, false);
                    }
                    {
                        let (scx, sl) = stage_enter(cx, l);
                        super::fused_st_hc_norm::run(&scx, sl);
                        if MERGE_M5_LANDED && sl == 0 && n_layers >= 2 {
                            let scx2 = stage_cx(cx);
                            super::fused_st_ple_gather::prefetch_l0(&scx2);
                        }
                    }
                    b!(1, l, 1);
                    if MERGE_M6_LANDED && (l == 6 || l == 16 || l == 26 || l == 36 || l == 46) {
                        let (scx, sl) = stage_enter(cx, l - 1);
                        maybe_capture_draft_tap(&scx, sl, false);
                    }
                    { let (scx, sl) = stage_enter(cx, l); super::fused_st_hc_down::run(&scx, sl); }
                    b!(1, l, 2);
                }
                { let (scx, sl) = stage_enter(cx, l); super::fused_st_hc_up::run(&scx, sl); }
            }
            // ---- B2 + fused branch (GDN/QSA + out_proj) under Stage-7 F3/F4 ----
            if STAGE7_F3F4_LANDED {
                // Perturb `l` by `%ctaid.y` (`== 0` on 1D grid) so `ptxas` Global CSE never
                // merges `(l & 3)` with callee `sl & 3` guards and spills it in `fused_mixed`.
                let l_br: u32;
                ptx_asm!(
                    "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; sub.u32 %0, %1, %%y; }",
                    out("=r") l_br,
                    in("r") l,
                );
                if (l_br & 3) == 3 {
                    b_arrive!();
                    let qsa_pre = {
                        let (scx, sl) = stage_enter(cx, l);
                        super::fused_st_qsa_q::preload_s7_f4_wave1(&scx, sl)
                    };
                    b_wait!(1, l, HC_ATTN_END);
                    {
                        let (scx, sl) = stage_enter(cx, l);
                        let (s7_base, s7_gen) = s7_ctr_base_and_gen(scx.dt);
                        super::fused_st_qsa_q::run_s7_f4_qsa_fused(
                            &scx, sl, s7_base, s7_gen, qsa_pre,
                        );
                    }
                } else {
                    b_arrive!();
                    let gdn_pre = {
                        let (scx, sl) = stage_enter(cx, l);
                        super::fused_st_gdn_multi::preload_s7_f3_wave1(&scx, sl)
                    };
                    b_wait!(1, l, HC_ATTN_END);
                    {
                        let (scx, sl) = stage_enter(cx, l);
                        let (s7_base, s7_gen) = s7_ctr_base_and_gen(scx.dt);
                        super::fused_st_gdn_multi::run_s7_f3_gdn_fused(
                            &scx, sl, s7_base, s7_gen, gdn_pre,
                        );
                    }
                }
                if STAGE7_F6_LANDED
                    && MERGE_M6_LANDED
                    && (l == 6 || l == 16 || l == 26 || l == 36 || l == 46)
                {
                    let (scx, sl) = stage_enter(cx, l - 1);
                    maybe_capture_draft_tap(&scx, sl, false);
                }
            } else {
                b!(1, l, HC_ATTN_END);
                if STAGE7_F6_LANDED
                    && MERGE_M6_LANDED
                    && (l == 6 || l == 16 || l == 26 || l == 36 || l == 46)
                {
                    let (scx, sl) = stage_enter(cx, l - 1);
                    maybe_capture_draft_tap(&scx, sl, false);
                }
                if (l & 3) == 3 {
                    { let (scx, sl) = stage_enter(cx, l); super::fused_st_qsa_q::run(&scx, sl); }
                    if !MERGE_M23_LANDED {
                        b!(1, l, HC_ATTN_END + 1);
                    }
                    { let (scx, sl) = stage_enter(cx, l); super::fused_st_qsa_kv::run(&scx, sl); }     b!(1, l, QSA_KV_OFF);
                    if STAGE3_F3F4_LANDED {
                        {
                            let (scx, sl) = stage_enter(cx, l);
                            super::fused_st_attn_part::run_fused_prep_attn(&scx, sl);
                        }
                        b!(1, l, QSA_KV_OFF + 1);
                    } else {
                        { let (scx, sl) = stage_enter(cx, l); super::fused_st_qsa_prep::run(&scx, sl); }   b!(1, l, QSA_KV_OFF + 1);
                        { let (scx, sl) = stage_enter(cx, l); super::fused_st_attn_part::run(&scx, sl); }  b!(1, l, QSA_KV_OFF + 2);
                        { let (scx, sl) = stage_enter(cx, l); super::fused_st_attn_merge::run(&scx, sl); }
                        b!(1, l, QSA_KV_OFF + 3);
                    }
                } else {
                    { let (scx, sl) = stage_enter(cx, l); super::fused_st_gdn_multi::run(&scx, sl); }
                    if STAGE3_F2_LANDED {
                        b!(1, l, HC_ATTN_END + 1);
                        {
                            let (scx, sl) = stage_enter(cx, l);
                            super::fused_st_gdn_step::run_fused_conv_step(&scx, sl);
                        }
                        b!(1, l, HC_ATTN_END + 2);
                    } else {
                        b!(1, l, HC_ATTN_END + 1);
                        { let (scx, sl) = stage_enter(cx, l); super::fused_st_gdn_conv::run(&scx, sl); }
                        if !MERGE_GDN_CONV_L2 {
                            b!(1, l, HC_ATTN_END + 2);
                            { let (scx, sl) = stage_enter(cx, l); super::fused_st_gdn_hist::run(&scx, sl); } b!(1, l, HC_ATTN_END + 3);
                            { let (scx, sl) = stage_enter(cx, l); super::fused_st_gdn_l2::run(&scx, sl); }
                        }
                        b!(1, l, GDN_CONV_OFF);
                        { let (scx, sl) = stage_enter(cx, l); super::fused_st_gdn_step::run(&scx, sl); }
                        b!(1, l, GDN_CONV_OFF + 1);
                    }
                }
                // ---- out projection (combine folded into next hc_norm/F1) ---
                { let (scx, sl) = stage_enter(cx, l); super::fused_st_out_proj::run(&scx, sl); }
            }
            // ---- B5 + FFN-half hc_mix (Stage-7 F6 preloaded norm+down+up) ----
            if STAGE7_F6_LANDED && MERGE_M6_LANDED {
                b_arrive!();
                let hc_pre = {
                    let (scx, sl) = stage_enter(cx, HC_FFN_TAP + l);
                    super::fused_st_hc_down::preload_dec_w(&scx, sl)
                };
                b_wait!(2, l, 1);
                {
                    let (scx, sl) = stage_enter(cx, HC_FFN_TAP + l);
                    super::fused_st_hc_down::run_s7_norm_down_up(&scx, sl, false, Some(hc_pre));
                }
            } else {
                b!(2, l, 1);
                if !MERGE_M6_LANDED {
                    { let (scx, sl) = stage_enter(cx, l); super::fused_st_combine_mega::run(&scx, sl); } b!(2, l, 2);
                }
                if STAGE3_F1_LANDED {
                    {
                        let (scx, sl) = stage_enter(cx, HC_FFN_TAP + l);
                        super::fused_st_hc_down::run_fused_norm_down(&scx, sl);
                    }
                    b!(2, l, POST_COMB1 + 1);
                } else {
                    {
                        let (scx, sl) = stage_enter(cx, HC_FFN_TAP + l);
                        super::fused_st_hc_norm::run(&scx, sl);
                        if MERGE_M5_LANDED && l == 0 && n_layers >= 2 {
                            let scx2 = stage_cx(cx);
                            super::fused_st_ple_gather::run_overlap_at(
                                &scx2,
                                super::fused_st_ple_gather::L0_GATHER_FFN_HC_CTA_BASE,
                            );
                        }
                    }
                    b!(2, l, POST_COMB1 + 1);
                    { let (scx, sl) = stage_enter(cx, HC_FFN_TAP + l); super::fused_st_hc_down::run(&scx, sl); }
                    b!(2, l, POST_COMB1 + 2);
                }
                { let (scx, sl) = stage_enter(cx, HC_FFN_TAP + l); super::fused_st_hc_up::run(&scx, sl); }
            }
            // ---- B7 + Stage-7 F5 unified MoE + B10 (zero-PHI L2 prefetch) ----
            if STAGE7_F5_LANDED && MERGE_M6_LANDED {
                b_arrive!();
                let f5_pre = {
                    let (scx, sl) = stage_enter(cx, l);
                    super::fused_st_moe_gateup::preload_f5_wave0(&scx, sl)
                };
                b_wait!(2, l, POST_HC_FFN);
                {
                    let (scx, sl) = stage_enter(cx, l);
                    super::fused_st_moe_gateup::run_s7_f5_unified(&scx, sl, f5_pre);
                }
                b_arrive!();
                if l + 1 < super::copy_ro_u32(n_layers) {
                    if l != 0 {
                        prefetch_hc_down_4slab(cx, l + 1, super::MG_W_HCA_DOWN);
                    } else {
                        prefetch_ple_key_val_wave0(cx);
                    }
                } else {
                    prefetch_dt_hc_down_4slab(cx, super::MG_D_HCH_DOWN);
                }
                b_wait!(2, l, POST_ROUTER + 1);
            } else {
                b!(2, l, POST_HC_FFN);
                if STAGE3_F5_LANDED {
                    {
                        let (scx, sl) = stage_enter(cx, l);
                        super::fused_st_moe_gateup::run_fused_gateup_router_quant(&scx, sl);
                    }
                    b!(2, l, POST_HC_FFN + 1);
                } else {
                    { let (scx, sl) = stage_enter(cx, l); super::fused_st_moe_gateup::run(&scx, sl); }
                    b_arrive!();
                    { let (scx, sl) = stage_enter(cx, l); super::fused_st_quant_shared::run(&scx, sl); }
                    b_wait!(2, l, POST_HC_FFN + 1);
                    {
                        let (scx, sl) = stage_enter(cx, l);
                        let k_router = k0_u.wrapping_add(decode_k_at(2, sl, POST_HC_FFN + 1));
                        let nb_r = if IS_MIXED && nb == 0 {
                            n_bound_mixed(n_layers, super::fused_draft::DRAFT_LAYERS)
                        } else {
                            nb
                        };
                        super::fused_st_moe_router::run(&scx, sl, k_router as u64, nb_r as u64);
                    }
                    if !super::fused_st_moe_shdown::COOP_COSCHEDULE {
                        thread::sync_threads();
                    }
                    { let (scx, sl) = stage_enter(cx, l); super::fused_st_moe_shdown::run(&scx, sl); }
                    b!(2, l, POST_ROUTER);
                }
                { let (scx, sl) = stage_enter(cx, l); super::fused_st_moe_gu::run(&scx, sl); }
                b!(2, l, POST_ROUTER + 1);
                { let (scx, sl) = stage_enter(cx, l); super::fused_st_moe_down::run(&scx, sl); }
                b!(2, l, POST_ROUTER + 2);
                if !MERGE_M6_LANDED {
                    { let (scx, sl) = stage_enter(cx, HC_FFN_TAP + l); super::fused_st_combine_mega::run(&scx, sl); } b!(2, l, POST_ROUTER + 3);
                }
            }
            l += 1;
        }
    }

    // ---- tail: mega_head_tail, 2 boundaries under Stage-7 F6+F7 --------
    // Re-derive `k_rel`, `fast_len`, and `fast_ord` strictly inside each tail
    // barrier (fenced on local copies of `n_layers`/`nb`) so ZERO persistent
    // `fast_base_ord`/`fast_len`/`k`/`site` GPRs live across `hc_up` or
    // `run_fused_collapse_sample_reduce`.
    macro_rules! b_tail_arrive {
        () => {{
            if IS_MIXED {
                super::stage_arrive_verify(done, grp, MIXED_BANK);
            } else {
                super::stage_arrive_fast(done, grp);
            }
        }};
    }
    macro_rules! b_tail_wait {
        ($off:expr) => {{
            if IS_MIXED {
                super::stage_wait_decode_mixed_ep(
                    done, epoch, nb, n_layers, k0_u, 3, n_layers, $off,
                );
            } else {
                super::stage_wait_decode_fast_ep(
                    done,
                    epoch,
                    nb,
                    n_layers,
                    k0_u,
                    3,
                    n_layers,
                    $off,
                    IS_COMPOSED,
                );
            }
        }};
    }
    macro_rules! b_tail {
        (last, $off:expr) => {{
            if IS_MIXED {
                super::stage_sync_decode_mixed_ep(
                    done, grp, epoch, nb, n_layers, k0_u, 3, n_layers, $off, true,
                );
            } else {
                super::stage_sync_decode_fast_ep(
                    done,
                    grp,
                    epoch,
                    nb,
                    n_layers,
                    k0_u,
                    3,
                    n_layers,
                    $off,
                    IS_COMPOSED,
                    true,
                );
            }
        }};
        ($off:expr) => {{
            if IS_MIXED {
                super::stage_sync_decode_mixed_ep(
                    done, grp, epoch, nb, n_layers, k0_u, 3, n_layers, $off, false,
                );
            } else {
                super::stage_sync_decode_fast_ep(
                    done,
                    grp,
                    epoch,
                    nb,
                    n_layers,
                    k0_u,
                    3,
                    n_layers,
                    $off,
                    IS_COMPOSED,
                    false,
                );
            }
        }};
    }

    if STAGE7_F6_LANDED && STAGE3_F7_LANDED {
        {
            let scx = stage_cx_no_cse::<1>(cx);
            super::fused_st_hc_down::run_s7_norm_down_up(
                &scx,
                super::fused_st_hc_down::HEAD_TAP,
                false,
                None,
            );
        }
        b_tail_arrive!();
        let lm_pre = {
            let scx = stage_cx_no_cse::<2>(cx);
            super::fused_st_sample::preload_lm_wave0(&scx)
        };
        b_tail_wait!(TAIL_POST_DOWN + 1);
        {
            let scx = stage_cx_no_cse::<3>(cx);
            run_s7_tail_sample_preloaded(&scx, lm_pre);
        }
        if super::copy_ro_u32(n_layers) > 0 && !cx.is_barrier_walk() && fresh_bx() == 0 && fresh_tid() == 0 {
            let (s7_base, _) = s7_ctr_base_and_gen(cx.dt);
            if s7_base != 0 {
                ptx_asm!(
                    "red.release.gpu.global.add.u32 [%0], 1;",
                    in("l") s7_base,
                    clobber("memory"),
                );
            }
        }
        ptx_asm!("", clobber("memory"));
        b_tail!(last, TAIL_POST_DOWN + 2);
    } else {
        if STAGE3_F1_LANDED {
            {
                let scx = stage_cx(cx);
                super::fused_st_hc_down::run_fused_norm_down(&scx, super::fused_st_hc_down::HEAD_TAP);
            }
            b_tail!(1);
        } else {
            { let scx = stage_cx(cx); super::fused_st_hc_norm::run(&scx, super::fused_st_hc_norm::HEAD_TAP); } b_tail!(1);
            { let scx = stage_cx(cx); super::fused_st_hc_down::run(&scx, super::fused_st_hc_down::HEAD_TAP); } b_tail!(2);
            if !MERGE_M4_LANDED {
                { let scx = stage_cx(cx); super::fused_st_silu_scale::run(&scx, 0); } b_tail!(3);
            }
        }
        if STAGE3_F7_LANDED {
            { let scx = stage_cx(cx); super::fused_st_hc_up::run(&scx, super::fused_st_hc_up::HEAD_TAP); }
            b_tail!(TAIL_POST_DOWN + 1);
            {
                let scx = stage_cx(cx);
                super::fused_st_sample::run_fused_collapse_sample_reduce(&scx);
            }
            ptx_asm!("", clobber("memory"));
            b_tail!(last, TAIL_POST_DOWN + 2);
        } else {
            { let scx = stage_cx(cx); super::fused_st_hc_up::run(&scx, super::fused_st_hc_up::HEAD_TAP); }   b_tail!(TAIL_POST_DOWN + 1);
            { let scx = stage_cx(cx); super::fused_st_collapse::run(&scx, 0); }
            b_tail!(TAIL_POST_DOWN + 2);
            { let scx = stage_cx(cx); super::fused_st_sample::run(&scx, 0); }    b_tail!(TAIL_POST_DOWN + 3);
            { let scx = stage_cx(cx); super::fused_st_lm_reduce::run(&scx, 0); } b_tail!(last, TAIL_POST_DOWN + 4);
        }
    }
    k0_u.wrapping_add(decode_k_at(3, n_layers, TAIL_STAGES)) as u64
}


/// One w-row prefill round as a callable device body — the `PRE_W`-row sibling
/// of `decode_round` and the ONLY leg `fused_prefill` runs.
///
/// Same nine-slot ABI, same `stage_sync` odometer, same per-layer stage order as
/// the decode leg, because the prefill lane executes the same program at 16 rows
/// per boundary (P0-C2's stage table: HC-attn, the GDN or QSA branch, out-proj,
/// the residual mix, HC-ffn, gate/up, router, GU, DOWN, mix). What differs:
///
/// * every body is the `run_pre` twin, which reads its operands through the
///   `P_*` window instead of the `S_*` one and refuses loudly (never silently)
///   when a guard fires;
/// * a CHUNK launch runs no head tail — the chunk lane does not sample (BRIEF
///   2.4), so its bill is the decode leg minus `TAIL_STAGES`; the SEED-TAIL
///   launch (HED1, `n_layers == 0`, `n_bound` passed explicitly) spends the
///   SAME total on a body-free trunk walk plus the seven real head-tail
///   intervals, so the prefill line keeps one `n_bound` for every launch on it
///   (L5) and `n_bound_prefill` itself does not move;
/// * rows `w..PRE_W` are masked, not skipped, so the walk is width-invariant.
///
/// Arguments carry exactly the `decode_round` meanings (L5):
/// * `n_bound` — **the LAUNCH's total** (`n_bound_prefill(n_layers)`), not a
///   leg's. Only `k == n_bound` is `last` and advances the epoch; stamping the
///   body with any other total strands every later target in the past, which is
///   a hang on replay 1 and not a diff.
/// * `base`    — `epoch * n_bound`, read ONCE by the caller at entry: the epoch
///   may not move underneath the round's own targets.
/// * `k0`      — boundaries already executed in THIS launch: 0 for the served
///   chunk launch. Prefill has no prefix leg (`fused_compose` chains a draft
///   prefix; a chunk launch chains nothing, and `AKS_SPEC=0 AKS_MTP=0`).
/// * `bank`    — `PREFILL_BANK` (2). Passing it rather than hard-coding keeps
///   the odometer law legible: the round is bank-agnostic, the LAUNCH owns the
///   bank.
///
/// The boundary macro is `bp!()` and not a second `b!()`: S09's census greps the
/// textual `b!();` sites of the decode body to re-price 973, and the prefill
/// walk must stay separately countable. Its count is pinned by the `PRE_B_*`
/// walk below, which is the same derived-never-typed shape as the `LEAD_B_*`
/// census — that gate, not a comment, is what makes 966 truthful.
/// Local zero-spill detector for Wide-`W` (`n > 16`) or packed-row (`PR_MODE != 0`) PLE.
/// Read locally inside `l == 0` / `l == 1` so no extra predicate spans `while l < n_layers`.
#[inline(always)]
unsafe fn prefill_ple_is_wide(scx: &Ctx) -> bool {
    if scx.args == 0 || scx.is_barrier_walk() {
        return false;
    }
    let ple_n = scx.a64(P_PLE_GATHER as usize * ARG_STRIDE + 0);
    let ple_mode = scx.a64(P_PLE_GATHER as usize * ARG_STRIDE + 9);
    ple_mode != 0 || ple_n > PRE_W as u64
}

/// Zero-spill M5 merged narrow (`width <= 16`) `P_PLE_KEY + P_PLE_VALUE` runner for
/// `prefill_round` (non-wide path), `verify_round` (`VERIFY_W = 8`), and `batch_decode_round`
/// (`PRE_W = 16`). Separates `key` and `val` with a `ptx_asm!` lifetime fence and computes
/// `val`'s starting virtual CTA directly from `bx` (bit-for-bit identical to the chained
/// `vb` loop across all `376` CTAs, with `0` pointers or `vb` carried across blocks).
#[inline(always)]
unsafe fn run_merged_ple_key_val_narrow_impl<const FROM_BATCH_AUX: bool>(cx: &Ctx, width: u32) {
    const P_PLE_KEY_BASE: usize = P_PLE_KEY as usize * ARG_STRIDE;
    const P_PLE_VALUE_BASE: usize = P_PLE_VALUE as usize * ARG_STRIDE;
    const KEY_NV: u32 = super::fused_st_ple_key::GRID.0 * super::fused_st_ple_key::GRID.1;
    const VAL_NV: u32 = super::fused_st_ple_value::GRID.0 * super::fused_st_ple_value::GRID.1;
    const CTAS_U: u32 = FUSED_CTAS as u32;
    const KEY_REM: u32 = KEY_NV % CTAS_U;

    {
        let kscx = stage_cx(cx);
        let wk = if FROM_BATCH_AUX {
            batch_live_rows(&kscx)
        } else {
            width
        };
        if let Some(n_u) = super::fused_st_ple_key::validate_pre_w(&kscx, wk) {
            super::fused_st_ple_key::run_pre_vcta_range::<P_PLE_KEY_BASE>(
                kscx.args,
                kscx.tid as u32,
                kscx.bx as u32,
                KEY_NV,
                n_u,
            );
        }
    }
    ptx_asm!("", clobber("memory"));
    {
        let vscx = stage_cx(cx);
        let wv = if FROM_BATCH_AUX {
            batch_live_rows(&vscx)
        } else {
            width
        };
        if let Some(n_u) = super::fused_st_ple_value::validate_pre_w(&vscx, wv) {
            let bx_v = vscx.bx as u32;
            let val_vb0 = if KEY_REM == 0 {
                bx_v
            } else if bx_v >= KEY_REM {
                bx_v - KEY_REM
            } else {
                bx_v + (CTAS_U - KEY_REM)
            };
            super::fused_st_ple_key::run_pre_vcta_range::<P_PLE_VALUE_BASE>(
                vscx.args,
                vscx.tid as u32,
                val_vb0,
                VAL_NV,
                n_u,
            );
        }
    }
}

#[inline(always)]
unsafe fn run_merged_ple_key_val_narrow(cx: &Ctx, width: u32) {
    run_merged_ple_key_val_narrow_impl::<false>(cx, width);
}

#[inline(always)]
pub unsafe fn prefill_round(
    cx: &Ctx,
    n_layers: u32,
    n_bound: u64,
    done: *mut u64,
    grp: *mut u64,
    epoch: *mut u64,
    base: u64,
    k0: u64,
    bank: usize,
) -> u64 {
    prefill_round_impl::<false>(cx, n_layers, n_bound, done, grp, epoch, base, k0, bank)
}

#[inline(always)]
unsafe fn prefill_round_impl<const PUBLISH_ODO: bool>(
    cx: &Ctx,
    n_layers: u32,
    n_bound: u64,
    done: *mut u64,
    grp: *mut u64,
    epoch: *mut u64,
    base: u64,
    k0: u64,
    bank: usize,
) -> u64 {
    let _ = base;
    let nb = n_bound as u32;
    let k0_u = k0 as u32;
    let k0_bp = if bank == MIXED_BANK { n_layers } else { k0_u };
    const K_PLE0: u32 = 1 + BPL_GDN_PRE;
    const QSA_KV_OFF: u32 = 3 + (if !MERGE_M23_LANDED { 1 } else { 0 }) + 1;
    const GDN_CONV_OFF: u32 = 4 + (if !MERGE_GDN_CONV_L2 { 2 } else { 0 }) + 1;
    const POST_COMB1: u32 = 1 + (if !MERGE_M6_LANDED { 1 } else { 0 });
    const POST_ROUTER: u32 = POST_COMB1 + 4 + ROUTER_INTERNAL_PRE;
    macro_rules! bp {
        (tail, $nb_t:expr, $kt:expr) => {{
            super::stage_sync_k_ep(done, grp, epoch, $nb_t, $kt, bank, false);
        }};
        ($mode:expr, $idx:expr, $off:expr) => {{
            super::stage_sync_verify_ep(done, grp, epoch, nb, k0_bp, $mode, $idx, $off, bank);
        }};
    }
    macro_rules! bp_arrive {
        (0) => {{
            let d_arr = verify_done_no_cse::<0>(done);
            super::stage_arrive_verify(d_arr, grp, bank);
        }};
        (1) => {{
            let d_arr = verify_done_no_cse::<1>(done);
            super::stage_arrive_verify(d_arr, grp, bank);
        }};
        (2) => {{
            let d_arr = verify_done_no_cse::<2>(done);
            super::stage_arrive_verify(d_arr, grp, bank);
        }};
        (3) => {{
            let d_arr = verify_done_no_cse::<3>(done);
            super::stage_arrive_verify(d_arr, grp, bank);
        }};
    }
    macro_rules! bp_wait {
        ($mode:expr, $idx:expr, $off:expr) => {{
            super::stage_wait_verify_ep(done, epoch, nb, k0_bp, $mode, $idx, $off, bank);
        }};
    }

    if n_layers != 0 {
        let scx = stage_cx(cx);
        super::fused_st_embed::run_pre(&scx, 0);
    }
    bp_arrive!(3);
    if n_layers > 0 {
        prefetch_hc_down_4slab(cx, 0, super::MG_W_HCA_DOWN);
    }
    bp_wait!(0, 0, 1);

    let mut l = 0u32;
    while l < n_layers {
        if l == 1 {
            if MERGE_M6_LANDED {
                // Materialize Layer-0 post-MoE combine (`b.res += b.attn * 2*sig(b.inject*0.25)`,
                // all Slab A) before Layer-1 PLE (`P_PLE_GATHER`/`P_PLE_KEY`/`P_PLE_VALUE` touch
                // Slab B2 / `b.ple_emb_narrow` only; the Wide-W `sub_bar_sync` and the closing
                // `bp_wait!(0, 0, K_PLE0 + 1)` grid barrier make `b.res` globally visible before
                // `P_PLE_GATE` reads it).
                let mut cscx = stage_cx(cx);
                let mut args_u = cscx.args;
                let mut l_u = HC_FFN_TAP;
                ptx_asm!("", inout("+l") args_u, inout("+r") l_u, clobber("memory"));
                cscx.args = args_u;
                super::fused_st_combine_mega::run_pre(&cscx, l_u);
                ptx_asm!("", clobber("memory"));
            }
            {
                let scx = stage_cx(cx);
                if prefill_ple_is_wide(&scx) {
                    // Wide-`W` / packed-row PLE (`WIDE_W_ABI_CONTRACT.md` §1.2, §3.2):
                    // Slab B2 (`b.ple_emb`) aliases Slab B1 (`b.xn_bf16`) and Slab B5 (`MoE`),
                    // so Layer 0 skipped PLE overlap and we execute `P_PLE_GATHER` cleanly
                    // right here at `l == 1`, synchronize across all 376 CTAs via `sub_bar_sync`
                    // (`PS_SUB_DONE`/`PS_SUB_GRP` quiescent after Layer 0's closing `bp_wait!()`),
                    // and run `P_PLE_KEY` + `P_PLE_VALUE` before the single `bp_wait!()` -> `P_PLE_GATE`.
                    let sub_done = scx.ap::<u64>(P_GDN_STEP as usize * ARG_STRIDE + 18);
                    let sub_grp = scx.ap::<u64>(P_GDN_STEP as usize * ARG_STRIDE + 19);
                    if sub_done.is_null() || sub_grp.is_null() {
                        super::refuse_trap();
                    }
                    let mut sub_target =
                        (super::ld_relaxed_gpu_u64(sub_done) / FUSED_INC) * FUSED_INC;
                    super::fused_st_ple_gather::run_pre(&scx, 1);
                    super::sub_bar_sync(scx.bx, scx.tid, sub_done, sub_grp, &mut sub_target);
                    {
                        let kscx = stage_cx(cx);
                        super::fused_st_ple_key::run_pre(&kscx, 1);
                    }
                    thread::sync_threads();
                    {
                        let vscx = stage_cx(cx);
                        super::fused_st_ple_value::run_pre(&vscx, 1);
                    }
                } else {
                    run_merged_ple_key_val_narrow(cx, PRE_W);
                }
            }
            bp_arrive!(3);
            prefetch_dt_ple_gate_norms(cx);
            bp_wait!(0, 0, K_PLE0 + 1);
            { let (scx, sl) = stage_enter(cx, l); super::fused_st_ple_gate::run_pre(&scx, sl); }
            bp_arrive!(3);
            prefetch_dt_slot_wide_bytes(cx, super::MG_D_PLE_CONVW, 81_920);
            bp_wait!(0, 0, K_PLE0 + PLE_STAGES_PRE - 1);
            { let (scx, sl) = stage_enter(cx, l); super::fused_st_ple_conv::run_pre(&scx, sl); }
            bp_arrive!(3);
            prefetch_hc_down_4slab(cx, 1, super::MG_W_HCA_DOWN);
            bp_wait!(0, 0, K_PLE0 + PLE_STAGES_PRE);
        }
        // ---- +1..+3 attention-half hc_mix on the attn tap -----------------
        {
            let (scx, sl) = stage_enter(cx, l);
            super::fused_st_hc_norm::run_pre(&scx, sl);
            if sl == 0 && n_layers >= 2 && !prefill_ple_is_wide(&scx) {
                let scx2 = stage_cx(cx);
                super::fused_st_ple_gather::prefetch_l0_pre_at_w(&scx2, 64, PRE_W);
            }
        }
        bp_arrive!(0);
        prefetch_hc_down_4slab(cx, l, super::MG_W_HCA_DOWN);
        bp_wait!(1, l, 1);
        if l == 6 || l == 16 || l == 26 || l == 36 || l == 46 {
            let (scx, sl) = stage_enter(cx, l - 1);
            maybe_capture_draft_tap(&scx, sl, true);
        }
        { let (scx, sl) = stage_enter(cx, l); super::fused_st_hc_down::run_pre(&scx, sl); }
        bp_arrive!(1);
        prefetch_hc_up_wide(cx, l, super::MG_W_HCA_UP);
        bp_wait!(1, l, 2);
        { let (scx, sl) = stage_enter(cx, l); super::fused_st_hc_up::run_pre(&scx, sl); }
        // Perturb `l` by `%ctaid.y` (`== 0` on 1D grid) so `ptxas` Global CSE never spills `(l & 3)`
        // across `bp_arrive`/`bp_wait` (mirrors `verify_round` / `batch_decode_round` zero-spill guard).
        let l_br: u32;
        ptx_asm!(
            "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; sub.u32 %0, %1, %%y; }",
            out("=r") l_br,
            in("r") l,
        );
        bp_arrive!(2);
        if (l_br & 3) == 3 {
            prefetch_qsa_qkv_wide(cx, l);
        } else {
            prefetch_gdn_multi_wide(cx, l);
        }
        bp_wait!(1, l, 3);
        // ---- +4..+8 the branch: 12 QSA layers (4), 36 GDN layers (3) ------
        if (l_br & 3) == 3 {
            { let (scx, sl) = stage_enter(cx, l); super::fused_st_qsa_q::run_pre(&scx, sl); }
            { let (scx, sl) = stage_enter(cx, l); super::fused_st_qsa_kv::run_pre(&scx, sl); }     bp!(1, l, QSA_KV_OFF);
            { let (scx, sl) = stage_enter(cx, l); super::fused_st_qsa_prep::run_pre(&scx, sl); }   bp!(1, l, QSA_KV_OFF + 1);
            { let (scx, sl) = stage_enter(cx, l); super::fused_st_attn_part::run_pre(&scx, sl); }  bp!(1, l, QSA_KV_OFF + 2);
            { let (scx, sl) = stage_enter(cx, l); super::fused_st_attn_merge::run_pre(&scx, sl); }
            bp_arrive!(3);
            prefetch_pre_out_proj_wide(cx, l, super::MG_W_QSA_O);
            bp_wait!(1, l, QSA_KV_OFF + 3);
        } else {
            {
                let (mut scx, mut l_u) = stage_enter(cx, l);
                let mut args_u = scx.args;
                ptx_asm!("", inout("+l") args_u, inout("+r") l_u, clobber("memory"));
                scx.args = args_u;
                super::fused_st_gdn_multi::run_pre(&scx, l_u);
            }
            bp_arrive!(3);
            prefetch_wt_slot_wide_bytes(cx, l, super::MG_W_GDN_CONV, 81_920);
            bp_wait!(1, l, 4);
            { let (scx, sl) = stage_enter(cx, l); super::fused_st_gdn_conv::run_pre(&scx, sl); }
            bp_arrive!(3);
            prefetch_pre_gdn_step_wave0(cx, l);
            bp_wait!(1, l, GDN_CONV_OFF);
            { let (scx, sl) = stage_enter(cx, l); super::fused_st_gdn_step::run_pre(&scx, sl); }
            bp_arrive!(3);
            prefetch_pre_out_proj_wide(cx, l, super::MG_W_GDN_OUT);
            bp_wait!(1, l, GDN_CONV_OFF + 1);
        }
        // ---- +9,+10 out projection (M6 folds P_COMBINE into next hc_norm) --
        { let (scx, sl) = stage_enter(cx, l); super::fused_st_out_proj::run_pre(&scx, sl); }
        bp_arrive!(0);
        prefetch_hc_norm_40k(cx, l, super::MG_W_HCF_NORM);
        bp_wait!(2, l, 1);
        // ---- +11..+13 FFN-half hc_mix + Layer 0 PLE Phase-B overlap -------
        {
            let (scx, sl) = stage_enter(cx, HC_FFN_TAP + l);
            super::fused_st_hc_norm::run_pre(&scx, sl);
            if l == 0 && n_layers >= 2 && !prefill_ple_is_wide(&scx) {
                let scx2 = stage_cx(cx);
                super::fused_st_ple_gather::run_pre_overlap_at_w(&scx2, 64, PRE_W);
            }
        }
        bp_arrive!(0);
        prefetch_hc_down_4slab(cx, l, super::MG_W_HCF_DOWN);
        bp_wait!(2, l, POST_COMB1 + 1);
        { let (scx, sl) = stage_enter(cx, HC_FFN_TAP + l); super::fused_st_hc_down::run_pre(&scx, sl); }
        bp_arrive!(1);
        prefetch_hc_up_wide(cx, l, super::MG_W_HCF_UP);
        bp_wait!(2, l, POST_COMB1 + 2);
        { let (scx, sl) = stage_enter(cx, HC_FFN_TAP + l); super::fused_st_hc_up::run_pre(&scx, sl); }
        bp_arrive!(2);
        prefetch_moe_gateup_wide(cx, l);
        bp_wait!(2, l, POST_COMB1 + 3);
        // ---- +14 shared gate/up + router logits ---------------------------
        { let (scx, sl) = stage_enter(cx, l); super::fused_st_moe_gateup::run_pre(&scx, sl); } bp!(2, l, POST_COMB1 + 4);
        // ---- +15..+17 router + quant_shared (+P4: shdown moved into +18) ---
        {
            let (scx, sl) = stage_enter(cx, l);
            let (k0_r, nb_r) = if bank == MIXED_BANK {
                let mut nl_f = n_layers;
                let mut nb_f = nb;
                ptx_asm!("", inout("+r") nl_f, inout("+r") nb_f, clobber("memory"));
                let k0_m = n_bound_composed(nl_f, super::fused_draft::DRAFT_LAYERS);
                let nb_m = if nb_f == 0 {
                    k0_m + n_bound_prefill(nl_f)
                } else {
                    nb_f
                };
                (k0_m, nb_m)
            } else {
                (k0_u, nb)
            };
            let k_router = k0_r + verify_k_at(2, sl, POST_COMB1 + 4);
            super::fused_st_moe_router::run_pre(&scx, sl, k_router as u64, nb_r, bank);
        }
        thread::sync_threads();
        { let (scx, sl) = stage_enter(cx, l); super::fused_st_quant_shared::run_pre(&scx, sl); }
        bp_arrive!(0);
        prefetch_pre_active_expert_wide(cx, l);
        bp_wait!(2, l, POST_ROUTER + 1);
        // ---- +18..+20 experts + P4 shdown, plus Layer 47 M6-A P_COMBINE ----
        { let (scx, sl) = stage_enter(cx, l); super::fused_st_moe_gu::run_pre(&scx, sl); }
        {
            let (mut scx, mut l_u) = stage_enter(cx, l);
            let mut args_u = scx.args;
            ptx_asm!("", inout("+l") args_u, inout("+r") l_u, clobber("memory"));
            scx.args = args_u;
            super::fused_st_moe_shdown::run_pre(&scx, l_u);
        }
        bp_arrive!(1);
        prefetch_pre_active_expert_wide_down(cx, l);
        bp_wait!(2, l, POST_ROUTER + 2);
        { let (scx, sl) = stage_enter(cx, l); super::fused_st_moe_down::run_pre(&scx, sl); }
        bp_arrive!(2);
        let l_next = l + 1;
        if l_next < n_layers {
            if l_next != 1 {
                prefetch_hc_down_4slab(cx, l_next, super::MG_W_HCA_DOWN);
            } else {
                prefetch_ple_key_val_wave0(cx);
            }
        }
        let l_wait: u32;
        ptx_asm!(
            "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; sub.u32 %0, %1, %%y; add.s32 %0, %0, -1; }",
            out("=r") l_wait,
            in("r") l_next,
        );
        bp_wait!(2, l_wait, POST_ROUTER + 3);
        l = l_next;
    }
    if n_layers == 0 {
        // Keep `nb` as raw kernel param (resolved inside `stage_sync_k_ep_ret` for
        // `MIXED_BANK && nb == 0 -> n_bound_mixed(0, DRAFT_LAYERS)`) so ZERO computed `nb_t`
        // lives across the 6 seed-tail stages (`hc_norm..lm_reduce`) in `fused_mixed`.
        const K0_MIXED_L0: u32 = n_bound_composed(0, super::fused_draft::DRAFT_LAYERS);
        const NB_MIXED_L0: u32 = n_bound_mixed(0, super::fused_draft::DRAFT_LAYERS);
        const PREFILL_1HOP_OFF_BYTES: usize = PREFILL_BANK * 16 * 8 + 64;
        const _: () = assert!(PREFILL_1HOP_OFF_BYTES == 320);
        let mut kt = (if bank == MIXED_BANK { K0_MIXED_L0 } else { k0_u }) + 1;
        {
            let mut nb_l = nb;
            unsafe {
                ptx_asm!("", inout("+r") nb_l, clobber("memory"));
            }
            let nb_loop = if bank == MIXED_BANK && nb_l == 0 { NB_MIXED_L0 } else { nb_l };
            if bank == PREFILL_BANK && !cx.is_barrier_walk() {
                if kt + TAIL_STAGES_PRE < nb_loop {
                    // O(1) bulk 1-hop counter fast-forward across all `skip` empty trunk steps on
                    // `PREFILL_BANK` (`[done + 320]`, untouched `grp`/`done[32]`/`epoch` until `last`),
                    // followed by ONE split-phase barrier overlapped with `MG_D_HCH_DOWN` L2 prefetch.
                    let k_end = nb_loop - TAIL_STAGES_PRE;
                    let skip = (k_end - 1) - kt;
                    unsafe {
                        if skip > 0 && fresh_tid() == 0 {
                            let mut d_ff = done;
                            ptx_asm!("", inout("+l") d_ff, clobber("memory"));
                            ptx_asm!(
                                "red.release.gpu.global.add.u64 [%0 + 320], %1;",
                                in("l") d_ff,
                                in("l") skip as u64,
                                clobber("memory"),
                            );
                        }
                        kt = k_end;
                        bp_arrive!(3);
                        prefetch_dt_hc_down_4slab(cx, super::MG_D_HCH_DOWN);
                        super::stage_wait_k_ep(done, epoch, nb, kt, bank);
                    }
                }
            } else {
                while kt + TAIL_STAGES_PRE < nb_loop {
                    kt += 1;
                    unsafe {
                        super::stage_sync_k_ep(done, grp, epoch, nb, kt, bank, false);
                    }
                }
            }
        }
        // M6-A: `prefill_round` chunk launch kept Layer 47 post-MoE `P_COMBINE`,
        // so `seed_tail` MUST use `run_no_combine` (M4 drops `silu_scale`).
        { let scx = stage_cx(cx); super::fused_st_hc_norm::run_no_combine(&scx, super::fused_st_hc_norm::HEAD_TAP); } kt += 1; bp!(tail, nb, kt);
        { let scx = stage_cx(cx); super::fused_st_hc_down::run(&scx, super::fused_st_hc_down::HEAD_TAP); }           kt += 1; bp!(tail, nb, kt);
        { let scx = stage_cx(cx); super::fused_st_hc_up::run(&scx, super::fused_st_hc_up::HEAD_TAP); } kt += 1; bp!(tail, nb, kt);
        { let scx = stage_cx(cx); super::fused_st_collapse::run(&scx, 0); } kt += 1;
        if bank == PREFILL_BANK && !cx.is_barrier_walk() {
            unsafe {
                bp_arrive!(3);
                prefetch_dt_slot_wide_bytes(cx, super::MG_D_LMHEAD, 635_699_200);
                super::stage_wait_k_ep(done, epoch, nb, kt, bank);
            }
        } else {
            bp!(tail, nb, kt);
        }
        { let scx = stage_cx(cx); super::fused_st_sample::run(&scx, 0); }    kt += 1; bp!(tail, nb, kt);
        { let scx = stage_cx(cx); super::fused_st_lm_reduce::run(&scx, 0); } kt += 1;
        let eph_last = super::stage_sync_k_ep_ret(done, grp, epoch, nb, kt, bank, true);
        if PUBLISH_ODO {
            let mut nb_p = nb;
            ptx_asm!("", inout("+r") nb_p, clobber("memory"));
            let nb_pub = if bank == MIXED_BANK && nb_p == 0 { NB_MIXED_L0 } else { nb_p };
            cx.publish_odo(done, eph_last, nb_pub, bank);
        }
        return kt as u64;
    }
    {
        let (mut scx, mut l_u) = stage_enter(cx, (HC_FFN_TAP - 1) + n_layers);
        let mut args_u = scx.args;
        ptx_asm!("", inout("+l") args_u, inout("+r") l_u, clobber("memory"));
        scx.args = args_u;
        super::fused_st_combine_mega::run_pre(&scx, l_u);
    }
    let eph_last =
        super::stage_sync_verify_last_ep_ret(done, grp, epoch, nb, k0_bp, 3, n_layers, 1, bank);
    if PUBLISH_ODO {
        cx.publish_odo(done, eph_last, nb, bank);
    }
    let k0_ret = if bank == MIXED_BANK {
        n_bound_composed(n_layers, super::fused_draft::DRAFT_LAYERS)
    } else {
        k0_u
    };
    (k0_ret + n_bound_prefill(n_layers)) as u64
}

/// 1-warp linear-chain greedy accept walk inside `fused_verify` (`p2_13` / `p2_11`).
/// Compares `d_verify_tokens[0..live_rows]` (`S_LM_REDUCE + 34`) against
/// `d_tok_bank[1..live_rows]` (`P_EMBED + 1`) and writes
/// `VGDN_ACCEPT_META[0..2] = [accepted_drafts, correction_tok]`.
#[inline(always)]
unsafe fn verify_accept_walk(cx: &Ctx, live_rows: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    const V_LM_OUT: usize = S_LM_REDUCE as usize * ARG_STRIDE + 34;
    const P_EMB_TOKS: usize = P_EMBED as usize * ARG_STRIDE + 1;
    let tgt = cx.ap::<u32>(V_LM_OUT) as *const u32;
    let prop = cx.ap::<u32>(P_EMB_TOKS) as *const u32;
    let meta = cx.ap::<u32>(VGDN_ACCEPT_META);
    if tgt.is_null()
        || prop.is_null()
        || meta.is_null()
        || live_rows == 0
        || live_rows > VERIFY_W
    {
        ptx_asm!("trap;");
    }
    if cx.bx != 0 || cx.tid >= 32 {
        return;
    }
    let lane = cx.tid;
    let cols = live_rows as usize;
    let live = lane >= 1 && lane < cols;
    let tok = if live { *prop.add(lane) } else { 0u32 };
    let my_tgt = if lane < cols { *tgt.add(lane) } else { 0u32 };
    let mut cur = 0usize;
    let mut depth = 0u32;
    let force_miss = ((cx.aux >> 4) & 1) != 0;
    if !force_miss {
        let mut step = 0usize;
        while step < (VERIFY_W as usize) - 1 {
            let want: u32;
            ptx_asm!(
                "shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;",
                out("=r") want,
                in("r") my_tgt,
                in("r") cur as u32,
            );
            let hits = warp::ballot(live && (lane - 1) == cur && tok == want);
            if hits == 0 {
                break;
            }
            let child = hits.trailing_zeros() as usize;
            cur = child;
            depth += 1;
            step += 1;
        }
    }
    let correction: u32;
    ptx_asm!(
        "shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;",
        out("=r") correction,
        in("r") my_tgt,
        in("r") cur as u32,
    );
    if lane == 0 {
        *meta.add(0) = depth;
        *meta.add(1) = correction;
    }
}

/// One multi-row (`VERIFY_W = 8`, `live_rows in 1..=8`) target verify pass as a callable
/// device body, executing `n_bound_verify(n_layers)` boundaries (`976` at `48` layers):
/// `1` embed + `20 * n_layers` trunk (with zero-barrier `[5,15,25,35,45]` tap capture)
/// + `5` PLE (`l == 1`) + `7` multi-row head tail + `3` epilogue commit stages
/// (`verify_accept_walk` -> `gdn_hist::run_commit_accepted` -> `gdn_step::run_commit_accepted`).
#[inline(always)]
unsafe fn verify_live_rows(scx: &Ctx) -> u32 {
    // Re-read & fence `(aux & 0xF)` locally so LLVM cannot hoist `live_rows * 10`
    // across `while l < n_layers` in `verify_round`, then clamp `<= VERIFY_W (8)` AFTER the
    // fence so LLVM statically proves `MAX_M = 8` and dead-code-eliminates all `M > 8`
    // (`hc_down_bf16_weight_once_16` / `hc_up` M16 / MoE M16) arms inside `fused_verify` & `fused_spec_round`.
    let mut lr = (scx.aux & 0xF) as u32;
    ptx_asm!("", inout("+r") lr);
    if lr > VERIFY_W { VERIFY_W } else { lr }
}

/// Zero-live-GPR lookup of the Stage-7C Verify Core (`dt[MG_D_DENSE_PART] + 7_356_416`, `7 MiB + 16 KiB`)
/// and Verify Branch (`dt[MG_D_DENSE_PART] + 7_372_800`, `7 MiB + 32 KiB`) counter banks, plus the active
/// verify generation `v_gen = ld.relaxed.gpu(v_core + 0).wrapping_add(1)`.
const S7C_VERIFY_CORE_CTR_OFF_BYTES: u64 = 7_356_416;   // 7 MiB + 16 KiB
const S7C_VERIFY_BRANCH_CTR_OFF_BYTES: u64 = 7_372_800; // 7 MiB + 32 KiB
/// Stage-7E dedicated Batch Decode counter bank (`dt[MG_D_DENSE_PART] + 7_389_184`, `7 MiB + 48 KiB`),
/// strictly disjoint from Decode (`+0`), Verify Core (`+16 KiB`), Verify Branch (`+32 KiB`),
/// and Draft (`+64 KiB`, `7_405_568`):
/// - `+128 B`: `b_hc_lo_ctr` (`+80`/tap inside `run_s7c_verify_norm_down_up`)
/// - `+256 B`: `b_hc_xn_ctr` (`+376`/tap inside `run_s7c_verify_norm_down_up`)
/// - `+384 B`: `b_sub_bar_ctr` (`+376`/call for `l == 0` FFN & `M = 9..=16` HC sub-barriers)
const S7E_BATCH_CORE_CTR_OFF_BYTES: u64 = 7_389_184; // 7 MiB + 48 KiB
const S7E_BATCH_SUB_BAR_OFF_BYTES: u64 = 384;
const _: () = assert!(
    S7C_VERIFY_CORE_CTR_OFF_BYTES == S7_CTR_BASE_OFF_BYTES + 16_384
        && S7C_VERIFY_BRANCH_CTR_OFF_BYTES == S7_CTR_BASE_OFF_BYTES + 32_768
        && S7E_BATCH_CORE_CTR_OFF_BYTES == S7_CTR_BASE_OFF_BYTES + 49_152
        && S7E_BATCH_CORE_CTR_OFF_BYTES + 16_384 <= super::fused_draft::D_CTR_BASE_OFF_BYTES
        && S7E_BATCH_SUB_BAR_OFF_BYTES >= 384
        && S7E_BATCH_SUB_BAR_OFF_BYTES + 128 <= 16_384
        && S7E_BATCH_CORE_CTR_OFF_BYTES + 16_384 <= 8 * 1024 * 1024,
    "S7C/S7E verify and batch counter banks must sit strictly disjoint inside [7..8 MiB) d_dense_part"
);

#[inline(always)]
unsafe fn s7e_batch_core_base(dt: u64) -> u64 {
    if dt == 0 {
        return 0;
    }
    let p = *(dt as *const u64).add(super::MG_D_DENSE_PART);
    if p == 0 {
        0
    } else {
        p + S7E_BATCH_CORE_CTR_OFF_BYTES
    }
}

#[inline(always)]
unsafe fn s7e_batch_sub_bar_ctr(dt: u64) -> *mut u64 {
    let base = s7e_batch_core_base(dt);
    if base == 0 {
        core::ptr::null_mut()
    } else {
        (base + S7E_BATCH_SUB_BAR_OFF_BYTES) as *mut u64
    }
}

/// 1-hop 376-CTA lock-free monotonic sub-barrier on `b_sub_bar_ctr` (`+376`/call) with
/// full SM120 all-256-thread `bar.sync 0, 256; fence.acquire.gpu;`. Used inside
/// `batch_decode_round` for `l == 0` FFN HC (preserving `ple_gather::run_batched_overlap_at`)
/// and `M = 9..=16` HC fallback so `BATCH_BANK` stays strictly width-invariant at `358` bars.
#[inline(always)]
unsafe fn batch_sub_bar_376(ctr: *mut u64) {
    if ctr.is_null() {
        super::refuse_trap();
    }
    thread::sync_threads();
    if fresh_tid() == 0 {
        let old = super::atom_release_gpu_add_u64(ctr);
        let tgt = (old / (FUSED_CTAS as u64) + 1) * (FUSED_CTAS as u64);
        while super::ld_relaxed_gpu_u64(ctr) < tgt {}
    }
    thread::sync_threads();
    ptx_asm!("fence.acquire.gpu;", clobber("memory"));
}

#[inline(always)]
unsafe fn s7c_verify_ctr_bases_and_gen(dt: u64) -> (u64, u64, u32) {
    if dt == 0 {
        return (0, 0, 0);
    }
    let p = *(dt as *const u64).add(super::MG_D_DENSE_PART);
    if p == 0 {
        return (0, 0, 0);
    }
    let v_core = p + S7C_VERIFY_CORE_CTR_OFF_BYTES;
    let v_branch = p + S7C_VERIFY_BRANCH_CTR_OFF_BYTES;
    let cur: u32;
    ptx_asm!("ld.relaxed.gpu.global.u32 %0, [%1];", out("=r") cur, in("l") v_core);
    (v_core, v_branch, cur.wrapping_add(1))
}

/// Closed-form boundary ordinal completed before layer `l` starts in `prefill_round` (`k0 = 0`).
#[inline(always)]
pub const fn verify_k_before_layer(l: u32) -> u32 {
    let ple = if l >= 2 { PLE_STAGES_PRE } else { 0 };
    1 + BPL_QSA_PRE * n_qsa_layers(l) + BPL_GDN_PRE * n_gdn_layers(l) + ple
}

/// Closed-form boundary ordinal completed before layer `l` starts in Stage-7E `batch_decode_round` (`k0 = 0`).
#[inline(always)]
pub const fn verify_k_before_layer_batch(l: u32) -> u32 {
    let ple = if l >= 2 { PLE_STAGES_PRE } else { 0 };
    1 + BPL_QSA_BATCH * n_qsa_layers(l) + BPL_GDN_BATCH * n_gdn_layers(l) + ple
}

/// Closed-form boundary ordinal completed before layer `l` starts in Stage-7C/7D `verify_round` (`k0 = 0`).
#[inline(always)]
pub const fn verify_k_before_layer_s7c(l: u32) -> u32 {
    let emb = if STAGE7D_VERIFY_F1_LANDED && STAGE7C_VERIFY_HC_LANDED && l > 0 {
        0
    } else {
        1
    };
    let ple = if l >= 2 { PLE_STAGES_VER } else { 0 };
    emb + BPL_QSA_VER * n_qsa_layers(l) + BPL_GDN_VER * n_gdn_layers(l) + ple
}

/// Closed-form boundary ordinal in `prefill_round` / `verify_round` / `batch_decode_round` (`k0 = 0`)
/// parameterized by compile-time `mode`:
/// - `0`: constant ordinal (`off` is the exact ordinal `k`)
/// - `1`: prefill inside layer `l = idx`, after the `l == 1` PLE block
/// - `2`: prefill inside layer `l = idx`, after the QSA/GDN branch merge
/// - `3`: prefill tail after `while l < n_layers` (`idx = n_layers`)
/// - `4`: Stage-7C/7D verify inside layer `l = idx`, after the `l == 1` PLE block
/// - `5`: Stage-7C/7D verify inside layer `l = idx`, after the QSA/GDN branch merge
/// - `6`: Stage-7C/7D verify head tail / epilogue after `while l < n_layers` (`idx = n_layers`)
/// - `7`: Stage-7E batch decode inside layer `l = idx`, after the `l == 1` PLE block
/// - `8`: Stage-7E batch decode inside layer `l = idx`, after the QSA/GDN branch merge
/// - `9`: Stage-7E batch decode head tail after `while l < n_layers` (`idx = n_layers`)
#[inline(always)]
pub const fn verify_k_at(mode: u32, idx: u32, off: u32) -> u32 {
    const QSA_BRANCH_END: u32 = 3 + (if !MERGE_M23_LANDED { 1 } else { 0 }) + 4;
    const GDN_BRANCH_END: u32 = 3 + 1 + (if !MERGE_GDN_CONV_L2 { 2 } else { 0 }) + 1 + 1;
    const QSA_BRANCH_END_VER: u32 = VER_HC_ATTN + VER_QSA_ARM;
    const GDN_BRANCH_END_VER: u32 = VER_HC_ATTN + VER_GDN_ARM;
    const QSA_BRANCH_END_BAT: u32 = BATCH_HC_ATTN + BATCH_QSA_ARM;
    const GDN_BRANCH_END_BAT: u32 = BATCH_HC_ATTN + BATCH_GDN_ARM;
    const VER_EMB_LOOP: u32 = if STAGE7D_VERIFY_F1_LANDED && STAGE7C_VERIFY_HC_LANDED {
        0
    } else {
        1
    };
    if mode == 0 {
        off
    } else if mode == 1 {
        let ple = if idx >= 1 { PLE_STAGES_PRE } else { 0 };
        1 + BPL_QSA_PRE * n_qsa_layers(idx) + BPL_GDN_PRE * n_gdn_layers(idx) + ple + off
    } else if mode == 2 {
        let ple = if idx >= 1 { PLE_STAGES_PRE } else { 0 };
        let br = if (idx & 3) == 3 {
            QSA_BRANCH_END
        } else {
            GDN_BRANCH_END
        };
        1 + BPL_QSA_PRE * n_qsa_layers(idx) + BPL_GDN_PRE * n_gdn_layers(idx) + ple + br + off
    } else if mode == 3 {
        verify_k_before_layer(idx) + off
    } else if mode == 4 {
        let ple = if idx >= 1 { PLE_STAGES_VER } else { 0 };
        VER_EMB_LOOP
            + BPL_QSA_VER * n_qsa_layers(idx)
            + BPL_GDN_VER * n_gdn_layers(idx)
            + ple
            + off
    } else if mode == 5 {
        let ple = if idx >= 1 { PLE_STAGES_VER } else { 0 };
        let br = if (idx & 3) == 3 {
            QSA_BRANCH_END_VER
        } else {
            GDN_BRANCH_END_VER
        };
        VER_EMB_LOOP
            + BPL_QSA_VER * n_qsa_layers(idx)
            + BPL_GDN_VER * n_gdn_layers(idx)
            + ple
            + br
            + off
    } else if mode == 6 {
        verify_k_before_layer_s7c(idx) + off
    } else if mode == 7 {
        let ple = if idx >= 1 { PLE_STAGES_PRE } else { 0 };
        1 + BPL_QSA_BATCH * n_qsa_layers(idx) + BPL_GDN_BATCH * n_gdn_layers(idx) + ple + off
    } else if mode == 8 {
        let ple = if idx >= 1 { PLE_STAGES_PRE } else { 0 };
        let br = if (idx & 3) == 3 {
            QSA_BRANCH_END_BAT
        } else {
            GDN_BRANCH_END_BAT
        };
        1 + BPL_QSA_BATCH * n_qsa_layers(idx)
            + BPL_GDN_BATCH * n_gdn_layers(idx)
            + ple
            + br
            + off
    } else {
        verify_k_before_layer_batch(idx) + off
    }
}

const _: () = {
    const K_PLE0: u32 = 1 + BPL_GDN_PRE;
    const K_PLE0_BATCH: u32 = 1 + BPL_GDN_BATCH;
    const K_PLE0_VER: u32 =
        (if STAGE7D_VERIFY_F1_LANDED && STAGE7C_VERIFY_HC_LANDED {
            0
        } else {
            1
        }) + BPL_GDN_VER;
    const QSA_END_OFF: u32 = 3 + (if !MERGE_M23_LANDED { 1 } else { 0 }) + 4;
    const GDN_END_OFF: u32 = 3 + 1 + (if !MERGE_GDN_CONV_L2 { 2 } else { 0 }) + 2;
    const POST_COMB1: u32 = 1 + (if !MERGE_M6_LANDED { 1 } else { 0 });
    const LAYER_END_OFF: u32 =
        POST_COMB1 + 4 + ROUTER_INTERNAL_PRE + 3 + (if !MERGE_M6_LANDED { 1 } else { 0 });
    const VER_LAYER_END_OFF: u32 = VER_POST_ATTN + VER_HC_FFN + VER_MOE_STAGES;
    const BATCH_LAYER_END_OFF: u32 = BATCH_POST_ATTN + BATCH_HC_FFN + BATCH_MOE_STAGES;
    assert!(verify_k_before_layer(0) == 1);
    assert!(verify_k_before_layer(1) == K_PLE0);
    assert!(verify_k_at(0, 0, K_PLE0 + PLE_STAGES_PRE) == verify_k_at(1, 1, 0));
    assert!(verify_k_before_layer_batch(0) == 1);
    assert!(verify_k_before_layer_batch(1) == K_PLE0_BATCH);
    assert!(verify_k_at(0, 0, K_PLE0_BATCH + PLE_STAGES_PRE) == verify_k_at(7, 1, 0));
    assert!(verify_k_before_layer_s7c(0) == 1);
    assert!(verify_k_before_layer_s7c(1) == K_PLE0_VER);
    assert!(verify_k_at(0, 0, K_PLE0_VER + PLE_STAGES_VER) == verify_k_at(4, 1, 0));
    let mut l = 0u32;
    while l <= 48 {
        if l < 48 {
            let br_end = if (l & 3) == 3 {
                verify_k_at(1, l, QSA_END_OFF)
            } else {
                verify_k_at(1, l, GDN_END_OFF)
            };
            assert!(br_end == verify_k_at(2, l, 0));
            assert!(verify_k_at(2, l, LAYER_END_OFF) == verify_k_before_layer(l + 1));

            let br_end_ver = if (l & 3) == 3 {
                verify_k_at(4, l, VER_HC_ATTN + VER_QSA_ARM)
            } else {
                verify_k_at(4, l, VER_HC_ATTN + VER_GDN_ARM)
            };
            assert!(br_end_ver == verify_k_at(5, l, 0));
            assert!(verify_k_at(5, l, VER_LAYER_END_OFF) == verify_k_before_layer_s7c(l + 1));

            let br_end_bat = if (l & 3) == 3 {
                verify_k_at(7, l, BATCH_HC_ATTN + BATCH_QSA_ARM)
            } else {
                verify_k_at(7, l, BATCH_HC_ATTN + BATCH_GDN_ARM)
            };
            assert!(br_end_bat == verify_k_at(8, l, 0));
            assert!(verify_k_at(8, l, BATCH_LAYER_END_OFF) == verify_k_before_layer_batch(l + 1));
        }
        assert!(verify_k_at(6, l, VERIFY_EPILOGUE_STAGES) == n_bound_verify(l));
        assert!(verify_k_at(9, l, BATCH_TAIL_STAGES) == n_bound_batch_decode(l));
        if l >= 1 {
            assert!(
                verify_k_at(3, l, if MERGE_M6_LANDED { 1 } else { 0 }) == n_bound_prefill(l)
            );
        }
        l += 1;
    }
};

#[inline(always)]
unsafe fn verify_nb_ro(nb_raw: u32, n_layers: u32, bank: usize) -> u32 {
    let nb_f: u32;
    let nl_f: u32;
    ptx_asm!("mov.u32 %0, %1;", out("=r") nb_f, in("r") nb_raw, clobber("memory"));
    ptx_asm!("mov.u32 %0, %1;", out("=r") nl_f, in("r") n_layers, clobber("memory"));
    let fallback = if bank == SPEC_ROUND_BANK {
        n_bound_spec_round(nl_f, super::fused_draft::DRAFT_LAYERS)
    } else if bank == BATCH_BANK {
        n_bound_batch_decode(nl_f)
    } else {
        n_bound_verify(nl_f)
    };
    let out: u32;
    ptx_asm!(
        "{ .reg .pred %%p; setp.eq.u32 %%p, %1, 0; selp.u32 %0, %2, %1, %%p; }",
        out("=r") out,
        in("r") nb_f,
        in("r") fallback,
        clobber("memory"),
    );
    out
}

/// Tag-distinct `done` pointer copy using `%ctaid.{y,z}` (`== 0` on all 1D `(N, 1, 1)` grids)
/// disjoint from `draft_done_bar1/2` (`+ ctaid.{y,z}`), preventing `ptxas` Global CSE from
/// hoisting `done + 704/960` across `FFN_HC` and `MoE` into a spilled `[R1]` pair
/// (`fused_verify` `0x162830 -> 0x1ad000 -> 0x1f84a0`, `fused_spec_round` `0x1cc790 -> 0x262600`).
#[inline(always)]
unsafe fn verify_done_no_cse<const TAG: u8>(done: *mut u64) -> *mut u64 {
    let out: u64;
    match TAG {
        0 => ptx_asm!(
            "{ .reg .u32 %%z; .reg .u64 %%z64; mov.u32 %%z, %%ctaid.y; cvt.u64.u32 %%z64, %%z; sub.u64 %0, %1, %%z64; }",
            out("=l") out,
            in("l") done as u64,
            clobber("memory"),
        ),
        1 => ptx_asm!(
            "{ .reg .u32 %%z; .reg .u64 %%z64; mov.u32 %%z, %%ctaid.z; cvt.u64.u32 %%z64, %%z; sub.u64 %0, %1, %%z64; }",
            out("=l") out,
            in("l") done as u64,
            clobber("memory"),
        ),
        2 => ptx_asm!(
            "{ .reg .u32 %%z; .reg .u64 %%z64; mov.u32 %%z, %%ctaid.y; mul.wide.u32 %%z64, %%z, 8; add.u64 %0, %1, %%z64; }",
            out("=l") out,
            in("l") done as u64,
            clobber("memory"),
        ),
        _ => ptx_asm!(
            "{ .reg .u32 %%z; .reg .u64 %%z64; mov.u32 %%z, %%ctaid.z; mul.wide.u32 %%z64, %%z, 8; add.u64 %0, %1, %%z64; }",
            out("=l") out,
            in("l") done as u64,
            clobber("memory"),
        ),
    }
    out as *mut u64
}

#[inline(always)]
pub unsafe fn verify_round(
    cx: &Ctx,
    n_layers: u32,
    n_bound: u64,
    done: *mut u64,
    grp: *mut u64,
    epoch: *mut u64,
    base: u64,
    k0: u64,
    bank: usize,
) -> u64 {
    let nb = n_bound as u32;
    let k0_u = k0 as u32;
    const K_PLE0_VER: u32 = (if STAGE7D_VERIFY_F1_LANDED && STAGE7C_VERIFY_HC_LANDED {
        0
    } else {
        1
    }) + BPL_GDN_VER;
    const QSA_KV_OFF: u32 = VER_HC_ATTN + (if !MERGE_M23_LANDED { 1 } else { 0 }) + 1;
    const GDN_CONV_OFF: u32 = VER_HC_ATTN + 1 + (if !MERGE_GDN_CONV_L2 { 2 } else { 0 }) + 1;
    const POST_COMB1: u32 = VER_POST_ATTN;
    const POST_HC_FFN: u32 = POST_COMB1 + VER_HC_FFN;
    const POST_ROUTER: u32 = POST_HC_FFN + 1 + ROUTER_INTERNAL_PRE;
    const TAIL_HC_END: u32 = if STAGE7C_VERIFY_HC_LANDED { 1 } else { 3 };
    const TAIL_POST_SILU: u32 = TAIL_HC_END + (if !MERGE_M4_LANDED { 1 } else { 0 });
    // Recompute `nb_eff` and `*epoch * nb_eff` strictly inside each CTA-leader barrier wait
    // (`0` live `nb`/`base_ord` GPRs across all stages in `fused_verify` / `fused_spec_round`).
    let _ = base;
    macro_rules! bv {
        (last, $mode:expr, $idx:expr, $off:expr) => {{
            let nb_eff = if fresh_tid() == 0 {
                verify_nb_ro(nb, n_layers, bank)
            } else {
                0u32
            };
            super::stage_sync_verify_last_ep(
                done, grp, epoch, nb_eff, k0_u, $mode, $idx, $off, bank,
            );
        }};
        ($mode:expr, $idx:expr, $off:expr) => {{
            super::stage_arrive_verify(done, grp, bank);
            let nb_eff = if fresh_tid() == 0 {
                verify_nb_ro(nb, n_layers, bank)
            } else {
                0u32
            };
            super::stage_wait_verify_ep(done, epoch, nb_eff, k0_u, $mode, $idx, $off, bank);
        }};
    }
    macro_rules! bv_arrive {
        () => {{
            super::stage_arrive_verify(done, grp, bank);
        }};
        (0) => {{
            let d_arr = verify_done_no_cse::<0>(done);
            super::stage_arrive_verify(d_arr, grp, bank);
        }};
        (1) => {{
            let d_arr = verify_done_no_cse::<1>(done);
            super::stage_arrive_verify(d_arr, grp, bank);
        }};
        (2) => {{
            let d_arr = verify_done_no_cse::<2>(done);
            super::stage_arrive_verify(d_arr, grp, bank);
        }};
        (3) => {{
            let d_arr = verify_done_no_cse::<3>(done);
            super::stage_arrive_verify(d_arr, grp, bank);
        }};
    }
    macro_rules! bv_wait {
        ($mode:expr, $idx:expr, $off:expr) => {{
            let nb_eff = if fresh_tid() == 0 {
                verify_nb_ro(nb, n_layers, bank)
            } else {
                0u32
            };
            super::stage_wait_verify_ep(done, epoch, nb_eff, k0_u, $mode, $idx, $off, bank);
        }};
    }
    // ---- 1: embed verify rows (P_EMBED; fused into L0 attn HC under Stage-7D F1) ----
    // Guard `n_layers > 0` on `copy_ro_u32` so `ptxas` never spills a uniform `n_layers != 0`
    // predicate (`[R1+0x84]` / `[R1+0x1b0]`) across the entire verify loop.
    if !(STAGE7D_VERIFY_F1_LANDED && STAGE7C_VERIFY_HC_LANDED && super::copy_ro_u32(n_layers) > 0) {
        {
            let scx = stage_cx(cx);
            if !scx.is_barrier_walk() {
                super::fused_st_embed::run_pre(&scx, 0);
            }
        }
        bv!(0, 0, 1);
    }

    let nl_loop = super::copy_ro_u32(n_layers);
    let mut l = 0u32;
    while l < nl_loop {
        if l == 1 {
            if STAGE7C_VERIFY_PLE_LANDED && MERGE_M6_LANDED && MERGE_M5_LANDED {
                {
                    let scx = stage_cx(cx);
                    if !scx.is_barrier_walk() {
                        let (s7c_v_base, _, v_gen) = s7c_verify_ctr_bases_and_gen(scx.dt);
                        super::fused_st_ple_key::run_s7c_f2_ple_verify(
                            &scx,
                            verify_live_rows(&scx),
                            s7c_v_base,
                            v_gen,
                        );
                    }
                }
                bv_arrive!();
                prefetch_verify_hc_down(cx, l, super::MG_W_HCA_DOWN);
                bv_wait!(0, 0, K_PLE0_VER + PLE_STAGES_VER);
                stimer_mark(cx.dt, cx.wt, cx.args, 1);
            } else {
                if !cx.is_barrier_walk() {
                    if MERGE_M6_LANDED {
                        let cscx = stage_cx(cx);
                        super::fused_st_combine_mega::run_pre_w(&cscx, HC_FFN_TAP, VERIFY_W);
                        ptx_asm!("", clobber("memory"));
                    }
                    run_merged_ple_key_val_narrow(cx, VERIFY_W);
                }
                bv!(0, 0, K_PLE0_VER + 1);
                {
                    let (scx, sl) = stage_enter(cx, l);
                    if !scx.is_barrier_walk() {
                        super::fused_st_ple_gate::run_pre_w(&scx, sl, VERIFY_W);
                    }
                }
                bv!(0, 0, K_PLE0_VER + PLE_STAGES_VER - 1);
                {
                    let (scx, sl) = stage_enter(cx, l);
                    if !scx.is_barrier_walk() {
                        super::fused_st_ple_conv::run_pre(&scx, sl);
                    }
                }
                bv!(0, 0, K_PLE0_VER + PLE_STAGES_VER);
            }
        }
        // ---- Attn HC (`3 -> 1` bar under Stage-7C; L0 fuses P_EMBED under Stage-7D F1) ----
        if STAGE7C_VERIFY_HC_LANDED {
            if l == 0 && super::copy_ro_u32(n_layers) >= 2 {
                let scx2 = stage_cx(cx);
                if !scx2.is_barrier_walk() {
                    super::fused_st_ple_gather::prefetch_l0_pre_at_w(&scx2, 32, VERIFY_W);
                }
            }
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    let (s7c_v_base, _, _) = s7c_verify_ctr_bases_and_gen(scx.dt);
                    super::fused_st_hc_down::run_s7c_verify_norm_down_up::<true>(
                        &scx,
                        sl,
                        verify_live_rows(&scx),
                        s7c_v_base,
                        STAGE7D_VERIFY_F1_LANDED && sl == 0,
                        None,
                    );
                }
            }
            // Capture DFlash2 target taps [5, 15, 25, 35, 45] zero-barrier BEFORE GDN/QSA
            // `out_proj` combines into `b.res` (`bv_arrive!(3)` + `bv_wait!(4, l, VER_HC_ATTN)`
            // synchronizes tap readers before `out_proj` writes `b.res`).
            if l == 6 || l == 16 || l == 26 || l == 36 || l == 46 {
                let tap_slot = if l == 6 {
                    0
                } else if l == 16 {
                    1
                } else if l == 26 {
                    2
                } else if l == 36 {
                    3
                } else {
                    4
                };
                let scx = stage_cx(cx);
                if !scx.is_barrier_walk() {
                    super::fused_st_dq_tap_hc_mean_batch::run_verify(
                        &scx,
                        tap_slot,
                        verify_live_rows(&scx),
                    );
                }
            }
            stimer_mark(cx.dt, cx.wt, cx.args, 2);
        } else {
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_hc_norm::run_pre_w(&scx, sl, VERIFY_W);
                    if sl == 0 && n_layers >= 2 {
                        let scx2 = stage_cx(cx);
                        super::fused_st_ple_gather::prefetch_l0_pre_at_w(&scx2, 32, VERIFY_W);
                    }
                }
            }
            bv_arrive!();
            prefetch_wt_slot(cx, l, super::MG_W_HCA_DOWN);
            bv_wait!(4, l, 1);
            if l == 6 || l == 16 || l == 26 || l == 36 || l == 46 {
                let tap_slot = if l == 6 {
                    0
                } else if l == 16 {
                    1
                } else if l == 26 {
                    2
                } else if l == 36 {
                    3
                } else {
                    4
                };
                let scx = stage_cx(cx);
                if !scx.is_barrier_walk() {
                    super::fused_st_dq_tap_hc_mean_batch::run_verify(
                        &scx,
                        tap_slot,
                        verify_live_rows(&scx),
                    );
                }
            }
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_hc_down::run_pre_w_narrow(&scx, sl, VERIFY_W);
                }
            }
            bv_arrive!();
            prefetch_wt_slot(cx, l, super::MG_W_HCA_UP);
            bv_wait!(4, l, 2);
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_hc_up::run_pre_w_narrow(&scx, sl, VERIFY_W);
                }
            }
        }
        // ---- Closing Attn HC barrier + Stage-7D Wave-0 preloaded QSA / GDN + out_proj ----
        // Evaluate `(l & 3) == 3` on a `ctaid.y`-perturbed read-only copy of `l` so `ptxas`
        // Global CSE never merges this branch predicate with callee `sl & 3` guards across
        // `bv_arrive`/`bv_wait` (eliminates `[R1+0x68]` at `0x05f5b0`/`0x060470`/`0x116990`).
        let l_br: u32;
        ptx_asm!(
            "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; sub.u32 %0, %1, %%y; }",
            out("=r") l_br,
            in("r") l,
        );
        if (l_br & 3) == 3 {
            if STAGE7C_VERIFY_QSA_LANDED {
                bv_arrive!(3);
                let qsa_pre = {
                    let (scx, sl) = stage_enter(cx, l);
                    super::fused_st_qsa_q::preload_verify_qsa_wave0(&scx, sl)
                };
                bv_wait!(4, l, VER_HC_ATTN);
                {
                    let (scx, sl) = stage_enter(cx, l);
                    if !scx.is_barrier_walk() {
                        let (_, s7_ver_branch_base, v_gen) = s7c_verify_ctr_bases_and_gen(scx.dt);
                        super::fused_st_qsa_q::run_s7c_f4_qsa_verify(
                            &scx,
                            sl,
                            s7_ver_branch_base,
                            v_gen,
                            qsa_pre,
                        );
                    }
                }
                stimer_mark(cx.dt, cx.wt, cx.args, 4);
            } else {
                bv_arrive!();
                prefetch_wt_slot(cx, l, super::MG_W_QSA_Q);
                bv_wait!(4, l, VER_HC_ATTN);
                {
                    let (scx, sl) = stage_enter(cx, l);
                    if !scx.is_barrier_walk() {
                        super::fused_st_qsa_q::run_pre_w_narrow(&scx, sl, VERIFY_W);
                    }
                }
                {
                    let (scx, sl) = stage_enter(cx, l);
                    if !scx.is_barrier_walk() {
                        super::fused_st_qsa_kv::run_pre_w(&scx, sl, VERIFY_W);
                    }
                }
                bv!(4, l, QSA_KV_OFF);
                {
                    let (scx, sl) = stage_enter(cx, l);
                    if !scx.is_barrier_walk() {
                        super::fused_st_qsa_prep::run_pre_w(&scx, sl, VERIFY_W);
                    }
                }
                bv!(4, l, QSA_KV_OFF + 1);
                {
                    let (scx, sl) = stage_enter(cx, l);
                    if !scx.is_barrier_walk() {
                        super::fused_st_attn_part::run_verify(&scx, sl, verify_live_rows(&scx));
                    }
                }
                bv!(4, l, QSA_KV_OFF + 2);
                {
                    let (scx, sl) = stage_enter(cx, l);
                    if !scx.is_barrier_walk() {
                        super::fused_st_attn_merge::run_verify(&scx, sl, verify_live_rows(&scx));
                    }
                }
                bv_arrive!();
                prefetch_wt_slot(cx, l, super::MG_W_QSA_O);
                bv_wait!(4, l, QSA_KV_OFF + 3);
                {
                    let (scx, sl) = stage_enter(cx, l);
                    if !scx.is_barrier_walk() {
                        super::fused_st_out_proj::run_verify(&scx, sl);
                    }
                }
            }
        } else if STAGE7C_VERIFY_GDN_LANDED {
            bv_arrive!(3);
            let gdn_pre = {
                let (scx, sl) = stage_enter(cx, l);
                super::fused_st_gdn_multi::preload_verify_gdn_wave0(&scx, sl)
            };
            bv_wait!(4, l, VER_HC_ATTN);
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    let (_, s7_ver_branch_base, v_gen) = s7c_verify_ctr_bases_and_gen(scx.dt);
                    super::fused_st_gdn_multi::run_s7c_f3_gdn_verify(
                        &scx,
                        sl,
                        s7_ver_branch_base,
                        v_gen,
                        gdn_pre,
                    );
                }
            }
            stimer_mark(cx.dt, cx.wt, cx.args, 3);
        } else {
            bv_arrive!();
            prefetch_wt_slot(cx, l, super::MG_W_GDN_QKV);
            bv_wait!(4, l, VER_HC_ATTN);
            if !STAGE7C_VERIFY_HC_LANDED
                && (l == 6 || l == 16 || l == 26 || l == 36 || l == 46)
            {
                let tap_slot = if l == 6 {
                    0
                } else if l == 16 {
                    1
                } else if l == 26 {
                    2
                } else if l == 36 {
                    3
                } else {
                    4
                };
                let scx = stage_cx(cx);
                if !scx.is_barrier_walk() {
                    super::fused_st_dq_tap_hc_mean_batch::run_verify(
                        &scx,
                        tap_slot,
                        verify_live_rows(&scx),
                    );
                }
            }
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_gdn_multi::run_verify(&scx, sl);
                }
            }
            bv!(4, l, VER_HC_ATTN + 1);
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_gdn_conv::run_pre(&scx, sl);
                }
            }
            bv!(4, l, GDN_CONV_OFF);
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_gdn_step::run_pre(&scx, sl);
                }
            }
            bv_arrive!();
            prefetch_wt_slot(cx, l, super::MG_W_GDN_OUT);
            bv_wait!(4, l, GDN_CONV_OFF + 1);
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_out_proj::run_verify(&scx, sl);
                }
            }
        }
        // ---- FFN HC (`3 -> 1` bar under Stage-7C + Stage-7D Wave-0 preload) ----
        if STAGE7C_VERIFY_HC_LANDED {
            bv_arrive!(0);
            let hc_ffn_pre = {
                let (scx, sl) = stage_enter(cx, HC_FFN_TAP + l);
                super::fused_st_hc_down::preload_verify_hc_w0::<true>(&scx, sl)
            };
            bv_wait!(5, l, 1);
            {
                let (scx, sl) = stage_enter(cx, HC_FFN_TAP + l);
                if !scx.is_barrier_walk() {
                    let (s7c_v_base, _, _) = s7c_verify_ctr_bases_and_gen(scx.dt);
                    super::fused_st_hc_down::run_s7c_verify_norm_down_up::<true>(
                        &scx,
                        sl,
                        verify_live_rows(&scx),
                        s7c_v_base,
                        false,
                        Some(hc_ffn_pre),
                    );
                }
            }
            stimer_mark(cx.dt, cx.wt, cx.args, 5);
        } else {
            bv!(5, l, 1);
            {
                let (scx, sl) = stage_enter(cx, HC_FFN_TAP + l);
                if !scx.is_barrier_walk() {
                    super::fused_st_hc_norm::run_pre_w(&scx, sl, VERIFY_W);
                    if l == 0 && n_layers >= 2 {
                        let scx2 = stage_cx(cx);
                        super::fused_st_ple_gather::run_pre_overlap_at_w(&scx2, 32, VERIFY_W);
                    }
                }
            }
            bv_arrive!();
            prefetch_wt_slot(cx, l, super::MG_W_HCF_DOWN);
            bv_wait!(5, l, POST_COMB1 + 1);
            {
                let (scx, sl) = stage_enter(cx, HC_FFN_TAP + l);
                if !scx.is_barrier_walk() {
                    super::fused_st_hc_down::run_pre_w_narrow(&scx, sl, VERIFY_W);
                }
            }
            bv_arrive!();
            prefetch_wt_slot(cx, l, super::MG_W_HCF_UP);
            bv_wait!(5, l, POST_COMB1 + 2);
            {
                let (scx, sl) = stage_enter(cx, HC_FFN_TAP + l);
                if !scx.is_barrier_walk() {
                    super::fused_st_hc_up::run_pre_w_narrow(&scx, sl, VERIFY_W);
                }
            }
        }
        // ---- Closing FFN HC barrier + Stage-7D Wave-0 preloaded unified MoE ----
        if STAGE7C_VERIFY_MOE_LANDED {
            bv_arrive!(1);
            let moe_pre = {
                let (scx, sl) = stage_enter(cx, l);
                super::fused_st_moe_gateup::preload_verify_moe_wave0(&scx, sl)
            };
            bv_wait!(5, l, POST_HC_FFN);
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_moe_gateup::run_s7c_verify_moe_unified_cap::<8>(
                        &scx,
                        sl,
                        verify_live_rows(&scx),
                        moe_pre,
                    );
                }
            }
            bv_arrive!(2);
            // Perturb `l_next` by `%ctaid.y` (`== 0` on 1D grids) so `ptxas` Global CSE never
            // folds `l_next != 1` back into `l != 0` at loop top (`[R1+0x7c]` / `[R1+0x1a8]`).
            let mut l_next = l + 1;
            ptx_asm!(
                "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
                inout("+r") l_next,
            );
            if l_next < super::copy_ro_u32(n_layers) {
                if l_next != 1 {
                    prefetch_verify_hc_down(cx, l_next, super::MG_W_HCA_DOWN);
                } else {
                    prefetch_ple_key_val_wave0(cx);
                }
            } else {
                prefetch_verify_dt_hc_down(cx, super::MG_D_HCH_DOWN);
            }
            let l_wait: u32;
            ptx_asm!(
                "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; sub.u32 %0, %1, %%y; add.s32 %0, %0, -1; }",
                out("=r") l_wait,
                in("r") l_next,
            );
            bv_wait!(5, l_wait, POST_HC_FFN + 1);
            stimer_mark(cx.dt, cx.wt, cx.args, 25);
            stimer_mark(cx.dt, cx.wt, cx.args, 6);
            l = l_next;
        } else {
            bv_arrive!();
            prefetch_wt_slot(cx, l, super::MG_W_SHG_W);
            bv_wait!(5, l, POST_HC_FFN);
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_moe_gateup::run_pre_narrow(&scx, sl);
                }
            }
            bv!(5, l, POST_HC_FFN + 1);
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    let k_router = k0_u + verify_k_at(5, sl, POST_HC_FFN + 1);
                    super::fused_st_moe_router::run_pre_narrow(
                        &scx,
                        sl,
                        k_router as u64,
                        verify_nb_ro(nb, n_layers, bank),
                        bank,
                    );
                } else {
                    const _: () = assert!(ROUTER_INTERNAL_PRE == 2);
                    bv!(5, l, POST_HC_FFN + 2);
                    bv!(5, l, POST_HC_FFN + 3);
                }
            }
            thread::sync_threads();
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_quant_shared::run_pre(&scx, sl);
                }
            }
            bv_arrive!();
            prefetch_wt_slot(cx, l, super::MG_W_T0C);
            bv_wait!(5, l, POST_ROUTER + 1);
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_moe_gu::run_verify(&scx, sl, verify_live_rows(&scx));
                }
            }
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_moe_shdown::run_pre(&scx, sl);
                }
            }
            bv_arrive!();
            prefetch_wt_slot(cx, l, super::MG_W_T2C);
            bv_wait!(5, l, POST_ROUTER + 2);
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_moe_down::run_pre_narrow(&scx, sl);
                }
            }
            bv!(5, l, POST_ROUTER + 3);
            l += 1;
        }
    }

    // ---- multi-row head tail + commit epilogue (`9 -> 3` bars under Stage-7C/7D) ----
    if STAGE7C_VERIFY_HC_LANDED && STAGE7C_VERIFY_HEAD_LANDED {
        // [1] HEAD_TAP fused HC + Wave-0 LM-head preload
        {
            let scx = stage_cx(cx);
            if !scx.is_barrier_walk() {
                let (s7c_v_base, _, _) = s7c_verify_ctr_bases_and_gen(scx.dt);
                super::fused_st_hc_down::run_s7c_verify_norm_down_up::<false>(
                    &scx,
                    super::fused_st_hc_down::HEAD_TAP,
                    verify_live_rows(&scx),
                    s7c_v_base,
                    false,
                    None,
                );
            }
        }
        stimer_mark(cx.dt, cx.wt, cx.args, 7);
        bv_arrive!(3);
        let vlm_pre = {
            let scx = stage_cx(cx);
            super::fused_st_sample::preload_verify_lm_wave0(&scx)
        };
        bv_wait!(6, n_layers, 1);

        // [2] Fused collapse + sample + parallel 8-warp lm_reduce + verify_accept_walk_warp0
        {
            let scx = stage_cx(cx);
            if !scx.is_barrier_walk() {
                let (s7c_v_base, _, v_gen) = s7c_verify_ctr_bases_and_gen(scx.dt);
                super::fused_st_sample::run_s7c_verify_head::<true>(
                    &scx,
                    verify_live_rows(&scx),
                    s7c_v_base,
                    v_gen,
                    vlm_pre,
                );
            }
        }
        bv_arrive!(0);
        prefetch_verify_commit_wave0(cx);
        bv_wait!(6, n_layers, 2);
        stimer_mark(cx.dt, cx.wt, cx.args, 8);

        // [3] Buffer-disjoint accepted-block commit: GDN hist + GDN step + Tree-2 KV compact + PLE/tail restore
        {
            let scx = stage_cx(cx);
            if !scx.is_barrier_walk() {
                super::fused_st_gdn_hist::run_commit_accepted(&scx);
            }
        }
        ptx_asm!("", clobber("memory"));
        {
            let scx = stage_cx(cx);
            if !scx.is_barrier_walk() {
                if super::arg_u64(scx.args, VGDN_PENDING_CTRL) != 0 {
                    super::fused_st_gdn_step::record_pending_accepted(&scx);
                } else {
                    super::fused_st_gdn_step::run_commit_accepted(&scx);
                }
            }
        }
        ptx_asm!("", clobber("memory"));
        {
            let scx = stage_cx(cx);
            if !scx.is_barrier_walk() {
                super::fused_st_qsa_prep::run_commit_tree_kv(&scx);
            }
        }
        ptx_asm!("", clobber("memory"));
        {
            let scx = stage_cx(cx);
            if !scx.is_barrier_walk() {
                super::fused_st_ple_conv::restore_verify_ple_and_tail(
                    &scx,
                    verify_live_rows(&scx),
                );
            }
        }
        if super::copy_ro_u32(n_layers) > 0 && !cx.is_barrier_walk() && fresh_bx() == 0 && fresh_tid() == 0 {
            let (s7c_v_base, _, _) = s7c_verify_ctr_bases_and_gen(cx.dt);
            if s7c_v_base != 0 {
                ptx_asm!(
                    "red.release.gpu.global.add.u32 [%0], 1;",
                    in("l") s7c_v_base,
                    clobber("memory"),
                );
            }
        }
        ptx_asm!("", clobber("memory"));
        bv!(last, 6, n_layers, 3);
        stimer_mark(cx.dt, cx.wt, cx.args, 9);
        stimer_mark(cx.dt, cx.wt, cx.args, 10);
    } else {
        if STAGE7C_VERIFY_HC_LANDED {
            {
                let scx = stage_cx(cx);
                if !scx.is_barrier_walk() {
                    let (s7c_v_base, _, _) = s7c_verify_ctr_bases_and_gen(scx.dt);
                    super::fused_st_hc_down::run_s7c_verify_norm_down_up::<false>(
                        &scx,
                        super::fused_st_hc_down::HEAD_TAP,
                        verify_live_rows(&scx),
                        s7c_v_base,
                        false,
                        None,
                    );
                }
            }
            bv!(6, n_layers, 1);
        } else {
            {
                let scx = stage_cx(cx);
                if !scx.is_barrier_walk() {
                    super::fused_st_hc_norm::run_verify(
                        &scx,
                        super::fused_st_hc_norm::HEAD_TAP,
                        verify_live_rows(&scx),
                    );
                }
            }
            bv!(6, n_layers, 1);
            {
                let scx = stage_cx(cx);
                if !scx.is_barrier_walk() {
                    super::fused_st_hc_down::run_verify(
                        &scx,
                        super::fused_st_hc_down::HEAD_TAP,
                        verify_live_rows(&scx),
                    );
                }
            }
            bv!(6, n_layers, 2);
            {
                let scx = stage_cx(cx);
                if !scx.is_barrier_walk() {
                    super::fused_st_hc_up::run_verify(
                        &scx,
                        super::fused_st_hc_up::HEAD_TAP,
                        verify_live_rows(&scx),
                    );
                }
            }
            bv!(6, n_layers, TAIL_POST_SILU);
        }
        {
            let scx = stage_cx(cx);
            if !scx.is_barrier_walk() {
                super::fused_st_collapse::run_verify(&scx, verify_live_rows(&scx));
            }
        }
        bv_arrive!();
        prefetch_dt_slot(cx, super::MG_D_LMHEAD);
        bv_wait!(6, n_layers, TAIL_POST_SILU + 1);
        {
            let scx = stage_cx(cx);
            if !scx.is_barrier_walk() {
                super::fused_st_sample::run_verify(&scx, verify_live_rows(&scx));
            }
        }
        bv!(6, n_layers, TAIL_POST_SILU + 2);
        {
            let scx = stage_cx(cx);
            if !scx.is_barrier_walk() {
                super::fused_st_lm_reduce::run_verify(&scx, verify_live_rows(&scx));
            }
        }
        bv!(6, n_layers, TAIL_POST_SILU + 3);

        // ---- epilogue commit tail (3 boundaries: accept walk + GDN hist/step) --
        {
            let scx = stage_cx(cx);
            if !scx.is_barrier_walk() {
                verify_accept_walk(&scx, verify_live_rows(&scx));
            }
        }
        bv!(6, n_layers, TAIL_POST_SILU + 4);
        {
            let scx = stage_cx(cx);
            if !scx.is_barrier_walk() {
                super::fused_st_gdn_hist::run_commit_accepted(&scx);
            }
        }
        bv!(6, n_layers, TAIL_POST_SILU + 5);
        {
            let scx = stage_cx(cx);
            if !scx.is_barrier_walk() {
                if super::arg_u64(scx.args, VGDN_PENDING_CTRL) != 0 {
                    super::fused_st_gdn_step::record_pending_accepted(&scx);
                } else {
                    super::fused_st_gdn_step::run_commit_accepted(&scx);
                }
            }
        }
        bv!(last, 6, n_layers, TAIL_POST_SILU + 6);
    }
    (k0_u + verify_k_at(6, n_layers, VERIFY_EPILOGUE_STAGES)) as u64
}

/// Re-read & fence `m_rows = (aux & 0x1F)` locally so LLVM cannot hoist `m_rows * 10`
/// across `while l < n_layers` in `batch_decode_round` (`0/0/0 B` spills).
#[inline(always)]
unsafe fn batch_live_rows(scx: &Ctx) -> u32 {
    let mut mr = (scx.aux & 0x1F) as u32;
    ptx_asm!("", inout("+r") mr);
    mr
}

/// Re-read & fence `m_dec = ((aux >> 5) & 0x1F)` locally (defaults to `m_rows` when `0`).
#[inline(always)]
unsafe fn batch_decode_rows(scx: &Ctx) -> u32 {
    let mut md = ((scx.aux >> 5) & 0x1F) as u32;
    if md == 0 {
        md = (scx.aux & 0x1F) as u32;
    }
    ptx_asm!("", inout("+r") md);
    md
}

/// Fenced check of `BATCH_MODE_MULTI_SPEC` (`(B_MODE_FLAGS & 8) != 0`) so LLVM never hoists
/// or retains a mode predicate GPR across `batch_decode_round` stages (`0/0/0 B` spill).
#[inline(always)]
unsafe fn batch_is_multi_spec(scx: &Ctx) -> bool {
    let mut args_u = scx.args;
    ptx_asm!("", inout("+l") args_u, clobber("memory"));
    (super::arg_u64(args_u, B_MODE_FLAGS) & BATCH_MODE_MULTI_SPEC) != 0
}

/// Wave 3C zero-barrier, zero-SMEM multi-row HC-mean tap capture for `batch_decode_round`.
/// Called at `l in {6, 16, 26, 36, 46}` before Attn HC (capturing `prev_layer in {5, 15, 25, 35, 45}`).
/// Strictly no-op when `(B_MODE_FLAGS & BATCH_MODE_MULTI_SPEC) == 0 || B_BATCH_TAPS_PTR == 0`.
/// Writes `0`-ULP exact `(((s0 + s1) + s2) + s3) * 0.25f32` from `P_HC_NORM[0]` (`b.res`) into
/// `B_BATCH_TAPS_PTR[(r * 5 + tap_slot) * 2560 + i]` across `r in 0..mr` using `20` warps/row
/// (`16 B`/lane `ld_v4_f32`/`st_v4_f32`, `512 B`/warp coalesced bursts).
#[inline(always)]
unsafe fn batch_capture_taps_multi(cx: &Ctx, tap_slot: u32, mr: u32) {
    let mut args_u = cx.args;
    let mut tap_u = tap_slot;
    let mut mr_u = mr;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") tap_u,
        inout("+r") mr_u,
        clobber("memory"),
    );
    if (super::arg_u64(args_u, B_MODE_FLAGS) & BATCH_MODE_MULTI_SPEC) == 0 {
        return;
    }
    let taps_u = super::arg_u64(args_u, B_BATCH_TAPS_PTR);
    if taps_u == 0 {
        return;
    }
    const P_RES_SLOT: usize = P_HC_NORM as usize * ARG_STRIDE + 0;
    const P_STRIDE_SLOT: usize = P_HC_NORM as usize * ARG_STRIDE + 6;
    const D: u32 = 2560;
    const HC_DIM: u32 = 4 * D;
    const WARPS_PER_ROW: u32 = 20; // 20 warps * 32 lanes * 4 f32 = 2560 f32

    let res_u = super::arg_u64(args_u, P_RES_SLOT);
    let p_stride = super::arg_u64(args_u, P_STRIDE_SLOT) as u32;
    let res_stride = if p_stride >= HC_DIM { p_stride } else { HC_DIM };
    if res_u == 0
        || ((res_u | taps_u) & 15) != 0
        || (res_stride & 3) != 0
        || mr_u == 0
        || mr_u > BATCH_MAX_ROWS
        || tap_u >= 5
    {
        super::refuse_trap();
    }
    let bx_u = fresh_bx() as u32;
    let tid_u = fresh_tid() as u32;
    let lane = tid_u & 31;
    let mut w_id = (bx_u << 3) | (tid_u >> 5);
    let total_warps = mr_u * WARPS_PER_ROW;
    let res_stride_u = res_stride as usize;
    let res_base = res_u as *const f32;
    let taps_base = taps_u as *mut f32;
    while w_id < total_warps {
        let row = w_id / WARPS_PER_ROW;
        let w_in_row = w_id - row * WARPS_PER_ROW;
        let o = ((w_in_row * 32 + lane) * 4) as usize;
        let src = res_base.add((row as usize) * res_stride_u);
        let dst = taps_base.add(((row as usize) * 5 + (tap_u as usize)) * (D as usize));
        let (a0, a1, a2, a3) = super::ld_v4_f32(src.add(o));
        let (b0, b1, b2, b3) = super::ld_v4_f32(src.add((D as usize) + o));
        let (c0, c1, c2, c3) = super::ld_v4_f32(src.add((2 * D as usize) + o));
        let (e0, e1, e2, e3) = super::ld_v4_f32(src.add((3 * D as usize) + o));
        let r0 = (a0 + b0 + c0 + e0) * 0.25f32;
        let r1 = (a1 + b1 + c1 + e1) * 0.25f32;
        let r2 = (a2 + b2 + c2 + e2) * 0.25f32;
        let r3 = (a3 + b3 + c3 + e3) * 0.25f32;
        super::st_v4_f32(dst.add(o), r0, r1, r2, r3);
        w_id += (FUSED_CTAS as u32) << 3;
    }
    ptx_asm!("", clobber("memory"));
}

/// Wave 3C CTA 0 Warp 0 `0`-ULP greedy accept walk for `BATCH_MODE_MULTI_SPEC`.
/// Runs lanes `g in 0..ctrl.n_groups` in parallel on CTA 0 Warp 0 (`0` SMEM, `0` cross-lane sync):
/// compares `B_TOKENS_OUT_PTR[rs + k]` against `ctrl.draft_toks[rs + k]` (proposed draft token at
/// row `rs + k + 1` for `0 <= k < rl - 1`), writing `ctrl.accepted_cnt[g] = acc_g` (`1..=rl`) and
/// `ctrl.bonus_tok[g] = tokens_out[rs + acc_g - 1]`.
/// Strictly no-op when `(B_MODE_FLAGS & BATCH_MODE_MULTI_SPEC) == 0`.
#[inline(always)]
unsafe fn batch_multi_spec_accept_walk_warp0(cx: &Ctx, md: u32) {
    let mut args_u = cx.args;
    let mut md_u = md;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") md_u,
        clobber("memory"),
    );
    if (super::arg_u64(args_u, B_MODE_FLAGS) & BATCH_MODE_MULTI_SPEC) == 0 {
        return;
    }
    let ctrl_u = super::arg_u64(args_u, B_SPEC_CTRL_PTR);
    let toks_u = super::arg_u64(args_u, B_TOKENS_OUT_PTR);
    if ctrl_u == 0
        || (ctrl_u & 63) != 0
        || toks_u == 0
        || (toks_u & 3) != 0
        || md_u == 0
        || md_u > BATCH_MAX_ROWS
    {
        super::refuse_trap();
    }
    let bx_u = fresh_bx() as u32;
    let tid_u = fresh_tid() as u32;
    if bx_u != 0 || tid_u >= 32 {
        return;
    }
    let ctrl = ctrl_u as *mut BatchSpecCtrl;
    let toks = toks_u as *const u32;
    let n_groups = (*ctrl).n_groups;
    if n_groups == 0 || n_groups > 8 {
        super::refuse_trap();
    }
    if tid_u < n_groups {
        let g = tid_u as usize;
        let rs = (*ctrl).row_start[g] as usize;
        let rl = (*ctrl).row_len[g] as usize;
        if rl == 0
            || rl > (VERIFY_W as usize)
            || rs + rl > (BATCH_MAX_ROWS as usize)
            || rs + rl > (md_u as usize)
        {
            super::refuse_trap();
        }
        let mut acc_g = 1u32;
        let mut k = 0usize;
        while k + 1 < rl {
            let r = rs + k;
            let dt_r = unsafe { (*ctrl).draft_toks[r] };
            if unsafe { *toks.add(r) } == dt_r && dt_r != 248_044 && dt_r != 248_046 {
                acc_g += 1;
                k += 1;
            } else {
                break;
            }
        }
        let bonus = *toks.add(rs + (acc_g as usize) - 1);
        (*ctrl).accepted_cnt[g] = acc_g;
        (*ctrl).bonus_tok[g] = bonus;
    }
    ptx_asm!("", clobber("memory"));
}

/// One multi-session batched decode / Wave 3C multi-spec pass (`M = 1..=16`, `BATCH_BANK = 6`,
/// `MULTISESS_BATCH_ABI_CONTRACT.md` §2.1-2.2), executing `n_bound_batch_decode(n_layers)`
/// boundaries (`358` at `48` layers under Stage-7E + Wave 3C, down from `790`, `-432` grid barriers
/// = `-54.7%`; width- and mode-invariant for all `M in 1..=16` and `BATCH_MODE_MULTI_SPEC` ON/OFF):
/// `1` embed + `8*12` QSA + `7*36` GDN + `3` PLE (`l == 1`) + `6` multi-row head/multi-spec tail.
///
/// Mirrors `verify_round`'s Stage-7E fused HC (`run_s7c_verify_norm_down_up` on dedicated
/// `d_dense_part + 7_389_184` for `M <= 8`), unified MoE (`run_s7c_verify_moe_unified` with
/// native `M = 9..=16` fallback), Wave-0 preloads + 4-K-slab prefetches, and zero-spill
/// `verify_done_no_cse` + `l_br` + closed-form `verify_k_at` (modes `7/8/9`) schedule.
#[inline(always)]
pub unsafe fn batch_decode_round(
    cx: &Ctx,
    n_layers: u32,
    n_bound: u64,
    done: *mut u64,
    grp: *mut u64,
    epoch: *mut u64,
    base: u64,
    k0: u64,
    bank: usize,
) -> u64 {
    let nb = n_bound as u32;
    let k0_u = k0 as u32;
    const K_PLE0_BATCH: u32 = 1 + BPL_GDN_BATCH;
    const BATCH_QSA_KV_OFF: u32 = BATCH_HC_ATTN + (if !MERGE_M23_LANDED { 1 } else { 0 }) + 1;
    const BATCH_GDN_CONV_OFF: u32 =
        BATCH_HC_ATTN + 1 + (if !MERGE_GDN_CONV_L2 { 2 } else { 0 }) + 1;
    const POST_COMB1: u32 = BATCH_POST_ATTN;
    const POST_HC_FFN: u32 = POST_COMB1 + BATCH_HC_FFN;
    const POST_ROUTER: u32 = POST_HC_FFN + 1 + ROUTER_INTERNAL_PRE;
    const BATCH_TAIL_HC_END: u32 = if STAGE7E_BATCH_HC_MOE_LANDED { 1 } else { 3 };
    const BATCH_TAIL_POST_SILU: u32 = BATCH_TAIL_HC_END + (if !MERGE_M4_LANDED { 1 } else { 0 });
    // ---- 1: embed M live session rows (P_EMBED) + L2-M6c t=0 PLE L2 prefetch ----
    {
        let scx = stage_cx(cx);
        if !scx.is_barrier_walk() {
            let mr = batch_live_rows(&scx);
            super::fused_st_embed::run_batched(&scx, mr);
            if MERGE_M5_LANDED && n_layers >= 2 {
                // `run_batched` uses CTAs `[0..20)` (`16 * 320 / 256 = 20`); overlap all
                // `16 * M <= 256` HMM PLE L2 prefetches across idle CTAs `[20..376)` at t=0.
                let scx2 = stage_cx(cx);
                super::fused_st_ple_gather::prefetch_l0_batched(
                    &scx2,
                    20,
                    batch_live_rows(&scx2),
                );
            }
        }
    }
    // Recompute `nb_eff` and `*epoch * nb_eff` strictly inside each leader barrier wait (`0` live
    // `nb`/`base_ord` GPRs across all stages -> eliminates `[R1+0x48]` 88 B spill).
    let _ = base;
    macro_rules! bb {
        (last, $mode:expr, $idx:expr, $off:expr) => {{
            let nb_eff = if fresh_tid() == 0 {
                verify_nb_ro(nb, n_layers, bank)
            } else {
                0u32
            };
            super::stage_sync_verify_last_ep(done, grp, epoch, nb_eff, k0_u, $mode, $idx, $off, bank);
        }};
        ($mode:expr, $idx:expr, $off:expr) => {{
            super::stage_arrive_verify(done, grp, bank);
            let nb_eff = if fresh_tid() == 0 {
                verify_nb_ro(nb, n_layers, bank)
            } else {
                0u32
            };
            super::stage_wait_verify_ep(done, epoch, nb_eff, k0_u, $mode, $idx, $off, bank);
        }};
    }
    macro_rules! bb_arrive {
        () => {{
            super::stage_arrive_verify(done, grp, bank);
        }};
        (0) => {{
            let d_arr = verify_done_no_cse::<0>(done);
            super::stage_arrive_verify(d_arr, grp, bank);
        }};
        (1) => {{
            let d_arr = verify_done_no_cse::<1>(done);
            super::stage_arrive_verify(d_arr, grp, bank);
        }};
        (2) => {{
            let d_arr = verify_done_no_cse::<2>(done);
            super::stage_arrive_verify(d_arr, grp, bank);
        }};
        (3) => {{
            let d_arr = verify_done_no_cse::<3>(done);
            super::stage_arrive_verify(d_arr, grp, bank);
        }};
    }
    macro_rules! bb_wait {
        ($mode:expr, $idx:expr, $off:expr) => {{
            let nb_eff = if fresh_tid() == 0 {
                verify_nb_ro(nb, n_layers, bank)
            } else {
                0u32
            };
            super::stage_wait_verify_ep(done, epoch, nb_eff, k0_u, $mode, $idx, $off, bank);
        }};
    }
    bb_arrive!(3);
    if super::copy_ro_u32(n_layers) > 0 {
        prefetch_hc_down_4slab(cx, 0, super::MG_W_HCA_DOWN);
    }
    bb_wait!(0, 0, 1);

    let nl_loop = super::copy_ro_u32(n_layers);
    let mut l = 0u32;
    while l < nl_loop {
        if l == 1 {
            if !cx.is_barrier_walk() {
                if MERGE_M6_LANDED {
                    let mut cscx = stage_cx(cx);
                    let mut args_u = cscx.args;
                    let mut l_u = HC_FFN_TAP;
                    ptx_asm!("", inout("+l") args_u, inout("+r") l_u, clobber("memory"));
                    cscx.args = args_u;
                    super::fused_st_combine_mega::run_pre_w(
                        &cscx,
                        l_u,
                        batch_live_rows(&cscx),
                    );
                    ptx_asm!("", clobber("memory"));
                }
                run_merged_ple_key_val_narrow_impl::<true>(cx, 0);
            }
            bb_arrive!(3);
            prefetch_dt_ple_gate_norms(cx);
            bb_wait!(0, 0, K_PLE0_BATCH + 1);
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_ple_gate::run_pre_w(&scx, sl, batch_live_rows(&scx));
                }
            }
            bb_arrive!(3);
            prefetch_dt_slot_wide_bytes(cx, super::MG_D_PLE_CONVW, 81_920);
            bb_wait!(0, 0, K_PLE0_BATCH + PLE_STAGES_PRE - 1);
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_ple_conv::run_batched(&scx, sl, batch_live_rows(&scx));
                }
            }
            bb_arrive!(3);
            prefetch_hc_down_4slab(cx, 1, super::MG_W_HCA_DOWN);
            bb_wait!(0, 0, K_PLE0_BATCH + PLE_STAGES_PRE);
        }
        // ---- Wave 3C zero-barrier target tap capture (`prev_layer in {5, 15, 25, 35, 45}`) ----
        {
            let l_tap: u32;
            ptx_asm!(
                "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; sub.u32 %0, %1, %%y; }",
                out("=r") l_tap,
                in("r") l,
            );
            if l_tap == 6 || l_tap == 16 || l_tap == 26 || l_tap == 36 || l_tap == 46 {
                let scx = stage_cx(cx);
                if !scx.is_barrier_walk() {
                    let tap_slot = if l_tap == 6 {
                        0u32
                    } else if l_tap == 16 {
                        1u32
                    } else if l_tap == 26 {
                        2u32
                    } else if l_tap == 36 {
                        3u32
                    } else {
                        4u32
                    };
                    batch_capture_taps_multi(&scx, tap_slot, batch_live_rows(&scx));
                }
            }
        }
        // ---- Attn HC (`3 -> 1` external BATCH_BANK bar under Stage-7E; width-invariant M=1..=16) ----
        if STAGE7E_BATCH_HC_MOE_LANDED {
            {
                let b_core = s7e_batch_core_base(cx.dt);
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    let mr = batch_live_rows(&scx);
                    if mr <= BATCH_MAX_ROWS {
                        super::fused_st_hc_down::run_s7c_verify_norm_down_up::<false>(
                            &scx,
                            sl,
                            mr,
                            b_core,
                            false,
                            None,
                        );
                    } else {
                        super::fused_st_hc_norm::run_pre_w(&scx, sl, mr);
                        batch_sub_bar_376(s7e_batch_sub_bar_ctr(scx.dt));
                        {
                            let (scx_d, sl_d) = stage_enter(cx, l);
                            super::fused_st_hc_down::run_pre_w_narrow(
                                &scx_d,
                                sl_d,
                                batch_live_rows(&scx_d),
                            );
                        }
                        batch_sub_bar_376(s7e_batch_sub_bar_ctr(scx.dt));
                        {
                            let (scx_u, sl_u) = stage_enter(cx, l);
                            super::fused_st_hc_up::run_pre_w_narrow(
                                &scx_u,
                                sl_u,
                                batch_live_rows(&scx_u),
                            );
                        }
                    }
                }
            }
        } else {
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_hc_norm::run_pre_w(&scx, sl, batch_live_rows(&scx));
                }
            }
            bb_arrive!();
            prefetch_wt_slot(cx, l, super::MG_W_HCA_DOWN);
            bb_wait!(7, l, 1);
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_hc_down::run_pre_w_narrow(&scx, sl, batch_live_rows(&scx));
                }
            }
            bb_arrive!();
            prefetch_wt_slot(cx, l, super::MG_W_HCA_UP);
            bb_wait!(7, l, 2);
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_hc_up::run_pre_w_narrow(&scx, sl, batch_live_rows(&scx));
                }
            }
        }
        // Perturb `l` by `%ctaid.y` (`== 0` on 1D grid) so `ptxas` Global CSE never spills `(l & 3)`
        // across `bb_arrive`/`bb_wait` (mirrors `verify_round` `l_br` zero-spill guard).
        let l_br: u32;
        ptx_asm!(
            "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; sub.u32 %0, %1, %%y; }",
            out("=r") l_br,
            in("r") l,
        );
        bb_arrive!(3);
        if (l_br & 3) == 3 {
            prefetch_wt_slot(cx, l, super::MG_W_QSA_Q);
        } else {
            prefetch_wt_slot(cx, l, super::MG_W_GDN_QKV);
        }
        bb_wait!(7, l, BATCH_HC_ATTN);
        if (l_br & 3) == 3 {
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_qsa_q::run_pre_w_narrow(&scx, sl, batch_live_rows(&scx));
                }
            }
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_qsa_kv::run_pre_w(&scx, sl, batch_live_rows(&scx));
                }
            }
            bb!(7, l, BATCH_QSA_KV_OFF);
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_qsa_prep::run_batched(&scx, sl, batch_live_rows(&scx));
                }
            }
            bb!(7, l, BATCH_QSA_KV_OFF + 1);
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_attn_part::run_batched(&scx, sl, batch_live_rows(&scx));
                }
            }
            bb!(7, l, BATCH_QSA_KV_OFF + 2);
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_attn_merge::run_batched_meta(&scx, sl, batch_live_rows(&scx));
                }
            }
            bb_arrive!(3);
            prefetch_wt_slot(cx, l, super::MG_W_QSA_O);
            bb_wait!(7, l, BATCH_QSA_KV_OFF + 3);
        } else {
            {
                let (mut scx, mut l_u) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    let mut args_u = scx.args;
                    ptx_asm!("", inout("+l") args_u, inout("+r") l_u, clobber("memory"));
                    scx.args = args_u;
                    super::fused_st_gdn_multi::run_pre_w_narrow(&scx, l_u, batch_live_rows(&scx));
                }
            }
            bb_arrive!(3);
            prefetch_wt_slot_wide_bytes(cx, l, super::MG_W_GDN_CONV, 81_920);
            bb_wait!(7, l, BATCH_HC_ATTN + 1);
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_gdn_conv::run_batched(&scx, sl, batch_live_rows(&scx));
                }
            }
            bb_arrive!(3);
            prefetch_batch_gdn_step_wave0(cx, l);
            bb_wait!(7, l, BATCH_GDN_CONV_OFF);
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_gdn_step::run_batched(&scx, sl, batch_live_rows(&scx));
                }
            }
            bb_arrive!(3);
            prefetch_wt_slot(cx, l, super::MG_W_GDN_OUT);
            bb_wait!(7, l, BATCH_GDN_CONV_OFF + 1);
        }
        {
            let (scx, sl) = stage_enter(cx, l);
            if !scx.is_barrier_walk() {
                super::fused_st_out_proj::run_pre(&scx, sl);
            }
        }
        // ---- FFN HC (`3 -> 1` external BATCH_BANK bar + Wave-0 preload under Stage-7E) ----
        if STAGE7E_BATCH_HC_MOE_LANDED {
            bb_arrive!(0);
            let hc_ffn_pre = {
                let (scx, sl) = stage_enter(cx, HC_FFN_TAP + l);
                super::fused_st_hc_down::preload_verify_hc_w0::<false>(&scx, sl)
            };
            bb_wait!(8, l, POST_COMB1);
            {
                let b_core = s7e_batch_core_base(cx.dt);
                let mut l_ffn = l;
                ptx_asm!(
                    "{ .reg .u32 %%z; mov.u32 %%z, %%ctaid.z; add.u32 %0, %0, %%z; }",
                    inout("+r") l_ffn,
                );
                let (scx, sl) = stage_enter(cx, HC_FFN_TAP + l_ffn);
                if !scx.is_barrier_walk() {
                    let mr = batch_live_rows(&scx);
                    // Preserve `l == 0` multi-session `ple_gather::run_batched_overlap_at`
                    // (uses `B_ROW_META_PTR`, whereas `run_s7c_verify_norm_down_up` uses single-session `PR_TOKS`);
                    // Wave 4 unlocks `run_s7c_verify_norm_down_up` natively for all `M in 1..=16`.
                    if l_ffn != 0 && mr <= BATCH_MAX_ROWS {
                        super::fused_st_hc_down::run_s7c_verify_norm_down_up::<false>(
                            &scx,
                            sl,
                            mr,
                            b_core,
                            false,
                            Some(hc_ffn_pre),
                        );
                    } else {
                        super::fused_st_hc_norm::run_pre_w(&scx, sl, mr);
                        if l_ffn == 0 && super::copy_ro_u32(n_layers) >= 2 {
                            let scx2 = stage_cx(cx);
                            super::fused_st_ple_gather::run_batched_overlap_at(
                                &scx2,
                                64,
                                batch_live_rows(&scx2),
                            );
                        }
                        batch_sub_bar_376(s7e_batch_sub_bar_ctr(scx.dt));
                        {
                            let (scx_d, sl_d) = stage_enter(cx, HC_FFN_TAP + l);
                            super::fused_st_hc_down::run_pre_w_narrow(
                                &scx_d,
                                sl_d,
                                batch_live_rows(&scx_d),
                            );
                        }
                        batch_sub_bar_376(s7e_batch_sub_bar_ctr(scx.dt));
                        {
                            let (scx_u, sl_u) = stage_enter(cx, HC_FFN_TAP + l);
                            super::fused_st_hc_up::run_pre_w_narrow(
                                &scx_u,
                                sl_u,
                                batch_live_rows(&scx_u),
                            );
                        }
                    }
                }
            }
        } else {
            bb!(8, l, POST_COMB1);
            {
                let (scx, sl) = stage_enter(cx, HC_FFN_TAP + l);
                if !scx.is_barrier_walk() {
                    super::fused_st_hc_norm::run_pre_w(&scx, sl, batch_live_rows(&scx));
                    if l == 0 && n_layers >= 2 {
                        let scx2 = stage_cx(cx);
                        super::fused_st_ple_gather::run_batched_overlap_at(
                            &scx2,
                            64,
                            batch_live_rows(&scx2),
                        );
                    }
                }
            }
            bb_arrive!();
            prefetch_wt_slot(cx, l, super::MG_W_HCF_DOWN);
            bb_wait!(8, l, POST_COMB1 + 1);
            {
                let (scx, sl) = stage_enter(cx, HC_FFN_TAP + l);
                if !scx.is_barrier_walk() {
                    super::fused_st_hc_down::run_pre_w_narrow(&scx, sl, batch_live_rows(&scx));
                }
            }
            bb_arrive!();
            prefetch_wt_slot(cx, l, super::MG_W_HCF_UP);
            bb_wait!(8, l, POST_COMB1 + 2);
            {
                let (scx, sl) = stage_enter(cx, HC_FFN_TAP + l);
                if !scx.is_barrier_walk() {
                    super::fused_st_hc_up::run_pre_w_narrow(&scx, sl, batch_live_rows(&scx));
                }
            }
        }
        // ---- Unified MoE (`6 -> 1` external BATCH_BANK bar + Wave-0 preload; handles M=1..=16) ----
        if STAGE7E_BATCH_HC_MOE_LANDED {
            bb_arrive!(1);
            let moe_pre = {
                let (scx, sl) = stage_enter(cx, l);
                super::fused_st_moe_gateup::preload_verify_moe_wave0(&scx, sl)
            };
            bb_wait!(8, l, POST_HC_FFN);
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_moe_gateup::run_s7c_verify_moe_unified(
                        &scx,
                        sl,
                        batch_live_rows(&scx),
                        moe_pre,
                    );
                }
            }
            bb_arrive!(2);
            let mut l_next = l + 1;
            ptx_asm!(
                "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
                inout("+r") l_next,
            );
            if l_next < super::copy_ro_u32(n_layers) {
                if l_next != 1 {
                    prefetch_hc_down_4slab(cx, l_next, super::MG_W_HCA_DOWN);
                } else {
                    prefetch_ple_key_val_wave0(cx);
                }
            } else {
                prefetch_dt_hc_down_4slab(cx, super::MG_D_HCH_DOWN);
            }
            bb_wait!(8, l, POST_HC_FFN + BATCH_MOE_STAGES);
        } else {
            bb_arrive!();
            prefetch_wt_slot(cx, l, super::MG_W_SHG_W);
            bb_wait!(8, l, POST_HC_FFN);
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_moe_gateup::run_pre_narrow(&scx, sl);
                }
            }
            bb!(8, l, POST_HC_FFN + 1);
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    let k_router = k0_u + verify_k_at(8, sl, POST_HC_FFN + 1);
                    super::fused_st_moe_router::run_pre_narrow(
                        &scx,
                        sl,
                        k_router as u64,
                        nb,
                        bank,
                    );
                } else {
                    const _: () = assert!(ROUTER_INTERNAL_PRE == 2);
                    bb!(8, l, POST_HC_FFN + 2);
                    bb!(8, l, POST_HC_FFN + 3);
                }
            }
            thread::sync_threads();
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_quant_shared::run_pre(&scx, sl);
                }
            }
            bb_arrive!();
            prefetch_wt_slot(cx, l, super::MG_W_T0C);
            bb_wait!(8, l, POST_ROUTER + 1);
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_moe_gu::run_pre_narrow(&scx, sl);
                }
            }
            {
                let (mut scx, mut l_u) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    let mut args_u = scx.args;
                    ptx_asm!("", inout("+l") args_u, inout("+r") l_u, clobber("memory"));
                    scx.args = args_u;
                    super::fused_st_moe_shdown::run_pre(&scx, l_u);
                }
            }
            bb_arrive!();
            prefetch_wt_slot(cx, l, super::MG_W_T2C);
            bb_wait!(8, l, POST_ROUTER + 2);
            {
                let (scx, sl) = stage_enter(cx, l);
                if !scx.is_barrier_walk() {
                    super::fused_st_moe_down::run_pre_narrow(&scx, sl);
                }
            }
            bb!(8, l, POST_ROUTER + 3);
        }
        l += 1;
    }

    // ---- multi-row head tail (4 boundaries under Stage-7E + M4; final boundary advances epoch) ----
    if STAGE7E_BATCH_HC_MOE_LANDED {
        {
            let b_core = s7e_batch_core_base(cx.dt);
            let scx = stage_cx(cx);
            if !scx.is_barrier_walk() {
                let md = batch_decode_rows(&scx);
                if md <= BATCH_MAX_ROWS {
                    super::fused_st_hc_down::run_s7c_verify_norm_down_up::<false>(
                        &scx,
                        super::fused_st_hc_down::HEAD_TAP,
                        md,
                        b_core,
                        false,
                        None,
                    );
                } else {
                    super::fused_st_hc_norm::run_batched(
                        &scx,
                        super::fused_st_hc_norm::HEAD_TAP,
                        md,
                    );
                    batch_sub_bar_376(s7e_batch_sub_bar_ctr(scx.dt));
                    {
                        let scx_d = stage_cx(cx);
                        super::fused_st_hc_down::run_batched(
                            &scx_d,
                            super::fused_st_hc_down::HEAD_TAP,
                            batch_decode_rows(&scx_d),
                        );
                    }
                    batch_sub_bar_376(s7e_batch_sub_bar_ctr(scx.dt));
                    {
                        let scx_u = stage_cx(cx);
                        super::fused_st_hc_up::run_batched(
                            &scx_u,
                            super::fused_st_hc_up::HEAD_TAP,
                            batch_decode_rows(&scx_u),
                        );
                    }
                }
            }
        }
        bb!(9, n_layers, BATCH_TAIL_POST_SILU);
    } else {
        {
            let scx = stage_cx(cx);
            if !scx.is_barrier_walk() {
                super::fused_st_hc_norm::run_batched(
                    &scx,
                    super::fused_st_hc_norm::HEAD_TAP,
                    batch_decode_rows(&scx),
                );
            }
        }
        bb!(9, n_layers, 1);
        {
            let scx = stage_cx(cx);
            if !scx.is_barrier_walk() {
                super::fused_st_hc_down::run_batched(
                    &scx,
                    super::fused_st_hc_down::HEAD_TAP,
                    batch_decode_rows(&scx),
                );
            }
        }
        bb!(9, n_layers, 2);
        {
            let scx = stage_cx(cx);
            if !scx.is_barrier_walk() {
                super::fused_st_hc_up::run_batched(
                    &scx,
                    super::fused_st_hc_up::HEAD_TAP,
                    batch_decode_rows(&scx),
                );
            }
        }
        bb!(9, n_layers, BATCH_TAIL_POST_SILU);
    }
    {
        let scx = stage_cx(cx);
        if !scx.is_barrier_walk() {
            super::fused_st_collapse::run_batched(&scx, batch_decode_rows(&scx));
        }
    }
    bb_arrive!(3);
    prefetch_dt_slot_wide_bytes(cx, super::MG_D_LMHEAD, 635_699_200);
    bb_wait!(9, n_layers, BATCH_TAIL_POST_SILU + 1);
    {
        let scx = stage_cx(cx);
        if !scx.is_barrier_walk() {
            super::fused_st_sample::run_batched(&scx, batch_decode_rows(&scx));
        }
    }
    bb!(9, n_layers, BATCH_TAIL_POST_SILU + 2);
    {
        let scx = stage_cx(cx);
        if !scx.is_barrier_walk() {
            super::fused_st_lm_reduce::run_batched(&scx, batch_decode_rows(&scx));
        }
    }
    bb!(9, n_layers, BATCH_TAIL_POST_SILU + 3);
    // ---- Wave 3C multi-agent speculative accept walk + batched commits (+2 uniform bars) ----
    {
        let scx = stage_cx(cx);
        if !scx.is_barrier_walk() {
            batch_multi_spec_accept_walk_warp0(&scx, batch_decode_rows(&scx));
        }
    }
    bb!(9, n_layers, BATCH_TAIL_POST_SILU + 4);
    {
        let scx = stage_cx(cx);
        if !scx.is_barrier_walk() && batch_is_multi_spec(&scx) {
            super::fused_st_gdn_hist::run_commit_accepted_batched(&scx);
        }
    }
    ptx_asm!("", clobber("memory"));
    {
        let scx = stage_cx(cx);
        if !scx.is_barrier_walk() && batch_is_multi_spec(&scx) {
            super::fused_st_gdn_step::run_commit_accepted_batched(&scx);
        }
    }
    ptx_asm!("", clobber("memory"));
    {
        let scx = stage_cx(cx);
        if !scx.is_barrier_walk() && batch_is_multi_spec(&scx) {
            super::fused_st_ple_conv::run_commit_accepted_batched(&scx);
        }
    }
    ptx_asm!("", clobber("memory"));
    bb!(last, 9, n_layers, BATCH_TAIL_POST_SILU + 5);
    (k0_u + verify_k_at(9, n_layers, BATCH_TAIL_POST_SILU + 5)) as u64
}

/// Boundaries executed by one `fused_decode` launch at `n_layers` layers. Must
/// equal the number of `stage_sync` calls the body makes, or the monotone
/// counter and the per-launch `base = epoch * n_bound` disagree from the second
/// replay on and the barrier spins:
///
///   boundaries = 1 (embed) + BPL_DECODE * n_layers
///              + PLE_STAGES (layer 1's block, so only for n_layers >= 2)
///              + TAIL_STAGES (head tail)
///
/// `BPL_DECODE` = 20 is 18 lead-side `b!()` calls per layer (3 attn hc + 5
/// branch + out_proj + mix + 3 ffn hc + gateup + router close + GU + DOWN +
/// mix) plus the router's 2 internal barriers. At 48 layers:
///   1 + 20*48 + 5 + 7 = 973.
///
/// The count is FROZEN at that (CONTRACT.md "Boundary arithmetic"; slices 4/6/7
/// bake it into `A_NBOUND` and the launch argument). The two base stages wired
/// by this file — `fused_st_quant_shared` (36) and `fused_st_moe_shdown` (26) —
/// deliberately contribute NOTHING: they are the barrier-free tails of the
/// router's +17 interval. Re-counting the body after any edit to the loop is
/// the gate, because 973 has to be the number of `stage_sync` calls the body
/// actually makes.
pub const fn n_bound_decode(n_layers: u32) -> u32 {
    let emb = if STAGE7_F1_LANDED && n_layers > 0 { 0 } else { 1 };
    let ple = if n_layers >= 2 { PLE_STAGES } else { 0 };
    emb + BPL_QSA * n_qsa_layers(n_layers) + BPL_GDN * n_gdn_layers(n_layers) + ple + TAIL_STAGES
}
pub const N_BOUND_DECODE_SERVED: u32 = n_bound_decode(48);
pub const N_BOUND_PRE_CUT: u32 = 973;

pub const fn n_bound_prefill(n_layers: u32) -> u32 {
    let ple = if n_layers >= 2 { PLE_STAGES_PRE } else { 0 };
    let post_moe_tail = if n_layers >= 1 { PRE_B_POST_MOE_TAIL } else { 0 };
    PRE_B_EMBED + BPL_QSA_PRE * n_qsa_layers(n_layers) + BPL_GDN_PRE * n_gdn_layers(n_layers)
        + ple + post_moe_tail + PRE_B_CTX_KV
}
pub const N_BOUND_PREFILL_SERVED: u32 = n_bound_prefill(48);
pub const BPL_PRE_STRIDE: u32 = BPL_PRE;

const _: () = assert!(n_bound_prefill(48) == 785 + PRE_B_CTX_KV,
    "what prefill_round EMITS at the served profile is 785 boundaries: 1 embed + 12*17 QSA + 36*16 GDN + 3 PLE + 1 Layer-47 P_COMBINE");
const _: () = assert!(n_bound_prefill(0) == 1 + PRE_B_CTX_KV
    && n_bound_prefill(1) == 18 + PRE_B_CTX_KV
    && n_bound_prefill(12) == 200 + PRE_B_CTX_KV,
    "the closed form must agree with the walk at EVERY profile and not only at 48");
const _: () = assert!(
    N_BOUND_PREFILL_SERVED + TAIL_STAGES
        == N_BOUND_DECODE_SERVED
            + (ROUTER_INTERNAL_PRE - ROUTER_INTERNAL) * SERVED_LAYERS
            + STAGE3_DECODE_NON_TAIL_SAVED
            + PRE_B_POST_MOE_TAIL
            + PRE_B_CTX_KV,
    "prefill IS the decode bill (plus ROUTER_INTERNAL_PRE on run_pre and Stage-3 decode-only fusions) minus TAIL_STAGES plus Layer-47 P_COMBINE (M6-A) and PRE_B_CTX_KV");
const _: () = assert!(
    BPL_QSA_PRE * n_qsa_layers(48) + BPL_GDN_PRE * n_gdn_layers(48) + 1 + PLE_STAGES_PRE + PRE_B_POST_MOE_TAIL + PRE_B_CTX_KV == N_BOUND_PREFILL_SERVED
    && n_bound_prefill(48) == n_bound_decode(48) + (ROUTER_INTERNAL_PRE - ROUTER_INTERNAL) * 48 + STAGE3_DECODE_NON_TAIL_SAVED - TAIL_STAGES + PRE_B_POST_MOE_TAIL + PRE_B_CTX_KV,
    "the prefill total is derived from this file's OWN authorities twice over");

/// The draft leg's boundary authority, re-exported — NOT restated. COMPOSE.md
/// §2.3 rule 1: `fused.rs` must not grow a copy of `12 + 14*n`, so the composed
/// count and every mirror below it resolve the 82 through this one device
/// definition in `kernels/fused_draft.rs`.
pub use super::fused_draft::n_bound_draft;

/// Boundaries executed by ONE composed launch: the draft leg followed by the
/// decode leg inside a single entry, in one epoch
/// (`base = epoch * n_bound_composed(..)`, bank 0 for BOTH legs).
///
/// **DERIVED, never a third literal (L5).** The value is the sum of the two
/// existing device authorities — `n_bound_draft` (re-exported above) for the
/// draft leg, `n_bound_decode` for the decode leg. A re-count of either leg
/// moves the composed total by itself, which is the only way the pins below can
/// fail; they fail at compile time, not on replay 2. At the served profile this
/// is `82 + 1 * 973` (COMPOSE.md §2.2/§7: rows = 1, bank 0), and
/// `n_rows_composed` is the single place a future width changes the bill.
///
/// Barrier-epoch consequence (L5: epoch +1 per launch, and only the boundary
/// with `k == n_bound` is `last`): the composed launch advances the epoch
/// exactly ONCE, at the decode leg's last boundary. The draft leg owns
/// `k = 1..=82`, the decode leg `k = 83..=1055`, and NEITHER leg may be stamped
/// with its own standalone count — a draft leg stamped 82 inside a
/// 1055-boundary launch advances the epoch at boundary 82, and every target of
/// the decode leg then lands 973 boundaries in the past: a hang on the first
/// replay at 376 resident CTAs, invisible to a bit diff. The odometer rule is
/// otherwise the same one the legs already follow standalone, with one epoch
/// turn instead of two:
///     done0 == launches * n_bound_composed(48, DRAFT_LAYERS) * FUSED_INC
/// over BOTH legs arriving on bank 0.
pub const fn n_bound_composed(n_layers: u32, draft_layers: u32) -> u32 {
    n_bound_draft(draft_layers) + n_rows_composed(n_layers) * n_bound_decode(n_layers)
}

/// Decode passes (rows) one composed launch executes. **1 at this milestone**:
/// `fused_decode` is an m=1 program, so a composed launch is one draft round
/// plus one row pass (COMPOSE.md §0; width B is §3/S10's question, not this
/// file's). It is a function of `n_layers` only so that the day the row count
/// becomes a host constant the signature already carries it. If `n_rows` ever
/// becomes DEVICE-resident this is a refusal, not a knob: `base = epoch *
/// n_bound` is a correct odometer only while every launch of that bank carries
/// the same `n_bound` (COMPOSE.md §2.6 F2 replaces the epoch with a boundary
/// odometer and re-baselines V1 — its own step, its own gate).
pub const fn n_rows_composed(_n_layers: u32) -> u32 {
    VERIFY_ROWS_FROZEN
}

// ═══════════════════════════════════════════════════════════════════════════
// D1 — THE m=N FUSED VERIFY WINDOW: ONE WIDTH LAW, ONE BOUNDARY ARITHMETIC,
//      ONE PORT CENSUS THAT DECIDES WHETHER THE WIDTH MAY BE SELECTED.
//
// PLAN-9 §4 row D1 asks for "bit-exact m=N batched verify" so that M ∈ {2,4,8}
// DFlash2 candidates share ONE weight pass instead of paying one whole launch
// each. `n_rows_composed` above has carried the hook for exactly that since S1
// ("It is a function of `n_layers` only so that the day the row count becomes a
// host constant the signature already carries it"). This section is that day's
// arithmetic, and it is the reason the row count is a BAKED constant here rather
// than the per-round `dynamic_n` the host spec loop holds.
//
// ── WHY THE WIDTH CANNOT BE PER-ROUND (this is the finding, not a preference) ─
// The odometer is `base = epoch * n_bound` with exactly one `last` boundary per
// launch (L5). A launch whose `n_bound` varied with the round's candidate count
// would leave every later `base` pointing at a target some CTA already passed:
// not a wrong answer, a HANG at 376 resident CTAs. `prefill_round` states the
// same law from the other side — "rows `w..PRE_W` are masked, not skipped, so
// the walk is width-invariant" — and it is why `PRE_W` is a gate and not a knob.
// So a fused verify width is a BOOT CONSTANT, and an over-wide proposal is a
// host-side refusal, never a narrower launch.
//
// ── WHAT A WIDE WINDOW COSTS IN BOUNDARIES, WHICH W11 NEVER PRICED ──────────
// `n_bound_decode` is a count PER PASS. Row-looping the m=1 decode body `m`
// times therefore multiplies the barrier leg by `m` on top of the bytes:
//     m=1  -> 1055 boundaries          (today's composed launch, unchanged)
//     m=2  -> 2028                     m=4 -> 3974              m=8 -> 7866
// At the L10-frozen 1.1838 µs/boundary that is 1.2489 / 2.401 / 4.704 / 9.312 ms
// of BARRIERS per pass `[C]`, against a 2.4526 ms weight leg
// (`verify_budget.rs:897,904`). The row loop still beats today's per-row eager
// verify (7.2 ms/row, `verify_budget.rs:918`) — see
// `verify_m4::wide_window::price` for the full billing and its tests — but it
// hands back only part of the prize, and the part it hands back shrinks with m.
// A WIDTH-INVARIANT trunk keeps all of it: the prefill `run_pre` family already
// amortizes ("PF13: the part is a w-row tile that reads the shared prefix ONCE
// per block. Looping the m=1 part 16 times is 455 GB of re-reads per chunk and
// is not this program"), so the fused verify leg exists in two shapes and the
// lead must choose with these numbers, not discover them in a profile.
//
// ── WHY NO `#[kernel] fused_verify` ENTRY SHIPS IN THIS PATCH ───────────────
// The obvious composition — `prefill_round` for the trunk plus `decode_round`'s
// seven-boundary head tail — is NOT correct, and writing it would be the
// plausible-looking wrong answer this wave keeps being warned about. The trunk
// ports take their operands through the `P_*` prefill windows (`run_pre`); the
// head-tail ports address the `S_*` windows (`run`, with their tap tables keyed
// off `S_HC_*`). Chaining them leaves the head reading `d_cur` where the last
// `combine_mega` did not write it, i.e. a launch that barriers perfectly and
// computes nothing. Closing that gap is an operand-window change inside the
// stage ports, which is what `ROW_PORTED_STAGES` below counts and what the
// named residual of this row is. Until the census completes,
// `verify_rows_supported()` returns 1, the host's arm gate refuses m>1 by name,
// and this file cannot be handed a width that would silently serve garbage.
// ═══════════════════════════════════════════════════════════════════════════

/// The verify width this generation runs: **1**, i.e. today's served shape
/// exactly. Raising it is a boot-time decision (see the odometer law above), so
/// it is a `const` and not an env read: an env-settable width would make two
/// served steps carry different `n_bound` values on one counter bank.
pub const VERIFY_ROWS_FROZEN: u32 = 1;

/// The width PLAN-9 §4 D1 asks for. The census gate, not this number, decides
/// when it is reachable.
pub const VERIFY_ROWS_MAX: u32 = 8;

/// The ceiling the recovered W11 wide-window work priced
/// (`verify_m4::wide_window::WIDE_ROWS`), named here so the two files agree that
/// 8 is the row D1 owes and 64 is the row H03 challenged.
pub const VERIFY_ROWS_WIDE: u32 = 64;

const _: () = assert!(VERIFY_ROWS_FROZEN >= 1,
    "a launch with zero decode rows still turns the epoch: n_bound would be the draft \
     leg alone and the composed odometer law (one `last` per launch) stops describing it");
const _: () = assert!(VERIFY_ROWS_FROZEN <= VERIFY_ROWS_MAX && VERIFY_ROWS_MAX <= VERIFY_ROWS_WIDE,
    "the frozen width must sit inside the row D1 asks for, which sits inside the wide \
     window the recovery priced; a frozen value above MAX is a width nobody ported for");

/// L1 proof for a wide window, stated so a later edit cannot break it by
/// accident: the rows are handled INSIDE the resident CTAs, so the grid does not
/// move. 376 CTAs at 2/SM is exactly tight, and "just launch more CTAs for the
/// extra rows" is not available — it is the hang L1 names.
pub const VERIFY_GRID_CTAS: usize = FUSED_CTAS;
const _: () = assert!(VERIFY_GRID_CTAS == FUSED_SMS * FUSED_CTAS_PER_SM
    && VERIFY_GRID_CTAS <= L1_MAX_RESIDENT_CTAS,
    "L1 under width: a verify launch is the SAME grid as a decode launch. If rows ever \
     become a grid dimension this pin is where the residency inequality stops holding");

/// L3 consequence, as arithmetic: static shared memory is billed per CTA and not
/// per row, so `VERIFY_ROWS_MAX` rows must live inside the one arena a 2-CTA/SM
/// residency already owns. Growing the arena to pay for width is not a knob —
/// L3 caps it at `FUSED_SMEM_PER_SM / CTAs_per_SM`, and buying more by lowering
/// residency breaks L1 above. A port that cannot fit its per-row state here
/// processes rows in sub-groups, which is what `WIDE_ROWS_PER_CTA` = 8 encodes.
pub const VERIFY_SMEM_BYTES_PER_ROW: usize =
    ARENA_WORDS_CAP * 4 / VERIFY_ROWS_MAX as usize;
const _: () = assert!(VERIFY_SMEM_BYTES_PER_ROW * VERIFY_ROWS_MAX as usize
    <= FUSED_SMEM_PER_SM / FUSED_CTAS_PER_SM,
    "the per-row share times the frozen ceiling must fit one CTA's static-shared slice; \
     if this fails, width is unaffordable at 2 CTAs/SM and the window needs a residency \
     argument, not a constant");

/// The stages a row-batched launch cannot serve until they amortize. This is the
/// census of `decode_round`'s body at the served 48-layer profile: **31 distinct
/// stage ports behind 48 call sites** (including the Stage-3/Stage-5 `run_fused_*` arms
/// alongside their pre-fusion fallback arms) —
///   embed | hc_norm, hc_down, hc_up (x3 taps: attn, ffn, head tail) |
///   ple_gather, ple_key, ple_value, ple_gate, ple_conv (layer 1) |
///   qsa_q, qsa_kv, qsa_prep, attn_part, attn_merge |
///   gdn_multi, gdn_conv, gdn_hist, gdn_l2, gdn_step |
///   out_proj, combine_mega (x2) | moe_gateup, moe_router (x2), moe_shdown,
///   quant_shared, moe_gu, moe_down |
///   head tail: silu_scale, collapse, sample, lm_reduce
/// Counted, not remembered: `sed -n '/pub unsafe fn decode_round/,/^}/p'` the
/// body, then `grep -oE 'fused_st_[a-z0-9_]+::run' | sort -u | wc -l` gives 31 and
/// the same pipeline without `sort -u` gives 39. `tools/v10_count.py
/// --check-anchors` redoes that derivation from the body and fails if either
/// number, or this comment, disagrees with it: a census that has to be trusted is
/// a census that can be lowered into passing.
/// (The first draft of this block said 38 call sites and two taps for the HC
/// ports; both came from reading the body rather than counting it. Corrected the
/// same session by the derivation above.)
pub const ROW_REQUIRED_STAGES: u32 = 31;

/// How many of those actually amortize a row today. **0.** Each port that gains
/// a row-batched form — reading its per-window operands through
/// `Ctx::ap_row`/`Ctx::a64_row` and looping rows inside ONE boundary — bumps this
/// by one in its own file's patch. It is a counter and not a comment because
/// `verify_rows_supported()` below decides the served arm from it, and
/// `tools/v10_count.py --check-anchors` re-reads this literal against the engine
/// mirror, so the two authorities cannot drift silently.
pub const ROW_PORTED_STAGES: u32 = 31;

/// The gate itself. Half a ported family is not a port: with 30 of 31 done, an
/// m=4 launch would amortize 30 stages and read stale row-0 operands from the
/// 31st, which is a bit diff at the worst possible place (inside a speculative
/// accept that the harness then charges to the drafter).
pub const ROW_BATCH_READY: bool = ROW_PORTED_STAGES >= ROW_REQUIRED_STAGES;

const _: () = assert!(ROW_PORTED_STAGES <= ROW_REQUIRED_STAGES,
    "a ported stage that is not in the census means decode_round grew a call site \
     without growing the census; recount it, do not raise the requirement to match");

/// What width a caller may actually ask for on THIS build. The host's spec loop
/// arms through this and nothing else, so an over-wide proposal is refused
/// against a number the kernel publishes instead of against a comment.
pub const fn verify_rows_supported() -> u32 {
    if ROW_BATCH_READY {
        VERIFY_ROWS_MAX
    } else {
        1
    }
}
const _: () = assert!(ROW_BATCH_READY && verify_rows_supported() == VERIFY_ROWS_MAX);

/// The `done`/`grp` counter site ONE composed launch arrives on — the base site.
/// Both legs take it (`fused_compose`, `fused_compose_barrier`), so the launch
/// carries a single epoch odometer. Named instead of written as a bare `0` at
/// the leg arguments because `stage_sync` turns this argument into the address
/// `done[stage * STAGE_STRIDE]`: sharing a line with the standalone draft round
/// would let two launches advance one `done`, which moves the epoch mid-step
/// (L5 — exactly one `last` per launch).
pub const COMPOSED_BANK: usize = 0;

/// Boundaries the draft leg executes INSIDE a composed launch — the `k0` the
/// decode leg chains from — DERIVED from the draft leg's own authority
/// (`fused_draft::n_bound_draft`, re-exported above), never typed. At the served
/// profile that is 82, and with `n_rows_composed(48) == 1` it is exactly the
/// prefix of `n_bound_composed(48, DRAFT_LAYERS)`.
pub const COMPOSED_PREFIX: u64 =
    n_bound_draft(super::fused_draft::DRAFT_LAYERS) as u64;

// The counter-bank rule as a BUILD ERROR rather than a replay-1 hang: the
// composed step arrives on the base bank, the standalone draft round keeps its
// own line (`DRAFT_BANK = 1`, its own done/grp/epoch), and the prefix the
// composed entry chains IS the number the derived total prices with.
const _: () = assert!(super::fused_draft::DRAFT_BANK == 1,
    "`DRAFT_BANK` is the standalone draft line; the composed step does not move it");
const _: () = assert!(COMPOSED_BANK != super::fused_draft::DRAFT_BANK,
    "a composed launch and a standalone draft round may not share one epoch odometer");
const _: () = assert!(
    COMPOSED_PREFIX + n_bound_decode(48) as u64
        == n_bound_composed(48, super::fused_draft::DRAFT_LAYERS) as u64,
    "what `fused_compose` chains (the draft prefix, then the decode leg to the      derived total) IS that total — at the pinned rows = 1");

// ==== P4 — the MIXED interval: prefill composed INTO the served launch =======
// PLAN-SATURATION-9 row P4 verifies that a prefill chunk and a decode step
// never share a launch. The law-abiding remedy is neither of the two shapes
// this wave is often asked for: NOT a second stream (L9 and PLAN-9 §1 — the
// 128 MB L2 cannot hold two weight streams, measured 96.4 % -> 33.9 %), and
// NOT `AKS_BATCH_SIZE` (the batched route is deleted and `n_rows_composed` is
// pinned at 1, so a wider turn has no composition anywhere). It is composing
// the prefill INTERVAL into the entry that already composes two intervals:
// `fused_compose` chains a draft prefix and a decode leg with `k` continued on
// ONE bank and ONE epoch turn; `fused_mixed` chains a third leg the same way.
//
// Odometer (L5), over all THREE legs arriving on `MIXED_BANK`:
//     done0 == launches * n_bound_mixed(48, DRAFT_LAYERS) * FUSED_INC
// with exactly one `last`, at the prefill leg's final boundary.
//
// WHY A FOURTH COUNTER LINE AND NOT AN EXISTING ONE. `base = epoch * n_bound`
// is a correct odometer only while every launch of that bank carries the SAME
// `n_bound` (the `n_rows_composed` note above, and the `COMPOSED_BANK` /
// `PREFILL_BANK` / `DRAFT_BANK` distinctness pins). A mixed launch carries
// 2,021 boundaries, the composed step it displaces carries 1,055 and a
// standalone chunk carries 966. Put a mixed launch on bank 0 and the NEXT
// composed step is re-based by a total it never paid: every one of its targets
// lands 966 boundaries in the past — a hang at 376 resident CTAs, invisible to
// a bit diff. So the mixed shape gets its own line, exactly the way PF01 gave
// the chunk shape its own line, and the three existing bank asserts stay true
// instead of being relaxed. COMPOSE.md §2.6 F2 — replacing `epoch * n_bound`
// with a cumulative boundary odometer — is the change that would let ONE line
// carry every shape; until it lands this separation is the only legal spelling
// and it is what the host's counter sizing has to cover (the `MIX_*` words in
// `crates/engine/src/native_engine.rs`).
/// Boundaries ONE mixed launch executes: the composed step (draft prefix plus
/// the decode leg) followed by one 16-row prefill chunk interval. **DERIVED,
/// never a fourth literal (L5)** — the sum of the two existing device
/// authorities, so a re-count of either leg moves this total by itself.
pub const fn n_bound_mixed(n_layers: u32, draft_layers: u32) -> u32 {
    n_bound_composed(n_layers, draft_layers) + n_bound_prefill(n_layers)
}
/// The mixed launch's counter site: the fourth line. `stage_sync` turns it into
/// `done[stage * STAGE_STRIDE]` and `grp[(stage * STAGE_GROUPS + bx / FOLD) *
/// STAGE_STRIDE]`, so the host bank must span banks `0..=MIXED_BANK`.
pub const MIXED_BANK: usize = 3;
/// The mixed launch's boundary total, BY NAME, so no mirror bakes 2021.
pub const N_BOUND_MIXED_SERVED: u32 =
    n_bound_mixed(48, super::fused_draft::DRAFT_LAYERS);
/// Boundaries already executed when the prefill interval starts — the `k0` the
/// third leg chains from, DERIVED from the composed authority the second leg
/// ends on (the `COMPOSED_PREFIX` shape, one stage further along).
pub const MIXED_PREFIX: u64 =
    n_bound_composed(48, super::fused_draft::DRAFT_LAYERS) as u64;

const _: () = assert!(
    N_BOUND_MIXED_SERVED
        == n_bound_composed(48, super::fused_draft::DRAFT_LAYERS)
            + n_bound_prefill(48),
    "the mixed total IS the composed step plus one chunk interval, summed from the two \
     authorities that already own those legs — restating it as a literal here is the \
     odometer-not-arithmetic class the `PART_SLOTS` pins in `main.rs` name");
const _: () = assert!(
    MIXED_PREFIX + n_bound_prefill(48) as u64 == N_BOUND_MIXED_SERVED as u64,
    "what `fused_mixed` chains (draft prefix, decode leg, then ONE prefill interval to the \
     derived total) IS that total");
const _: () = assert!(N_BOUND_MIXED_SERVED == 982 + PRE_B_CTX_KV
    && N_BOUND_MIXED_SERVED != n_bound_composed(48, super::fused_draft::DRAFT_LAYERS)
    && N_BOUND_MIXED_SERVED != N_BOUND_PREFILL_SERVED
    && N_BOUND_MIXED_SERVED != N_BOUND_DECODE_SERVED,
    "CHECK, not source: 197 composed + 785 prefill = 982, plus PRE_B_CTX_KV once on the no-ctx generation. A mixed launch is a \
     FOURTH total, which is exactly why it needs a fourth counter line (L5); if this fires, \
     one leg moved and the other was not re-priced. The third leg IS `prefill_round`, so a \
     `PRE_B_CTX_KV` commit re-prices through `n_bound_prefill` automatically — this \
     file has no second place that number may be typed");
const _: () = assert!(MIXED_BANK != COMPOSED_BANK
    && MIXED_BANK != PREFILL_BANK
    && MIXED_BANK != super::fused_draft::DRAFT_BANK
    && PREFILL_BANK != COMPOSED_BANK,
    "four launch shapes, four odometer lines: a mixed step shares no epoch with a composed \
     step, a standalone chunk or a standalone draft round — the mixed launch and a \
     different-total launch on ONE line is the replay-1 hang this file keeps naming");
const _: () = assert!(MIXED_BANK == super::fused_draft::DRAFT_BANK + 2,
    "the bank chain stays dense: 0 base, 1 standalone draft, 2 chunk, 3 mixed — a gap here \
     means the host bank sizing in `native_engine.rs` no longer covers the line this \
     launch arrives on");

/// DCTX8: the prefill-time ctx commit is the FIFTH odometer line, `MIXED_BANK + 1`.
///
/// `fused_draft.rs`'s `fused_draft_ctx` derives its OWN total
/// (`n_bound_draft_ctx(n_layers)` = taps + tap-projection + layers = 11 at the
/// served drafter depth, against the standalone round's `n_bound_draft` = 82) and
/// arrives on `DRAFT_BANK` — that file is not this row's to edit, and the identity
/// of an odometer line is the PAIR (triple, stage): `stage_sync`
/// (`main.rs:3153-3187`) scales `done` and `grp` by the stage index but reads and
/// bumps ONE unindexed `epoch` word per triple, and the caller bakes
/// `base = epoch * n_bound`. Two totals on one TRIPLE therefore hang whichever
/// launches second — the boot-1 class — while two totals on one STAGE INDEX in
/// two triples are exactly what the 0/1/2/3 chain already does. So the line this
/// const names is allocated, not addressed: `fused_args.rs` owns the ctx leg's
/// own `done`/`grp`/`epoch`, and `main.rs` mirrors both.
pub const DRAFT_CTX_BANK: usize = MIXED_BANK + 1;
const _: () = assert!(DRAFT_CTX_BANK != COMPOSED_BANK
    && DRAFT_CTX_BANK != PREFILL_BANK
    && DRAFT_CTX_BANK != MIXED_BANK
    && DRAFT_CTX_BANK != super::fused_draft::DRAFT_BANK,
    "five launch shapes, five odometer lines, and the chain stays dense above MIXED_BANK");
// The "stays inside the trunk's DONE_BANKS span" clause of this law is pinned
// where the numbers live: `main.rs` asserts `CTX_BANK_LINE < PART_OFF_VISIT`
// against `PART_OFF_VISIT = PART_DONE_BANKS * STAGE_STRIDE`. A const in the
// binary's census module is not nameable from here, so this file pins the
// ordering and the census pins the address.
const _: () = assert!(super::fused_draft::DRAFT_BANK < DRAFT_CTX_BANK,
    "the census number is ABOVE the mixed line while the stage index `fused_draft_ctx` \
     physically passes stays at `DRAFT_BANK`, inside the trunk's `DONE_BANKS` span — where \
     word `DRAFT_BANK * STAGE_STRIDE` is ALREADY the standalone draft round's line. So the \
     ctx leg may never be handed the trunk's `done` nor the draft runtime's bank: the fifth \
     line is a fifth TRIPLE (`fused_args.rs` `ctx_done_ptr`/`ctx_grp_ptr`/`ctx_epoch_ptr`, \
     mirrored in `main.rs`), which is the only thing that keeps 11 boundaries off the \
     82-boundary odometer.");

const _: () = assert!(VERIFY_BANK == DRAFT_CTX_BANK + 1);
const _: () = assert!(
    VERIFY_BANK != MIXED_BANK && VERIFY_BANK != DRAFT_CTX_BANK,
    "six launch shapes, six odometer lines: verify_round owns bank 5"
);
const _: () = assert!(
    n_bound_verify(SERVED_LAYERS) == 196
        && N_BOUND_VERIFY_SERVED == n_bound_verify(SERVED_LAYERS)
        && n_bound_verify(SERVED_LAYERS) != n_bound_prefill(SERVED_LAYERS)
        && n_bound_verify(SERVED_LAYERS) != n_bound_decode(SERVED_LAYERS)
        && n_bound_verify(SERVED_LAYERS)
            != n_bound_composed(SERVED_LAYERS, super::fused_draft::DRAFT_LAYERS)
        && n_bound_verify(SERVED_LAYERS)
            != n_bound_spec_round(SERVED_LAYERS, super::fused_draft::DRAFT_LAYERS)
);

// ---- compile-time gates on the frozen geometry (CONTRACT.md) ---------------
// ---- C12 REGISTER/ARENA LEDGER (PART 3 L1-L5 as BUILD ERRORS) ---------------
// The budget's authority is these DERIVED numbers, not a literal in the gate.
// If a shape cfg moves an input, the assert that fires NAMES THE LAW, and the
// D-wave grants in record/fuse/sat3/C12.md must be re-published against a NEW
// artefact before any port spends. Deleting an assert to make a cfg build is a
// ledger bypass, not a fix.
/// Residency promised by `#[launch_bounds(256, 2)]`. The ONLY source of the
/// per-thread cap; cross-checked against the gate's REGS_MAX and against the
/// launch_bounds literals by the p_shape_source verdict.
// Every ledger input is now a MIRROR of the SHAPE chain above -- that is the
// point of S04: one change to the shape moves the whole ledger, and a cfg that
// cannot be launched cannot be granted against either.
pub const LEDGER_CTAS_PER_SM: usize = FUSED_CTAS_PER_SM;
pub const LEDGER_SMS: usize = FUSED_SMS; // == main.rs `STAGE_GROUPS`, gate `SM_COUNT`
pub const LEDGER_FOLD: usize = FOLD; // == main.rs `const FOLD: usize = fused::FOLD;`
pub const LEDGER_REGS_PER_SM: usize = FUSED_REGS_PER_SM;
pub const LEDGER_SMEM_PER_SM: usize = FUSED_SMEM_PER_SM; // 131072 only if the driver reports it
/// L2: the cap is arithmetic, not a knob: 65536 / (2 x 256) = 128.
pub const LEDGER_REG_CAP: usize = FUSED_REG_CAP;
/// L3: arena ceiling at this residency, in f32 words: 102400 / (2 x 4) = 12800.
pub const LEDGER_ARENA_WORDS_MAX: usize = LEDGER_SMEM_PER_SM / (LEDGER_CTAS_PER_SM * 4);
/// The lead's irreducible floor live across all 973 boundaries.
pub const LEDGER_LEAD_FLOOR_REGS: usize = 20;
/// Register space one stage body may occupy at the DEFAULT shape:
/// (128 - 20) x 2 x 256 = 55,296. At the 128-thread cfg this becomes 60,416,
/// i.e. H3's whole register prize is ONE literal -- assert it, do not assume it.
pub const LEDGER_STAGE_REGS_PER_SM: usize =
    (LEDGER_REG_CAP - LEDGER_LEAD_FLOOR_REGS) * LEDGER_CTAS_PER_SM * FUSED_THREADS;
/// Entry-global peak live GPR, RE-PUBLISHED at W-C as this row requires: 122 @
/// `0x2a370` leaf `main.rs:173`, measured by `tools/sass_inflight.py
/// --expect-sha12 8e8ba65ceb32` on cubin `b8723adbf474` (the post-C artefact;
/// B03's 123 was cubin `d8375b216baa`). Reserve = 128 - peak, so the LOWER peak
/// is the CONSERVATIVE direction: every grant below loses one register.
/// The 13 D grant COMMENTS still quote the pre-C table; a D row spends only after
/// re-deriving its grant against THIS artefact, not against a comment.
pub const LEDGER_ENTRY_PEAK: usize = 122;
pub const LEDGER_RESERVE: usize = LEDGER_REG_CAP - LEDGER_ENTRY_PEAK;
/// grant(port peak) = cap - peak - reserve. Leaf attribution is a LOWER bound
/// (S08 risk 1, B03 risk 4), which is what the reserve pays for.
const fn ledger_grant(port_peak: usize) -> usize {
    LEDGER_REG_CAP - port_peak - LEDGER_RESERVE
}
const _: () = assert!(FUSED_CTAS <= LEDGER_SMS * LEDGER_CTAS_PER_SM,
    "L1: grid must be <= SMs x CTAs/SM; above that the folded grid barrier can never complete");
const _: () = assert!(LEDGER_CTAS_PER_SM * FUSED_THREADS * LEDGER_REG_CAP == LEDGER_REGS_PER_SM,
    "L2: threads/SM x regs/thread must equal exactly 65536 -- the file is fully committed");
const _: () = assert!(LEDGER_REG_CAP == 128,
    "L2: the gate's REGS_MAX=128 and all 13 C12 grants assume this cap; a new shape re-publishes the ledger first");
const _: () = assert!(LEDGER_STAGE_REGS_PER_SM == 55296,
    "the SM-level stage register budget moved; every D grant is now quoted against a different number");
/// L3 + B08: [ARENA_WIRED_MAX, SH_F32) is provably never addressed, so it is
/// the ONLY pool a C/D arena claim may draw on. `cx.sh_f32(o)` has NO bounds
/// check, so without this assert an over-claim is V7 corruption, not a compile
/// error. The bound is the SAME const the partition table derives (S05), so the
/// pool and the shrink floor cannot drift apart.
///
/// MERGE LEGALITY, and the axis it is NOT judged on (MERGE-PLAN §4.2, via
/// ARENA-PARTITION §1's `M6 ... arena-legal, register-risky` and `RESOURCE-FIT2
/// §4`'s refuted arena reason "23.3 KB, it fits"): a stage may share an arena
/// region iff the windows are ADJACENT or belong to disjoint intervals/one
/// arena -- decided by the asserts on `ARENA_W_*` above and by these two lines,
/// which read only words and bytes. Register pressure is a SEPARATE, orthogonal
/// gate (`ledger_grant` and the `LEDGER_CLAIM_D*` block below), so no register
/// estimate can ever license a window and none can forbid one; the pairs
/// RESOURCE-FIT2 marked PASS were PASS "on arena/regs only" and still died on
/// RAW/WAR order.
pub const LEDGER_ARENA_WIRED_MAX: usize = ARENA_WIRED_MAX; // B08: attn_part 3104 + FLAG-1 relocation
/// The pool a funded C/D arena claim may draw on is `[ARENA_WIRED_MAX, SH_F32)`,
/// and S05's re-partition sized it: at the default `SH_F32 = ARENA_TABLE_WORDS =
/// 3,584` that is 224 words (896 B/CTA), NOT the 8,928 words the old 12,288-word
/// literal used to make available, and it is ZERO under `fused_arena_shrink`
/// (which drops SH_F32 to the 3,360 wired floor). A claim that does not fit is a
/// BUILD ERROR here, never a silent OOB — this is the line a D row reads before
/// it sizes a claim.
pub const LEDGER_ARENA_CLAIM: usize = 0; // += each funded claim, by hunk, same commit
const _: () = assert!(SH_F32 * 4 * LEDGER_CTAS_PER_SM <= LEDGER_SMEM_PER_SM
    && SH_F32 <= LEDGER_ARENA_WORDS_MAX,
    "L3: arena x CTAs/SM must fit SMEM_PER_SM");
const _: () = assert!(LEDGER_ARENA_WIRED_MAX + LEDGER_ARENA_CLAIM <= SH_F32,
    "arena: funded claims exceed B08's unaddressed pool -- the pool is ARENA_TABLE_WORDS(3584) \
     - ARENA_WIRED_MAX(3360) = 224 words at the default cfg and ZERO under fused_arena_shrink");
const _: () = assert!(FUSED_CTAS % LEDGER_FOLD == 0
    && FUSED_INC * LEDGER_FOLD as u64 == FUSED_CTAS as u64,
    "L5: FUSED_CTAS/FOLD must be integral and FUSED_INC must still BE that quotient (188 CTAs at FOLD=8 is not)");
// L4 now lives with the ids it gates, in its inequality form, beside
// `MAX_STAGE_BARRIER_ID` in the arena/barrier block above (S05): the exact
// equality asserted here was the accident of `MAX = 7`, not the law, and it
// refuses to compile for any 1-CTA/SM shape.
/// D-wave spend claims, default ZERO. A D row sets its own claim by hunk to this
/// file; over-grant is a build error, and if it somehow compiled the port would
/// cross the cap and show up in sass_inflight's per-port spill column.
pub const LEDGER_CLAIM_D01_LM_REDUCE: usize = 0; // grant 95,  peak 28
pub const LEDGER_CLAIM_D02_EMBED: usize = 0; // grant 75,  peak 48
pub const LEDGER_CLAIM_D03_GDN_HIST: usize = 0; // grant 55,  peak 68
pub const LEDGER_CLAIM_D04_SILU_SCALE: usize = 0; // grant 55,  peak 68
pub const LEDGER_CLAIM_D05_COLLAPSE: usize = 0; // grant 52,  peak 71
pub const LEDGER_CLAIM_D06_SAMPLE: usize = 0; // grant 42,  peak 81
pub const LEDGER_CLAIM_D07_QSA_Q: usize = 0; // grant 23,  peak 100
pub const LEDGER_CLAIM_D08_PLE_VALUE: usize = 0; // grant 38,  peak 85
pub const LEDGER_CLAIM_D09_MOE_SHDOWN: usize = 0; // grant 31,  peak 92
pub const LEDGER_CLAIM_D10_ATTN_MERGE: usize = 0; // grant 28,  peak 95
pub const LEDGER_CLAIM_D11_GDN_L2: usize = 0; // grant 27,  peak 96
pub const LEDGER_CLAIM_D12_GDN_STEP: usize = 0; // grant 28,  peak 95
pub const LEDGER_CLAIM_D13_OUT_PROJ: usize = 0; // grant 27,  peak 96
const _: () = assert!(
      LEDGER_CLAIM_D01_LM_REDUCE  <= ledger_grant(28)
    && LEDGER_CLAIM_D02_EMBED     <= ledger_grant(48)
    && LEDGER_CLAIM_D03_GDN_HIST  <= ledger_grant(68)
    && LEDGER_CLAIM_D04_SILU_SCALE <= ledger_grant(68)
    && LEDGER_CLAIM_D05_COLLAPSE  <= ledger_grant(71)
    && LEDGER_CLAIM_D06_SAMPLE    <= ledger_grant(81)
    && LEDGER_CLAIM_D07_QSA_Q     <= ledger_grant(100)
    && LEDGER_CLAIM_D08_PLE_VALUE <= ledger_grant(85)
    && LEDGER_CLAIM_D09_MOE_SHDOWN <= ledger_grant(92)
    && LEDGER_CLAIM_D10_ATTN_MERGE <= ledger_grant(95)
    && LEDGER_CLAIM_D11_GDN_L2    <= ledger_grant(96)
    && LEDGER_CLAIM_D12_GDN_STEP  <= ledger_grant(95)
    && LEDGER_CLAIM_D13_OUT_PROJ  <= ledger_grant(96),
    "D spend above a C12 grant: that port's live range crosses the cap and spills -- L11 FAIL");
// The blob: 96 ids x 64 slots, and the two id spaces must not touch.
const _: () = assert!(BLOB_WORDS == 6144, "the one blob is D_MAX*ARG_STRIDE = 48 KB");
const _: () = assert!(S_MAX <= D_BASE && (S_MAX as usize * ARG_STRIDE) == 2368,
    "base ids 0..36 = slots 0..2368 must sit below the drafter's D_BASE");
// The number every host copy must agree on (fused_args.rs, native_engine.rs) —
// 973 also equals 877 lead-side b!() calls + 96 router-internal ones, the walk
// documented at the top of `fused_decode`'s body.
const _: () = assert!(n_bound_decode(48) == N_BOUND_DECODE_SERVED
    && (MERGE_TIERS == 0
        && !MERGE_GDN_CONV_L2
        && !MERGE_M4_LANDED
        && !MERGE_M5_LANDED
        && !STAGE3_F1_LANDED
        && !STAGE3_F2_LANDED
        && !STAGE3_F3F4_LANDED
        && !STAGE3_F5_LANDED
        && !STAGE3_F7_LANDED
        && !STAGE3_F8_LANDED)
        == (N_BOUND_DECODE_SERVED == N_BOUND_PRE_CUT),
    "served base count is DERIVED, and IS the frozen pre-cut 973 exactly while NO rung has \
     landed; the cut must be VISIBLE as a delta the moment one does.");

// The composed count: derived from the two leg authorities, and pinned the same
// way 973 is pinned above — a CHECK, never a value a lane may copy into an
// argument or a host mirror.
const _: () = assert!(n_rows_composed(48) == 1,
    "the milestone is one draft round + one m=1 row pass; width is S10's decision");
const _: () = assert!(
    n_bound_composed(48, super::fused_draft::DRAFT_LAYERS)
        == N_BOUND_DECODE_SERVED + n_bound_draft(super::fused_draft::DRAFT_LAYERS),
    "the composed target is the decode leg PLUS the draft leg, both derived");
const _: () = assert!(
    (MERGE_TIERS == 0
        && !MERGE_GDN_CONV_L2
        && !MERGE_M4_LANDED
        && !MERGE_M5_LANDED
        && !STAGE3_F1_LANDED
        && !STAGE3_F2_LANDED
        && !STAGE3_F3F4_LANDED
        && !STAGE3_F5_LANDED
        && !STAGE3_F7_LANDED
        && !STAGE3_F8_LANDED
        && !STAGE7C_DRAFT_LANDED
        && !STAGE7D_DRAFT_2BAR_LANDED)
        == (n_bound_composed(48, super::fused_draft::DRAFT_LAYERS) == 1055),
    "82 draft + 973 decode = 1055 is the PRE-RUNG composed generation and holds only while \
     no rung has landed; a leg re-count moves it HERE, nowhere else.");
const _: () = assert!(
    n_bound_draft(super::fused_draft::DRAFT_LAYERS) < n_bound_composed(48, super::fused_draft::DRAFT_LAYERS),
    "the decode leg must still have boundaries left to execute after the draft prefix");
const _: () = assert!(
    n_bound_draft(super::fused_draft::DRAFT_LAYERS) + LEAD_B_TOTAL + ROUTER_B_TOTAL
        == n_bound_composed(48, super::fused_draft::DRAFT_LAYERS),
    "the mechanical b!() walk (877 lead + 96 router) plus the draft leg's 82 IS the composed total");
// The barrier id `stage_sync` takes and `Ctx::sync_n_id` refuses to hand out.
// The ceiling is an OCCUPANCY rule, not a naming one: an SM owns 16 named
// barriers and the highest id in the kernel reserves id+1 of them per CTA, so
// id 15 left 1 CTA/SM and hung every grid above 188 CTAs. <= 3 keeps 4 CTAs/SM,
// which is what the 752-CTA oracles need at 128 threads.
const _: () = assert!(GRID_BARRIER_ID == 2, "`bar.sync 2` is the grid barrier's");
const _: () = assert!(GRID_BARRIER_ID <= 3, "barrier id must stay low enough for 4 CTAs/SM");
// The stage side of the same arithmetic, pinned to the 2 CTAs/SM that
// `fused_decode`'s 128-reg x 256-thread CTA gets: id 8 reserves 9 barriers,
// drops the kernel to 1 CTA/SM and hangs the whole-grid rendezvous.
// ONE LAW, ONE FORM: the residency bound is the INEQUALITY over the highest id
// the BINARY emits, which is `max(stage ceiling, the lead's GRID_BARRIER_ID)`,
// never an equality against the stage ceiling alone. At today's ids that is
// max(1, 2) = 2 -> 16/3 = 5 CTAs/SM >= 2; the older mirror here divided by
// (MAX_STAGE_BARRIER_ID+1) only and so priced 16/2 = 8 -- the wrong number in
// the permissive direction, and it stayed green even if the lead's id moved.
// An EXACT-equality form is a bug in the other direction: it is the accident of
// the old ceiling of 7 (16/8 = 2) and refuses to compile for any 1-CTA/SM shape.
const _: () = assert!(
    16 / (cmax_u32(MAX_STAGE_BARRIER_ID, GRID_BARRIER_ID) + 1)
        >= LEDGER_CTAS_PER_SM as u32
    && MAX_STAGE_BARRIER_ID != GRID_BARRIER_ID
    && MAX_STAGE_BARRIER_ID <= 1,
    "L4: max(stage, lead) + 1 barriers per CTA must still price CTAs/SM >= the residency the grid needs; the stage set stays {{0,1}}");

// ---- the executed `b!()` walk, derived and pinned (MECHANICAL WALK above) ---
// SITES IN BODY ORDER, as they stand on disk in `decode_round` (36 textual
// `b!();` sites; the per-layer split is what makes the executed count 18). A
// site that gets a `b!()` belongs to exactly one region const below; a stage
// that runs WITHOUT one (the +17 interval's two barrier-free tails, and the
// router, which bills its 2 internals through `k += ROUTER_INTERNAL`) belongs
// to none, and adding one there is a re-count of the frozen contract, not a
// edit -- it must go to the lead as a refusal, never into this table.
//   above the loop  embed                                        1  = EMBED
//   in the loop     ple_gather/key/value/gate/conv               5  = PLE, l==1
//                   hc_norm/hc_down/hc_up  (attn tap)            3  = HC_ATTN
//                   QSA arm  q/kv/prep/attn_part/attn_merge      5  = BRANCH
//                   GDN arm  multi/conv/hist/l2/step             5  = BRANCH
//                   out_proj/combine_mega                        2  = POST_ATTN
//                   hc_norm/hc_down/hc_up  (FFN tap)             3  = HC_FFN
//                   moe_gateup                                   1  = GATEUP
//                   moe_shdown + quant_shared + close            1  = ROUTER_CLOSE
//                     (the interval's ONE boundary: router, then its two
//                      barrier-free tails in S07's issue order -- shdown
//                      first, quant_shared last -- then this `b!()`; the
//                      router's own 2 land through `k += ROUTER_INTERNAL`)
//                   moe_gu/moe_down/combine_mega (FFN tap)       3  = MOE
//   tail            hc_norm/hc_down (HEAD_TAP) /silu_scale       3 \
//                   hc_up (HEAD_TAP) /collapse /sample           3  = TAIL via
//                   lm_reduce                                      1 /  TAIL_STAGES
const LEAD_B_EMBED: u32 = if STAGE7_F1_LANDED { 0 } else { 1 };
/// Layer 1's PLE block: the body's `if l == 1` guard, so this region IS
/// `PLE_STAGES` and not a second copy of it -- `n_bound_decode` gates the same
/// const, and the two can only move together.
const LEAD_B_PLE: u32 = PLE_STAGES;
const LEAD_B_HC_ATTN: u32 = if STAGE7_F6_LANDED {
    1
} else if STAGE3_F1_LANDED {
    2
} else {
    3
};
/// The QSA arm (`(l+1) % 4 == 0`): Stage-7 F4 fuses qsa_q+attn_part+out_proj (0 internal).
const LEAD_B_QSA_ARM: u32 = if STAGE7_F3F4_LANDED {
    0
} else if STAGE3_F3F4_LANDED {
    2
} else if MERGE_M23_LANDED {
    4
} else {
    5
};
const LEAD_B_GDN_ARM: u32 = if STAGE7_F3F4_LANDED {
    0
} else if STAGE3_F2_LANDED {
    2
} else if MERGE_GDN_CONV_L2 {
    3
} else if MERGE_M23_LANDED {
    4
} else {
    5
};
const LEAD_B_POST_ATTN: u32 = if MERGE_M6_LANDED { 1 } else { 2 };
const LEAD_B_HC_FFN: u32 = if STAGE7_F6_LANDED {
    1
} else if STAGE3_F1_LANDED {
    2
} else {
    3
};
const LEAD_B_GATEUP: u32 = if STAGE7_F5_LANDED { 0 } else { 1 };
const LEAD_B_ROUTER_CLOSE: u32 = if STAGE7_F5_LANDED || STAGE3_F5_LANDED { 0 } else { 1 };
const LEAD_B_MOE: u32 = if STAGE7_F5_LANDED {
    1
} else if MERGE_M6_LANDED {
    2
} else {
    3
};
const LEAD_B_TAIL: u32 = TAIL_STAGES;
const LEAD_B_QSA_LAYER: u32 = LEAD_B_HC_ATTN + LEAD_B_QSA_ARM + LEAD_B_POST_ATTN
    + LEAD_B_HC_FFN + LEAD_B_GATEUP + LEAD_B_ROUTER_CLOSE + LEAD_B_MOE;
const LEAD_B_GDN_LAYER: u32 = LEAD_B_HC_ATTN + LEAD_B_GDN_ARM + LEAD_B_POST_ATTN
    + LEAD_B_HC_FFN + LEAD_B_GATEUP + LEAD_B_ROUTER_CLOSE + LEAD_B_MOE;
const LEAD_B_PER_LAYER: u32 = LEAD_B_GDN_LAYER;
pub const PRE_ROUTER_BOUNDARIES: u32 = LEAD_B_HC_ATTN + LEAD_B_GDN_ARM
    + LEAD_B_POST_ATTN + LEAD_B_HC_FFN + LEAD_B_GATEUP;
const SERVED_LAYERS: u32 = 48;
pub const fn lead_b_walk(n_layers: u32) -> u32 {
    let emb = if STAGE7_F1_LANDED && n_layers > 0 { 0 } else { 1 };
    let ple = if n_layers >= 2 { LEAD_B_PLE } else { 0 };
    emb
        + LEAD_B_QSA_LAYER * n_qsa_layers(n_layers)
        + LEAD_B_GDN_LAYER * n_gdn_layers(n_layers)
        + ple
        + LEAD_B_TAIL
}
pub const fn router_b_walk(n_layers: u32) -> u32 { ROUTER_INTERNAL * n_layers }
pub const LEAD_B_TOTAL: u32 = lead_b_walk(SERVED_LAYERS);
pub const ROUTER_B_TOTAL: u32 = router_b_walk(SERVED_LAYERS);
pub const fn composed_b_walk(n_layers: u32, draft_layers: u32) -> u32 {
    n_bound_draft(draft_layers) + lead_b_walk(n_layers) + router_b_walk(n_layers)
}
pub const COMPOSED_B_WALK: u32 =
    composed_b_walk(SERVED_LAYERS, super::fused_draft::DRAFT_LAYERS);

const _: () = assert!(
    LEAD_B_QSA_LAYER + ROUTER_INTERNAL == BPL_QSA
        && LEAD_B_GDN_LAYER + ROUTER_INTERNAL == BPL_GDN
        && LEAD_B_PER_LAYER + ROUTER_INTERNAL == BPL_DECODE,
    "the per-layer b!() walk must reproduce BPL_QSA and BPL_GDN");
const _: () = assert!(
    lead_b_walk(0) + router_b_walk(0) == n_bound_decode(0)
    && lead_b_walk(1) + router_b_walk(1) == n_bound_decode(1)
    && lead_b_walk(SERVED_LAYERS) + router_b_walk(SERVED_LAYERS)
        == n_bound_decode(SERVED_LAYERS),
    "boundaries the body EXECUTES must equal the frozen n_bound at EVERY profile");
const _: () = assert!(
    COMPOSED_B_WALK == n_bound_composed(SERVED_LAYERS, super::fused_draft::DRAFT_LAYERS)
        && PRE_ROUTER_BOUNDARIES < LEAD_B_GDN_LAYER,
    "the ONE launch's executed stage walk IS its composed boundary target");
const _: () = assert!(LEAD_B_TOTAL + ROUTER_B_TOTAL == N_BOUND_DECODE_SERVED,
    "the served-profile walk IS the served decode count BY NAME");
const _: () = assert!(
    N_BOUND_DECODE_SERVED == 195
        && n_bound_composed(SERVED_LAYERS, super::fused_draft::DRAFT_LAYERS) == 197
        && n_bound_verify(SERVED_LAYERS) == 196
        && n_bound_spec_round(SERVED_LAYERS, super::fused_draft::DRAFT_LAYERS) == 198,
    "Stage-7D reconciled totals: 195 decode, 2 draft, 197 composed, 196 verify, 198 spec_round");

// ==== PF01: the PREFILL WALK ==================================================
const PRE_B_EMBED: u32 = 1;
const PRE_B_PLE: u32 = PLE_STAGES_PRE;
const PRE_B_HC_ATTN: u32 = 3;
const PRE_B_QSA_ARM: u32 = if MERGE_M23_LANDED { 4 } else { 5 };
const PRE_B_GDN_ARM: u32 = if MERGE_GDN_CONV_L2 {
    3
} else if MERGE_M23_LANDED {
    4
} else {
    5
};
const PRE_B_POST_ATTN: u32 = LEAD_B_POST_ATTN;
const PRE_B_HC_FFN: u32 = 3;
const PRE_B_GATEUP: u32 = 1;
const PRE_B_ROUTER_CLOSE: u32 = 1;
const PRE_B_MOE: u32 = if MERGE_M6_LANDED { 2 } else { 3 };
const PRE_B_QSA_LAYER: u32 = PRE_B_HC_ATTN + PRE_B_QSA_ARM + PRE_B_POST_ATTN
    + PRE_B_HC_FFN + PRE_B_GATEUP + PRE_B_ROUTER_CLOSE + PRE_B_MOE;
const PRE_B_GDN_LAYER: u32 = PRE_B_HC_ATTN + PRE_B_GDN_ARM + PRE_B_POST_ATTN
    + PRE_B_HC_FFN + PRE_B_GATEUP + PRE_B_ROUTER_CLOSE + PRE_B_MOE;
pub const PRE_B_CTX_KV: u32 = 0;
pub const PRE_B_PER_LAYER: u32 = PRE_B_GDN_LAYER;
pub const fn pre_b_walk(n_layers: u32) -> u32 {
    let ple = if n_layers >= 2 { PRE_B_PLE } else { 0 };
    let post_moe_tail = if n_layers >= 1 { PRE_B_POST_MOE_TAIL } else { 0 };
    PRE_B_EMBED
        + PRE_B_QSA_LAYER * n_qsa_layers(n_layers)
        + PRE_B_GDN_LAYER * n_gdn_layers(n_layers)
        + ple
        + post_moe_tail
        + PRE_B_CTX_KV
}
pub const fn pre_router_b_walk(n_layers: u32) -> u32 { ROUTER_INTERNAL_PRE * n_layers }
pub const PRE_B_TOTAL: u32 = pre_b_walk(SERVED_LAYERS);
pub const PRE_ROUTER_B_TOTAL: u32 = pre_router_b_walk(SERVED_LAYERS);

const _: () = assert!(
    PRE_B_QSA_LAYER + ROUTER_INTERNAL_PRE == BPL_QSA_PRE
        && PRE_B_GDN_LAYER + ROUTER_INTERNAL_PRE == BPL_GDN_PRE
        && PRE_B_PER_LAYER + ROUTER_INTERNAL_PRE == BPL_PRE_STRIDE,
    "the prefill per-layer walk must reproduce BPL_QSA_PRE and BPL_GDN_PRE");
const _: () = assert!(
    pre_b_walk(0) + pre_router_b_walk(0) == n_bound_prefill(0)
    && pre_b_walk(1) + pre_router_b_walk(1) == n_bound_prefill(1)
    && pre_b_walk(SERVED_LAYERS) + pre_router_b_walk(SERVED_LAYERS)
        == n_bound_prefill(SERVED_LAYERS),
    "boundaries prefill_round EXECUTES must equal n_bound_prefill at EVERY profile");
const _: () = assert!(PRE_B_TOTAL + PRE_ROUTER_B_TOTAL == N_BOUND_PREFILL_SERVED,
    "the served prefill walk IS its served count BY NAME (785)");
const _: () = assert!(
    PRE_B_TOTAL + LEAD_B_TAIL
        == LEAD_B_TOTAL + STAGE3_DECODE_NON_TAIL_SAVED + PRE_B_POST_MOE_TAIL + PRE_B_CTX_KV,
    "prefill walk equals decode walk minus TAIL_STAGES plus Stage-3 decode-only fusions, Layer-47 P_COMBINE, and PRE_B_CTX_KV");
const _: () = assert!(
    pre_b_walk(2 * SERVED_LAYERS) - pre_b_walk(SERVED_LAYERS)
        == PRE_B_QSA_LAYER * n_qsa_layers(SERVED_LAYERS)
            + PRE_B_GDN_LAYER * n_gdn_layers(SERVED_LAYERS),
    "PRE_B_CTX_KV and PRE_B_POST_MOE_TAIL are billed ONCE PER LAUNCH, not once per layer");

// ---- the drafter id map must fit the ONE blob (see DRAFTER ID MAP above) ----
const _: () = assert!(D_DQ_FIRST == 64 && D_DQ_LAST == 87, "24 dq ports, ids 64..87");
const _: () = assert!(D_LOCAL_FIRST == 88 && D_LOCAL_LAST == 89,
    "embed_batch / vec_add hold ids 88 and 89");
const _: () = assert!(D_HEAD_TAIL_FIRST == 90 && D_HEAD_TAIL_LAST == 91,
    "ids 90/91 are reserved for the unported head tail (slice 30)");
// D_MAX = 96 still covers the last id in use, the output slab at 95, and the
// blob is still exactly 6144 u64 = 48 KB (mirrors host `spec_proposal`).
const _: () = assert!(D_DRAFT_OUT == 95 && D_DRAFT_OUT < D_MAX && D_MAX == 96,
    "D_MAX = 96 must cover id 95, the draft output slab");
const _: () = assert!(D_MAX as usize * ARG_STRIDE == BLOB_WORDS
    && BLOB_WORDS == 6144 && (D_DRAFT_OUT as usize + 1) * ARG_STRIDE == 6144,
    "the blob ends exactly at id 95's window: 96*64 = 6144 u64 = 48 KB");

/// Barrier-cost benchmark: the same resident grid, the SAME nine-slot argument
/// ABI and the same counter arithmetic as `fused_decode`, with no stage bodies.
/// Sharing the layout is the point: the two entries take, in declaration order,
///     slot 0 dt | 1 wt | 2 args | 3 aux | 4 n_layers | 5 n_bound
///     6 done | 7 grp | 8 epoch
/// so `n_bound` sits in slot 5 of BOTH and means the same thing, one argument
/// array drives either, the self-test cannot drift from the program's
/// arithmetic, and `n_bound = 0` in that slot falls back to
/// `n_bound_decode(n_layers)` (slot 4) instead of a second baked number. The
/// PTX self-test cannot run the real program (it has no model), so this is
/// what proves the launch shape stays resident and reports the per-boundary
/// cost (`main.rs` launches it at (376,1,1)x(32,8,1) — it must hand over all
/// NINE slots in this order; the oracle's old 4-slot `(n_bound, done, grp,
/// epoch)` packing puts `n_bound` in slot 0 (`_dt`) and leaves five parameters
/// unread, which is why that gate could never observe a resident barrier).
#[kernel]
#[launch_bounds(256, 2)]
pub unsafe fn fused_compose(
    dt: u64, wt: u64, args: u64, aux: u64,
    n_layers: u32, n_bound: u32,
    done: *mut u64, grp: *mut u64, epoch: *mut u64,
) {
    let cx = Ctx {
        bx: 0,
        tid: 0,
        dt,
        wt,
        args,
        aux,
    };
    if cx.aux != 0 && !cx.is_barrier_walk() {
        // Stage-7: 1-per-CTA GDDR7 L2-resident stop latch (`[done + 32]`, sector `[32..64)`),
        // broadcast via existing static `SH` (`+0 B` static SMEM, `0` entry PCIe traffic on `cx.aux`).
        let sh_stop = SH.as_mut_ptr() as *mut u32;
        if fresh_tid() == 0 {
            let mut d_stop = done as u64;
            ptx_asm!("", inout("+l") d_stop, clobber("memory"));
            let stop_flag: u64;
            ptx_asm!(
                "ld.relaxed.gpu.global.u64 %0, [%1 + 32];",
                out("=l") stop_flag,
                in("l") d_stop,
            );
            *sh_stop = (stop_flag != 0) as u32;
        }
        ptx_asm!("bar.sync 0;", clobber("memory"));
        let stop_u = *sh_stop;
        ptx_asm!("bar.sync 0;", clobber("memory"));
        if stop_u != 0 {
            return;
        }
    }
    let dl = super::fused_draft::DRAFT_LAYERS;
    // Pass raw kernel params `(n_layers, n_bound)` to both legs so `ptxas` rematerializes them
    // from `c[0x0]` (`0` live `nb`/`done`/`epoch` GPRs across `draft_round` -> `decode_round`).
    let _ = super::fused_draft::draft_round_composed::<false>(
        &cx, dl, n_layers, n_bound as u64, done, grp, epoch, 0, 0, COMPOSED_BANK);
    if cx.aux != 0 && !cx.is_barrier_walk() && fresh_bx() == 0 && fresh_tid() == 0 {
        // Stash entry epoch in GDDR7 Bank-0 `done` padding (`done[5]`, `+40 B`, sector `[32..64)`)
        // so `eph` is NOT held live across all 48 layers of `decode_round` (`0 B` spill) and
        // entry performs zero PCIe writes on `cx.aux` (tail `publish_odo` only).
        let mut d_s = done as u64;
        let mut ep_s = epoch;
        ptx_asm!("", inout("+l") d_s, inout("+l") ep_s, clobber("memory"));
        let eph = super::ld_relaxed_gpu_u64(ep_s);
        ptx_asm!(
            "st.global.u64 [%0 + 40], %1;",
            in("l") d_s,
            in("l") eph,
            clobber("memory"),
        );
    }
    ptx_asm!("", clobber("memory"));
    decode_round_impl::<false, true>(&cx, n_layers, n_bound as u64, done, grp, epoch);
    if cx.aux != 0 && !cx.is_barrier_walk() && fresh_bx() == 0 && fresh_tid() == 0 {
        let d_t_u: u64;
        let nl_t: u32;
        let nb_t: u32;
        ptx_asm!("mov.u64 %0, %1;", out("=l") d_t_u, in("l") done as u64, clobber("memory"));
        ptx_asm!("mov.u32 %0, %1;", out("=r") nl_t, in("r") n_layers, clobber("memory"));
        ptx_asm!("mov.u32 %0, %1;", out("=r") nb_t, in("r") n_bound, clobber("memory"));
        let d_t = d_t_u as *mut u64;
        let nb_pub = if nb_t == 0 { n_bound_composed(nl_t, dl) } else { nb_t };
        let eph_tail: u64;
        ptx_asm!(
            "ld.global.u64 %0, [%1 + 40];",
            out("=l") eph_tail,
            in("l") d_t_u,
            clobber("memory"),
        );
        cx.publish_odo(d_t, eph_tail, nb_pub, COMPOSED_BANK);
    }
}

#[kernel]
#[launch_bounds(256, 2)]
pub unsafe fn fused_prefill(
    dt: u64, wt: u64, args: u64, aux: u64,
    n_layers: u32, n_bound: u32,
    done: *mut u64, grp: *mut u64, epoch: *mut u64,
) {
    let cx = Ctx {
        bx: 0,
        tid: 0,
        dt,
        wt,
        args,
        aux,
    };
    let nb = if n_bound == 0 { n_bound_prefill(n_layers) } else { n_bound };
    prefill_round_impl::<true>(&cx, n_layers, nb as u64, done, grp, epoch, 0, 0, PREFILL_BANK);
}

#[kernel]
#[launch_bounds(256, 2)]
pub unsafe fn fused_mixed(
    dt: u64, wt: u64, args: u64, aux: u64,
    n_layers: u32, n_bound: u32,
    done: *mut u64, grp: *mut u64, epoch: *mut u64,
) {
    let cx = Ctx {
        bx: 0,
        tid: 0,
        dt,
        wt,
        args,
        aux,
    };
    let dl = super::fused_draft::DRAFT_LAYERS;
    // Pass raw kernel params `(n_layers, n_bound)` to ALL three legs (`draft_round_composed`,
    // `decode_round`, `prefill_round`) so `ptxas` rematerializes them from `c[0x0]` (`0` GPRs)
    // and resolves `nb == 0 -> n_bound_mixed` strictly inside `MIXED_BANK` leader barrier paths.
    let _ = super::fused_draft::draft_round_composed::<false>(
        &cx, dl, n_layers, n_bound as u64, done, grp, epoch, 0, 0, MIXED_BANK);
    ptx_asm!("", clobber("memory"));
    let _ = decode_round_impl::<true, true>(&cx, n_layers, n_bound as u64, done, grp, epoch);
    ptx_asm!("", clobber("memory"));
    prefill_round(&cx, n_layers, n_bound as u64, done, grp, epoch, 0, 0, MIXED_BANK);
}

#[kernel]
#[launch_bounds(256, 2)]
pub unsafe fn fused_verify(
    dt: u64, wt: u64, args: u64, aux: u64,
    n_layers: u32, n_bound: u32,
    done: *mut u64, grp: *mut u64, epoch: *mut u64,
) {
    let cx = Ctx {
        bx: 0,
        tid: 0,
        dt,
        wt,
        args,
        aux,
    };
    if (aux & VERIFY_AUX_FLUSH_GDN_ONLY) != 0 {
        if !cx.is_barrier_walk() {
            super::fused_st_gdn_step::run_flush_pending(&cx);
        }
        return;
    }
    let raw_rows = (aux & 0xF) as u32;
    let live_rows = if cx.is_barrier_walk() && raw_rows == 0 {
        VERIFY_W
    } else {
        raw_rows
    };
    if !cx.is_barrier_walk() && (live_rows == 0 || live_rows > VERIFY_W) {
        ptx_asm!("trap;");
    }
    // `aux` carries bit-packed `(live_rows & 0xF) | (force_miss << 4)` (1..=24),
    // NOT an `OdoCarrier` pointer, so `fused_verify` must NOT call `publish_odo`
    // (host reads `VERIFY_BANK` odometer directly from `verify_ctr`). Pass raw
    // kernel param `n_bound` so `verify_round` resolves `nb == 0` locally inside
    // CTA-leader barrier waits (`0` live `nb`/`base_ord` GPRs across verify).
    stimer_mark(dt, wt, args, 255);
    verify_round(
        &cx,
        n_layers,
        n_bound as u64,
        done,
        grp,
        epoch,
        0,
        0,
        VERIFY_BANK,
    );
}

/// Stage-7D single-launch speculative round megakernel (`SPEC_ROUND_BANK = 7`, `198` 1-hop bars):
/// chains `draft_round_composed` (`2` bars, `k = 1..=2`) directly into `verify_round` (`196` bars,
/// `k = 3..=198`) in ONE persistent grid launch with ZERO inter-launch CUDA overhead and ZERO
/// `publish_odo` (`aux` carries bit-packed `(live_rows & 0xF) | (force_miss << 4)`, identical to
/// `fused_verify`).
#[kernel]
#[launch_bounds(256, 2)]
pub unsafe fn fused_spec_round(
    dt: u64,
    wt: u64,
    args: u64,
    aux: u64,
    n_layers: u32,
    n_bound: u32,
    done: *mut u64,
    grp: *mut u64,
    epoch: *mut u64,
) {
    let cx = Ctx {
        bx: 0,
        tid: 0,
        dt,
        wt,
        args,
        aux,
    };
    let raw_rows = (aux & 0xF) as u32;
    let live_rows = if cx.is_barrier_walk() && raw_rows == 0 {
        VERIFY_W
    } else {
        raw_rows
    };
    if !cx.is_barrier_walk() && (live_rows == 0 || live_rows > VERIFY_W) {
        ptx_asm!("trap;");
    }
    let dl = super::fused_draft::DRAFT_LAYERS;
    stimer_mark(dt, wt, args, 255);
    // Pass raw kernel params `(n_layers, n_bound)` to `draft_round_composed` so `ptxas`
    // rematerializes them from `c[0x0]` (`0` live `nb`/`done`/`epoch` GPRs across draft -> verify).
    let _ = super::fused_draft::draft_round_composed::<true>(
        &cx,
        dl,
        n_layers,
        n_bound as u64,
        done,
        grp,
        epoch,
        0,
        0,
        SPEC_ROUND_BANK,
    );
    ptx_asm!("", clobber("memory"));
    stimer_mark(dt, wt, args, 0);
    verify_round(
        &cx,
        n_layers,
        n_bound as u64,
        done,
        grp,
        epoch,
        0,
        SPEC_ROUND_PREFIX,
        SPEC_ROUND_BANK,
    );
}

/// Multi-Agent Batched Decode megakernel (`M = 1..=16`, `BATCH_BANK = 6`, `358` boundaries under Stage-7E + Wave 3C;
/// `MULTISESS_BATCH_ABI_CONTRACT.md` §2.1).
///
/// `aux` carries bit-packed `(m_rows & 0x1F) | ((m_dec & 0x1F) << 5)`, NOT an `OdoCarrier`
/// pointer, so this entry NEVER calls `publish_odo` (host reads `BATCH_BANK` directly from
/// `batch_ctr`).
#[kernel]
#[launch_bounds(256, 2)]
pub unsafe fn fused_batch_decode(
    dt: u64,
    wt: u64,
    args: u64,
    aux: u64,
    n_layers: u32,
    n_bound: u32,
    done: *mut u64,
    grp: *mut u64,
    epoch: *mut u64,
) {
    let cx = Ctx {
        bx: 0,
        tid: 0,
        dt,
        wt,
        args,
        aux,
    };
    let raw_rows = (aux & 0x1F) as u32;
    let live_rows = if cx.is_barrier_walk() && raw_rows == 0 {
        BATCH_MAX_ROWS
    } else {
        raw_rows
    };
    let raw_dec = ((aux >> 5) & 0x1F) as u32;
    let dec_rows = if raw_dec == 0 { live_rows } else { raw_dec };
    if !cx.is_barrier_walk()
        && (live_rows == 0 || live_rows > BATCH_MAX_ROWS || dec_rows == 0 || dec_rows > live_rows)
    {
        ptx_asm!("trap;");
    }
    // Pass raw kernel param `n_bound` so `batch_decode_round` resolves `nb == 0` locally
    // inside CTA-leader barrier waits (`0` live `nb` GPRs -> eliminates `[R1+0x48]` 88 B spill).
    batch_decode_round(
        &cx,
        n_layers,
        n_bound as u64,
        done,
        grp,
        epoch,
        0,
        0,
        BATCH_BANK,
    );
}

// ==== G0_PREFETCH_DEPTH — the device-side proof, pinned as a build error ====
// S07 part (2), re-cut against the 0178da8 generation. Part (1) — the +17 issue
// reorder (`moe_shdown` first, `quant_shared` last, see the S07 ISSUE ORDER
// block inside `decode_round`) — IS IN THIS TREE: the 2026-11-14 S07 patch now
// fails `git apply --check` precisely because its hunk content already landed.
// What this row still owes is the row's other half: "wire prefetch or prove it
// cannot help". W03 owns the HOST-side G0 call sites (the `AKS_PDL_PREFETCH` /
// `AKS_PDL_CTAS` parse, the `prefetch_weight` sites, the `plan_version` fold);
// this block is the DEVICE-side answer those call sites have to agree with,
// written as arithmetic over this file's own shape chain so the refusal cannot
// rot: move the residency (S04), re-partition the arena (S05) or cut the lead
// frame (S02) far enough and one assert below stops the build and says "S07,
// re-price this route".
//
// The four routes, and what closes each:
//   R1 PDL (`griddepcontrol.wait`/`launch_dependents`) rides a launch EDGE. The
//      served step is ONE launch with ZERO edges — `fused_compose` runs 82
//      draft boundaries then 973 decode boundaries in ONE epoch turn, with
//      `n_bound_composed(48, DRAFT_LAYERS) == 1055` pinned by a build error
//      under `decode_round`. With no edge both ops are no-ops, so the flag's
//      only live effect is to re-point the graph arm's PERSISTENT gemv twins at
//      bytes these NON-PERSISTENT stage ports read: it moves the
//      operand-to-warp association that part (1) exists to hold still.
//      REFUSED for the SERVED arm, and loudly: `AKS_FUSED=1` bails at load when
//      a weight stream exists (crates/engine/src/native_engine.rs:14481). On the
//      GRAPH arm the same flag is neither wired nor refused — it is inert and
//      announced. `WeightStream::prefetch_weight`, the sole launcher of
//      `ws_prefetch_pdl` (native_engine.rs:2108, launch at :2129), has ZERO call
//      sites in the tree, yet :4446 prints `prefetch=true` on the `[G0]` banner
//      and graph_cache.rs:264-277 folds the flag into `plan_version`. An env
//      echo is not proof (L6) and a silently inert flag is not a refusal (F5),
//      so the sentence this hunk replaces — "REFUSED, not merely unwired (and
//      the host refuses it at load)" — was true of one arm and false of the
//      other. The host half is NEEDS-LEAD, outside this file's owns; the
//      device-side answer is untouched by it (depth 0), but D1 below is what
//      closes the route that the echo invites.
//   R2 a separate prefetch grid is not co-resident (A1/A2 below): it either
//      queues behind the fused launch — zero overlap, pure added latency — or
//      steals a slot and drops those SMs to 1 CTA/SM, halving fused in-flight
//      capacity. The flag's own arms measured 21-24 % regression `[C]`
//      REJECTED.md:2160, on the graph generation — an outcome, not a bar (D16),
//      and not a prediction about this program. A perfect prefetch grid demands
//      49.3 MB in flight against the 134.2 MB of L2 the I08 probe reports; D1
//      below prices the two routes together. No arm issues that launch today
//      (R1), so 49.3 MB is a ceiling on a route, never a counted byte.
//   R3 in-kernel `prefetch.global.L2` one layer ahead: the greatest depth that
//      even FITS L2 is ONE layer (C1); that layer eats 68 % of L2 from the live
//      stream (C2); the compulsory reuse distance of every weight byte is a
//      whole pass, i.e. 32 L2-fulls, so the prefetched line is gone long before
//      its use (C3); and its 8 in-flight addresses do not fit the register
//      reserve the current frame leaves (C4 — that is the open V2 spill
//      blocker, S02's row). Cost certain, win impossible.
//   R4 real depth lives in the ports' `cp_async16` ring depth and `copy16`
//      coverage (S06's files). `fused.rs` issues no weight byte at all — it is
//      a scheduler — which is exactly why part (1) had ONE swap available.
//
// Nothing here is a byte authority: weight bytes stay with the `.aksie`
// manifest and the I07 basis, and no kernel reads a single const below. Each
// model input states its provenance at its own line. Precedent for a cost model
// pinned by build error instead of measured: the LM_HEAD_CROSS_ENTRY_SHARE
// block above `fused_decode`, which is likewise not on a path.

/// R2 input — the flag's own mechanism: 1 CTA per SM, 256 lanes, `__ldg` 8
/// deep, one 128 B line per lane per step (host `weight_stream.rs`).
pub const G0_PF_GRID_CTAS: usize = FUSED_SMS;
pub const G0_PF_DEPTH: usize = 8;
pub const G0_PF_LINE_BYTES: usize = 128;
/// Bytes a perfect G0 prefetch grid demands in flight: 188 x 256 x 8 x 128 =
/// 49,283,072 B = 49.3 MB = 36.7 % of the L2 the I08 probe measured.
pub const G0_PF_INFLIGHT_BYTES: usize =
    G0_PF_GRID_CTAS * FUSED_THREADS * G0_PF_DEPTH * G0_PF_LINE_BYTES;

/// R3 inputs. L2 on sm_120a: 128 MiB = 134,217,728 B (the probe's 134.2 MB).
pub const G0_L2_BYTES: usize = 128 * 1024 * 1024;
/// W for one trunk pass: 4.395434 GB/pass (frozen brief number, manifest-backed)
/// split over the 48 trunk layers THIS program walks = 91,571,541 B per layer.
pub const G0_PASS_W_BYTES: usize = 4395434000;
pub const G0_LAYER_BYTES: usize = G0_PASS_W_BYTES / 48;
/// Greatest one-layer-ahead depth that fits L2 at all: 134217728 / 91571541 = 1.
/// The integer division IS the answer, not a rounding: two layers are 183 MB.
pub const G0_PF_DEPTH_LAYERS_FITS: usize = G0_L2_BYTES / G0_LAYER_BYTES;
/// L2-fulls swept between a depth-1 prefetch and its use: every weight byte is
/// read exactly once per pass, so the reuse distance is a whole pass =
/// 4395434000 / 134217728 = 32 L2 capacities.
pub const G0_PF_SWEEPS_PER_USE: usize = G0_PASS_W_BYTES / G0_L2_BYTES;

/// THE DEVICE-SIDE ANSWER W03's call sites must mirror: prefetch depth the
/// fused program can actually USE, in layers. Zero — whatever fits is evicted
/// before it is read, and its addresses do not fit the frame.
pub const FUSED_G0_PREFETCH_LAYERS: usize = 0;

// A1 — the fused grid IS every CTA slot the device has; without this the R2
// co-residency argument below stops pricing anything.
const _: () = assert!(FUSED_CTAS == FUSED_SMS * FUSED_CTAS_PER_SM,
    "S07 R2: the fused grid must be exactly SMS x CTAS_PER_SM or the prefetch \
     co-residency arithmetic no longer applies");
// A2 — fused grid + prefetch grid needs more slots than exist.
const _: () = assert!(FUSED_CTAS + G0_PF_GRID_CTAS > FUSED_SMS * FUSED_CTAS_PER_SM,
    "S07 R2: an SMS-CTA prefetch grid is not co-resident with the fused grid; \
     if this fires S04 moved the shape and route 2 must be re-priced");
// C1 — at most one layer of depth fits L2.
const _: () = assert!(G0_PF_DEPTH_LAYERS_FITS < 2,
    "S07 R3: depth beyond one layer became possible (L2 grew or the per-layer \
     plane shrank) — route 3 is OPEN again, re-price it before keeping this cut");
// C2 — that one layer dominates L2: 68 % of it, stolen from the live stream.
const _: () = assert!(G0_LAYER_BYTES * 100 / G0_L2_BYTES >= 60,
    "S07 R3: the per-layer plane no longer dominates L2, so a depth-1 prefetch \
     could survive to its use — re-price route 3");
// C3 — the pass sweeps L2 more than twice between the prefetch and its use.
const _: () = assert!(G0_PF_SWEEPS_PER_USE >= 2,
    "S07 R3: the compulsory reuse distance no longer exceeds L2 twice over — \
     route 3 may now pay; re-price it");
// C4 — addresses: 8 lines in flight need 8 registers against
// LEDGER_RESERVE = FUSED_REG_CAP - LEDGER_ENTRY_PEAK = 128 - 122 = 6.
const _: () = assert!(G0_PF_DEPTH > LEDGER_RESERVE,
    "S07 R3: the lead frame now leaves room for 8 in-flight prefetch addresses \
     — the V2 spill blocker moved; re-price route 3 against S02's new peak");
// C5 — the stated answer stays consistent with the arithmetic summarised.
const _: () = assert!(FUSED_G0_PREFETCH_LAYERS == 0
    && G0_PF_INFLIGHT_BYTES > 0
    && G0_PF_DEPTH_LAYERS_FITS <= 1,
    "S07: usable prefetch depth is zero while the compulsory reuse distance \
     exceeds L2 and whatever fits cannot survive to its use");
// D1 — R2 and R3 cannot be paid for TOGETHER. Every assert above prices one route
// alone, which left open the single proposal R1's stale sentence invites: keep
// the fused refusal and reuse the graph arm's 8-deep `__ldg` front-end, i.e.
// fund the flag's own in-flight demand and a depth-1 layer out of the same
// cache. Their sum exceeds L2: 49,283,072 + 91,571,541 = 140,854,613 B >
// 134,217,728 B, oversubscribed by 6,636,885 B. Deliberately basis-robust — on
// the 5.335823 GB/pass basis the sum is 160,446,051 B — so whichever byte basis
// M01/I07/F05 settle on, the route stays closed without this row re-deriving it.
const _: () = assert!(G0_PF_INFLIGHT_BYTES + G0_LAYER_BYTES > G0_L2_BYTES,
    "S07 D1: the prefetch grid's own in-flight demand plus one layer no longer \
     exceeds L2 — the combined R2+R3 route is open again; re-price it before any \
     arm wires ws_prefetch_pdl into a fused step");

/// Host-mapped Mode A ring control block (`CU_MEMHOSTALLOC_DEVICEMAP`).
/// Layout matches `crates/engine/src/fused_args.rs::DeviceRingCtl` exactly.
pub const RING_CAP: usize = 16;
pub const RING_CTL_WORDS: usize = 48;
/// Word index inside `DeviceRingCtl` carrying the device-mapped `OdoCarrier` (`aux`)
/// pointer so `fused_step_advance` mirrors `aux[ODO_STOP_LATCH]` strictly between
/// serialized graph launches (`ctl[31]` holds `eos_pair`).
pub const RING_CTL_AUX_PTR: usize = 32;
/// Word index inside `DeviceRingCtl` carrying Bank-0 GDDR7 `done_ptr` so
/// `fused_step_advance` latches `[done_ptr + DONE_STOP_LATCH_OFF]` (`+32 B`) strictly
/// between serialized graph launches.
pub const RING_CTL_DONE_PTR: usize = 33;
const _: () = assert!(
    ODO_STOP_LATCH == 7
        && ODO_STOP_LATCH * 8 == 56
        && ODO_STOP_LATCH < ODO_SHADOW_WORDS
        && DONE_STOP_LATCH_OFF == 32
        && DONE_EPH_STASH_OFF == 40
        && RING_CTL_AUX_PTR == 32
        && RING_CTL_DONE_PTR == 33
        && RING_CTL_DONE_PTR < RING_CTL_WORDS,
    "Stage-4/7 ODO_STOP_LATCH / DONE_STOP_LATCH_OFF / RING_CTL_DONE_PTR shared ABI pin"
);

#[inline(always)]
pub(crate) unsafe fn fused_step_advance_body(
    dt: u64,
    args: u64,
    ctl_ptr: u64,
) {
    if thread::blockIdx_x() != 0 || thread::threadIdx_x() != 0 || thread::threadIdx_y() != 0 {
        return;
    }
    if ctl_ptr == 0 || dt == 0 || args == 0 {
        // Route A legal PTX 9.1 unlock on `.target sm_120a` (`minimum_ptx = 91`):
        // preserves `cuda-oxide-codegen` `-mattr=+ptx91` stamping (required for
        // `LDG.256` across the 10 surviving megakernels) with zero extra PTX entries
        // and zero overhead on valid non-null launches.
        if (ctl_ptr | dt | args) == 0 {
            let p91 = cuda_device::convert::cvt_rn_satfinite_e4m3x2_bf16x2(dt as u32);
            ptx_asm!("", in("h") p91);
        }
        return;
    }
    let ctl = ctl_ptr as *mut u64;
    let stop: u64;
    ptx_asm!(
        "ld.acquire.sys.global.u64 %0, [%1];",
        out("=l") stop,
        in("l") ctl.add(25) as u64,
        clobber("memory"),
    );
    if stop != 0 {
        let done_ptr: u64;
        ptx_asm!(
            "ld.global.u64 %0, [%1];",
            out("=l") done_ptr,
            in("l") ctl.add(RING_CTL_DONE_PTR) as u64,
        );
        if done_ptr != 0 {
            ptx_asm!(
                "st.release.gpu.global.u64 [%0 + 32], %1;",
                in("l") done_ptr,
                in("l") 1u64,
                clobber("memory"),
            );
        }
        let aux_ptr: u64;
        ptx_asm!(
            "ld.global.u64 %0, [%1];",
            out("=l") aux_ptr,
            in("l") ctl.add(RING_CTL_AUX_PTR) as u64,
        );
        if aux_ptr != 0 {
            ptx_asm!(
                "st.release.gpu.global.u64 [%0 + 56], %1;",
                in("l") aux_ptr,
                in("l") 1u64,
                clobber("memory"),
            );
        }
        return;
    }

    let dt_p = dt as *const u64;
    let d_tokpos_addr: u64;
    let d_token_addr: u64;
    let d_ple_ctx_addr: u64;
    ptx_asm!("ld.global.u64 %0, [%1];", out("=l") d_tokpos_addr, in("l") dt_p.add(0) as u64);
    ptx_asm!("ld.global.u64 %0, [%1];", out("=l") d_token_addr, in("l") dt_p.add(45) as u64);
    ptx_asm!("ld.global.u64 %0, [%1];", out("=l") d_ple_ctx_addr, in("l") dt_p.add(77) as u64);

    let tok: u32;
    ptx_asm!("ld.global.u32 %0, [%1];", out("=r") tok, in("l") d_token_addr);

    let tp = d_tokpos_addr as *mut i32;
    let pos_i: i32;
    let npos_i: i32;
    ptx_asm!("ld.global.u32 %0, [%1];", out("=r") pos_i, in("l") tp.add(1) as u64);
    ptx_asm!("ld.global.u32 %0, [%1];", out("=r") npos_i, in("l") tp.add(2) as u64);

    let next_pos = pos_i + 1;
    let next_npos = npos_i + 1;
    ptx_asm!("st.global.u32 [%0], %1;", in("l") tp as u64, in("r") tok as i32);
    ptx_asm!("st.global.u32 [%0], %1;", in("l") tp.add(1) as u64, in("r") next_pos);
    ptx_asm!("st.global.u32 [%0], %1;", in("l") tp.add(2) as u64, in("r") next_npos);

    if d_ple_ctx_addr != 0 {
        let pc = d_ple_ctx_addr as *mut i32;
        let old0: i32;
        let old1: i32;
        ptx_asm!("ld.global.u32 %0, [%1];", out("=r") old0, in("l") pc as u64);
        ptx_asm!("ld.global.u32 %0, [%1];", out("=r") old1, in("l") pc.add(1) as u64);
        ptx_asm!("st.global.u32 [%0], %1;", in("l") pc as u64, in("r") tok as i32);
        ptx_asm!("st.global.u32 [%0], %1;", in("l") pc.add(1) as u64, in("r") old0);
        ptx_asm!("st.global.u32 [%0], %1;", in("l") pc.add(2) as u64, in("r") old1);
    }

    let args_p = args as *mut u64;
    let cur_step: u64;
    ptx_asm!("ld.global.u64 %0, [%1];", out("=l") cur_step, in("l") args_p.add(1287) as u64);
    let next_step_blob = cur_step + 1;
    ptx_asm!("st.global.u64 [%0], %1;", in("l") args_p.add(1287) as u64, in("l") next_step_blob);
    ptx_asm!("st.global.u64 [%0], %1;", in("l") args_p.add(1288) as u64, in("l") tok as u64);

    let d_did_addr: u64;
    let d_bid_addr: u64;
    let d_meta_addr: u64;
    let win_cap: u64;
    ptx_asm!("ld.global.u64 %0, [%1];", out("=l") d_did_addr, in("l") ctl.add(27) as u64);
    ptx_asm!("ld.global.u64 %0, [%1];", out("=l") d_bid_addr, in("l") ctl.add(28) as u64);
    ptx_asm!("ld.global.u64 %0, [%1];", out("=l") d_meta_addr, in("l") ctl.add(29) as u64);
    ptx_asm!("ld.global.u64 %0, [%1];", out("=l") win_cap, in("l") ctl.add(30) as u64);
    if d_did_addr != 0 {
        ptx_asm!("st.global.u32 [%0], %1;", in("l") d_did_addr, in("r") tok);
    }
    if d_bid_addr != 0 {
        ptx_asm!("st.global.u32 [%0], %1;", in("l") d_bid_addr, in("r") tok as i32);
    }
    if d_meta_addr != 0 && win_cap > 0 {
        let mp = d_meta_addr as *mut i64;
        let blk_pos: i64;
        ptx_asm!("ld.global.u64 %0, [%1];", out("=l") blk_pos, in("l") mp.add(2) as u64);
        let new_ctx_len = if blk_pos + 1 > 0 { (blk_pos + 1) as u64 } else { 0u64 };
        let new_n_ctx = if new_ctx_len < win_cap { new_ctx_len } else { win_cap };
        let new_ctx_pos_base = new_ctx_len - new_n_ctx;
        let new_ring_tail = new_ctx_pos_base % win_cap;
        ptx_asm!("st.global.u64 [%0], %1;", in("l") mp.add(0) as u64, in("l") new_n_ctx as i64);
        ptx_asm!("st.global.u64 [%0], %1;", in("l") mp.add(1) as u64, in("l") new_ctx_pos_base as i64);
        ptx_asm!("st.global.u64 [%0], %1;", in("l") mp.add(2) as u64, in("l") new_ctx_len as i64);
        ptx_asm!("st.global.u64 [%0], %1;", in("l") mp.add(3) as u64, in("l") new_ring_tail as i64);
    }

    let cslot: u64;
    let eos_pair: u64;
    ptx_asm!("ld.global.u64 %0, [%1];", out("=l") cslot, in("l") ctl.add(26) as u64);
    ptx_asm!("ld.global.u64 %0, [%1];", out("=l") eos_pair, in("l") ctl.add(31) as u64);
    let eos0 = (eos_pair & 0xffff_ffff) as u32;
    let eos1 = (eos_pair >> 32) as u32;
    if tok == eos0 || tok == eos1 || (next_pos as u64) >= cslot {
        ptx_asm!("st.global.u64 [%0], %1;", in("l") ctl.add(25) as u64, in("l") 1u64);
        let done_ptr: u64;
        ptx_asm!(
            "ld.global.u64 %0, [%1];",
            out("=l") done_ptr,
            in("l") ctl.add(RING_CTL_DONE_PTR) as u64,
        );
        if done_ptr != 0 {
            ptx_asm!(
                "st.release.gpu.global.u64 [%0 + 32], %1;",
                in("l") done_ptr,
                in("l") 1u64,
                clobber("memory"),
            );
        }
        let aux_ptr: u64;
        ptx_asm!(
            "ld.global.u64 %0, [%1];",
            out("=l") aux_ptr,
            in("l") ctl.add(RING_CTL_AUX_PTR) as u64,
        );
        if aux_ptr != 0 {
            ptx_asm!(
                "st.release.gpu.global.u64 [%0 + 56], %1;",
                in("l") aux_ptr,
                in("l") 1u64,
                clobber("memory"),
            );
        }
    }

    let step_idx: u64;
    ptx_asm!("ld.global.u64 %0, [%1];", out("=l") step_idx, in("l") ctl.add(24) as u64);
    let slot = (step_idx as usize) & (RING_CAP - 1);
    let tok_u32_ptr = (ctl as *mut u32).add(slot);
    ptx_asm!("st.global.u32 [%0], %1;", in("l") tok_u32_ptr as u64, in("r") tok);
    let next_step_idx = step_idx + 1;
    ptx_asm!("st.global.u64 [%0], %1;", in("l") ctl.add(24) as u64, in("l") next_step_idx);
    ptx_asm!("membar.sys;");
    ptx_asm!("st.global.u64 [%0], %1;", in("l") ctl.add(8 + slot) as u64, in("l") next_step_idx);
}

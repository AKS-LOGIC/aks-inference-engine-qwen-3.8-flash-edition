--------------------------- MODULE TmaMbarrierRing ---------------------------
(*
 * Track T1 — Formal TLA+ Model of the 3-Stage TMA + mbarrier Async Ring
 *            & Bank-0 SMEM Mutual Exclusion in `aks-inference`.
 *
 * Grounded directly in production & Lean-verified kernels (anti-circularity #153):
 *   - `rustgpu/src/kernels/fused_st_moe_gu.rs` (`run_s7c_verify_gu_unified_tma`:
 *       3-stage Bank-0+1 1D TMA ring, `OFF_A`/`OFF_SFA`/`OFF_EP`/`OFF_SLOT2`,
 *       `OFF_MBAR[0..3]`, `OFF_EMPTY_MBAR[0..3]`, `STAGE_BYTES = 9,216 B`)
 *   - `rustgpu/src/kernels/fused_st_moe_down.rs` (`run_s7c_verify_down_unified_tma`:
 *       3-stage cross-`vb` TMA ring, `OFF_MS`/`OFF_A`/`OFF_SFA`/`OFF_SLOT2`,
 *       `STAGE_BYTES = 11,520 B`)
 *   - `rustgpu/src/verified/moe_tma_ring.rs` (`moe_gu_tma_ring3_stage` &
 *       `moe_down_tma_ring3_stage`: `RING_STAGES = 3`, `FULL_BAR[3]`,
 *       `EMPTY_BAR[3]` count = consumer warps, `META_BAR[3]`, parity toggle
 *       on wrap `if stage == 3 { stage = 0; parity ^= 1; }`)
 *
 * Models exact PTX 8.x `mbarrier` hardware phase-bit semantics:
 *   - `mbarrier.init` initializes hardware `phase = 0` and pending count.
 *   - `mbarrier.try_wait.parity(bar, expectedPar)` succeeds iff `phase # expectedPar`.
 *   - Producer initializes `pEmptyPar = 1` so lap-0 slots (`emptyPhase = 0 # 1`)
 *     launch immediately; after wrapping `STAGES`, flips `pEmptyPar` to `0`, forcing
 *     the producer to wait until ALL consumer warps arrive on `EMPTY_BAR[s]`.
 *   - Async TMA engine completion flips `fullPhase[s]`; consumer warps wait on
 *     `fullPhase[s] # cFullPar[w]`, read slot `s`, and arrive on `EMPTY_BAR[s]`.
 *)
EXTENDS Integers, FiniteSets

CONSTANTS
    STAGES,     \* Ring depth (3 matching `RING_STAGES = 3`)
    WARPS,      \* Set of consumer warps (e.g., {1, 2} modeling skew across Warps 0..7)
    NUM_TILES   \* Total stages streamed across multiple ring laps (e.g., 6 = 2 laps)

ASSUME STAGES \in Nat /\ STAGES >= 2
ASSUME WARPS # {} /\ IsFiniteSet(WARPS)
ASSUME NUM_TILES \in Nat /\ NUM_TILES >= STAGES

Slots == 0..(STAGES - 1)
Parities == {0, 1}
Bank0Modes == {"stage_a", "ring_active", "epilogue", "done"}
ConsumerStates == {"wait_init", "wait_full", "reading", "epilogue", "done"}

VARIABLES
    bank0Owner,     \* Bank-0 phase ownership: staging OFF_A/SFA -> TMA ring -> OFF_EP -> done
    bank0Writer,    \* TRUE iff a Bank-0 writer is mutating OFF_A/SFA or OFF_EP
    bank0Readers,   \* Subset of consumer warps actively reading Bank-0 OFF_A/SFA
    pTile,          \* Next tile index to launch by TMA producer (0..NUM_TILES)
    pStage,         \* Producer ring slot cursor (0..STAGES-1)
    pEmptyPar,      \* Producer expected parity on EMPTY_BAR[pStage] (starts at 1 for lap 0)
    slotTile,       \* [Slots -> -1..(NUM_TILES-1)]: tile currently in (or being written to) slot
    tmaInFlight,    \* [Slots -> BOOLEAN]: TRUE while async TMA engine is writing slot s
    fullPhase,      \* [Slots -> {0,1}]: hardware FULL_BAR[s] phase bit
    emptyPhase,     \* [Slots -> {0,1}]: hardware EMPTY_BAR[s] phase bit
    emptyArrived,   \* [Slots -> SUBSET WARPS]: warps arrived on EMPTY_BAR[s] in current phase
    cTile,          \* [WARPS -> 0..NUM_TILES]: next tile index for consumer warp w
    cStage,         \* [WARPS -> Slots]: consumer ring slot cursor
    cFullPar,       \* [WARPS -> {0,1}]: consumer expected parity on FULL_BAR[cStage]
    cState          \* [WARPS -> ConsumerStates]

vars == <<bank0Owner, bank0Writer, bank0Readers,
          pTile, pStage, pEmptyPar,
          slotTile, tmaInFlight, fullPhase, emptyPhase, emptyArrived,
          cTile, cStage, cFullPar, cState>>

(* ---- Initial State: Bank-0 OFF_A/OFF_SFA staging + mbarrier_init (phase=0) ---- *)
Init ==
    /\ bank0Owner   = "stage_a"
    /\ bank0Writer  = TRUE
    /\ bank0Readers = {}
    /\ pTile        = 0
    /\ pStage       = 0
    /\ pEmptyPar    = 1
    /\ slotTile     = [s \in Slots |-> -1]
    /\ tmaInFlight  = [s \in Slots |-> FALSE]
    /\ fullPhase    = [s \in Slots |-> 0]
    /\ emptyPhase   = [s \in Slots |-> 0]
    /\ emptyArrived = [s \in Slots |-> {}]
    /\ cTile        = [w \in WARPS |-> 0]
    /\ cStage       = [w \in WARPS |-> 0]
    /\ cFullPar     = [w \in WARPS |-> 0]
    /\ cState       = [w \in WARPS |-> "wait_init"]

(* ---- Phase 0 -> Phase 1: `cp_wait(0); fence_proxy_async_shared_cta(); bar.sync 0, 256;` ---- *)
FinishBank0StageAndInit ==
    /\ bank0Owner = "stage_a"
    /\ bank0Writer = TRUE
    /\ bank0Owner'   = "ring_active"
    /\ bank0Writer'  = FALSE
    /\ cState'       = [w \in WARPS |-> "wait_full"]
    /\ UNCHANGED <<bank0Readers, pTile, pStage, pEmptyPar,
                   slotTile, tmaInFlight, fullPhase, emptyPhase, emptyArrived,
                   cTile, cStage, cFullPar>>

(* ---- Producer (`Warp 8, lane 0`): wait EMPTY_BAR[pStage] parity, arm FULL_BAR, launch TMA ---- *)
ProducerLaunch ==
    /\ bank0Owner = "ring_active"
    /\ pTile < NUM_TILES
    \* Exact PTX mbarrier.try_wait.parity: succeeds iff emptyPhase[pStage] # pEmptyPar
    /\ emptyPhase[pStage] # pEmptyPar
    /\ ~tmaInFlight[pStage]
    /\ slotTile'    = [slotTile EXCEPT ![pStage] = pTile]
    /\ tmaInFlight' = [tmaInFlight EXCEPT ![pStage] = TRUE]
    /\ pTile'       = pTile + 1
    /\ IF pStage + 1 = STAGES
       THEN /\ pStage'    = 0
            /\ pEmptyPar' = 1 - pEmptyPar  \* @SELFTEST_MUTATE_DROP_PARITY_FLIP@
       ELSE /\ pStage'    = pStage + 1
            /\ pEmptyPar' = pEmptyPar
    /\ UNCHANGED <<bank0Owner, bank0Writer, bank0Readers,
                   fullPhase, emptyPhase, emptyArrived,
                   cTile, cStage, cFullPar, cState>>

(* ---- Async TMA Engine completes bulk copy for slot s, flipping FULL_BAR[s] phase ---- *)
TmaComplete(s) ==
    /\ bank0Owner = "ring_active"
    /\ tmaInFlight[s] = TRUE
    /\ tmaInFlight' = [tmaInFlight EXCEPT ![s] = FALSE]
    /\ fullPhase'   = [fullPhase EXCEPT ![s] = 1 - @]
    /\ UNCHANGED <<bank0Owner, bank0Writer, bank0Readers,
                   pTile, pStage, pEmptyPar,
                   slotTile, emptyPhase, emptyArrived,
                   cTile, cStage, cFullPar, cState>>

(* ---- Consumer Warp w: pass FULL_BAR[cStage[w]] parity check and begin MMA/Bank-0 read ---- *)
ConsumerAcquire(w) ==
    /\ bank0Owner = "ring_active"
    /\ cState[w] = "wait_full"
    /\ cTile[w] < NUM_TILES
    \* Exact PTX mbarrier.try_wait.parity: succeeds iff fullPhase[cStage[w]] # cFullPar[w]
    /\ fullPhase[cStage[w]] # cFullPar[w]
    /\ cState'       = [cState EXCEPT ![w] = "reading"]
    /\ bank0Readers' = bank0Readers \cup {w}
    /\ UNCHANGED <<bank0Owner, bank0Writer,
                   pTile, pStage, pEmptyPar,
                   slotTile, tmaInFlight, fullPhase, emptyPhase, emptyArrived,
                   cTile, cStage, cFullPar>>

(* ---- Consumer Warp w: finish MMA, `warp::sync_mask`, lane 0 arrives on EMPTY_BAR[s] ---- *)
ConsumerRelease(w) ==
    /\ bank0Owner = "ring_active"
    /\ cState[w] = "reading"
    /\ LET s == cStage[w]
           newArr == emptyArrived[s] \cup {w}
       IN
       /\ bank0Readers' = bank0Readers \ {w}
       /\ IF newArr = WARPS
          THEN /\ emptyArrived' = [emptyArrived EXCEPT ![s] = {}]
               /\ emptyPhase'   = [emptyPhase EXCEPT ![s] = 1 - @]
          ELSE /\ emptyArrived' = [emptyArrived EXCEPT ![s] = newArr]
               /\ emptyPhase'   = emptyPhase
       /\ cTile' = [cTile EXCEPT ![w] = @ + 1]
       /\ IF cStage[w] + 1 = STAGES
          THEN /\ cStage'   = [cStage EXCEPT ![w] = 0]
               /\ cFullPar' = [cFullPar EXCEPT ![w] = 1 - @]
          ELSE /\ cStage'   = [cStage EXCEPT ![w] = @ + 1]
               /\ cFullPar' = cFullPar
       /\ cState' = [cState EXCEPT ![w] = "wait_full"]
    /\ UNCHANGED <<bank0Owner, bank0Writer,
                   pTile, pStage, pEmptyPar,
                   slotTile, tmaInFlight, fullPhase>>

(* ---- CTA-wide `bar.sync 0, 256` after ring completes -> Bank-0 OFF_EP epilogue ---- *)
EnterEpilogue ==
    /\ bank0Owner = "ring_active"
    /\ pTile = NUM_TILES
    /\ \A s \in Slots : ~tmaInFlight[s]
    /\ \A w \in WARPS : cState[w] = "wait_full" /\ cTile[w] = NUM_TILES
    /\ bank0Readers = {}
    /\ bank0Owner'  = "epilogue"
    /\ bank0Writer' = TRUE
    /\ cState'      = [w \in WARPS |-> "epilogue"]
    /\ UNCHANGED <<bank0Readers, pTile, pStage, pEmptyPar,
                   slotTile, tmaInFlight, fullPhase, emptyPhase, emptyArrived,
                   cTile, cStage, cFullPar>>

(* ---- Finish epilogue (`bar.sync 0, 256` + `mbar_inval`) -> terminal done state ---- *)
FinishEpilogue ==
    /\ bank0Owner = "epilogue"
    /\ bank0Owner'  = "done"
    /\ bank0Writer' = FALSE
    /\ cState'      = [w \in WARPS |-> "done"]
    /\ UNCHANGED <<bank0Readers, pTile, pStage, pEmptyPar,
                   slotTile, tmaInFlight, fullPhase, emptyPhase, emptyArrived,
                   cTile, cStage, cFullPar>>

(* ---- Legal terminal stuttering ONLY once entire ring + epilogue completed ---- *)
Terminated ==
    /\ bank0Owner = "done"
    /\ pTile = NUM_TILES
    /\ \A w \in WARPS : cState[w] = "done"
    /\ UNCHANGED vars

Next ==
    \/ FinishBank0StageAndInit
    \/ ProducerLaunch
    \/ \E s \in Slots : TmaComplete(s)
    \/ \E w \in WARPS : ConsumerAcquire(w)
    \/ \E w \in WARPS : ConsumerRelease(w)
    \/ EnterEpilogue
    \/ FinishEpilogue
    \/ Terminated

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

(* ==================== SAFETY INVARIANTS ==================== *)

TypeOK ==
    /\ bank0Owner \in Bank0Modes
    /\ bank0Writer \in BOOLEAN
    /\ bank0Readers \subseteq WARPS
    /\ pTile \in 0..NUM_TILES
    /\ pStage \in Slots
    /\ pEmptyPar \in Parities
    /\ slotTile \in [Slots -> (-1)..(NUM_TILES - 1)]
    /\ tmaInFlight \in [Slots -> BOOLEAN]
    /\ fullPhase \in [Slots -> Parities]
    /\ emptyPhase \in [Slots -> Parities]
    /\ emptyArrived \in [Slots -> SUBSET WARPS]
    /\ cTile \in [WARPS -> 0..NUM_TILES]
    /\ cStage \in [WARPS -> Slots]
    /\ cFullPar \in [WARPS -> Parities]
    /\ cState \in [WARPS -> ConsumerStates]

(* 1. Producer NEVER overwrites a slot still being read or unconsumed by any warp. *)
NoOverwriteBeforeConsume ==
    \A s \in Slots :
        /\ (tmaInFlight[s] => \A w \in WARPS : ~(cState[w] = "reading" /\ cStage[w] = s))
        /\ (slotTile[s] >= 0 => \A w \in WARPS : slotTile[s] < cTile[w] + STAGES)

(* 2. Consumer warp NEVER reads a slot with TMA in flight or mismatched tile ID. *)
NoReadBeforeArrive ==
    \A w \in WARPS :
        (cState[w] = "reading") =>
            /\ ~tmaInFlight[cStage[w]]
            /\ slotTile[cStage[w]] = cTile[w]

(* 3. Producer/consumer slot cursors & mbarrier phase bits match exact lap parity. *)
PhaseBitCoherence ==
    /\ pStage = pTile % STAGES
    /\ pEmptyPar = 1 - ((pTile \div STAGES) % 2)
    /\ \A w \in WARPS :
        /\ cStage[w] = cTile[w] % STAGES
        /\ cFullPar[w] = (cTile[w] \div STAGES) % 2
    /\ \A s \in Slots :
        (slotTile[s] >= 0 /\ ~tmaInFlight[s]) =>
            fullPhase[s] = 1 - ((slotTile[s] \div STAGES) % 2)

(* 4. Bank-0 SMEM mutual exclusion between OFF_A staging, ring reads, and OFF_EP write. *)
Bank0MutualExclusion ==
    /\ (bank0Writer => bank0Readers = {})
    /\ (bank0Owner = "stage_a" =>
            /\ \A s \in Slots : ~tmaInFlight[s]
            /\ \A w \in WARPS : cState[w] = "wait_init")
    /\ (bank0Owner = "epilogue" =>
            /\ pTile = NUM_TILES
            /\ \A s \in Slots : ~tmaInFlight[s]
            /\ \A w \in WARPS : cState[w] = "epilogue")

(* ==================== LIVENESS PROPERTY ==================== *)

EventuallyCompletes ==
    <>(bank0Owner = "done" /\ pTile = NUM_TILES /\ \A w \in WARPS : cState[w] = "done")

=============================================================================

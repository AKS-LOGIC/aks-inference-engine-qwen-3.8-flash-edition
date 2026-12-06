------------------------- MODULE V10OdometerBarrier -------------------------
(*
 * Track T1 — Formal TLA+ Model of the Persistent CTA `v10` Monotonic Odometer
 *            Grid Barrier across Multi-CTA Waves and Multi-Launch Phases.
 *
 * Grounded directly in production & verification code (anti-circularity #153):
 *   - `tools/validate_monotone_odometer.py` (`FUSED_CTAS = 376`, `FOLD = 8`,
 *       `FUSED_INC = 47`, `target = (epoch * n_bound + k) * FUSED_INC`,
 *       2-level 8:1 group fold `(o % FOLD == FOLD - 1)` firing `done0 += 1`,
 *       single epoch advance `epoch += 1` iff `k == n_bound /\ od + 1 == target`)
 *   - `rustgpu/src/verified/fused_core.rs` (`v10_barrier_odometer_phase_step`:
 *       `GRP_FOLD`, `ODO_DONE0`, `ODO_LAUNCHES`, `ODO_PHASE`, `ODO_LAST_TARGET`,
 *       residue invariance `(grp_val % FOLD) == 0` at every phase boundary)
 *   - `rustgpu/src/kernels/fused.rs` (`GRID_BARRIER_ID = 2`, persistent CTA
 *       odometer barrier bank spanning multi-launch inference waves)
 *
 * Preserves the exact 2-level group-fold arrival protocol and cross-launch
 * monotonic odometer rollover with zero counter resets across launches.
 *)
EXTENDS Integers, FiniteSets

CONSTANTS
    NUM_GROUPS,     \* Number of fold groups (scaled from FUSED_INC = 47; e.g., 2)
    FOLD,           \* CTAs per fold group (scaled from FOLD = 8; e.g., 2 -> 4 CTAs)
    N_BOUND,        \* Grid barriers per launch (scaled from 253/973; e.g., 2)
    MAX_LAUNCHES    \* Consecutive launches checked (e.g., 2 -> 4 total phases)

ASSUME NUM_GROUPS \in Nat /\ NUM_GROUPS >= 2
ASSUME FOLD \in Nat /\ FOLD >= 2
ASSUME N_BOUND \in Nat /\ N_BOUND >= 2
ASSUME MAX_LAUNCHES \in Nat /\ MAX_LAUNCHES >= 2

Groups == 0..(NUM_GROUPS - 1)
TotalCTAs == NUM_GROUPS * FOLD
CTAs == 0..(TotalCTAs - 1)
TotalPhases == MAX_LAUNCHES * N_BOUND
GroupOf(c) == c \div FOLD
Target(L, k) == (L * N_BOUND + k) * NUM_GROUPS
GlobalPhase(L, k) == L * N_BOUND + k

VARIABLES
    done0,          \* Monotonic global odometer (`ODO_DONE0`, never resets!)
    prevDone0,      \* Ghost previous value of `done0` to assert strict monotonicity
    epoch,          \* Launch epoch (`ODO_LAUNCHES`, advances +1 on final boundary)
    lastTarget,     \* Last completed boundary target (`ODO_LAST_TARGET`)
    grpCnt,         \* [Groups -> Nat]: per-group monotonic arrival counter (`GRP_FOLD`)
    ctaLaunch,      \* [CTAs -> 0..MAX_LAUNCHES]: current launch index of CTA c
    ctaK,           \* [CTAs -> 1..N_BOUND]: current boundary k within launch
    ctaState,       \* [CTAs -> {"work", "spinning", "done"}]
    phaseArrived    \* [CTAs -> 0..TotalPhases]: highest phase CTA c has finished & arrived at

vars == <<done0, prevDone0, epoch, lastTarget, grpCnt,
          ctaLaunch, ctaK, ctaState, phaseArrived>>

Init ==
    /\ done0        = 0
    /\ prevDone0    = 0
    /\ epoch        = 0
    /\ lastTarget   = 0
    /\ grpCnt       = [g \in Groups |-> 0]
    /\ ctaLaunch    = [c \in CTAs |-> 0]
    /\ ctaK         = [c \in CTAs |-> 1]
    /\ ctaState     = [c \in CTAs |-> "work"]
    /\ phaseArrived = [c \in CTAs |-> 0]

(* ---- CTA c finishes phase `(L, k)` work and arrives at its 8:1 fold group ---- *)
CtaArrive(c) ==
    /\ ctaState[c] = "work"
    /\ LET L == ctaLaunch[c]
           k == ctaK[c]
           g == GroupOf(c)
           o == grpCnt[g]
           tgt == Target(L, k)
           win == (o % FOLD) = (FOLD - 1)
           newDone == IF win THEN done0 + 1 ELSE done0
           hitFinal == win /\ (k = N_BOUND) /\ (newDone = tgt)
       IN
       /\ grpCnt'       = [grpCnt EXCEPT ![g] = o + 1]
       /\ prevDone0'    = IF win THEN done0 ELSE prevDone0
       /\ done0'        = newDone
       /\ epoch'        = IF hitFinal THEN epoch + 1 ELSE epoch
       /\ lastTarget'   = IF win /\ newDone = tgt THEN tgt ELSE lastTarget
       /\ phaseArrived' = [phaseArrived EXCEPT ![c] = GlobalPhase(L, k)]
       /\ ctaState'     = [ctaState EXCEPT ![c] = "spinning"]
       /\ UNCHANGED <<ctaLaunch, ctaK>>

(* ---- Spinning CTA c observes odometer target reached and advances to next phase ---- *)
CtaRelease(c) ==
    /\ ctaState[c] = "spinning"
    /\ LET L == ctaLaunch[c]
           k == ctaK[c]
           tgt == Target(L, k)
       IN
       \* Wait until global odometer reaches exact boundary target (and epoch on launch end)
       /\ done0 >= tgt  \* @SELFTEST_MUTATE_PREMATURE_RELEASE@
       /\ (k = N_BOUND => epoch >= L + 1)
       /\ IF k < N_BOUND
          THEN /\ ctaK'      = [ctaK EXCEPT ![c] = k + 1]
               /\ ctaLaunch' = ctaLaunch
               /\ ctaState'  = [ctaState EXCEPT ![c] = "work"]
          ELSE IF L + 1 < MAX_LAUNCHES
               THEN /\ ctaK'      = [ctaK EXCEPT ![c] = 1]
                    /\ ctaLaunch' = [ctaLaunch EXCEPT ![c] = L + 1]
                    /\ ctaState'  = [ctaState EXCEPT ![c] = "work"]
               ELSE /\ ctaK'      = ctaK
                    /\ ctaLaunch' = [ctaLaunch EXCEPT ![c] = MAX_LAUNCHES]
                    /\ ctaState'  = [ctaState EXCEPT ![c] = "done"]
       /\ UNCHANGED <<done0, prevDone0, epoch, lastTarget, grpCnt, phaseArrived>>

(* ---- Legal terminal stuttering ONLY once ALL CTAs reached final launch & phase ---- *)
Terminated ==
    /\ \A c \in CTAs : ctaState[c] = "done"
    /\ UNCHANGED vars

Next ==
    \/ \E c \in CTAs : CtaArrive(c)
    \/ \E c \in CTAs : CtaRelease(c)
    \/ Terminated

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

(* ==================== SAFETY INVARIANTS ==================== *)

TypeOK ==
    /\ done0 \in 0..(TotalPhases * NUM_GROUPS)
    /\ prevDone0 \in 0..(TotalPhases * NUM_GROUPS)
    /\ epoch \in 0..MAX_LAUNCHES
    /\ lastTarget \in 0..(TotalPhases * NUM_GROUPS)
    /\ grpCnt \in [Groups -> 0..(TotalPhases * FOLD)]
    /\ ctaLaunch \in [CTAs -> 0..MAX_LAUNCHES]
    /\ ctaK \in [CTAs -> 1..N_BOUND]
    /\ ctaState \in [CTAs -> {"work", "spinning", "done"}]
    /\ phaseArrived \in [CTAs -> 0..TotalPhases]

(* 1. Odometer is monotonically non-decreasing and matches exact launch/epoch accounting. *)
MonotonicOdometer ==
    /\ done0 >= prevDone0
    /\ done0 >= lastTarget
    /\ done0 >= epoch * N_BOUND * NUM_GROUPS
    /\ (\A c \in CTAs : ctaState[c] = "done") =>
            /\ done0 = TotalPhases * NUM_GROUPS
            /\ epoch = MAX_LAUNCHES
            /\ \A g \in Groups : grpCnt[g] % FOLD = 0

(* 2. No CTA starts phase P > 1 until EVERY CTA has arrived at phase P - 1. *)
AllCTAsArrivedBeforePhaseRelease ==
    \A c \in CTAs :
        (ctaState[c] = "work" /\ GlobalPhase(ctaLaunch[c], ctaK[c]) > 1) =>
            \A c2 \in CTAs : phaseArrived[c2] >= GlobalPhase(ctaLaunch[c], ctaK[c]) - 1

(* 3. Whenever all active CTAs are spinning (none working), at least one can legally release. *)
NoLostWakeup ==
    ((\A c \in CTAs : ctaState[c] # "work") /\ (\E c \in CTAs : ctaState[c] = "spinning")) =>
        \E c \in CTAs :
            /\ ctaState[c] = "spinning"
            /\ done0 >= Target(ctaLaunch[c], ctaK[c])
            /\ (ctaK[c] = N_BOUND => epoch >= ctaLaunch[c] + 1)

(* 4. No CTA or group laps another across phases (`|phase(c1) - phase(c2)| <= 1`). *)
NoPrematureReuse ==
    /\ \A c1, c2 \in CTAs :
        (ctaState[c1] # "done" /\ ctaState[c2] # "done") =>
            LET p1 == GlobalPhase(ctaLaunch[c1], ctaK[c1])
                p2 == GlobalPhase(ctaLaunch[c2], ctaK[c2])
            IN (p1 - p2 <= 1) /\ (p2 - p1 <= 1)
    /\ \A c \in CTAs :
        (ctaState[c] = "work") =>
            grpCnt[GroupOf(c)] < GlobalPhase(ctaLaunch[c], ctaK[c]) * FOLD

(* ==================== LIVENESS PROPERTY ==================== *)

AllCTAsReachFinalPhase ==
    <>(\A c \in CTAs : ctaState[c] = "done" /\ done0 = TotalPhases * NUM_GROUPS /\ epoch = MAX_LAUNCHES)

=============================================================================

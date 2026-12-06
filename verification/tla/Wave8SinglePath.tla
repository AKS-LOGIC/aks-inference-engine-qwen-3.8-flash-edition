------------------------ MODULE Wave8SinglePath ------------------------
(*
 * Wave 8 — Formal TLA+ Protocol Model covering:
 *
 *   A. Linear-8-first speculative verification hysteresis (`should_use_tree2_verify`):
 *      - Starts in Linear-8 (`tree2Mode = FALSE`).
 *      - NEVER locked by sampling temperature (`temp \in TEMPS`, including high T >= 0.35).
 *      - Falls back to Tree-2 ONLY on low acceptance (`ema < ENTER_PCT`, i.e. 38%)
 *        when `verifyW = 8` and `~copyBypass`.
 *      - Recovers to Linear-8 deterministically whenever `ema >= EXIT_PCT` (48%)
 *        or `copyBypass` or `verifyW < 8`.
 *      - Retains current mode inside the hysteresis band `ENTER_PCT <= ema < EXIT_PCT`
 *        when eligible (zero single-step chatter).
 *
 *   B. DFlash2 sliding-window ring wrap (`fused_step_advance` + `dflash2_ctx_window_layout_valid`):
 *      - Tracks logical `ctxValidFrom`, `totalCtx`, `ctxPosBase`, `nCtx`, `ringTail`,
 *        and physical ring contents `ringSlot[0..WIN_CAP-1]` across pre-wrap (`totalCtx < WIN_CAP`),
 *        wrap crossing (`totalCtx = WIN_CAP`), post-wrap (`totalCtx > WIN_CAP`), and prefix reset.
 *      - Enforces `ringTail = ctxPosBase % WIN_CAP` (catching the pre-Wave-8
 *        `new_ctx_len % WIN_CAP` bug via `@SELFTEST_MUTATE_RING_TAIL_BUG@`).
 *      - Enforces exact physical-slot fidelity: every active logical offset `j \in 0..nCtx-1`
 *        reads logical token `ctxPosBase + j` at physical slot `(ringTail + j) % WIN_CAP`.
 *
 *   C. Single-path boot admission & verified Blackwell zero-throttle gate (#418):
 *      - Serving state (`booted = TRUE`) is ONLY reachable when all single-path
 *        precision/container invariants (`head_fp8`, `hc_fp8`, `k8v4`, `ple_host`,
 *        `~mtp`, `fused_only`) AND verified Blackwell zero-throttle gates
 *        (`~perfBoostDisabled`, `powerLimit >= 600W`, `pstate \in {P0, P1}`,
 *        `memClk >= 14001 MHz`, `(reasons & 0xFE) = 0`, allowing VRel `0x400` & GpuIdle `0x01`) hold.
 *)
EXTENDS Integers, FiniteSets

CONSTANTS
    WIN_CAP,        \* Scaled power-of-two ring capacity (e.g., 4 modeling 2048)
    MAX_COMMIT_W,   \* Max committed tokens per round (e.g., 2 modeling 1..=8)
    MAX_TOTAL_CTX,  \* Bounded total context length > 2*WIN_CAP (e.g., 10)
    ENTER_PCT,      \* Tree-2 fallback threshold scaled x100 (38 = 0.38)
    EXIT_PCT,       \* Linear-8 recovery threshold scaled x100 (48 = 0.48)
    EMA_SAMPLES,    \* Representative EMA values covering <38, [38,48), >=48
    TEMPS           \* Representative sampling temperatures (e.g., {0, 35, 60, 100})

ASSUME WIN_CAP \in Nat /\ WIN_CAP >= 2
ASSUME MAX_COMMIT_W \in Nat /\ 1 <= MAX_COMMIT_W /\ MAX_COMMIT_W <= WIN_CAP
ASSUME MAX_TOTAL_CTX \in Nat /\ MAX_TOTAL_CTX >= 2 * WIN_CAP
ASSUME ENTER_PCT \in Nat /\ EXIT_PCT \in Nat /\ ENTER_PCT < EXIT_PCT
ASSUME EMA_SAMPLES \subseteq 0..100 /\ EMA_SAMPLES # {}
ASSUME TEMPS \subseteq 0..200 /\ TEMPS # {}

Slots == 0..(WIN_CAP - 1)
Min(a, b) == IF a <= b THEN a ELSE b

(* Exact Wave-8 `should_use_tree2_verify(temp, ema, fullWidth, bypass, prevTree2)` *)
NextTree2Mode(temp, ema, fullW, byp, prev) ==
    IF byp \/ ~fullW
    THEN FALSE
    ELSE IF prev
         THEN ema < EXIT_PCT
         ELSE ema < ENTER_PCT

VARIABLES
    \* --- C. Boot & zero-throttle admission ---
    booted,             \* BOOLEAN: serving loop started
    singlePathOk,       \* BOOLEAN: head_fp8 /\ hc_fp8 /\ k8v4 /\ ple_host /\ ~mtp /\ fused
    noThrottleOk,       \* BOOLEAN: CUDA_DISABLE_PERF_BOOST unset /\ power >= 600W /\ 0 SW throttle
    \* --- A. Linear-8-first Tree-2 hysteresis ---
    tree2Mode,          \* BOOLEAN: FALSE = Linear-8 (default), TRUE = Tree-2 fallback
    lastTemp,           \* Last observed sampling temperature
    lastEma,            \* Last observed EMA acceptance rate (0..100)
    lastFullW,          \* BOOLEAN: width == 8
    lastBypass,         \* BOOLEAN: CopyIndex bypass active
    \* --- B. DFlash2 sliding-window ring ---
    ctxValidFrom,       \* 0..MAX_TOTAL_CTX: first valid context position in ring
    totalCtx,           \* ctxValidFrom..MAX_TOTAL_CTX: total committed tokens
    ctxPosBase,         \* Oldest logical token currently resident in ring
    nCtx,               \* Number of valid resident tokens (0..WIN_CAP)
    ringTail,           \* Physical slot index of `ctxPosBase` (0..WIN_CAP-1)
    ringSlot            \* [Slots -> -1..MAX_TOTAL_CTX]: logical pos stored in each physical slot

vars == <<booted, singlePathOk, noThrottleOk,
          tree2Mode, lastTemp, lastEma, lastFullW, lastBypass,
          ctxValidFrom, totalCtx, ctxPosBase, nCtx, ringTail, ringSlot>>

Init ==
    /\ booted       = FALSE
    /\ singlePathOk \in BOOLEAN
    /\ noThrottleOk \in BOOLEAN
    /\ tree2Mode    = FALSE
    /\ lastTemp     = 0
    /\ lastEma      = 50
    /\ lastFullW    = TRUE
    /\ lastBypass   = FALSE
    /\ ctxValidFrom = 0
    /\ totalCtx     = 0
    /\ ctxPosBase   = 0
    /\ nCtx         = 0
    /\ ringTail     = 0
    /\ ringSlot     = [s \in Slots |-> -1]

(* ---- C1. Boot admission gate: strictly refuses any fallback or throttle ---- *)
BootAdmit ==
    /\ ~booted
    /\ singlePathOk
    /\ noThrottleOk
    /\ booted' = TRUE
    /\ UNCHANGED <<singlePathOk, noThrottleOk,
                   tree2Mode, lastTemp, lastEma, lastFullW, lastBypass,
                   ctxValidFrom, totalCtx, ctxPosBase, nCtx, ringTail, ringSlot>>

(* ---- C2. Boot refusal: any fallback or throttle keeps server refused (stutter) ---- *)
BootRefused ==
    /\ ~booted
    /\ (~singlePathOk \/ ~noThrottleOk)
    /\ UNCHANGED vars

(* ---- A. Speculative verify selector step (Linear-8-first hysteresis) ---- *)
SelectVerifyMode ==
    /\ booted
    /\ \E t \in TEMPS, ema \in EMA_SAMPLES, fullW \in BOOLEAN, byp \in BOOLEAN :
        /\ tree2Mode'  = NextTree2Mode(t, ema, fullW, byp, tree2Mode)
        /\ lastTemp'   = t
        /\ lastEma'    = ema
        /\ lastFullW'  = fullW
        /\ lastBypass' = byp
    /\ UNCHANGED <<booted, singlePathOk, noThrottleOk,
                   ctxValidFrom, totalCtx, ctxPosBase, nCtx, ringTail, ringSlot>>

(* ---- B1. `fused_step_advance`: commit `c \in 1..MAX_COMMIT_W` accepted tokens into ring ---- *)
RingStepAdvance ==
    /\ booted
    /\ totalCtx < MAX_TOTAL_CTX
    /\ \E c \in 1..Min(MAX_COMMIT_W, MAX_TOTAL_CTX - totalCtx) :
        LET newTotal == totalCtx + c
            rawLen   == nCtx + c
            evict    == IF rawLen > WIN_CAP THEN rawLen - WIN_CAP ELSE 0
            newNCtx  == IF rawLen > WIN_CAP THEN WIN_CAP ELSE rawLen
            newBase  == ctxPosBase + evict
            newTail  == newBase % WIN_CAP  \* @SELFTEST_MUTATE_RING_TAIL_BUG@
            \* Write accepted rows r \in 0..c-1 at physical slots `(totalCtx + r) % WIN_CAP`
            newRing  == [s \in Slots |->
                            IF \E r \in 0..(c - 1) : ((totalCtx + r) % WIN_CAP) = s
                            THEN LET r == CHOOSE x \in 0..(c - 1) : ((totalCtx + x) % WIN_CAP) = s
                                 IN totalCtx + r
                            ELSE ringSlot[s]]
        IN
        /\ totalCtx'   = newTotal
        /\ nCtx'       = newNCtx
        /\ ctxPosBase' = newBase
        /\ ringTail'   = newTail
        /\ ringSlot'   = newRing
    /\ UNCHANGED <<booted, singlePathOk, noThrottleOk,
                   tree2Mode, lastTemp, lastEma, lastFullW, lastBypass,
                   ctxValidFrom>>

(* ---- B2. Session reset / prefix-cache restore starting at a non-zero `vfrom` ---- *)
RingResetAtOffset ==
    /\ booted
    /\ totalCtx = MAX_TOTAL_CTX
    /\ \E vf \in 0..(WIN_CAP - 1) :
        /\ ctxValidFrom' = vf
        /\ totalCtx'     = vf
        /\ ctxPosBase'   = vf
        /\ nCtx'         = 0
        /\ ringTail'     = vf % WIN_CAP
        /\ ringSlot'     = [s \in Slots |-> -1]
    /\ UNCHANGED <<booted, singlePathOk, noThrottleOk,
                   tree2Mode, lastTemp, lastEma, lastFullW, lastBypass>>

Next ==
    \/ BootAdmit
    \/ BootRefused
    \/ SelectVerifyMode
    \/ RingStepAdvance
    \/ RingResetAtOffset

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

(* ============================ SAFETY INVARIANTS ============================ *)

TypeOK ==
    /\ booted \in BOOLEAN
    /\ singlePathOk \in BOOLEAN
    /\ noThrottleOk \in BOOLEAN
    /\ tree2Mode \in BOOLEAN
    /\ lastTemp \in TEMPS \cup {0}
    /\ lastEma \in EMA_SAMPLES \cup {50}
    /\ lastFullW \in BOOLEAN
    /\ lastBypass \in BOOLEAN
    /\ ctxValidFrom \in 0..MAX_TOTAL_CTX
    /\ totalCtx \in ctxValidFrom..MAX_TOTAL_CTX
    /\ ctxPosBase \in ctxValidFrom..MAX_TOTAL_CTX
    /\ nCtx \in 0..WIN_CAP
    /\ ringTail \in Slots
    /\ ringSlot \in [Slots -> (-1)..MAX_TOTAL_CTX]

(* C. Zero-fallback & zero-throttle gate: NEVER booted if any fallback or throttle active. *)
SinglePathZeroThrottleGate ==
    booted => (singlePathOk /\ noThrottleOk)

(* A. Temperature independence & strict Linear-8 recovery / eligibility bounds. *)
Linear8FirstHysteresisLaw ==
    /\ (lastBypass \/ ~lastFullW) => ~tree2Mode
    /\ (lastEma >= EXIT_PCT) => ~tree2Mode
    /\ (~lastBypass /\ lastFullW /\ lastEma < ENTER_PCT) => tree2Mode
    \* Exact temperature independence across ALL temperatures in TEMPS!
    /\ \A t1, t2 \in TEMPS, ema \in EMA_SAMPLES, fw \in BOOLEAN, byp \in BOOLEAN, p \in BOOLEAN :
        NextTree2Mode(t1, ema, fw, byp, p) = NextTree2Mode(t2, ema, fw, byp, p)

(* B1. Exact Wave-8 ring-tail invariant: `ringTail = ctxPosBase % WIN_CAP` ALWAYS. *)
RingTailMatchesPosBase ==
    /\ ringTail = ctxPosBase % WIN_CAP
    /\ ctxPosBase + nCtx = totalCtx
    /\ nCtx = Min(totalCtx - ctxValidFrom, WIN_CAP)
    /\ (totalCtx - ctxValidFrom <= WIN_CAP) => ctxPosBase = ctxValidFrom
    /\ (totalCtx - ctxValidFrom > WIN_CAP)  => ctxPosBase = totalCtx - WIN_CAP

(* B2. Every active logical position `ctxPosBase + j` (`j \in 0..nCtx-1`) is stored
 *     at physical slot `(ringTail + j) % WIN_CAP == (ctxPosBase + j) % WIN_CAP` with
 *     zero corruption across pre-wrap, wrap crossing, and post-wrap advances. *)
RingPhysicalSlotExact ==
    \A j \in 0..(nCtx - 1) :
        LET phys == (ringTail + j) % WIN_CAP
        IN /\ phys = (ctxPosBase + j) % WIN_CAP
           /\ ringSlot[phys] = ctxPosBase + j

=============================================================================

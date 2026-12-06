----------------------- MODULE Wave6SpecBatchPrefill -----------------------
(*
 * Wave 6 (spec-first) — TLA+ model of three host<->GPU protocol slices:
 *
 *   A. `BatchDecode` <-> `SoloVerify` / `SoloSpecRound` stale `B_NUM_ROWS`
 *      isolation. Window 93 `B_ROW_META_PTR` (5952) / `B_NUM_ROWS` (5953)
 *      (`crates/engine/src/fused_args.rs`), read device-side by
 *      `gu_eff_live_rows` (`rustgpu/src/kernels/fused_st_moe_gateup.rs`) and
 *      its router/shdown/down twins. The host disarm on leaving
 *      `fused_batch_decode` ALWAYS zeroes `B_ROW_META_PTR` but MAY leave a stale
 *      non-zero `B_NUM_ROWS`; the device override `eff = b_rows` is therefore
 *      only legal behind the `B_ROW_META_PTR # 0` guard.
 *
 *   B. `SPEC_FLAG_TREE2_VERIFY` (`1 << 8` in `W94_SPEC_MODE_FLAGS` = 6066):
 *      8-node distinct-child Gumbel tree
 *          node : 0  1  2  3  4  5  6  7
 *          label: r0 a1 a2 a3 b1 b2 c1 d2
 *          parent:0  0  1  2  0  4  0  1
 *          delta: 0  1  2  3  1  2  1  2
 *      (`TREE2_CANONICAL_MASK = 0x834131110F070301`,
 *       `TREE2_CANONICAL_DELTAS = 0x1040210021213210`), greedy accept walk
 *      over target Gumbel-max draws `tgt[r]`, and the ascending in-place
 *      KV/GDN/PLE relocation `slot[pos0+d] := slot[pos0+winRows[d]]`,
 *      `d = 1..k`, with ZERO temporary buffer, plus the `prop[1..k]` overwrite
 *      before host readback / `GPU_SPEC_ADVANCE`.
 *
 *   C. Stochastic `CopyIndexBypass` (`SPEC_FLAG_COPY_INDEX_BYPASS`, T >= 0):
 *      the Gumbel step counter advances by exactly `k + 1` every committed
 *      round for T = 0 AND T > 0 (bypass or drafter), and prefill routing
 *      `delta in 1..256 => narrow (PRE_W = 16, ceil(delta/16) passes)`,
 *      `delta > 256 => wide`, covering all `delta` tokens contiguously.
 *
 * Phases are serialised by `mode` / `treePhase` / prefill coverage and every
 * slice's private variables are reset when it is left, so the product state
 * space stays small while every transition is still explored exhaustively.
 *)
EXTENDS Integers, FiniteSets, Sequences

CONSTANTS
    MAX_ROWS,       \* `BATCH_MAX_ROWS` = 16 (B_NUM_ROWS live rows 1..=16)
    MAX_VERIFY_W,   \* `VERIFY_W` = 8 (solo verify width 1..=8)
    TREE_W,         \* TREE2 verify rows = 8 (one row per tree node)
    PRE_W,          \* narrow prefill tile rows = 16
    NARROW_MAX,     \* narrow/wide routing threshold = 256
    MAX_DELTA,      \* largest prefill delta explored (> NARROW_MAX => wide path)
    WIDE_W_MAX,     \* wide prefill chunk width = 2048
    MAX_COMMIT,     \* committed-token budget before the slot is re-admitted
    VOCAB           \* target token alphabet for Gumbel-max draws (e.g. {1,2,3,4})

ASSUME MAX_ROWS \in Nat /\ MAX_ROWS >= 2
ASSUME MAX_VERIFY_W \in Nat /\ 1 <= MAX_VERIFY_W /\ MAX_VERIFY_W <= MAX_ROWS
ASSUME TREE_W = 8 /\ TREE_W <= MAX_VERIFY_W
ASSUME PRE_W \in Nat /\ PRE_W >= 1 /\ PRE_W <= MAX_ROWS
ASSUME NARROW_MAX \in Nat /\ NARROW_MAX >= PRE_W
ASSUME MAX_DELTA \in Nat /\ MAX_DELTA > NARROW_MAX
ASSUME WIDE_W_MAX \in Nat /\ WIDE_W_MAX >= NARROW_MAX
ASSUME MAX_COMMIT \in Nat /\ MAX_COMMIT >= MAX_VERIFY_W
ASSUME VOCAB \subseteq Nat /\ 0 \notin VOCAB /\ {1, 2, 3, 4} \subseteq VOCAB

Modes        == {"batch_decode", "solo_verify", "solo_spec", "prefill_narrow", "prefill_wide"}
SoloModes    == {"solo_verify", "solo_spec"}
PrefillModes == {"prefill_narrow", "prefill_wide"}
TreePhases   == {"idle", "walk", "reloc", "done"}

Min(a, b) == IF a <= b THEN a ELSE b
CeilDiv(n, d) == (n + d - 1) \div d

(* ---------------- Canonical TREE2 (8 nodes, distinct-child) ---------------- *)
Nodes     == 0..7
MaxK      == 3
\*             r0 a1 a2 a3 b1 b2 c1 d2
TokSeq    == << 0, 1, 1, 1, 2, 1, 3, 2 >>
ParentSeq == << 0, 0, 1, 2, 0, 4, 0, 1 >>
DeltaSeq  == << 0, 1, 2, 3, 1, 2, 1, 2 >>
Tok(r)    == TokSeq[r + 1]
Parent(r) == ParentSeq[r + 1]
Depth(r)  == DeltaSeq[r + 1]
Children(r) == { c \in Nodes : c # 0 /\ Parent(c) = r }
IdSlot    == [i \in Nodes |-> i]
ZeroWin   == [d \in 0..MaxK |-> 0]
ZeroProp  == [d \in 1..MaxK |-> 0]

(* ---------------- Device `gu_eff_live_rows` (Wave 6 guarded form) ----------------
 * `B_NUM_ROWS` may only override the launch row count while the batch meta
 * pointer `B_ROW_META_PTR` is armed; otherwise solo verify/spec rows are exact. *)
GuEffLiveRows(ptr, nrows, rowsU) ==
    IF /\ ptr # 0  \* @SELFTEST_MUTATE_STALE_BNUMROWS@
       /\ nrows > 0
       /\ nrows <= rowsU
    THEN nrows
    ELSE rowsU

VARIABLES
    \* --- A. host window-93 words + device row guard ---
    mode,           \* Modes
    bRowMetaPtr,    \* 0 = disarmed, 1 = armed (non-zero device address)
    bNumRows,       \* B_NUM_ROWS word (0..MAX_ROWS; may be STALE after disarm)
    verifyW,        \* solo verify launch width (rows_u)
    effLiveRows,    \* device gu_eff_live_rows result for the current launch
    \* --- B. TREE2 accept walk + in-place relocation ---
    treePhase,      \* TreePhases
    cur,            \* current tree node of the accept walk
    k,              \* accepted depth 0..MaxK
    winRows,        \* [0..MaxK -> Nodes]: winning tree row per depth
    slot,           \* [Nodes -> Nodes]: tree-node state held at logical position pos0+i
    prop,           \* [1..MaxK -> 0..]: proposal tokens overwritten for host readback
    correction,     \* bonus / correction token (target draw rejected by all children)
    relocD,         \* next relocation depth 1..MaxK+1
    \* --- C. Gumbel seed step / CopyIndexBypass ---
    step,           \* device Gumbel-max RNG step counter (GPU_SPEC_ADVANCE)
    committed,      \* host committed token count (token_step)
    \* --- C. prefill routing ---
    delta,          \* prefill tokens to cover (0 = no prefill in flight)
    covHi,          \* rows [0, covHi) covered so far
    passes,         \* prefill passes issued
    gapFree         \* every pass started exactly at covHi with >= 1 row

hostVars == <<mode, bRowMetaPtr, bNumRows, verifyW, effLiveRows>>
treeVars == <<treePhase, cur, k, winRows, slot, prop, correction, relocD>>
seedVars == <<step, committed>>
preVars  == <<delta, covHi, passes, gapFree>>
vars     == <<hostVars, treeVars, seedVars, preVars>>

Busy == treePhase # "idle" \/ covHi < delta

TreeReset ==
    /\ treePhase'  = "idle"
    /\ cur'        = 0
    /\ k'          = 0
    /\ winRows'    = ZeroWin
    /\ slot'       = IdSlot
    /\ prop'       = ZeroProp
    /\ correction' = 0
    /\ relocD'     = 1

PreReset ==
    /\ delta'   = 0
    /\ covHi'   = 0
    /\ passes'  = 0
    /\ gapFree' = TRUE

(* Gumbel-max step advance: EXACTLY k + 1 draws are consumed per committed
 * round (k accepted rows + 1 correction/bonus row), identical for T = 0 and
 * T > 0 and for CopyIndexBypass vs drafter rounds. When the session token
 * budget is exhausted the slot is retired and re-admitted with a fresh seed. *)
StepAdv(kk, t, byp) == kk + 1   \* independent of T (t) and of bypass (byp)

Advance(kk, t, byp) ==
    /\ IF committed + kk + 1 <= MAX_COMMIT
       THEN /\ step'      = step + StepAdv(kk, t, byp)
            /\ committed' = committed + kk + 1
       ELSE /\ step'      = 0
            /\ committed' = 0

Init ==
    /\ mode        = "batch_decode"
    /\ bRowMetaPtr = 1
    /\ bNumRows    \in 1..MAX_ROWS
    /\ verifyW     = 1
    /\ effLiveRows = GuEffLiveRows(1, bNumRows, bNumRows)
    /\ treePhase   = "idle"
    /\ cur         = 0
    /\ k           = 0
    /\ winRows     = ZeroWin
    /\ slot        = IdSlot
    /\ prop        = ZeroProp
    /\ correction  = 0
    /\ relocD      = 1
    /\ step        = 0
    /\ committed   = 0
    /\ delta       = 0
    /\ covHi       = 0
    /\ passes      = 0
    /\ gapFree     = TRUE

(* ---- A1. Arm `fused_batch_decode` with M = m live rows (B_ROW_META_PTR # 0) ---- *)
ArmBatchDecode ==
    /\ ~Busy
    /\ \E m \in 1..MAX_ROWS :
        /\ mode'        = "batch_decode"
        /\ bRowMetaPtr' = 1
        /\ bNumRows'    = m
        /\ effLiveRows' = GuEffLiveRows(1, m, m)
    /\ PreReset
    /\ UNCHANGED <<verifyW, treeVars, seedVars>>

(* ---- A2. Host disarm into solo verify / solo spec round.
 *       B_ROW_META_PTR is always zeroed; B_NUM_ROWS is either zeroed too (full
 *       disarm) or left STALE from the previous batch launch. ---- *)
DisarmToSolo ==
    /\ ~Busy
    /\ \E sm \in SoloModes, w \in 1..MAX_VERIFY_W, nb \in {0, bNumRows} :
        LET wEff == IF sm = "solo_spec" THEN TREE_W ELSE w IN
        /\ mode'        = sm
        /\ bRowMetaPtr' = 0
        /\ bNumRows'    = nb
        /\ verifyW'     = wEff
        /\ effLiveRows' = GuEffLiveRows(0, nb, wEff)
    /\ PreReset
    /\ UNCHANGED <<treeVars, seedVars>>

(* ---- A3/C. Linear solo verify round (drafter or CopyIndexBypass, T = 0 or T > 0) ---- *)
SoloVerifyRound ==
    /\ mode = "solo_verify"
    /\ ~Busy
    /\ effLiveRows' = GuEffLiveRows(bRowMetaPtr, bNumRows, verifyW)
    /\ \E kk \in 0..(verifyW - 1), t \in {0, 1}, byp \in BOOLEAN : Advance(kk, t, byp)
    /\ UNCHANGED <<mode, bRowMetaPtr, bNumRows, verifyW, treeVars, preVars>>

(* ---- B1. Launch a TREE2 verify round (8 rows, SPEC_FLAG_TREE2_VERIFY) ---- *)
TreeStart ==
    /\ mode = "solo_spec"
    /\ ~Busy
    /\ treePhase'   = "walk"
    /\ effLiveRows' = GuEffLiveRows(bRowMetaPtr, bNumRows, verifyW)
    /\ UNCHANGED <<mode, bRowMetaPtr, bNumRows, verifyW,
                   cur, k, winRows, slot, prop, correction, relocD,
                   seedVars, preVars>>

(* ---- B2. Greedy accept walk: target Gumbel-max draw tgt[cur] = t either
 *       matches exactly one (distinct) child label, or ends the walk with
 *       correction = t. ---- *)
TreeWalk ==
    /\ treePhase = "walk"
    /\ \E t \in VOCAB :
        LET M == { c \in Children(cur) : Tok(c) = t } IN
        IF M = {}
        THEN /\ correction' = t
             /\ treePhase'  = "reloc"
             /\ relocD'     = 1
             /\ UNCHANGED <<cur, k, winRows>>
        ELSE LET c == CHOOSE x \in M : TRUE IN
             /\ cur'     = c
             /\ k'       = k + 1
             /\ winRows' = [winRows EXCEPT ![k + 1] = c]
             /\ UNCHANGED <<correction, treePhase, relocD>>
    /\ UNCHANGED <<slot, prop, hostVars, seedVars, preVars>>

(* ---- B3. Ascending in-place relocation, zero temporary buffer:
 *       slot[pos0 + d] := slot[pos0 + winRows[d]];  prop[d] := tok(winRows[d]) ---- *)
TreeReloc ==
    /\ treePhase = "reloc"
    /\ IF relocD <= k
       THEN /\ slot'   = [slot EXCEPT ![relocD] = slot[winRows[relocD]]]
            /\ prop'   = [prop EXCEPT ![relocD] = Tok(winRows[relocD])]
            /\ relocD' = relocD + 1
            /\ UNCHANGED treePhase
       ELSE /\ treePhase' = "done"
            /\ UNCHANGED <<slot, prop, relocD>>
    /\ UNCHANGED <<cur, k, winRows, correction, hostVars, seedVars, preVars>>

(* ---- B4/C. Host readback of prop[1..k] + correction, GPU_SPEC_ADVANCE ---- *)
TreeCommit ==
    /\ treePhase = "done"
    /\ \E t \in {0, 1}, byp \in BOOLEAN : Advance(k, t, byp)
    /\ TreeReset
    /\ UNCHANGED <<hostVars, preVars>>

(* ---- C1. Route a prefill chunk of `d` tokens (host zeroes window 93 for prefill) ---- *)
EnterPrefill ==
    /\ ~Busy
    /\ \E d \in 1..MAX_DELTA :
        /\ mode'    = IF d <= NARROW_MAX THEN "prefill_narrow" ELSE "prefill_wide"
        /\ delta'   = d
        /\ covHi'   = 0
        /\ passes'  = 0
        /\ gapFree' = TRUE
    /\ bRowMetaPtr' = 0
    /\ bNumRows'    = 0
    /\ verifyW'     = 1
    /\ effLiveRows' = 0
    /\ step'        = 0
    /\ committed'   = 0
    /\ UNCHANGED treeVars

(* ---- C2. One prefill pass: narrow = PRE_W-row tile, wide = WIDE_W_MAX chunk ---- *)
PrefillPass ==
    /\ mode \in PrefillModes
    /\ covHi < delta
    /\ LET W == IF mode = "prefill_narrow" THEN PRE_W ELSE WIDE_W_MAX
           s == passes * W
           l == Min(W, delta - s)
       IN /\ gapFree'     = (gapFree /\ s = covHi /\ l >= 1)
          /\ covHi'       = s + l
          /\ passes'      = passes + 1
          /\ effLiveRows' = IF mode = "prefill_narrow"
                            THEN GuEffLiveRows(bRowMetaPtr, bNumRows, l)
                            ELSE 0
    /\ UNCHANGED <<delta, mode, bRowMetaPtr, bNumRows, verifyW, treeVars, seedVars>>

Next ==
    \/ ArmBatchDecode
    \/ DisarmToSolo
    \/ SoloVerifyRound
    \/ TreeStart
    \/ TreeWalk
    \/ TreeReloc
    \/ TreeCommit
    \/ EnterPrefill
    \/ PrefillPass

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

(* ============================ SAFETY INVARIANTS ============================ *)

TypeOK ==
    /\ mode \in Modes
    /\ bRowMetaPtr \in {0, 1}
    /\ bNumRows \in 0..MAX_ROWS
    /\ verifyW \in 1..MAX_VERIFY_W
    /\ effLiveRows \in 0..MAX_ROWS
    /\ treePhase \in TreePhases
    /\ cur \in Nodes
    /\ k \in 0..MaxK
    /\ winRows \in [0..MaxK -> Nodes]
    /\ slot \in [Nodes -> Nodes]
    /\ prop \in [1..MaxK -> {0} \cup VOCAB]
    /\ correction \in {0} \cup VOCAB
    /\ relocD \in 1..(MaxK + 1)
    /\ step \in 0..MAX_COMMIT
    /\ committed \in 0..MAX_COMMIT
    /\ delta \in 0..MAX_DELTA
    /\ covHi \in 0..MAX_DELTA
    /\ passes \in 0..CeilDiv(MAX_DELTA, PRE_W)
    /\ gapFree \in BOOLEAN

(* A. Solo verify / solo spec launches ALWAYS run exactly verifyW rows: a stale
 *    B_NUM_ROWS left behind by fused_batch_decode can never shrink them. *)
SoloVerifyWidthExact ==
    mode \in SoloModes => effLiveRows = verifyW

(* A. Batch decode keeps its exact M-row override and the host disarm contract. *)
BatchIsolation ==
    /\ mode = "batch_decode" => (bRowMetaPtr # 0 /\ bNumRows \in 1..MAX_ROWS /\ effLiveRows = bNumRows)
    /\ mode # "batch_decode" => bRowMetaPtr = 0
    /\ mode = "solo_spec" => verifyW = TREE_W

(* B. Canonical tree shape: topological order, depth = parent depth + 1. *)
TreeShapeCanonical ==
    /\ Parent(0) = 0 /\ Depth(0) = 0
    /\ \A r \in 1..7 : Parent(r) < r /\ Depth(r) = Depth(Parent(r)) + 1
    /\ \A r \in Nodes : Depth(r) <= MaxK

(* B. Distinct sibling token labels => every target draw matches <= 1 child. *)
TreeDistinctChildren ==
    /\ Tok(1) # Tok(4) /\ Tok(1) # Tok(6) /\ Tok(4) # Tok(6) /\ Tok(2) # Tok(7)
    /\ \A r \in Nodes : \A c1, c2 \in Children(r) : c1 # c2 => Tok(c1) # Tok(c2)
    /\ \A t \in VOCAB : Cardinality({ c \in Children(cur) : Tok(c) = t }) <= 1

(* B. The winning path is a real root path with winRows[d] >= d. *)
WinPathValid ==
    /\ winRows[0] = 0
    /\ cur = winRows[k]
    /\ \A d \in 1..k :
        /\ Parent(winRows[d]) = winRows[d - 1]
        /\ Depth(winRows[d]) = d
        /\ winRows[d] >= d
    /\ \A d \in (k + 1)..MaxK : winRows[d] = 0

(* B. Ascending relocation never overwrites a slot before it is read: every
 *    source still holds its original tree-node state, and nothing moves
 *    before the accept walk has finished. *)
NoOverwriteBeforeRead ==
    /\ treePhase \in {"idle", "walk"} => slot = IdSlot
    /\ treePhase = "reloc" =>
        /\ \A d \in relocD..k : slot[winRows[d]] = winRows[d]
        /\ \A d \in 1..(relocD - 1) : slot[d] = winRows[d] /\ prop[d] = Tok(winRows[d])
        /\ \A i \in Nodes : i = 0 \/ i >= relocD => slot[i] = i

(* B. After relocation, logical positions pos0 + 0..k hold EXACTLY the winning
 *    branch state, prop[1..k] are its tokens, and correction matches no child. *)
WinningBranchStateExact ==
    treePhase = "done" =>
        /\ \A d \in 0..k : slot[d] = winRows[d]
        /\ \A d \in 1..k : prop[d] = Tok(winRows[d])
        /\ \A d \in (k + 1)..MaxK : prop[d] = 0
        /\ correction \in VOCAB
        /\ \A c \in Children(winRows[k]) : Tok(c) # correction

(* C. Gumbel step advances by exactly k + 1 per committed round for every T
 *    and bypass setting, so each committed token consumes one fresh draw. *)
IndependentSeedStep ==
    /\ step = committed
    /\ \A kk \in 0..(MAX_VERIFY_W - 1), t \in {0, 1}, byp \in BOOLEAN : StepAdv(kk, t, byp) = kk + 1

(* C. Narrow (delta <= 256, PRE_W tiles) vs wide routing covers [0, delta)
 *    contiguously with exactly ceil(delta / W) passes. *)
PrefillExactCoverage ==
    /\ covHi <= delta
    /\ (mode \notin PrefillModes) => delta = 0
    /\ (mode \in PrefillModes /\ delta > 0) =>
        /\ gapFree
        /\ (mode = "prefill_narrow" <=> delta <= NARROW_MAX)
        /\ (mode = "prefill_narrow" => covHi = Min(passes * PRE_W, delta))
        /\ (mode = "prefill_narrow" => passes <= CeilDiv(NARROW_MAX, PRE_W))
        /\ (covHi = delta =>
                passes = IF mode = "prefill_narrow"
                         THEN CeilDiv(delta, PRE_W)
                         ELSE CeilDiv(delta, WIDE_W_MAX))

(* ============================ LIVENESS ============================ *)

TreeRoundTerminates == (treePhase = "walk") ~> (treePhase = "idle")

PrefillTerminates == (mode \in PrefillModes /\ covHi < delta) ~> (covHi = delta)

(* C. Action property: a committed TREE2 round advances the Gumbel step by
 *    exactly k + 1 (unless the slot is retired and re-seeded at budget). *)
GumbelStepAdvancesExactly ==
    [][(treePhase = "done" /\ committed + k + 1 <= MAX_COMMIT) => step' = step + k + 1]_vars

=============================================================================

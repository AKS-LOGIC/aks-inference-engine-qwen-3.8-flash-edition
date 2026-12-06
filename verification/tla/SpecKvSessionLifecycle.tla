---------------------- MODULE SpecKvSessionLifecycle ----------------------
(*
 * Track T1 — Formal TLA+ Model of Host-GPU Speculative Decoding, Paged KV-Cache,
 *            PLE 9-Row Conv History Replay, and Multi-Session Slot Lifecycle.
 *
 * Grounded directly in `aks-inference` engine code (anti-circularity #153):
 *   - `crates/engine/src/session_pool.rs` (`SlotId`, `ZeroReceipt::verify_and_mint`
 *       requiring `pos_after == 0`, `prev2_after == [EOS_SENTINEL; 2]`, and
 *       `gdn_state/hist/ple/pos_reset/prev2_eos/kv_scales` cleared before reuse)
 *   - `crates/engine/src/native_engine.rs` (`kv_pages: Vec<u32>`, `d_ple_hist_alt`
 *       double-buffered 9-row PLE FIR conv history snapshot/restore on rollback,
 *       `copy_index.rollback`, `VERIFY_W`, `accepted in 0..W`)
 *   - `crates/engine/src/dflash2_forward.rs` (`d_ctx_k_ring`/`d_ctx_v_ring`
 *       context window synced with committed accepted tokens)
 *   - `crates/engine/src/verify_budget.rs` (speculative verify block width `W`
 *       and acceptance outcomes `0..W`)
 *
 * Models concurrent multi-session admission, paged-KV allocation across page
 * boundaries during speculative verify, partial/zero-accept rollback reclaiming
 * speculative tail pages and replaying PLE conv history from `d_ple_hist_alt`,
 * eviction under VRAM page-pool contention, `ZeroReceipt` retirement, slot reuse,
 * and bounded session drain.
 *)
EXTENDS Integers, FiniteSets, Sequences

CONSTANTS
    SESSIONS,       \* Resident serving slots (e.g., {1, 2})
    PAGES,          \* Physical KV pages in VRAM pool (e.g., {1, 2, 3, 4})
    PAGE_CAP,       \* Tokens per KV page (scaled; e.g., 2 so W=2 crosses pages)
    MAX_W,          \* Max speculative verify block width (e.g., 2)
    MAX_SEQ,        \* Target sequence length per session before completion (e.g., 3)
    MAX_READMITS    \* Bounded slot re-admissions exercising ZeroReceipt reuse (e.g., 1)

ASSUME SESSIONS # {} /\ IsFiniteSet(SESSIONS)
ASSUME PAGES # {} /\ IsFiniteSet(PAGES)
ASSUME PAGE_CAP \in Nat /\ PAGE_CAP >= 1
ASSUME MAX_W \in Nat /\ MAX_W >= 2
ASSUME MAX_SEQ \in Nat /\ MAX_SEQ >= MAX_W
ASSUME MAX_READMITS \in Nat
\* Pool must hold at least one full session's maximum sequence so eviction always unblocks progress.
ASSUME Cardinality(PAGES) * PAGE_CAP >= MAX_SEQ

SessionStates == {"free", "active", "verifying", "dirty", "drained"}

CeilDiv(n, d) == IF n = 0 THEN 0 ELSE ((n - 1) \div d) + 1
Min(a, b) == IF a <= b THEN a ELSE b
Range(seq) == { seq[i] : i \in 1..Len(seq) }

(* All sequences of length k consisting of distinct elements from set S. *)
DistinctSeqs(S, k) ==
    { f \in [1..k -> S] : \A i, j \in 1..k : i # j => f[i] # f[j] }

VARIABLES
    sState,         \* [SESSIONS -> SessionStates]
    zeroed,         \* [SESSIONS -> BOOLEAN]: ZeroReceipt validity bit
    seqPos,         \* [SESSIONS -> 0..MAX_SEQ]: committed KV sequence length
    pages,          \* [SESSIONS -> Seq(PAGES)]: committed KV page table
    specW,          \* [SESSIONS -> 0..MAX_W]: active verify width (0 when not verifying)
    specPages,      \* [SESSIONS -> Seq(PAGES)]: speculative KV page table during verify
    pleCommitted,   \* [SESSIONS -> 0..MAX_SEQ]: committed PLE 9-row conv window head
    pleAlt,         \* [SESSIONS -> 0..MAX_SEQ]: double-buffered `d_ple_hist_alt` snapshot
    pleSpec,        \* [SESSIONS -> 0..MAX_SEQ]: speculative PLE window head during verify
    freePages,      \* SUBSET PAGES: unallocated physical KV pages
    reAdmitsLeft    \* 0..MAX_READMITS: remaining slot re-admissions after ZeroReceipt

vars == <<sState, zeroed, seqPos, pages, specW, specPages,
          pleCommitted, pleAlt, pleSpec, freePages, reAdmitsLeft>>

OwnedSeq(s) ==
    IF sState[s] = "verifying" THEN specPages[s] ELSE pages[s]

OwnedPages(s) == Range(OwnedSeq(s))

RECURSIVE SumOwned(_)
SumOwned(S) ==
    IF S = {} THEN 0
    ELSE LET x == CHOOSE y \in S : TRUE
         IN Cardinality(OwnedPages(x)) + SumOwned(S \ {x})

Init ==
    /\ sState       = [s \in SESSIONS |-> "free"]
    /\ zeroed       = [s \in SESSIONS |-> TRUE]
    /\ seqPos       = [s \in SESSIONS |-> 0]
    /\ pages        = [s \in SESSIONS |-> <<>>]
    /\ specW        = [s \in SESSIONS |-> 0]
    /\ specPages    = [s \in SESSIONS |-> <<>>]
    /\ pleCommitted = [s \in SESSIONS |-> 0]
    /\ pleAlt       = [s \in SESSIONS |-> 0]
    /\ pleSpec      = [s \in SESSIONS |-> 0]
    /\ freePages    = PAGES
    /\ reAdmitsLeft = MAX_READMITS

(* ---- 1. Admit a new session onto a clean `ZeroReceipt`-verified free slot ---- *)
Admit(s) ==
    /\ sState[s] = "free"
    /\ zeroed[s] = TRUE
    /\ sState'       = [sState EXCEPT ![s] = "active"]
    /\ zeroed'       = [zeroed EXCEPT ![s] = FALSE]
    /\ seqPos'       = [seqPos EXCEPT ![s] = 0]
    /\ pages'        = [pages EXCEPT ![s] = <<>>]
    /\ specW'        = [specW EXCEPT ![s] = 0]
    /\ specPages'    = [specPages EXCEPT ![s] = <<>>]
    /\ pleCommitted' = [pleCommitted EXCEPT ![s] = 0]
    /\ pleAlt'       = [pleAlt EXCEPT ![s] = 0]
    /\ pleSpec'      = [pleSpec EXCEPT ![s] = 0]
    /\ UNCHANGED <<freePages, reAdmitsLeft>>

(* ---- 2. Launch speculative verify round of width `w`, allocating tail KV pages & saving `d_ple_hist_alt` ---- *)
LaunchSpecVerify(s) ==
    /\ sState[s] = "active"
    /\ seqPos[s] < MAX_SEQ
    /\ \E w \in 1..Min(MAX_W, MAX_SEQ - seqPos[s]) :
        LET needPgs == CeilDiv(seqPos[s] + w, PAGE_CAP)
            addCnt  == needPgs - Len(pages[s])
        IN
        /\ Cardinality(freePages) >= addCnt
        /\ \E addSeq \in DistinctSeqs(freePages, addCnt) :
            /\ sState'    = [sState EXCEPT ![s] = "verifying"]
            /\ specW'     = [specW EXCEPT ![s] = w]
            /\ specPages' = [specPages EXCEPT ![s] = pages[s] \o addSeq]
            /\ freePages' = freePages \ Range(addSeq)
            \* Double-buffer snapshot (`d_ple_hist_alt`) before speculative conv advance
            /\ pleAlt'    = [pleAlt EXCEPT ![s] = pleCommitted[s]]
            /\ pleSpec'   = [pleSpec EXCEPT ![s] = seqPos[s] + w]
            /\ UNCHANGED <<zeroed, seqPos, pages, pleCommitted, reAdmitsLeft>>

(* ---- 3. Resolve verify round (`draftAcc \in 0..(specW[s]-1)`, `committed = 1 + draftAcc`):
 *       In speculative decoding (`verify_budget.rs`, `native_engine.rs`), a W-row verify block
 *       carries 1 anchor + (W-1) draft proposals; accepting `draftAcc` proposals commits
 *       `1 + draftAcc` tokens (always >= 1 progress), rolls back `specW[s] - committed` rejected
 *       draft rows, reclaims speculative tail KV pages, and replays PLE from `d_ple_hist_alt`. ---- *)
ResolveVerify(s) ==
    /\ sState[s] = "verifying"
    /\ \E draftAcc \in 0..(specW[s] - 1) :
        LET committed == 1 + draftAcc
            newSeq    == seqPos[s] + committed
            keepPgs   == CeilDiv(newSeq, PAGE_CAP)
            keptSeq   == SubSeq(specPages[s], 1, keepPgs)
            tailSeq   == SubSeq(specPages[s], keepPgs + 1, Len(specPages[s]))
            tailPages == Range(tailSeq)
        IN
        /\ sState'       = [sState EXCEPT ![s] = "active"]
        /\ seqPos'       = [seqPos EXCEPT ![s] = newSeq]
        /\ pages'        = [pages EXCEPT ![s] = keptSeq]
        /\ specW'        = [specW EXCEPT ![s] = 0]
        /\ specPages'    = [specPages EXCEPT ![s] = <<>>]
        /\ freePages'    = freePages \cup tailPages  \* @SELFTEST_MUTATE_LEAK_ROLLBACK_PAGE@
        \* Restore clean `d_ple_hist_alt` snapshot and replay exact `committed` accepted rows
        /\ pleCommitted' = [pleCommitted EXCEPT ![s] = pleAlt[s] + committed]
        /\ pleSpec'      = [pleSpec EXCEPT ![s] = 0]
        /\ UNCHANGED <<zeroed, pleAlt, reAdmitsLeft>>

(* ---- 4. Retire completed session (or evict active session under KV page-pool contention) ---- *)
RetireOrEvict(s) ==
    /\ sState[s] = "active"
    /\ (seqPos[s] = MAX_SEQ \/ Cardinality(freePages) < CeilDiv(MAX_W, PAGE_CAP))
    /\ sState'       = [sState EXCEPT ![s] = "dirty"]
    /\ freePages'    = freePages \cup Range(pages[s])
    /\ pages'        = [pages EXCEPT ![s] = <<>>]
    /\ specW'        = [specW EXCEPT ![s] = 0]
    /\ specPages'    = [specPages EXCEPT ![s] = <<>>]
    /\ UNCHANGED <<zeroed, seqPos, pleCommitted, pleAlt, pleSpec, reAdmitsLeft>>

(* ---- 5. Zero retired slot (`ZeroReceipt::verify_and_mint`: pos=0, PLE/GDN/KV cleared) ---- *)
ZeroAndReclaim(s) ==
    /\ sState[s] = "dirty"
    /\ seqPos'       = [seqPos EXCEPT ![s] = 0]
    /\ pleCommitted' = [pleCommitted EXCEPT ![s] = 0]
    /\ pleAlt'       = [pleAlt EXCEPT ![s] = 0]
    /\ pleSpec'      = [pleSpec EXCEPT ![s] = 0]
    /\ zeroed'       = [zeroed EXCEPT ![s] = TRUE]
    /\ IF reAdmitsLeft > 0
       THEN /\ sState'       = [sState EXCEPT ![s] = "free"]
            /\ reAdmitsLeft' = reAdmitsLeft - 1
       ELSE /\ sState'       = [sState EXCEPT ![s] = "drained"]
            /\ reAdmitsLeft' = reAdmitsLeft
    /\ UNCHANGED <<pages, specW, specPages, freePages>>

(* ---- Legal terminal stuttering ONLY once all sessions drained & all pages returned ---- *)
Terminated ==
    /\ \A s \in SESSIONS : sState[s] = "drained"
    /\ UNCHANGED vars

Next ==
    \/ \E s \in SESSIONS : Admit(s)
    \/ \E s \in SESSIONS : LaunchSpecVerify(s)
    \/ \E s \in SESSIONS : ResolveVerify(s)
    \/ \E s \in SESSIONS : RetireOrEvict(s)
    \/ \E s \in SESSIONS : ZeroAndReclaim(s)
    \/ Terminated

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

(* ==================== SAFETY INVARIANTS ==================== *)

TypeOK ==
    /\ sState \in [SESSIONS -> SessionStates]
    /\ zeroed \in [SESSIONS -> BOOLEAN]
    /\ seqPos \in [SESSIONS -> 0..MAX_SEQ]
    /\ \A s \in SESSIONS : pages[s] \in Seq(PAGES) /\ Len(pages[s]) <= Cardinality(PAGES)
    /\ specW \in [SESSIONS -> 0..MAX_W]
    /\ \A s \in SESSIONS : specPages[s] \in Seq(PAGES) /\ Len(specPages[s]) <= Cardinality(PAGES)
    /\ pleCommitted \in [SESSIONS -> 0..MAX_SEQ]
    /\ pleAlt \in [SESSIONS -> 0..MAX_SEQ]
    /\ pleSpec \in [SESSIONS -> 0..MAX_SEQ]
    /\ freePages \subseteq PAGES
    /\ reAdmitsLeft \in 0..MAX_READMITS

(* 1. Exact page conservation: every physical KV page is either free or owned by 1 session (0 leaks). *)
PageConservation ==
    /\ (freePages \cup UNION { OwnedPages(s) : s \in SESSIONS }) = PAGES
    /\ Cardinality(freePages) + SumOwned(SESSIONS) = Cardinality(PAGES)

(* 2. Pairwise disjoint ownership: no two sessions share a KV page, no page is both owned & free, no intra-session dups. *)
DisjointPageOwnership ==
    /\ \A s1, s2 \in SESSIONS : s1 # s2 => OwnedPages(s1) \cap OwnedPages(s2) = {}
    /\ \A s \in SESSIONS : OwnedPages(s) \cap freePages = {}
    /\ \A s \in SESSIONS : Len(OwnedSeq(s)) = Cardinality(OwnedPages(s))

(* 3. No use-after-free & strict `ZeroReceipt` gating before re-admission. *)
NoUseAfterFree ==
    \A s \in SESSIONS :
        /\ (sState[s] \in {"free", "dirty", "drained"} => OwnedPages(s) = {})
        /\ (sState[s] \in {"active", "verifying"} => ~zeroed[s])
        /\ (sState[s] \in {"free", "drained"} =>
                zeroed[s] /\ seqPos[s] = 0 /\ pleCommitted[s] = 0 /\ pleAlt[s] = 0)

(* 4. Speculative verify NEVER mutates committed prefix pages or `d_ple_hist_alt` rollback snapshot. *)
ExactPrefixConservationOnRollback ==
    \A s \in SESSIONS :
        (sState[s] = "verifying") =>
            /\ Len(pages[s]) <= Len(specPages[s])
            /\ SubSeq(specPages[s], 1, Len(pages[s])) = pages[s]
            /\ pleAlt[s] = seqPos[s]

(* 5. PLE 9-row conv ring window head stays exactly synced with committed & speculative positions. *)
PleRingWindowConsistent ==
    \A s \in SESSIONS :
        /\ (sState[s] = "active" => pleCommitted[s] = seqPos[s])
        /\ (sState[s] = "verifying" =>
                pleCommitted[s] = seqPos[s]
                /\ pleAlt[s] = seqPos[s]
                /\ pleSpec[s] = seqPos[s] + specW[s])

(* 6. Committed & speculative KV sequence positions exactly match allocated page-table length. *)
KvSeqPosSyncedWithPages ==
    \A s \in SESSIONS :
        /\ (sState[s] = "active" => Len(pages[s]) = CeilDiv(seqPos[s], PAGE_CAP))
        /\ (sState[s] = "verifying" =>
                Len(pages[s]) = CeilDiv(seqPos[s], PAGE_CAP)
                /\ Len(specPages[s]) = CeilDiv(seqPos[s] + specW[s], PAGE_CAP))

(* ==================== LIVENESS PROPERTY ==================== *)

SessionsEventuallyDrain ==
    <>(\A s \in SESSIONS : sState[s] = "drained" /\ freePages = PAGES)

=============================================================================

#!/usr/bin/env python3
"""Track Z1 (Module 5/5): Wave 6 architecture proofs — BitVec(64)/BitVec(32)/Real.

Theorems (all must be UNSAT = no counterexample exists):

  1. `z3_gu_eff_live_rows_guard`
       Device `gu_eff_live_rows` (`rustgpu/src/kernels/fused_st_moe_gateup.rs` and
       its router/shdown/down twins) guarded on `B_ROW_META_PTR != 0`:
       `b_meta_ptr == 0 => eff_rows == rows_u` for ALL `u64 b_num_rows` (incl. a
       stale `1..=16` left by `fused_batch_decode`), ALL `b_meta_ptr`, `rows_u in
       1..=8`; the armed batch path keeps its exact `b_rows` override.
  2. `z3_tree2_canonical_encoding`
       `TREE2_CANONICAL_MASK = 0x834131110F070301` (byte r = causal ancestor mask
       of node r) and `TREE2_CANONICAL_DELTAS = 0x1040210021213210` (nibble r of
       the low word = position delta of node r, nibble r of the high word = parent
       of node r): reflexivity, parent closure, depth == delta == popcount - 1,
       strict sibling-distinctness check == `{a1#b1, a1#c1, b1#c1, a2#d2}` with at
       most one matching child per target draw.
  3. `z3_tree2_win_rows_alias_free_relocation`
       Over EVERY reachable root path `r_1..r_k` (`k in 0..=3`): `win_row[d] >= d`,
       strictly ascending, ancestor-mask consistent, and the ascending in-place
       relocation `slot[d] := slot[win_row[d]]` (zero temporary buffer) never
       reads an already-overwritten slot and leaves exactly the winning branch.
  4. `z3_tree2_gumbel_marginal_preservation`
       Rational/real probabilities: for every canonical sibling set (sizes 3/2/1/1)
       with distinct labels, the accepted-branch / correction events partition
       probability 1 and the emitted-token law equals `P_target`; the two-level
       joint law of the emitted prefix equals `p(v1) * q(v2 | v1)` (chain rule).
  5. `z3_w94_slot_disjointness`
       `W94_SPEC_MODE_FLAGS = 6066`, `SPEC_FLAG_TREE2_VERIFY = 1 << 8` disjoint from
       flag bits 0..7, `W94_TREE2_PACKED_MASK = 6076`, `W94_TREE2_POS_DELTAS = 6077`
       inside window 94, `< D_DRAFT_OUT = 6080`, `< BLOB_U64 = 6144`, and disjoint
       from the occupied window-94 words `6058..=6075`.
  6. `z3_draft_meta_raw_field_offsets`
       `#[repr(C, align(64))] DraftBatchRowMeta` (128 B, `fused_args.rs`) raw byte
       offsets == C struct field indexing (cross-checked against `ctypes`) for all
       `tok in 0..=16`, `lb in 0..=4`: natural alignment, gap-free packing, row
       disjointness, 2048 B for 16 rows.
  7. `z3_max_m16_tile_split_and_prefill_chunk`
       `[0..m) == [0..8) U [8..m)` bijectively and disjointly for `m in 1..=16`;
       `ceil(delta/16) * 16 >= delta` with disjoint, non-empty 16-row windows for
       `delta in 1..=256` (narrow), and wide routing for `delta > 256`.

`run_negative_selftest()` removes the `B_ROW_META_PTR != 0` guard (the pre-Wave-6
device code) and asserts Z3 returns a concrete SAT counterexample with a stale
`b_num_rows in 1..=16` overriding a solo verify width.
"""

from __future__ import annotations

import ctypes
import glob
import os
import sys
from pathlib import Path
import time
from typing import Any, Callable


def _ensure_z3() -> None:
    try:
        import z3  # noqa: F401
        return
    except ImportError:
        for p in sorted(
            glob.glob(str(Path.home() / ".local/share/formal-tools/venv/lib/python*/site-packages"))
        ):
            if os.path.isdir(p) and p not in sys.path:
                sys.path.insert(0, p)


_ensure_z3()
import z3  # noqa: E402


MODULE_NAME = "prove_wave6_arch"

# ---------------------------------------------------------------------------
# Architecture constants (Wave 6 spec)
# ---------------------------------------------------------------------------
ARG_STRIDE = 64
BLOB_U64 = 96 * ARG_STRIDE                     # 6144
W94_BASE = 94 * ARG_STRIDE                     # 6016
D_DRAFT_OUT_WORD = 95 * ARG_STRIDE             # 6080
W94_SPEC_MODE_FLAGS = W94_BASE + 50            # 6066
W94_TREE2_PACKED_MASK = W94_BASE + 60          # 6076
W94_TREE2_POS_DELTAS = W94_BASE + 61           # 6077
W94_OCCUPIED_LO = W94_BASE + 42                # 6058 (`W94_V_LIVE_ROWS_DEV`)
W94_OCCUPIED_HI = W94_BASE + 59                # 6075 (`W94_DRAFT_MARGIN_TELEM_PTR`)
SPEC_FLAG_TREE2_VERIFY = 1 << 8                # 256
EXISTING_SPEC_FLAG_BITS = 0xFF                 # bits 0..7 (EVICT .. STAGE_TIMER)

TREE2_CANONICAL_MASK = 0x834131110F070301
TREE2_CANONICAL_DELTAS = 0x1040210021213210
TREE2_NODES = 8
TREE2_MAX_K = 3
#                 r0 a1 a2 a3 b1 b2 c1 d2
TREE2_PARENTS = [0, 0, 1, 2, 0, 4, 0, 1]
TREE2_DELTAS = [0, 1, 2, 3, 1, 2, 1, 2]
TREE2_LABEL_IDX = {"a1": 1, "a2": 2, "a3": 3, "b1": 4, "b2": 5, "c1": 6, "d2": 7}

BATCH_MAX_ROWS = 16
VERIFY_W = 8
PRE_W = 16
NARROW_MAX = 256
WIDE_W_MAX = 2048


def _derive_tree2_words() -> tuple[int, int]:
    """Host-side (Python) derivation of the two packed words from the parent map."""
    masks = []
    for r in range(TREE2_NODES):
        m = 1 << r
        p = r
        while p != 0:
            p = TREE2_PARENTS[p]
            m |= 1 << p
        masks.append(m)
    mask_word = sum(m << (8 * r) for r, m in enumerate(masks))
    delta_word = sum(d << (4 * r) for r, d in enumerate(TREE2_DELTAS))
    delta_word |= sum(p << (32 + 4 * r) for r, p in enumerate(TREE2_PARENTS))
    return mask_word, delta_word


def _u64(v: int) -> z3.BitVecNumRef:
    return z3.BitVecVal(v, 64)


def _u32(v: int) -> z3.BitVecNumRef:
    return z3.BitVecVal(v, 32)


def _disjoint(a_lo: z3.BitVecRef, a_hi: z3.BitVecRef, b_lo: z3.BitVecRef, b_hi: z3.BitVecRef) -> z3.BoolRef:
    return z3.Or(z3.ULE(a_hi, b_lo), z3.ULE(b_hi, a_lo))


def _check_unsat(name: str, solver: z3.Solver) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = solver.check()
    dt = time.perf_counter() - t0
    out: dict[str, Any] = {"name": name, "result": str(res), "elapsed_s": dt}
    if res == z3.sat:
        out["model"] = str(solver.model())
    return out


# ---------------------------------------------------------------------------
# 1. Device `gu_eff_live_rows` guarded on `B_ROW_META_PTR != 0`
# ---------------------------------------------------------------------------
def gu_eff_live_rows(b_meta_ptr: z3.BitVecRef, b_num_rows: z3.BitVecRef, rows_u: z3.BitVecRef,
                     skip_guard: bool = False) -> z3.BitVecRef:
    """Wave-6 `gu_eff_live_rows` head: `b_rows = args[5953] as u32` may override
    `rows_u` only while `args[5952] != 0` (`skip_guard=True` = pre-Wave-6 code)."""
    b_rows = z3.Extract(31, 0, b_num_rows)  # `as u32` truncation of the u64 word
    armed = z3.BoolVal(True) if skip_guard else (b_meta_ptr != _u64(0))
    return z3.If(z3.And(armed, b_rows != _u32(0), z3.ULE(b_rows, rows_u)), b_rows, rows_u)


def thm_gu_eff_live_rows_guard(skip_guard: bool = False) -> dict[str, Any]:
    s = z3.Solver()
    ptr = z3.BitVec("b_meta_ptr", 64)
    nrows = z3.BitVec("b_num_rows", 64)
    rows_u = z3.BitVec("rows_u", 32)
    eff = gu_eff_live_rows(ptr, nrows, rows_u, skip_guard)
    b_rows = z3.Extract(31, 0, nrows)

    valid = z3.And(z3.UGE(rows_u, _u32(1)), z3.ULE(rows_u, _u32(VERIFY_W)))
    if skip_guard:
        # Make the counterexample concrete: solo launch with a stale batch word.
        s.add(ptr == _u64(0), z3.UGE(nrows, _u64(1)), z3.ULE(nrows, _u64(BATCH_MAX_ROWS)))

    bad = z3.Or(
        # Solo verify / solo spec: rows are exact regardless of a stale B_NUM_ROWS.
        z3.And(ptr == _u64(0), eff != rows_u),
        # Armed batch decode keeps the exact `b_rows` override.
        z3.And(ptr != _u64(0), b_rows != _u32(0), z3.ULE(b_rows, rows_u), eff != b_rows),
        # Always a legal live-row count in 1..=rows_u.
        z3.ULT(eff, _u32(1)),
        z3.UGT(eff, rows_u),
    )
    s.add(valid, bad)
    return _check_unsat("z3_gu_eff_live_rows_guard", s)


# ---------------------------------------------------------------------------
# Tree2 symbolic decoders over the packed 64-bit words
# ---------------------------------------------------------------------------
_MASK = _u64(TREE2_CANONICAL_MASK)
_DELTAS = _u64(TREE2_CANONICAL_DELTAS)


def t2_mask(r: z3.BitVecRef) -> z3.BitVecRef:
    return z3.LShR(_MASK, r * _u64(8)) & _u64(0xFF)


def t2_delta(r: z3.BitVecRef) -> z3.BitVecRef:
    return z3.LShR(_DELTAS, r * _u64(4)) & _u64(0xF)


def t2_parent(r: z3.BitVecRef) -> z3.BitVecRef:
    return z3.LShR(_DELTAS, r * _u64(4) + _u64(32)) & _u64(0xF)


def _bit(x: z3.BitVecRef, i: z3.BitVecRef) -> z3.BitVecRef:
    return z3.LShR(x, i) & _u64(1)


def _popcount8(x: z3.BitVecRef) -> z3.BitVecRef:
    return sum((z3.LShR(x, _u64(i)) & _u64(1) for i in range(1, 8)), z3.LShR(x, _u64(0)) & _u64(1))


# ---------------------------------------------------------------------------
# 2. Canonical TREE2 encoding
# ---------------------------------------------------------------------------
def thm_tree2_canonical_encoding() -> dict[str, Any]:
    s = z3.Solver()
    r = z3.BitVec("r", 64)
    p = z3.BitVec("p", 64)
    t = z3.BitVec("t", 32)
    tok = [z3.BitVec(f"tok{i}", 32) for i in range(TREE2_NODES)]
    host_mask, host_deltas = _derive_tree2_words()

    bad: list[z3.BoolRef] = [
        # Host derivation of the two packed words == the frozen constants.
        _u64(host_mask) != _MASK,
        _u64(host_deltas) != _DELTAS,
    ]
    # Concrete pins of every decoded field against the canonical tables.
    for i in range(TREE2_NODES):
        bi = _u64(i)
        bad.extend([
            t2_parent(bi) != _u64(TREE2_PARENTS[i]),
            t2_delta(bi) != _u64(TREE2_DELTAS[i]),
        ])

    r_ok = z3.ULT(r, _u64(TREE2_NODES))
    mask_r = t2_mask(r)
    par_r = t2_parent(r)
    one_hot = z3.LShR(_u64(1) << r, _u64(0))
    bad.append(z3.And(r_ok, z3.Or(
        # Reflexivity: node r is in its own causal mask.
        _bit(mask_r, r) != _u64(1),
        # Causal: no later node in the mask (lower-triangular attention).
        (mask_r & ~((one_hot << _u64(1)) - _u64(1))) != _u64(0),
        # Root.
        z3.And(r == _u64(0), z3.Or(mask_r != _u64(1), par_r != _u64(0), t2_delta(r) != _u64(0))),
        # Parent closure: mask(r) = mask(parent(r)) | {r}, parent strictly earlier.
        z3.And(r != _u64(0), z3.Or(
            z3.UGE(par_r, r),
            mask_r != (t2_mask(par_r) | one_hot),
            t2_delta(r) != t2_delta(par_r) + _u64(1),
        )),
        # Depth-to-delta: delta(r) = |ancestors(r)| - 1, bounded by max depth 3.
        t2_delta(r) + _u64(1) != _popcount8(mask_r),
        z3.UGT(t2_delta(r), _u64(TREE2_MAX_K)),
    )))

    # Strict sibling-distinctness check derived from the packed parent nibbles.
    generic = []
    for i in range(1, TREE2_NODES):
        for j in range(i + 1, TREE2_NODES):
            generic.append(z3.Implies(t2_parent(_u64(i)) == t2_parent(_u64(j)), tok[i] != tok[j]))
    generic_ok = z3.And(*generic)
    L = {name: tok[idx] for name, idx in TREE2_LABEL_IDX.items()}
    explicit_ok = z3.And(L["a1"] != L["b1"], L["a1"] != L["c1"], L["b1"] != L["c1"], L["a2"] != L["d2"])
    bad.append(generic_ok != explicit_ok)

    # Under the check, every parent p and target draw t match at most one child.
    match_cnt = sum(
        (z3.If(z3.And(t2_parent(_u64(c)) == p, tok[c] == t), _u32(1), _u32(0)) for c in range(2, TREE2_NODES)),
        z3.If(z3.And(t2_parent(_u64(1)) == p, tok[1] == t), _u32(1), _u32(0)),
    )
    bad.append(z3.And(generic_ok, z3.ULT(p, _u64(TREE2_NODES)), z3.UGT(match_cnt, _u32(1))))

    s.add(z3.Or(*bad))
    return _check_unsat("z3_tree2_canonical_encoding", s)


# ---------------------------------------------------------------------------
# 3. win_row[d] >= d on every reachable path + alias-free ascending relocation
# ---------------------------------------------------------------------------
def thm_tree2_win_rows_alias_free_relocation() -> dict[str, Any]:
    s = z3.Solver()
    k = z3.BitVec("k", 64)
    rr = [_u64(0)] + [z3.BitVec(f"r{d}", 64) for d in range(1, TREE2_MAX_K + 1)]

    def on(d: int) -> z3.BoolRef:
        return z3.ULE(_u64(d), k)

    valid = [z3.ULE(k, _u64(TREE2_MAX_K))]
    for d in range(1, TREE2_MAX_K + 1):
        valid.append(z3.Implies(on(d), z3.And(
            z3.UGE(rr[d], _u64(1)), z3.ULT(rr[d], _u64(TREE2_NODES)),
            t2_parent(rr[d]) == rr[d - 1],
        )))

    bad: list[z3.BoolRef] = []
    for d in range(1, TREE2_MAX_K + 1):
        conds = [
            z3.ULT(rr[d], _u64(d)),                       # win_row[d] >= d
            t2_delta(rr[d]) != _u64(d),                   # depth == position delta
            z3.ULE(rr[d], rr[d - 1]),                     # strictly ascending
        ]
        for e in range(d):                                # every ancestor in the mask
            conds.append(_bit(t2_mask(rr[d]), rr[e]) != _u64(1))
        for e in range(1, d):                             # source never overwritten earlier
            conds.append(rr[d] == _u64(e))
        bad.append(z3.And(on(d), z3.Or(*conds)))

    # No reachable depth-4 node (k is at most 3).
    r4 = z3.BitVec("r4", 64)
    bad.append(z3.And(z3.ULT(r4, _u64(TREE2_NODES)), z3.UGT(t2_delta(r4), _u64(TREE2_MAX_K))))

    # Executable ascending in-place relocation on an identity-initialised slot array.
    i = z3.BitVec("i", 64)
    slot = z3.Lambda([i], i)
    for d in range(1, TREE2_MAX_K + 1):
        slot = z3.If(on(d), z3.Store(slot, _u64(d), z3.Select(slot, rr[d])), slot)
    for d in range(0, TREE2_MAX_K + 1):
        bad.append(z3.And(on(d), z3.Select(slot, _u64(d)) != rr[d]))

    s.add(*valid)
    s.add(z3.Or(*bad))
    return _check_unsat("z3_tree2_win_rows_alias_free_relocation", s)


# ---------------------------------------------------------------------------
# 4. Discrete Gumbel-tree marginal preservation (rational probabilities)
# ---------------------------------------------------------------------------
_V = 4  # symbolic vocabulary size (labels range over it)


def _pick(probs: list[z3.ArithRef], lab: z3.ArithRef) -> z3.ArithRef:
    out: z3.ArithRef = probs[_V - 1]
    for v in range(_V - 2, -1, -1):
        out = z3.If(lab == v, probs[v], out)
    return out


def _dist(prefix: str) -> tuple[list[z3.ArithRef], list[z3.BoolRef]]:
    ps = [z3.Real(f"{prefix}_{v}") for v in range(_V)]
    return ps, [*(x >= 0 for x in ps), z3.Sum(ps) == 1]


def thm_tree2_gumbel_marginal_preservation(allow_dup_siblings: bool = False) -> dict[str, Any]:
    s = z3.Solver()
    children = {r: [c for c in range(1, TREE2_NODES) if TREE2_PARENTS[c] == r] for r in range(TREE2_NODES)}
    lab = {c: z3.Int(f"lab{c}") for c in range(1, TREE2_NODES)}
    for c in lab:
        s.add(lab[c] >= 0, lab[c] < _V)
    if not allow_dup_siblings:
        for sib in children.values():
            for a in range(len(sib)):
                for b in range(a + 1, len(sib)):
                    s.add(lab[sib[a]] != lab[sib[b]])

    bad: list[z3.BoolRef] = []

    def emit_law(probs: list[z3.ArithRef], sib: list[int], v: int) -> z3.ArithRef:
        """P(emitted token == v) at a node with children `sib`: accept child c with
        prob P(x == lab[c]) (emit lab[c]), else correction x (emit x)."""
        acc = [z3.If(lab[c] == v, _pick(probs, lab[c]), z3.RealVal(0)) for c in sib]
        rej = z3.If(z3.And(*[lab[c] != v for c in sib]), probs[v], z3.RealVal(0)) if sib else probs[v]
        return z3.Sum(acc + [rej]) if acc else rej

    # (a) Single-level lemma for every canonical sibling set (sizes 3, 2, 1, 1).
    for r, sib in children.items():
        if not sib:
            continue
        probs, ok = _dist(f"p_node{r}")
        s.add(*ok)
        part = z3.Sum([_pick(probs, lab[c]) for c in sib] +
                      [z3.If(z3.And(*[lab[c] != v for c in sib]), probs[v], z3.RealVal(0)) for v in range(_V)])
        bad.append(part != 1)
        for v in range(_V):
            bad.append(emit_law(probs, sib, v) != probs[v])

    # (b) Two-level law through the root sibling set. Given the first emitted token
    #     v1 (accepted root child c with lab[c] == v1, or correction v1), the second
    #     emitted token has law q(. | v1): via the depth-2 walk at c, or via the next
    #     round's fresh draw after a correction. Exactly one route applies (distinct
    #     siblings), so the joint law is P(v1, v2) = p(v1) * q(v2 | v1) (chain rule;
    #     stated linearly per v1 so the proof stays in linear real arithmetic).
    q = []
    for v1 in range(_V):
        qv, okq = _dist(f"q_{v1}")
        s.add(*okq)
        q.append(qv)
    root_sib = children[0]
    for v1 in range(_V):
        routes = [lab[c] == v1 for c in root_sib] + [z3.And(*[lab[c] != v1 for c in root_sib])]
        bad.append(z3.Sum([z3.If(rt, z3.IntVal(1), z3.IntVal(0)) for rt in routes]) != 1)
        row_total = []
        for v2 in range(_V):
            terms = [z3.If(lab[c] == v1, emit_law(q[v1], children[c], v2), z3.RealVal(0)) for c in root_sib]
            terms.append(z3.If(routes[-1], q[v1][v2], z3.RealVal(0)))
            cond = z3.Sum(terms)
            row_total.append(cond)
            bad.append(cond != q[v1][v2])
        bad.append(z3.Sum(row_total) != 1)

    s.add(z3.Or(*bad))
    return _check_unsat("z3_tree2_gumbel_marginal_preservation", s)


# ---------------------------------------------------------------------------
# 5. Window-94 slot + flag disjointness
# ---------------------------------------------------------------------------
def thm_w94_slot_disjointness() -> dict[str, Any]:
    s = z3.Solver()
    flags = z3.BitVec("existing_flags", 64)
    b = z3.BitVec("flag_bit", 64)
    occ = z3.BitVec("occupied_word", 64)

    mode = _u64(W94_SPEC_MODE_FLAGS)
    tree2 = _u64(SPEC_FLAG_TREE2_VERIFY)
    pmask = _u64(W94_TREE2_PACKED_MASK)
    pdel = _u64(W94_TREE2_POS_DELTAS)
    new_words = [pmask, pdel]

    bad: list[z3.BoolRef] = [
        mode != _u64(94 * 64 + 50),
        mode != _u64(6066),
        tree2 != (_u64(1) << _u64(8)),
        (tree2 & _u64(EXISTING_SPEC_FLAG_BITS)) != _u64(0),
        pmask != _u64(6076),
        pdel != _u64(6077),
        pmask == pdel,
        _u64(D_DRAFT_OUT_WORD) != _u64(95 * 64),
        _u64(BLOB_U64) != _u64(6144),
    ]
    for w in new_words:
        bad.extend([
            z3.ULT(w, _u64(W94_BASE)),                   # inside window 94
            z3.UGE(w, _u64(D_DRAFT_OUT_WORD)),           # strictly below D_DRAFT_OUT
            z3.UGE(w, _u64(BLOB_U64)),                   # strictly inside the blob
            w == mode,                                   # never aliases the flags word
            z3.UGT(w * _u64(8) + _u64(8), _u64(D_DRAFT_OUT_WORD * 8)),  # byte extent
            z3.And(z3.UGE(occ, _u64(W94_OCCUPIED_LO)), z3.ULE(occ, _u64(W94_OCCUPIED_HI)), occ == w),
        ])
    # Any combination of the existing flag bits 0..7 coexists with TREE2.
    sub = z3.And((flags & ~_u64(EXISTING_SPEC_FLAG_BITS)) == _u64(0))
    bad.extend([
        z3.And(sub, ((flags | tree2) & _u64(EXISTING_SPEC_FLAG_BITS)) != flags),
        z3.And(sub, ((flags | tree2) & tree2) == _u64(0)),
        z3.And(sub, (flags & tree2) != _u64(0)),
        z3.And(z3.ULT(b, _u64(8)), ((_u64(1) << b) & tree2) != _u64(0)),
    ])
    s.add(z3.Or(*bad))
    return _check_unsat("z3_w94_slot_disjointness", s)


# ---------------------------------------------------------------------------
# 6. `DraftBatchRowMeta` raw field offsets vs C struct indexing
# ---------------------------------------------------------------------------
class _CDraftBatchRowMeta(ctypes.Structure):
    _fields_ = [
        ("k_ctx_ptrs", ctypes.c_uint64 * 5),
        ("v_ctx_ptrs", ctypes.c_uint64 * 5),
        ("ctx_pos_base", ctypes.c_int64),
        ("blk_pos_base", ctypes.c_int64),
        ("n_ctx", ctypes.c_uint32),
        ("ring_tail", ctypes.c_uint32),
        ("group_start", ctypes.c_uint16),
        ("group_len", ctypes.c_uint16),
        ("local_tok", ctypes.c_uint16),
        ("session_idx", ctypes.c_uint16),
        ("rng_seed", ctypes.c_uint32),
        ("step_idx", ctypes.c_uint32),
        ("temp_bits", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


# (name, Rust `offset_of!` from `crates/engine/src/fused_args.rs`, elem size, count)
DRAFT_META_FIELDS: list[tuple[str, int, int, int]] = [
    ("k_ctx_ptrs", 0x00, 8, 5),
    ("v_ctx_ptrs", 0x28, 8, 5),
    ("ctx_pos_base", 0x50, 8, 1),
    ("blk_pos_base", 0x58, 8, 1),
    ("n_ctx", 0x60, 4, 1),
    ("ring_tail", 0x64, 4, 1),
    ("group_start", 0x68, 2, 1),
    ("group_len", 0x6A, 2, 1),
    ("local_tok", 0x6C, 2, 1),
    ("session_idx", 0x6E, 2, 1),
    ("rng_seed", 0x70, 4, 1),
    ("step_idx", 0x74, 4, 1),
    ("temp_bits", 0x78, 4, 1),
    ("flags", 0x7C, 4, 1),
]
DRAFT_META_BYTES = 128


def thm_draft_meta_raw_field_offsets() -> dict[str, Any]:
    s = z3.Solver()
    base = z3.BitVec("meta_base", 64)
    tok = z3.BitVec("tok", 64)
    tok2 = z3.BitVec("tok2", 64)
    lb = z3.BitVec("lb", 64)
    row = _u64(DRAFT_META_BYTES)

    valid = z3.And(
        (base & _u64(63)) == _u64(0),                                   # align(64)
        z3.BVAddNoOverflow(base, _u64(17 * DRAFT_META_BYTES), False),  # no u64 wrap
        z3.ULE(tok, _u64(16)), z3.ULE(tok2, _u64(16)),
        z3.ULE(lb, _u64(4)),
    )

    bad: list[z3.BoolRef] = [
        _u64(ctypes.sizeof(_CDraftBatchRowMeta)) != row,
        _u64(16 * DRAFT_META_BYTES) != _u64(2048),
    ]
    prev_end = 0
    for name, off, size, count in DRAFT_META_FIELDS:
        c_off = getattr(_CDraftBatchRowMeta, name).offset
        bad.append(_u64(c_off) != _u64(off))                            # Rust == C layout
        bad.append(_u64(off) != _u64(prev_end))                         # gap-free packing
        prev_end = off + size * count
        idx = lb if count > 1 else _u64(0)
        raw = base + tok * row + _u64(off) + idx * _u64(size)          # raw byte arithmetic
        per_row = DRAFT_META_BYTES // size
        c_index = tok * _u64(per_row) + _u64(off // size) + idx        # typed C indexing
        bad.extend([
            raw != base + c_index * _u64(size),
            (raw & _u64(size - 1)) != _u64(0),                         # natural alignment
            z3.UGT(_u64(off) + idx * _u64(size) + _u64(size), row),    # inside the row
        ])
        if count > 1:
            # Array element lb never spills into the next field.
            bad.append(z3.UGT(_u64(off) + lb * _u64(size) + _u64(size), _u64(off + size * count)))
    bad.append(_u64(prev_end) != row)                                   # tail ends at 128 B

    # Row disjointness and 16-row array bound.
    r1_lo = base + tok * row
    r2_lo = base + tok2 * row
    bad.append(z3.And(tok != tok2, z3.Not(_disjoint(r1_lo, r1_lo + row, r2_lo, r2_lo + row))))
    bad.append(z3.And(z3.ULT(tok, _u64(16)), z3.UGT(r1_lo + row, base + _u64(2048))))

    s.add(valid, z3.Or(*bad))
    return _check_unsat("z3_draft_meta_raw_field_offsets", s)


# ---------------------------------------------------------------------------
# 7. M <= 16 tile split + narrow prefill chunking
# ---------------------------------------------------------------------------
def thm_max_m16_tile_split_and_prefill_chunk() -> dict[str, Any]:
    s = z3.Solver()
    m = z3.BitVec("m", 32)
    i = z3.BitVec("i", 32)
    delta = z3.BitVec("delta", 32)
    j1, j2 = z3.BitVecs("j1 j2", 32)
    dw = z3.BitVec("delta_wide", 32)
    x = z3.BitVec("x", 32)

    valid = z3.And(
        z3.UGE(m, _u32(1)), z3.ULE(m, _u32(BATCH_MAX_ROWS)),
        z3.ULT(i, _u32(1 << 20)),
        z3.UGE(delta, _u32(1)), z3.ULE(delta, _u32(NARROW_MAX)),
        z3.ULT(j1, _u32(1 << 20)), z3.ULT(j2, _u32(1 << 20)),
        z3.UGT(dw, _u32(NARROW_MAX)), z3.ULE(dw, _u32(1 << 20)),
    )
    bad: list[z3.BoolRef] = []

    # Tile split [0..m) = [0..8) U [8..m).
    in_m = z3.ULT(i, m)
    in_t0 = z3.And(z3.ULT(i, _u32(8)), z3.ULT(i, m))
    in_t1 = z3.And(z3.UGE(i, _u32(8)), z3.ULT(i, m))
    t0_rows = z3.If(z3.ULE(m, _u32(8)), m, _u32(8))
    t1_rows = m - t0_rows
    bad.extend([
        in_m != z3.Or(in_t0, in_t1),
        z3.And(in_t0, in_t1),
        z3.ULT(m, t0_rows),                                   # no u32 underflow
        t0_rows + t1_rows != m,
        z3.UGT(t1_rows, _u32(8)),
        (t1_rows == _u32(0)) != z3.ULE(m, _u32(8)),
        z3.And(in_t1, z3.UGE(i - _u32(8), t1_rows)),          # tile-1 local row in range
        z3.And(in_t0, z3.UGE(i, t0_rows)),                    # tile-0 local row in range
    ])

    # Narrow prefill: passes = ceil(delta / 16), disjoint non-empty 16-row windows.
    passes = z3.LShR(delta + _u32(PRE_W - 1), 4)
    last_len = delta - (passes - _u32(1)) * _u32(PRE_W)
    win = z3.LShR(i, 4)
    bad.extend([
        z3.ULT(passes * _u32(PRE_W), delta),
        z3.UGE((passes - _u32(1)) * _u32(PRE_W), delta),      # no empty trailing pass
        z3.ULT(passes, _u32(1)),
        z3.UGT(passes, _u32(NARROW_MAX // PRE_W)),
        z3.ULT(last_len, _u32(1)), z3.UGT(last_len, _u32(PRE_W)),
        # Row i < delta lies in exactly window i >> 4 < passes.
        z3.And(z3.ULT(i, delta), z3.Or(
            z3.UGE(win, passes),
            z3.UGT(win * _u32(PRE_W), i),
            z3.ULE(win * _u32(PRE_W) + _u32(PRE_W), i),
        )),
        # Distinct windows never overlap.
        z3.And(j1 != j2, z3.Not(_disjoint(j1 * _u32(PRE_W), j1 * _u32(PRE_W) + _u32(PRE_W),
                                          j2 * _u32(PRE_W), j2 * _u32(PRE_W) + _u32(PRE_W)))),
    ])

    # Wide routing (delta > 256): ceil(delta / 2048) chunks of WIDE_W_MAX cover [0, delta).
    wpasses = z3.LShR(dw + _u32(WIDE_W_MAX - 1), 11)
    bad.extend([
        z3.ULT(wpasses * _u32(WIDE_W_MAX), dw),
        z3.UGE((wpasses - _u32(1)) * _u32(WIDE_W_MAX), dw),
        z3.And(z3.ULT(x, dw), z3.UGE(z3.LShR(x, 11), wpasses)),
    ])

    s.add(valid, z3.Or(*bad))
    return _check_unsat("z3_max_m16_tile_split_and_prefill_chunk", s)


THEOREMS: list[Callable[[], dict[str, Any]]] = [
    thm_gu_eff_live_rows_guard,
    thm_tree2_canonical_encoding,
    thm_tree2_win_rows_alias_free_relocation,
    thm_tree2_gumbel_marginal_preservation,
    thm_w94_slot_disjointness,
    thm_draft_meta_raw_field_offsets,
    thm_max_m16_tile_split_and_prefill_chunk,
]


def run_proofs() -> list[dict[str, Any]]:
    return [fn() for fn in THEOREMS]


def run_negative_selftest() -> dict[str, Any]:
    """Remove the Wave-6 `B_ROW_META_PTR != 0` guard from `gu_eff_live_rows` and
    assert Z3 finds a concrete stale-`B_NUM_ROWS` counterexample (SAT)."""
    res = thm_gu_eff_live_rows_guard(skip_guard=True)
    return {
        "module": MODULE_NAME,
        "bug": "gu_eff_live_rows without B_ROW_META_PTR != 0 guard (stale B_NUM_ROWS overrides solo verify width)",
        "result": res["result"],
        "counterexample_found": res["result"] == "sat",
        "model": res.get("model", ""),
        "elapsed_s": res["elapsed_s"],
    }


# Interface aliases.
run_all = run_proofs
run_selftest = run_negative_selftest


def main() -> int:
    results = run_proofs()
    ok = all(r["result"] == "unsat" for r in results)
    for r in results:
        print(f"[{MODULE_NAME}] {r['name']}: {r['result'].upper()} ({r['elapsed_s']*1000:.1f} ms)")
        if r.get("model"):
            print(f"    model: {r['model']}")
    st = run_negative_selftest()
    print(f"[{MODULE_NAME}] selftest: {st['result'].upper()} ({st['model']})")
    return 0 if ok and st["counterexample_found"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

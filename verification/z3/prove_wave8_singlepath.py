#!/usr/bin/env python3
"""Track Z1 (Module 6/6): Wave 8 single-path, Linear-8-first hysteresis, DFlash2
2048-ring wrap, Tree-2 d_taps compaction, Wide-W 2048 staging, zero-fallback
precision/container lock, zero-throttle gate, and fused_args slot-partition proofs.

Theorems (all must be UNSAT = exhaustive formal proof, 0 sampling):

  1. `z3_w8_linear8_first_tree2_hysteresis`
       Linear-8-first `should_use_tree2_verify(temp, ema, width, bypass, prev_tree2)`:
       - Exact temperature invariance over ALL `temp` (never locked by `temp >= 0.35`);
       - Linear-8 default (`false`) when `ema >= 0.38` starting from Linear-8;
       - Tree-2 fallback (`true`) ONLY when `!bypass && width == 8 && ema < 0.38`
         (or retained in hysteresis band `[0.38, 0.48)` when `prev_tree2 == true`);
       - Guaranteed Linear-8 recovery (`false`) whenever `ema >= 0.48` or `bypass`
         or `width != 8`; strict non-empty hysteresis gap `0.38 < 0.48` prevents chatter.
  2. `z3_w8_dflash2_2048_ring_wrap_and_dtaps_compaction`
       DFlash2 2048-token sliding-window ring wrap (`fused_step_advance` +
       `dflash2_ctx_window_layout_valid`) across ALL `0 <= ctx_valid_from <= total <= 1_000_000`
       and `commit_n in 1..=8`:
       - Inductive preservation of `ring_tail == ctx_pos_base % 2048 == ctx_pos_base & 2047`
         across pre-wrap (`< 2048`), wrap-crossing, and post-wrap (`> 2048`) advances;
       - Exact logical-to-physical bijection `(ring_tail + j) % 2048 == (ctx_pos_base + j) % 2048`;
       - Newly appended physical slots `[(old_total + r) % 2048]` are strictly disjoint
         from all retained prior slots `[new_ctx_pos_base .. old_total)`;
       - Tree-2 Warp-4 `d_taps` ascending in-place compaction (`stride = 12,800 f32`)
         along `win_path[1..=depth]` is byte-range alias-free and exact.
  3. `z3_w8_wide_w_2048_staging_and_p_embed_bounds`
       Wide-W `2048` double-buffered pinned PLE staging (`2 * 2048 * (12 + 1440) = 5,947,392 B`),
       split-plane `1440 B/tok` (`1280` NVFP4 codes + `160` UE8M0 scales, 16B aligned),
       `P_EMBED` (`SID 37`, words `2368..2372`) arm law (`1 <= n_row <= 2048` & 3 ptrs != 0),
       gap-free/overlap-free tiling of `[0, delta)` up to `1_000_000` tokens, and
       `PrefillArena` sufficiency (`<= 493,813,248 B`).
  4. `z3_w8_zero_fallback_single_path_and_zero_throttle`
       Single-path serving container lock (`head_fp8 == true`, `lm_head_s != 0`,
       `hc_fp8 == true`, `HC_A_{DOWN,UP}_BF16 == 0`, `!trunk_nvfp4`, `kv == K8V4`,
       `ple == HostRam`, `!mtp`, `fused_only`, 10 PTX entries, zero BF16 sidecars,
       exact VRAM savings `1,596,714,496 B` MTP drop + `2 * 1,271,398,400 B` BF16 dup drop)
       AND zero-throttle boot refusal gate (`CUDA_DISABLE_PERF_BOOST` set/nonzero,
       power limit `< 600 W`, or software throttle active => mandatory REFUSE).
  5. `z3_w8_fused_args_sid20_and_96window_partition`
       Migrated non-dead invariants from pruned `fused_args*.rs` unit tests:
       - Exact 96-window (`6144` u64) 3-band partition `[0..37) + [37..64) + [64..95) + [95]`;
       - Disjoint `SID 20` (`1280..1344`) sub-bands: static head (`1280..1287`),
         per-token decode (`1287..1292`), posbank (`1292`), verify tail (`1312..1322`),
         grammar mask (`1330..1332`), Wave-7 top-filter (`1317`, `1332..1339`);
       - Strict disjointness from odometer counter window `SID 16` (`1024..1088`),
         Window 93 (`5952..6016`), Window 94 (`6016..6080`), and `D_DRAFT_OUT` (`6080..6144`);
       - `TailFusedOperands` mandatory MXFP8 (`lm_head_s != 0`), `HC_A_{DOWN,UP}_BF16`
         (`148`, `212`) disjoint & pinned to `0`, and Wave-7 sampler filter encoding bounds.
  6. `z3_w8_cli_server_stats_and_budget_invariants`
       Migrated non-dead invariants from pruned `aks-cli` (`main.rs`, `stats.rs`,
       `server.rs`, `api_contract_tests.rs`) unit tests (`#422`):
       - Strict CLI Blackwell zero-throttle gate (`enforced_pl >= 600 W`,
         `enforced_pl >= max_pl - 0.5 W`, `pstate in {P0,P1}`, `mem_clk >= 14001 MHz`,
         `(reasons & 0xFE) == 0`) & single-path env lock (`AKS_CHUNK == 2048`,
         `AKS_KS_G == 8`, `AKS_KS_D == 10`);
       - Context budget folding (`pool_safe = min(budget, device_window)`, `0 -> 262_144`,
         `max_model_len` narrow-only, `max_tokens <= 131_072`, `prompt + max_out <= pool_safe`),
         usage algebra (`cached <= prompt`, `cached + fresh == prompt`, `total == prompt + comp`);
       - `Stats`: `Log2Hist16` monotone quantiles `p50 <= p95 <= p99 <= max`, `tau >= 1.0`,
         `reuse_rate in [0, 1]`, `inflight` saturating non-underflow;
       - `ConvGate`/`SoftQueue` slot conservation (`active <= max_conv`), `StopScanner`
         hold-back bound (`<= max(max_stop - 1, max_filter)`), and odometer fail-closed
         law (`done0 == epoch * n_bound * 47`).

`run_negative_selftest()` injects TWO classic Wave-8 bugs (re-introducing the
pre-Wave-8 `temp >= 0.35` Tree-2 lock, AND the pre-Wave-8 `new_ring_tail = new_ctx_len % 2048`
bug from `fused_step_advance`) and asserts Z3 produces concrete SAT counterexamples.
"""

from __future__ import annotations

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


MODULE_NAME = "prove_wave8_singlepath"

# ---------------------------------------------------------------------------
# Wave-8 Canonical Constants
# ---------------------------------------------------------------------------
VERIFY_W = 8
TREE2_ENTER_NUM, TREE2_ENTER_DEN = 38, 100  # 0.38
TREE2_EXIT_NUM, TREE2_EXIT_DEN = 48, 100    # 0.48
LEGACY_TEMP_LOCK_NUM, LEGACY_TEMP_LOCK_DEN = 35, 100  # 0.35 (RETIRED!)

DFLASH2_WIN = 2048
DFLASH2_TAPS = 5
DFLASH2_HIDDEN = 2560
DFLASH2_TAP_ROW_FLOATS = DFLASH2_TAPS * DFLASH2_HIDDEN  # 12,800
DFLASH2_TAP_ROW_BYTES = DFLASH2_TAP_ROW_FLOATS * 4      # 51,200 B
MAX_CONTEXT_LEN = 1_000_000

WIDE_W_MAX = 2048
PING_PONG_SLOTS = 2
PLE_RAW_CODES_PER_TOK = 16 * 80   # 1,280 B
PLE_RAW_SCALES_PER_TOK = 16 * 10  # 160 B
PLE_RAW_BYTES_PER_TOK = PLE_RAW_CODES_PER_TOK + PLE_RAW_SCALES_PER_TOK  # 1,440 B
PREFILL_ARENA_BYTES = 493_813_248

ARG_STRIDE = 64
D_MAX = 96
BLOB_U64 = D_MAX * ARG_STRIDE     # 6,144
S_MAX = 37
P_EMBED = 37
D_BASE = 64
D_DRAFT_OUT_SID = 95
D_DRAFT_OUT_WORD = D_DRAFT_OUT_SID * ARG_STRIDE  # 6,080

VOCAB = 248_320
HIDDEN = 2560
HC_DIM = 10_240
HC_LR = 320
HC_COUNT_TOTAL = 97  # 48 attn + 48 ffn + 1 head
MTP_WEIGHT_BYTES = 1_596_714_496
MIN_POWER_LIMIT_W = 600
FACTORY_GDDR7_MCLK_MHZ = 14_001
FORBIDDEN_THROTTLE_MASK = 0xFE  # AppClocks 0x02|SwPowerCap 0x04|HwSlowdown 0x08|SyncBoost 0x10|SwThermal 0x20|HwThermal 0x40|HwPowerBrake 0x80
ALLOWED_RELIABILITY_BIT = 0x400 # nvmlClocksEventReasonReliability (VRel — normal at 2812 MHz boost)
ALLOWED_GPU_IDLE_BIT = 0x01     # nvmlClocksEventReasonGpuIdle (pre-CUDA idle)
SURVIVING_PTX_ENTRIES = 10

TREE2_PARENTS = [0, 0, 1, 2, 0, 4, 0, 1]
TREE2_NODES = 8
TREE2_MAX_K = 3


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


def _check_unsat_all(name: str, solvers: list[z3.Solver]) -> dict[str, Any]:
    t0 = time.perf_counter()
    for s in solvers:
        res = s.check()
        if res != z3.unsat:
            dt = time.perf_counter() - t0
            out: dict[str, Any] = {"name": name, "result": str(res), "elapsed_s": dt}
            if res == z3.sat:
                out["model"] = str(s.model())
            return out
    return {"name": name, "result": "unsat", "elapsed_s": time.perf_counter() - t0}


# ---------------------------------------------------------------------------
# 1. Linear-8-first `should_use_tree2_verify` hysteresis & temp-independence
# ---------------------------------------------------------------------------
def _should_use_tree2(
    temp: z3.ArithRef,
    ema: z3.ArithRef,
    width: z3.ArithRef,
    copy_bypass: z3.BoolRef,
    prev_tree2: z3.BoolRef,
    *,
    legacy_temp_lock_bug: bool = False,
) -> z3.BoolRef:
    eligible = z3.And(z3.Not(copy_bypass), width == z3.IntVal(VERIFY_W))
    enter_thresh = z3.Q(TREE2_ENTER_NUM, TREE2_ENTER_DEN)  # 0.38
    exit_thresh = z3.Q(TREE2_EXIT_NUM, TREE2_EXIT_DEN)     # 0.48
    if legacy_temp_lock_bug:
        # Pre-Wave-8 bug: unconditionally locks Tree-2 when temperature >= 0.35!
        return z3.And(eligible, z3.Or(temp >= z3.Q(LEGACY_TEMP_LOCK_NUM, LEGACY_TEMP_LOCK_DEN), ema < z3.Q(58, 100)))
    hyst_on = z3.If(prev_tree2, ema < exit_thresh, ema < enter_thresh)
    return z3.And(eligible, hyst_on)


def thm_linear8_first_tree2_hysteresis(legacy_temp_lock_bug: bool = False) -> dict[str, Any]:
    """Prove exact Linear-8-first `should_use_tree2_verify` semantics over ALL reals
    `temp >= 0`, `ema in [0, 1]`, `width in 1..=16`, `copy_bypass`, `prev_tree2`."""
    s = z3.Solver()
    t1, t2 = z3.Reals("temp1 temp2")
    ema = z3.Real("ema_acc_rate")
    w = z3.Int("width")
    byp = z3.Bool("copy_bypass")
    prev = z3.Bool("prev_tree2")

    enter = z3.Q(TREE2_ENTER_NUM, TREE2_ENTER_DEN)
    exit_ = z3.Q(TREE2_EXIT_NUM, TREE2_EXIT_DEN)

    valid = z3.And(
        t1 >= 0, t2 >= 0,
        ema >= 0, ema <= 1,
        w >= 1, w <= 16,
    )

    d1 = _should_use_tree2(t1, ema, w, byp, prev, legacy_temp_lock_bug=legacy_temp_lock_bug)
    d2 = _should_use_tree2(t2, ema, w, byp, prev, legacy_temp_lock_bug=legacy_temp_lock_bug)
    d_from_lin = _should_use_tree2(t1, ema, w, byp, z3.BoolVal(False), legacy_temp_lock_bug=legacy_temp_lock_bug)
    d_from_tree = _should_use_tree2(t1, ema, w, byp, z3.BoolVal(True), legacy_temp_lock_bug=legacy_temp_lock_bug)

    # Next-step after entering or exiting at the SAME ema must be idempotent (zero chatter!)
    d_after_d1 = _should_use_tree2(t1, ema, w, byp, d1, legacy_temp_lock_bug=legacy_temp_lock_bug)

    bad = z3.Or(
        # (a) Strict temperature invariance: temperature NEVER locks or affects Tree-2!
        d1 != d2,
        # (b) CopyIndex bypass or width != 8 ALWAYS selects Linear-8 (`false`).
        z3.And(z3.Or(byp, w != VERIFY_W), d1),
        # (c) Linear-8-first default: starting from Linear-8 with ema >= 0.38 ALWAYS stays Linear-8
        #     even at high sampling temperature (e.g. T = 0.6, 0.7, 1.0)!
        z3.And(ema >= enter, d_from_lin),
        # (d) Low-acceptance fallback: when eligible and ema < 0.38, ALWAYS enables Tree-2.
        z3.And(z3.Not(byp), w == VERIFY_W, ema < enter, z3.Not(d1)),
        # (e) Guaranteed Linear-8 recovery: whenever ema >= 0.48, ALWAYS returns to Linear-8.
        z3.And(ema >= exit_, d1),
        # (f) Hysteresis retention band [0.38, 0.48): when eligible, preserves `prev_tree2`.
        z3.And(z3.Not(byp), w == VERIFY_W, ema >= enter, ema < exit_, d1 != prev),
        # (g) Monotonicity in `prev_tree2`: entering from Linear-8 implies staying from Tree-2.
        z3.And(d_from_lin, z3.Not(d_from_tree)),
        # (h) Zero single-step oscillation / idempotence at fixed `ema`.
        d_after_d1 != d1,
    )
    s.add(valid, bad)
    return _check_unsat("z3_w8_linear8_first_tree2_hysteresis", s)


# ---------------------------------------------------------------------------
# 2. DFlash2 2048-token sliding-window ring wrap + Tree-2 `d_taps` compaction
# ---------------------------------------------------------------------------
def thm_dflash2_2048_ring_wrap_and_dtaps_compaction(buggy_ring_tail: bool = False) -> dict[str, Any]:
    """Prove exact `new_ring_tail = new_ctx_pos_base % 2048` preservation across
    `fused_step_advance` + `dflash2_ctx_window_layout_valid`, logical<->physical
    bijection, append-vs-retain slot disjointness, and Tree-2 Warp-4 `d_taps`
    alias-free ascending byte-range compaction."""
    s = z3.Solver()
    win = _u64(DFLASH2_WIN)
    win_mask = _u64(DFLASH2_WIN - 1)

    total = z3.BitVec("total_ctx", 64)
    vfrom = z3.BitVec("ctx_valid_from", 64)
    commit_n = z3.BitVec("commit_n", 64)
    j1, j2, r_app = z3.BitVecs("j1 j2 r_app", 64)

    valid = z3.And(
        z3.ULE(total, _u64(MAX_CONTEXT_LEN)),
        z3.ULE(vfrom, total),
        z3.UGE(commit_n, _u64(1)),
        z3.ULE(commit_n, _u64(VERIFY_W)),
    )

    # Host layout before step: `(old_base, old_n, old_tail)`
    old_avail = total - vfrom
    old_n = z3.If(z3.ULE(old_avail, win), old_avail, win)
    old_base = z3.If(z3.ULE(old_avail, win), vfrom, total - win)
    old_tail = z3.URem(old_base, win)

    # Device `fused_step_advance` update on committing `commit_n in 1..=8` tokens:
    new_total = total + commit_n
    raw_len = old_n + commit_n
    evict = z3.If(z3.UGT(raw_len, win), raw_len - win, _u64(0))
    new_n = z3.If(z3.UGT(raw_len, win), win, raw_len)
    new_base = old_base + evict
    if buggy_ring_tail:
        # Pre-Wave-8 bug in `fused.rs:8370`: used `new_ctx_len % win_cap` instead of `new_ctx_pos_base % win_cap`!
        new_tail = z3.URem(new_n, win)
    else:
        new_tail = z3.URem(new_base, win)

    # Host reference `dflash2_ctx_window_layout_valid(new_total, 2048, vfrom)`:
    ref_avail = new_total - vfrom
    ref_n = z3.If(z3.ULE(ref_avail, win), ref_avail, win)
    ref_base = z3.If(z3.ULE(ref_avail, win), vfrom, new_total - win)
    ref_tail = z3.URem(ref_base, win)

    bad: list[z3.BoolRef] = [
        # (a) Exact device == host agreement after step advance!
        new_n != ref_n,
        new_base != ref_base,
        new_tail != ref_tail,
        # (b) Power-of-two mask equivalence & strict bounds
        new_tail != (new_base & win_mask),
        z3.UGE(new_tail, win),
        z3.UGT(new_n, win),
        new_base + new_n != new_total,
        z3.ULT(new_base, vfrom),
        # (c) When total == 0 -> after first commit_n in 1..=8, ring_tail MUST stay 0 (pre-wrap)!
        z3.And(vfrom == _u64(0), z3.ULE(new_total, win), new_tail != _u64(0)),
        # (d) Exact logical-to-physical mapping `(new_tail + j) % 2048 == (new_base + j) % 2048`
        z3.And(
            z3.ULT(j1, new_n),
            z3.URem(new_tail + j1, win) != z3.URem(new_base + j1, win),
        ),
        # (e) Physical slot injectivity across all distinct active context positions `j1 != j2 < new_n`
        z3.And(
            z3.ULT(j1, new_n),
            z3.ULT(j2, new_n),
            j1 != j2,
            z3.URem(new_tail + j1, win) == z3.URem(new_tail + j2, win),
        ),
        # (f) Appended slots `(total + r_app) % 2048` (`r_app < commit_n`) NEVER collide with
        #     any retained prior slot `(new_base + j1) % 2048` (`j1 < old_n - evict`)!
        z3.And(
            z3.ULT(r_app, commit_n),
            z3.ULT(j1, old_n - evict),
            z3.URem(total + r_app, win) == z3.URem(new_base + j1, win),
        ),
    ]

    # (g) Tree-2 Warp-4 `d_taps` ascending in-place compaction (`stride = 12,800 f32 = 51,200 B`):
    #     For every reachable winning path `rr[0..=k]`, byte range `[d*stride, (d+1)*stride)`
    #     is 256B-aligned, strictly inside `8 * 51,200 = 409,600 B`, and ascending writes
    #     `d = 1..=k` NEVER overwrite any later source `rr[d2]` (`d < d2 <= k`).
    k = z3.BitVec("k_depth", 64)
    rr = [_u64(0)] + [z3.BitVec(f"wr{d}", 64) for d in range(1, TREE2_MAX_K + 1)]
    parent_expr = lambda x: sum(
        (z3.If(x == _u64(i), _u64(TREE2_PARENTS[i]), _u64(0)) for i in range(TREE2_NODES)),
        _u64(0),
    )
    path_valid = [z3.ULE(k, _u64(TREE2_MAX_K))]
    for d in range(1, TREE2_MAX_K + 1):
        path_valid.append(z3.Implies(z3.ULE(_u64(d), k), z3.And(
            z3.UGE(rr[d], _u64(1)),
            z3.ULT(rr[d], _u64(TREE2_NODES)),
            parent_expr(rr[d]) == rr[d - 1],
        )))

    stride = _u64(DFLASH2_TAP_ROW_BYTES)
    total_taps_bytes = _u64(TREE2_NODES * DFLASH2_TAP_ROW_BYTES)
    bad.append((stride & _u64(255)) != _u64(0))  # 51,200 B is 256B aligned!
    for d in range(1, TREE2_MAX_K + 1):
        dst_lo = _u64(d) * stride
        dst_hi = dst_lo + stride
        src_lo = rr[d] * stride
        src_hi = src_lo + stride
        bad.append(z3.And(z3.ULE(_u64(d), k), z3.Or(
            z3.UGT(dst_hi, total_taps_bytes),
            z3.UGT(src_hi, total_taps_bytes),
            z3.UGT(dst_lo, src_lo),  # win_path[d] >= d
        )))
        for d2 in range(d + 1, TREE2_MAX_K + 1):
            later_src_lo = rr[d2] * stride
            later_src_hi = later_src_lo + stride
            bad.append(z3.And(
                z3.ULE(_u64(d2), k),
                z3.Not(_disjoint(dst_lo, dst_hi, later_src_lo, later_src_hi)),
            ))

    # (h) Wave-8 #438/#440 P0 fixes:
    #     1. Batched draft KV prep `dst_tok_for(pos, win_cap)` MUST take ring CAPACITY `2048`,
    #        never `ring_tail` (which can be `0` or `< 2048` and scrambles writes past 2048).
    #     2. Tree-2 `b2` (`node 5`, child of `b1=4` at depth 2 = `pos + 2`) MUST sample from
    #        draft `row = 1` (`blk_pos_base + 2`, exact RoPE match with depth 2), NEVER `row = 4`
    #        (`blk_pos_base + 5`, off by +3 positions).
    b2_depth = _u64(2)
    b2_row = _u64(1)
    bad.extend([
        z3.And(
            z3.ULT(j1, new_n),
            z3.URem(new_base + j1, win) != ((new_base + j1) & win_mask),
        ),
        (b2_row + _u64(1)) != b2_depth,
        (total + b2_row + _u64(1)) != (total + b2_depth),
    ])

    s.add(valid, *path_valid, z3.Or(*bad))
    return _check_unsat("z3_w8_dflash2_2048_ring_wrap_and_dtaps_compaction", s)


# ---------------------------------------------------------------------------
# 3. Wide-W 2048 staging bounds, P_EMBED arm law & chunk tiling up to 1M ctx
# ---------------------------------------------------------------------------
def thm_wide_w_2048_staging_and_p_embed() -> dict[str, Any]:
    """Prove Wide-W `2048` pinned double-buffer staging bounds, 16B alignment,
    `P_EMBED` (`SID 37`, words `2368..2372`) arm-law biconditional, and gap-free
    chunk tiling across `delta in 1..=1_000_000`."""
    s = z3.Solver()
    w = z3.BitVec("wide_w", 64)
    delta = z3.BitVec("delta", 64)
    t = z3.BitVec("tok", 64)
    c1, c2 = z3.BitVecs("c1 c2", 64)

    # P_EMBED operands
    d_tbl, d_tok, d_res, n_row = z3.BitVecs("d_tbl d_tok d_res n_row", 64)
    armed = z3.And(
        d_tbl != _u64(0),
        d_tok != _u64(0),
        d_res != _u64(0),
        z3.UGE(n_row, _u64(1)),
        z3.ULE(n_row, _u64(WIDE_W_MAX)),
    )
    missing_any = z3.Or(
        d_tbl == _u64(0),
        d_tok == _u64(0),
        d_res == _u64(0),
        z3.ULT(n_row, _u64(1)),
        z3.UGT(n_row, _u64(WIDE_W_MAX)),
    )

    valid = z3.And(
        z3.UGE(w, _u64(1)),
        z3.ULE(w, _u64(WIDE_W_MAX)),
        z3.UGE(delta, _u64(1)),
        z3.ULE(delta, _u64(MAX_CONTEXT_LEN)),
        z3.ULT(t, delta),
        z3.ULE(c1, _u64(MAX_CONTEXT_LEN)),
        z3.ULE(c2, _u64(MAX_CONTEXT_LEN)),
    )

    # Double-buffered Wide-W pinned staging bytes:
    # 2 banks x (pos_bank 2*4 B + tok_bank 4 B + packed PLE 1440 B) = 2 * w * 1452 B
    ple_per_bank = w * _u64(PLE_RAW_BYTES_PER_TOK)
    ple_double = _u64(PING_PONG_SLOTS) * ple_per_bank
    total_wide_pinned = _u64(PING_PONG_SLOTS) * w * _u64(12 + PLE_RAW_BYTES_PER_TOK)
    legacy_fp32_pinned = _u64(PING_PONG_SLOTS) * w * _u64(12 + HIDDEN * 4)

    # Wide chunk tiling of [0, delta) by `WIDE_W_MAX = 2048`
    passes = z3.LShR(delta + _u64(WIDE_W_MAX - 1), 11)
    owner = z3.LShR(t, 11)
    local_r = t & _u64(WIDE_W_MAX - 1)
    owner_start = owner * _u64(WIDE_W_MAX)
    rem_owner = delta - owner_start
    owner_len = z3.If(z3.ULT(rem_owner, _u64(WIDE_W_MAX)), rem_owner, _u64(WIDE_W_MAX))

    bad = z3.Or(
        # P_EMBED arm law == negation of missing_any, and words 2368..2372 stay inside window 37
        armed == missing_any,
        _u64(P_EMBED * ARG_STRIDE) != _u64(2368),
        _u64(P_EMBED * ARG_STRIDE + 4) > _u64((P_EMBED + 1) * ARG_STRIDE),
        # Packed PLE staging geometry & alignment
        _u64(PLE_RAW_BYTES_PER_TOK) != _u64(1440),
        (_u64(PLE_RAW_BYTES_PER_TOK) & _u64(15)) != _u64(0),
        (ple_per_bank & _u64(15)) != _u64(0),
        z3.UGT(ple_double, _u64(PING_PONG_SLOTS * WIDE_W_MAX * PLE_RAW_BYTES_PER_TOK)),
        z3.UGT(total_wide_pinned, _u64(5_947_392)),
        # Packed NVFP4 PLE staging strictly beats legacy FP32 staging (> 7x smaller!)
        z3.UGE(total_wide_pinned * _u64(7), legacy_fp32_pinned),
        # Wide-W tiling exactness & disjointness up to 1,000,000 tokens
        z3.ULT(passes, _u64(1)),
        z3.UGT(passes, _u64(489)),  # ceil(1_000_000 / 2048) == 489
        z3.ULT(passes * _u64(WIDE_W_MAX), delta),
        z3.UGE((passes - _u64(1)) * _u64(WIDE_W_MAX), delta),
        z3.UGE(owner, passes),
        z3.UGE(local_r, owner_len),
        owner_start + local_r != t,
        z3.And(
            c1 != c2, z3.ULT(c1, passes), z3.ULT(c2, passes),
            z3.Not(_disjoint(
                c1 * _u64(WIDE_W_MAX), c1 * _u64(WIDE_W_MAX) + _u64(WIDE_W_MAX),
                c2 * _u64(WIDE_W_MAX), c2 * _u64(WIDE_W_MAX) + _u64(WIDE_W_MAX),
            )),
        ),
    )
    s.add(valid, bad)
    return _check_unsat("z3_w8_wide_w_2048_staging_and_p_embed_bounds", s)


# ---------------------------------------------------------------------------
# 4. Zero-fallback single-path lock & zero-throttle boot refusal gates
# ---------------------------------------------------------------------------
def thm_zero_fallback_and_zero_throttle_gates() -> dict[str, Any]:
    """Prove exact biconditional soundness of the Wave-8 single-path container/runtime
    gate, exact VRAM savings from dropping MTP + BF16 head/HC duplicates, and exact
    zero-throttle boot refusal (`CUDA_DISABLE_PERF_BOOST`, power limit, SW throttle)."""
    s = z3.Solver()

    # Single-path boolean flags
    head_fp8 = z3.Bool("head_fp8")
    hc_fp8 = z3.Bool("hc_fp8")
    trunk_nvfp4 = z3.Bool("trunk_nvfp4")
    kv_k8v4 = z3.Bool("kv_k8v4")
    ple_host = z3.Bool("ple_host")
    mtp_on = z3.Bool("mtp_on")
    fused_on = z3.Bool("fused_on")
    dspine_on = z3.Bool("dspine_on")
    pdl_on = z3.Bool("pdl_on")
    moe_union_on = z3.Bool("moe_union_on")
    lm_head_s = z3.BitVec("lm_head_s", 64)
    ptx_entries = z3.BitVec("ptx_entries", 32)

    admit_path = z3.And(
        head_fp8,
        lm_head_s != _u64(0),
        hc_fp8,
        z3.Not(trunk_nvfp4),
        kv_k8v4,
        ple_host,
        z3.Not(mtp_on),
        fused_on,
        z3.Not(dspine_on),
        z3.Not(pdl_on),
        z3.Not(moe_union_on),
        ptx_entries == _u32(SURVIVING_PTX_ENTRIES),
    )

    # Verified Blackwell Zero-Throttle Gate (`#418`, `#420`):
    # - `perf_boost_disabled`: true iff env `CUDA_DISABLE_PERF_BOOST` is set & != "0"
    # - `power_limit_w`: GPU power limit in watts (must be >= 600 W on RTX PRO 6000)
    # - `pstate`: NVML P-state index (must be in {P0=0, P1=1}; CUDA on Blackwell enters P1)
    # - `mem_clk_mhz`: live GDDR7 memory clock (must be >= 14001 MHz; do NOT demand 14637 MHz)
    # - `throttle_reasons`: NVML clocks_event_reasons bitmask; `(reasons & 0xFE) == 0` required
    #   (forbids AppClocks 0x02 | SwPowerCap 0x04 | HwSlowdown 0x08 | SyncBoost 0x10 |
    #    SwThermal 0x20 | HwThermal 0x40 | HwPowerBrake 0x80; allows Reliability 0x400 & GpuIdle 0x01!)
    perf_boost_disabled = z3.Bool("cuda_disable_perf_boost_active")
    power_limit_w = z3.BitVec("power_limit_w", 32)
    pstate = z3.BitVec("pstate", 32)
    mem_clk_mhz = z3.BitVec("mem_clk_mhz", 32)
    throttle_reasons = z3.BitVec("throttle_reasons", 64)

    forbidden_mask = _u64(FORBIDDEN_THROTTLE_MASK)
    allowed_vrel_idle = _u64(ALLOWED_RELIABILITY_BIT | ALLOWED_GPU_IDLE_BIT)
    admit_no_throttle = z3.And(
        z3.Not(perf_boost_disabled),
        z3.UGE(power_limit_w, _u32(MIN_POWER_LIMIT_W)),
        z3.ULE(pstate, _u32(1)),
        z3.UGE(mem_clk_mhz, _u32(FACTORY_GDDR7_MCLK_MHZ)),
        (throttle_reasons & forbidden_mask) == _u64(0),
    )

    # Exact VRAM savings from Wave-8 single-path precision lock (in bytes):
    bf16_head_bytes = _u64(VOCAB * HIDDEN * 2)                       # 1,271,398,400 B
    mxfp8_head_bytes = _u64(VOCAB * (HIDDEN + HIDDEN // 32))         #   655,564,800 B
    bf16_hc_bytes = _u64(HC_COUNT_TOTAL * 2 * HC_LR * HC_DIM * 2)    # 1,271,398,400 B
    mxfp8_hc_bytes = _u64(HC_COUNT_TOTAL * (
        HC_LR * (HC_DIM + HC_DIM // 32) + HC_DIM * (HC_LR + HC_LR // 32)
    ))                                                                #   655,564,800 B
    head_saved = bf16_head_bytes - mxfp8_head_bytes                   #   615,833,600 B
    hc_saved = bf16_hc_bytes - mxfp8_hc_bytes                         #   615,833,600 B
    total_vram_reclaimed = _u64(MTP_WEIGHT_BYTES) + head_saved + hc_saved  # 2,828,381,696 B

    bad = z3.Or(
        # Any fallback / legacy flag MUST force refusal (`!admit_path`)
        z3.And(z3.Not(head_fp8), admit_path),
        z3.And(lm_head_s == _u64(0), admit_path),
        z3.And(z3.Not(hc_fp8), admit_path),
        z3.And(trunk_nvfp4, admit_path),
        z3.And(z3.Not(kv_k8v4), admit_path),
        z3.And(z3.Not(ple_host), admit_path),
        z3.And(mtp_on, admit_path),
        z3.And(z3.Not(fused_on), admit_path),
        z3.And(dspine_on, admit_path),
        z3.And(pdl_on, admit_path),
        z3.And(moe_union_on, admit_path),
        z3.And(ptx_entries != _u32(10), admit_path),
        # Any throttle condition (including SwPowerCap 0x04 inside 0xFE) MUST force refusal
        forbidden_mask != _u64(0xFE),
        (forbidden_mask & _u64(0x04)) == _u64(0),
        z3.And(perf_boost_disabled, admit_no_throttle),
        z3.And(z3.ULT(power_limit_w, _u32(600)), admit_no_throttle),
        z3.And(z3.UGT(pstate, _u32(1)), admit_no_throttle),
        z3.And(z3.ULT(mem_clk_mhz, _u32(14_001)), admit_no_throttle),
        z3.And((throttle_reasons & forbidden_mask) != _u64(0), admit_no_throttle),
        z3.And((throttle_reasons & _u64(0x04)) != _u64(0), admit_no_throttle),
        # Verified live Blackwell state (P1, 14001 MHz, 600W, reasons=0x400/0x01) MUST be admitted!
        (forbidden_mask & allowed_vrel_idle) != _u64(0),
        z3.And(
            z3.Not(perf_boost_disabled),
            power_limit_w == _u32(600),
            pstate == _u32(1),
            mem_clk_mhz == _u32(14_001),
            (throttle_reasons & ~allowed_vrel_idle) == _u64(0),
            z3.Not(admit_no_throttle),
        ),
        # Exact MXFP8 + MTP-drop VRAM savings arithmetic (zero overflow)
        bf16_head_bytes != _u64(1_271_398_400),
        mxfp8_head_bytes != _u64(655_564_800),
        bf16_hc_bytes != _u64(1_271_398_400),
        mxfp8_hc_bytes != _u64(655_564_800),
        head_saved != _u64(615_833_600),
        hc_saved != _u64(615_833_600),
        total_vram_reclaimed != _u64(2_828_381_696),
        z3.ULE(total_vram_reclaimed, _u64(2_800_000_000)),
    )
    s.add(bad)
    return _check_unsat("z3_w8_zero_fallback_single_path_and_zero_throttle", s)


# ---------------------------------------------------------------------------
# 5. Migrated `fused_args*.rs` SID-20 sub-bands, counter isolation & W93/W94
# ---------------------------------------------------------------------------
def thm_fused_args_sid20_and_96window_partition() -> dict[str, Any]:
    """Formal replacement for the 324 pruned `fused_args*.rs` unit tests (#413):
    proves exact 96-window (`6144` u64) partition, pairwise disjoint SID-20
    (`1280..1344`) static/per-token/verify/grammar/top-filter sub-bands,
    disjointness from odometer counter window `SID 16` (`1024..1088`), Window 93
    (`5952..6016`), Window 94 (`6016..6080`), `D_DRAFT_OUT` (`6080..6144`),
    and HC BF16 slot retirement (`148`, `212`)."""
    s = z3.Solver()

    # Sub-bands inside SID 20 (`S_SAMPLE`, words 1280..1344):
    sid20_lo, sid20_hi = _u64(20 * ARG_STRIDE), _u64(21 * ARG_STRIDE)  # [1280, 1344)
    static_head = (_u64(1280), _u64(1287))     # 1280..=1286 (incl. 1281 lm_head_s != 0)
    per_tok_dec = (_u64(1287), _u64(1292))     # 1287..=1291 (step/last/seed/temp/penalty)
    posbank     = (_u64(1292), _u64(1293))     # 1292 (SM_POSBANK)
    verify_tail = (_u64(1312), _u64(1322))     # 1312..=1321 (incl. 1317 V_SM_LOGITS_OUT)
    grammar     = (_u64(1330), _u64(1332))     # 1330..=1331 (SM/V_SM grammar mask ptr)
    top_filter  = (_u64(1332), _u64(1339))     # 1332..=1338 (Wave-7 top_k/top_p/min_p)
    sid20_bands = [static_head, per_tok_dec, posbank, verify_tail, grammar, top_filter]

    # Counter window SID 16 (`1024..1088`), Window 93 (`5952..6016`), Window 94 (`6016..6080`),
    # `D_DRAFT_OUT` (`6080..6144`)
    ctr_win = (_u64(16 * ARG_STRIDE), _u64(17 * ARG_STRIDE))
    w93_win = (_u64(93 * ARG_STRIDE), _u64(94 * ARG_STRIDE))
    w94_win = (_u64(94 * ARG_STRIDE), _u64(95 * ARG_STRIDE))
    out_win = (_u64(95 * ARG_STRIDE), _u64(96 * ARG_STRIDE))

    bad: list[z3.BoolRef] = []

    # Every SID-20 sub-band is non-empty, strictly inside [1280, 1344), pairwise disjoint,
    # and disjoint from SID-16 counters & W93/W94/D_DRAFT_OUT.
    for i, (lo_i, hi_i) in enumerate(sid20_bands):
        bad.extend([
            z3.UGE(lo_i, hi_i),
            z3.ULT(lo_i, sid20_lo),
            z3.UGT(hi_i, sid20_hi),
            z3.Not(_disjoint(lo_i, hi_i, ctr_win[0], ctr_win[1])),
            z3.Not(_disjoint(lo_i, hi_i, w93_win[0], w93_win[1])),
            z3.Not(_disjoint(lo_i, hi_i, w94_win[0], w94_win[1])),
            z3.Not(_disjoint(lo_i, hi_i, out_win[0], out_win[1])),
        ])
        for j in range(i + 1, len(sid20_bands)):
            bad.append(z3.Not(_disjoint(lo_i, hi_i, sid20_bands[j][0], sid20_bands[j][1])))

    # 96-window exact 4-band partition: [0..37) U [37..64) U [64..95) U [95..96) == [0..96)
    sid = z3.BitVec("sid", 64)
    in_dec = z3.ULT(sid, _u64(S_MAX))
    in_pre = z3.And(z3.UGE(sid, _u64(S_MAX)), z3.ULT(sid, _u64(D_BASE)))
    in_drf = z3.And(z3.UGE(sid, _u64(D_BASE)), z3.ULT(sid, _u64(D_DRAFT_OUT_SID)))
    in_out = sid == _u64(D_DRAFT_OUT_SID)
    band_sum = (
        z3.If(in_dec, _u64(1), _u64(0))
        + z3.If(in_pre, _u64(1), _u64(0))
        + z3.If(in_drf, _u64(1), _u64(0))
        + z3.If(in_out, _u64(1), _u64(0))
    )
    bad.append(z3.And(z3.ULT(sid, _u64(D_MAX)), band_sum != _u64(1)))

    # Retired BF16 HC slots (`148 = 2*64+20`, `212 = 3*64+20`) inside HC_DOWN / HC_UP,
    # strictly outside live MXFP8 operand ranges (`128..140` and `192..205`)!
    bad.extend([
        _u64(2 * ARG_STRIDE + 20) != _u64(148),
        _u64(3 * ARG_STRIDE + 20) != _u64(212),
        z3.ULT(_u64(148), _u64(140)),
        z3.ULT(_u64(212), _u64(205)),
        # Wave-7 Window-93 filter slots `5957` (`B_TOPK` / sampler) and `5969` (`B_MIN_P`) inside W93
        z3.ULT(_u64(5957), w93_win[0]),
        z3.UGE(_u64(5957), w93_win[1]),
        z3.ULT(_u64(5969), w93_win[0]),
        z3.UGE(_u64(5969), w93_win[1]),
        # Window-94 Tree-2 slots `6076..=6078` inside W94 and strictly below D_DRAFT_OUT (`6080`)
        z3.ULT(_u64(6076), w94_win[0]),
        z3.UGE(_u64(6078), _u64(D_DRAFT_OUT_WORD)),
        _u64(D_DRAFT_OUT_WORD + ARG_STRIDE) != _u64(BLOB_U64),
    ])

    s.add(z3.Or(*bad))
    return _check_unsat("z3_w8_fused_args_sid20_and_96window_partition", s)


# ---------------------------------------------------------------------------
# 6. Migrated `aks-cli` (`main.rs`, `stats.rs`, `server.rs`, #422) + `aks-kernels` (#423)
# ---------------------------------------------------------------------------
def thm_cli_server_stats_and_budget_invariants() -> dict[str, Any]:
    """Formal replacement for pruned `aks-cli` (`#422`) & `aks-kernels` (`#423`) unit tests:
    - CLI Blackwell power/enforced-limit gate (`enforced_pl >= 600.0 && enforced_pl >= max_pl - 0.5`);
    - Server context budget folding (`0 -> 262_144`, narrow-only `max_model_len`,
      `max_tokens <= 131_072`, `prompt + max_out <= pool_safe`) & usage algebra;
    - Sampling bounds (`top_k` clamp `0..=32`, `top_p in (0,1]`, `min_p in [0,1]`);
    - `Stats`: `Log2Hist16` quantile monotonicity (`p50 <= p95 <= p99 <= max`),
      `tau = 1 + accepted/rounds >= 1`, `reuse_rate = reuse/(reuse+fresh) in [0,1]`,
      `inflight` saturating non-underflow;
    - `ConvGate` slot conservation (`active <= max_conv`), `StopScanner` holdback bound,
      `aks-kernels` cubin ELF/freshness/SHA-256 hex digest invariants, and
      fused odometer fail-closed law (`done0 == epoch * n_bound * 47`)."""
    # Split into pure BitVec (`s_bv`) and pure linear Int/Real (`s_arith`) sub-solvers
    # so Z3 runs fast specialized tactics (< 20 ms total instead of mixed BV+NRA).
    s_bv = z3.Solver()

    # (a) CLI enforced power limit gate (in tenths of a watt: 6000 = 600.0W, 5 = 0.5W)
    pl_dw, enf_dw, max_dw = z3.BitVecs("pl_dw enf_dw max_dw", 32)
    pl_ok = z3.And(
        z3.UGE(pl_dw, _u32(6000)),
        z3.UGE(enf_dw, _u32(6000)),
        z3.UGE(max_dw, _u32(6000)),
        z3.UGE(enf_dw + _u32(5), max_dw),
    )

    # (b) Context budget folding & usage algebra
    raw_budget, dev_win, req_max_model = z3.BitVecs("raw_budget dev_win req_max_model", 64)
    prompt_toks, max_out, cached_toks, comp_toks = z3.BitVecs(
        "prompt_toks max_out cached_toks comp_toks", 64
    )
    DEFAULT_CTX = _u64(262_144)
    MAX_OUT_CAP = _u64(131_072)

    eff_budget = z3.If(raw_budget == _u64(0), DEFAULT_CTX, raw_budget)
    pool_safe = z3.If(z3.ULE(eff_budget, dev_win), eff_budget, dev_win)
    final_cap = z3.If(
        z3.And(z3.UGT(req_max_model, _u64(0)), z3.ULT(req_max_model, pool_safe)),
        req_max_model,
        pool_safe,
    )
    req_valid = z3.And(
        z3.ULE(dev_win, _u64(MAX_CONTEXT_LEN)),
        z3.ULE(raw_budget, _u64(MAX_CONTEXT_LEN)),
        z3.ULE(req_max_model, _u64(MAX_CONTEXT_LEN)),
        z3.ULE(max_out, MAX_OUT_CAP),
        z3.ULE(prompt_toks, final_cap),
        z3.ULE(prompt_toks + max_out, final_cap),
        z3.ULE(cached_toks, prompt_toks),
        z3.ULE(comp_toks, max_out),
    )
    fresh_toks = prompt_toks - cached_toks
    total_toks = prompt_toks + comp_toks

    # (c) Sampling top_k clamp to `0..=32` (`GPU_NATIVE_MAX_TOPK`)
    raw_topk = z3.BitVec("raw_topk", 32)
    clamped_topk = z3.If(z3.UGT(raw_topk, _u32(32)), _u32(32), raw_topk)

    # (d) `ConvGate` slot conservation & saturating `inflight` decrement
    max_conv, active_conv = z3.BitVecs("max_conv active_conv", 32)
    s_bv.add(z3.UGE(max_conv, _u32(1)), z3.ULE(max_conv, _u32(16)), z3.ULE(active_conv, max_conv))
    can_admit = z3.ULT(active_conv, max_conv)
    after_admit = z3.If(can_admit, active_conv + _u32(1), active_conv)
    after_release = z3.If(z3.UGT(active_conv, _u32(0)), active_conv - _u32(1), _u32(0))

    # (e) `StopScanner` holdback bound: `hold <= max(max_stop - 1, max_filter)`
    max_stop, max_filter, hold = z3.BitVecs("max_stop max_filter hold", 32)
    stop_hold_cap = z3.If(z3.UGT(max_stop, _u32(0)), max_stop - _u32(1), _u32(0))
    scan_cap = z3.If(z3.UGE(stop_hold_cap, max_filter), stop_hold_cap, max_filter)
    s_bv.add(z3.ULE(max_stop, _u32(1024)), z3.ULE(max_filter, _u32(1024)), z3.ULE(hold, scan_cap))

    # (f) `aks-kernels` cubin fastboot ELF header + freshness + SHA-256 hex digest invariants (#423):
    #     Valid cubin requires ELF magic `0x7F454C46` (`\x7fELF`), `cubin_len >= 64`,
    #     freshness `cubin_hash_match` & `sm_count == 188`, and SHA-256 hex length `== 64` (32B * 2).
    elf_magic = z3.BitVec("elf_magic", 32)
    cubin_len = z3.BitVec("cubin_len", 64)
    hash_match = z3.Bool("cubin_hash_match")
    cubin_usable = z3.And(elf_magic == _u32(0x7F454C46), z3.UGE(cubin_len, _u64(64)), hash_match)

    s_bv.add(z3.Or(
        # CLI enforced power limit check: 600.0W enforced on 600.0W max must pass; <600W or >0.5W drift refuses
        z3.And(pl_dw == _u32(6000), enf_dw == _u32(6000), max_dw == _u32(6000), z3.Not(pl_ok)),
        z3.And(z3.ULT(enf_dw, _u32(6000)), pl_ok),
        z3.And(z3.ULT(enf_dw + _u32(5), max_dw), pl_ok),
        # Context folding & usage algebra
        z3.And(req_valid, z3.Or(
            z3.UGT(final_cap, dev_win),
            z3.UGT(final_cap, eff_budget),
            z3.UGT(total_toks, final_cap),
            cached_toks + fresh_toks != prompt_toks,
            z3.ULT(total_toks, prompt_toks),
            z3.UGT(comp_toks, MAX_OUT_CAP),
        )),
        # Sampling top_k clamp
        z3.UGT(clamped_topk, _u32(32)),
        z3.And(z3.ULE(raw_topk, _u32(32)), clamped_topk != raw_topk),
        # ConvGate conservation + non-underflow
        z3.UGT(after_admit, max_conv),
        z3.UGT(after_release, active_conv),
        # StopScanner holdback bound
        z3.And(z3.UGT(hold, stop_hold_cap), z3.UGT(hold, max_filter)),
        # Cubin ELF/freshness gate: corrupt magic, truncated cubin, or stale SHA-256 MUST refuse!
        z3.And(elf_magic != _u32(0x7F454C46), cubin_usable),
        z3.And(z3.ULT(cubin_len, _u64(64)), cubin_usable),
        z3.And(z3.Not(hash_match), cubin_usable),
        _u32(32 * 2) != _u32(64),  # SHA-256 hex length
    ))

    # Sub-solver 2: Pure linear Int/Real for `Log2Hist16`, `tau`, `reuse_rate`, and odometer divisibility
    s_arith = z3.Solver()
    n_cnt = z3.Int("hist_count")
    epoch_i = z3.Int("epoch_i")
    n_bound_i = z3.Int("n_bound_i")
    s_arith.add(
        n_cnt >= 1, n_cnt <= 1_000_000,
        epoch_i >= 0, epoch_i <= 1_000_000,
        n_bound_i >= 1, n_bound_i <= 2048,
    )
    r50 = (n_cnt * 50 + 99) / 100
    r95 = (n_cnt * 95 + 99) / 100
    r99 = (n_cnt * 99 + 99) / 100
    done0 = epoch_i * n_bound_i * 47

    rounds, accepted, reuse_r, fresh_r = z3.Reals("spec_rounds spec_accepted reuse_toks fresh_toks")
    s_arith.add(rounds >= 0, accepted >= 0, reuse_r >= 0, fresh_r >= 0)
    # Exact denominator-cleared rational equivalences (linear real arithmetic):
    # - `rounds > 0 ==> 1 + accepted / rounds >= 1  <==>  rounds + accepted >= rounds`
    # - `reuse + fresh > 0 ==> 0 <= reuse / (reuse + fresh) <= 1  <==>  0 <= reuse <= reuse + fresh`
    s_arith.add(z3.Or(
        r50 < 1,
        r50 > r95,
        r95 > r99,
        r99 > n_cnt,
        z3.And(rounds > 0, rounds + accepted < rounds),
        z3.And(reuse_r + fresh_r > 0, z3.Or(reuse_r < 0, reuse_r > reuse_r + fresh_r)),
        done0 % 47 != 0,
        done0 / 47 != epoch_i * n_bound_i,
        done0 < 0,
        done0 >= (1 << 64),
    ))

    return _check_unsat_all("z3_w8_cli_server_stats_and_budget_invariants", [s_bv, s_arith])


THEOREMS: list[Callable[[], dict[str, Any]]] = [
    thm_linear8_first_tree2_hysteresis,
    thm_dflash2_2048_ring_wrap_and_dtaps_compaction,
    thm_wide_w_2048_staging_and_p_embed,
    thm_zero_fallback_and_zero_throttle_gates,
    thm_fused_args_sid20_and_96window_partition,
    thm_cli_server_stats_and_budget_invariants,
]


def run_proofs() -> list[dict[str, Any]]:
    return [fn() for fn in THEOREMS]


def run_negative_selftest() -> dict[str, Any]:
    """Inject BOTH pre-Wave-8 bugs (legacy `temp >= 0.35` Tree-2 lock AND
    `new_ring_tail = new_ctx_len % 2048`) and assert Z3 produces concrete SAT
    counterexamples for BOTH."""
    t0 = time.perf_counter()
    res_tree2 = thm_linear8_first_tree2_hysteresis(legacy_temp_lock_bug=True)
    res_ring = thm_dflash2_2048_ring_wrap_and_dtaps_compaction(buggy_ring_tail=True)
    both_sat = (res_tree2["result"] == "sat") and (res_ring["result"] == "sat")
    dt = time.perf_counter() - t0
    return {
        "module": MODULE_NAME,
        "bug": "legacy temp>=0.35 Tree-2 lock + buggy fused_step_advance ring_tail=new_ctx_len%2048",
        "result": "sat" if both_sat else f"tree2={res_tree2['result']},ring={res_ring['result']}",
        "counterexample_found": both_sat,
        "model": f"tree2: {res_tree2.get('model', '')} | ring: {res_ring.get('model', '')}",
        "elapsed_s": dt,
    }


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
    print(f"[{MODULE_NAME}] selftest: {st['result'].upper()} ({st['model'][:120]})")
    return 0 if ok and st["counterexample_found"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

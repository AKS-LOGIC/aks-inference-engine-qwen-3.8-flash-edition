#!/usr/bin/env python3
"""Automated Z3 SMT Bitvector Proof CI Gate for `aks-inference` (Track Z1).

Features:
  - Automatically bootstraps `$HOME/.local/share/formal-tools/venv/lib/python*/site-packages`
    when `z3` is not installed in system site-packages, so:
      `PYTHONDONTWRITEBYTECODE=1 python3 -B tools/verify-z3-proofs.py`
    works out of the box without manual virtualenv activation.
  - Runs all 6 exhaustive BitVec proof modules under `verification/z3/`:
      1. `prove_divmod_strength`  — integer divmod strength-reductions & indexing
      2. `prove_smem_swizzle`     — SMEM XOR swizzles, bijections & bank disjointness
      3. `prove_quant_bitvec`     — OCP E4M3FN, NVFP4 E2M1, UE8M0 & BF16 RNE bit-patterns
      4. `prove_abi_algebra`      — `FLASH_NEXT` + P1..P10 u64 ABI overflow/alignment/disjointness
      5. `prove_wave6_arch`       — Wave 6 `gu_eff_live_rows` guard, TREE2 encoding/relocation/
                                    Gumbel marginal, W94 slots, `DraftBatchRowMeta`, M16/prefill tiles
      6. `prove_wave8_singlepath` — Wave 8 Linear-8-first Tree-2 hysteresis, DFlash2 2048-ring wrap
                                    + `d_taps` compaction, Wide-W 2048 staging, single-path &
                                    Blackwell zero-throttle gates, migrated `fused_args` SID-20/96-win
  - Strictly asserts 100% UNSAT (`0` SAT, `0` unknown) within the wall-clock budget
    (default `< 20.0s`).
  - `--selftest`: injects 1+ real bug per module (off-by-one magic multiplier, colliding
    XOR swizzle, broken `exp_e4 == 15` tie-break, overflowing MoE offset, unguarded stale
    `B_NUM_ROWS`, legacy `temp >= 0.35` Tree-2 lock + buggy `ring_tail = new_ctx_len % 2048`)
    and strictly asserts Z3 produces a **concrete SAT counterexample** for ALL 6.
  - `--flock`: serializes execution under `/tmp/aks-z3.lock`.
  - `--json`: emits structured JSON audit report.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import glob
import importlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterator


VENV_GLOB = str(Path.home() / ".local/share/formal-tools/venv/lib/python*/site-packages")
DEFAULT_LOCK_PATH = "/tmp/aks-z3.lock"
DEFAULT_MODULES = (
    "prove_divmod_strength",
    "prove_smem_swizzle",
    "prove_quant_bitvec",
    "prove_abi_algebra",
    "prove_wave6_arch",
    "prove_wave8_singlepath",
)


def _bootstrap_z3() -> str:
    """Ensure `import z3` succeeds using system site-packages or the formal-tools venv."""
    try:
        import z3
        return z3.get_version_string()
    except ImportError:
        for sp in sorted(glob.glob(VENV_GLOB)):
            if os.path.isdir(sp) and sp not in sys.path:
                sys.path.insert(0, sp)
        try:
            import z3
            return z3.get_version_string()
        except ImportError as exc:
            raise SystemExit(
                f"ERROR: z3-solver not found in system Python or {VENV_GLOB}: {exc}"
            ) from exc


@contextlib.contextmanager
def _maybe_flock(enabled: bool, lock_path: str) -> Iterator[None]:
    if not enabled:
        yield
        return
    os.makedirs(os.path.dirname(lock_path) or "/tmp", exist_ok=True)
    fh = open(lock_path, "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


def _load_modules(repo_root: Path, selected: list[str] | None) -> list[Any]:
    z3_dir = repo_root / "verification" / "z3"
    if not z3_dir.is_dir():
        raise SystemExit(f"ERROR: missing Z3 proof directory: {z3_dir}")
    z3_dir_str = str(z3_dir)
    if z3_dir_str not in sys.path:
        sys.path.insert(0, z3_dir_str)

    names = list(DEFAULT_MODULES)
    if selected:
        unknown = [m for m in selected if m not in names]
        if unknown:
            raise SystemExit(f"ERROR: unknown module(s): {unknown}. Valid: {names}")
        names = [m for m in names if m in selected]

    return [importlib.import_module(name) for name in names]


def _run_gate(
    modules: list[Any],
    run_selftest: bool,
    max_seconds: float,
    verbose: bool,
) -> dict[str, Any]:
    t_total = time.perf_counter()
    mod_reports: list[dict[str, Any]] = []
    selftest_reports: list[dict[str, Any]] = []
    failures: list[str] = []

    total_theorems = 0
    total_unsat = 0
    total_sat = 0
    total_unknown = 0

    for mod in modules:
        t0 = time.perf_counter()
        results = mod.run_proofs()
        dt = time.perf_counter() - t0

        n_unsat = sum(1 for r in results if r["result"] == "unsat")
        n_sat = sum(1 for r in results if r["result"] == "sat")
        n_unk = sum(1 for r in results if r["result"] not in ("unsat", "sat"))
        status = "PASS" if (len(results) > 0 and n_unsat == len(results) and n_sat == 0 and n_unk == 0) else "FAIL"

        total_theorems += len(results)
        total_unsat += n_unsat
        total_sat += n_sat
        total_unknown += n_unk

        for r in results:
            if r["result"] != "unsat":
                failures.append(
                    f"[{mod.MODULE_NAME}] {r['name']} returned {r['result'].upper()}"
                    + (f" model={r.get('model', '')}" if r.get("model") else "")
                )

        if verbose:
            for r in results:
                print(
                    f"  [{mod.MODULE_NAME}] {r['name']:<52} {r['result'].upper():<7} "
                    f"{r['elapsed_s']*1000:6.1f} ms"
                )

        mod_reports.append(
            {
                "module": mod.MODULE_NAME,
                "theorems": len(results),
                "unsat": n_unsat,
                "sat": n_sat,
                "unknown": n_unk,
                "elapsed_s": dt,
                "status": status,
                "details": results,
            }
        )

    proof_elapsed_s = time.perf_counter() - t_total
    if proof_elapsed_s > max_seconds:
        failures.append(
            f"Proof suite wall-clock {proof_elapsed_s:.2f}s exceeded budget {max_seconds:.2f}s"
        )

    if run_selftest:
        for mod in modules:
            st = mod.run_negative_selftest()
            selftest_reports.append(st)
            if not st.get("counterexample_found"):
                failures.append(
                    f"SELFTEST FAIL [{mod.MODULE_NAME}]: injected bug '{st.get('bug')}' "
                    f"returned {st.get('result')} (expected SAT counterexample)"
                )

    total_elapsed_s = time.perf_counter() - t_total
    overall_pass = len(failures) == 0 and total_theorems > 0 and total_unsat == total_theorems

    return {
        "overall": "PASS" if overall_pass else "FAIL",
        "total_theorems": total_theorems,
        "total_unsat": total_unsat,
        "total_sat": total_sat,
        "total_unknown": total_unknown,
        "proof_elapsed_s": proof_elapsed_s,
        "total_elapsed_s": total_elapsed_s,
        "max_seconds": max_seconds,
        "modules": mod_reports,
        "selftest": selftest_reports,
        "failures": failures,
    }


def _print_table(report: dict[str, Any], z3_ver: str) -> None:
    print(f"Z3 SMT BitVector Proof Gate (Z3 {z3_ver}, budget < {report['max_seconds']:.1f}s)")
    hdr = f"{'module':<24} {'thms':>5} {'UNSAT':>6} {'SAT':>4} {'UNK':>4} {'time':>8}  {'status'}"
    sep = "-" * len(hdr)
    print(hdr)
    print(sep)
    for m in report["modules"]:
        print(
            f"{m['module']:<24} {m['theorems']:>5} {m['unsat']:>6} {m['sat']:>4} "
            f"{m['unknown']:>4} {m['elapsed_s']*1000:>6.1f}ms  {m['status']}"
        )
    print(sep)
    print(
        f"TOTAL: {report['total_unsat']}/{report['total_theorems']} UNSAT "
        f"(SAT={report['total_sat']}, unknown={report['total_unknown']}) in "
        f"{report['proof_elapsed_s']:.3f}s -> {report['overall']}"
    )

    if report["selftest"]:
        print("\nAnti-Vacuity Negative Selftest (1 injected bug per module -> concrete SAT expected):")
        for st in report["selftest"]:
            tag = "PASS (SAT)" if st["counterexample_found"] else f"FAIL ({st['result']})"
            model_compact = " ".join(str(st.get("model", "")).split())
            if len(model_compact) > 120:
                model_compact = model_compact[:117] + "..."
            print(
                f"  [{st['module']:<22}] {tag:<11} | bug: {st['bug']} | "
                f"counterexample: {model_compact} ({st['elapsed_s']*1000:.1f}ms)"
            )

    if report["failures"]:
        print("\nFAILURES:")
        for f in report["failures"]:
            print(f"  - {f}")


def main(argv: list[str] | None = None) -> int:
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser(
        description="Automated Z3 SMT Bitvector Proof CI Gate for aks-inference (Track Z1)"
    )
    parser.add_argument(
        "--module",
        action="append",
        help="Run only the specified module(s) (repeatable).",
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Inject 1 real bug per module and assert Z3 produces a concrete SAT counterexample.",
    )
    parser.add_argument(
        "--flock",
        action="store_true",
        help=f"Acquire exclusive flock on {DEFAULT_LOCK_PATH} during verification.",
    )
    parser.add_argument(
        "--lock-path",
        default=DEFAULT_LOCK_PATH,
        help=f"Lock file path when --flock is enabled (default: {DEFAULT_LOCK_PATH}).",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=20.0,
        help="Maximum allowed wall-clock runtime for the positive proof suite (default: 20.0s).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-theorem UNSAT results and timings.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary.",
    )
    args = parser.parse_args(argv)

    z3_ver = _bootstrap_z3()
    repo_root = Path(__file__).resolve().parent.parent

    with _maybe_flock(args.flock, args.lock_path):
        modules = _load_modules(repo_root, args.module)
        report = _run_gate(
            modules=modules,
            run_selftest=args.selftest,
            max_seconds=args.max_seconds,
            verbose=args.verbose and not args.json,
        )
        report["z3_version"] = z3_ver

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_table(report, z3_ver)

    return 0 if report["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

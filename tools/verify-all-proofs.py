#!/usr/bin/env python3
"""Unified 1-command master formal-verification & sanitizer CI gate for aks-inference.

Invokes all 6 verification suites in two stages (reporting in canonical SUITE_ORDER):
  Stage 1 (parallel CPU suites via ThreadPoolExecutor(max_workers=4), opt-out with --serial):
    1. tla               — tools/verify-tla-models.py           (TLA+/TLC protocol models, --workers 8)
    2. z3                — tools/verify-z3-proofs.py            (Z3 SMT bitvector proofs)
    3. miri              — tools/verify-miri.py                 (Rust Miri UB/strict-provenance/leaks, /tmp/aks-miri.lock)
    4. kani              — tools/verify-kani-proofs.py          (Kani CBMC aks-core + aks-engine bridge, /tmp/aks-kani.lock)
  Stage 2 (sequential GPU-backed suites):
    5. lean              — tools/verify-lean-proofs.py          (Lean 4 GPU proofs, 11 tracks, 0 sorryAx, --track-jobs 8)
    6. compute-sanitizer — tools/verify-compute-sanitizer.py    (NVIDIA memcheck/racecheck/synccheck/initcheck)

Usage:
  PYTHONDONTWRITEBYTECODE=1 python3 -B tools/verify-all-proofs.py --selftest
  PYTHONDONTWRITEBYTECODE=1 python3 -B tools/verify-all-proofs.py --skip-gpu --selftest
  PYTHONDONTWRITEBYTECODE=1 python3 -B tools/verify-all-proofs.py --only tla,z3,miri --selftest --json
  PYTHONDONTWRITEBYTECODE=1 python3 -B tools/verify-all-proofs.py --serial --fail-fast
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SUITE_ORDER = (
    "tla",
    "z3",
    "miri",
    "kani",
    "lean",
    "compute-sanitizer",
)

CPU_SUITES = (
    "tla",
    "z3",
    "miri",
    "kani",
)

GPU_SUITES = (
    "lean",
    "compute-sanitizer",
)

SUITE_ALIASES = {
    "tla": "tla",
    "tlc": "tla",
    "z3": "z3",
    "smt": "z3",
    "miri": "miri",
    "kani": "kani",
    "lean": "lean",
    "lean4": "lean",
    "compute-sanitizer": "compute-sanitizer",
    "sanitizer": "compute-sanitizer",
    "cs": "compute-sanitizer",
}


def build_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("CUDA_TOOLKIT_PATH", "/opt/cuda")
    home = Path.home()
    extra_bins = [
        str(home / ".cargo" / "bin"),
        str(home / ".local" / "bin"),
        str(home / ".elan" / "bin"),
        "/opt/cuda/bin",
    ]
    current_path = env.get("PATH", "")
    parts = [p for p in current_path.split(os.pathsep) if p]
    for b in reversed(extra_bins):
        if b not in parts and Path(b).is_dir():
            parts.insert(0, b)
    env["PATH"] = os.pathsep.join(parts)
    return env


def parse_only(raw: str | None) -> list[str]:
    if not raw:
        return list(SUITE_ORDER)
    selected: list[str] = []
    for tok in raw.split(","):
        key = tok.strip().lower()
        if not key:
            continue
        if key not in SUITE_ALIASES:
            valid = ", ".join(SUITE_ORDER)
            raise SystemExit(f"unknown suite {tok!r} in --only (valid: {valid})")
        canon = SUITE_ALIASES[key]
        if canon not in selected:
            selected.append(canon)
    if not selected:
        raise SystemExit("--only must select at least one suite")
    selected_set = set(selected)
    return [s for s in SUITE_ORDER if s in selected_set]


def suite_commands(
    suite: str,
    tools_dir: Path,
    selftest: bool,
    skip_gpu: bool,
    jobs: int,
    lean_timeout: int,
    kani_timeout: int,
) -> list[list[str]]:
    py = [sys.executable, "-B"]
    if suite == "tla":
        cmd = py + [str(tools_dir / "verify-tla-models.py"), "--workers", "8"]
        if selftest:
            cmd.append("--selftest")
        return [cmd]

    if suite == "z3":
        cmd = py + [str(tools_dir / "verify-z3-proofs.py"), "--flock"]
        if selftest:
            cmd.append("--selftest")
        return [cmd]

    if suite == "miri":
        cmd = py + [
            str(tools_dir / "verify-miri.py"),
            "--jobs",
            str(jobs),
            "--lock-file",
            "/tmp/aks-miri.lock",
        ]
        if selftest:
            cmd.append("--selftest")
        return [cmd]

    if suite == "kani":
        cmd = py + [
            str(tools_dir / "verify-kani-proofs.py"),
            "--package",
            "all",
            "--strict-packages",
            "--flock",
            "--lock-file",
            "/tmp/aks-kani.lock",
            "--jobs",
            str(jobs),
            "--timeout",
            str(kani_timeout),
        ]
        if selftest:
            cmd.append("--selftest")
        return [cmd]

    if suite == "lean":
        # Note: verify-lean-proofs.py --selftest exits after parser/discovery selftests,
        # so when --selftest is set we run BOTH --selftest AND the full 11-track sweep.
        cmds = []
        if selftest:
            cmds.append(py + [str(tools_dir / "verify-lean-proofs.py"), "--selftest"])
        main_cmd = py + [
            str(tools_dir / "verify-lean-proofs.py"),
            "--flock",
            "--strict-all",
            "--track-jobs",
            "8",
            "--build-timeout",
            str(lean_timeout),
        ]
        if not skip_gpu:
            main_cmd.append("--run-gpu")
        cmds.append(main_cmd)
        return cmds

    if suite == "compute-sanitizer":
        if skip_gpu:
            return []
        cmd = py + [str(tools_dir / "verify-compute-sanitizer.py"), "--all"]
        if selftest:
            cmd.append("--selftest")
        return [cmd]

    raise AssertionError(f"unhandled suite: {suite}")


def run_suite(
    suite: str,
    cmds: list[list[str]],
    repo_root: Path,
    env: dict[str, str],
    stream_output: bool,
    captured_out: list[str] | None = None,
) -> dict:
    if not cmds:
        return {
            "suite": suite,
            "status": "SKIP",
            "reason": "skipped due to --skip-gpu",
            "elapsed_s": 0.0,
            "commands": [],
        }

    t0 = time.monotonic()
    cmd_records: list[dict] = []
    status = "PASS"
    failure_tail = ""

    for cmd in cmds:
        ct0 = time.monotonic()
        if stream_output:
            proc = subprocess.run(cmd, cwd=str(repo_root), env=env)
            rc = proc.returncode
            tail = ""
        else:
            proc = subprocess.run(
                cmd,
                cwd=str(repo_root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            rc = proc.returncode
            combined = proc.stdout or ""
            if captured_out is not None and combined:
                captured_out.append(combined)
            lines = [ln for ln in combined.splitlines() if ln.strip()]
            tail = "\n".join(lines[-12:])
        dt = round(time.monotonic() - ct0, 3)
        cmd_records.append({"cmd": cmd, "rc": rc, "elapsed_s": dt})
        if rc != 0:
            status = "FAIL"
            failure_tail = tail
            break

    return {
        "suite": suite,
        "status": status,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "commands": cmd_records,
        **({"tail": failure_tail} if failure_tail else {}),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Unified master formal-verification & sanitizer CI gate for aks-inference."
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Run anti-vacuity selftests alongside every selected verification suite.",
    )
    parser.add_argument(
        "--skip-gpu",
        action="store_true",
        help="Skip GPU execution (omits --run-gpu on Lean 4 and skips compute-sanitizer).",
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated subset of suites to run (tla,z3,miri,kani,lean,compute-sanitizer).",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=16,
        help="CARGO_BUILD_JOBS for Cargo-backed suites (default: 16).",
    )
    parser.add_argument(
        "--lean-timeout",
        type=int,
        default=180,
        help="Per-track Lean 4 build timeout in seconds (default: 180).",
    )
    parser.add_argument(
        "--kani-timeout",
        type=int,
        default=240,
        help="Per-package Kani timeout in seconds (default: 240).",
    )
    parser.add_argument(
        "--serial",
        action="store_true",
        help="Run all selected suites sequentially instead of parallelizing Stage-1 CPU suites.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Run suites sequentially and stop immediately on the first failing suite.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary to stdout.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    tools_dir = repo_root / "tools"
    suites = parse_only(args.only)
    env = build_env()

    t_all = time.monotonic()
    stream_output = not args.json
    stage1_cpu = [s for s in suites if s in CPU_SUITES]
    stage2_gpu = [s for s in suites if s in GPU_SUITES]
    run_parallel_stage1 = (
        not args.serial and not args.fail_fast and len(stage1_cpu) > 1
    )

    results_by_suite: dict[str, dict] = {}

    if not run_parallel_stage1:
        for idx, suite in enumerate(suites, 1):
            cmds = suite_commands(
                suite=suite,
                tools_dir=tools_dir,
                selftest=args.selftest,
                skip_gpu=args.skip_gpu,
                jobs=args.jobs,
                lean_timeout=args.lean_timeout,
                kani_timeout=args.kani_timeout,
            )
            if stream_output:
                print(f"\n=== [{idx}/{len(suites)}] {suite} ===", flush=True)
            res = run_suite(suite, cmds, repo_root, env, stream_output=stream_output)
            results_by_suite[suite] = res
            if res["status"] == "FAIL" and args.fail_fast:
                break
    else:
        # Stage 1: run selected CPU-only suites (tla, z3, miri, kani) concurrently.
        if stream_output:
            print(
                f"\n=== [Stage 1/2] Parallel CPU suites ({', '.join(stage1_cpu)}) ===",
                flush=True,
            )

        def _exec_stage1(suite_name: str) -> tuple[dict, list[str]]:
            cmds = suite_commands(
                suite=suite_name,
                tools_dir=tools_dir,
                selftest=args.selftest,
                skip_gpu=args.skip_gpu,
                jobs=args.jobs,
                lean_timeout=args.lean_timeout,
                kani_timeout=args.kani_timeout,
            )
            chunks: list[str] = []
            res = run_suite(
                suite_name,
                cmds,
                repo_root,
                env,
                stream_output=False,
                captured_out=chunks,
            )
            return res, chunks

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            future_to_suite = {
                pool.submit(_exec_stage1, suite): suite for suite in stage1_cpu
            }
            for fut in concurrent.futures.as_completed(future_to_suite):
                suite = future_to_suite[fut]
                res, chunks = fut.result()
                results_by_suite[suite] = res
                if stream_output:
                    print(
                        f"\n--- [Stage 1] {suite}: {res['status']} ({res['elapsed_s']:.2f}s) ---",
                        flush=True,
                    )
                    if chunks:
                        print("".join(chunks).rstrip(), flush=True)

        # Stage 2: run GPU-backed suites (lean, compute-sanitizer) sequentially.
        for idx, suite in enumerate(stage2_gpu, 1):
            cmds = suite_commands(
                suite=suite,
                tools_dir=tools_dir,
                selftest=args.selftest,
                skip_gpu=args.skip_gpu,
                jobs=args.jobs,
                lean_timeout=args.lean_timeout,
                kani_timeout=args.kani_timeout,
            )
            if stream_output:
                print(
                    f"\n=== [Stage 2/2 ({idx}/{len(stage2_gpu)})] {suite} ===",
                    flush=True,
                )
            res = run_suite(suite, cmds, repo_root, env, stream_output=stream_output)
            results_by_suite[suite] = res

    results = [results_by_suite[s] for s in suites if s in results_by_suite]

    total_elapsed = round(time.monotonic() - t_all, 3)
    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = sum(1 for r in results if r["status"] == "FAIL")
    skipped = sum(1 for r in results if r["status"] == "SKIP")
    overall = "PASS" if failed == 0 else "FAIL"

    summary = {
        "overall": overall,
        "selftest": args.selftest,
        "skip_gpu": args.skip_gpu,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "total": len(results),
        "elapsed_s": total_elapsed,
        "suites": results,
    }

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print("\n=== MASTER VERIFICATION SUMMARY ===")
        print(f"{'suite':20s} {'status':8s} {'time':>9s}")
        print("-" * 40)
        for r in results:
            print(f"{r['suite']:20s} {r['status']:8s} {r['elapsed_s']:8.2f}s")
        print("-" * 40)
        print(
            f"OVERALL: {overall} ({passed} PASS, {failed} FAIL, {skipped} SKIP in {total_elapsed:.2f}s)"
        )

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

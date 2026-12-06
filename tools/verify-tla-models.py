#!/usr/bin/env python3
"""
tools/verify-tla-models.py — Automated TLA+ / TLC Formal Verification CI Gate (Track T1).

Runs TLC (`$HOME/.local/bin/tlc` or `tlc` on `PATH`) exhaustively over all `aks-inference` protocol models
in `verification/tla/` under `flock /tmp/aks-tla.lock` with temporary `-metadir` cleanup
(zero `states/` directories left in the repository), asserting:
  1. `Model checking completed. No error has been found.`
  2. Zero deadlocks, zero invariant violations, zero temporal/liveness violations.
  3. Non-trivial distinct state exploration (> 0 states generated & distinct).
  4. Optional `--selftest`: mutates a temporary copy of EVERY model with one real protocol bug
     (dropped mbarrier parity flip, premature odometer barrier release, leaked KV page on rollback,
     skipped Wave-6 `B_ROW_META_PTR # 0` guard letting a stale `B_NUM_ROWS` override solo verify)
     and asserts TLC rejects all 4 with a real counterexample trace (anti-vacuity gate).

Usage:
  python3 -B tools/verify-tla-models.py [--selftest] [--model NAME ...] [--workers N] [--timeout S]
"""

from __future__ import annotations

import argparse
import fcntl
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    name: str
    tla_rel: str
    cfg_rel: str
    selftest_desc: str
    selftest_target: str
    selftest_replacement: str
    selftest_expected_patterns: tuple[str, ...]


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        name="TmaMbarrierRing",
        tla_rel="verification/tla/TmaMbarrierRing.tla",
        cfg_rel="verification/tla/TmaMbarrierRing.cfg",
        selftest_desc="drop producer mbarrier parity flip on ring wraparound",
        selftest_target="/\\ pEmptyPar' = 1 - pEmptyPar  \\* @SELFTEST_MUTATE_DROP_PARITY_FLIP@",
        selftest_replacement="/\\ pEmptyPar' = pEmptyPar  \\* MUTATED: dropped parity flip",
        selftest_expected_patterns=(
            "Invariant PhaseBitCoherence is violated",
            "Invariant NoOverwriteBeforeConsume is violated",
            "Invariant NoReadBeforeArrive is violated",
        ),
    ),
    ModelSpec(
        name="V10OdometerBarrier",
        tla_rel="verification/tla/V10OdometerBarrier.tla",
        cfg_rel="verification/tla/V10OdometerBarrier.cfg",
        selftest_desc="premature CTA barrier release one group early (done0 >= tgt - 1)",
        selftest_target="/\\ done0 >= tgt  \\* @SELFTEST_MUTATE_PREMATURE_RELEASE@",
        selftest_replacement="/\\ done0 >= tgt - 1  \\* MUTATED: premature release",
        selftest_expected_patterns=(
            "Invariant AllCTAsArrivedBeforePhaseRelease is violated",
            "Invariant NoPrematureReuse is violated",
        ),
    ),
    ModelSpec(
        name="SpecKvSessionLifecycle",
        tla_rel="verification/tla/SpecKvSessionLifecycle.tla",
        cfg_rel="verification/tla/SpecKvSessionLifecycle.cfg",
        selftest_desc="leak rejected speculative tail KV pages on rollback",
        selftest_target="/\\ freePages'    = freePages \\cup tailPages  \\* @SELFTEST_MUTATE_LEAK_ROLLBACK_PAGE@",
        selftest_replacement="/\\ freePages'    = freePages  \\* MUTATED: leaked tailPages on rollback",
        selftest_expected_patterns=(
            "Invariant PageConservation is violated",
            "Temporal properties were violated",
            "Deadlock reached",
        ),
    ),
    ModelSpec(
        name="Wave6SpecBatchPrefill",
        tla_rel="verification/tla/Wave6SpecBatchPrefill.tla",
        cfg_rel="verification/tla/Wave6SpecBatchPrefill.cfg",
        selftest_desc="skip gu_eff_live_rows B_ROW_META_PTR # 0 guard (stale B_NUM_ROWS overrides solo verify)",
        selftest_target="/\\ ptr # 0  \\* @SELFTEST_MUTATE_STALE_BNUMROWS@",
        selftest_replacement="/\\ TRUE  \\* MUTATED: skipped B_ROW_META_PTR guard",
        selftest_expected_patterns=(
            "Invariant SoloVerifyWidthExact is violated",
        ),
    ),
    ModelSpec(
        name="Wave8SinglePath",
        tla_rel="verification/tla/Wave8SinglePath.tla",
        cfg_rel="verification/tla/Wave8SinglePath.cfg",
        selftest_desc="pre-Wave-8 fused_step_advance ring_tail bug (newNCtx % WIN_CAP instead of newBase % WIN_CAP)",
        selftest_target="newTail  == newBase % WIN_CAP  \\* @SELFTEST_MUTATE_RING_TAIL_BUG@",
        selftest_replacement="newTail  == newNCtx % WIN_CAP  \\* MUTATED: pre-Wave-8 ring_tail bug",
        selftest_expected_patterns=(
            "Invariant RingTailMatchesPosBase is violated",
            "Invariant RingPhysicalSlotExact is violated",
        ),
    ),
)

RE_STATES = re.compile(
    r"(\d+)\s+states generated,\s+(\d+)\s+distinct states found,\s+(\d+)\s+states left on queue"
)


def find_tlc(explicit: str | None) -> str:
    candidates = [explicit] if explicit else []
    candidates.extend([
        str(Path.home() / ".local/bin/tlc"),
        shutil.which("tlc"),
    ])
    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(
        "TLC executable not found (checked --tlc, $HOME/.local/bin/tlc, PATH)"
    )


def run_tlc(
    tlc_bin: str,
    tla_path: Path,
    cfg_path: Path,
    workers: int,
    timeout_s: int,
) -> tuple[int, str, float]:
    meta_dir = Path(tempfile.mkdtemp(prefix=f"tlc_meta_{tla_path.stem}_", dir="/tmp"))
    t0 = time.monotonic()
    try:
        cmd = [
            tlc_bin,
            "-cleanup",
            "-workers",
            str(workers),
            "-metadir",
            str(meta_dir),
            "-config",
            str(cfg_path),
            str(tla_path),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(tla_path.parent),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_s,
        )
        return proc.returncode, proc.stdout, time.monotonic() - t0
    finally:
        shutil.rmtree(meta_dir, ignore_errors=True)


def parse_states(output: str) -> tuple[int, int, int]:
    matches = RE_STATES.findall(output)
    if not matches:
        return 0, 0, -1
    gen, dist, left = matches[-1]
    return int(gen), int(dist), int(left)


def check_clean_model(
    tlc_bin: str,
    repo_root: Path,
    spec: ModelSpec,
    workers: int,
    timeout_s: int,
    verbose: bool,
) -> tuple[bool, dict[str, object]]:
    tla_path = repo_root / spec.tla_rel
    cfg_path = repo_root / spec.cfg_rel
    if not tla_path.is_file() or not cfg_path.is_file():
        return False, {"error": f"missing {tla_path} or {cfg_path}"}

    rc, out, elapsed = run_tlc(tlc_bin, tla_path, cfg_path, workers, timeout_s)
    gen, dist, left = parse_states(out)
    ok = (
        rc == 0
        and "Model checking completed. No error has been found." in out
        and "Error:" not in out
        and "Deadlock reached" not in out
        and "Temporal properties were violated" not in out
        and gen > 0
        and dist > 0
        and left == 0
    )
    if verbose or not ok:
        print(f"--- TLC output ({spec.name}) [rc={rc}, {elapsed:.2f}s] ---")
        print(out.rstrip())
    return ok, {
        "name": spec.name,
        "rc": rc,
        "generated": gen,
        "distinct": dist,
        "left": left,
        "elapsed": elapsed,
    }


def check_selftest_mutation(
    tlc_bin: str,
    repo_root: Path,
    spec: ModelSpec,
    workers: int,
    timeout_s: int,
    verbose: bool,
) -> tuple[bool, str, float]:
    tla_src = (repo_root / spec.tla_rel).read_text(encoding="utf-8")
    cfg_src = (repo_root / spec.cfg_rel).read_text(encoding="utf-8")
    if spec.selftest_target not in tla_src:
        return False, f"mutation anchor missing in {spec.tla_rel}", 0.0
    mutated = tla_src.replace(spec.selftest_target, spec.selftest_replacement, 1)

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"tlc_selftest_{spec.name}_", dir="/tmp"))
    try:
        tmp_tla = tmp_dir / f"{spec.name}.tla"
        tmp_cfg = tmp_dir / f"{spec.name}.cfg"
        tmp_tla.write_text(mutated, encoding="utf-8")
        tmp_cfg.write_text(cfg_src, encoding="utf-8")
        rc, out, elapsed = run_tlc(tlc_bin, tmp_tla, tmp_cfg, workers, timeout_s)
        matched = next((p for p in spec.selftest_expected_patterns if p in out), None)
        caught = (
            rc != 0
            and "No error has been found." not in out
            and matched is not None
        )
        if verbose or not caught:
            print(f"--- TLC selftest ({spec.name}: {spec.selftest_desc}) [rc={rc}, {elapsed:.2f}s] ---")
            print(out.rstrip())
        diag = matched if matched else f"rc={rc}, unexpected output"
        return caught, diag, elapsed
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify TLA+ protocol models with TLC.")
    parser.add_argument("--tlc", default=None, help="Path to tlc executable")
    parser.add_argument("--model", action="append", default=[], help="Specific model name(s) to run")
    parser.add_argument("--workers", type=int, default=4, help="TLC worker threads (default: 4)")
    parser.add_argument("--timeout", type=int, default=60, help="Per-run TLC timeout in seconds")
    parser.add_argument("--selftest", action="store_true", help="Also verify bug mutations fail TLC")
    parser.add_argument("--no-flock", action="store_true", help="Skip /tmp/aks-tla.lock")
    parser.add_argument("--verbose", action="store_true", help="Print full TLC output")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    tlc_bin = find_tlc(args.tlc)

    selected = list(MODELS)
    if args.model:
        wanted = set(args.model)
        selected = [m for m in MODELS if m.name in wanted]
        unknown = wanted - {m.name for m in selected}
        if unknown:
            print(f"ERROR: unknown model(s): {sorted(unknown)}", file=sys.stderr)
            return 2

    lock_fd = None
    if not args.no_flock:
        lock_fd = open("/tmp/aks-tla.lock", "w", encoding="utf-8")
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)

    t_all = time.monotonic()
    all_ok = True
    try:
        print(f"=== TLA+ / TLC Verification Gate ({len(selected)} models, workers={args.workers}) ===")
        for spec in selected:
            ok, info = check_clean_model(
                tlc_bin, repo_root, spec, args.workers, args.timeout, args.verbose
            )
            status = "PASS" if ok else "FAIL"
            if "error" in info:
                print(f"  [{status}] {spec.name}: {info['error']}")
            else:
                print(
                    f"  [{status}] {spec.name:24s} "
                    f"generated={info['generated']:>8d}  distinct={info['distinct']:>7d}  "
                    f"deadlocks=0  time={info['elapsed']:.2f}s"
                )
            if not ok:
                all_ok = False

        if args.selftest:
            print("=== Anti-Vacuity Selftest (1 injected bug per model -> must produce counterexample) ===")
            for spec in selected:
                caught, diag, elapsed = check_selftest_mutation(
                    tlc_bin, repo_root, spec, args.workers, args.timeout, args.verbose
                )
                status = "CAUGHT" if caught else "MISSED"
                print(
                    f"  [{status}] {spec.name:24s} ({spec.selftest_desc}) -> {diag} [{elapsed:.2f}s]"
                )
                if not caught:
                    all_ok = False

        # Assert zero leftover `states/` directories inside repo.
        leftover_states = [
            p for p in (repo_root / "verification" / "tla").glob("**/states") if p.is_dir()
        ]
        if leftover_states:
            print(f"ERROR: leftover TLC states dirs in repo: {leftover_states}", file=sys.stderr)
            all_ok = False

        total_s = time.monotonic() - t_all
        print(f"=== TLA+ GATE {'PASS' if all_ok else 'FAIL'} ({total_s:.2f}s total) ===")
        return 0 if all_ok else 1
    finally:
        if lock_fd is not None:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
            lock_fd.close()


if __name__ == "__main__":
    sys.exit(main())

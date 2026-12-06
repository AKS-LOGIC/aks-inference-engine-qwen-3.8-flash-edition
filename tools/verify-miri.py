#!/usr/bin/env python3
"""
tools/verify-miri.py — Automated Rust Miri Undefined-Behavior & Aliasing CI Gate (Track S1).

Runs `cargo +nightly miri test -p aks-core --lib` with `MIRIFLAGS="-Zmiri-strict-provenance"`
under `flock /tmp/aks-miri.lock` (configurable via `--lock-file`) and `CARGO_BUILD_JOBS=16`,
using an isolated `CARGO_TARGET_DIR` (`<repo>/target/miri-verify` when unset) so Miri runs in
parallel with Kani without Cargo target lock contention, verifying all pure-Rust `aks-core`
modules (`capacity`, `scale_layout`, `bpe`, `chat`, `container` page-plan/bounds, `csf`,
`dsa_proto`, `gdn`, `ple`, `ple_table`, `qsa`, `qsa_runtime`, `prompt`, `preprocess`, `mmproj`,
`vit`, `yarn`, `safetensors`, `lib`) execute with:
  - 0 Undefined Behavior (UB)
  - 0 Stacked Borrows / provenance / aliasing violations
  - 0 memory leaks
  - 0 test failures

Automatically skips ONLY tests that require host OS files, real model checkpoints, `mmap`, or
multi-megabyte interpreter-prohibitive thread-pool benchmarks (never skips pure-Rust logic or
`unsafe` pointer/SWAR/layout tests).

Implements `--selftest`: compiles and runs 3 tiny standalone deliberate-UB Rust programs in `/tmp`
under `cargo +nightly miri test` (use-after-free, Stacked Borrows aliasing violation, out-of-bounds
`get_unchecked`) and asserts Miri catches ALL 3 with `rc != 0` and `Undefined Behavior`.

Usage:
  PYTHONDONTWRITEBYTECODE=1 python3 -B tools/verify-miri.py [--selftest] [--json] [--verbose]
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


DEFAULT_LOCK_FILE = "/tmp/aks-miri.lock"


# Wave 8 (`#420`/`#423`): `aks-core --lib` retains strictly pure-Rust Miri UB /
# strict-provenance / leak harnesses (`bpe`, `chat`, `prompt`, `capacity`, `csf`),
# with all arithmetic/layout/codec invariants proven symbolically in Kani/Z3/TLA+.
# Zero disk-IO, `mmap`, or heavy thread-pool skip filters are needed.
HOST_OS_MMAP_SKIPS: tuple[str, ...] = ()

HEAVY_INTERPRETER_SKIPS: tuple[str, ...] = ()

RE_TEST_RESULT = re.compile(
    r"test result:\s*(\w+)\.\s*(\d+)\s+passed;\s*(\d+)\s+failed;\s*(\d+)\s+ignored;\s*(\d+)\s+measured;\s*(\d+)\s+filtered out"
)
UB_MARKERS: tuple[str, ...] = (
    "Undefined Behavior:",
    "error: Undefined Behavior",
    "error: memory leaked",
    "memory leaked:",
    "Data race detected",
    "unsupported operation:",
)


def parse_miri_output(rc: int, output: str) -> dict[str, object]:
    m = RE_TEST_RESULT.findall(output)
    passed = failed = ignored = filtered = 0
    status_word = "missing"
    if m:
        status_word, p, f, ig, _meas, filt = m[-1]
        passed, failed, ignored, filtered = int(p), int(f), int(ig), int(filt)

    ub_hits = [tok for tok in UB_MARKERS if tok in output]
    ok = (
        rc == 0
        and status_word == "ok"
        and passed > 0
        and failed == 0
        and not ub_hits
    )
    reason = "clean (0 UB, 0 aliasing errors, 0 leaks)"
    if ub_hits:
        reason = f"Miri detected diagnostics: {ub_hits}"
    elif failed > 0:
        reason = f"{failed} test(s) failed under Miri"
    elif status_word != "ok" or passed == 0:
        reason = f"missing or zero-pass test summary (rc={rc}, status={status_word}, passed={passed})"
    elif rc != 0:
        reason = f"non-zero exit code rc={rc}"

    return {
        "ok": ok,
        "rc": rc,
        "passed": passed,
        "failed": failed,
        "ignored": ignored,
        "filtered": filtered,
        "ub_hits": ub_hits,
        "reason": reason,
    }


def run_miri_crate_tests(
    repo_root: Path,
    package: str,
    skips: tuple[str, ...],
    extra_filter: str | None,
    miri_flags: str,
    jobs: int,
    timeout_s: int,
) -> tuple[int, str, float]:
    cmd = [
        "cargo",
        "+nightly",
        "miri",
        "test",
        "-p",
        package,
        "--lib",
        "--",
        "--test-threads=1",
    ]
    if extra_filter:
        cmd.append(extra_filter)
    for sk in skips:
        cmd.extend(["--skip", sk])

    env = os.environ.copy()
    env["CARGO_BUILD_JOBS"] = str(max(1, jobs))
    env["MIRIFLAGS"] = miri_flags
    if not env.get("CARGO_TARGET_DIR"):
        env["CARGO_TARGET_DIR"] = str(repo_root / "target" / "miri-verify")
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout_s,
    )
    return proc.returncode, proc.stdout, time.monotonic() - t0


def run_selftest(miri_flags: str, jobs: int, timeout_s: int, verbose: bool) -> tuple[bool, list[dict[str, object]]]:
    """Compile & run 3 deliberate-UB Rust tests in /tmp under Miri and assert Miri catches all 3."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="miri_selftest_", dir="/tmp"))
    rows: list[dict[str, object]] = []
    all_ok = True
    try:
        (tmp_dir / "Cargo.toml").write_text(
            '[package]\nname = "miri_ub_selftest"\nversion = "0.1.0"\nedition = "2021"\n',
            encoding="utf-8",
        )
        src_dir = tmp_dir / "src"
        src_dir.mkdir(parents=True, exist_ok=True)
        (src_dir / "lib.rs").write_text(
            r"""
#[cfg(test)]
mod tests {
    #[test]
    fn ub_use_after_free() {
        let p: *const u32 = {
            let b = Box::new(0xDEAD_BEEFu32);
            &*b as *const u32
        };
        let _val = unsafe { *p };
    }

    #[test]
    fn ub_stacked_borrows_aliasing() {
        let mut x: u32 = 1;
        let r1: *mut u32 = &mut x;
        let r2: &mut u32 = &mut x;
        *r2 = 2;
        unsafe { *r1 = 3 };
        let _ = *r2;
    }

    #[test]
    fn ub_oob_slice_read() {
        let arr = [1u32, 2, 3, 4];
        let _v = unsafe { *arr.get_unchecked(8) };
    }
}
""",
            encoding="utf-8",
        )
        env = os.environ.copy()
        env["CARGO_BUILD_JOBS"] = str(jobs)
        env["MIRIFLAGS"] = miri_flags

        cases = [
            ("ub_use_after_free", "Undefined Behavior"),
            ("ub_stacked_borrows_aliasing", "Undefined Behavior"),
            ("ub_oob_slice_read", "Undefined Behavior"),
        ]
        for test_name, expected in cases:
            t0 = time.monotonic()
            proc = subprocess.run(
                [
                    "cargo",
                    "+nightly",
                    "miri",
                    "test",
                    "--",
                    "--exact",
                    f"tests::{test_name}",
                ],
                cwd=str(tmp_dir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout_s,
            )
            elapsed = time.monotonic() - t0
            parsed = parse_miri_output(proc.returncode, proc.stdout)
            caught = (proc.returncode != 0) and (not parsed["ok"]) and (expected in proc.stdout)
            diag_line = next(
                (
                    ln.strip()
                    for ln in proc.stdout.splitlines()
                    if "Undefined Behavior" in ln or "unsafe precondition" in ln
                ),
                parsed["reason"],
            )
            if verbose or not caught:
                print(f"--- Miri selftest {test_name} [rc={proc.returncode}, {elapsed:.2f}s] ---")
                print(proc.stdout.rstrip())
            rows.append(
                {
                    "name": test_name,
                    "caught": caught,
                    "rc": proc.returncode,
                    "diag": diag_line,
                    "elapsed_s": round(elapsed, 3),
                }
            )
            if not caught:
                all_ok = False
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return all_ok, rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Rust Miri UB / strict-provenance / leak check on aks-core."
    )
    parser.add_argument("--package", default="aks-core", help="Cargo package (default: aks-core)")
    parser.add_argument("--filter", default=None, help="Optional test name filter")
    parser.add_argument(
        "--miri-flags",
        default="-Zmiri-strict-provenance -Zmiri-deterministic-floats",
        help="MIRIFLAGS (default: -Zmiri-strict-provenance -Zmiri-deterministic-floats)",
    )
    parser.add_argument(
        "--include-heavy",
        action="store_true",
        help="Also run multi-KiB/matrix interpreter-heavy stress tests under Miri",
    )
    parser.add_argument("--jobs", type=int, default=16, help="CARGO_BUILD_JOBS (default: 16)")
    parser.add_argument("--timeout", type=int, default=300, help="Per-invocation timeout (s)")
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Also compile & run 3 deliberate-UB tests in /tmp and assert Miri catches all 3",
    )
    parser.add_argument(
        "--selftest-only",
        action="store_true",
        help="Run only --selftest (skip aks-core sweep)",
    )
    parser.add_argument(
        "--lock-file",
        default=DEFAULT_LOCK_FILE,
        help=f"Lock file path used unless --no-flock is set (default: {DEFAULT_LOCK_FILE})",
    )
    parser.add_argument(
        "--no-flock",
        action="store_true",
        help=f"Skip exclusive flock on --lock-file (default: {DEFAULT_LOCK_FILE})",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    parser.add_argument("--verbose", action="store_true", help="Print full Miri output")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    skips = HOST_OS_MMAP_SKIPS if args.include_heavy else (HOST_OS_MMAP_SKIPS + HEAVY_INTERPRETER_SKIPS)

    lock_fd = None
    if not args.no_flock and args.lock_file:
        lock_fd = open(args.lock_file, "a", encoding="utf-8")
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)

    t_all = time.monotonic()
    all_ok = True
    crate_report: dict[str, object] | None = None
    selftest_rows: list[dict[str, object]] = []

    try:
        if not args.selftest_only:
            if not args.json:
                print(
                    f"=== Rust Miri CI Gate (package={args.package}, "
                    f"MIRIFLAGS={args.miri_flags!r}, skipped_host_io={len(skips)}) ==="
                )
            rc, out, elapsed = run_miri_crate_tests(
                repo_root,
                args.package,
                skips,
                args.filter,
                args.miri_flags,
                args.jobs,
                args.timeout,
            )
            parsed = parse_miri_output(rc, out)
            parsed["elapsed_s"] = round(elapsed, 3)
            parsed["skipped_count"] = len(skips)
            crate_report = parsed
            if not parsed["ok"]:
                all_ok = False
            if (args.verbose or not parsed["ok"]) and not args.json:
                print(out.rstrip())
            if not args.json:
                status = "PASS" if parsed["ok"] else "FAIL"
                print(
                    f"  [{status}] {args.package:16s} "
                    f"passed={parsed['passed']:>3d}  failed={parsed['failed']}  "
                    f"filtered={parsed['filtered']:>2d}  ub={len(parsed['ub_hits'])}  "
                    f"time={elapsed:.2f}s  ({parsed['reason']})"
                )

        if args.selftest or args.selftest_only:
            if not args.json:
                print(
                    "=== Anti-Vacuity Selftest (3 deliberate-UB Rust programs in /tmp -> Miri must reject all 3) ==="
                )
            st_ok, selftest_rows = run_selftest(
                args.miri_flags, args.jobs, args.timeout, args.verbose
            )
            if not st_ok:
                all_ok = False
            if not args.json:
                for row in selftest_rows:
                    status = "CAUGHT" if row["caught"] else "MISSED"
                    print(
                        f"  [{status}] {str(row['name']):28s} [rc={row['rc']}, {row['elapsed_s']:.2f}s] -> {row['diag']}"
                    )

        total_s = time.monotonic() - t_all
        if args.json:
            print(
                json.dumps(
                    {
                        "pass": all_ok,
                        "total_s": round(total_s, 3),
                        "miri_flags": args.miri_flags,
                        "crate": crate_report,
                        "selftest": selftest_rows,
                    },
                    indent=2,
                )
            )
        else:
            print(f"=== MIRI GATE {'PASS' if all_ok else 'FAIL'} ({total_s:.2f}s total) ===")
        return 0 if all_ok else 1
    finally:
        if lock_fd is not None:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
            lock_fd.close()


if __name__ == "__main__":
    sys.exit(main())

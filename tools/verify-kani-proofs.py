#!/usr/bin/env python3
"""tools/verify-kani-proofs.py — Automated Kani formal-verification CI gate for aks-inference.

Discovers every `#[kani::proof]` harness in `aks-core` and `aks-engine`, runs `cargo kani`
under bounded timeouts (and optional `/tmp/aks-kani.lock` serialization via `--flock`),
and strictly asserts:

  1. Zero failing harnesses and zero failing CBMC checks (`0 failed`).
  2. Zero undetermined CBMC checks (`0 undetermined`).
  3. Every source `#[kani::proof]` harness was actually executed and reached
     `VERIFICATION:- SUCCESSFUL` (no silently skipped proofs).
  4. Optional `--selftest` runs offline parser/discovery unit checks AND executes a live
     isolated Kani negative-mutation self-test in a temporary scratch crate, proving that
     Kani rejects a failing assertion (`VERIFICATION:- FAILED`) and accepts a valid one.

Exit codes:
  0 — All selected active packages PASSED every gate.
  1 — One or more packages FAILED a gate (or `--strict-packages` found 0 harnesses).
  2 — Missing `cargo-kani` toolchain or invalid invocation.
"""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOCK_FILE = "/tmp/aks-kani.lock"

PACKAGE_SRC_ROOTS: dict[str, Path] = {
    "aks-core": REPO_ROOT / "crates" / "core" / "src",
    "aks-engine": REPO_ROOT / "crates" / "engine" / "src",
}

RE_KANI_PROOF_ATTR = re.compile(r"#\s*\[\s*kani\s*::\s*proof\s*\]")
RE_FN_DECL = re.compile(r"\b(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*[<(]")
RE_CHECKING_HARNESS = re.compile(r"^\s*Checking harness\s+([^\s.]+)\.{3}\s*$")
RE_VERIF_RESULT = re.compile(r"^\s*VERIFICATION:-\s+(SUCCESSFUL|FAILED)\s*$")
RE_CHECKS_FAILED = re.compile(r"\*\*\s*(\d+)\s+of\s+(\d+)\s+failed\b(?:\s*\((\d+)\s+undetermined\))?")
RE_UNDETERMINED_LINE = re.compile(r"\b(\d+)\s+undetermined\b", re.IGNORECASE)
RE_COMPLETE_SUMMARY = re.compile(
    r"Complete\s*-\s*(\d+)\s+successfully verified harnesses,\s*(\d+)\s+failures,\s*(\d+)\s+total\."
)


@dataclasses.dataclass
class HarnessOutcome:
    full_name: str
    short_name: str
    status: str  # SUCCESSFUL, FAILED, UNKNOWN
    failed_checks: int = 0
    total_checks: int = 0
    undetermined_checks: int = 0


@dataclasses.dataclass
class PackageResult:
    package: str
    status: str  # PASS, FAIL, SKIP
    source_harnesses: list[str] = dataclasses.field(default_factory=list)
    outcomes: list[HarnessOutcome] = dataclasses.field(default_factory=list)
    verified_count: int = 0
    failed_harnesses: int = 0
    failed_checks: int = 0
    undetermined_checks: int = 0
    total_checks: int = 0
    elapsed_s: float = 0.0
    errors: list[str] = dataclasses.field(default_factory=list)


# ------------------------------------------------------------------ discovery


def strip_rust_comments(src: str) -> str:
    """Strip // and /* */ comments while preserving line structure."""
    out: list[str] = []
    i = 0
    n = len(src)
    in_str = False
    escape = False
    while i < n:
        ch = src[i]
        if in_str:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if src[i] == "/" and i + 1 < n and src[i + 1] == "*":
                    depth += 1
                    i += 2
                elif src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def discover_kani_harnesses_in_file(rs_path: Path) -> list[str]:
    """Return every `#[kani::proof]` function name in a single Rust source file."""
    if not rs_path.is_file():
        return []
    cleaned = strip_rust_comments(rs_path.read_text(encoding="utf-8", errors="replace"))
    harnesses: list[str] = []
    for m in RE_KANI_PROOF_ATTR.finditer(cleaned):
        tail = cleaned[m.end() : m.end() + 1000]
        fn_m = RE_FN_DECL.search(tail)
        if fn_m:
            name = fn_m.group(1)
            if name not in harnesses:
                harnesses.append(name)
    return harnesses


def discover_package_harnesses(src_root: Path) -> list[str]:
    """Scan all `.rs` files under `src_root` for `#[kani::proof]` harnesses."""
    if not src_root.is_dir():
        return []
    found: list[str] = []
    for rs in sorted(src_root.rglob("*.rs")):
        for name in discover_kani_harnesses_in_file(rs):
            if name not in found:
                found.append(name)
    return found


# --------------------------------------------------------------- output parser


def parse_kani_output(text: str) -> tuple[list[HarnessOutcome], tuple[int, int, int] | None]:
    """Parse Kani CLI stdout/stderr into per-harness outcomes and final summary triple."""
    outcomes: list[HarnessOutcome] = []
    cur: HarnessOutcome | None = None
    summary_triple: tuple[int, int, int] | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        m_chk = RE_CHECKING_HARNESS.match(line)
        if m_chk:
            if cur is not None:
                outcomes.append(cur)
            full = m_chk.group(1)
            short = full.rsplit("::", 1)[-1]
            cur = HarnessOutcome(full_name=full, short_name=short, status="UNKNOWN")
            continue

        m_fail = RE_CHECKS_FAILED.search(line)
        if m_fail and cur is not None:
            cur.failed_checks = int(m_fail.group(1))
            cur.total_checks = int(m_fail.group(2))
            if m_fail.group(3) is not None:
                cur.undetermined_checks = max(cur.undetermined_checks, int(m_fail.group(3)))
            m_u = RE_UNDETERMINED_LINE.search(line)
            if m_u:
                cur.undetermined_checks = max(cur.undetermined_checks, int(m_u.group(1)))
            continue

        if cur is not None and "undetermined" in line.lower():
            m_u = RE_UNDETERMINED_LINE.search(line)
            if m_u:
                cur.undetermined_checks = max(cur.undetermined_checks, int(m_u.group(1)))

        m_res = RE_VERIF_RESULT.match(line)
        if m_res:
            if cur is None:
                cur = HarnessOutcome(full_name="<single>", short_name="<single>", status=m_res.group(1))
            else:
                cur.status = m_res.group(1)
            continue

        m_sum = RE_COMPLETE_SUMMARY.search(line)
        if m_sum:
            summary_triple = (int(m_sum.group(1)), int(m_sum.group(2)), int(m_sum.group(3)))

    if cur is not None:
        outcomes.append(cur)

    return outcomes, summary_triple


# ------------------------------------------------------------------ execution


def make_kani_env(jobs: int) -> dict[str, str]:
    env = dict(os.environ)
    cargo_bin = str(Path.home() / ".cargo" / "bin")
    cur_path = env.get("PATH", "")
    if cargo_bin not in cur_path.split(":"):
        env["PATH"] = f"{cargo_bin}:{cur_path}" if cur_path else cargo_bin
    env["CARGO_BUILD_JOBS"] = str(max(1, jobs))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


class OptionalFileLock:
    """Opt-in exclusive flock wrapper (`/tmp/aks-kani.lock`)."""

    def __init__(self, path: str | None) -> None:
        self._path = path
        self._fh: Any = None

    def __enter__(self) -> None:
        if self._path:
            self._fh = open(self._path, "w")
            fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX)

    def __exit__(self, *_exc: Any) -> None:
        if self._fh is not None:
            try:
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            finally:
                self._fh.close()
                self._fh = None


def run_cmd_bounded(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    timeout_s: int,
) -> tuple[int, str, str, bool]:
    """Run a subprocess in its own process group so timeouts or signals kill child CBMC/rustc trees."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )

    def _kill_group() -> None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)

    def _on_signal(signum: int, _frame: Any) -> None:
        _kill_group()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
        return proc.returncode, stdout or "", stderr or "", False
    except subprocess.TimeoutExpired:
        _kill_group()
        stdout, stderr = proc.communicate()
        return -9, stdout or "", stderr or "", True
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)


def check_kani_installed(env: dict[str, str]) -> tuple[bool, str]:
    cargo_kani = shutil.which("cargo-kani", path=env.get("PATH", ""))
    cargo = shutil.which("cargo", path=env.get("PATH", ""))
    if not cargo or not cargo_kani:
        return False, "cargo-kani not found on PATH (expected ~/.cargo/bin/cargo-kani)"
    rc, out, err, timed_out = run_cmd_bounded(
        [cargo, "kani", "--version"], REPO_ROOT, env, timeout_s=30
    )
    if timed_out or rc != 0:
        return False, f"cargo kani --version failed (rc={rc}): {(out + err).strip()}"
    return True, (out + err).strip()


def verify_package(
    package: str,
    repo_root: Path,
    harness_filter: str | None,
    lock_file: str | None,
    jobs: int,
    timeout_s: int,
    strict_packages: bool,
    verbose: bool,
) -> PackageResult:
    t0 = time.monotonic()
    src_root = PACKAGE_SRC_ROOTS[package]
    source_harnesses = discover_package_harnesses(src_root)
    if harness_filter:
        expected = [h for h in source_harnesses if h == harness_filter or harness_filter in h]
    else:
        expected = list(source_harnesses)

    res = PackageResult(
        package=package,
        status="FAIL",
        source_harnesses=expected,
    )

    if not source_harnesses:
        if strict_packages:
            res.errors.append(f"no #[kani::proof] harnesses discovered under {src_root}")
            res.status = "FAIL"
        else:
            res.status = "SKIP"
        res.elapsed_s = time.monotonic() - t0
        return res

    if harness_filter and not expected:
        res.errors.append(
            f"requested harness `{harness_filter}` not found in {package} (available: {source_harnesses})"
        )
        res.elapsed_s = time.monotonic() - t0
        return res

    env = make_kani_env(jobs=jobs)
    cmd = ["cargo", "kani", "-p", package]
    if harness_filter:
        cmd.extend(["--harness", harness_filter])

    with OptionalFileLock(lock_file):
        rc, stdout, stderr, timed_out = run_cmd_bounded(cmd, repo_root, env, timeout_s=timeout_s)

    combined = stdout + "\n" + stderr
    if verbose:
        sys.stderr.write(f"--- [{package}] {' '.join(cmd)} ---\n{combined}\n")

    if timed_out:
        res.errors.append(f"`{' '.join(cmd)}` timed out after {timeout_s}s")
        res.elapsed_s = time.monotonic() - t0
        return res

    outcomes, summary_triple = parse_kani_output(combined)
    res.outcomes = outcomes
    res.verified_count = sum(1 for o in outcomes if o.status == "SUCCESSFUL")
    res.failed_harnesses = sum(1 for o in outcomes if o.status != "SUCCESSFUL")
    res.failed_checks = sum(o.failed_checks for o in outcomes)
    res.undetermined_checks = sum(o.undetermined_checks for o in outcomes)
    res.total_checks = sum(o.total_checks for o in outcomes)

    if rc != 0:
        res.errors.append(f"`{' '.join(cmd)}` exited with code {rc}: {combined.strip()[-800:]}")
    if summary_triple is not None:
        s_ok, s_fail, s_tot = summary_triple
        if s_fail > 0:
            res.errors.append(f"Kani summary reported {s_fail} failing harness(es) out of {s_tot}")
        if s_ok != s_tot:
            res.errors.append(f"Kani summary verified {s_ok}/{s_tot} harnesses (expected 100%)")
    if res.failed_harnesses > 0:
        bad = [o.full_name for o in outcomes if o.status != "SUCCESSFUL"]
        res.errors.append(f"harness(es) did not succeed: {bad}")
    if res.failed_checks > 0:
        res.errors.append(f"detected {res.failed_checks} failed CBMC check(s)")
    if res.undetermined_checks > 0:
        res.errors.append(f"detected {res.undetermined_checks} undetermined CBMC check(s)")

    executed_names = {o.short_name for o in outcomes if o.status == "SUCCESSFUL"}
    missing = [h for h in expected if h not in executed_names]
    if missing:
        res.errors.append(
            f"discovered #[kani::proof] harness(es) not verified as SUCCESSFUL: {missing}"
        )
    if res.verified_count == 0:
        res.errors.append("zero verified harnesses observed in Kani output")

    res.status = "PASS" if not res.errors else "FAIL"
    res.elapsed_s = time.monotonic() - t0
    return res


# ------------------------------------------------------------------ selftest


def run_selftest(lock_file: str | None, jobs: int, timeout_s: int, verbose: bool) -> tuple[bool, list[str]]:
    """Run offline parser/discovery checks AND a live Kani negative-assertion self-test."""
    notes: list[str] = []

    # 1. Offline discovery + parser checks
    sample_rs = (
        "// #[kani::proof] fn commented_out() {}\n"
        "#[kani::proof]\n"
        "#[kani::unwind(4)]\n"
        "fn harness_alpha() {}\n"
        "#[kani::proof]\n"
        "pub fn harness_beta() {}\n"
    )
    with tempfile.TemporaryDirectory(prefix="verify_kani_selftest_parse_") as td:
        p = Path(td) / "sample.rs"
        p.write_text(sample_rs, encoding="utf-8")
        found = discover_kani_harnesses_in_file(p)
        if found != ["harness_alpha", "harness_beta"]:
            return False, [f"discovery mismatch: got {found}"]

    sample_out = (
        "Checking harness kani_proofs::harness_alpha...\n"
        "** 0 of 12 failed (1 unreachable)\n"
        "VERIFICATION:- SUCCESSFUL\n"
        "Checking harness kani_proofs::harness_beta...\n"
        "** 1 of 9 failed (1 unreachable, 2 undetermined)\n"
        "VERIFICATION:- FAILED\n"
        "Complete - 1 successfully verified harnesses, 1 failures, 2 total.\n"
    )
    parsed, triple = parse_kani_output(sample_out)
    if (
        len(parsed) != 2
        or parsed[0].status != "SUCCESSFUL"
        or parsed[0].total_checks != 12
        or parsed[1].status != "FAILED"
        or parsed[1].failed_checks != 1
        or parsed[1].undetermined_checks != 2
        or triple != (1, 1, 2)
    ):
        return False, [f"parser unit check failed: parsed={parsed!r}, triple={triple!r}"]
    notes.append("offline discovery + parser unit check: PASS")

    # 2. Live Kani negative-assertion self-test in an isolated scratch crate
    env = make_kani_env(jobs=jobs)
    with tempfile.TemporaryDirectory(prefix="verify_kani_selftest_live_") as td:
        root = Path(td)
        (root / "src").mkdir(parents=True)
        (root / "Cargo.toml").write_text(
            '[package]\nname = "kani_selftest_scratch"\nversion = "0.1.0"\nedition = "2021"\n',
            encoding="utf-8",
        )
        (root / "src" / "lib.rs").write_text(
            "#[cfg(kani)]\n"
            "mod selftest_proofs {\n"
            "    #[kani::proof]\n"
            "    fn selftest_pass_bounded_add() {\n"
            "        let x: u32 = kani::any();\n"
            "        kani::assume(x < 100);\n"
            "        assert!(x + 1 > x);\n"
            "    }\n"
            "    #[kani::proof]\n"
            "    fn selftest_must_fail_contradiction() {\n"
            "        let x: u32 = kani::any();\n"
            "        kani::assume(x < 100);\n"
            "        assert!(x + 1 == x);\n"
            "    }\n"
            "}\n",
            encoding="utf-8",
        )
        with OptionalFileLock(lock_file):
            rc, stdout, stderr, timed_out = run_cmd_bounded(
                ["cargo", "kani"], root, env, timeout_s=min(timeout_s, 180)
            )
        combined = stdout + "\n" + stderr
        if verbose:
            sys.stderr.write(f"--- [selftest] cargo kani ---\n{combined}\n")
        if timed_out:
            return False, notes + ["live Kani selftest timed out"]
        live_outcomes, live_triple = parse_kani_output(combined)
        by_name = {o.short_name: o for o in live_outcomes}
        pass_ok = (
            "selftest_pass_bounded_add" in by_name
            and by_name["selftest_pass_bounded_add"].status == "SUCCESSFUL"
            and by_name["selftest_pass_bounded_add"].undetermined_checks == 0
        )
        fail_ok = (
            "selftest_must_fail_contradiction" in by_name
            and by_name["selftest_must_fail_contradiction"].status == "FAILED"
            and by_name["selftest_must_fail_contradiction"].failed_checks >= 1
        )
        if rc == 0 or not pass_ok or not fail_ok or live_triple != (1, 1, 2):
            return False, notes + [
                f"live Kani negative selftest unexpected result: rc={rc}, "
                f"triple={live_triple}, outcomes={live_outcomes!r}"
            ]
        notes.append(
            "live Kani anti-vacuity selftest (1 PASS + 1 intentional VERIFICATION:- FAILED): PASS"
        )

    return True, notes


# --------------------------------------------------------------- reporting


def format_summary_table(results: list[PackageResult]) -> str:
    hdr = (
        f"{'package':<14} {'source':>6} {'verified':>8} {'failed':>6} "
        f"{'checks':>7} {'fail_chk':>8} {'undet':>5} {'status':>6} {'time':>7}"
    )
    sep = "-" * len(hdr)
    lines = [hdr, sep]
    for r in results:
        lines.append(
            f"{r.package:<14} {len(r.source_harnesses):>6d} {r.verified_count:>8d} "
            f"{r.failed_harnesses:>6d} {r.total_checks:>7d} {r.failed_checks:>8d} "
            f"{r.undetermined_checks:>5d} {r.status:>6} {r.elapsed_s:>6.1f}s"
        )
    lines.append(sep)
    active = [r for r in results if r.status != "SKIP"]
    passed = sum(1 for r in active if r.status == "PASS")
    skipped = sum(1 for r in results if r.status == "SKIP")
    lines.append(
        f"TOTAL: {passed}/{len(active)} active packages PASS ({skipped} skipped), "
        f"{sum(r.verified_count for r in active)} verified harnesses, "
        f"{sum(r.failed_harnesses for r in active)} failed harnesses, "
        f"{sum(r.failed_checks for r in active)} failed checks, "
        f"{sum(r.undetermined_checks for r in active)} undetermined checks"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Automated Kani formal-verification CI gate for aks-core and aks-engine."
    )
    ap.add_argument(
        "--package",
        choices=["all", "aks-core", "aks-engine"],
        default="all",
        help="Workspace package(s) to verify (default: all).",
    )
    ap.add_argument(
        "--harness",
        default=None,
        help="Optional single harness name to verify.",
    )
    ap.add_argument(
        "--flock",
        action="store_true",
        help=f"Serialize Kani builds under exclusive flock ({DEFAULT_LOCK_FILE}).",
    )
    ap.add_argument(
        "--lock-file",
        default=DEFAULT_LOCK_FILE,
        help=f"Lock file path used with --flock (default: {DEFAULT_LOCK_FILE}).",
    )
    ap.add_argument(
        "--jobs",
        type=int,
        default=16,
        help="CARGO_BUILD_JOBS concurrency cap (default: 16).",
    )
    ap.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Per-package Kani timeout in seconds (default: 300).",
    )
    ap.add_argument(
        "--strict-packages",
        action="store_true",
        help="Fail if any selected package has 0 discovered #[kani::proof] harnesses.",
    )
    ap.add_argument(
        "--selftest",
        action="store_true",
        help="Run offline parser/discovery tests plus a live Kani negative-assertion self-test.",
    )
    ap.add_argument(
        "--selftest-only",
        action="store_true",
        help="Run only --selftest and exit without running workspace package harnesses.",
    )
    ap.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary to stdout.",
    )
    ap.add_argument(
        "--verbose",
        action="store_true",
        help="Echo full cargo kani stdout/stderr to stderr.",
    )
    args = ap.parse_args(argv)

    env = make_kani_env(jobs=args.jobs)
    ok_kani, version_str = check_kani_installed(env)
    if not ok_kani:
        sys.stderr.write(f"ERROR: {version_str}\n")
        return 2

    lock_path = args.lock_file if args.flock else None
    selftest_ok: bool | None = None
    selftest_notes: list[str] = []

    if args.selftest or args.selftest_only:
        selftest_ok, selftest_notes = run_selftest(
            lock_file=lock_path,
            jobs=args.jobs,
            timeout_s=args.timeout,
            verbose=args.verbose,
        )
        if not selftest_ok:
            if args.json:
                print(
                    json.dumps(
                        {
                            "kani_version": version_str,
                            "selftest_ok": False,
                            "selftest_notes": selftest_notes,
                            "results": [],
                        },
                        indent=2,
                    )
                )
            else:
                for n in selftest_notes:
                    sys.stderr.write(f"[selftest] {n}\n")
            return 1
        if args.selftest_only:
            if args.json:
                print(
                    json.dumps(
                        {
                            "kani_version": version_str,
                            "selftest_ok": True,
                            "selftest_notes": selftest_notes,
                        },
                        indent=2,
                    )
                )
            else:
                print(f"Kani: {version_str}")
                for n in selftest_notes:
                    print(f"[selftest] {n}")
            return 0

    packages = ["aks-core", "aks-engine"] if args.package == "all" else [args.package]
    strict = args.strict_packages or (args.package != "all")
    results: list[PackageResult] = []
    for pkg in packages:
        results.append(
            verify_package(
                package=pkg,
                repo_root=REPO_ROOT,
                harness_filter=args.harness,
                lock_file=lock_path,
                jobs=args.jobs,
                timeout_s=args.timeout,
                strict_packages=strict,
                verbose=args.verbose,
            )
        )

    active = [r for r in results if r.status != "SKIP"]
    all_pass = bool(active) and all(r.status == "PASS" for r in active)

    if args.json:
        payload: dict[str, Any] = {
            "kani_version": version_str,
            "all_pass": all_pass,
            "results": [dataclasses.asdict(r) for r in results],
        }
        if selftest_ok is not None:
            payload["selftest_ok"] = selftest_ok
            payload["selftest_notes"] = selftest_notes
        print(json.dumps(payload, indent=2))
    else:
        print(f"Kani: {version_str}")
        for n in selftest_notes:
            print(f"[selftest] {n}")
        print(format_summary_table(results))
        for r in results:
            if r.errors:
                print(f"\n[{r.package}] ERRORS:")
                for err in r.errors:
                    print(f"  - {err}")

    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

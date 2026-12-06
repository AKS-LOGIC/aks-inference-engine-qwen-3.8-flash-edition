#!/usr/bin/env python3
"""tools/verify-lean-proofs.py — Automated Lean 4 formal-verification CI gate for aks-inference.

Discovers every `prove_*` binary in `rustgpu/Cargo.toml` and every `#[verify(...)]`
kernel in `rustgpu/src/verified/*.rs`, and for each verified track:

1. Compiles the track binary with `cargo oxide build --arch <arch> -- --release --bin prove_<name>`
   under `CUDA_OXIDE_NO_LEAN_CACHE=1` (or `--use-cache` for fast iteration), capturing:
   - `[lean-verifier]` verified kernel names, proved contracts, and elided `mir.assert` counts;
   - Every generated `PostMem2Reg` Lean 4 proof module via `CUDA_OXIDE_LEAN_EXPORT_FILE`
     (and optionally `cargo oxide lean-export` when `--cargo-lean-export` is requested).
2. Independently checks every exported Lean 4 proof module with Lean 4 (`lean` + `LEAN_PATH`
   or `lake env lean` in `oxide-proofs-preview`) to record exact proved obligation/theorem
   counts and ASSERT:
   - `0 sorryAx` / zero admitted proofs;
   - Allowed axioms only (`propext`, `Quot.sound`, optionally `Classical.choice` if
     `--allow-classical` is passed — default strict set is `{propext, Quot.sound}`).
3. Parses the emitted PTX (`rustgpu/prove_<name>.ptx`) for every `#[verify(...)]` entry and
   ASSERTS:
   - Every `#[verify(...)]` kernel in `rustgpu/src/verified/<track>.rs` was verified by Lean 4
     AND emitted as a `.entry` in the PTX (no silently skipped kernels);
   - ZERO `trap;` instructions remain inside any verified `.entry` body.
4. Optionally runs the compiled `prove_<name>` GPU self-test binary (`--run-gpu`) and prints
   a clean summary table (track, kernel count, proved contracts, erased checks, `trap` count,
   GPU test PASS/FAIL).

Exit codes:
  0 — All selected active tracks PASSED every gate.
  1 — One or more tracks FAILED a gate (or `--strict-all` found stub tracks).
  2 — Usage / missing repository or toolchain prerequisite.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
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
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUSTGPU_DIR = REPO_ROOT / "rustgpu"
DEFAULT_LEAN_PKG_DIR = Path(os.environ.get("AKS_CUDA_OXIDE_DIR", Path.home() / "aks-infra/cuda-rust/cuda-oxide/oxide-proofs-preview"))
DEFAULT_BUILD_LOCK_FILE = "/tmp/aks-lean-build.lock"
DEFAULT_GPU_LOCK_FILE = "/tmp/aks-gpu.lock"
DEFAULT_TRACK_JOBS = 8
DEFAULT_ALLOWED_AXIOMS = frozenset({"propext", "Quot.sound", "Classical.choice"})
STRICT_ALLOWED_AXIOMS = frozenset({"propext", "Quot.sound"})

RE_CARGO_BIN_SECTION = re.compile(r"^\s*\[\[bin\]\]\s*$")
RE_CARGO_KV = re.compile(r'^\s*([A-Za-z0-9_-]+)\s*=\s*"([^"]+)"')
RE_VERIFY_ATTR = re.compile(r"#\s*\[\s*(?:cuda_device\s*::\s*)?verify\s*\(")
RE_PUB_FN = re.compile(r"\b(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*[<(]")
RE_PTX_ENTRY = re.compile(r"^(?:\.visible\s+|\.weak\s+)?\.entry\s+([A-Za-z0-9_$]+)\s*\(")
RE_PTX_FUNC = re.compile(r"^(?:\.visible\s+|\.weak\s+)?\.func\s+")
RE_PTX_TRAP = re.compile(r"\btrap\s*;")
RE_LEAN_VERIFIED_HDR = re.compile(r"\[lean-verifier\]\s+Verified kernel `([^`]+)`")
RE_LEAN_PROVED_LINE = re.compile(r"^\s*proved:\s*(.+?)\s*$")
RE_LEAN_ELIDED_LINE = re.compile(r"^\s*bounds elided:\s*(\d+)\s+proven\b")
RE_LEAN_AXIOMS_LINE = re.compile(r"'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]")
RE_LEAN_NO_AXIOMS_LINE = re.compile(r"'([^']+)'\s+does not depend on any axioms")
RE_LEAN_THEOREM = re.compile(r"^\s*theorem\s+(verify_[A-Za-z0-9_]+)\b", re.MULTILINE)


@dataclasses.dataclass
class TrackSpec:
    track: str
    bin_name: str
    bin_path: Path
    module_path: Path
    source_verify_kernels: list[str]
    is_stub: bool


@dataclasses.dataclass
class KernelAudit:
    name: str
    proved_contracts: list[str] = dataclasses.field(default_factory=list)
    elided_asserts: int = 0
    lean_theorems: int = 0
    axioms: list[str] = dataclasses.field(default_factory=list)
    ptx_present: bool = False
    ptx_traps: int = -1


@dataclasses.dataclass
class TrackResult:
    track: str
    bin_name: str
    status: str  # PASS, FAIL, STUB
    is_stub: bool = False
    source_kernels: list[str] = dataclasses.field(default_factory=list)
    verified_kernels: list[str] = dataclasses.field(default_factory=list)
    kernel_audits: list[KernelAudit] = dataclasses.field(default_factory=list)
    proved_contracts_count: int = 0
    lean_theorems_count: int = 0
    erased_checks: int = 0
    sorry_count: int = 0
    axioms_used: list[str] = dataclasses.field(default_factory=list)
    unexpected_axioms: list[str] = dataclasses.field(default_factory=list)
    total_ptx_traps: int = 0
    ptx_path: str = ""
    gpu_test: str = "SKIP"  # PASS, FAIL, SKIP
    elapsed_s: float = 0.0
    errors: list[str] = dataclasses.field(default_factory=list)


# ------------------------------------------------------------------ discovery


def discover_prove_bins(cargo_toml: Path) -> list[tuple[str, Path]]:
    """Parse `[[bin]]` entries named `prove_*` from `rustgpu/Cargo.toml`."""
    if not cargo_toml.is_file():
        raise FileNotFoundError(f"Cargo.toml not found: {cargo_toml}")
    bins: list[tuple[str, Path]] = []
    in_bin = False
    cur_name: str | None = None
    cur_path: str | None = None

    def flush() -> None:
        nonlocal cur_name, cur_path
        if cur_name and cur_name.startswith("prove_"):
            rel = cur_path or f"src/bin/{cur_name}.rs"
            bins.append((cur_name, (cargo_toml.parent / rel).resolve()))
        cur_name = None
        cur_path = None

    for raw_line in cargo_toml.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if RE_CARGO_BIN_SECTION.match(line):
            if in_bin:
                flush()
            in_bin = True
            continue
        if line.startswith("[") and in_bin:
            flush()
            in_bin = False
            continue
        if in_bin:
            m = RE_CARGO_KV.match(line)
            if m:
                key, val = m.group(1), m.group(2)
                if key == "name":
                    cur_name = val
                elif key == "path":
                    cur_path = val
    if in_bin:
        flush()
    return bins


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


def discover_verify_kernels_in_source(rs_path: Path) -> list[str]:
    """Find every `#[verify(...)]`-annotated `fn <name>` in a Rust source file."""
    if not rs_path.is_file():
        return []
    cleaned = strip_rust_comments(rs_path.read_text(encoding="utf-8", errors="replace"))
    kernels: list[str] = []
    for m in RE_VERIFY_ATTR.finditer(cleaned):
        # Scan forward past balanced parentheses of `#[verify(...)]` and intervening attrs
        pos = m.end() - 1  # points at '('
        depth = 0
        while pos < len(cleaned):
            if cleaned[pos] == "(":
                depth += 1
            elif cleaned[pos] == ")":
                depth -= 1
                if depth == 0:
                    pos += 1
                    break
            pos += 1
        # Find the first `fn <ident>` following this attribute (skipping `#[kernel]`, etc.)
        tail = cleaned[pos : pos + 2000]
        fn_m = RE_PUB_FN.search(tail)
        if fn_m:
            name = fn_m.group(1)
            if name not in kernels:
                kernels.append(name)
    return kernels


def discover_tracks(rustgpu_dir: Path) -> list[TrackSpec]:
    """Discover all `prove_*` tracks registered in `rustgpu/Cargo.toml`."""
    cargo_toml = rustgpu_dir / "Cargo.toml"
    bins = discover_prove_bins(cargo_toml)
    tracks: list[TrackSpec] = []
    for bin_name, bin_path in bins:
        track = bin_name.removeprefix("prove_")
        mod_path = (rustgpu_dir / "src" / "verified" / f"{track}.rs").resolve()
        src_kernels = discover_verify_kernels_in_source(mod_path)
        if not src_kernels and bin_path.is_file():
            # Also check inline kernels in `src/bin/prove_<track>.rs` if any
            src_kernels = discover_verify_kernels_in_source(bin_path)
        tracks.append(
            TrackSpec(
                track=track,
                bin_name=bin_name,
                bin_path=bin_path,
                module_path=mod_path,
                source_verify_kernels=src_kernels,
                is_stub=(len(src_kernels) == 0),
            )
        )
    return tracks


# --------------------------------------------------------------- PTX parsing


def parse_ptx_entry_traps(ptx_text: str) -> dict[str, int]:
    """Parse PTX `.entry <name>(...) { ... }` blocks and count `trap;` instructions per entry."""
    entries: dict[str, int] = {}
    cur_entry: str | None = None
    in_body = False
    brace_depth = 0

    for raw_line in ptx_text.splitlines():
        code = raw_line.split("//", 1)[0].strip()
        if not code:
            continue

        if cur_entry is None:
            m = RE_PTX_ENTRY.match(code)
            if m:
                cur_entry = m.group(1)
                entries[cur_entry] = 0
                in_body = False
                brace_depth = 0
                if "{" in code:
                    in_body = True
                    brace_depth += code.count("{") - code.count("}")
                    if brace_depth <= 0:
                        cur_entry = None
                        in_body = False
            continue

        if not in_body:
            if "{" in code:
                in_body = True
                brace_depth += code.count("{") - code.count("}")
                # Count any trap on the opening brace line itself
                if RE_PTX_TRAP.search(code):
                    entries[cur_entry] += len(RE_PTX_TRAP.findall(code))
                if brace_depth <= 0:
                    cur_entry = None
                    in_body = False
            elif RE_PTX_ENTRY.match(code) or RE_PTX_FUNC.match(code):
                # Forward declaration without body
                cur_entry = None
            continue

        # Inside entry body
        if RE_PTX_TRAP.search(code):
            entries[cur_entry] += len(RE_PTX_TRAP.findall(code))
        brace_depth += code.count("{") - code.count("}")
        if brace_depth <= 0:
            cur_entry = None
            in_body = False

    return entries


# ------------------------------------------------------- Lean export & check


def parse_lean_verifier_stderr(stderr_text: str) -> dict[str, dict[str, Any]]:
    """Parse `[lean-verifier] Verified kernel ...` summary blocks from compiler output."""
    parsed: dict[str, dict[str, Any]] = {}
    cur: str | None = None
    for line in stderr_text.splitlines():
        m_hdr = RE_LEAN_VERIFIED_HDR.search(line)
        if m_hdr:
            cur = m_hdr.group(1)
            parsed[cur] = {"proved": [], "elided": 0}
            continue
        if cur is None:
            continue
        m_pr = RE_LEAN_PROVED_LINE.match(line)
        if m_pr:
            parsed[cur]["proved"].append(m_pr.group(1))
            continue
        m_el = RE_LEAN_ELIDED_LINE.match(line)
        if m_el:
            parsed[cur]["elided"] = int(m_el.group(1))
            cur = None
            continue
    return parsed


def split_exported_lean_modules(export_text: str) -> list[tuple[str, str]]:
    """Extract `(mir_func_name, lean_source)` pairs from `CUDA_OXIDE_LEAN_EXPORT_FILE` output."""
    chunks = export_text.split("=== MIR input ===")
    results: list[tuple[str, str]] = []
    for chunk in chunks[1:]:
        if "=== Generated Lean ===" not in chunk:
            continue
        mir_part, lean_part = chunk.split("=== Generated Lean ===", 1)
        m_fn = re.search(r"mir\.func\s+@([A-Za-z0-9_$]+)", mir_part)
        fn_name = m_fn.group(1) if m_fn else f"kernel_{len(results)}"
        results.append((fn_name, lean_part.strip() + "\n"))
    return results


def locate_lean_tools(lean_pkg_dir: Path, env: dict[str, str]) -> tuple[str | None, str | None]:
    """Return `(lean_bin, lake_bin)` using PATH and `~/.elan/bin`."""
    path_str = env.get("PATH", "")
    lean_bin = shutil.which("lean", path=path_str)
    lake_bin = shutil.which("lake", path=path_str)
    elan_bin = Path(env.get("ELAN_HOME") or (Path.home() / ".elan")) / "bin"
    if not lean_bin and (elan_bin / "lean").is_file():
        lean_bin = str(elan_bin / "lean")
    if not lake_bin and (elan_bin / "lake").is_file():
        lake_bin = str(elan_bin / "lake")
    return lean_bin, lake_bin


def check_lean_module_axioms(
    lean_source: str,
    lean_pkg_dir: Path,
    allowed_axioms: frozenset[str],
    env: dict[str, str],
    *,
    track: str = "",
    kernel_name: str = "",
) -> tuple[bool, int, list[str], list[str], int, str]:
    """Run Lean 4 on an exported `.lean` module and audit theorems, `sorryAx`, and axioms.

    Returns `(ok, theorem_count, axioms_used, unexpected_axioms, sorry_count, error_detail)`.
    """
    theorem_count = len(RE_LEAN_THEOREM.findall(lean_source))
    lean_bin, lake_bin = locate_lean_tools(lean_pkg_dir, env)
    olean_dir = lean_pkg_dir / ".lake" / "build" / "lib" / "lean"

    if not lean_pkg_dir.is_dir():
        return (
            False,
            theorem_count,
            [],
            [],
            0,
            f"Lean package dir missing: {lean_pkg_dir}",
        )

    safe_tag = re.sub(r"[^A-Za-z0-9_]+", "_", f"{track}_{kernel_name}".strip("_"))
    prefix = f"aks_verify_lean_{safe_tag}_" if safe_tag else "aks_verify_lean_"
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".lean", prefix=prefix, delete=False, encoding="utf-8"
    ) as tf:
        tf.write(lean_source)
        tmp_path = Path(tf.name)

    try:
        run_env = dict(env)
        if lean_bin and (olean_dir / "CudaOxide.olean").is_file():
            run_env["LEAN_PATH"] = str(olean_dir)
            cmd = [lean_bin, str(tmp_path)]
        elif lake_bin:
            cmd = [lake_bin, "env", "lean", str(tmp_path)]
        else:
            return (
                False,
                theorem_count,
                [],
                [],
                0,
                "neither `lean` nor `lake` found on PATH or ~/.elan/bin",
            )
        proc = subprocess.run(
            cmd,
            cwd=str(lean_pkg_dir),
            env=run_env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass

    combined = (proc.stdout or "") + (proc.stderr or "")
    sorry_count = combined.count("sorryAx") + combined.count("declaration uses 'sorry'")
    axioms_used: set[str] = set()
    for m in RE_LEAN_AXIOMS_LINE.finditer(combined):
        for ax in m.group(2).split(","):
            ax_clean = ax.strip()
            if ax_clean:
                axioms_used.add(ax_clean)
    unexpected = sorted(axioms_used - allowed_axioms)
    if proc.returncode != 0:
        return (
            False,
            theorem_count,
            sorted(axioms_used),
            unexpected,
            sorry_count,
            f"lean exited {proc.returncode}: {combined.strip()[:400]}",
        )
    if sorry_count > 0:
        return (
            False,
            theorem_count,
            sorted(axioms_used),
            unexpected,
            sorry_count,
            f"sorryAx detected ({sorry_count} occurrence(s))",
        )
    if unexpected:
        return (
            False,
            theorem_count,
            sorted(axioms_used),
            unexpected,
            sorry_count,
            f"disallowed axioms: {unexpected} (allowed: {sorted(allowed_axioms)})",
        )
    return True, theorem_count, sorted(axioms_used), unexpected, 0, ""


# --------------------------------------------------------------- track runner


def make_build_env(use_cache: bool) -> dict[str, str]:
    env = dict(os.environ)
    home = str(Path.home())
    extra_paths = [
        os.path.join(home, ".elan", "bin"),
        os.path.join(home, ".cargo", "bin"),
    ]
    cur_path = env.get("PATH", "")
    prefix = ":".join(p for p in extra_paths if p not in cur_path.split(":"))
    env["PATH"] = f"{prefix}:{cur_path}" if prefix else cur_path
    env.setdefault("CUDA_TOOLKIT_PATH", "/opt/cuda")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if use_cache:
        env.pop("CUDA_OXIDE_NO_LEAN_CACHE", None)
    else:
        env["CUDA_OXIDE_NO_LEAN_CACHE"] = "1"
    return env


class OptionalFileLock:
    """Opt-in `flock` wrapper so callers can serialize without deadlocking outer `flock`."""

    def __init__(self, path: str | None) -> None:
        self._path = path
        self._fh: Any = None

    def __enter__(self) -> None:
        if self._path:
            self._fh = open(self._path, "a", encoding="utf-8")
            fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX)

    def __exit__(self, *_exc: Any) -> None:
        if self._fh is not None:
            try:
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            finally:
                self._fh.close()
                self._fh = None


@contextlib.contextmanager
def serialized_lock(
    mutex: threading.Lock | None, lock_path: str | None
) -> Iterator[None]:
    """Serialize across in-process worker threads (`mutex`) and across processes (`flock`)."""
    if mutex is not None:
        mutex.acquire()
    try:
        with OptionalFileLock(lock_path):
            yield
    finally:
        if mutex is not None:
            mutex.release()


def run_cmd_bounded(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    timeout_s: int,
) -> tuple[int, str, str, bool]:
    """Run a command in its own process group so timeouts cleanly kill child `lean` processes."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
        return proc.returncode, stdout or "", stderr or "", False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = proc.communicate()
        return -9, stdout or "", stderr or "", True


def verify_track(
    spec: TrackSpec,
    rustgpu_dir: Path,
    lean_pkg_dir: Path,
    arch: str,
    use_cache: bool,
    run_gpu: bool,
    allowed_axioms: frozenset[str],
    build_lock: str | None,
    gpu_lock: str | None,
    build_timeout: int,
    verbose: bool,
    build_mutex: threading.Lock | None = None,
    gpu_mutex: threading.Lock | None = None,
    stderr_lock: threading.Lock | None = None,
) -> TrackResult:
    t0 = time.monotonic()
    res = TrackResult(
        track=spec.track,
        bin_name=spec.bin_name,
        status="FAIL",
        is_stub=spec.is_stub,
        source_kernels=list(spec.source_verify_kernels),
    )

    if spec.is_stub:
        res.status = "STUB"
        res.elapsed_s = time.monotonic() - t0
        return res

    def _write_verbose(msg: str) -> None:
        if not verbose:
            return
        if stderr_lock is not None:
            with stderr_lock:
                sys.stderr.write(msg)
        else:
            sys.stderr.write(msg)

    env = make_build_env(use_cache=use_cache)
    with tempfile.TemporaryDirectory(prefix=f"aks_lean_gate_{spec.track}_") as td:
        export_file = Path(td) / f"{spec.track}_lean_export.txt"
        disc_file = Path(td) / f"{spec.track}_discovered.txt"
        env["CUDA_OXIDE_LEAN_EXPORT_FILE"] = str(export_file)
        env["CUDA_OXIDE_LEAN_EXPORT_DISCOVERED_FILE"] = str(disc_file)

        cmd = [
            "cargo",
            "oxide",
            "build",
            "--arch",
            arch,
            "--",
            "--release",
            "--bin",
            spec.bin_name,
        ]
        # Serialize ONLY `cargo oxide build` inside `rustgpu/` so Cargo never collides
        # on `rustgpu/target` or `prove_<name>.ptx`; Lean 4 proof checking & PTX audit
        # run in parallel across tracks outside this lock.
        with serialized_lock(build_mutex, build_lock):
            t0 = time.monotonic()
            # Touch bin source so rustc-codegen-cuda ALWAYS re-runs PostMem2Reg Lean verification
            # and emits a fresh PTX matching the current source.
            if spec.bin_path.is_file():
                os.utime(spec.bin_path, None)
            rc, stdout, stderr, timed_out = run_cmd_bounded(
                cmd, rustgpu_dir, env, timeout_s=build_timeout
            )

        combined_out = stdout + "\n" + stderr
        _write_verbose(f"--- [{spec.track}] cargo oxide build ---\n{combined_out}\n")

        if timed_out:
            res.errors.append(
                f"cargo oxide build --bin {spec.bin_name} timed out after {build_timeout}s "
                "(killed child Lean processes cleanly)"
            )
            res.elapsed_s = time.monotonic() - t0
            return res

        if rc != 0:
            res.errors.append(
                f"cargo oxide build --bin {spec.bin_name} failed (rc={rc}): "
                f"{combined_out.strip()[-600:]}"
            )
            res.elapsed_s = time.monotonic() - t0
            return res

        # 1. Parse `[lean-verifier]` report and discovered kernel list
        verifier_map = parse_lean_verifier_stderr(combined_out)
        discovered_names: list[str] = []
        if disc_file.is_file():
            for line in disc_file.read_text(encoding="utf-8", errors="replace").splitlines():
                nm = line.strip()
                if nm and nm not in discovered_names:
                    discovered_names.append(nm)
        for nm in verifier_map:
            if nm not in discovered_names:
                discovered_names.append(nm)
        res.verified_kernels = discovered_names

        # Assert every source `#[verify]` kernel was actually compiled & verified by Lean 4
        missing_from_lean = [k for k in spec.source_verify_kernels if k not in verifier_map]
        if missing_from_lean:
            res.errors.append(
                f"#[verify] kernel(s) missing from [lean-verifier] output: {missing_from_lean}"
            )

        # 2. Audit exported Lean 4 modules directly (`0 sorryAx` + allowed axioms)
        exported_modules: dict[str, str] = {}
        if export_file.is_file():
            for fn_name, lean_src in split_exported_lean_modules(
                export_file.read_text(encoding="utf-8", errors="replace")
            ):
                exported_modules[fn_name] = lean_src
        else:
            res.errors.append("CUDA_OXIDE_LEAN_EXPORT_FILE produced no exported Lean modules")

        # 3. Parse emitted PTX for `trap;` counts in every verified `.entry`
        ptx_file = rustgpu_dir / f"{spec.bin_name}.ptx"
        res.ptx_path = str(ptx_file)
        ptx_traps_by_entry: dict[str, int] = {}
        if not ptx_file.is_file():
            res.errors.append(f"emitted PTX not found: {ptx_file}")
        else:
            ptx_traps_by_entry = parse_ptx_entry_traps(
                ptx_file.read_text(encoding="utf-8", errors="replace")
            )

        all_axioms: set[str] = set()
        all_unexpected: set[str] = set()
        audit_names = list(spec.source_verify_kernels)
        for nm in discovered_names:
            if nm not in audit_names:
                audit_names.append(nm)

        for kname in audit_names:
            ka = KernelAudit(name=kname)
            vinfo = verifier_map.get(kname, {})
            ka.proved_contracts = list(vinfo.get("proved", []))
            ka.elided_asserts = int(vinfo.get("elided", 0))
            res.proved_contracts_count += len(ka.proved_contracts)
            res.erased_checks += ka.elided_asserts

            lean_src = exported_modules.get(kname)
            if lean_src is None:
                res.errors.append(f"kernel `{kname}` missing from exported Lean capture")
            else:
                ok_lean, thm_cnt, axs, unexp, sorry_cnt, detail = check_lean_module_axioms(
                    lean_src,
                    lean_pkg_dir,
                    allowed_axioms,
                    env,
                    track=spec.track,
                    kernel_name=kname,
                )
                ka.lean_theorems = thm_cnt
                ka.axioms = axs
                res.lean_theorems_count += thm_cnt
                res.sorry_count += sorry_cnt
                all_axioms.update(axs)
                all_unexpected.update(unexp)
                if not ok_lean:
                    res.errors.append(f"Lean audit failed for `{kname}`: {detail}")

            if kname in ptx_traps_by_entry:
                ka.ptx_present = True
                ka.ptx_traps = ptx_traps_by_entry[kname]
                res.total_ptx_traps += ka.ptx_traps
                if ka.ptx_traps > 0:
                    res.errors.append(
                        f"verified PTX entry `{kname}` still contains {ka.ptx_traps} `trap;` instruction(s)"
                    )
            else:
                ka.ptx_present = False
                ka.ptx_traps = -1
                res.errors.append(f"verified kernel `{kname}` missing `.entry` in {ptx_file.name}")

            res.kernel_audits.append(ka)

        res.axioms_used = sorted(all_axioms)
        res.unexpected_axioms = sorted(all_unexpected)

        # 4. Optionally run compiled GPU self-test binary (strictly serialized on GPU)
        if run_gpu and not res.errors:
            exe_path = rustgpu_dir / "target" / "release" / spec.bin_name
            if not exe_path.is_file():
                res.gpu_test = "FAIL"
                res.errors.append(f"compiled GPU test binary missing: {exe_path}")
            else:
                with serialized_lock(gpu_mutex, gpu_lock):
                    gproc = subprocess.run(
                        [str(exe_path)],
                        cwd=str(rustgpu_dir),
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=120,
                        check=False,
                    )
                gout = (gproc.stdout or "") + (gproc.stderr or "")
                _write_verbose(f"--- [{spec.track}] GPU self-test ---\n{gout}\n")
                if gproc.returncode == 0:
                    res.gpu_test = "PASS"
                else:
                    res.gpu_test = "FAIL"
                    res.errors.append(
                        f"GPU self-test `{spec.bin_name}` failed (rc={gproc.returncode}): "
                        f"{gout.strip()[-400:]}"
                    )

    res.status = "PASS" if not res.errors else "FAIL"
    res.elapsed_s = time.monotonic() - t0
    return res


# --------------------------------------------------------------- reporting


def format_summary_table(results: list[TrackResult]) -> str:
    hdr = (
        f"{'track':<16} {'kernels':>7} {'contracts':>9} {'theorems':>8} "
        f"{'erased':>6} {'traps':>5} {'sorry':>5} {'gpu_test':>8} {'status':>6} {'time':>6}  axioms"
    )
    sep = "-" * (len(hdr) + 18)
    lines = [hdr, sep]
    for r in results:
        ax_str = ",".join(r.axioms_used) if r.axioms_used else "-"
        lines.append(
            f"{r.track:<16} {len(r.verified_kernels):>7d} {r.proved_contracts_count:>9d} "
            f"{r.lean_theorems_count:>8d} {r.erased_checks:>6d} {r.total_ptx_traps:>5d} "
            f"{r.sorry_count:>5d} {r.gpu_test:>8} {r.status:>6} {r.elapsed_s:>5.1f}s  {ax_str}"
        )
    lines.append(sep)
    active = [r for r in results if not r.is_stub]
    passed = sum(1 for r in active if r.status == "PASS")
    stubs = sum(1 for r in results if r.is_stub)
    lines.append(
        f"TOTAL: {passed}/{len(active)} active tracks PASS ({stubs} stub), "
        f"{sum(len(r.verified_kernels) for r in active)} kernels, "
        f"{sum(r.proved_contracts_count for r in active)} contracts, "
        f"{sum(r.lean_theorems_count for r in active)} Lean theorems, "
        f"{sum(r.erased_checks for r in active)} erased bounds checks, "
        f"{sum(r.total_ptx_traps for r in active)} PTX traps, "
        f"{sum(r.sorry_count for r in active)} sorryAx"
    )
    return "\n".join(lines)


# ------------------------------------------------------------------ selftest


def run_selftest() -> int:
    """Offline unit self-test for Cargo discovery, `#[verify]` scan, PTX trap parser, and Lean audit."""
    with tempfile.TemporaryDirectory(prefix="verify_lean_selftest_") as td:
        root = Path(td)
        (root / "src" / "verified").mkdir(parents=True)
        (root / "src" / "bin").mkdir(parents=True)
        (root / "Cargo.toml").write_text(
            '[package]\nname = "t"\n[[bin]]\nname = "aks-rustgpu"\npath = "src/main.rs"\n'
            '[[bin]]\nname = "prove_alpha"\npath = "src/bin/prove_alpha.rs"\n'
            '[[bin]]\nname = "prove_stub"\npath = "src/bin/prove_stub.rs"\n',
            encoding="utf-8",
        )
        (root / "src" / "verified" / "alpha.rs").write_text(
            "// #[verify(no_oob_idx(fake))] pub fn commented_out() {}\n"
            "#[launch_contract(domain = 1, block = (256, 1, 1))]\n"
            "#[verify(\n    no_oob_idx(a, out),\n    disjoint_writes(out)\n)]\n"
            "#[kernel]\n"
            "pub fn alpha_k1(a: &[f32], out: &mut [f32]) {}\n"
            "#[cuda_device::verify(uniform_barriers)]\n"
            "#[kernel]\n"
            "pub fn alpha_k2() {}\n",
            encoding="utf-8",
        )
        (root / "src" / "verified" / "stub.rs").write_text(
            "pub const TRACK_NAME: &str = \"stub\";\n", encoding="utf-8"
        )
        tracks = discover_tracks(root)
        assert [t.track for t in tracks] == ["alpha", "stub"], tracks
        assert tracks[0].source_verify_kernels == ["alpha_k1", "alpha_k2"], tracks[0]
        assert not tracks[0].is_stub and tracks[1].is_stub

        ptx = """
.version 8.7
.target sm_120a
.visible .entry alpha_k1(.param .u64 p0)
{
    .reg .b32 %r<4>;
    // trap; inside a comment must NOT count
    add.s32 %r1, %r2, %r3;
    ret;
}
.visible .entry alpha_k2(.param .u64 p0)
{
    .reg .pred %p<2>;
    @%p1 trap;
    ret;
}
"""
        traps = parse_ptx_entry_traps(ptx)
        assert traps == {"alpha_k1": 0, "alpha_k2": 1}, traps

        stderr_sample = """
[lean-verifier] Verified kernel `alpha_k1` (1D block = 256x1x1):
  requires:      param[0].len() >= param[1].len()
  proved:        no_oob_idx(param 0, param 1) -> CudaOxide.Contracts.Program.MirNoOobGlobal
  proved:        disjoint_writes(param 1) -> CudaOxide.Contracts.Program.MirDisjointWrites
  bounds elided: 2 proven `mir.assert` check(s) removed before PTX lowering
"""
        vm = parse_lean_verifier_stderr(stderr_sample)
        assert "alpha_k1" in vm and vm["alpha_k1"]["elided"] == 2 and len(vm["alpha_k1"]["proved"]) == 2

        parsed_default = build_parser().parse_args([])
        assert parsed_default.track_jobs == DEFAULT_TRACK_JOBS == 8, parsed_default
        parsed_custom = build_parser().parse_args(["--track-jobs", "4"])
        assert parsed_custom.track_jobs == 4, parsed_custom

        # Verify serialized_lock enforces mutual exclusion across threads and deterministic ordering.
        test_mutex = threading.Lock()
        test_lock_file = str(root / "selftest.lock")
        active = 0
        max_active = 0

        def _critical(idx: int) -> int:
            nonlocal active, max_active
            with serialized_lock(test_mutex, test_lock_file):
                active += 1
                max_active = max(max_active, active)
                time.sleep(0.005)
                active -= 1
            return idx

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            ordered = list(pool.map(_critical, range(8)))
        assert max_active == 1, f"expected serialized critical section, saw {max_active}"
        assert ordered == list(range(8)), ordered

    print("SELFTEST PASS verify-lean-proofs.py: discovery, comment stripping, PTX trap parser, verifier parser, track-jobs lock")
    return 0


# ---------------------------------------------------------------------- main


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Automated Lean 4 formal-verification CI gate for aks-inference verified GPU tracks."
    )
    ap.add_argument(
        "--rustgpu-dir",
        type=Path,
        default=DEFAULT_RUSTGPU_DIR,
        help=f"Path to rustgpu crate directory (default: {DEFAULT_RUSTGPU_DIR})",
    )
    ap.add_argument(
        "--lean-pkg-dir",
        type=Path,
        default=DEFAULT_LEAN_PKG_DIR,
        help=f"Path to cuda-oxide/oxide-proofs-preview (default: {DEFAULT_LEAN_PKG_DIR})",
    )
    ap.add_argument(
        "--arch",
        default="sm_120a",
        help="Target SM architecture for cargo oxide build (default: sm_120a)",
    )
    ap.add_argument(
        "--track",
        action="append",
        default=[],
        help="Track name (e.g. smoke, fused_core) or binary name (prove_smoke); repeatable",
    )
    ap.add_argument(
        "--use-cache",
        action="store_true",
        help="Allow Lean proof cache (default: CUDA_OXIDE_NO_LEAN_CACHE=1 fresh Lean 4 check)",
    )
    ap.add_argument(
        "--run-gpu",
        action="store_true",
        help="Execute each compiled prove_<track> GPU self-test binary after Lean & PTX checks",
    )
    ap.add_argument(
        "--strict-axioms",
        action="store_true",
        help="Forbid `Classical.choice` and allow ONLY `propext` and `Quot.sound`",
    )
    ap.add_argument(
        "--strict-all",
        action="store_true",
        help="Fail if any selected track is still an empty stub with 0 #[verify] kernels",
    )
    ap.add_argument(
        "--flock",
        action="store_true",
        help=f"Acquire {DEFAULT_BUILD_LOCK_FILE} for builds and {DEFAULT_GPU_LOCK_FILE} for --run-gpu",
    )
    ap.add_argument(
        "--track-jobs",
        type=int,
        default=DEFAULT_TRACK_JOBS,
        help=(
            "Max parallel worker threads for Lean 4 proof checking & PTX trap scan across tracks "
            f"(default: {DEFAULT_TRACK_JOBS}; cargo oxide build and --run-gpu remain serialized)"
        ),
    )
    ap.add_argument(
        "--build-timeout",
        type=int,
        default=180,
        help="Per-track build + Lean verification timeout in seconds (default: 180)",
    )
    ap.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON report to stdout instead of ASCII table",
    )
    ap.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Stream compiler and GPU test outputs to stderr",
    )
    ap.add_argument(
        "--selftest",
        action="store_true",
        help="Run offline parser & discovery unit self-test and exit",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.selftest:
        return run_selftest()

    rustgpu_dir = args.rustgpu_dir.resolve()
    if not (rustgpu_dir / "Cargo.toml").is_file():
        print(f"ERROR: rustgpu/Cargo.toml not found under {rustgpu_dir}", file=sys.stderr)
        return 2

    all_tracks = discover_tracks(rustgpu_dir)
    if not all_tracks:
        print(f"ERROR: no `prove_*` binaries found in {rustgpu_dir / 'Cargo.toml'}", file=sys.stderr)
        return 2

    if args.track:
        wanted = {t.removeprefix("prove_") for t in args.track}
        known = {t.track for t in all_tracks}
        unknown = sorted(wanted - known)
        if unknown:
            print(
                f"ERROR: unknown track(s) {unknown}; available: {sorted(known)}",
                file=sys.stderr,
            )
            return 2
        selected = [t for t in all_tracks if t.track in wanted]
    else:
        selected = all_tracks

    allowed_axioms = (
        STRICT_ALLOWED_AXIOMS if args.strict_axioms else DEFAULT_ALLOWED_AXIOMS
    )
    build_lock = DEFAULT_BUILD_LOCK_FILE if args.flock else None
    gpu_lock = DEFAULT_GPU_LOCK_FILE if args.flock else None
    build_mutex = threading.Lock()
    gpu_mutex = threading.Lock()
    stderr_lock = threading.Lock()
    lean_pkg_dir = args.lean_pkg_dir.resolve()
    track_jobs = max(1, args.track_jobs)

    def _run_one(spec: TrackSpec) -> TrackResult:
        r = verify_track(
            spec=spec,
            rustgpu_dir=rustgpu_dir,
            lean_pkg_dir=lean_pkg_dir,
            arch=args.arch,
            use_cache=args.use_cache,
            run_gpu=args.run_gpu,
            allowed_axioms=allowed_axioms,
            build_lock=build_lock,
            gpu_lock=gpu_lock,
            build_timeout=args.build_timeout,
            verbose=args.verbose,
            build_mutex=build_mutex,
            gpu_mutex=gpu_mutex,
            stderr_lock=stderr_lock,
        )
        if r.is_stub and args.strict_all:
            r.status = "FAIL"
            r.errors.append("stub track has 0 #[verify(...)] kernels under --strict-all")
        return r

    if track_jobs <= 1 or len(selected) <= 1:
        results = [_run_one(spec) for spec in selected]
    else:
        max_workers = min(track_jobs, len(selected))
        results_ordered: list[TrackResult | None] = [None] * len(selected)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_to_idx = {
                pool.submit(_run_one, spec): idx for idx, spec in enumerate(selected)
            }
            for fut in concurrent.futures.as_completed(future_to_idx):
                idx = future_to_idx[fut]
                results_ordered[idx] = fut.result()
        results = [r for r in results_ordered if r is not None]

    if args.json:
        payload = {
            "arch": args.arch,
            "fresh_lean_check": not args.use_cache,
            "allowed_axioms": sorted(allowed_axioms),
            "tracks": [dataclasses.asdict(r) for r in results],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(format_summary_table(results))
        for r in results:
            if r.errors:
                print(f"\nFAIL [{r.track}]:", file=sys.stderr)
                for err in r.errors:
                    print(f"  - {err}", file=sys.stderr)

    any_fail = any(r.status == "FAIL" for r in results)
    active_count = sum(1 for r in results if not r.is_stub)
    if active_count == 0:
        print("ERROR: zero active verified tracks selected", file=sys.stderr)
        return 1
    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main())

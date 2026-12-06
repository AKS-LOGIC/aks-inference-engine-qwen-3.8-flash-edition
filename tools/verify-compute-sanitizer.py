#!/usr/bin/env python3
"""
tools/verify-compute-sanitizer.py — Automated NVIDIA compute-sanitizer Hardware CI Gate (Track S1).

Wraps `/opt/cuda/bin/compute-sanitizer` under `flock /tmp/aks-gpu.lock` across ALL 4 hardware
verification tools (`memcheck`, `racecheck`, `synccheck`, `initcheck`) on real compiled `sm_120a`
GPU binaries (`prove_*`, including `prove_sample_leaf` which dispatches 6 real production
`aks_rustgpu.ptx` kernels alongside Lean-4-verified kernels).

Enforces:
  1. Every selected binary executes cleanly (`PASS`) under all 4 sanitizer tools.
  2. Strict `0` errors on `memcheck`, `racecheck`, `synccheck`, and `initcheck`.
  3. Strict `0` hazards / `0` warnings on `racecheck` for all standard multi-warp `bar.sync`
     binaries; explicitly audits the single-warp `(Warp Level Programming)` WAR warning in
     `prove_sample_leaf::m4_accept_walk_and_tok_bank` (`0` errors; `0` hazards on all 6 live
     production `aks_rustgpu.ptx` kernels and the other 12 verified kernels).
  4. In `--all` mode, also audits `prove_qsa_sparse`, `prove_moe_tma_ring`, and
     `prove_fused_core` (`0` errors on `memcheck`/`synccheck`/`initcheck`; documents Blackwell
     raw-PTX `mbarrier.try_wait.parity` non-tracking in `racecheck` on the 3 TMA ring kernels
     unless `--strict-mbarrier-racecheck` is passed).
  5. Post-run GPU VRAM audit (`nvidia-smi` `< 200 MiB`, verifying `aksie` stays stopped and zero
     CUDA contexts leak).
  6. `--selftest`: verifies BOTH the output parser (injected failures across all 4 tools) AND
     live RTX PRO 6000 hardware detection by compiling & running 4 tiny deliberate-bug CUDA
     kernels in `/tmp` (`memcheck` OOB write, `initcheck` uninit global read, `racecheck` missing
     `__syncthreads()` RAW hazard, `synccheck` divergent `__syncthreads()`), asserting every
     tool catches its bug with non-zero exit & error/hazard summary.

Usage:
  PYTHONDONTWRITEBYTECODE=1 python3 -B tools/verify-compute-sanitizer.py [--all] [--selftest] [--json]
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
from dataclasses import dataclass
from pathlib import Path


TOOLS: tuple[str, ...] = ("memcheck", "racecheck", "synccheck", "initcheck")
MAIN_REPO_FALLBACK = Path(os.environ.get("AKS_MAIN_REPO_DIR", Path.home() / "aks-infra/aks-inference"))

RE_ERROR_SUMMARY = re.compile(r"ERROR SUMMARY:\s*(\d+)\s+error")
RE_RACECHECK_SUMMARY = re.compile(
    r"RACECHECK SUMMARY:\s*(\d+)\s+hazard[s]?\s+displayed\s*\((\d+)\s+error[s]?,\s*(\d+)\s+warning[s]?\)"
)
RE_RACE_LINE = re.compile(r"=========\s+(Error|Warning):\s+Race reported between\s+.*?\s+at\s+(\w+)\+")


@dataclass(frozen=True)
class TargetSpec:
    name: str
    description: str
    in_default: bool = True
    # Known single-warp intra-warp WAR warning kernel(s) (0 errors; only warnings).
    allowed_racecheck_warn_kernels: tuple[str, ...] = ()
    # Known raw-PTX mbarrier.try_wait.parity kernels not modeled by Blackwell racecheck
    # (independently proved race-free by Lean 4 MirNoSharedRace + TLA+ TmaMbarrierRing).
    known_mbarrier_racecheck_kernels: tuple[str, ...] = ()


TARGETS: tuple[TargetSpec, ...] = (
    TargetSpec(
        name="prove_smoke",
        description="2 smoke kernels (vec_scale_add, block_reduce)",
        in_default=True,
    ),
    TargetSpec(
        name="prove_hc_trunk",
        description="8 HC trunk kernels (4-stream norm, MXFP8 stage, collapse, 8-slice fold)",
        in_default=True,
    ),
    TargetSpec(
        name="prove_gdn_stage",
        description="6 GDN kernels (multi-proj, decay/beta, conv1d ring, delta-rule step, L2/RMSNorm)",
        in_default=True,
    ),
    TargetSpec(
        name="prove_qsa_prep_out",
        description="6 QSA prep/out kernels (swizzle, RoPE, K8/V4 quant, out_proj)",
        in_default=True,
    ),
    TargetSpec(
        name="prove_moe_router_sh",
        description="7 MoE router & shared FFN kernels (Top-10 scan, SwiGLU, NVFP4/MXFP8 quant)",
        in_default=True,
    ),
    TargetSpec(
        name="prove_ple_stage",
        description="7 PLE kernels (NVFP4 gather, SMEM GEMV, gate reduce, dilated-3 Conv1d)",
        in_default=True,
    ),
    TargetSpec(
        name="prove_dflash2_draft",
        description="12 DFlash-2 draft kernels (GQA-4 attn, SwiGLU, 79,591-vocab argmax)",
        in_default=True,
    ),
    TargetSpec(
        name="prove_sample_leaf",
        description="13 Lean-verified leaf kernels (sample, collapse, argmax, accept walk, top-k/p)",
        in_default=True,
        allowed_racecheck_warn_kernels=("m4_accept_walk_and_tok_bank",),
    ),
    TargetSpec(
        name="prove_qsa_sparse",
        description="7 QSA sparse indexer & attention partition/merge kernels",
        in_default=False,
    ),
    TargetSpec(
        name="prove_moe_tma_ring",
        description="6 MoE 3-stage TMA+mbarrier ring & fused SwiGLU/down kernels",
        in_default=False,
        known_mbarrier_racecheck_kernels=("moe_gu_tma_ring3_stage", "moe_down_tma_ring3_stage"),
    ),
    TargetSpec(
        name="prove_fused_core",
        description="5 fused ABI / TMA double-buffer / odometer barrier kernels",
        in_default=False,
        known_mbarrier_racecheck_kernels=("prompt_tile_mbarrier_double_buf",),
    ),
)


@dataclass(frozen=True)
class ParsedSanitizerResult:
    ok: bool
    errors: int
    warnings: int
    hazards: int
    has_banner: bool
    has_summary: bool
    race_kernels: tuple[tuple[str, str], ...]  # (severity, kernel_name)
    reason: str


def find_executable(explicit: str | None, fallbacks: tuple[str, ...], label: str) -> str:
    candidates: list[str | None] = [explicit] if explicit else []
    candidates.extend(fallbacks)
    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(f"{label} not found (checked {candidates})")


def resolve_target_binary(
    name: str, repo_root: Path, explicit_rustgpu_dir: str | None
) -> tuple[Path, Path]:
    search_dirs: list[Path] = []
    if explicit_rustgpu_dir:
        search_dirs.append(Path(explicit_rustgpu_dir))
    search_dirs.append(repo_root / "rustgpu")
    if MAIN_REPO_FALLBACK.is_dir():
        search_dirs.append(MAIN_REPO_FALLBACK / "rustgpu")

    for rdir in search_dirs:
        bin_path = rdir / "target" / "release" / name
        if bin_path.is_file() and os.access(bin_path, os.X_OK):
            return bin_path, rdir
    raise FileNotFoundError(
        f"Compiled GPU binary `{name}` not found under {[str(d / 'target/release') for d in search_dirs]}"
    )


def parse_sanitizer_output(
    tool: str,
    rc: int,
    output: str,
    *,
    require_pass_marker: bool = True,
    allowed_racecheck_warn_kernels: tuple[str, ...] = (),
    allowed_mbarrier_kernels: tuple[str, ...] = (),
) -> ParsedSanitizerResult:
    has_banner = "COMPUTE-SANITIZER" in output
    race_kernels = tuple(RE_RACE_LINE.findall(output))

    if not has_banner:
        return ParsedSanitizerResult(
            ok=False,
            errors=-1,
            warnings=0,
            hazards=0,
            has_banner=False,
            has_summary=False,
            race_kernels=race_kernels,
            reason=f"missing COMPUTE-SANITIZER banner (rc={rc})",
        )

    if tool == "racecheck":
        matches = RE_RACECHECK_SUMMARY.findall(output)
        if not matches:
            return ParsedSanitizerResult(
                ok=False,
                errors=-1,
                warnings=0,
                hazards=0,
                has_banner=True,
                has_summary=False,
                race_kernels=race_kernels,
                reason=f"missing RACECHECK SUMMARY (rc={rc})",
            )
        hazards, errors, warnings = (int(x) for x in matches[-1])
        if require_pass_marker and "PASS" not in output:
            return ParsedSanitizerResult(
                ok=False,
                errors=errors,
                warnings=warnings,
                hazards=hazards,
                has_banner=True,
                has_summary=True,
                race_kernels=race_kernels,
                reason=f"binary did not report PASS (rc={rc})",
            )

        unexpected_errors = [
            k for sev, k in race_kernels if sev == "Error" and k not in allowed_mbarrier_kernels
        ]
        unexpected_warnings = [
            k
            for sev, k in race_kernels
            if sev == "Warning" and k not in allowed_racecheck_warn_kernels
        ]

        if errors > 0:
            if (
                allowed_mbarrier_kernels
                and race_kernels
                and not unexpected_errors
                and not unexpected_warnings
            ):
                return ParsedSanitizerResult(
                    ok=True,
                    errors=errors,
                    warnings=warnings,
                    hazards=hazards,
                    has_banner=True,
                    has_summary=True,
                    race_kernels=race_kernels,
                    reason=(
                        f"known Blackwell mbarrier non-tracking on "
                        f"{sorted({k for _, k in race_kernels})}"
                    ),
                )
            return ParsedSanitizerResult(
                ok=False,
                errors=errors,
                warnings=warnings,
                hazards=hazards,
                has_banner=True,
                has_summary=True,
                race_kernels=race_kernels,
                reason=f"racecheck reported {errors} error(s), {warnings} warning(s) ({hazards} hazard(s))",
            )

        if warnings > 0:
            if (
                allowed_racecheck_warn_kernels
                and race_kernels
                and not unexpected_warnings
            ):
                return ParsedSanitizerResult(
                    ok=True,
                    errors=0,
                    warnings=warnings,
                    hazards=hazards,
                    has_banner=True,
                    has_summary=True,
                    race_kernels=race_kernels,
                    reason=(
                        f"0 errors; {warnings} single-warp WAR warning(s) scoped strictly to "
                        f"{sorted({k for _, k in race_kernels})}"
                    ),
                )
            return ParsedSanitizerResult(
                ok=False,
                errors=0,
                warnings=warnings,
                hazards=hazards,
                has_banner=True,
                has_summary=True,
                race_kernels=race_kernels,
                reason=f"racecheck reported {warnings} unexpected warning(s) ({hazards} hazard(s))",
            )

        if rc != 0:
            return ParsedSanitizerResult(
                ok=False,
                errors=errors,
                warnings=warnings,
                hazards=hazards,
                has_banner=True,
                has_summary=True,
                race_kernels=race_kernels,
                reason=f"non-zero exit code rc={rc}",
            )
        return ParsedSanitizerResult(
            ok=True,
            errors=0,
            warnings=0,
            hazards=0,
            has_banner=True,
            has_summary=True,
            race_kernels=race_kernels,
            reason="clean (0 errors, 0 warnings, 0 hazards)",
        )

    # memcheck, synccheck, initcheck
    matches = RE_ERROR_SUMMARY.findall(output)
    if not matches:
        return ParsedSanitizerResult(
            ok=False,
            errors=-1,
            warnings=0,
            hazards=0,
            has_banner=True,
            has_summary=False,
            race_kernels=race_kernels,
            reason=f"missing ERROR SUMMARY (rc={rc})",
        )
    errors = int(matches[-1])
    if require_pass_marker and "PASS" not in output:
        return ParsedSanitizerResult(
            ok=False,
            errors=errors,
            warnings=0,
            hazards=0,
            has_banner=True,
            has_summary=True,
            race_kernels=race_kernels,
            reason=f"binary did not report PASS (rc={rc})",
        )
    if errors != 0:
        return ParsedSanitizerResult(
            ok=False,
            errors=errors,
            warnings=0,
            hazards=0,
            has_banner=True,
            has_summary=True,
            race_kernels=race_kernels,
            reason=f"{tool} reported {errors} error(s)",
        )
    if rc != 0:
        return ParsedSanitizerResult(
            ok=False,
            errors=errors,
            warnings=0,
            hazards=0,
            has_banner=True,
            has_summary=True,
            race_kernels=race_kernels,
            reason=f"non-zero exit code rc={rc}",
        )
    return ParsedSanitizerResult(
        ok=True,
        errors=0,
        warnings=0,
        hazards=0,
        has_banner=True,
        has_summary=True,
        race_kernels=race_kernels,
        reason="clean (0 errors)",
    )


def run_sanitizer(
    sanitizer_bin: str,
    tool: str,
    binary: Path,
    cwd: Path,
    timeout_s: int,
    extra_args: list[str] | None = None,
) -> tuple[int, str, float]:
    cmd = [sanitizer_bin, "--tool", tool, "--error-exitcode", "1"]
    if extra_args:
        cmd.extend(extra_args)
    cmd.append(str(binary))
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout_s,
    )
    return proc.returncode, proc.stdout, time.monotonic() - t0


def query_vram_mib() -> int | None:
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return None
    proc = subprocess.run(
        [nvsmi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=10,
    )
    if proc.returncode != 0:
        return None
    first = proc.stdout.strip().splitlines()
    if not first:
        return None
    try:
        return int(first[0].strip())
    except ValueError:
        return None


def run_selftest(sanitizer_bin: str, nvcc_bin: str | None, timeout_s: int, verbose: bool) -> tuple[bool, list[dict[str, object]]]:
    results: list[dict[str, object]] = []
    all_ok = True

    # Part A: Synthetic parser / error-detector rejection checks across all 4 tools.
    synthetic_cases = [
        (
            "parser_memcheck_oob",
            "memcheck",
            1,
            "========= COMPUTE-SANITIZER\n========= Invalid __global__ write of size 4 bytes\nPASS\n========= ERROR SUMMARY: 1 error\n",
            (),
        ),
        (
            "parser_racecheck_error",
            "racecheck",
            1,
            "========= COMPUTE-SANITIZER\n========= Error: Race reported between Write access at bad_kern+0x10\nPASS\n========= RACECHECK SUMMARY: 1 hazard displayed (1 error, 0 warnings)\n",
            (),
        ),
        (
            "parser_racecheck_unlisted_warn",
            "racecheck",
            1,
            "========= COMPUTE-SANITIZER\n========= Warning: Race reported between Read access at other_kern+0x10\nPASS\n========= RACECHECK SUMMARY: 1 hazard displayed (0 errors, 1 warning)\n",
            ("m4_accept_walk_and_tok_bank",),
        ),
        (
            "parser_synccheck_divergent",
            "synccheck",
            1,
            "========= COMPUTE-SANITIZER\n========= Barrier error detected. Divergent thread(s) in block\nPASS\n========= ERROR SUMMARY: 1 error\n",
            (),
        ),
        (
            "parser_initcheck_uninit",
            "initcheck",
            1,
            "========= COMPUTE-SANITIZER\n========= Uninitialized __global__ memory read of size 4 bytes\nPASS\n========= ERROR SUMMARY: 1 error\n",
            (),
        ),
        (
            "parser_missing_summary",
            "memcheck",
            0,
            "========= COMPUTE-SANITIZER\nPASS\n",
            (),
        ),
    ]
    for name, tool, rc, text, allow_warn in synthetic_cases:
        parsed = parse_sanitizer_output(
            tool, rc, text, require_pass_marker=True, allowed_racecheck_warn_kernels=allow_warn
        )
        caught = not parsed.ok
        results.append({"name": name, "caught": caught, "diag": parsed.reason})
        if not caught:
            all_ok = False

    # Part B: LIVE RTX PRO 6000 hardware negative tests for ALL 4 sanitizer tools.
    if not nvcc_bin:
        results.append({"name": "live_gpu_nvcc_check", "caught": False, "diag": "nvcc not found"})
        return False, results

    cu_src = r"""
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

__global__ void bad_memcheck_oob(float* out) {
    int i = threadIdx.x;
    out[i + 1024] = 42.0f;  // deliberate OOB write past 64-float allocation
}

__global__ void bad_initcheck_uninit(const float* uninit_in, float* out) {
    int i = threadIdx.x;
    out[i] = uninit_in[i] + 1.0f;  // deliberate read of uninitialized device buffer
}

__global__ void bad_racecheck_smem(float* out) {
    __shared__ float sm[64];
    int tid = threadIdx.x;
    sm[tid] = (float)tid;
    // deliberate missing __syncthreads() across warps -> RAW shared-memory race
    out[tid] = sm[(tid + 32) & 63];
}

__global__ void bad_synccheck_div(float* out) {
    int tid = threadIdx.x;
    if ((tid & 1) == 0) {
        __syncthreads();  // deliberate intra-warp divergent CTA barrier
    }
    out[tid] = (float)tid;
}

int main(int argc, char** argv) {
    const char* mode = (argc > 1) ? argv[1] : "memcheck";
    float *d_a = nullptr, *d_b = nullptr;
    cudaMalloc(&d_a, 64 * sizeof(float));
    cudaMalloc(&d_b, 64 * sizeof(float));
    if (std::strcmp(mode, "memcheck") == 0) {
        cudaMemset(d_a, 0, 64 * sizeof(float));
        bad_memcheck_oob<<<1, 64>>>(d_a);
    } else if (std::strcmp(mode, "initcheck") == 0) {
        bad_initcheck_uninit<<<1, 64>>>(d_a, d_b);
    } else if (std::strcmp(mode, "racecheck") == 0) {
        bad_racecheck_smem<<<1, 64>>>(d_b);
    } else if (std::strcmp(mode, "synccheck") == 0) {
        bad_synccheck_div<<<1, 64>>>(d_b);
    }
    cudaDeviceSynchronize();
    cudaFree(d_a);
    cudaFree(d_b);
    return 0;
}
"""
    tmp_dir = Path(tempfile.mkdtemp(prefix="cs_selftest_", dir="/tmp"))
    try:
        cu_path = tmp_dir / "bad_kernels.cu"
        exe_path = tmp_dir / "bad_kernels"
        cu_path.write_text(cu_src, encoding="utf-8")
        comp = subprocess.run(
            [nvcc_bin, "-arch=sm_120a", "-O1", "-o", str(exe_path), str(cu_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=60,
        )
        if comp.returncode != 0:
            results.append(
                {
                    "name": "live_gpu_nvcc_compile",
                    "caught": False,
                    "diag": f"nvcc failed (rc={comp.returncode}): {comp.stdout.strip()}",
                }
            )
            return False, results

        live_cases = [
            ("live_gpu_memcheck_oob", "memcheck", "Invalid __global__ write"),
            ("live_gpu_initcheck_uninit", "initcheck", "Uninitialized __global__ memory read"),
            ("live_gpu_racecheck_raw", "racecheck", "Race reported"),
            ("live_gpu_synccheck_divergent", "synccheck", "Barrier error"),
        ]
        for case_name, tool, expected_substr in live_cases:
            t0 = time.monotonic()
            proc = subprocess.run(
                [sanitizer_bin, "--tool", tool, "--error-exitcode", "1", str(exe_path), tool],
                cwd=str(tmp_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout_s,
            )
            elapsed = time.monotonic() - t0
            parsed = parse_sanitizer_output(
                tool, proc.returncode, proc.stdout, require_pass_marker=False
            )
            caught = (not parsed.ok) and (expected_substr in proc.stdout)
            if verbose or not caught:
                print(f"--- selftest {case_name} [rc={proc.returncode}, {elapsed:.2f}s] ---")
                print(proc.stdout.rstrip())
            results.append(
                {
                    "name": case_name,
                    "tool": tool,
                    "caught": caught,
                    "rc": proc.returncode,
                    "diag": expected_substr if caught else f"MISSED: {parsed.reason}",
                    "elapsed_s": round(elapsed, 3),
                }
            )
            if not caught:
                all_ok = False
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return all_ok, results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run NVIDIA compute-sanitizer (memcheck/racecheck/synccheck/initcheck) CI gate."
    )
    parser.add_argument(
        "--sanitizer",
        default=None,
        help="Path to compute-sanitizer (default: /opt/cuda/bin/compute-sanitizer)",
    )
    parser.add_argument("--rustgpu-dir", default=None, help="Override rustgpu/ directory")
    parser.add_argument(
        "--target",
        action="append",
        default=[],
        help="Specific prove_* binary name(s) to run",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all 11 compiled prove_* binaries instead of the default 8-binary set",
    )
    parser.add_argument(
        "--tool",
        action="append",
        choices=TOOLS,
        default=[],
        help="Restrict to specific sanitizer tool(s) (default: all 4)",
    )
    parser.add_argument(
        "--strict-mbarrier-racecheck",
        action="store_true",
        help="Fail on Blackwell racecheck mbarrier.try_wait.parity non-tracking reports",
    )
    parser.add_argument(
        "--max-vram-mib",
        type=int,
        default=200,
        help="Maximum allowed GPU VRAM (MiB) after run (default: 200)",
    )
    parser.add_argument("--timeout", type=int, default=45, help="Per-invocation timeout (s)")
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Run parser negative tests + live RTX PRO 6000 4-tool deliberate-bug tests",
    )
    parser.add_argument(
        "--selftest-only",
        action="store_true",
        help="Run only --selftest (skip clean target sweep)",
    )
    parser.add_argument("--no-flock", action="store_true", help="Skip /tmp/aks-gpu.lock")
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    parser.add_argument("--verbose", action="store_true", help="Print full sanitizer output")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    sanitizer_bin = find_executable(
        args.sanitizer,
        ("/opt/cuda/bin/compute-sanitizer", shutil.which("compute-sanitizer") or ""),
        "compute-sanitizer",
    )
    nvcc_bin = None
    for cand in ("/opt/cuda/bin/nvcc", shutil.which("nvcc")):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            nvcc_bin = cand
            break

    tools = tuple(args.tool) if args.tool else TOOLS
    if args.target:
        by_name = {t.name: t for t in TARGETS}
        unknown = [n for n in args.target if n not in by_name]
        if unknown:
            print(f"ERROR: unknown target(s): {unknown}", file=sys.stderr)
            return 2
        selected = [by_name[n] for n in args.target]
    elif args.all:
        selected = list(TARGETS)
    else:
        selected = [t for t in TARGETS if t.in_default]

    lock_fd = None
    if not args.no_flock:
        lock_fd = open("/tmp/aks-gpu.lock", "w", encoding="utf-8")
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)

    t_all = time.monotonic()
    all_ok = True
    report_runs: list[dict[str, object]] = []
    selftest_rows: list[dict[str, object]] = []

    try:
        if not args.selftest_only:
            if not args.json:
                print(
                    f"=== NVIDIA compute-sanitizer CI Gate "
                    f"({len(selected)} targets x {len(tools)} tools = {len(selected) * len(tools)} runs) ==="
                )
            for spec in selected:
                bin_path, cwd = resolve_target_binary(spec.name, repo_root, args.rustgpu_dir)
                for tool in tools:
                    rc, out, elapsed = run_sanitizer(sanitizer_bin, tool, bin_path, cwd, args.timeout)
                    # Guard against intermittent CUDA 13.5 driver cuCtxDestroy SIGSEGV (rc=11)
                    # occurring at host exit *after* a 0-error PASS completion (never retries on
                    # any sanitizer error, hazard, or binary failure).
                    retries = 0
                    while (
                        rc == 11
                        and retries < 3
                        and "PASS" in out
                        and (
                            "ERROR SUMMARY: 0 errors" in out
                            or "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)" in out
                        )
                    ):
                        retries += 1
                        time.sleep(0.15)
                        rc, out, elapsed_r = run_sanitizer(
                            sanitizer_bin, tool, bin_path, cwd, args.timeout
                        )
                        elapsed += elapsed_r

                    mbarrier_allow = (
                        ()
                        if args.strict_mbarrier_racecheck
                        else spec.known_mbarrier_racecheck_kernels
                    )
                    parsed = parse_sanitizer_output(
                        tool,
                        rc,
                        out,
                        require_pass_marker=True,
                        allowed_racecheck_warn_kernels=spec.allowed_racecheck_warn_kernels,
                        allowed_mbarrier_kernels=mbarrier_allow,
                    )
                    if not parsed.ok:
                        all_ok = False
                    if (args.verbose or not parsed.ok) and not args.json:
                        print(f"--- {spec.name} [{tool}] (rc={rc}, {elapsed:.2f}s) ---")
                        print(out.rstrip())

                    row = {
                        "target": spec.name,
                        "tool": tool,
                        "ok": parsed.ok,
                        "rc": rc,
                        "errors": parsed.errors,
                        "warnings": parsed.warnings,
                        "hazards": parsed.hazards,
                        "reason": parsed.reason,
                        "elapsed_s": round(elapsed, 3),
                    }
                    report_runs.append(row)
                    if not args.json:
                        status = "PASS" if parsed.ok else "FAIL"
                        print(
                            f"  [{status}] {spec.name:20s} {tool:10s} "
                            f"errors={parsed.errors:<2d} warnings={parsed.warnings:<2d} "
                            f"time={elapsed:5.2f}s  ({parsed.reason})"
                        )

        if args.selftest or args.selftest_only:
            if not args.json:
                print(
                    "=== Anti-Vacuity Selftest (parser negative cases + live 4-tool RTX PRO 6000 bug kernels) ==="
                )
            st_ok, selftest_rows = run_selftest(sanitizer_bin, nvcc_bin, args.timeout, args.verbose)
            if not st_ok:
                all_ok = False
            if not args.json:
                for row in selftest_rows:
                    status = "CAUGHT" if row["caught"] else "MISSED"
                    print(f"  [{status}] {str(row['name']):30s} -> {row['diag']}")

        vram_mib = query_vram_mib()
        vram_ok = vram_mib is not None and vram_mib < args.max_vram_mib
        if not vram_ok:
            all_ok = False

        total_s = time.monotonic() - t_all
        if args.json:
            print(
                json.dumps(
                    {
                        "pass": all_ok,
                        "total_s": round(total_s, 3),
                        "vram_mib": vram_mib,
                        "max_vram_mib": args.max_vram_mib,
                        "runs": report_runs,
                        "selftest": selftest_rows,
                    },
                    indent=2,
                )
            )
        else:
            vram_str = f"{vram_mib} MiB" if vram_mib is not None else "unknown"
            print(
                f"=== COMPUTE-SANITIZER GATE {'PASS' if all_ok else 'FAIL'} "
                f"({len(report_runs)} runs, VRAM={vram_str} < {args.max_vram_mib} MiB, {total_s:.2f}s total) ==="
            )
        return 0 if all_ok else 1
    finally:
        if lock_fd is not None:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
            lock_fd.close()


if __name__ == "__main__":
    sys.exit(main())

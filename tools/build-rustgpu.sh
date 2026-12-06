#!/usr/bin/env bash
# Regenerate the pure-Rust GPU kernels (cuda-oxide) and publish the lean
# fused-only PTX (`crates/kernels/ptx/rustgpu_sm120a.ptx`) for Blackwell sm_120a.
#
# THE SINGLE PTX AUTHORITY. This is the only script allowed to publish
# crates/kernels/ptx/rustgpu_sm120a.ptx. It publishes atomically, enforces the
# exact 10-entry canonical fused-only PTX set with <= 128 GPRs and 0 B stack/spills,
# refuses any .maxnreg or .local emission, and verifies 1:1 engine symbol parity.
#
# Requirements: Rust 1.99.1 with rust-src/rustc-dev/llvm-tools, CUDA 13.x,
# LLVM 21+ with the NVPTX backend. cuda-oxide is installed as `cargo oxide`.
#
# Options:
#   --no-test / AKS_SKIP_SELFTEST=1  Skip host GPU self-test execution (pure PTX build + install).
set -euo pipefail
unset CUDA_DISABLE_PERF_BOOST

for arg in "$@"; do
    case "$arg" in
        --no-test) export AKS_SKIP_SELFTEST=1 ;;
        -h|--help)
            echo "Usage: bash tools/build-rustgpu.sh [--no-test]"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 2
            ;;
    esac
done
export PYTHONDONTWRITEBYTECODE=1
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/.." && pwd)"
cd "$here/../rustgpu"
target_ptx="$here/../crates/kernels/ptx/rustgpu_sm120a.ptx"
default_log_tmpl="/tmp/aks-rustgpu.XXXXXX.log"
log="${AKS_RUSTGPU_LOG:-$(mktemp "$default_log_tmpl")}"
mkdir -p "$(dirname "$log")" 2>/dev/null || true
echo "kernel log: $log"

# Strip DWARF/loc by default (-61.5% PTX, faster JIT); opt in via AKS_PTX_LINEINFO=1.
if [ "${AKS_PTX_LINEINFO:-0}" = "1" ]; then
    export CARGO_PROFILE_RELEASE_DEBUG=line-tables-only
    export CUDA_OXIDE_DEBUG=line
else
    export CARGO_PROFILE_RELEASE_DEBUG=false
    export CUDA_OXIDE_DEBUG=off
fi
# Use clang + ld.lld for host binary linking when available.
if command -v clang >/dev/null 2>&1 && command -v ld.lld >/dev/null 2>&1; then
    case " ${RUSTFLAGS:-} " in
        *"-fuse-ld=lld"*) ;;
        *) export RUSTFLAGS="${RUSTFLAGS:+${RUSTFLAGS} }-C linker=clang -C link-arg=-fuse-ld=lld" ;;
    esac
fi
# Persistent CUDA JIT cache across builds.
export CUDA_CACHE_DISABLE=0
export CUDA_CACHE_MAXSIZE="${CUDA_CACHE_MAXSIZE:-2147483648}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$root/.cache/cuda}"
mkdir -p "$CUDA_CACHE_PATH" 2>/dev/null || true

# Diagnose an ISA floor mismatch (e.g. 256-bit op emitted under PTX < 8.8).
ptx_isa_floor_bypass() {
    [ -s aks_rustgpu.ptx ] || return 0
    local ver want
    ver="$(sed -n 's/^\.version *\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' aks_rustgpu.ptx | head -1)"
    want="$(grep -oE '\.v8\.(b32|u32|f32)|\.v4\.b64|\.v2\.b128' aks_rustgpu.ptx | head -1 || true)"
    [ -n "$want" ] || return 0
    if [ "$(printf '%s\n8.8\n' "$ver" | sort -V | head -1)" != "8.8" ]; then
        echo "PTX ISA FLOOR BYPASS: .version $ver carries a 256-bit op ($want) that needs >= 8.8." >&2
    fi
}

run_ptxas_gate() {
    local ptxas_bin ptxas_log ptxas_cubin split_compile
    ptxas_bin="${PTXAS:-${CUDA_TOOLKIT_PATH:-/opt/cuda}/bin/ptxas}"
    if [ ! -x "$ptxas_bin" ]; then
        echo "PTXAS GATE FAILED: missing executable ptxas at $ptxas_bin" >&2
        exit 1
    fi
    mkdir -p "$here/../.cache/ptxas" 2>/dev/null || true
    ptxas_log="${AKS_PTXAS_LOG:-$here/../.cache/ptxas/build-rustgpu.ptxas.log}"
    ptxas_cubin="${AKS_PTXAS_CUBIN:-$here/../.cache/ptxas/build-rustgpu.cubin}"
    mkdir -p "$(dirname "$ptxas_log")" "$(dirname "$ptxas_cubin")" 2>/dev/null || true
    if [ "${AKS_PTXAS_DETERMINISTIC:-0}" = "1" ]; then
        split_compile=1
    else
        split_compile="${AKS_PTXAS_SPLIT_COMPILE:-0}"
    fi
    local ptxas_extra=()
    if [ "${AKS_PTX_LINEINFO:-0}" = "1" ]; then
        ptxas_extra+=(-lineinfo)
    fi
    "$ptxas_bin" -arch=sm_120a -O3 -v -Werror -warn-spills -warn-lmem-usage "${ptxas_extra[@]}" --split-compile="$split_compile" aks_rustgpu.ptx -o "$ptxas_cubin" >"$ptxas_log" 2>&1 || {
        echo "PTXAS COMPILE FAILED on aks_rustgpu.ptx (see $ptxas_log)" >&2
        tail -n 30 "$ptxas_log" >&2 || true
        ptx_isa_floor_bypass
        exit 1
    }
    python3 -B - "$ptxas_log" "${AKS_FUSED_SMEM_MAX:-24576}" "${AKS_FUSED_WIDE_SMEM_MAX:-49152}" <<'PTXAS_PY'
import re, sys

log_path, fused_smem_max, fused_wide_smem_max = (
    sys.argv[1],
    int(sys.argv[2]),
    int(sys.argv[3]),
)
CANONICAL_FUSED_ENTRIES = {
    "fused_decode",
    "fused_compose",
    "fused_prefill",
    "fused_mixed",
    "fused_verify",
    "fused_spec_round",
    "fused_batch_decode",
    "fused_draft",
    "fused_draft_ctx",
    "fused_step_advance",
}
WIDE_SMEM_ENTRIES = {
    "fused_verify",
    "fused_spec_round",
    "fused_batch_decode",
    "fused_prefill",
    "fused_mixed",
}
txt = open(log_path, encoding="utf-8", errors="replace").read()
cur = None
entry_props = {}
errs = []
for ln in txt.splitlines():
    m = re.search(r"Compiling entry function '([^']+)' for '([^']+)'", ln)
    if m:
        cur = m.group(1)
        entry_props[cur] = {"spills": [], "regs": None, "bars": None, "smem": 0, "cstack": 0}
        continue
    if not cur:
        continue
    ms = re.match(r"^\s*(\d+) bytes stack frame,\s*(\d+) bytes spill stores,\s*(\d+) bytes spill loads", ln)
    if ms:
        entry_props[cur]["spills"].append((int(ms.group(1)), int(ms.group(2)), int(ms.group(3))))
        continue
    mu = re.search(r"Used (\d+) registers,\s*used (\d+) barriers(?:,\s*(\d+) bytes cumulative stack size)?(?:,\s*(\d+) bytes smem)?", ln)
    if mu:
        entry_props[cur]["regs"] = int(mu.group(1))
        entry_props[cur]["bars"] = int(mu.group(2))
        entry_props[cur]["cstack"] = int(mu.group(3)) if mu.group(3) else 0
        entry_props[cur]["smem"] = int(mu.group(4)) if mu.group(4) else 0

found = set(entry_props.keys())
missing = sorted(CANONICAL_FUSED_ENTRIES - found)
extra = sorted(found - CANONICAL_FUSED_ENTRIES)
if missing:
    errs.append(f"missing canonical fused entries: {', '.join(missing)}")
if extra:
    errs.append(f"unexpected non-canonical PTX entries ({len(extra)}): {', '.join(extra[:10])}")

for cur, info in sorted(entry_props.items()):
    if info["regs"] is None:
        errs.append(f"{cur}: missing ptxas register summary")
        continue
    if info["regs"] > 128:
        errs.append(f"{cur}: regs={info['regs']} > 128")
    if info["bars"] > 8:
        errs.append(f"{cur}: barriers={info['bars']} > 8")
    smem_cap = fused_wide_smem_max if cur in WIDE_SMEM_ENTRIES else fused_smem_max
    if info["smem"] > smem_cap:
        errs.append(f"{cur}: smem={info['smem']} > {smem_cap}")
    if info["cstack"] > 0:
        errs.append(f"{cur}: cumulative_stack={info['cstack']} > 0")
    for idx, (st_f, sp_s, sp_l) in enumerate(info["spills"]):
        if st_f > 0 or sp_s > 0 or sp_l > 0:
            errs.append(f"{cur}[props#{idx}]: stack={st_f} spill_st={sp_s} spill_ld={sp_l} != 0")

if not entry_props:
    errs.append("no ptxas entry records parsed")
if errs:
    for e in errs[:20]:
        print(f"PTXAS GATE FAIL: {e}", file=sys.stderr)
    sys.exit(1)
print(
    f"ptxas sm_120a gate PASS: {len(entry_props)}/{len(CANONICAL_FUSED_ENTRIES)} canonical fused entries, "
    f"<=128 regs, barriers<=8, smem<={fused_smem_max} (wide<={fused_wide_smem_max}), 0 B stack/spills"
)
PTXAS_PY
    BUILT_CUBIN="$ptxas_cubin"
    BUILT_PTXAS_LOG="$ptxas_log"
}

BUILT_CUBIN=""
BUILT_PTXAS_LOG=""
oxide_extra=()
if [ "${AKS_PTX_LINEINFO:-0}" = "1" ]; then
    oxide_extra+=(--lineinfo)
fi
if ! env -u CUDA_DISABLE_PERF_BOOST CUDA_TOOLKIT_PATH="${CUDA_TOOLKIT_PATH:-/opt/cuda}" \
        cargo oxide build --arch sm_120a "${oxide_extra[@]}" -- --release --bin aks-rustgpu >"$log" 2>&1; then
    echo "KERNEL BUILD FAILED (rustc/oxide build); PTX NOT updated" >&2
    grep -E "^error|error\[|FAIL |panicked at" -A4 "$log" | sed -n '1,60p' >&2 || true
    ptx_isa_floor_bypass
    exit 1
fi
if [ ! -s aks_rustgpu.ptx ]; then
    echo "KERNEL BUILD left no aks_rustgpu.ptx; PTX NOT updated" >&2
    exit 1
fi
if grep -q '\.maxnreg' aks_rustgpu.ptx; then
    echo "REFUSING TO INSTALL: aks_rustgpu.ptx carries .maxnreg surgery; rebuild clean" >&2
    exit 1
fi
if grep -qE '^\s*\.local\b|\b(st|ld)\.local\b' aks_rustgpu.ptx; then
    echo "REFUSING TO INSTALL: aks_rustgpu.ptx emits .local / st.local / ld.local; rebuild zero-spill" >&2
    exit 1
fi

run_ptxas_gate

if [ "${AKS_SKIP_SELFTEST:-0}" != "1" ]; then
    if [ ! -x ./target/release/aks-rustgpu ]; then
        echo "KERNEL BUILD left no executable ./target/release/aks-rustgpu; PTX NOT updated" >&2
        exit 1
    fi
    if ! env -u CUDA_DISABLE_PERF_BOOST CUDA_TOOLKIT_PATH="${CUDA_TOOLKIT_PATH:-/opt/cuda}" \
            AKS_SELFTEST_CUBIN="$BUILT_CUBIN" \
            ./target/release/aks-rustgpu >>"$log" 2>&1; then
        echo "KERNEL SELF-TEST FAILED; PTX NOT updated" >&2
        grep -E "^error|error\[|FAIL |panicked at" -A4 "$log" | sed -n '1,60p' >&2 || true
        grep -E "DriverError|CUDA_ERROR" "$log" | sed -n '1,5p' >&2 || true
        ptx_isa_floor_bypass
        exit 1
    fi
    if ! grep -q "ALL RUST GPU KERNEL CHECKS PASSED" "$log"; then
        echo "KERNEL BUILD produced no success marker; PTX NOT updated" >&2
        grep -E "FAIL |panicked at" -A3 "$log" | sed -n '1,40p' >&2 || true
        exit 1
    fi
    echo "ALL RUST GPU KERNEL CHECKS PASSED"
else
    echo "SKIPPED KERNEL SELF-TESTS (--no-test / AKS_SKIP_SELFTEST=1)"
fi

# Publish atomically and re-read to verify integrity.
sha_src="$(sha256sum aks_rustgpu.ptx | awk '{print $1}')"
mkdir -p "$(dirname "$target_ptx")"
cp aks_rustgpu.ptx "$target_ptx.tmp-w8"
mv -f "$target_ptx.tmp-w8" "$target_ptx"
if [ -n "$BUILT_PTXAS_LOG" ] && [ -f "$BUILT_PTXAS_LOG" ]; then
    touch "$BUILT_PTXAS_LOG"
fi
sha_dst="$(sha256sum "$target_ptx" | awk '{print $1}')"
if [ "$sha_src" != "$sha_dst" ]; then
    echo "INSTALL VERIFY FAILED: $target_ptx is $sha_dst, built $sha_src" >&2
    exit 1
fi
mkdir -p "$here/../.cache" 2>/dev/null || true
printf '%s\tbuild-rustgpu.sh\tcaps=%s\tsha256=%s\tptx=%s\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  "$(grep -c '\.maxnreg' "$target_ptx" || true)" "$sha_dst" "$target_ptx" \
  >> "$here/../.cache/ptx-installer.tsv"
echo "installed $(basename "$target_ptx") sha256=$sha_dst"

# Enforce 1:1 canonical fused PTX <-> engine symbol parity.
python3 -B "$here/verify-ptx-symbols.py" --strict

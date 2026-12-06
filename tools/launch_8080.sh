#!/usr/bin/env bash
# launch_8080.sh — single-path fused + DFlash2 + K8V4 + PLE-HMM + Wide-W 2048 boot launcher.
#
# Enforces the Wave-8 zero-fallback, zero-throttle contract:
#   * Refuses boot unless LAUNCH=1 is explicitly requested.
#   * Unsets CUDA_DISABLE_PERF_BOOST and execs via `env -u CUDA_DISABLE_PERF_BOOST`.
#   * Enforces pre-flight GPU zero-throttle check (600 W power limit + 0 active throttle flags).
#   * Enforces optimal container `${AKS_MODEL_WEIGHTS_DIR:-$HOME/model-weights}/DevelopingDad-opt-v1.aksie`
#     (native MXFP8 lm_head, native MXFP8 all 97 HC blocks, MXFP8 trunk, 0 dead mtp.*).
#   * Enforces DFlash2 speculative drafter presence (`LEG=dflash2` ONLY; no `plain` fallback).
#   * Pins Wide-W `AKS_CHUNK=2048`, K8V4 (`AKS_KV=k8v4 AKS_QSA_KV=1`), PLE-HMM (`AKS_PLE_HMM=1`),
#     and baked MoE splits (`AKS_KS_G=8 AKS_KS_D=10`).
#
# Usage:
#   bash tools/launch_8080.sh                              # guard refusal (exit 2), NO boot
#   LAUNCH=1 bash tools/launch_8080.sh                     # boot optimized fused + DFlash2 server
#   LAUNCH=1 PORT=8080 CONTEXT=262144 AGENTS=5 MODEL=$HOME/model-weights/DevelopingDad-opt-v1.aksie bash tools/launch_8080.sh
set -euo pipefail
unset CUDA_DISABLE_PERF_BOOST

ROOT="${AKS_REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$ROOT"

if [ "${LAUNCH:-0}" != "1" ]; then
  cat >&2 <<'MSG'
REFUSAL: tools/launch_8080.sh does not boot unless LAUNCH=1 is asked for explicitly.
  Real boot (single optimized fused + DFlash2 + K8V4 + PLE-HMM + Wide-W 2048 path):
    env -u CUDA_DISABLE_PERF_BOOST LAUNCH=1 bash tools/launch_8080.sh
MSG
  exit 2
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
CONTEXT_DEFAULT=262144
CONTEXT_MAX=1000000
CONTEXT="${CONTEXT:-$CONTEXT_DEFAULT}"
AGENTS="${AGENTS:-5}"

PROFILE="${PROFILE:-serving}"
if [ "$PROFILE" != "serving" ]; then
  echo "ERROR: PROFILE must be 'serving' (single optimized K8V4 + PLE-HMM path), got '$PROFILE'; refusing to boot." >&2
  exit 1
fi

LEG="${LEG:-dflash2}"
if [ "$LEG" != "dflash2" ]; then
  echo "ERROR: LEG must be 'dflash2' (single optimized fused + DFlash2 path; plain/fallback legs are deleted), got '$LEG'; refusing to boot." >&2
  exit 1
fi

if [ -n "${KV:-}" ] && [ "$KV" != "8/4" ] && [ "$KV" != "k8v4" ]; then
  echo "ERROR: KV override '$KV' refused; only K8V4 is supported on the single optimized path." >&2
  exit 1
fi
if [ -n "${PLE:-}" ] && [ "$PLE" != "ram" ] && [ "$PLE" != "hmm" ]; then
  echo "ERROR: PLE override '$PLE' refused; only PLE-HMM (host RAM) is supported." >&2
  exit 1
fi

if [ -n "${AKS_CHUNK:-}" ] && [ "$AKS_CHUNK" != "2048" ]; then
  echo "ERROR: AKS_CHUNK='$AKS_CHUNK' refused; Wide-W AKS_CHUNK=2048 is mandatory." >&2
  exit 1
fi
for retired in AKS_MTP AKS_PDL_PREFETCH AKS_PDL_CTAS AKS_MOE_UNION AKS_DSPINE_WEIGHTS AKS_DSPINE_CAPTURE AKS_GRAPH AKS_NO_ATTN_FUSE; do
  if [ -n "${!retired+x}" ]; then
    echo "ERROR: retired fallback env '$retired' is set; unset it before booting." >&2
    exit 1
  fi
done

# Reject forbidden/retired env overrides inside EXTRA_ENV.
if [ -n "${EXTRA_ENV:-}" ]; then
  for tok in $EXTRA_ENV; do
    case "$tok" in
      CUDA_DISABLE_PERF_BOOST=*|AKS_FUSED=0|AKS_FUSED=false|AKS_FUSED=off|AKS_MEGA=0|AKS_QSA_KV=0|AKS_KV=f32|AKS_SPEC=0|AKS_DFLASH2=0|AKS_PLE_VRAM=1|AKS_PLE_HMM=0|AKS_MTP=*|AKS_PDL_PREFETCH=*|AKS_PDL_CTAS=*|AKS_MOE_UNION=*|AKS_DSPINE_*=*|AKS_GRAPH=*|AKS_NO_ATTN_FUSE=*)
        echo "ERROR: EXTRA_ENV carries forbidden/suboptimal flag '$tok'; refusing to boot." >&2
        exit 1
        ;;
      AKS_CHUNK=*)
        if [ "$tok" != "AKS_CHUNK=2048" ]; then
          echo "ERROR: EXTRA_ENV sets '$tok' (Wide-W AKS_CHUNK=2048 is mandatory); refusing to boot." >&2
          exit 1
        fi
        ;;
    esac
  done
fi

PRE="${PRE:-}"
STATE_DIR="${AKS_STATE_DIR:-$HOME/.local/state/aksie}"
LOG="${LOG:-$STATE_DIR/aksie.log}"
BG="${BG:-$STATE_DIR/aksie.bg}"
BIN="./target/release/aksie"

mkdir -p "$STATE_DIR"

[ -x "$BIN" ] || { echo "ERROR: engine binary $BIN not found (build it first)" >&2; exit 1; }

case "$PORT" in
  '' | *[!0-9]*) echo "ERROR: PORT must be numeric, got '$PORT'" >&2; exit 1 ;;
esac
case "$CONTEXT" in
  '' | *[!0-9]*) echo "ERROR: CONTEXT must be numeric, got '$CONTEXT'" >&2; exit 1 ;;
esac
case "$AGENTS" in
  '' | *[!0-9]*) echo "ERROR: AGENTS must be numeric, got '$AGENTS'" >&2; exit 1 ;;
esac
if [ "$AGENTS" -lt 1 ]; then
  echo "ERROR: AGENTS=$AGENTS admits no session; refusing to boot." >&2
  exit 1
fi
if [ "$CONTEXT" -lt 1 ] || [ "$CONTEXT" -gt "$CONTEXT_MAX" ]; then
  echo "ERROR: CONTEXT=$CONTEXT outside enforced window 1..=$CONTEXT_MAX; refusing to boot." >&2
  exit 1
fi

# Canonical optimal container path (NO fallback chain to legacy/suboptimal .aksie or HF dirs).
MODEL="${MODEL:-${AKS_MODEL_WEIGHTS_DIR:-$HOME/model-weights}/DevelopingDad-opt-v1.aksie}"
if [ ! -f "$MODEL" ]; then
  echo "ERROR: optimal weight container not found: $MODEL" >&2
  echo "       repack into ${AKS_MODEL_WEIGHTS_DIR:-$HOME/model-weights}/DevelopingDad-opt-v1.aksie first; refusing to boot." >&2
  exit 1
fi

# Verify the .aksie container metadata meets the locked Wave-8 optimal schema:
#   - native MXFP8 lm_head (`F8_E4M3` + `U8` scale)
#   - native MXFP8 all 97 HC `input_mix_weight_{down,up}` (`F8_E4M3` + `U8` scale, 0 BF16)
#   - native MXFP8 dense trunk (`F8_E4M3` + `U8` scale)
#   - zero retired `mtp.*` tensors
python3 -B - "$MODEL" <<'AKSIE_CHECK_PY'
import json, struct, sys

path = sys.argv[1]
with open(path, "rb") as fh:
    hdr = fh.read(24)
    if len(hdr) < 24 or hdr[:8] != b"AKSIE\x01\x00\x00":
        sys.exit(f"ERROR: {path} is not a valid AKSIE v1 container")
    meta_off, meta_len = struct.unpack("<QQ", hdr[8:24])
    fh.seek(meta_off)
    meta = json.loads(fh.read(meta_len).decode("utf-8"))

tensors = meta.get("tensors") or {}
errs = []

lm = tensors.get("lm_head.weight")
lm_s = tensors.get("lm_head.weight_scale")
if not lm or lm.get("dtype") != "F8_E4M3":
    errs.append(f"lm_head.weight dtype={lm.get('dtype') if lm else '<missing>'} (require F8_E4M3)")
if not lm_s or lm_s.get("dtype") != "U8":
    errs.append(f"lm_head.weight_scale dtype={lm_s.get('dtype') if lm_s else '<missing>'} (require U8)")

hc_weights = [
    (k, v) for k, v in tensors.items()
    if (k.endswith(".input_mix_weight_down.weight") or k.endswith(".input_mix_weight_up.weight"))
    and not k.startswith("mtp.")
]
if len(hc_weights) < 194:
    errs.append(f"expected >= 194 HC input_mix_weight_{{down,up}} tensors, found {len(hc_weights)}")
bad_hc = [f"{k}={v.get('dtype')}" for k, v in hc_weights if v.get("dtype") != "F8_E4M3"]
missing_hc_s = [
    k for k, _ in hc_weights
    if (tensors.get(k + "_scale") or {}).get("dtype") != "U8"
]
if bad_hc:
    errs.append(f"{len(bad_hc)} suboptimal non-F8_E4M3 HC weight(s) e.g. {', '.join(bad_hc[:4])}")
if missing_hc_s:
    errs.append(f"{len(missing_hc_s)} HC weight(s) missing U8 _scale e.g. {', '.join(missing_hc_s[:4])}")

mtp_tensors = [k for k in tensors if k.startswith("mtp.")]
if mtp_tensors:
    errs.append(f"suboptimal container still carries {len(mtp_tensors)} dead mtp.* tensor(s)")

trunk_sample = [
    k for k in tensors
    if any(k.endswith(suf) for suf in (
        ".linear_attn.in_proj_qkv.weight",
        ".self_attn.q_proj.weight",
        ".mlp.shared_expert.gate_proj.weight",
    ))
]
bad_trunk = [f"{k}={tensors[k].get('dtype')}" for k in trunk_sample if tensors[k].get("dtype") != "F8_E4M3"]
if not trunk_sample:
    errs.append("no dense trunk projection tensors found")
elif bad_trunk:
    errs.append(f"{len(bad_trunk)} non-F8_E4M3 trunk projection(s) e.g. {', '.join(bad_trunk[:4])}")

if errs:
    print(f"ERROR: container {path} failed Wave-8 optimal schema check:", file=sys.stderr)
    for e in errs:
        print(f"  - {e}", file=sys.stderr)
    sys.exit(1)

print(
    f"CONTAINER PASS: {path} (tensors={len(tensors)}, head_fp8=true, "
    f"hc_fp8=true[{len(hc_weights)}], trunk_mxfp8=true, mtp=0)"
)
AKSIE_CHECK_PY

# Verify DFlash2 drafter weights are present (mandatory for LEG=dflash2 single path).
DFLASH2_PATH=""
if [ -n "${AKS_DFLASH2_WEIGHTS:-}" ]; then
  if [ -f "$AKS_DFLASH2_WEIGHTS" ]; then
    DFLASH2_PATH="$AKS_DFLASH2_WEIGHTS"
  elif [ -f "$AKS_DFLASH2_WEIGHTS/model.safetensors" ]; then
    DFLASH2_PATH="$AKS_DFLASH2_WEIGHTS/model.safetensors"
  fi
else
  for d in \
    ${AKS_MODEL_WEIGHTS_DIR:-$HOME/model-weights}/dflash2/model.safetensors \
    ${AKS_MODEL_WEIGHTS_DIR:-$HOME/model-weights}/AKS-inference-engine/Qwen3.8-Flash-Next-DFlash2/model.safetensors; do
    if [ -f "$d" ]; then DFLASH2_PATH="$d"; break; fi
  done
fi
if [ -z "$DFLASH2_PATH" ] || [ ! -f "$DFLASH2_PATH" ]; then
  echo "ERROR: mandatory DFlash2 safetensors weights not found; refusing to boot without speculative drafter." >&2
  exit 1
fi
echo "DRAFTER   PASS: $DFLASH2_PATH"

# Pre-flight GPU zero-throttle check (verified Blackwell RTX PRO 6000 contract):
#   - power.limit & enforced.power.limit >= 600 W (and at hardware max_limit)
#   - pstate in {P0, P1}
#   - clocks.mem >= 14001 MHz (factory full GDDR7 bandwidth; 14637 is NVML offset reporting artifact)
#   - (clocks_event_reasons.active & 0xFE) == 0 (zero AppClocks 0x02 | SwPowerCap 0x04 | HwSlowdown 0x08 |
#     SyncBoost 0x10 | SwThermal 0x20 | HwThermal 0x40 | HwPowerBrake 0x80; allows Reliability 0x400 and pre-CUDA GpuIdle 0x01)
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found; refusing to boot without GPU zero-throttle telemetry." >&2
  exit 1
fi
python3 -B - <<'GPU_CHECK_PY'
import subprocess, sys

fields = [
    "name",
    "power.limit",
    "power.max_limit",
    "enforced.power.limit",
    "pstate",
    "clocks.mem",
    "clocks.max.mem",
    "clocks.gr",
    "clocks.max.gr",
    "clocks_event_reasons.active",
    "clocks_event_reasons.sw_power_cap",
    "clocks_event_reasons.hw_slowdown",
    "clocks_event_reasons.hw_thermal_slowdown",
    "clocks_event_reasons.hw_power_brake_slowdown",
    "clocks_event_reasons.sw_thermal_slowdown",
    "clocks_event_reasons.sync_boost",
    "clocks_event_reasons.applications_clocks_setting",
]
res = subprocess.run(
    ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader"],
    capture_output=True,
    text=True,
    timeout=10,
)
if res.returncode != 0 or not res.stdout.strip():
    sys.exit(f"ERROR: nvidia-smi zero-throttle query failed: {res.stderr.strip()}")

row = [c.strip() for c in res.stdout.strip().splitlines()[0].split(",")]
if len(row) != len(fields):
    sys.exit(f"ERROR: unexpected nvidia-smi column count ({len(row)} != {len(fields)}): {row}")
info = dict(zip(fields, row))

def parse_watts(s):
    return float(s.replace("W", "").strip())

def parse_mhz(s):
    return int(float(s.replace("MHz", "").strip()))

errs = []
try:
    p_lim = parse_watts(info["power.limit"])
    p_max = parse_watts(info["power.max_limit"])
    p_enf = parse_watts(info["enforced.power.limit"])
    mem_mhz = parse_mhz(info["clocks.mem"])
    reasons = int(info["clocks_event_reasons.active"], 0)
except ValueError as exc:
    sys.exit(f"ERROR: unable to parse GPU telemetry from nvidia-smi ({exc}): {info}")

if p_lim < 600.0 or p_enf < 600.0:
    errs.append(f"GPU power limit throttled below 600 W: power.limit={p_lim:.2f}W enforced={p_enf:.2f}W (max={p_max:.2f}W)")
if p_enf < p_max - 0.5:
    errs.append(f"GPU enforced power limit ({p_enf:.2f}W) below hardware max ({p_max:.2f}W)")

pstate = info["pstate"].strip().upper()
if pstate not in ("P0", "P1"):
    errs.append(f"GPU pstate={pstate} outside approved full-performance states {{P0, P1}}")

if mem_mhz < 14001:
    errs.append(f"GPU memory clock downclocked: {mem_mhz} MHz < required 14001 MHz GDDR7 factory full speed")

UNAPPROVED_THROTTLE_MASK = 0xFE  # AppClocks(0x02)|SwPowerCap(0x04)|HwSlowdown(0x08)|SyncBoost(0x10)|SwThermal(0x20)|HwThermal(0x40)|HwPowerBrake(0x80)
if (reasons & UNAPPROVED_THROTTLE_MASK) != 0:
    errs.append(
        f"unapproved GPU clock throttle bitmask active: reasons=0x{reasons:x} "
        f"(masked=0x{reasons & UNAPPROVED_THROTTLE_MASK:x} != 0)"
    )

throttle_keys = [
    "clocks_event_reasons.sw_power_cap",
    "clocks_event_reasons.hw_slowdown",
    "clocks_event_reasons.hw_thermal_slowdown",
    "clocks_event_reasons.hw_power_brake_slowdown",
    "clocks_event_reasons.sw_thermal_slowdown",
    "clocks_event_reasons.sync_boost",
    "clocks_event_reasons.applications_clocks_setting",
]
active_throttles = [
    k.split(".", 1)[1]
    for k in throttle_keys
    if info[k].strip().lower() == "active"
]
if active_throttles:
    errs.append(f"unapproved GPU clock throttle flag(s) active: {', '.join(active_throttles)}")

if errs:
    print("ERROR: GPU zero-throttle pre-flight gate FAILED:", file=sys.stderr)
    for e in errs:
        print(f"  - {e}", file=sys.stderr)
    sys.exit(1)

print(
    f"GPU GATE  PASS: {info['name']} power={p_enf:.0f}/{p_max:.0f}W "
    f"pstate={pstate} gr={info['clocks.gr']}/{info['clocks.max.gr']} "
    f"mem={mem_mhz}MHz reasons=0x{reasons:x} (throttle_bits=0x0)"
)
GPU_CHECK_PY

# Check Linux vm.compaction_proactiveness == 0 (avoids kernel THP compaction stalls during PLE-HMM / pinned DMA).
if [ -r /proc/sys/vm/compaction_proactiveness ]; then
  compaction_proactiveness=$(tr -d '[:space:]' < /proc/sys/vm/compaction_proactiveness 2>/dev/null || echo "")
  if [ "$compaction_proactiveness" = "0" ]; then
    echo "SYSCTL    PASS: vm.compaction_proactiveness=0"
  else
    echo "WARN: vm.compaction_proactiveness=${compaction_proactiveness:-unknown} (recommended 0 to avoid THP compaction latency spikes; run: sudo sysctl -w vm.compaction_proactiveness=0)" >&2
  fi
else
  echo "WARN: /proc/sys/vm/compaction_proactiveness unavailable; cannot verify vm.compaction_proactiveness=0" >&2
fi

CMD=("$BIN" start --host "$HOST" --port "$PORT" --headless --profile serving --context "$CONTEXT" --agents "$AGENTS" --container "$MODEL")
if [ -n "${MMPROJ:-}" ]; then
  if [ ! -f "$MMPROJ" ]; then
    echo "ERROR: MMPROJ=$MMPROJ does not exist; unset MMPROJ to serve text-only." >&2
    exit 1
  fi
  CMD+=(--vision --mmproj "$MMPROJ")
fi

# Host-only pre-admission check before tearing down or spending a GPU boot.
pjson=$("$BIN" plan --profile serving --context "$CONTEXT" --agents "$AGENTS" --json 2>/dev/null || true)
pinfo=$(printf '%s' "$pjson" | python3 -B -c '
import json, sys
try:
    d = json.load(sys.stdin)
    print(int(d.get("admitted") or 0),
          int(d.get("max_conversations") or 0),
          round(float(d.get("headroom_gib") or 0) * 1.073741824, 9))
except Exception:
    print("unknown unknown unknown")' 2>/dev/null || echo "unknown unknown unknown")
read -r p_adm p_ceil p_head <<<"$pinfo"
case "$p_adm" in
  '' | *[!0-9]*)
    echo "NOTE  planner gave no JSON; booting without a pre-admission check." ;;
  *)
    if [ "$p_adm" -lt "$AGENTS" ]; then
      echo "ERROR: planner admits $p_adm of $AGENTS agents at context $CONTEXT" >&2
      echo "       (profile serving, ceiling $p_ceil, headroom $p_head GB)." >&2
      exit 1
    fi
    echo "PLAN    profile=serving context=$CONTEXT agents=$AGENTS admitted=$p_adm ceiling=$p_ceil headroom_GB=$p_head" ;;
esac

echo "Stopping any existing AKSIE instance..."
"$BIN" stop >/dev/null 2>&1 || true
pkill -f '[a]ksie' || true
sleep 1

# Single optimized serving environment (fused + DFlash2 + K8V4 + PLE-HMM + Wide-W 2048).
SHIPPED_ENV="AKS_MEGA=1 AKS_FUSED=1 AKS_QSA_KV=1 AKS_KV=k8v4 AKS_SPEC=1 AKS_DFLASH2=1 AKS_AGENTS=$AGENTS AKS_CHUNK=2048 AKS_MEGA_HEAD=1 AKS_KS_G=8 AKS_KS_D=10 AKS_PLE_HMM=1 AKS_PLE_WARM=sync AKS_PLE_RAW_PREFILL=1 AKS_CUBIN_FASTBOOT=1"

printf 'About to run:'
printf ' %q' "${CMD[@]}"
printf '\n'
echo "       with env: -u CUDA_DISABLE_PERF_BOOST ${EXTRA_ENV:+$EXTRA_ENV }$SHIPPED_ENV${PRE:+  prefix: $PRE}"
echo "Logging to $LOG (bg pidfile: $BG)"

if [ "$(ulimit -l)" != "unlimited" ]; then
  sudo -n prlimit --memlock=unlimited --pid $$ 2>/dev/null || true
fi

OOM_SCORE_ADJ="${OOM_SCORE_ADJ:--900}"
apply_oom_score_adj() {
  local pid="$1"
  [ -n "$pid" ] && [ -e "/proc/$pid/oom_score_adj" ] || return 0
  sudo -n sh -c 'printf -- "%s\n" "$1" > "/proc/$2/oom_score_adj"' _ "$OOM_SCORE_ADJ" "$pid" 2>/dev/null || true
}

setsid $PRE env -u CUDA_DISABLE_PERF_BOOST ${EXTRA_ENV:-} $SHIPPED_ENV \
    "${CMD[@]}" < /dev/null >> "$LOG" 2>&1 &
BG_PID=$!
echo "$BG_PID" > "$BG"
apply_oom_score_adj "$BG_PID"

echo "Waiting for AKSIE generator to report online on $HOST:$PORT (up to 90s)..."
alive() {
  kill -0 "$BG_PID" 2>/dev/null && return 0
  pgrep -f "[a]ksie start --host $HOST --port $PORT" >/dev/null 2>&1
}
online=0
died_at=0
for i in $(seq 1 90); do
  for p in $(pgrep -f "[a]ksie start --host $HOST --port $PORT" 2>/dev/null); do
    if [ "$(cat "/proc/$p/oom_score_adj" 2>/dev/null || true)" != "$OOM_SCORE_ADJ" ]; then
      apply_oom_score_adj "$p"
    fi
  done
  if "$BIN" status --url "$HOST:$PORT" >/dev/null 2>&1; then
    echo "AKSIE online and serving on $HOST:$PORT at ${i}s!"
    online=1
    break
  fi
  if [ "$i" -gt 3 ] && ! alive; then
    died_at=$i
    break
  fi
  sleep 1
done

if [ "$online" -eq 1 ]; then
  for p in $(pgrep -f "[a]ksie start --host $HOST --port $PORT" 2>/dev/null || echo "$BG_PID"); do
    apply_oom_score_adj "$p"
    echo "OOM_ADJ   pid=$p oom_score_adj=$(cat "/proc/$p/oom_score_adj" 2>/dev/null || echo unknown)"
  done
  "$BIN" status --url "$HOST:$PORT"
else
  if [ "$died_at" -gt 0 ]; then
    echo "ERROR: AKSIE exited at ${died_at}s without ever serving; its own last words:" >&2
  else
    echo "ERROR: AKSIE failed to come online within 90s" >&2
  fi
  tail -n 35 "$LOG" >&2
  exit 1
fi

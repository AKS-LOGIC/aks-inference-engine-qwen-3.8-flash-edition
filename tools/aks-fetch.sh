#!/usr/bin/env bash
# tools/aks-fetch.sh — parallel range downloader for Hugging Face files.
# Supports multi-interface binding (--interface <dev>) for multi-WAN / dual-homed downloading.
# Usage: aks-fetch.sh <repo> <file> <dest> [streams] [chunk_MiB] [interface]
set -euo pipefail
repo="${1:?repo}"; file="${2:?file}"; dest="${3:?dest}"
streams="${4:-8}"; chunk_mib="${5:-512}"
iface="${6:-}"

url="https://huggingface.co/${repo}/resolve/main/${file}"
CURLCFG="${TMPDIR:-/tmp}/.aks-curl-$$.cfg"
umask 077
if [ -s "$HOME/.config/aks/hf_session" ]; then
  printf 'header = "Cookie: token=%s"\n' "$(cat "$HOME/.config/aks/hf_session")" > "$CURLCFG"
  AUTH=(--config "$CURLCFG")
else
  AUTH=()
fi
trap 'rm -f "$CURLCFG"' EXIT

IFACE_ARG=()
if [ -n "$iface" ]; then
  IFACE_ARG=(--interface "$iface")
fi

if [ -f "${dest}.complete" ]; then echo "  already complete: ${dest}"; exit 0; fi

# discover size via a 1-byte range (server reports content-range)
hdr=$(curl -sSIL "${IFACE_ARG[@]}" --max-time 60 "${AUTH[@]}" -r 0-0 "$url" | tr -d '\r')
size=$(printf '%s\n' "$hdr" | awk 'BEGIN{IGNORECASE=1} /^content-range:.*bytes 0-0\//{split($0,a,"/"); print a[2]; exit}')
if [ -z "${size:-}" ] || [ "$size" = "0" ]; then
  size=$(printf '%s\n' "$hdr" | awk 'BEGIN{IGNORECASE=1} /^content-length:/{v=$2} END{print v}')
fi
echo "  ${file}: size=${size} bytes, streams=${streams}, chunk=${chunk_mib}MiB${iface:+, iface=${iface}}"
[ -z "${size:-}" ] && { echo "  cannot determine size"; exit 1; }

chunk=$(( chunk_mib * 1024 * 1024 ))
n=$(( (size + chunk - 1) / chunk ))
mkdir -p "${dest}.parts" "$(dirname "$dest")"
pids=(); missing=0
for i in $(seq 0 $((n-1))); do
  lo=$(( i * chunk )); hi=$(( lo + chunk - 1 )); [ $hi -ge $size ] && hi=$(( size - 1 ))
  part="${dest}.parts/$(printf '%05d' "$i")"
  if [ -f "$part" ] && [ "$(stat -c %s "$part")" = "$(( hi - lo + 1 ))" ]; then continue; fi
  curl -sSL "${IFACE_ARG[@]}" --retry 5 --retry-delay 3 --max-time 7200 "${AUTH[@]}" -r "${lo}-${hi}" -o "$part" "$url" &
  pids+=($!)
  if [ "${#pids[@]}" -ge "$streams" ]; then
    for p in "${pids[@]}"; do wait "$p" || missing=$((missing+1)); done
    pids=()
  fi
done
for p in "${pids[@]}"; do wait "$p" || missing=$((missing+1)); done
[ "$missing" -gt 0 ] && { echo "  $missing stream(s) failed; rerun to resume"; exit 2; }

echo "  assembling ${n} parts -> ${dest}"
: > "$dest"
for i in $(seq 0 $((n-1))); do
  part="${dest}.parts/$(printf '%05d' "$i")"
  [ -f "$part" ] || { echo "  missing part $i"; exit 3; }
  cat "$part" >> "$dest"
done
got=$(stat -c %s "$dest")
if [ "$got" != "$size" ]; then echo "  SIZE MISMATCH got=$got want=$size"; exit 4; fi
rm -rf "${dest}.parts"
touch "${dest}.complete"
echo "  OK ${dest} (${got} bytes)"

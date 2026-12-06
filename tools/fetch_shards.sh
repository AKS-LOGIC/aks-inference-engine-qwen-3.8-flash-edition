#!/usr/bin/env bash
set -euo pipefail

DEST_DIR="${AKS_MODEL_WEIGHTS_DIR:-$HOME/model-weights}/AKS-inference-engine/DevelopingDad-NVFP4-Abliterated"
REPO="DevelopingDad/Qwen3.8-Flash-Next-FP4-Local-Abliterated"
ROOT="${AKS_REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"

mkdir -p "$DEST_DIR/tensors"
cd "$ROOT"

echo "=== Multi-Shard Parallel Downloader ==="
echo "Concurrency: 4 shards simultaneously (6 streams/shard = 24 parallel streams)"

MAX_PARALLEL=4

download_shard() {
  local i="$1"
  local shard_idx
  shard_idx=$(printf '%05d' "$i")
  local file="tensors/model-${shard_idx}-of-00021.safetensors"
  local target="$DEST_DIR/$file"

  if [ -f "${target}.complete" ]; then
    echo "[$(date +'%T')] Shard ${i}/21 already complete: $file"
    return 0
  fi

  local attempt=1
  while [ ! -f "${target}.complete" ]; do
    echo "[$(date +'%T')] [FETCH] Shard ${i}/21 (try $attempt): $file"
    if bash "$ROOT/tools/aks-fetch.sh" "$REPO" "$file" "$target" 6 512 "${AKS_FETCH_IFACE:-}"; then
      break
    else
      echo "[$(date +'%T')] [RETRY] Transient failure on shard $i, resuming in 2s..."
      attempt=$((attempt + 1))
      sleep 2
    fi
  done
  echo "[$(date +'%T')] [DONE] Shard ${i}/21: $file"
}

export -f download_shard
export DEST_DIR REPO ROOT

# Use xargs to maintain exactly 4 parallel shard downloaders
seq 1 21 | xargs -n 1 -P "$MAX_PARALLEL" -I {} bash -c 'download_shard "$@"' _ {}

echo "=== All 21 shards downloaded successfully ==="
touch "$DEST_DIR/ALL_SHARDS_COMPLETE"

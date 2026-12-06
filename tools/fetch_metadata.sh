#!/usr/bin/env bash
set -euo pipefail

DEST_DIR="${AKS_MODEL_WEIGHTS_DIR:-$HOME/model-weights}/AKS-inference-engine/DevelopingDad-NVFP4-Abliterated"
REPO="DevelopingDad/Qwen3.8-Flash-Next-FP4-Local-Abliterated"
ROOT="${AKS_REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"

mkdir -p "$DEST_DIR"

files=(
  "generation_config.json"
  "tokenizer_config.json"
  "model.safetensors.index.json"
  "chat_template.jinja"
  "tokenizer.json"
  "vocab.json"
  "merges.txt"
  "preprocessor_config.json"
  "provenance.json"
  "bake-selection.json"
  "frozen-directions.json"
)

for f in "${files[@]}"; do
  echo "Fetching $f..."
  bash "$ROOT/tools/aks-fetch.sh" "$REPO" "$f" "$DEST_DIR/$f" 4 1
done

echo "Metadata download complete."

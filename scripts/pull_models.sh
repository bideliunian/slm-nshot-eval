#!/usr/bin/env bash
# Download all benchmark models for MLX (primary) and Ollama (fallback).
# MLX models are downloaded on first use by mlx-lm automatically.
# This script pre-caches them and pulls Ollama tags as a fallback.
#
# Run once before benchmarking:
#   bash scripts/pull_models.sh [--mlx-only | --ollama-only]

set -e

MLX_ONLY=false
OLLAMA_ONLY=false
for arg in "$@"; do
  [[ "$arg" == "--mlx-only" ]]   && MLX_ONLY=true
  [[ "$arg" == "--ollama-only" ]] && OLLAMA_ONLY=true
done

# ---------------------------------------------------------------------------
# MLX downloads (pre-cache via mlx_lm.convert / snapshot_download)
# ---------------------------------------------------------------------------
if ! $OLLAMA_ONLY; then
  echo "=== Downloading MLX weights ==="
  echo "(mlx-lm auto-downloads on first use; this just pre-caches them)"

  python3 - << 'PYEOF'
from huggingface_hub import snapshot_download

repos = [
    # Qwen 3.5 series
    "mlx-community/Qwen3.5-0.8B-4bit",
    "mlx-community/Qwen3.5-2B-4bit",
    "mlx-community/Qwen3.5-4B-4bit",
    "mlx-community/Qwen3.5-9B-4bit",
    # 4B tier comparators
    "mlx-community/Phi-4-mini-instruct-4bit",
    "mlx-community/gemma-3-4b-it-4bit",
    # 3B comparator
    "mlx-community/Llama-3.2-3B-Instruct-4bit",
]

for repo in repos:
    print(f"  Caching {repo} ...")
    snapshot_download(repo_id=repo)
    print(f"  Done: {repo}")

print("All MLX weights cached.")
PYEOF
fi

# ---------------------------------------------------------------------------
# Ollama pulls (fallback / --ollama-only mode)
# ---------------------------------------------------------------------------
if ! $MLX_ONLY; then
  echo ""
  echo "=== Pulling Ollama tags (fallback backend) ==="
  ollama pull qwen3.5:0.8b
  ollama pull qwen3.5:2b
  ollama pull qwen3.5:4b
  ollama pull qwen3.5:9b
  ollama pull phi4-mini
  ollama pull gemma3:4b
  ollama pull llama3.2:3b
  echo "All Ollama models pulled."
fi

echo ""
echo "Done. Verify Ollama models with: ollama list"
echo "MLX weights are in: ~/.cache/huggingface/hub/"

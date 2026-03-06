# slm-nshot-eval

Benchmark for N-shot degradation across frontier small language models (≤10B parameters).

## Setup

```bash
uv sync
bash scripts/pull_models.sh
```

## Run

```bash
# Quick validation (single model, 2 shot levels)
uv run python -m src.runner --suite data/n_shot.jsonl --models qwen3.5:0.8b --shots 0 1

# Primary 4B tier comparison
uv run python -m src.runner --suite data/n_shot.jsonl \
  --models qwen3.5:4b phi4-mini gemma3:4b \
  --shots 0 1 2 4 8 --shot-selection tfidf random

# Full benchmark
uv run python -m src.runner --all
```

## Visualize

```bash
uv run python -m src.visualize results/<timestamp>.json
```

## Project Layout

- `src/config.py` — model registry (ollama tags, MLX repos, thinking-mode flag)
- `src/backends/` — Ollama and MLX inference backends
- `src/shot_selector.py` — TF-IDF and random few-shot example selection
- `src/evaluator.py` — accuracy checks (contains, exact, rouge1, format)
- `src/response_parser.py` — `<think>` tag parsing and thinking-leak detection
- `src/runner.py` — CLI: sweeps shots × models → results JSON
- `src/visualize.py` — degradation curve charts (3 figures: all models, 4B tier, Qwen scaling)
- `data/n_shot.jsonl` — 30 test cases across 5 task types with shot pools
- `results/` — gitignored output directory

## Notes

- Ollama must be running (`ollama serve`) before benchmarking
- MLX backend is used automatically for any model with a non-empty mlx_repo in config.py (all 6 benchmark models qualify)
- Results directory is gitignored; archive results manually if needed
- Temperature is fixed at 0.0 for all runs for reproducibility (except thinking-mode sweeps)

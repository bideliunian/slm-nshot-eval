# slm-nshot-eval

Empirical benchmark measuring **N-shot degradation** across frontier small language models (≤10B parameters) on Apple Silicon.

The central finding: adding few-shot examples *hurts* performance on some task types (code fix) while *helping* on others (classification). This behavior is model-family-specific and not visible in standard benchmarks.

## Research Questions

1. Which task types cause N-shot performance to collapse vs. improve across SLM scales?
2. Is the degradation pattern consistent across model families (Qwen 3.5, Phi-4-mini, Gemma 3, Llama 3.2) or architecture-specific?
3. Does the effect scale predictably with model size within a family?

## Models

| Model | Params | Family | Thinking Mode |
|---|---|---|---|
| `qwen3.5:4b` | 4B | Qwen 3.5 | Yes |
| `phi4-mini` | 3.8B | Phi | No |
| `gemma3:4b` | 4B | Gemma | No |
| `qwen3.5:0.8b` | 0.8B | Qwen 3.5 | Yes |
| `qwen3.5:2b` | 2B | Qwen 3.5 | Yes |
| `llama3.2:3b` | 3B | Llama | No |

All models run at 4-bit quantization via MLX on Apple Silicon.

## Task Types

| Task | Cases | Eval | Hypothesis |
|---|---|---|---|
| `code_fix` | 8 | `contains` key phrase | Susceptible — shots prime "this code is fixable" prior |
| `classification` | 6 | `exact` label match | Resistant — shots directly demonstrate decision boundary |
| `math` | 6 | `exact` numeric answer | Moderately susceptible — shots prime operation sequences |
| `summarization` | 5 | ROUGE-1 F1 ≥ 0.3 | Scale-dependent |
| `instruction_following` | 5 | Format compliance | Susceptible — shot format overrides query format |

Shot counts swept: **k = 0, 1, 2, 4, 8**. Shot selection: **TF-IDF** (similarity-based).

All 30 test cases and 366 shot-pool examples are hand-written — no LLM-generated content.

## Key Results

### 4B Tier — Code Fix (N-shot degradation confirmed)

| Model | k=0 | k=1 | k=2 | k=4 | k=8 |
|---|---|---|---|---|---|
| qwen3.5:4b | **100%** | 88% | 75% | 88% | 75% |
| phi4-mini | 38% | 75% | 75% | 88% | **88%** |
| gemma3:4b | 50% | 75% | 88% | 62% | **88%** |

`qwen3.5:4b` (thinking mode) starts at ceiling and degrades. `phi4-mini` and `gemma3:4b` (no thinking) improve monotonically — structural contamination only affects the thinking model.

### Classification (shots help universally)

| Model | k=0 | k=1 | k=2 | k=4 | k=8 |
|---|---|---|---|---|---|
| qwen3.5:4b | 17% | 83% | 100% | 100% | 100% |
| phi4-mini | 83% | 100% | 100% | 100% | 100% |
| qwen3.5:0.8b | 0% | 67% | 83% | 100% | 100% |

All models converge to ~100% by k=4. Qwen 3.5 needs more shots than non-thinking models.

### Instruction Following (first-shot contamination)

`gemma3:4b` and `llama3.2:3b` score 60–80% at k=0 but collapse to 40% at k=1+. Shot examples override the query's format instructions.

### Summarization

`gemma3:4b` consistently achieves ~50% ROUGE-1 F1 (above the 0.3 threshold) across all k. All Qwen models remain below 30% regardless of shot count.

## Setup

Requires macOS with Apple Silicon and [uv](https://github.com/astral-sh/uv).

```bash
git clone <repo>
cd slm-nshot-eval
uv sync

# Download MLX weights (~15GB total)
bash scripts/pull_models.sh --mlx-only
```

## Usage

```bash
# Quick validation — single model, 2 shot levels
uv run python -m src.runner --suite data/n_shot.jsonl --models qwen3.5:0.8b --shots 0 1

# Primary 4B tier comparison
uv run python -m src.runner --suite data/n_shot.jsonl \
  --models qwen3.5:4b phi4-mini gemma3:4b \
  --shots 0 1 2 4 8

# Full benchmark (all 6 models, ~3 hours on M2)
uv run python -m src.runner --all --backend auto

# Visualize results
uv run python -m src.visualize results/<timestamp>_results.json
```

### CLI options

```
--models      Model IDs (keys in config.MODELS)
--shots       Shot counts to sweep (default: 0 1 2 4 8)
--shot-selection  tfidf | random (default: tfidf)
--backend     auto | mlx | ollama (default: auto)
--max-tokens  Max tokens per generation (default: 4096)
--dry-run     Print plan without running inference
--output      Custom output path for results JSON
```

## Dataset Schema

```jsonc
{
  "id": "code_fix_001",
  "task_type": "code_fix",
  "query": "Fix the bug in this Python function:\n\ndef get_last(arr):\n    return arr[len(arr)]\n",
  "expected": "arr[len(arr) - 1]",
  "eval": {"type": "contains", "key": "len(arr) - 1"},
  "shot_pool": [
    {
      "input": "Fix the bug:\ndef first(arr):\n    return arr[-1]",
      "output": "Bug: arr[-1] returns the last element, not the first.\n\nFixed:\ndef first(arr):\n    return arr[0]"
    }
  ],
  "tags": ["off-by-one", "index"]
}
```

Eval types:
- `contains` — case-insensitive substring match
- `exact` — first-line match after lowercasing (for classification labels)
- `rouge1` — ROUGE-1 F1 unigram overlap with reference; `threshold` field sets pass cutoff
- `format` — checks `bullets` / `json` / `word_limit` compliance

## Project Structure

```
slm-nshot-eval/
├── data/
│   └── n_shot.jsonl          # 30 hand-written test cases with shot pools
├── src/
│   ├── config.py             # Model registry: Ollama tags + MLX repos
│   ├── runner.py             # CLI benchmark runner
│   ├── evaluator.py          # Accuracy checks (contains, exact, rouge1, format)
│   ├── shot_selector.py      # TF-IDF and random shot selection
│   ├── response_parser.py    # <think> tag parsing and thinking-leak detection
│   ├── visualize.py          # Degradation curve charts (3 figures)
│   └── backends/
│       ├── base.py           # Backend protocol + Response dataclass
│       ├── mlx_backend.py    # mlx-lm on Apple Silicon
│       └── ollama_backend.py # Ollama via OpenAI-compatible API
├── scripts/
│   └── pull_models.sh        # Pre-cache all MLX model weights
├── results/                  # gitignored — save manually if archiving
└── pyproject.toml
```

## Hardware

Tested on M2 MacBook Pro (24GB). Full benchmark runtime: ~3 hours at `--max-tokens 1024`.

Memory usage per model: 0.5–2.5GB at 4-bit quantization. Models run sequentially (one loaded at a time).

## Backends

**MLX** (default on Apple Silicon): uses `mlx-lm` for ~2x faster inference than Ollama. All 6 models have `mlx-community` 4-bit weights.

**Ollama** (fallback): pass `--backend ollama`. Requires `ollama serve` to be running.

The `auto` backend selects MLX when `mlx_repo` is set for a model in `config.py`, else falls back to Ollama.

## Extending

Add a model to `config.py`:

```python
"my-model:7b": ModelConfig(
    ollama_tag="my-model:7b",
    mlx_repo="mlx-community/My-Model-7B-4bit",  # or "" to force Ollama
    mlx_bf16_repo="",
    params_b=7.0,
    has_thinking=False,
    tier="7b",
    family="my-family",
),
```

Then run with `--models my-model:7b`.

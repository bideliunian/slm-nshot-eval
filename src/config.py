"""
Model registry and benchmark configuration.

MODELS maps model identifiers (used on the CLI) to their backend configs.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    ollama_tag: str         # Tag for `ollama run` / Ollama API
    mlx_repo: str           # HuggingFace repo for mlx-lm (empty = not available)
    mlx_bf16_repo: str      # BF16 variant for quantization delta (empty = skip)
    params_b: float         # Approximate parameter count in billions
    has_thinking: bool      # True if model generates <think>...</think> tags
    tier: str               # "1b" | "3b" | "4b" | "9b" (comparison group)
    family: str             # "qwen3.5" | "phi" | "gemma" | "llama" | "smollm"


# ---------------------------------------------------------------------------
# Model Registry
# ---------------------------------------------------------------------------

MODELS: dict[str, ModelConfig] = {
    # ~1B tier
    "qwen3.5:0.8b": ModelConfig(
        ollama_tag="qwen3.5:0.8b",
        mlx_repo="mlx-community/Qwen3.5-0.8B-4bit",
        mlx_bf16_repo="mlx-community/Qwen3.5-0.8B-bf16",
        params_b=0.8,
        has_thinking=True,
        tier="1b",
        family="qwen3.5",
    ),

    # ~3B tier
    "qwen3.5:2b": ModelConfig(
        ollama_tag="qwen3.5:2b",
        mlx_repo="mlx-community/Qwen3.5-2B-4bit",
        mlx_bf16_repo="mlx-community/Qwen3.5-2B-bf16",
        params_b=2.0,
        has_thinking=True,
        tier="3b",
        family="qwen3.5",
    ),
    "llama3.2:3b": ModelConfig(
        ollama_tag="llama3.2:3b",
        mlx_repo="mlx-community/Llama-3.2-3B-Instruct-4bit",
        mlx_bf16_repo="",
        params_b=3.0,
        has_thinking=False,
        tier="3b",
        family="llama",
    ),

    # ~4B tier (PRIMARY)
    "qwen3.5:4b": ModelConfig(
        ollama_tag="qwen3.5:4b",
        mlx_repo="mlx-community/Qwen3.5-4B-4bit",
        mlx_bf16_repo="mlx-community/Qwen3.5-4B-bf16",
        params_b=4.0,
        has_thinking=True,
        tier="4b",
        family="qwen3.5",
    ),
    "phi4-mini": ModelConfig(
        ollama_tag="phi4-mini",
        mlx_repo="mlx-community/Phi-4-mini-instruct-4bit",
        mlx_bf16_repo="",
        params_b=3.8,
        has_thinking=False,
        tier="4b",
        family="phi",
    ),
    "gemma3:4b": ModelConfig(
        ollama_tag="gemma3:4b",
        mlx_repo="mlx-community/gemma-3-4b-it-4bit",
        mlx_bf16_repo="mlx-community/gemma-3-4b-it-bf16",
        params_b=4.0,
        has_thinking=False,
        tier="4b",
        family="gemma",
    ),

    # ~9B tier
    "qwen3.5:9b": ModelConfig(
        ollama_tag="qwen3.5:9b",
        mlx_repo="mlx-community/Qwen3.5-9B-4bit",
        mlx_bf16_repo="",  # BF16 9B is ~18GB — too tight for 24GB; skip from automated runs
        params_b=9.0,
        has_thinking=True,
        tier="9b",
        family="qwen3.5",
    ),
}

# Shot sweep levels (k number of examples)
DEFAULT_SHOT_COUNTS = [0, 1, 2, 4, 8]

# Default shot selection strategies to run
DEFAULT_STRATEGIES = ["tfidf"]

# All-run order: 4B tier first (primary), then flanking tiers
ALL_MODELS_ORDER = [
    "qwen3.5:4b", "phi4-mini", "gemma3:4b",   # primary
    "qwen3.5:0.8b",                             # 1B
    "qwen3.5:2b", "llama3.2:3b",               # 3B
]

OLLAMA_BASE_URL = "http://localhost:11434/v1"
RESULTS_DIR = "results"
DATA_DIR = "data"

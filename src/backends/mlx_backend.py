"""
MLX backend for Apple Silicon inference.

Uses mlx-lm for ~2x faster inference vs Ollama on M-series chips.
Used automatically for any model with a non-empty mlx_repo in config.py.
"""

from __future__ import annotations

import logging
import time

import psutil

from .base import Response
from ..response_parser import parse_response

logger = logging.getLogger(__name__)

# Cache loaded models to avoid repeated disk reads
_model_cache: dict[str, tuple] = {}


def _load_model(mlx_repo: str):
    """Load and cache model + tokenizer from mlx_repo."""
    if mlx_repo not in _model_cache:
        try:
            from pathlib import Path
            from huggingface_hub import snapshot_download
            from mlx_lm.utils import load_model, load_tokenizer
        except ImportError as e:
            raise RuntimeError("mlx-lm or huggingface_hub not installed.") from e

        logger.info("Loading MLX model from %s ...", mlx_repo)
        local_path = Path(snapshot_download(mlx_repo))
        # strict=False: skip extra vision-tower weights that text-gen doesn't need
        model, _config = load_model(local_path, lazy=False, strict=False)
        tokenizer = load_tokenizer(local_path)
        _model_cache[mlx_repo] = (model, tokenizer)
        logger.info("Loaded %s", mlx_repo)

    return _model_cache[mlx_repo]


class MLXBackend:
    """Inference backend using mlx-lm on Apple Silicon."""

    def generate(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 4096,
        temperature: float = 0.0,
        mlx_repo: str = "",
    ) -> Response:
        if not mlx_repo:
            raise ValueError("MLXBackend.generate() requires mlx_repo parameter")

        try:
            from mlx_lm import generate as mlx_generate
        except ImportError as e:
            raise RuntimeError("mlx-lm not installed. Run: uv add mlx-lm") from e

        mlx_model, tokenizer = _load_model(mlx_repo)

        proc = psutil.Process()
        mem_before = proc.memory_info().rss / 1024 / 1024  # MB

        from mlx_lm.sample_utils import make_sampler
        sampler = make_sampler(temp=temperature)

        start = time.perf_counter()
        try:
            raw = mlx_generate(
                mlx_model,
                tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                sampler=sampler,
                verbose=False,
            )
        except Exception as exc:
            latency = time.perf_counter() - start
            logger.error("MLX generation failed: %s", exc)
            return Response(
                answer="",
                thinking="",
                raw="",
                latency_s=latency,
                tokens_generated=0,
                tokens_per_sec=0.0,
                model=model,
                backend="mlx",
                temperature=temperature,
                thinking_leaked=False,
                correction_count=0,
                error=str(exc),
            )

        latency = time.perf_counter() - start
        mem_after = proc.memory_info().rss / 1024 / 1024
        _ = mem_after - mem_before  # memory delta available if needed

        tokens_gen = len(raw.split())  # approximate; mlx-lm doesn't always return token count
        tps = tokens_gen / latency if latency > 0 else 0.0

        answer, thinking, thinking_metrics = parse_response(raw)

        return Response(
            answer=answer,
            thinking=thinking,
            raw=raw,
            latency_s=latency,
            tokens_generated=tokens_gen,
            tokens_per_sec=tps,
            model=model,
            backend="mlx",
            temperature=temperature,
            thinking_leaked=thinking_metrics["thinking_leaked"],
            correction_count=thinking_metrics["correction_count"],
        )

    def available_models(self) -> list[str]:
        return []  # MLX models are specified via config, not enumerated

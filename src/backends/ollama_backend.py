"""
Ollama backend via OpenAI-compatible API.

Assumes Ollama is running at localhost:11434. All models are accessed through
the same endpoint; model routing is done by the ollama_tag in config.py.
"""

from __future__ import annotations

import logging
import time

import openai

from .base import Response
from ..response_parser import parse_response

OLLAMA_BASE_URL = "http://localhost:11434/v1"
DEFAULT_TIMEOUT = 300.0
DEFAULT_MAX_RETRIES = 3

logger = logging.getLogger(__name__)


class OllamaBackend:
    """Inference backend wrapping Ollama's OpenAI-compatible API."""

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ) -> None:
        self._client = openai.OpenAI(
            api_key="ollama",
            base_url=base_url,
            timeout=timeout,
        )
        self._max_retries = max_retries

    def generate(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> Response:
        start = time.perf_counter()

        for attempt in range(self._max_retries):
            try:
                completion = self._client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                latency = time.perf_counter() - start
                raw = completion.choices[0].message.content or ""
                usage = completion.usage

                tokens_gen = usage.completion_tokens if usage else len(raw.split())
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
                    backend="ollama",
                    temperature=temperature,
                    thinking_leaked=thinking_metrics["thinking_leaked"],
                    correction_count=thinking_metrics["correction_count"],
                )

            except Exception as exc:
                logger.error("Ollama attempt %d/%d failed: %s", attempt + 1, self._max_retries, exc)
                if attempt < self._max_retries - 1:
                    time.sleep(min(2 ** attempt, 10))
                else:
                    return Response(
                        answer="",
                        thinking="",
                        raw="",
                        latency_s=time.perf_counter() - start,
                        tokens_generated=0,
                        tokens_per_sec=0.0,
                        model=model,
                        backend="ollama",
                        temperature=temperature,
                        thinking_leaked=False,
                        correction_count=0,
                        error=str(exc),
                    )

        # unreachable
        raise RuntimeError("generate() exhausted retries without returning")

    def available_models(self) -> list[str]:
        """Return list of models currently loaded in Ollama."""
        try:
            models = self._client.models.list()
            return [m.id for m in models.data]
        except Exception:
            return []

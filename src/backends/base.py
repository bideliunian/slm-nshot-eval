"""
Backend protocol and shared Response dataclass.

All backends must implement the Backend protocol:
    generate(prompt, model, max_tokens, temperature) -> Response
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass
class Response:
    """Unified response from any backend."""

    answer: str              # Final answer text (thinking content stripped)
    thinking: str            # Content inside <think>...</think> tags, if any
    raw: str                 # Full unprocessed model output
    latency_s: float         # Wall-clock seconds from request to last token
    tokens_generated: int    # Output token count
    tokens_per_sec: float    # Tokens per second (from backend if available, else computed)
    model: str               # Model identifier (e.g. "qwen3.5:0.8b")
    backend: str             # "ollama" | "mlx"
    temperature: float       # Temperature used for this call
    thinking_leaked: bool    # True if raw chain-of-thought appeared outside <think> tags
    correction_count: int    # Count of "wait"/"actually"/"let me reconsider" in thinking
    error: str = field(default="")  # Non-empty if generation failed


@runtime_checkable
class Backend(Protocol):
    """Protocol all inference backends must satisfy."""

    def generate(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> Response:
        """Generate a completion for prompt using model."""
        ...

    def available_models(self) -> list[str]:
        """Return list of model identifiers this backend can serve."""
        ...

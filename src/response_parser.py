"""
Response parser for model outputs.

Handles <think>...</think> tag splitting, thinking-leak detection,
and self-correction counting.
"""

from __future__ import annotations

import re

THINK_PATTERN = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)

CORRECTION_MARKERS = [
    "wait,",
    "wait —",
    "actually,",
    "actually —",
    "let me reconsider",
    "on second thought",
    "hold on,",
    "hmm,",
    "no, wait",
    "i was wrong",
]

# Phrases that indicate the model is outputting raw chain-of-thought
# instead of using <think> tags (the "thinking leaked" artifact)
LEAKED_THINKING_PREFIXES = [
    "thinking process:",
    "let me think",
    "step 1:",
    "first, let me",
    "okay, so",
    "alright, let's",
    "let me analyze",
    "let me work through",
]


def parse_response(raw: str) -> tuple[str, str, dict]:
    """
    Split raw model output into answer and thinking components.

    Returns:
        (answer, thinking, metrics) where:
        - answer: text outside <think> tags (the "real" output)
        - thinking: concatenated content from all <think> blocks
        - metrics: dict with thinking_leaked, correction_count, thinking_tokens, thinking_ratio
    """
    think_matches = THINK_PATTERN.findall(raw)
    thinking = "\n".join(think_matches).strip()
    answer = THINK_PATTERN.sub("", raw).strip()

    # Detect leaked thinking: model outputs raw chain-of-thought without <think> tags
    # This happens on 9B when token budget is too small or temperature too low
    raw_lower = raw.lower().strip()
    leaked = not think_matches and any(
        raw_lower.startswith(prefix) for prefix in LEAKED_THINKING_PREFIXES
    )

    # Count self-correction signals within thinking content
    thinking_lower = thinking.lower()
    correction_count = sum(
        thinking_lower.count(marker) for marker in CORRECTION_MARKERS
    )

    thinking_words = len(thinking.split()) if thinking else 0
    total_words = len(raw.split()) if raw else 1

    return answer, thinking, {
        "thinking_leaked": leaked,
        "correction_count": correction_count,
        "thinking_tokens": thinking_words,
        "thinking_ratio": thinking_words / total_words,
    }

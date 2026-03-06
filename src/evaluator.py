"""
Accuracy evaluation functions for different task types.

Eval types:
    contains   — case-insensitive substring match (answer contains eval_key)
    exact      — exact string match after lowercasing and stripping
    rouge1     — unigram word overlap F1 (for summarization)
    format     — checks output format compliance (bullets, JSON, word count)
"""

from __future__ import annotations

import json
import re


def evaluate(answer: str, case: dict) -> dict:
    """
    Evaluate an answer against a test case.

    Args:
        answer: The model's cleaned answer (thinking stripped)
        case: Test case dict with "eval" field containing type + params

    Returns:
        dict with "correct" (bool) and "score" (float 0–1) and "detail" (str)
    """
    eval_cfg = case.get("eval", {})
    eval_type = eval_cfg.get("type", "contains")

    if eval_type == "contains":
        return _eval_contains(answer, eval_cfg)
    if eval_type == "exact":
        return _eval_exact(answer, eval_cfg)
    if eval_type == "rouge1":
        return _eval_rouge1(answer, eval_cfg)
    if eval_type == "format":
        return _eval_format(answer, eval_cfg)

    raise ValueError(f"Unknown eval type: {eval_type!r}")


# ---------------------------------------------------------------------------
# Individual evaluators
# ---------------------------------------------------------------------------

def _eval_contains(answer: str, cfg: dict) -> dict:
    """Pass if answer contains the key substring (case-insensitive)."""
    key = cfg.get("key", "")
    correct = key.lower() in answer.lower()
    return {"correct": correct, "score": float(correct), "detail": f"key={key!r}"}


def _eval_exact(answer: str, cfg: dict) -> dict:
    """Pass if answer's first non-empty line matches the expected string (case-insensitive)."""
    expected = cfg.get("key", "")
    # Take only the first non-empty line: models often append fake follow-on examples
    first_line = next((l.strip() for l in answer.splitlines() if l.strip()), "")
    correct = first_line.lower() == expected.strip().lower()
    return {"correct": correct, "score": float(correct), "detail": f"expected={expected!r} got={first_line!r}"}


def _eval_rouge1(answer: str, cfg: dict) -> dict:
    """Unigram word overlap F1 between answer and reference."""
    reference = cfg.get("reference", "")
    threshold = cfg.get("threshold", 0.3)

    ref_tokens = set(_tokenize(reference))
    ans_tokens = set(_tokenize(answer))

    if not ref_tokens or not ans_tokens:
        return {"correct": False, "score": 0.0, "detail": "empty tokens"}

    overlap = ref_tokens & ans_tokens
    precision = len(overlap) / len(ans_tokens)
    recall = len(overlap) / len(ref_tokens)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    correct = f1 >= threshold
    return {"correct": correct, "score": round(f1, 4), "detail": f"rouge1_f1={f1:.4f}"}


def _eval_format(answer: str, cfg: dict) -> dict:
    """Check format compliance: bullets, JSON, or word count."""
    fmt = cfg.get("format", "")

    if fmt == "bullets":
        # At least 2 lines starting with - or •
        lines = [l.strip() for l in answer.strip().splitlines() if l.strip()]
        bullet_lines = [l for l in lines if re.match(r"^[-•*]", l)]
        correct = len(bullet_lines) >= 2
        return {
            "correct": correct,
            "score": float(correct),
            "detail": f"bullet_lines={len(bullet_lines)}",
        }

    if fmt == "json":
        try:
            # Extract first JSON object/array if present
            match = re.search(r"\{.*\}|\[.*\]", answer, re.DOTALL)
            if match:
                json.loads(match.group())
                correct = True
            else:
                correct = False
        except json.JSONDecodeError:
            correct = False
        return {"correct": correct, "score": float(correct), "detail": "json_valid"}

    if fmt == "word_limit":
        limit = cfg.get("limit", 20)
        word_count = len(answer.split())
        correct = word_count <= limit
        return {
            "correct": correct,
            "score": float(correct),
            "detail": f"word_count={word_count}, limit={limit}",
        }

    raise ValueError(f"Unknown format type: {fmt!r}")


def _tokenize(text: str) -> list[str]:
    """Lowercase word tokenization for ROUGE-1."""
    return re.findall(r"\b[a-z0-9]+\b", text.lower())

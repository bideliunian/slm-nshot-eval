"""
N-Shot Degradation Benchmark Runner
=====================================

Sweeps few-shot counts × models × selection strategies and writes results JSON.

Usage:
    uv run python -m src.runner --suite data/n_shot.jsonl --models qwen3.5:0.8b --shots 0 1
    uv run python -m src.runner --suite data/n_shot.jsonl \\
        --models qwen3.5:4b phi4-mini gemma3:4b --shots 0 1 2 4 8 \\
        --shot-selection tfidf random
    uv run python -m src.runner --all
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from .config import (
    MODELS,
    ALL_MODELS_ORDER,
    DEFAULT_SHOT_COUNTS,
    DEFAULT_STRATEGIES,
    RESULTS_DIR,
    DATA_DIR,
)
from .backends.ollama_backend import OllamaBackend
from .backends.mlx_backend import MLXBackend
from .evaluator import evaluate
from .shot_selector import select_shots

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

CASE_TIMEOUT_S = 120  # seconds per case before skipping


def _build_prompt(query: str, shots: list[dict]) -> str:
    """Construct a few-shot prompt from shots + query."""
    parts = []
    for shot in shots:
        parts.append(f"Input: {shot['input']}\nOutput: {shot['output']}")
    parts.append(f"Input: {query}\nOutput:")
    return "\n\n".join(parts)


def _load_suite(path: str) -> list[dict]:
    """Load test cases from a JSONL file."""
    cases = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                cases.append(json.loads(line))
    logger.info("Loaded %d cases from %s", len(cases), path)
    return cases


def _resolve_backend(model_id: str, backend_name: str) -> tuple:
    """
    Return (backend_instance, effective_backend_name, mlx_repo_or_none).

    "auto" selects MLX if mlx_repo is set for the model, otherwise Ollama.
    """
    cfg = MODELS.get(model_id)
    if backend_name == "auto":
        use_mlx = bool(cfg and cfg.mlx_repo)
    else:
        use_mlx = backend_name == "mlx"

    if use_mlx and cfg and cfg.mlx_repo:
        return MLXBackend(), "mlx", cfg.mlx_repo

    return OllamaBackend(), "ollama", None


def run_suite(
    suite_path: str,
    model_ids: list[str],
    shot_counts: list[int],
    strategies: list[str],
    backend_name: str = "auto",
    temperature: float = 0.0,
    max_tokens: int = 4096,
) -> dict:
    """
    Run the full benchmark sweep and return a results dict.

    Results structure:
    {
      "meta": {...},
      "results": [
        {
          "case_id": str,
          "task_type": str,
          "model": str,
          "strategy": str,
          "k": int,
          "correct": bool,
          "score": float,
          "answer": str,
          "latency_s": float,
          "tokens_per_sec": float,
          "thinking_leaked": bool,
          "correction_count": int,
          "error": str,
        },
        ...
      ]
    }
    """
    cases = _load_suite(suite_path)
    all_results = []

    total = len(model_ids) * len(strategies) * len(shot_counts) * len(cases)
    done = 0

    for model_id in model_ids:
        if model_id not in MODELS:
            logger.warning("Unknown model %r — skipping. Add it to config.py.", model_id)
            continue

        cfg = MODELS[model_id]
        backend, effective_backend, mlx_repo = _resolve_backend(model_id, backend_name)

        logger.info(
            "=== Model: %s  [backend: %s] ===",
            model_id,
            f"mlx ({mlx_repo})" if mlx_repo else "ollama",
        )

        for strategy in strategies:
            for k in shot_counts:
                logger.info("  strategy=%s  k=%d", strategy, k)

                for case in cases:
                    done += 1
                    case_id = case["id"]
                    task_type = case.get("task_type", "unknown")
                    query = case["query"]
                    pool = case.get("shot_pool", [])

                    shots = select_shots(query, pool, k, strategy=strategy)
                    prompt = _build_prompt(query, shots)

                    extra_kwargs = {}
                    if mlx_repo:
                        extra_kwargs["mlx_repo"] = mlx_repo

                    start = time.perf_counter()
                    try:
                        response = backend.generate(
                            prompt=prompt,
                            model=cfg.ollama_tag,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            **extra_kwargs,
                        )
                    except Exception as exc:
                        logger.error("    [%s] FAILED: %s", case_id, exc)
                        all_results.append({
                            "case_id": case_id,
                            "task_type": task_type,
                            "model": model_id,
                            "strategy": strategy,
                            "k": k,
                            "correct": False,
                            "score": 0.0,
                            "answer": "",
                            "latency_s": time.perf_counter() - start,
                            "tokens_per_sec": 0.0,
                            "thinking_leaked": False,
                            "correction_count": 0,
                            "error": str(exc),
                        })
                        continue

                    if response.error:
                        logger.warning("    [%s] error: %s", case_id, response.error)

                    eval_result = evaluate(response.answer, case)

                    all_results.append({
                        "case_id": case_id,
                        "task_type": task_type,
                        "tags": case.get("tags", []),
                        "model": model_id,
                        "backend": effective_backend,
                        "strategy": strategy,
                        "k": k,
                        "correct": eval_result["correct"],
                        "score": eval_result["score"],
                        "eval_detail": eval_result["detail"],
                        "answer": response.answer[:500],  # truncate long answers
                        "latency_s": round(response.latency_s, 3),
                        "tokens_per_sec": round(response.tokens_per_sec, 1),
                        "thinking_leaked": response.thinking_leaked,
                        "correction_count": response.correction_count,
                        "error": response.error,
                    })

                    status = "OK" if eval_result["correct"] else "FAIL"
                    logger.info(
                        "    [%d/%d] %s | %s | score=%.3f | %.1fs",
                        done, total, case_id, status, eval_result["score"], response.latency_s,
                    )

    return {
        "meta": {
            "suite": suite_path,
            "models": model_ids,
            "shot_counts": shot_counts,
            "strategies": strategies,
            "backend": backend_name,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "timestamp": datetime.now().isoformat(),
            "total_cases": len(all_results),
        },
        "results": all_results,
    }


def print_summary(data: dict) -> None:
    """Print a brief accuracy summary table to stdout."""
    from collections import defaultdict

    results = data["results"]

    # Group by (model, task_type, strategy, k) → mean score
    buckets: dict = defaultdict(list)
    for r in results:
        key = (r["model"], r["task_type"], r["strategy"], r["k"])
        buckets[key].append(r["score"])

    print("\n=== Accuracy Summary ===")
    print(f"{'Model':<20} {'Task':<22} {'Strategy':<8} {'k':>3}  {'Acc':>6}")
    print("-" * 68)

    for key in sorted(buckets):
        model, task, strat, k = key
        scores = buckets[key]
        acc = sum(scores) / len(scores)
        print(f"{model:<20} {task:<22} {strat:<8} {k:>3}  {acc:>6.1%}")

    print()


def _save_results(data: dict, output_path: str | None = None) -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    if output_path is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(RESULTS_DIR, f"{ts}_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return output_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="N-Shot Degradation Benchmark Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--suite",
        default=os.path.join(DATA_DIR, "n_shot.jsonl"),
        help="Path to JSONL test suite (default: data/n_shot.jsonl)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Model IDs to benchmark (must be keys in config.MODELS)",
    )
    parser.add_argument(
        "--shots",
        nargs="+",
        type=int,
        default=DEFAULT_SHOT_COUNTS,
        help="Shot counts to sweep (default: 0 1 2 4 8)",
    )
    parser.add_argument(
        "--shot-selection",
        nargs="+",
        default=DEFAULT_STRATEGIES,
        dest="strategies",
        choices=["tfidf", "random"],
        help="Shot selection strategies (default: tfidf)",
    )
    parser.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "ollama", "mlx"],
        help="Inference backend: auto=MLX where available else Ollama (default: auto)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Generation temperature (default: 0.0)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        dest="max_tokens",
        help="Max tokens per generation (default: 4096)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run full benchmark: all models in recommended order",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON path (default: results/<timestamp>_results.json)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        dest="dry_run",
        help="Print plan without running inference",
    )

    args = parser.parse_args()

    model_ids = ALL_MODELS_ORDER if args.all else (args.models or list(MODELS.keys())[:1])

    if args.dry_run:
        print("Dry run — would benchmark:")
        print(f"  Suite:     {args.suite}")
        print(f"  Models:    {model_ids}")
        print(f"  Shots:     {args.shots}")
        print(f"  Strategies:{args.strategies}")
        print(f"  Backend:   {args.backend}")
        sys.exit(0)

    data = run_suite(
        suite_path=args.suite,
        model_ids=model_ids,
        shot_counts=args.shots,
        strategies=args.strategies,
        backend_name=args.backend,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    out_path = _save_results(data, args.output)
    logger.info("Results saved to %s", out_path)

    print_summary(data)


if __name__ == "__main__":
    main()

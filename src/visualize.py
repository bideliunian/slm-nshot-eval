"""
N-Shot Degradation Benchmark Visualizer

Generates three figures from a results JSON file:
  1. Degradation curves — all 6 models × 5 task types (5-panel grid)
  2. 4B tier comparison — qwen3.5:4b vs phi4-mini vs gemma3:4b (5-panel grid)
  3. Qwen 3.5 family scaling — 0.8B → 2B → 4B (5-panel grid)

Usage:
    uv run python -m src.visualize results/<timestamp>_results.json
    uv run python -m src.visualize results/<timestamp>_results.json --output results/plots/
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TASKS = ["code_fix", "classification", "math", "summarization", "instruction_following"]
TASK_LABELS = {
    "code_fix": "Code Fix",
    "classification": "Classification",
    "math": "Math Word Problems",
    "summarization": "Summarization (ROUGE-1)",
    "instruction_following": "Instruction Following",
}
KS = [0, 1, 2, 4, 8]

ALL_MODELS = ["qwen3.5:4b", "phi4-mini", "gemma3:4b", "qwen3.5:0.8b", "qwen3.5:2b", "llama3.2:3b"]
MODELS_4B = ["qwen3.5:4b", "phi4-mini", "gemma3:4b"]

MODEL_COLORS = {
    "qwen3.5:4b":   "#E63946",
    "phi4-mini":    "#457B9D",
    "gemma3:4b":    "#2A9D8F",
    "qwen3.5:0.8b": "#F4A261",
    "qwen3.5:2b":   "#E9C46A",
    "llama3.2:3b":  "#8338EC",
}
MODEL_MARKERS = {
    "qwen3.5:4b":   "o",
    "phi4-mini":    "s",
    "gemma3:4b":    "^",
    "qwen3.5:0.8b": "D",
    "qwen3.5:2b":   "v",
    "llama3.2:3b":  "P",
}
MODEL_STYLES = {
    "qwen3.5:4b":   "-",
    "phi4-mini":    "--",
    "gemma3:4b":    "-.",
    "qwen3.5:0.8b": ":",
    "qwen3.5:2b":   (0, (5, 1)),   # densely dashed
    "llama3.2:3b":  (0, (3, 1, 1, 1)),  # dash-dot-dot
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_buckets(results_path: str) -> dict:
    """Return {(model, task_type, k): mean_score} from a results JSON."""
    with open(results_path, encoding="utf-8") as f:
        data = json.load(f)

    raw: dict = defaultdict(list)
    for r in data["results"]:
        raw[(r["model"], r["task_type"], r["k"])].append(r["score"])

    return {key: sum(vals) / len(vals) for key, vals in raw.items()}


# ---------------------------------------------------------------------------
# Figure 1: all models, one panel per task
# ---------------------------------------------------------------------------

def plot_all_models(buckets: dict, output_dir: str) -> str:
    """5-panel grid: one per task type, all 6 models overlaid."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for idx, task in enumerate(TASKS):
        ax = axes[idx]
        for model in ALL_MODELS:
            ys = [buckets.get((model, task, k), float("nan")) for k in KS]
            ax.plot(
                KS, ys,
                color=MODEL_COLORS[model],
                linestyle=MODEL_STYLES[model],
                marker=MODEL_MARKERS[model],
                markersize=6,
                linewidth=1.8,
                label=model,
            )
        ax.set_title(TASK_LABELS[task], fontsize=12, fontweight="bold")
        ax.set_xlabel("k (few-shot count)", fontsize=10)
        ax.set_ylabel("Accuracy", fontsize=10)
        ax.set_xticks(KS)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0))
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)

    # Hide the 6th panel; use it for the legend
    axes[5].axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[5].legend(handles, labels, loc="center", fontsize=11, title="Model", title_fontsize=12)

    fig.suptitle("N-Shot Degradation: All Models × Task Types", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()

    out_path = os.path.join(output_dir, "fig1_all_models.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 2: 4B tier comparison
# ---------------------------------------------------------------------------

def plot_4b_tier(buckets: dict, output_dir: str) -> str:
    """5-panel grid: one per task, only the three 4B models."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for idx, task in enumerate(TASKS):
        ax = axes[idx]
        for model in MODELS_4B:
            ys = [buckets.get((model, task, k), float("nan")) for k in KS]
            ax.plot(
                KS, ys,
                color=MODEL_COLORS[model],
                linestyle=MODEL_STYLES[model],
                marker=MODEL_MARKERS[model],
                markersize=8,
                linewidth=2.5,
                label=model,
            )
        ax.set_title(TASK_LABELS[task], fontsize=12, fontweight="bold")
        ax.set_xlabel("k (few-shot count)", fontsize=10)
        ax.set_ylabel("Accuracy", fontsize=10)
        ax.set_xticks(KS)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0))
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)

    axes[5].axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[5].legend(
        handles, labels, loc="center", fontsize=12,
        title="~4B Models", title_fontsize=13,
    )

    fig.suptitle("N-Shot Degradation: 4B Tier — qwen3.5:4b vs phi4-mini vs gemma3:4b",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()

    out_path = os.path.join(output_dir, "fig2_4b_tier.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 3: Qwen family scaling (0.8B → 2B → 4B)
# ---------------------------------------------------------------------------

def plot_qwen_scaling(buckets: dict, output_dir: str) -> str:
    """5-panel grid showing Qwen 3.5 family scaling across shot counts."""
    qwen_models = ["qwen3.5:0.8b", "qwen3.5:2b", "qwen3.5:4b"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for idx, task in enumerate(TASKS):
        ax = axes[idx]
        for model in qwen_models:
            ys = [buckets.get((model, task, k), float("nan")) for k in KS]
            ax.plot(
                KS, ys,
                color=MODEL_COLORS[model],
                linestyle=MODEL_STYLES[model],
                marker=MODEL_MARKERS[model],
                markersize=8,
                linewidth=2.5,
                label=model,
            )
        ax.set_title(TASK_LABELS[task], fontsize=12, fontweight="bold")
        ax.set_xlabel("k (few-shot count)", fontsize=10)
        ax.set_ylabel("Accuracy", fontsize=10)
        ax.set_xticks(KS)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0))
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)

    axes[5].axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[5].legend(handles, labels, loc="center", fontsize=12,
                   title="Qwen 3.5 Family", title_fontsize=13)

    fig.suptitle("N-Shot Degradation: Qwen 3.5 Family Scaling (0.8B → 2B → 4B)",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()

    out_path = os.path.join(output_dir, "fig3_qwen_scaling.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Visualize N-shot benchmark results")
    parser.add_argument("results", help="Path to results JSON file")
    parser.add_argument(
        "--output", default=None,
        help="Output directory for PNG files (default: same dir as results file)",
    )
    args = parser.parse_args()

    output_dir = args.output or str(Path(args.results).parent)
    os.makedirs(output_dir, exist_ok=True)

    buckets = load_buckets(args.results)

    p1 = plot_all_models(buckets, output_dir)
    p2 = plot_4b_tier(buckets, output_dir)
    p3 = plot_qwen_scaling(buckets, output_dir)

    print(f"Saved:\n  {p1}\n  {p2}\n  {p3}")


if __name__ == "__main__":
    main()

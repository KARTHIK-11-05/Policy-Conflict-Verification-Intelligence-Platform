"""
Plot generator — visualisation for the evaluation framework.

Generates:
  - Confusion matrix heatmaps (baseline & adaptive)
  - F1 / Accuracy bar chart comparison
  - Similarity score distribution with threshold lines
  - ROC-style precision-recall per class
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ai_service.evaluation.metrics import EvalMetrics, CLASSES


def _get_plt():
    """Lazy matplotlib import — avoids heavy import at module load time."""
    import matplotlib
    matplotlib.use("Agg")   # non-interactive backend (server-safe)
    import matplotlib.pyplot as plt
    return plt


def plot_confusion_matrices(
    baseline: EvalMetrics,
    adaptive: EvalMetrics,
    results_dir: Path,
) -> Path:
    plt = _get_plt()
    import matplotlib.pyplot as mpl_plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metrics, title in zip(
        axes,
        [baseline, adaptive],
        ["Baseline (Fixed Thresholds)", "Adaptive Thresholds"],
    ):
        cm = np.array(metrics.confusion)
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.figure.colorbar(im, ax=ax)
        ax.set(
            xticks=np.arange(len(CLASSES)),
            yticks=np.arange(len(CLASSES)),
            xticklabels=CLASSES,
            yticklabels=CLASSES,
            xlabel="Predicted",
            ylabel="True",
            title=f"{title}\nAccuracy={metrics.accuracy:.3f}  F1={metrics.f1_weighted:.3f}",
        )
        thresh = cm.max() / 2
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax.text(
                    j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=12,
                )

    plt.tight_layout()
    out = results_dir / "confusion_matrices.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_metric_comparison(
    baseline: EvalMetrics,
    adaptive: EvalMetrics,
    results_dir: Path,
) -> Path:
    plt = _get_plt()

    metrics_labels = ["Accuracy", "F1 (weighted)", "F1 (macro)", "Precision", "Recall"]
    baseline_vals = [
        baseline.accuracy, baseline.f1_weighted, baseline.f1_macro,
        baseline.precision_weighted, baseline.recall_weighted,
    ]
    adaptive_vals = [
        adaptive.accuracy, adaptive.f1_weighted, adaptive.f1_macro,
        adaptive.precision_weighted, adaptive.recall_weighted,
    ]

    x = np.arange(len(metrics_labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    bars_b = ax.bar(x - width / 2, baseline_vals, width, label=f"Baseline (T_dup={baseline.t_duplicate:.2f})", color="#4C72B0")
    bars_a = ax.bar(x + width / 2, adaptive_vals, width, label=f"Adaptive (T_dup={adaptive.t_duplicate:.2f})", color="#DD8452")

    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Baseline vs Adaptive Classifier — Metric Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_labels)
    ax.legend()
    ax.bar_label(bars_b, fmt="%.3f", padding=3, fontsize=8)
    ax.bar_label(bars_a, fmt="%.3f", padding=3, fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = results_dir / "metric_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_similarity_distribution(
    similarities: list[float],
    baseline_t_dup: float,
    baseline_t_mod: float,
    adaptive_t_dup: float,
    adaptive_t_mod: float,
    results_dir: Path,
) -> Path:
    plt = _get_plt()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(similarities, bins=40, color="#69b3a2", edgecolor="white", alpha=0.85, label="Similarity scores")

    ax.axvline(baseline_t_dup, color="#1f77b4", linestyle="--", linewidth=2, label=f"Baseline T_dup={baseline_t_dup:.2f}")
    ax.axvline(baseline_t_mod, color="#1f77b4", linestyle=":",  linewidth=2, label=f"Baseline T_mod={baseline_t_mod:.2f}")
    ax.axvline(adaptive_t_dup, color="#d62728", linestyle="--", linewidth=2, label=f"Adaptive T_dup={adaptive_t_dup:.2f}")
    ax.axvline(adaptive_t_mod, color="#d62728", linestyle=":",  linewidth=2, label=f"Adaptive T_mod={adaptive_t_mod:.2f}")

    ax.set_xlabel("Cosine Similarity")
    ax.set_ylabel("Frequency")
    ax.set_title("Clause Pair Similarity Distribution with Classification Thresholds")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    out = results_dir / "similarity_distribution.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out

"""
Report generator — produces CSV and Markdown reports from EvalMetrics.

Outputs:
  results/<run_id>/metrics_baseline.csv
  results/<run_id>/metrics_adaptive.csv
  results/<run_id>/comparison_report.md
  results/<run_id>/threshold_log.csv
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from ai_service.evaluation.metrics import EvalMetrics


def _make_results_dir(run_id: str) -> Path:
    path = Path("results") / run_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_metrics_csv(metrics: EvalMetrics, results_dir: Path) -> Path:
    """Write per-class and overall metrics to a CSV file."""
    out = results_dir / f"metrics_{metrics.classifier_mode}.csv"
    rows = [
        {
            "class": "overall",
            "accuracy": metrics.accuracy,
            "precision": metrics.precision_weighted,
            "recall": metrics.recall_weighted,
            "f1": metrics.f1_weighted,
            "f1_macro": metrics.f1_macro,
            "fpr": metrics.false_positive_rate,
            "latency_ms": metrics.latency_ms,
            "n_samples": metrics.n_samples,
            "t_duplicate": metrics.t_duplicate,
            "t_modified": metrics.t_modified,
        }
    ]
    for cls, m in metrics.per_class.items():
        rows.append({
            "class": cls,
            "accuracy": "",
            "precision": m.get("precision", ""),
            "recall": m.get("recall", ""),
            "f1": m.get("f1", ""),
            "f1_macro": "",
            "fpr": "",
            "latency_ms": "",
            "n_samples": m.get("support", ""),
            "t_duplicate": metrics.t_duplicate,
            "t_modified": metrics.t_modified,
        })

    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return out


def save_comparison_markdown(
    baseline: EvalMetrics,
    adaptive: EvalMetrics,
    results_dir: Path,
) -> Path:
    """Generate a Markdown summary comparing baseline vs adaptive."""
    out = results_dir / "comparison_report.md"
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    def _pct(v: float) -> str:
        return f"{v * 100:.2f}%"

    def _delta(a: float, b: float) -> str:
        d = (a - b) * 100
        sign = "+" if d >= 0 else ""
        return f"{sign}{d:.2f}pp"

    lines = [
        "# Conflict Classification Evaluation Report",
        f"*Generated: {ts}*\n",
        "## Configuration",
        "| Setting | Baseline | Adaptive |",
        "|---|---|---|",
        f"| T_Duplicate | `{baseline.t_duplicate}` | `{adaptive.t_duplicate}` |",
        f"| T_Modified  | `{baseline.t_modified}` | `{adaptive.t_modified}` |",
        f"| Samples     | {baseline.n_samples} | {adaptive.n_samples} |",
        "",
        "## Overall Metrics",
        "| Metric | Baseline | Adaptive | Δ (Adaptive - Baseline) |",
        "|---|---|---|---|",
        f"| **Accuracy** | {_pct(baseline.accuracy)} | {_pct(adaptive.accuracy)} | {_delta(adaptive.accuracy, baseline.accuracy)} |",
        f"| **F1 (weighted)** | {_pct(baseline.f1_weighted)} | {_pct(adaptive.f1_weighted)} | {_delta(adaptive.f1_weighted, baseline.f1_weighted)} |",
        f"| **F1 (macro)** | {_pct(baseline.f1_macro)} | {_pct(adaptive.f1_macro)} | {_delta(adaptive.f1_macro, baseline.f1_macro)} |",
        f"| **Precision** | {_pct(baseline.precision_weighted)} | {_pct(adaptive.precision_weighted)} | {_delta(adaptive.precision_weighted, baseline.precision_weighted)} |",
        f"| **Recall** | {_pct(baseline.recall_weighted)} | {_pct(adaptive.recall_weighted)} | {_delta(adaptive.recall_weighted, baseline.recall_weighted)} |",
        f"| **FPR (macro)** | {_pct(baseline.false_positive_rate)} | {_pct(adaptive.false_positive_rate)} | {_delta(adaptive.false_positive_rate, baseline.false_positive_rate)} |",
        f"| **Latency (ms)** | {baseline.latency_ms:.1f} | {adaptive.latency_ms:.1f} | {adaptive.latency_ms - baseline.latency_ms:+.1f}ms |",
        "",
        "## Per-Class Breakdown",
        "### Baseline",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---|---|---|---|",
    ]
    for cls in ["duplicate", "modified", "new"]:
        m = baseline.per_class.get(cls, {})
        lines.append(
            f"| {cls} | {_pct(m.get('precision',0))} | {_pct(m.get('recall',0))} | {_pct(m.get('f1',0))} | {int(m.get('support',0))} |"
        )

    lines += [
        "",
        "### Adaptive",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---|---|---|---|",
    ]
    for cls in ["duplicate", "modified", "new"]:
        m = adaptive.per_class.get(cls, {})
        lines.append(
            f"| {cls} | {_pct(m.get('precision',0))} | {_pct(m.get('recall',0))} | {_pct(m.get('f1',0))} | {int(m.get('support',0))} |"
        )

    lines += [
        "",
        "## Confusion Matrices",
        "### Baseline",
        "```",
        "               duplicate  modified  new",
    ]
    for i, cls in enumerate(["duplicate", "modified", "new"]):
        row = baseline.confusion[i] if i < len(baseline.confusion) else [0, 0, 0]
        lines.append(f"  {cls:<12} {row}")
    lines += ["```", "", "### Adaptive", "```", "               duplicate  modified  new"]
    for i, cls in enumerate(["duplicate", "modified", "new"]):
        row = adaptive.confusion[i] if i < len(adaptive.confusion) else [0, 0, 0]
        lines.append(f"  {cls:<12} {row}")
    lines += ["```", "", "## Conclusion"]

    better = "adaptive" if adaptive.f1_weighted >= baseline.f1_weighted else "baseline"
    diff = abs(adaptive.f1_weighted - baseline.f1_weighted) * 100
    lines.append(
        f"The **{better}** classifier achieves higher F1 by **{diff:.2f}pp**. "
        f"Adaptive thresholding {'reduces' if adaptive.false_positive_rate < baseline.false_positive_rate else 'does not reduce'} "
        f"the false positive rate compared to fixed thresholds."
    )

    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def save_threshold_log(
    baseline: EvalMetrics,
    adaptive: EvalMetrics,
    results_dir: Path,
) -> Path:
    """Save threshold settings used in each run to a CSV log."""
    out = results_dir / "threshold_log.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["mode", "t_duplicate", "t_modified", "accuracy", "f1_weighted"])
        writer.writeheader()
        for m in [baseline, adaptive]:
            writer.writerow({
                "mode": m.classifier_mode,
                "t_duplicate": m.t_duplicate,
                "t_modified": m.t_modified,
                "accuracy": round(m.accuracy, 4),
                "f1_weighted": round(m.f1_weighted, 4),
            })
    return out

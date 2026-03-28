"""
CLI entry point for the evaluation framework.

Usage:
  uv run python scripts/run_evaluation.py [OPTIONS]

Options:
  --dataset PATH         CSV dataset path (omit to use synthetic data)
  --n-duplicate INT      Synthetic duplicate pairs (default 40)
  --n-modified INT       Synthetic modified pairs (default 40)
  --n-new INT            Synthetic new pairs (default 40)
  --alpha FLOAT          Adaptive alpha (default from env)
  --t-duplicate FLOAT    Baseline T_duplicate (default from env)
  --t-modified FLOAT     Baseline T_modified (default from env)
  --run-id STR           Experiment identifier (default: timestamp)
  --save-plots           Generate PNG plots (requires matplotlib)
  --save-dataset         Save synthetic dataset to CSV
"""

import argparse
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

# Allow running from project root without install
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.logging import setup_logging, get_logger

setup_logging()
logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Policy platform evaluation framework")
    parser.add_argument("--dataset", default=None, help="Path to labeled CSV dataset")
    parser.add_argument("--n-duplicate", type=int, default=40)
    parser.add_argument("--n-modified", type=int, default=40)
    parser.add_argument("--n-new", type=int, default=40)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--t-duplicate", type=float, default=None, dest="t_duplicate")
    parser.add_argument("--t-modified", type=float, default=None, dest="t_modified")
    parser.add_argument("--run-id", default=None, dest="run_id")
    parser.add_argument("--save-plots", action="store_true", dest="save_plots")
    parser.add_argument("--save-dataset", action="store_true", dest="save_dataset")
    args = parser.parse_args()

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    results_dir = Path("results") / run_id
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f" Policy Conflict Evaluation Framework")
    print(f" Run ID: {run_id}")
    print(f"{'='*60}\n")

    # ── Load dataset ──────────────────────────────────────────────
    from ai_service.evaluation.dataset import load_csv_dataset, generate_synthetic_dataset, save_dataset_csv

    if args.dataset:
        print(f"📂 Loading dataset from {args.dataset}")
        items = load_csv_dataset(args.dataset)
    else:
        print(f"🔧 Generating synthetic dataset ({args.n_duplicate} dup / {args.n_modified} mod / {args.n_new} new)")
        items = generate_synthetic_dataset(
            n_duplicate=args.n_duplicate,
            n_modified=args.n_modified,
            n_new=args.n_new,
        )

    print(f"   Total items: {len(items)}\n")

    if args.save_dataset:
        ds_path = str(results_dir / "synthetic_dataset.csv")
        save_dataset_csv(items, ds_path)
        print(f"💾 Dataset saved → {ds_path}")

    # ── Run baseline evaluation ───────────────────────────────────
    from ai_service.evaluation.runner import run_baseline_eval, run_adaptive_eval

    print("▶  Running BASELINE classifier...")
    baseline_metrics = run_baseline_eval(items, t_duplicate=args.t_duplicate, t_modified=args.t_modified)
    print(f"   Accuracy={baseline_metrics.accuracy:.4f}  F1={baseline_metrics.f1_weighted:.4f}  "
          f"FPR={baseline_metrics.false_positive_rate:.4f}  Latency={baseline_metrics.latency_ms:.1f}ms")

    # ── Run adaptive evaluation ───────────────────────────────────
    print("▶  Running ADAPTIVE classifier...")
    adaptive_metrics = run_adaptive_eval(items, alpha=args.alpha)
    print(f"   Accuracy={adaptive_metrics.accuracy:.4f}  F1={adaptive_metrics.f1_weighted:.4f}  "
          f"FPR={adaptive_metrics.false_positive_rate:.4f}  Latency={adaptive_metrics.latency_ms:.1f}ms\n")

    # ── Save reports ──────────────────────────────────────────────
    from ai_service.evaluation.reporter import save_metrics_csv, save_comparison_markdown, save_threshold_log

    csv_b = save_metrics_csv(baseline_metrics, results_dir)
    csv_a = save_metrics_csv(adaptive_metrics, results_dir)
    md = save_comparison_markdown(baseline_metrics, adaptive_metrics, results_dir)
    tlog = save_threshold_log(baseline_metrics, adaptive_metrics, results_dir)

    print(f"📊 Reports saved:")
    print(f"   ├─ {csv_b}")
    print(f"   ├─ {csv_a}")
    print(f"   ├─ {md}")
    print(f"   └─ {tlog}")

    # ── Save plots ────────────────────────────────────────────────
    if args.save_plots:
        try:
            import numpy as np
            from ai_service.evaluation.plotter import (
                plot_confusion_matrices,
                plot_metric_comparison,
                plot_similarity_distribution,
            )

            print("\n🖼  Generating plots...")
            conf_path = plot_confusion_matrices(baseline_metrics, adaptive_metrics, results_dir)
            cmp_path = plot_metric_comparison(baseline_metrics, adaptive_metrics, results_dir)

            # Similarity distribution requires re-computing pair sims
            from ai_service.embeddings.pipeline import embed_texts
            texts_ab = [i.clause_a for i in items] + [i.clause_b for i in items]
            vecs = embed_texts(texts_ab)
            n = len(items)
            sims = [float(np.dot(vecs[i], vecs[n + i])) for i in range(n)]

            dist_path = plot_similarity_distribution(
                sims,
                baseline_metrics.t_duplicate, baseline_metrics.t_modified,
                adaptive_metrics.t_duplicate, adaptive_metrics.t_modified,
                results_dir,
            )
            print(f"   ├─ {conf_path}")
            print(f"   ├─ {cmp_path}")
            print(f"   └─ {dist_path}")
        except ImportError as exc:
            print(f"   ⚠️  matplotlib not installed, skipping plots ({exc})")

    # ── Summary table ─────────────────────────────────────────────
    better = "Adaptive" if adaptive_metrics.f1_weighted >= baseline_metrics.f1_weighted else "Baseline"
    f1_delta = (adaptive_metrics.f1_weighted - baseline_metrics.f1_weighted) * 100

    print(f"\n{'='*60}")
    print(f" ✅  Evaluation complete — {better} wins by {abs(f1_delta):.2f}pp F1")
    print(f"     Results directory: results/{run_id}/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()

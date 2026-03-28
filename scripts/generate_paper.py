"""
CLI entry point for research paper generation.

Usage:
    # Generate paper from synthetic evaluation run:
    uv run python scripts/generate_paper.py

    # With custom output directory:
    uv run python scripts/generate_paper.py --output-dir my_paper/

    # Include PDF (requires pandoc):
    uv run python scripts/generate_paper.py --pdf

    # Use custom author info:
    uv run python scripts/generate_paper.py \\
        --title "My Policy Research" \\
        --author "Alice Smith" \\
        --institution "University of XYZ"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ai_service.evaluation.dataset import generate_synthetic_dataset
from ai_service.evaluation.runner import run_baseline_eval, run_adaptive_eval
from ai_service.paper.generator import (
    PaperConfig,
    build_full_paper,
    export_latex_tables,
    export_markdown,
    try_pdf_export,
)
from app.core.logging import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate research paper from PolicyIQ evaluation results",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--title",       default="Policy Conflict Verification Using Adaptive Similarity Thresholding")
    p.add_argument("--author",      default="Research Author", help="Comma-separated author names")
    p.add_argument("--institution", default="Final Year Project")
    p.add_argument("--output-dir",  default="research_output", help="Output directory")
    p.add_argument("--dataset-csv", default=None, help="Path to labeled CSV dataset (optional; uses synthetic if not provided)")
    p.add_argument("--t-duplicate", type=float, default=0.90, help="Baseline duplicate threshold")
    p.add_argument("--t-modified",  type=float, default=0.70, help="Baseline modified threshold")
    p.add_argument("--alpha",       type=float, default=1.5,  help="Adaptive alpha parameter")
    p.add_argument("--pdf",         action="store_true", help="Attempt PDF export via pandoc")
    p.add_argument("--metrics-json", default=None, help="Path to pre-computed metrics JSON (skips evaluation)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = PaperConfig(
        title=args.title,
        authors=[a.strip() for a in args.author.split(",")],
        institution=args.institution,
        output_dir=output_dir,
        baseline_t_dup=args.t_duplicate,
        baseline_t_mod=args.t_modified,
        adaptive_alpha=args.alpha,
    )

    # ── Step 1: Load or compute evaluation metrics ──────────────────────────
    if args.metrics_json:
        print(f"Loading pre-computed metrics from {args.metrics_json} …")
        with open(args.metrics_json) as f:
            metrics_data = json.load(f)
        baseline_m = metrics_data.get("baseline", {})
        adaptive_m = metrics_data.get("adaptive", {})
    else:
        print("Running evaluation on synthetic dataset …")
        t0 = time.perf_counter()

        if args.dataset_csv:
            from ai_service.evaluation.dataset import load_labeled_csv
            dataset = load_labeled_csv(args.dataset_csv)
            print(f"  Loaded {len(dataset)} items from {args.dataset_csv}")
        else:
            dataset = generate_synthetic_dataset(n_duplicate=40, n_modified=40, n_new=40)
            print(f"  Generated synthetic dataset: {len(dataset)} items")

        baseline_m = run_baseline_eval(
            dataset,
            t_duplicate=args.t_duplicate,
            t_modified=args.t_modified,
        )
        adaptive_m = run_adaptive_eval(
            dataset,
            alpha=args.alpha,
        )
        elapsed = time.perf_counter() - t0
        print(f"  Evaluation complete ({elapsed:.1f}s)")
        print(f"  Baseline: Accuracy={baseline_m.accuracy:.3f}  F1={baseline_m.f1_weighted:.3f}")
        print(f"  Adaptive: Accuracy={adaptive_m.accuracy:.3f}  F1={adaptive_m.f1_weighted:.3f}")

        # Serialise metrics
        def _to_dict(m) -> dict:
            return {
                "accuracy":            m.accuracy,
                "f1_weighted":         m.f1_weighted,
                "f1_macro":            m.f1_macro,
                "precision_weighted":  m.precision_weighted,
                "recall_weighted":     m.recall_weighted,
                "false_positive_rate": m.false_positive_rate,
                "latency_ms":          m.latency_ms,
                "per_class":           m.per_class,
                "confusion":           m.confusion,
            }

        baseline_m_dict = _to_dict(baseline_m)
        adaptive_m_dict = _to_dict(adaptive_m)

        metrics_out = output_dir / "metrics.json"
        metrics_out.write_text(
            json.dumps({"baseline": baseline_m_dict, "adaptive": adaptive_m_dict}, indent=2)
        )
        print(f"  Metrics saved → {metrics_out}")

    if args.metrics_json:
        baseline_m_dict = baseline_m
        adaptive_m_dict = adaptive_m

    # ── Step 2: Generate paper content ─────────────────────────────────────
    print("\nGenerating paper …")
    paper_md = build_full_paper(cfg, baseline_m_dict, adaptive_m_dict)

    # ── Step 3: Export Markdown ─────────────────────────────────────────────
    md_path = output_dir / "research_paper.md"
    export_markdown(paper_md, md_path)
    print(f"  Markdown → {md_path}")

    # ── Step 4: Export LaTeX tables ─────────────────────────────────────────
    latex_path = output_dir / "results_tables.tex"
    export_latex_tables(baseline_m_dict, adaptive_m_dict, latex_path)
    print(f"  LaTeX   → {latex_path}")

    # ── Step 5: Optional PDF ────────────────────────────────────────────────
    if args.pdf:
        pdf_path = output_dir / "research_paper.pdf"
        print("  Attempting PDF export (requires pandoc) …")
        ok = try_pdf_export(md_path, pdf_path)
        if ok:
            print(f"  PDF     → {pdf_path}")
        else:
            print("  PDF export skipped (pandoc not found or failed). Install pandoc to enable.")

    # ── Summary ─────────────────────────────────────────────────────────────
    print(f"""
╔══════════════════════════════════════════════════════╗
║       Research Paper Generator — Complete ✓          ║
╠══════════════════════════════════════════════════════╣
║  Output directory : {str(output_dir):<32} ║
║  Markdown paper   : research_paper.md                ║
║  LaTeX tables     : results_tables.tex               ║
║  Raw metrics      : metrics.json                     ║
╠══════════════════════════════════════════════════════╣
║  Baseline F1 (W)  : {baseline_m_dict.get('f1_weighted', 0):.4f}                            ║
║  Adaptive F1 (W)  : {adaptive_m_dict.get('f1_weighted', 0):.4f}                            ║
╚══════════════════════════════════════════════════════╝
""")


if __name__ == "__main__":
    main()

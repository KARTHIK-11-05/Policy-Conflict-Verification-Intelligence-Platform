"""
Adaptive conflict analysis service — extends baseline with adaptive thresholding.
Logs ExperimentRun for research comparison.
"""

from __future__ import annotations

import time

import numpy as np
from sqlalchemy import select, delete
from sqlalchemy.ext.asyncio import AsyncSession

from ai_service.classifiers.adaptive import compute_adaptive_thresholds, AdaptiveThresholds
from ai_service.classifiers.baseline import classify_matrix
from ai_service.embeddings.pipeline import pairwise_cosine_matrix
from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.models import Clause, ClauseEmbedding, ConflictRecord, ExperimentRun
from app.db.models.analysis import ClassifierMode

settings = get_settings()
logger = get_logger(__name__)


async def run_adaptive_analysis(
    db: AsyncSession,
    version_id: str,
    alpha: float | None = None,
    percentile_modified: float | None = None,
    run_name: str | None = None,
    compare_baseline: bool = True,
    overwrite: bool = False,
) -> dict:
    """
    Full adaptive conflict analysis pipeline:
      1. Load clause embeddings from DB
      2. Build similarity matrix
      3. Compute adaptive thresholds from score distribution
      4. Classify with adaptive thresholds
      5. Persist ConflictRecords (mode=adaptive)
      6. Create ExperimentRun entry
      7. Optionally load baseline results for side-by-side comparison

    Returns complete result dict including thresholds, distribution stats,
    conflict counts, and optional baseline comparison.
    """
    t_start = time.perf_counter()

    # Load clauses
    clauses_q = await db.execute(
        select(Clause).where(Clause.version_id == version_id).order_by(Clause.order_index)
    )
    clauses = list(clauses_q.scalars().all())
    if len(clauses) < 2:
        raise ValueError("Need at least 2 clauses")

    clause_ids = [c.id for c in clauses]

    # Load embeddings
    emb_q = await db.execute(
        select(ClauseEmbedding).where(ClauseEmbedding.clause_id.in_(clause_ids))
    )
    emb_map = {e.clause_id: e.vector for e in emb_q.scalars().all()}

    missing = [cid for cid in clause_ids if cid not in emb_map]
    if missing:
        raise ValueError(f"{len(missing)} clause(s) have no embeddings. Run /embed first.")

    # Build similarity matrix
    ordered_vecs = np.array([emb_map[cid] for cid in clause_ids], dtype=np.float32)
    sim_matrix = pairwise_cosine_matrix(ordered_vecs)

    # Compute adaptive thresholds
    thresholds: AdaptiveThresholds = compute_adaptive_thresholds(
        sim_matrix,
        alpha=alpha,
        percentile_modified=percentile_modified,
        mode="per_document",
    )

    # Classify
    results = classify_matrix(
        clause_ids=clause_ids,
        similarity_matrix=sim_matrix,
        t_duplicate=thresholds.t_duplicate,
        t_modified=thresholds.t_modified,
        only_above_modified=True,
    )

    # Clear previous adaptive records if requested
    if overwrite:
        await db.execute(
            delete(ConflictRecord).where(
                ConflictRecord.policy_version_id == version_id,
                ConflictRecord.classifier_mode == ClassifierMode.ADAPTIVE.value,
            )
        )
        await db.flush()

    duplicate_count = modified_count = 0
    for r in results:
        rec = ConflictRecord(
            policy_version_id=version_id,
            source_clause_id=r.source_clause_id,
            target_clause_id=r.target_clause_id,
            similarity_score=r.similarity_score,
            conflict_type=r.conflict_type.value,
            classifier_mode=ClassifierMode.ADAPTIVE.value,
            t_duplicate=thresholds.t_duplicate,
            t_modified=thresholds.t_modified,
            execution_time_ms=None,
        )
        db.add(rec)
        if r.conflict_type.value == "duplicate":
            duplicate_count += 1
        elif r.conflict_type.value == "modified":
            modified_count += 1

    total_ms = (time.perf_counter() - t_start) * 1000

    # Log ExperimentRun
    exp_run = ExperimentRun(
        policy_version_id=version_id,
        run_name=run_name or f"adaptive_alpha{thresholds.alpha}",
        classifier_mode=ClassifierMode.ADAPTIVE.value,
        t_duplicate=thresholds.t_duplicate,
        t_modified=thresholds.t_modified,
        alpha=thresholds.alpha,
        total_clauses=len(clauses),
        avg_latency_ms=round(total_ms / max(len(results), 1), 3),
        extra_metadata={
            "distribution": {
                "mean": thresholds.mean,
                "std": thresholds.std,
                "median": thresholds.median,
                "p25": thresholds.percentile_25,
                "p75": thresholds.percentile_75,
                "p90": thresholds.percentile_90,
                "n_scores": thresholds.n_scores,
            }
        },
    )
    db.add(exp_run)
    await db.flush()

    logger.info(
        "adaptive_analysis_complete",
        version_id=version_id,
        t_dup=thresholds.t_duplicate,
        t_mod=thresholds.t_modified,
        duplicates=duplicate_count,
        modified=modified_count,
        total_ms=round(total_ms, 2),
    )

    response = {
        "version_id": version_id,
        "classifier_mode": "adaptive",
        "experiment_run_id": exp_run.id,
        "thresholds": {
            "t_duplicate": thresholds.t_duplicate,
            "t_modified": thresholds.t_modified,
            "alpha": thresholds.alpha,
            "derived_from": "per_document",
        },
        "distribution": {
            "mean": thresholds.mean,
            "std": thresholds.std,
            "median": thresholds.median,
            "p25": thresholds.percentile_25,
            "p75": thresholds.percentile_75,
            "p90": thresholds.percentile_90,
            "n_scores": thresholds.n_scores,
        },
        "results": {
            "total_clauses": len(clauses),
            "pairs_checked": len(clauses) * (len(clauses) - 1) // 2,
            "duplicate": duplicate_count,
            "modified": modified_count,
            "conflicts_found": len(results),
        },
        "total_latency_ms": round(total_ms, 2),
    }

    # Side-by-side comparison with baseline
    if compare_baseline:
        from sqlalchemy import select, func
        baseline_q = await db.execute(
            select(
                ConflictRecord.conflict_type,
                func.count(ConflictRecord.id).label("count"),
            )
            .where(
                ConflictRecord.policy_version_id == version_id,
                ConflictRecord.classifier_mode == ClassifierMode.BASELINE.value,
            )
            .group_by(ConflictRecord.conflict_type)
        )
        baseline_rows = baseline_q.all()
        if baseline_rows:
            baseline_summary = {row.conflict_type: row.count for row in baseline_rows}
            response["baseline_comparison"] = {
                "available": True,
                "baseline_t_duplicate": settings.BASELINE_T_DUPLICATE,
                "baseline_t_modified": settings.BASELINE_T_MODIFIED,
                "baseline_counts": baseline_summary,
                "adaptive_counts": {
                    "duplicate": duplicate_count,
                    "modified": modified_count,
                },
                "delta": {
                    "duplicate": duplicate_count - baseline_summary.get("duplicate", 0),
                    "modified": modified_count - baseline_summary.get("modified", 0),
                },
            }
        else:
            response["baseline_comparison"] = {"available": False}

    return response

"""
Conflict analysis service — orchestrates embedding retrieval,
similarity computation, classification, and ConflictRecord persistence.
"""

from __future__ import annotations

import time

import numpy as np
from sqlalchemy import select, delete
from sqlalchemy.ext.asyncio import AsyncSession

from ai_service.classifiers.baseline import classify_matrix, ClassificationResult
from ai_service.embeddings.pipeline import pairwise_cosine_matrix
from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.models import (
    Clause,
    ClauseEmbedding,
    ConflictRecord,
    PolicyVersion,
)
from app.db.models.analysis import ClassifierMode

settings = get_settings()
logger = get_logger(__name__)


async def run_conflict_analysis(
    db: AsyncSession,
    version_id: str,
    classifier_mode: ClassifierMode = ClassifierMode.BASELINE,
    t_duplicate: float | None = None,
    t_modified: float | None = None,
    overwrite: bool = False,
) -> dict:
    """
    Full conflict analysis pipeline for a PolicyVersion:
      1. Load all clause embeddings from DB cache
      2. Build pairwise similarity matrix
      3. Run baseline classifier (configurable thresholds)
      4. Persist ConflictRecords
      5. Return summary stats

    Args:
        version_id:       PolicyVersion to analyse
        classifier_mode:  'baseline' | 'adaptive' (Phase 6 adds adaptive)
        t_duplicate:      Override duplicate threshold (None → use env default)
        t_modified:       Override modified threshold (None → use env default)
        overwrite:        If True, delete existing ConflictRecords first

    Returns:
        Summary dict with counts, thresholds used, and latency.
    """
    t_start = time.perf_counter()

    # Validate version exists
    vq = await db.execute(select(PolicyVersion).where(PolicyVersion.id == version_id))
    version = vq.scalar_one_or_none()
    if not version:
        raise ValueError(f"PolicyVersion {version_id!r} not found")

    # Load clause IDs in order
    clauses_q = await db.execute(
        select(Clause)
        .where(Clause.version_id == version_id)
        .order_by(Clause.order_index)
    )
    clauses: list[Clause] = list(clauses_q.scalars().all())
    if len(clauses) < 2:
        raise ValueError("Need at least 2 clauses to compute conflicts")

    clause_ids = [c.id for c in clauses]

    # Load embeddings from DB cache
    emb_q = await db.execute(
        select(ClauseEmbedding).where(ClauseEmbedding.clause_id.in_(clause_ids))
    )
    emb_map: dict[str, list[float]] = {e.clause_id: e.vector for e in emb_q.scalars().all()}

    missing = [cid for cid in clause_ids if cid not in emb_map]
    if missing:
        raise ValueError(
            f"{len(missing)} clause(s) have no embeddings. Run /embeddings/{{version_id}}/embed first."
        )

    # Build similarity matrix
    matrix_t0 = time.perf_counter()
    ordered_vectors = np.array([emb_map[cid] for cid in clause_ids], dtype=np.float32)
    sim_matrix = pairwise_cosine_matrix(ordered_vectors)
    matrix_ms = (time.perf_counter() - matrix_t0) * 1000

    # Classify pairs
    t_dup = t_duplicate or settings.BASELINE_T_DUPLICATE
    t_mod = t_modified or settings.BASELINE_T_MODIFIED

    results: list[ClassificationResult] = classify_matrix(
        clause_ids=clause_ids,
        similarity_matrix=sim_matrix,
        t_duplicate=t_dup,
        t_modified=t_mod,
    )

    # Optionally clear previous results
    if overwrite:
        await db.execute(
            delete(ConflictRecord).where(
                ConflictRecord.policy_version_id == version_id,
                ConflictRecord.classifier_mode == classifier_mode.value,
            )
        )
        await db.flush()

    # Persist ConflictRecords
    total_ms = (time.perf_counter() - t_start) * 1000
    duplicate_count = 0
    modified_count = 0

    for r in results:
        rec = ConflictRecord(
            policy_version_id=version_id,
            source_clause_id=r.source_clause_id,
            target_clause_id=r.target_clause_id,
            similarity_score=r.similarity_score,
            conflict_type=r.conflict_type.value,
            classifier_mode=classifier_mode.value,
            t_duplicate=r.t_duplicate,
            t_modified=r.t_modified,
            execution_time_ms=round(total_ms / max(len(results), 1), 4),
        )
        db.add(rec)

        if r.conflict_type.value == "duplicate":
            duplicate_count += 1
        elif r.conflict_type.value == "modified":
            modified_count += 1

    await db.flush()

    logger.info(
        "conflict_analysis_complete",
        version_id=version_id,
        total_clauses=len(clauses),
        pairs_checked=len(clauses) * (len(clauses) - 1) // 2,
        duplicates=duplicate_count,
        modified=modified_count,
        total_ms=round(total_ms, 2),
        matrix_ms=round(matrix_ms, 2),
    )

    return {
        "version_id": version_id,
        "classifier_mode": classifier_mode.value,
        "total_clauses": len(clauses),
        "pairs_checked": len(clauses) * (len(clauses) - 1) // 2,
        "conflicts_found": len(results),
        "duplicate": duplicate_count,
        "modified": modified_count,
        "t_duplicate": t_dup,
        "t_modified": t_mod,
        "matrix_latency_ms": round(matrix_ms, 2),
        "total_latency_ms": round(total_ms, 2),
    }

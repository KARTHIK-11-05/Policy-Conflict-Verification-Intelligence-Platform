"""
Baseline conflict classifier using fixed similarity thresholds.

Classification rules:
  similarity >= T_DUPLICATE  → "duplicate"
  T_MODIFIED <= sim < T_dup  → "modified"
  similarity < T_MODIFIED    → "new"

Thresholds are configurable via env vars:
  BASELINE_T_DUPLICATE (default 0.90)
  BASELINE_T_MODIFIED  (default 0.70)
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.models.analysis import ConflictType

settings = get_settings()
logger = get_logger(__name__)


@dataclass
class ClassificationResult:
    source_clause_id: str
    target_clause_id: str
    similarity_score: float
    conflict_type: ConflictType
    t_duplicate: float
    t_modified: float
    execution_time_ms: float


def classify_pair(
    source_id: str,
    target_id: str,
    similarity: float,
    t_duplicate: float | None = None,
    t_modified: float | None = None,
) -> ClassificationResult:
    """Classify a single clause pair given their cosine similarity."""
    t_dup = t_duplicate if t_duplicate is not None else settings.BASELINE_T_DUPLICATE
    t_mod = t_modified if t_modified is not None else settings.BASELINE_T_MODIFIED

    t0 = time.perf_counter()

    if similarity >= t_dup:
        conflict_type = ConflictType.DUPLICATE
    elif similarity >= t_mod:
        conflict_type = ConflictType.MODIFIED
    else:
        conflict_type = ConflictType.NEW

    exec_ms = (time.perf_counter() - t0) * 1000

    return ClassificationResult(
        source_clause_id=source_id,
        target_clause_id=target_id,
        similarity_score=round(similarity, 6),
        conflict_type=conflict_type,
        t_duplicate=t_dup,
        t_modified=t_mod,
        execution_time_ms=round(exec_ms, 4),
    )


def classify_matrix(
    clause_ids: list[str],
    similarity_matrix: np.ndarray,
    t_duplicate: float | None = None,
    t_modified: float | None = None,
    skip_self: bool = True,
    only_above_modified: bool = True,
) -> list[ClassificationResult]:
    """
    Classify all pairs in an N×N similarity matrix.

    Args:
        clause_ids:          Ordered list of clause IDs (len == N)
        similarity_matrix:   N×N float32 cosine similarity array
        skip_self:           If True, skip diagonal (self-similarity)
        only_above_modified: If True, only return duplicate/modified pairs (not "new")

    Returns:
        List of ClassificationResult for all relevant pairs.
    """
    t_dup = t_duplicate if t_duplicate is not None else settings.BASELINE_T_DUPLICATE
    t_mod = t_modified if t_modified is not None else settings.BASELINE_T_MODIFIED

    n = len(clause_ids)
    results: list[ClassificationResult] = []
    t0 = time.perf_counter()

    for i in range(n):
        for j in range(i + 1, n):   # upper triangle only (symmetric)
            sim = float(similarity_matrix[i, j])

            if sim >= t_dup:
                ctype = ConflictType.DUPLICATE
            elif sim >= t_mod:
                ctype = ConflictType.MODIFIED
            else:
                if only_above_modified:
                    continue
                ctype = ConflictType.NEW

            results.append(ClassificationResult(
                source_clause_id=clause_ids[i],
                target_clause_id=clause_ids[j],
                similarity_score=round(sim, 6),
                conflict_type=ctype,
                t_duplicate=t_dup,
                t_modified=t_mod,
                execution_time_ms=0,
            ))

    total_ms = (time.perf_counter() - t0) * 1000
    # Attach execution time to first result for logging
    logger.info(
        "baseline_classification_complete",
        pairs_checked=n * (n - 1) // 2,
        conflicts_found=len(results),
        total_ms=round(total_ms, 2),
        t_duplicate=t_dup,
        t_modified=t_mod,
    )
    return results

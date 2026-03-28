"""
Experiment runner — runs baseline and adaptive classifiers over a labeled
dataset and returns EvalMetrics for each.

Pipeline per item:
  1. Embed clause_a and clause_b using the embedding pipeline
  2. Compute cosine similarity
  3. Classify with the chosen method
  4. Compare against ground-truth label
"""

from __future__ import annotations

import time

import numpy as np

from ai_service.classifiers.baseline import classify_pair
from ai_service.classifiers.adaptive import compute_adaptive_thresholds
from ai_service.embeddings.pipeline import embed_texts
from ai_service.evaluation.dataset import DatasetItem
from ai_service.evaluation.metrics import compute_metrics, EvalMetrics
from app.core.config import get_settings
from app.core.logging import get_logger

settings = get_settings()
logger = get_logger(__name__)


def _embed_pairs(items: list[DatasetItem]) -> tuple[np.ndarray, np.ndarray]:
    """Embed all clause_a and clause_b texts in a single batch call."""
    texts_a = [item.clause_a for item in items]
    texts_b = [item.clause_b for item in items]

    all_texts = texts_a + texts_b
    all_vecs = embed_texts(all_texts)
    n = len(items)
    return all_vecs[:n], all_vecs[n:]


def run_baseline_eval(
    items: list[DatasetItem],
    t_duplicate: float | None = None,
    t_modified: float | None = None,
) -> EvalMetrics:
    """
    Run the fixed-threshold baseline classifier over a labeled dataset.
    Returns EvalMetrics.
    """
    t_dup = t_duplicate or settings.BASELINE_T_DUPLICATE
    t_mod = t_modified or settings.BASELINE_T_MODIFIED

    logger.info("baseline_eval_start", n=len(items), t_dup=t_dup, t_mod=t_mod)

    t0 = time.perf_counter()
    vecs_a, vecs_b = _embed_pairs(items)

    y_true: list[str] = []
    y_pred: list[str] = []

    for item, va, vb in zip(items, vecs_a, vecs_b):
        sim = float(np.dot(va, vb))  # cosine sim (normalised vectors)
        result = classify_pair("_a", "_b", sim, t_dup, t_mod)
        y_true.append(item.label)
        y_pred.append(result.conflict_type.value)

    latency_ms = (time.perf_counter() - t0) * 1000

    metrics = compute_metrics(
        y_true, y_pred,
        classifier_mode="baseline",
        t_duplicate=t_dup,
        t_modified=t_mod,
        latency_ms=latency_ms,
    )
    logger.info("baseline_eval_done", accuracy=metrics.accuracy, f1=metrics.f1_weighted, latency_ms=latency_ms)
    return metrics


def run_adaptive_eval(
    items: list[DatasetItem],
    alpha: float | None = None,
    percentile_modified: float | None = None,
) -> EvalMetrics:
    """
    Run the adaptive threshold classifier over a labeled dataset.
    Thresholds are derived from the corpus-wide similarity distribution.
    Returns EvalMetrics.
    """
    _alpha = alpha or settings.ADAPTIVE_ALPHA

    logger.info("adaptive_eval_start", n=len(items), alpha=_alpha)

    t0 = time.perf_counter()
    vecs_a, vecs_b = _embed_pairs(items)

    # Compute pairwise similarities
    similarities = np.array([float(np.dot(va, vb)) for va, vb in zip(vecs_a, vecs_b)], dtype=np.float32)

    # Build full similarity matrix for threshold computation
    # Using all similarities between pairs as the distribution
    n = len(similarities)
    full_matrix = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            if i != j:
                full_matrix[i, j] = float(np.dot(vecs_a[i], vecs_a[j]))

    # Or simpler: use the pair similarities as a 1D distribution
    # and derive thresholds from that distribution directly
    sim_matrix_2x2 = np.zeros((len(similarities), len(similarities)), dtype=np.float32)
    np.fill_diagonal(sim_matrix_2x2, 1.0)
    for i, s in enumerate(similarities):
        if i + 1 < len(similarities):
            sim_matrix_2x2[i, i + 1] = s
            sim_matrix_2x2[i + 1, i] = s

    thresholds = compute_adaptive_thresholds(
        sim_matrix_2x2,
        alpha=_alpha,
        percentile_modified=percentile_modified,
        mode="per_document",
    )

    y_true: list[str] = []
    y_pred: list[str] = []

    for item, sim in zip(items, similarities):
        result = classify_pair("_a", "_b", sim, thresholds.t_duplicate, thresholds.t_modified)
        y_true.append(item.label)
        y_pred.append(result.conflict_type.value)

    latency_ms = (time.perf_counter() - t0) * 1000

    metrics = compute_metrics(
        y_true, y_pred,
        classifier_mode="adaptive",
        t_duplicate=thresholds.t_duplicate,
        t_modified=thresholds.t_modified,
        latency_ms=latency_ms,
    )
    logger.info("adaptive_eval_done", accuracy=metrics.accuracy, f1=metrics.f1_weighted, latency_ms=latency_ms)
    return metrics

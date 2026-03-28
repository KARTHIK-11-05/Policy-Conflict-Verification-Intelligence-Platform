"""
Adaptive Similarity Thresholding Module (Phase 6).

Algorithm:
  1. Collect all pairwise similarity scores for a version
  2. Compute distribution statistics (mean, std, percentiles)
  3. Derive thresholds:
       T_duplicate = mean + alpha * std          (configurable alpha)
       T_modified  = percentile_75               (configurable percentile)
  4. Classify with adaptive thresholds (reuses baseline classify_matrix)

Supports:
  - Per-document mode (thresholds derived per version)
  - Global mode (thresholds derived across all versions)
  - Optional logistic regression classifier
  - ExperimentRun logging for research comparison
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy import stats as scipy_stats

from app.core.config import get_settings
from app.core.logging import get_logger

settings = get_settings()
logger = get_logger(__name__)


@dataclass
class AdaptiveThresholds:
    t_duplicate: float
    t_modified: float
    mean: float
    std: float
    median: float
    percentile_25: float
    percentile_75: float
    percentile_90: float
    n_scores: int
    alpha: float
    mode: str   # "per_document" | "global"


@dataclass
class ScoreDistribution:
    scores: np.ndarray

    @property
    def mean(self) -> float:
        return float(np.mean(self.scores))

    @property
    def std(self) -> float:
        return float(np.std(self.scores))

    @property
    def median(self) -> float:
        return float(np.median(self.scores))

    def percentile(self, p: float) -> float:
        return float(np.percentile(self.scores, p))

    def describe(self) -> dict:
        return {
            "n": len(self.scores),
            "mean": round(self.mean, 6),
            "std": round(self.std, 6),
            "median": round(self.median, 6),
            "min": round(float(self.scores.min()), 6),
            "max": round(float(self.scores.max()), 6),
            "p25": round(self.percentile(25), 6),
            "p75": round(self.percentile(75), 6),
            "p90": round(self.percentile(90), 6),
        }


def compute_adaptive_thresholds(
    similarity_matrix: np.ndarray,
    alpha: float | None = None,
    percentile_modified: float | None = None,
    mode: str = "per_document",
) -> AdaptiveThresholds:
    """
    Derive adaptive thresholds from a similarity score distribution.

    T_duplicate = mean + alpha * std
    T_modified  = percentile_<p> of the distribution

    Args:
        similarity_matrix: N×N float32 matrix (upper triangle is used)
        alpha:             Sensitivity factor for T_duplicate (default: ADAPTIVE_ALPHA env)
        percentile_modified: Percentile for T_modified (default: ADAPTIVE_PERCENTILE_MODIFIED env)
        mode:              "per_document" | "global"

    Returns:
        AdaptiveThresholds dataclass
    """
    _alpha = alpha if alpha is not None else settings.ADAPTIVE_ALPHA
    _pct = percentile_modified if percentile_modified is not None else settings.ADAPTIVE_PERCENTILE_MODIFIED

    n = similarity_matrix.shape[0]
    # Extract upper triangle (excluding diagonal)
    upper_indices = np.triu_indices(n, k=1)
    scores = similarity_matrix[upper_indices]

    if len(scores) == 0:
        raise ValueError("Similarity matrix has no off-diagonal pairs")

    dist = ScoreDistribution(scores)

    t_dup = float(np.clip(dist.mean + _alpha * dist.std, 0.0, 1.0))
    t_mod = float(np.clip(dist.percentile(_pct), 0.0, t_dup - 0.01))

    thresholds = AdaptiveThresholds(
        t_duplicate=round(t_dup, 6),
        t_modified=round(t_mod, 6),
        mean=round(dist.mean, 6),
        std=round(dist.std, 6),
        median=round(dist.median, 6),
        percentile_25=round(dist.percentile(25), 6),
        percentile_75=round(dist.percentile(75), 6),
        percentile_90=round(dist.percentile(90), 6),
        n_scores=len(scores),
        alpha=_alpha,
        mode=mode,
    )

    logger.info(
        "adaptive_thresholds_computed",
        t_duplicate=thresholds.t_duplicate,
        t_modified=thresholds.t_modified,
        mean=thresholds.mean,
        std=thresholds.std,
        mode=mode,
        alpha=_alpha,
    )
    return thresholds


# ── Optional: logistic regression classifier ──────────────────────────────────

def train_logistic_classifier(
    similarity_scores: list[float],
    labels: list[str],       # "duplicate" | "modified" | "new"
) -> object:
    """
    Train a multinomial logistic regression classifier on labelled similarity scores.
    Input: list of scalar similarity values + corresponding string labels.
    Returns: fitted sklearn LogisticRegression model.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import LabelEncoder

    X = np.array(similarity_scores).reshape(-1, 1)
    le = LabelEncoder()
    y = le.fit_transform(labels)

    model = LogisticRegression(max_iter=500, random_state=42)
    model.fit(X, y)

    logger.info(
        "logistic_classifier_trained",
        n_samples=len(X),
        classes=list(le.classes_),
        score=round(model.score(X, y), 4),
    )
    model._label_encoder = le   # attach for later decode
    return model


def predict_logistic(model, similarity_scores: list[float]) -> list[str]:
    """Use a trained logistic model to predict conflict types."""
    X = np.array(similarity_scores).reshape(-1, 1)
    encoded = model.predict(X)
    return list(model._label_encoder.inverse_transform(encoded))

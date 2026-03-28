"""
Evaluation metrics for conflict classification.

Computes:
  - Accuracy
  - Per-class Precision, Recall, F1
  - Weighted / macro-average F1
  - False Positive Rate (FPR)
  - Confusion matrix
  - Classification latency
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


CLASSES = ["duplicate", "modified", "new"]


@dataclass
class EvalMetrics:
    accuracy: float
    precision_weighted: float
    recall_weighted: float
    f1_weighted: float
    f1_macro: float
    false_positive_rate: float           # FPR across all classes (macro avg)
    per_class: dict[str, dict[str, float]]
    confusion: list[list[int]]           # shape (3, 3) in CLASSES order
    n_samples: int
    latency_ms: float
    classifier_mode: str
    t_duplicate: float
    t_modified: float

    def to_dict(self) -> dict:
        return {
            "classifier_mode": self.classifier_mode,
            "n_samples": self.n_samples,
            "accuracy": round(self.accuracy, 4),
            "precision_weighted": round(self.precision_weighted, 4),
            "recall_weighted": round(self.recall_weighted, 4),
            "f1_weighted": round(self.f1_weighted, 4),
            "f1_macro": round(self.f1_macro, 4),
            "false_positive_rate": round(self.false_positive_rate, 4),
            "per_class": {
                cls: {k: round(v, 4) for k, v in metrics.items()}
                for cls, metrics in self.per_class.items()
            },
            "confusion_matrix": self.confusion,
            "latency_ms": round(self.latency_ms, 2),
            "thresholds": {
                "t_duplicate": self.t_duplicate,
                "t_modified": self.t_modified,
            },
        }


def compute_metrics(
    y_true: list[str],
    y_pred: list[str],
    classifier_mode: str,
    t_duplicate: float,
    t_modified: float,
    latency_ms: float = 0.0,
) -> EvalMetrics:
    """
    Compute full evaluation metrics given true and predicted labels.

    Args:
        y_true:          Ground-truth labels
        y_pred:          Predicted labels
        classifier_mode: "baseline" or "adaptive"
        t_duplicate:     Threshold used for duplicate
        t_modified:      Threshold used for modified
        latency_ms:      Total inference time in milliseconds

    Returns:
        EvalMetrics with all computed values
    """
    labels_present = sorted(set(y_true) | set(y_pred))

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(y_true, y_pred, labels=CLASSES, average="weighted", zero_division=0)
    recall = recall_score(y_true, y_pred, labels=CLASSES, average="weighted", zero_division=0)
    f1_w = f1_score(y_true, y_pred, labels=CLASSES, average="weighted", zero_division=0)
    f1_m = f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)

    # False Positive Rate: FP / (FP + TN), macro-averaged across classes
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    fpr_per_class = []
    for i in range(len(CLASSES)):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        denom = fp + tn
        fpr_per_class.append(fp / denom if denom > 0 else 0.0)
    fpr_macro = float(np.mean(fpr_per_class))

    # Per-class breakdown
    report = classification_report(
        y_true, y_pred, labels=CLASSES, output_dict=True, zero_division=0
    )
    per_class: dict[str, dict[str, float]] = {}
    for cls in CLASSES:
        if cls in report:
            per_class[cls] = {
                "precision": report[cls]["precision"],
                "recall": report[cls]["recall"],
                "f1": report[cls]["f1-score"],
                "support": report[cls]["support"],
            }

    return EvalMetrics(
        accuracy=accuracy,
        precision_weighted=precision,
        recall_weighted=recall,
        f1_weighted=f1_w,
        f1_macro=f1_m,
        false_positive_rate=fpr_macro,
        per_class=per_class,
        confusion=cm.tolist(),
        n_samples=len(y_true),
        latency_ms=latency_ms,
        classifier_mode=classifier_mode,
        t_duplicate=t_duplicate,
        t_modified=t_modified,
    )

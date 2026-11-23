"""Model evaluation and decision threshold tuning.

Provides comprehensive metrics suited for severely imbalanced predictive
maintenance tasks:
  - PR-AUC (Precision-Recall Area Under Curve / Average Precision)
  - ROC-AUC
  - Precision, Recall, F1 score
  - Confusion matrix (TP, FP, TN, FN)
  - Threshold tuning to balance false alarms vs missed failures
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvaluationMetrics:
    """Detailed performance metrics for a classification model."""

    model_name: str
    threshold: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "threshold": round(self.threshold, 4),
            "accuracy": round(self.accuracy, 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "roc_auc": round(self.roc_auc, 4),
            "pr_auc": round(self.pr_auc, 4),
            "tp": self.true_positives,
            "fp": self.false_positives,
            "tn": self.true_negatives,
            "fn": self.false_negatives,
        }


def get_probabilities(model: Any, X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Extract positive class probabilities from any scikit-learn compatible model."""
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
        return probs[:, 1]
    raise ValueError(f"Model {type(model)} does not support predict_proba.")


def evaluate_model(
    model: Any,
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    model_name: str = "Model",
    threshold: float = 0.5,
) -> EvaluationMetrics:
    """Evaluate a trained model against ground truth labels."""
    y_true = np.asarray(y)
    y_prob = get_probabilities(model, X)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    acc = float((tp + tn) / len(y_true))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    pr_auc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0

    metrics = EvaluationMetrics(
        model_name=model_name,
        threshold=threshold,
        accuracy=acc,
        precision=prec,
        recall=rec,
        f1=f1,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        true_positives=int(tp),
        false_positives=int(fp),
        true_negatives=int(tn),
        false_negatives=int(fn),
    )
    return metrics


def tune_threshold(
    model: Any,
    X_val: pd.DataFrame | np.ndarray,
    y_val: pd.Series | np.ndarray,
    metric: str = "f1",
) -> tuple[float, float]:
    """Find the optimal probability threshold that maximizes F1 score on validation data.

    Returns
    -------
    optimal_threshold : float
    best_score : float
    """
    y_true = np.asarray(y_val)
    y_prob = get_probabilities(model, X_val)

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)

    # Avoid division by zero
    f1_scores = np.where(
        (precisions + recalls) > 0,
        2 * (precisions * recalls) / (precisions + recalls),
        0.0,
    )

    # precision_recall_curve returns thresholds with length len(precisions)-1
    if len(thresholds) > 0:
        best_idx = int(np.argmax(f1_scores[:-1]))
        optimal_threshold = float(thresholds[best_idx])
        best_f1 = float(f1_scores[best_idx])
    else:
        optimal_threshold = 0.5
        best_f1 = 0.0

    logger.info("Threshold tuned: optimal=%.4f (Validation %s=%.4f)", optimal_threshold, metric.upper(), best_f1)
    return optimal_threshold, best_f1


def compare_models(
    models: dict[str, Any],
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    thresholds: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Evaluate and compare multiple candidate models in a summary DataFrame."""
    rows = []
    thresholds = thresholds or {}

    for name, model in models.items():
        thresh = thresholds.get(name, 0.5)
        metrics = evaluate_model(model, X, y, model_name=name, threshold=thresh)
        rows.append(metrics.to_dict())

    df_comparison = pd.DataFrame(rows).sort_values(by="pr_auc", ascending=False).reset_index(drop=True)
    return df_comparison

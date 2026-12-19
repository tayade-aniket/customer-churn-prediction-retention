"""Evaluation metrics, calibration diagnostics, threshold tuning, and risk segmentation."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from app.config import RISK_HIGH_THRESHOLD, RISK_MEDIUM_THRESHOLD


def classify_risk(
    probability: float,
    medium_threshold: float = RISK_MEDIUM_THRESHOLD,
    high_threshold: float = RISK_HIGH_THRESHOLD,
) -> str:
    """Map a churn probability estimate to a configurable risk tier.

    Risk tiers support triage and investigation — they are NOT guarantees
    that a customer will churn or stay.
    """
    if not (0.0 <= medium_threshold < high_threshold <= 1.0):
        raise ValueError(
            "Risk thresholds must satisfy 0.0 <= medium_threshold < high_threshold <= 1.0."
        )
    if probability >= high_threshold:
        return "High"
    if probability >= medium_threshold:
        return "Medium"
    return "Low"


def classify_risk_batch(
    probabilities: Iterable[float],
    medium_threshold: float = RISK_MEDIUM_THRESHOLD,
    high_threshold: float = RISK_HIGH_THRESHOLD,
) -> List[str]:
    """Vector-friendly batch wrapper around `classify_risk`."""
    return [
        classify_risk(float(p), medium_threshold=medium_threshold, high_threshold=high_threshold)
        for p in probabilities
    ]


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute comprehensive binary classification and probability quality metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "classification_report": classification_report(
            y_true,
            y_pred,
            target_names=["No Churn", "Churn"],
            output_dict=True,
            zero_division=0,
        ),
    }


def evaluate_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Optional[Iterable[float]] = None,
) -> pd.DataFrame:
    """Compare precision, recall, F1, false positives, and false negatives across thresholds."""
    if thresholds is None:
        thresholds = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]

    rows: List[Dict[str, Any]] = []
    for thr in thresholds:
        m = compute_classification_metrics(y_true, y_prob, threshold=float(thr))
        cm = m["confusion_matrix"]
        total = cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"]
        predicted_positive = cm["tp"] + cm["fp"]
        rows.append(
            {
                "threshold": m["threshold"],
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "tp": cm["tp"],
                "fp": cm["fp"],
                "fn": cm["fn"],
                "tn": cm["tn"],
                "flagged_customers": predicted_positive,
                "flagged_pct": round(100.0 * predicted_positive / total, 2) if total else 0.0,
            }
        )
    return pd.DataFrame(rows)


def compute_calibration_data(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute reliability diagram bins and Brier score."""
    prob_true, prob_pred = calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy="quantile"
    )
    brier = float(brier_score_loss(y_true, y_prob))
    return {
        "brier_score": round(brier, 4),
        "n_bins": n_bins,
        "mean_predicted_probability": [round(float(x), 4) for x in prob_pred],
        "fraction_of_positives": [round(float(x), 4) for x in prob_true],
    }

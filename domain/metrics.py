"""
Evaluation Metrics for Anomaly Detection.

Computes threshold-independent (AUCROC, AUCPR) and threshold-dependent
metrics (Accuracy, MCC, F1, Precision, Recall) in standard decimal format.
"""

from __future__ import annotations
from typing import Optional, Union
import numpy as np
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    accuracy_score, matthews_corrcoef,
    f1_score, precision_score, recall_score
)


def compute_metrics(
    y_true: np.ndarray,
    y_predict_or_scores: np.ndarray,
    y_scores: Optional[np.ndarray] = None
) -> dict[str, float]:
    """
    Compute comprehensive anomaly detection evaluation metrics.

    Parameters
    ----------
    y_true : ndarray of shape (n_samples,)
        Ground truth binary labels (0 = inlier, 1 = outlier).
    y_predict_or_scores : ndarray of shape (n_samples,) or (n_samples, 2)
        Either predicted binary labels or continuous anomaly scores (if 2 arguments passed).
    y_scores : ndarray of shape (n_samples, 2) or (n_samples,), optional
        Continuous anomaly confidence/scores.

    Returns
    -------
    metrics : dict[str, float]
        Dictionary containing aucroc, aucpr, accuracy, mcc, f1_score, precision, recall.
    """
    y_true = np.asarray(y_true).ravel()

    if y_scores is None:
        # Called with (y_true, y_scores)
        raw_scores = np.asarray(y_predict_or_scores)
        if raw_scores.ndim == 2 and raw_scores.shape[1] >= 2:
            anomaly_scores = raw_scores[:, 1].ravel()
        else:
            anomaly_scores = raw_scores.ravel()
        # Derive binary prediction via threshold at 0.5 or median
        y_predict = (anomaly_scores >= 0.5).astype(int)
    else:
        # Called with (y_true, y_predict, y_scores)
        y_predict = np.asarray(y_predict_or_scores).ravel()
        raw_scores = np.asarray(y_scores)
        if raw_scores.ndim == 2 and raw_scores.shape[1] >= 2:
            anomaly_scores = raw_scores[:, 1].ravel()
        else:
            anomaly_scores = raw_scores.ravel()

    # Guard against single-class ground truth
    n_classes = len(np.unique(y_true))
    if n_classes < 2:
        return {
            "aucroc": 0.5,
            "aucpr": 0.0,
            "accuracy": float(accuracy_score(y_true, y_predict)),
            "mcc": 0.0,
            "f1_score": 0.0,
            "precision": 0.0,
            "recall": 0.0,
        }

    try:
        aucroc = float(roc_auc_score(y_true, anomaly_scores))
    except ValueError:
        aucroc = 0.5

    try:
        aucpr = float(average_precision_score(y_true, anomaly_scores))
    except ValueError:
        aucpr = 0.0

    acc = float(accuracy_score(y_true, y_predict))

    try:
        mcc = float(matthews_corrcoef(y_true, y_predict))
    except ValueError:
        mcc = 0.0

    f1 = float(f1_score(y_true, y_predict, zero_division=0))
    prec = float(precision_score(y_true, y_predict, zero_division=0))
    rec = float(recall_score(y_true, y_predict, zero_division=0))

    return {
        "aucroc": round(aucroc, 4),
        "aucpr": round(aucpr, 4),
        "accuracy": round(acc, 4),
        "mcc": round(mcc, 4),
        "f1_score": round(f1, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
    }

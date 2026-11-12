"""
Evaluation Metrics Module for SFF-AD.

This module provides standard performance validation metrics for anomaly detection
including classification accuracy, Matthew's Correlation Coefficient (MCC), F1-score,
precision, recall, and probabilistic Area Under the Receiver Operating Characteristic
curve (AUC-ROC) / Area Under the Precision-Recall curve (AUC-PR).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_scores: np.ndarray | None = None,
    y_probabilities: np.ndarray | None = None
) -> list[float | None]:
    """
    Evaluate binary classification and probabilistic anomaly detection metrics.

    Parameters
    ----------
    y_true : ndarray of shape (n_samples,)
        True binary class labels (1 for outliers, 0 for normal).
    y_pred : ndarray of shape (n_samples,)
        Predicted binary class labels (1 for outliers, 0 for normal).
    y_scores : ndarray of shape (n_samples,), optional
        Continuous anomaly score values where higher denotes outlier likelihood.
    y_probabilities : ndarray of shape (n_samples, 2) or (n_samples,), optional
        Predicted class probability arrays. If 2D, column 1 denotes the outlier probability.

    Returns
    -------
    metrics : list of float or None
        A structured list of computed metric values:
        [AUCROC (%), AUCPR (%), Accuracy (%), MCC, F1-score, Precision, Recall].
        Accuracy, AUCROC, and AUCPR are scaled by 100 for percent representation.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    # Compute binary classification metrics
    mcc = float(matthews_corrcoef(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    accuracy = float(accuracy_score(y_true, y_pred))

    # Reconcile soft prediction values (scores or probabilities) for curves
    soft_predictions = None
    if y_probabilities is not None:
        y_probabilities = np.asarray(y_probabilities, dtype=np.float64)
        if y_probabilities.ndim == 2 and y_probabilities.shape[1] > 1:
            soft_predictions = y_probabilities[:, 1]
        else:
            soft_predictions = y_probabilities.flatten()
    elif y_scores is not None:
        soft_predictions = np.asarray(y_scores, dtype=np.float64).flatten()

    auc_roc: float | None = None
    auc_pr: float | None = None

    if soft_predictions is not None:
        try:
            auc_roc = float(roc_auc_score(y_true, soft_predictions))
            auc_pr = float(average_precision_score(y_true, soft_predictions))
        except Exception:
            # Handle potential exceptions when only one class is present in true labels
            pass

    # Scale percentage metrics
    auc_roc_val = auc_roc * 100.0 if auc_roc is not None else None
    auc_pr_val = auc_pr * 100.0 if auc_pr is not None else None
    accuracy_val = accuracy * 100.0

    print("..............................Evaluation Metrics...............................")
    print(f"AUCROC: {f'{auc_roc_val:.4f}' if auc_roc_val is not None else 'N/A'}")
    print(f"AUCPR: {f'{auc_pr_val:.4f}' if auc_pr_val is not None else 'N/A'}")
    print(f"Accuracy: {accuracy_val:.2f}%")
    print(f"MCC: {mcc:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")

    return [auc_roc_val, auc_pr_val, accuracy_val, mcc, f1, precision, recall]

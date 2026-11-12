"""Normalized AD evaluation metrics adapter implementing Domain MetricEvaluatorPort."""

from __future__ import annotations

from typing import Any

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

from src.domain.entities.experiment_results import EvaluationMetrics
from src.shared_helpers.quantile_calibration import classify_by_threshold


def _clamp_unit(value: float) -> float:
    return min(max(float(value), 0.0), 1.0)


def _clamp_mcc(value: float) -> float:
    return min(max(float(value), -1.0), 1.0)


class SklearnMetricEvaluator:
    """Computes AUCROC, AUCPR, Accuracy, F1, Precision, Recall in [0, 1] and MCC in [-1, 1]."""

    def evaluate(
        self,
        y_true: Any,
        scores: Any,
        *,
        threshold: float,
    ) -> EvaluationMetrics:
        y_arr = np.asarray(y_true, dtype=np.int64).ravel()
        score_arr = np.nan_to_num(
            np.asarray(scores, dtype=np.float64).ravel(),
            nan=0.0,
            posinf=np.finfo(np.float64).max,
            neginf=0.0,
        )
        if len(y_arr) != len(score_arr):
            raise ValueError(
                f"Mismatched prediction length: y_true={len(y_arr)}, scores={len(score_arr)}."
            )

        y_pred = classify_by_threshold(score_arr, threshold)

        aucroc: float | None = None
        aucpr: float | None = None
        if len(np.unique(y_arr)) >= 2:
            aucroc = _clamp_unit(roc_auc_score(y_arr, score_arr))
            aucpr = _clamp_unit(average_precision_score(y_arr, score_arr))

        accuracy = _clamp_unit(accuracy_score(y_arr, y_pred))
        mcc = _clamp_mcc(matthews_corrcoef(y_arr, y_pred))
        f1 = _clamp_unit(f1_score(y_arr, y_pred, zero_division=0))
        precision = _clamp_unit(precision_score(y_arr, y_pred, zero_division=0))
        recall = _clamp_unit(recall_score(y_arr, y_pred, zero_division=0))

        return EvaluationMetrics(
            aucroc=aucroc,
            aucpr=aucpr,
            accuracy=accuracy,
            mcc=mcc,
            f1=f1,
            precision=precision,
            recall=recall,
        )

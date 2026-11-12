"""Stateless unified (1 - nu) quantile threshold calibration helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def compute_quantile_threshold(train_scores: Sequence[float] | Any, calibration_nu: float) -> float:
    """Compute nominal (1 - nu) quantile threshold on normal training outlier scores."""
    if not (0.0 < calibration_nu < 1.0):
        raise ValueError(f"calibration_nu must lie strictly in (0, 1), got {calibration_nu!r}.")
    scores = np.asarray(train_scores, dtype=np.float64).ravel()
    if scores.size == 0:
        raise ValueError("train_scores must not be empty when calibrating quantile threshold.")
    scores = np.nan_to_num(scores, nan=0.0, posinf=np.finfo(np.float64).max, neginf=0.0)
    return float(np.quantile(scores, 1.0 - float(calibration_nu)))


def classify_by_threshold(scores: Sequence[float] | Any, threshold: float) -> np.ndarray:
    """Classify 1D outlier scores into binary predictions (1=outlier, 0=inlier)."""
    score_arr = np.asarray(scores, dtype=np.float64).ravel()
    return (score_arr > float(threshold)).astype(np.int64)

"""Unit tests for stateless quantile calibration and statistical ranking helpers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.shared_helpers.quantile_calibration import classify_by_threshold, compute_quantile_threshold
from src.shared_helpers.stats_math import (
    compute_average_ranks,
    compute_friedman_test,
    compute_holm_wilcoxon,
    compute_nemenyi_cd,
)


def test_quantile_calibration_and_threshold_classification() -> None:
    scores = np.linspace(0.0, 1.0, 101)
    tau = compute_quantile_threshold(scores, calibration_nu=0.1)
    assert tau == pytest.approx(0.9)

    preds = classify_by_threshold([0.5, 0.9, 0.95], tau)
    assert preds.tolist() == [0, 0, 1]

    with pytest.raises(ValueError, match="calibration_nu"):
        compute_quantile_threshold(scores, 0.0)
    with pytest.raises(ValueError, match="empty"):
        compute_quantile_threshold([], 0.1)


def test_friedman_nemenyi_ranks_and_holm_wilcoxon() -> None:
    # SFF_OD consistently ranks 1st across 8 datasets vs KNN (2nd) and IForest (3rd)
    score_matrix = {
        f"ds_{i}": {
            "SFF_OD": 0.85 + 0.01 * i,
            "KNN": 0.72 + 0.01 * i,
            "IForest": 0.58 + 0.01 * i,
        }
        for i in range(8)
    }
    ranks = compute_average_ranks(score_matrix, higher_is_better=True)
    assert ranks["SFF_OD"] == pytest.approx(1.0)
    assert ranks["KNN"] == pytest.approx(2.0)
    assert ranks["IForest"] == pytest.approx(3.0)

    stat, pval = compute_friedman_test(score_matrix)
    assert stat is not None and pval is not None
    assert pval < 0.01

    cd = compute_nemenyi_cd(n_models=3, n_datasets=8, alpha=0.05)
    assert cd is not None
    expected_cd = 2.344 * math.sqrt((3 * 4) / (6.0 * 8))
    assert cd == pytest.approx(expected_cd)

    pairwise = compute_holm_wilcoxon(score_matrix, reference_model="SFF_OD", alpha=0.05)
    assert len(pairwise) == 2
    for row in pairwise:
        assert row["wins"] == 8
        assert row["losses"] == 0
        assert row["significant_holm"] is True

"""Unit tests for Domain experiment result value objects and protocol invariants."""

from __future__ import annotations

import pytest

from src.domain.entities.experiment_results import (
    DataFold,
    EvaluationMetrics,
    LoadedDataset,
    RQ1UnitResult,
    UnitResourceMetrics,
)


def test_evaluation_metrics_enforce_normalized_ranges() -> None:
    ok = EvaluationMetrics(
        aucroc=0.92,
        aucpr=0.68,
        accuracy=0.95,
        mcc=-0.25,
        f1=0.61,
        precision=0.70,
        recall=0.54,
    )
    assert ok.aucpr == pytest.approx(0.68)
    assert ok.mcc == pytest.approx(-0.25)

    with pytest.raises(ValueError, match="aucpr"):
        EvaluationMetrics(aucroc=0.9, aucpr=68.0, accuracy=0.9, mcc=0.5, f1=0.5, precision=0.5, recall=0.5)

    with pytest.raises(ValueError, match="mcc"):
        EvaluationMetrics(aucroc=0.9, aucpr=0.6, accuracy=0.9, mcc=-1.5, f1=0.5, precision=0.5, recall=0.5)


def test_loaded_dataset_data_fold_and_unit_result_validation() -> None:
    ds = LoadedDataset(name="14_glass", subdir="Classical", X=[[1.0]], y=[0], n_samples=1, n_features=1, outlier_count=0)
    assert ds.name == "14_glass"

    with pytest.raises(ValueError, match="outlier_count"):
        LoadedDataset(name="bad", subdir="Classical", X=[], y=[], n_samples=2, n_features=1, outlier_count=5)

    with pytest.raises(ValueError, match="fold_index"):
        DataFold(fold_index=0, X_train=[], y_train=[], X_test=[], y_test=[])

    with pytest.raises(ValueError, match="non-negative"):
        UnitResourceMetrics(time_train=-0.1, time_test=0.1, time_total=0.0, peak_memory_mb=10.0, memory_delta_mb=0.0)

    with pytest.raises(ValueError, match="status"):
        RQ1UnitResult(
            run_id="r1",
            dataset_name="14_glass",
            model_name="SFF_OD",
            model_family="spectral",
            deterministic=True,
            fold_index=1,
            seed=42,
            status="UNKNOWN",
        )

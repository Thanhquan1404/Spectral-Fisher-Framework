"""Unit tests for Domain RQ2 experiment result value objects and protocol invariants."""

from __future__ import annotations

import pytest

from src.domain.entities.experiment_results import (
    EvaluationMetrics,
    RQ2DegradationSummary,
    RQ2NoiseLevelSummary,
    RQ2RunSummary,
    RQ2UnitResult,
    UnitResourceMetrics,
)
from src.domain.ports.experiment_ports import NoiseInjectorPort


def test_rq2_unit_result_invariants() -> None:
    ok = RQ2UnitResult(
        run_id="20261123_120000",
        dataset_name="14_glass",
        model_name="SFF_OD",
        model_family="spectral",
        deterministic=True,
        stressor="irrelevant_features",
        noise_level=0.10,
        fold_index=1,
        seed=42,
        metrics=EvaluationMetrics(
            aucroc=0.91,
            aucpr=0.65,
            accuracy=0.92,
            mcc=0.55,
            f1=0.62,
            precision=0.70,
            recall=0.56,
        ),
        resources=UnitResourceMetrics(
            time_train=0.1,
            time_test=0.02,
            time_total=0.12,
            peak_memory_mb=120.0,
            memory_delta_mb=5.0,
        ),
        status="OK",
    )
    assert ok.stressor == "irrelevant_features"
    assert ok.noise_level == pytest.approx(0.10)

    with pytest.raises(ValueError, match="status"):
        RQ2UnitResult(
            run_id="r1",
            dataset_name="14_glass",
            model_name="SFF_OD",
            model_family="spectral",
            deterministic=True,
            stressor="irrelevant_features",
            noise_level=0.10,
            fold_index=1,
            seed=42,
            status="INVALID",
        )

    with pytest.raises(ValueError, match="fold_index"):
        RQ2UnitResult(
            run_id="r1",
            dataset_name="14_glass",
            model_name="SFF_OD",
            model_family="spectral",
            deterministic=True,
            stressor="irrelevant_features",
            noise_level=0.10,
            fold_index=0,
            seed=42,
        )

    with pytest.raises(ValueError, match="stressor"):
        RQ2UnitResult(
            run_id="r1",
            dataset_name="14_glass",
            model_name="SFF_OD",
            model_family="spectral",
            deterministic=True,
            stressor="",
            noise_level=0.10,
            fold_index=1,
            seed=42,
        )

    with pytest.raises(ValueError, match="noise_level"):
        RQ2UnitResult(
            run_id="r1",
            dataset_name="14_glass",
            model_name="SFF_OD",
            model_family="spectral",
            deterministic=True,
            stressor="irrelevant_features",
            noise_level=-0.05,
            fold_index=1,
            seed=42,
        )


def test_rq2_summary_entities_and_noise_injector_protocol() -> None:
    summary = RQ2NoiseLevelSummary(
        model_name="SFF_OD",
        stressor="irrelevant_features",
        noise_level=0.25,
        n_datasets=19,
        n_units=95,
        aucroc_mean=0.893,
        aucroc_std=0.015,
        aucpr_mean=0.525,
        aucpr_std=0.021,
        accuracy_mean=0.91,
        accuracy_std=0.02,
        mcc_mean=0.50,
        mcc_std=0.03,
        f1_mean=0.58,
        f1_std=0.02,
        precision_mean=0.62,
        precision_std=0.03,
        recall_mean=0.55,
        recall_std=0.04,
        time_train_mean=0.45,
        time_test_mean=0.02,
        time_total_mean=0.47,
    )
    assert summary.n_datasets == 19
    assert summary.aucroc_mean == pytest.approx(0.893)

    degrad = RQ2DegradationSummary(
        model_name="SFF_OD",
        stressor="irrelevant_features",
        noise_level=0.50,
        delta_aucroc=-0.025,
        delta_aucpr=-0.054,
        delta_f1=-0.040,
        retention_rate_aucroc=0.972,
        retention_rate_aucpr=0.902,
    )
    assert degrad.delta_aucroc == pytest.approx(-0.025)

    run_summary = RQ2RunSummary(
        run_id="20261123_120000",
        rq_id="RQ2",
        preset_name="rq2_robustness",
        output_dir="outputs/RQ2/irrelevant_features",
        stressors=("irrelevant_features",),
        total_units=100,
        succeeded_units=100,
        failed_units=0,
        noise_summaries=(summary,),
        degradation_summaries=(degrad,),
    )
    assert run_summary.succeeded_units == 100

    # Runtime checkable protocol test
    class DummyInjector:
        def inject_irrelevant_features(self, X_train, X_test, *, noise_ratio, seed=42):
            return X_train, X_test, 0

        def inject_duplicated_anomalies(self, X_test, y_test, *, duplicate_factor):
            return X_test, y_test

        def inject_label_contamination(self, X_train, y_train, *, contamination_ratio, seed=42):
            return X_train, y_train

    assert isinstance(DummyInjector(), NoiseInjectorPort)

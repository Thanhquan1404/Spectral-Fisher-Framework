"""Domain unit tests for RQ3 synthetic generation and evaluation contracts."""

from __future__ import annotations

import pytest

from src.domain.entities.experiment_results import (
    EvaluationMetrics,
    RQ3ArchetypeSummary,
    RQ3RunSummary,
    RQ3UnitResult,
    SyntheticDatasetArtifact,
    SyntheticGenerationSpec,
    UnitResourceMetrics,
)
from src.domain.ports.experiment_ports import SyntheticGeneratorPort


def test_synthetic_generation_spec_validation() -> None:
    spec = SyntheticGenerationSpec()
    assert spec.archetypes == ("global", "cluster", "local", "dependency")
    assert spec.seed == 42
    assert spec.max_samples is None

    with pytest.raises(ValueError, match="archetypes"):
        SyntheticGenerationSpec(archetypes=())

    with pytest.raises(ValueError, match="Unsupported synthetic archetypes"):
        SyntheticGenerationSpec(archetypes=("global", "unknown"))

    with pytest.raises(ValueError, match="alpha_cluster"):
        SyntheticGenerationSpec(alpha_cluster=0.0)

    with pytest.raises(ValueError, match="max_samples"):
        SyntheticGenerationSpec(max_samples=5)


def test_rq3_unit_result_invariants() -> None:
    metrics = EvaluationMetrics(
        aucroc=0.91,
        aucpr=0.82,
        accuracy=0.88,
        mcc=0.60,
        f1=0.72,
        precision=0.75,
        recall=0.70,
    )
    resources = UnitResourceMetrics(
        time_train=0.1,
        time_test=0.02,
        time_total=0.12,
        peak_memory_mb=128.0,
        memory_delta_mb=4.0,
    )
    unit = RQ3UnitResult(
        run_id="rq3_test",
        dataset_name="14_glass",
        archetype="local",
        model_name="SFF_OD",
        model_family="spectral",
        deterministic=True,
        fold_index=1,
        seed=42,
        threshold=1.25,
        metrics=metrics,
        resources=resources,
    )
    assert unit.status == "OK"
    assert unit.archetype == "local"

    with pytest.raises(ValueError, match="archetype"):
        RQ3UnitResult(
            run_id="rq3_test",
            dataset_name="14_glass",
            archetype="invalid_type",
            model_name="SFF_OD",
            model_family="spectral",
            deterministic=True,
            fold_index=1,
            seed=42,
        )

    with pytest.raises(ValueError, match="fold_index"):
        RQ3UnitResult(
            run_id="rq3_test",
            dataset_name="14_glass",
            archetype="global",
            model_name="SFF_OD",
            model_family="spectral",
            deterministic=True,
            fold_index=0,
            seed=42,
        )


def test_rq3_summary_and_artifact_entities() -> None:
    art = SyntheticDatasetArtifact(
        dataset_name="14_glass",
        archetype="dependency",
        output_path="adbench/Synthetic_datasets/dependency_outliers_datasets/14_glass.npz",
        n_samples=214,
        n_features=7,
        n_normal=205,
        n_outliers=9,
        generator_method="gaussian_copula",
        seed=42,
    )
    assert art.n_normal + art.n_outliers == art.n_samples

    summary = RQ3ArchetypeSummary(
        model_name="SFF_OD",
        archetype="global",
        n_datasets=19,
        n_units=95,
        aucroc_mean=0.95,
        aucroc_std=0.02,
        aucpr_mean=0.88,
        aucpr_std=0.03,
        accuracy_mean=0.92,
        accuracy_std=0.02,
        mcc_mean=0.70,
        mcc_std=0.04,
        f1_mean=0.78,
        f1_std=0.03,
        precision_mean=0.80,
        precision_std=0.03,
        recall_mean=0.76,
        recall_std=0.04,
        time_train_mean=0.05,
        time_test_mean=0.01,
        time_total_mean=0.06,
    )
    run_sum = RQ3RunSummary(
        run_id="rq3_test",
        rq_id="RQ3",
        preset_name="paper_rq1_to_rq6",
        output_dir="outputs/RQ3/rq3_test",
        archetypes=("global",),
        total_units=95,
        succeeded_units=95,
        failed_units=0,
        archetype_summaries=(summary,),
    )
    assert run_sum.succeeded_units == 95
    assert isinstance(SyntheticGeneratorPort, type)

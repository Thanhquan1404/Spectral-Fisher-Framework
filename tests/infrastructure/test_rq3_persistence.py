"""Infrastructure tests for RQ3CheckpointStore and FileExperimentResultStore RQ3 persistence."""

from __future__ import annotations

from pathlib import Path

from src.application.services.fold_preparation import (
    aggregate_kfold_summaries,
    aggregate_rq3_archetype_summaries,
    aggregate_total_summaries,
    convert_rq3_to_rq1_units,
)
from src.domain.entities.experiment_results import (
    EvaluationMetrics,
    RQ3UnitResult,
    StatisticalTestReport,
    UnitResourceMetrics,
)
from src.domain.ports.experiment_ports import ResultPersistencePort
from src.infrastructure.persistence.experiment_result_store import FileExperimentResultStore
from src.infrastructure.persistence.rq3_checkpoint_store import RQ3CheckpointStore


def _make_unit(ds: str, arch: str, model: str, fold: int, seed: int) -> RQ3UnitResult:
    return RQ3UnitResult(
        run_id="rq3_test",
        dataset_name=ds,
        archetype=arch,
        model_name=model,
        model_family="spectral",
        deterministic=True,
        fold_index=fold,
        seed=seed,
        threshold=0.5,
        metrics=EvaluationMetrics(
            aucroc=0.90,
            aucpr=0.80,
            accuracy=0.85,
            mcc=0.60,
            f1=0.75,
            precision=0.78,
            recall=0.72,
        ),
        resources=UnitResourceMetrics(
            time_train=0.05,
            time_test=0.01,
            time_total=0.06,
            peak_memory_mb=100.0,
            memory_delta_mb=2.0,
        ),
        status="OK",
    )


def test_rq3_checkpoint_store_roundtrip(tmp_path: Path) -> None:
    ckpt = RQ3CheckpointStore(tmp_path / "checkpoints")
    u1 = _make_unit("14_glass", "global", "SFF_OD", 1, 42)
    u2 = _make_unit("14_glass", "global", "IForest", 1, 42)
    ckpt.record_unit(u1)
    ckpt.record_unit(u2)

    loaded = ckpt.load_completed_units("global")
    assert len(loaded) == 2
    assert ("14_glass", "SFF_OD", 1, 42) in loaded
    assert loaded[("14_glass", "SFF_OD", 1, 42)].metrics.aucpr == 0.80


def test_file_store_rq3_persistence_and_protocol(tmp_path: Path) -> None:
    store = FileExperimentResultStore()
    assert isinstance(store, ResultPersistencePort)

    units = [
        _make_unit("14_glass", "global", "SFF_OD", 1, 42),
        _make_unit("14_glass", "global", "IForest", 1, 42),
        _make_unit("14_glass", "cluster", "SFF_OD", 1, 42),
    ]
    global_units = [u for u in units if u.archetype == "global"]
    rq1_eq = convert_rq3_to_rq1_units(global_units)
    kfolds = aggregate_kfold_summaries(rq1_eq)
    totals = aggregate_total_summaries(rq1_eq)
    reports = [
        StatisticalTestReport(
            metric="aucpr",
            n_datasets=1,
            n_models=2,
            friedman_stat=1.0,
            friedman_p=0.31,
            nemenyi_cd=1.0,
            avg_ranks={"SFF_OD": 1.0, "IForest": 2.0},
        )
    ]

    arch_files = store.save_rq3_results(
        run_dir=str(tmp_path / "global"),
        archetype="global",
        setup_metadata={"rq_id": "RQ3", "archetype": "global"},
        unit_results=global_units,
        kfold_summaries=kfolds,
        total_summaries=totals,
        statistical_reports=reports,
    )
    assert Path(arch_files["global_folds_SFF_OD"]).is_file()
    assert Path(arch_files["global_total_summary"]).is_file()
    assert Path(arch_files["global_stat_json"]).is_file()

    arch_summaries = aggregate_rq3_archetype_summaries(units)
    cross_files = store.save_rq3_cross_archetype_summary(
        run_dir=str(tmp_path),
        setup_metadata={"rq_id": "RQ3"},
        archetype_summaries=arch_summaries,
    )
    assert Path(cross_files["cross_archetype_summary_csv"]).is_file()
    assert Path(cross_files["cross_archetype_ranking_csv"]).is_file()

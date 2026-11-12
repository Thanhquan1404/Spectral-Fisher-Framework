"""Unit tests for atomic JSON ProgressState persistence and recovery."""

from __future__ import annotations

from pathlib import Path

from src.domain.entities.observability import (
    DatasetComparisonSummary,
    ExecutionCursor,
    ExperimentSetupSummary,
    ModelMetricsSnapshot,
    ModelProgressSummary,
    ProgressCounters,
    ProgressState,
)
from src.infrastructure.persistence.progress_snapshot_store import JsonProgressSnapshotStore


def _sample_state(run_id: str = "run_test_01") -> ProgressState:
    setup = ExperimentSetupSummary(
        run_id=run_id,
        mode="BENCHMARK",
        preset_name="quick_smoke",
        rq_id="RQ1",
        scenario_name="rq1_effectiveness",
        scenario_highlights=("tests=['friedman']",),
        data_pool_name="classical_selected_19",
        total_datasets=2,
        dataset_names=("2_annthyroid", "14_glass"),
        max_samples=2000,
        model_names=("SFF_OD", "IForest"),
        model_devices={"SFF_OD": "cpu", "IForest": "cpu"},
        hardware_profile_name="cpu_only",
        hardware_device="cpu",
        n_splits=2,
        stochastic_seeds=(42,),
        calibration_nu=0.1,
        scaler="StandardScaler",
        output_dir="outputs/experiments",
        log_path="logs/run_test_01.log",
    )
    return ProgressState(
        run_id=run_id,
        status="RUNNING",
        started_at_iso="2026-11-12T08:00:00+00:00",
        updated_at_iso="2026-11-12T08:01:00+00:00",
        elapsed_sec=60.0,
        eta_sec=40.0,
        avg_unit_sec=5.0,
        setup=setup,
        cursor=ExecutionCursor(
            dataset_name="2_annthyroid",
            dataset_index=1,
            dataset_total=2,
            n_samples=2000,
            n_features=6,
            outlier_count=148,
            model_name="SFF_OD",
            model_index=1,
            model_total=2,
            model_family="spectral",
            model_device="cpu",
            fold_index=2,
            fold_total=2,
            seed=42,
            seed_index=1,
            seed_total=1,
            phase="FITTING",
            step_elapsed_sec=1.5,
        ),
        counters=ProgressCounters(
            total_units=4,
            completed_units=2,
            succeeded_units=2,
            failed_units=0,
            skipped_units=0,
        ),
        model_progress={
            "SFF_OD": ModelProgressSummary(
                model_name="SFF_OD",
                device="cpu",
                total_units=2,
                completed_units=1,
                succeeded_units=1,
                status="RUNNING",
            ),
            "IForest": ModelProgressSummary(
                model_name="IForest",
                device="cpu",
                total_units=2,
                completed_units=1,
                succeeded_units=1,
                status="RUNNING",
            ),
        },
        dataset_comparisons=(
            DatasetComparisonSummary(
                dataset_name="2_annthyroid",
                ranking_metric="aucpr",
                sff_od_metrics=ModelMetricsSnapshot(
                    aucpr=0.61,
                    aucroc=0.92,
                    accuracy=0.96,
                    mcc=0.51,
                    f1=0.55,
                    precision=0.60,
                    recall=0.51,
                    time_train=0.42,
                    time_test=0.08,
                    time_total=0.50,
                    peak_memory_mb=48.5,
                    memory_delta_mb=12.2,
                ),
                sff_od_units_done=1,
                best_baseline_name="IForest",
                best_baseline_metrics=ModelMetricsSnapshot(
                    aucpr=0.47,
                    aucroc=0.83,
                    accuracy=0.91,
                    mcc=0.38,
                    f1=0.41,
                    precision=0.44,
                    recall=0.39,
                    time_train=0.90,
                    time_test=0.15,
                    time_total=1.05,
                    peak_memory_mb=72.0,
                    memory_delta_mb=24.0,
                ),
                baselines_done=1,
                is_current=True,
            ),
        ),
    )


def test_atomic_round_trip_and_archive(tmp_path: Path) -> None:
    snapshot_path = tmp_path / "logs" / "progress_state.json"
    store = JsonProgressSnapshotStore(snapshot_path)

    assert store.read_snapshot() is None

    state = _sample_state()
    store.write_snapshot(state)

    loaded = store.read_snapshot()
    assert loaded == state

    archive_dir = tmp_path / "outputs" / "experiments" / state.run_id
    archived_path = Path(store.archive_snapshot(state, str(archive_dir)))
    assert archived_path.exists()
    assert JsonProgressSnapshotStore(archived_path).read_snapshot() == state


def test_read_snapshot_tolerates_corrupted_json(tmp_path: Path) -> None:
    snapshot_path = tmp_path / "progress_state.json"
    snapshot_path.write_text("{corrupted_partial_write", encoding="utf-8")

    store = JsonProgressSnapshotStore(snapshot_path)
    assert store.read_snapshot() is None

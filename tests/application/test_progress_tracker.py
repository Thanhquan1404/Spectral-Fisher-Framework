"""Unit tests for Application ProgressTracker using mocked ExternalMonitorPort."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.application.services.progress_tracker import (
    ProgressTracker,
    build_setup_summary_from_experiment,
    build_setup_summary_from_hpo,
)
from src.domain.entities.observability import ExperimentSetupSummary, LogEvent, ProgressState
from src.shared_helpers.config_loader import load_experiment_bundle, load_hpo_bundle

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"


class _SpyMonitor:
    def __init__(self) -> None:
        self.started: list[tuple[ExperimentSetupSummary, ProgressState]] = []
        self.events: list[LogEvent] = []
        self.updates: list[ProgressState] = []
        self.finished: list[ProgressState] = []

    def on_run_start(self, setup: ExperimentSetupSummary, initial_state: ProgressState) -> None:
        self.started.append((setup, initial_state))

    def emit_log(self, event: LogEvent) -> None:
        self.events.append(event)

    def update_progress(self, state: ProgressState) -> None:
        self.updates.append(state)

    def on_run_finish(self, final_state: ProgressState) -> None:
        self.finished.append(final_state)


def test_build_setup_summaries_from_experiment_and_hpo() -> None:
    bundle = load_experiment_bundle(
        config_root=CONFIGS_DIR,
        preset_config="experiment/quick_smoke.yaml",
        hardware_probe={"os_name": "Linux", "cuda_available": False, "mps_available": False},
    )
    summary = build_setup_summary_from_experiment(bundle, run_id="r_smoke", log_path="logs/r_smoke.log")
    assert summary.rq_id == "RQ1"
    assert summary.data_pool_name == "classical_selected_19"
    assert summary.total_datasets == 2
    assert summary.max_samples == 2000
    assert summary.model_devices["SFF_OD"] == "cpu"

    hpo_bundle = load_hpo_bundle(config_root=CONFIGS_DIR, hardware_profile="nvidia_cuda")
    hpo_summary = build_setup_summary_from_hpo(
        hpo_bundle,
        run_id="hpo_01",
        dataset_names=("2_annthyroid",),
        model_names=("SFF_OD", "DRLAD"),
    )
    assert hpo_summary.mode == "HPO_ISOLATED"
    assert hpo_summary.hardware_device == "cuda:0"
    assert hpo_summary.output_dir == "outputs/hpo"


def test_progress_tracker_tracks_success_failure_and_best_baseline() -> None:
    setup = ExperimentSetupSummary(
        run_id="test_run",
        data_pool_name="classical_selected_19",
        total_datasets=1,
        dataset_names=("2_annthyroid",),
        model_names=("SFF_OD", "IForest", "KNN"),
        model_devices={"SFF_OD": "cpu", "IForest": "cpu", "KNN": "cpu"},
        n_splits=1,
        stochastic_seeds=(42,),
    )
    monitor = _SpyMonitor()
    tracker = ProgressTracker(
        setup=setup,
        monitor=monitor,
        model_total_units={"SFF_OD": 1, "IForest": 2, "KNN": 1},
        comparison_metric="pr_auc",
    )

    tracker.start()
    assert len(monitor.started) == 1

    tracker.begin_dataset(
        dataset_name="2_annthyroid",
        dataset_index=1,
        n_samples=2000,
        n_features=6,
        outlier_count=148,
    )

    # IForest: 1 success, 1 failure
    tracker.begin_step(
        model_name="IForest",
        model_index=2,
        model_family="classical",
        fold_index=1,
        fold_total=2,
        seed=42,
        seed_index=1,
        seed_total=1,
    )
    tracker.record_unit_success(roc_auc=0.80, pr_auc=0.45, f1=0.40)

    tracker.begin_step(
        model_name="IForest",
        model_index=2,
        model_family="classical",
        fold_index=2,
        fold_total=2,
        seed=42,
        seed_index=1,
        seed_total=1,
    )
    tracker.record_unit_failure(error_message="Simulated failure")

    # KNN beats IForest on PR-AUC
    tracker.begin_step(
        model_name="KNN",
        model_index=3,
        model_family="classical",
        fold_index=1,
        fold_total=1,
        seed=42,
        seed_index=1,
        seed_total=1,
    )
    tracker.record_unit_success(
        aucroc=0.84,
        aucpr=0.52,
        mcc=0.45,
        f1=0.48,
        accuracy=0.93,
        time_train=0.60,
        time_test=0.10,
        peak_memory_mb=62.5,
    )

    # SFF_OD beats KNN across accuracy and efficiency metrics
    tracker.begin_step(
        model_name="SFF_OD",
        model_index=1,
        model_family="spectral",
        fold_index=1,
        fold_total=1,
        seed=42,
        seed_index=1,
        seed_total=1,
    )
    tracker.record_unit_success(
        aucroc=0.91,
        aucpr=0.63,
        mcc=0.54,
        f1=0.57,
        accuracy=0.96,
        time_train=0.25,
        time_test=0.05,
        peak_memory_mb=41.0,
    )

    final_state = tracker.finish(status="COMPLETED")
    assert len(monitor.finished) == 1
    assert final_state.counters.completed_units == 4
    assert final_state.counters.succeeded_units == 3
    assert final_state.counters.failed_units == 1
    assert final_state.counters.success_rate_pct == pytest.approx(75.0)
    assert final_state.model_progress["IForest"].status == "HAS_FAILURES"
    assert final_state.model_progress["IForest"].success_loading_pct == pytest.approx(50.0)
    assert final_state.model_progress["SFF_OD"].status == "DONE"
    assert final_state.model_progress["SFF_OD"].success_loading_pct == pytest.approx(100.0)

    assert len(final_state.dataset_comparisons) == 1
    cmp_row = final_state.dataset_comparisons[0]
    assert cmp_row.ranking_metric == "aucpr"
    assert cmp_row.best_baseline_name == "KNN"
    assert cmp_row.best_baseline_metrics is not None
    assert cmp_row.best_baseline_metrics.aucpr == pytest.approx(0.52)
    assert cmp_row.best_baseline_metrics.mcc == pytest.approx(0.45)
    assert cmp_row.best_baseline_metrics.time_total == pytest.approx(0.70)
    assert cmp_row.sff_od_metrics is not None
    assert cmp_row.sff_od_metrics.aucpr == pytest.approx(0.63)
    assert cmp_row.sff_od_metrics.peak_memory_mb == pytest.approx(41.0)
    assert cmp_row.primary_delta == pytest.approx(0.11)


def test_progress_tracker_ranks_lower_is_better_for_time_total() -> None:
    monitor = _SpyMonitor()
    tracker = ProgressTracker(
        setup=ExperimentSetupSummary(
            run_id="run_time_rank",
            rq_id="RQ4",
            scenario_name="Runtime ranking",
            mode="smoke",
            model_names=("SFF_OD", "IForest", "KNN"),
            total_datasets=1,
        ),
        monitor=monitor,
        total_units=3,
        ranking_metric="time_total",
    )
    tracker.start()
    tracker.begin_dataset(
        dataset_name="14_glass",
        dataset_index=1,
        n_samples=214,
        n_features=9,
        outlier_count=9,
    )
    # Slow but accurate KNN
    tracker.begin_step(model_name="KNN", model_index=2, model_family="classical", fold_index=1, fold_total=1, seed=42, seed_index=1, seed_total=1)
    tracker.record_unit_success(aucpr=0.70, time_total=1.50)
    # Faster IForest should win when ranking by time_total (lower is better)
    tracker.begin_step(model_name="IForest", model_index=1, model_family="classical", fold_index=1, fold_total=1, seed=42, seed_index=1, seed_total=1)
    tracker.record_unit_success(aucpr=0.45, time_total=0.25)
    # Fast SFF_OD
    tracker.begin_step(model_name="SFF_OD", model_index=0, model_family="spectral", fold_index=1, fold_total=1, seed=42, seed_index=1, seed_total=1)
    tracker.record_unit_success(aucpr=0.68, time_total=0.12)

    state = tracker.finish(status="COMPLETED")
    cmp_row = state.dataset_comparisons[0]
    assert cmp_row.ranking_metric == "time_total"
    assert cmp_row.best_baseline_name == "IForest"
    assert cmp_row.best_baseline_primary == pytest.approx(0.25)

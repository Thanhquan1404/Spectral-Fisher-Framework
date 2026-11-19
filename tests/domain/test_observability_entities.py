"""Unit tests for pure domain observability entities and invariants."""

from __future__ import annotations

import pytest

from src.domain.entities.observability import (
    DatasetComparisonSummary,
    ExecutionCursor,
    ExperimentSetupSummary,
    LogEvent,
    ModelProgressSummary,
    ProgressCounters,
    ProgressState,
)


def test_execution_cursor_outlier_ratio() -> None:
    empty_cursor = ExecutionCursor()
    assert empty_cursor.outlier_ratio_pct == 0.0

    cursor = ExecutionCursor(dataset_name="14_glass", n_samples=214, outlier_count=9)
    assert cursor.outlier_ratio_pct == pytest.approx(9 / 214 * 100.0)


def test_progress_counters_percentages_and_invariants() -> None:
    zero = ProgressCounters(total_units=0)
    assert zero.completion_pct == 0.0
    assert zero.success_rate_pct == 0.0
    assert zero.failure_rate_pct == 0.0
    assert zero.remaining_units == 0

    counters = ProgressCounters(
        total_units=100,
        completed_units=40,
        succeeded_units=36,
        failed_units=3,
        skipped_units=1,
    )
    assert counters.remaining_units == 60
    assert counters.completion_pct == pytest.approx(40.0)
    assert counters.success_rate_pct == pytest.approx(90.0)
    assert counters.failure_rate_pct == pytest.approx(7.5)

    with pytest.raises(ValueError, match="non-negative"):
        ProgressCounters(total_units=-1)

    with pytest.raises(ValueError, match="equal succeeded_units"):
        ProgressCounters(total_units=10, completed_units=5, succeeded_units=3)


def test_model_progress_summary_loading_bar_metrics() -> None:
    model = ModelProgressSummary(
        model_name="SFF_OD",
        device="cpu",
        total_units=10,
        completed_units=8,
        succeeded_units=6,
        failed_units=2,
        status="RUNNING",
    )
    assert model.completion_pct == pytest.approx(80.0)
    assert model.success_loading_pct == pytest.approx(60.0)
    assert model.success_rate_pct == pytest.approx(75.0)

    with pytest.raises(ValueError, match="status"):
        ModelProgressSummary(model_name="SFF_OD", status="UNKNOWN")

    with pytest.raises(ValueError, match="completed_units"):
        ModelProgressSummary(model_name="SFF_OD", total_units=5, completed_units=4, succeeded_units=2)


def test_dataset_comparison_summary_and_dashboard_configs() -> None:
    from src.domain.entities.observability import (
        DashboardComparisonConfig,
        DashboardConfig,
        ModelMetricsSnapshot,
    )

    pending = DatasetComparisonSummary(
        dataset_name="2_annthyroid",
        best_baseline_name="IForest",
        best_baseline_metrics=ModelMetricsSnapshot(aucpr=0.45),
    )
    assert pending.primary_delta is None

    ahead = DatasetComparisonSummary(
        dataset_name="2_annthyroid",
        ranking_metric="aucpr",
        sff_od_metrics=ModelMetricsSnapshot(aucroc=0.91, aucpr=0.62, mcc=0.53, f1=0.58, time_total=1.2, peak_memory_mb=64.0),
        best_baseline_name="IForest",
        best_baseline_metrics=ModelMetricsSnapshot(aucroc=0.84, aucpr=0.48, mcc=0.39, f1=0.44, time_total=2.1, peak_memory_mb=98.0),
    )
    assert ahead.sff_od_primary == pytest.approx(0.62)
    assert ahead.best_baseline_primary == pytest.approx(0.48)
    assert ahead.primary_delta == pytest.approx(0.14)

    with pytest.raises(ValueError, match="ranking_metric"):
        DatasetComparisonSummary(dataset_name="2_annthyroid", ranking_metric="unknown_metric")

    with pytest.raises(ValueError, match="visible_metrics"):
        DashboardComparisonConfig(visible_metrics=())

    with pytest.raises(ValueError, match="visible_metrics"):
        DashboardComparisonConfig(visible_metrics=("aucpr", "not_a_metric"))

    with pytest.raises(ValueError, match="max_datasets_shown"):
        DashboardComparisonConfig(max_datasets_shown=0)

    with pytest.raises(ValueError, match="refresh_hz"):
        DashboardConfig(refresh_hz=0.0)

    with pytest.raises(ValueError, match="stale_after_sec"):
        DashboardConfig(stale_after_sec=-1.0)


def test_progress_state_and_log_event_validation() -> None:
    state = ProgressState(
        run_id="run_001",
        status="RUNNING",
        setup=ExperimentSetupSummary(run_id="run_001"),
    )
    assert state.status == "RUNNING"

    with pytest.raises(ValueError, match="status"):
        ProgressState(run_id="run_001", status="BROKEN")

    event = LogEvent(
        timestamp_iso="2026-11-12T15:00:00Z",
        level="STAGE",
        category="DATA",
        message="Loaded dataset 14_glass",
        context={"n_samples": 214},
    )
    assert event.category == "DATA"

    with pytest.raises(ValueError, match="level"):
        LogEvent(timestamp_iso="2026-11-12T15:00:00Z", level="DEBUG_VERBOSE", category="DATA", message="x")


def test_hardware_telemetry_and_safety_exceptions() -> None:
    from src.domain.entities.hardware_exceptions import (
        HardwareSafetyException,
        MemoryPressureExceededException,
        ThermalThresholdExceededException,
    )
    from src.domain.entities.observability import HardwareTelemetry

    # Default valid telemetry
    telemetry = HardwareTelemetry(
        cpu_temperature_c=65.0,
        thermal_status="NORMAL",
        allocated_processors=2,
        policy_label="CRITICAL_MAX_2",
        system_ram_percent=75.0,
    )
    assert telemetry.cpu_temperature_c == 65.0
    assert telemetry.thermal_status == "NORMAL"
    assert telemetry.allocated_processors == 2
    assert telemetry.policy_label == "CRITICAL_MAX_2"

    # Validation errors
    with pytest.raises(ValueError, match="thermal_status"):
        HardwareTelemetry(thermal_status="OVERHEATED")

    with pytest.raises(ValueError, match="policy_label"):
        HardwareTelemetry(policy_label="INVALID_POLICY")

    with pytest.raises(ValueError, match="allocated_processors"):
        HardwareTelemetry(allocated_processors=0)

    with pytest.raises(ValueError, match="system_ram_percent"):
        HardwareTelemetry(system_ram_percent=105.0)

    # Exception hierarchy
    assert issubclass(MemoryPressureExceededException, HardwareSafetyException)
    assert issubclass(ThermalThresholdExceededException, HardwareSafetyException)

"""Unit tests for Channel 2 state reader, Rich dashboard panels, and both runnable scripts."""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console

from src.domain.entities.observability import (
    DashboardComparisonConfig,
    DashboardConfig,
    DashboardThemeConfig,
    DatasetComparisonSummary,
    ExecutionCursor,
    ExperimentSetupSummary,
    ModelMetricsSnapshot,
    ModelProgressSummary,
    ProgressCounters,
    ProgressState,
)
from src.external.dashboard.rich_dashboard import render_dashboard_frame
from src.external.dashboard.state_reader import DashboardStateReader
from src.infrastructure.persistence.progress_snapshot_store import JsonProgressSnapshotStore
from src.shared_helpers.dashboard_config_loader import load_dashboard_config

REPO_ROOT = Path(__file__).resolve().parents[2]


def _render_to_text(view, config: DashboardConfig | None = None) -> str:
    console = Console(record=True, width=140, force_terminal=True)
    console.print(render_dashboard_frame(view, config=config))
    return console.export_text()


def test_dashboard_waiting_stale_and_running_comparison_frames(tmp_path: Path) -> None:
    snap_path = tmp_path / "progress_state.json"
    store = JsonProgressSnapshotStore(snap_path)
    reader = DashboardStateReader(
        snapshot_store=store,
        snapshot_location=str(snap_path),
        stale_after_sec=10.0,
    )

    waiting_view = reader.read_view()
    assert waiting_view.lifecycle == "WAITING"
    waiting_text = _render_to_text(waiting_view)
    assert "WAITING FOR RUN" in waiting_text

    setup = ExperimentSetupSummary(
        run_id="dash_test_01",
        mode="BENCHMARK",
        preset_name="quick_smoke",
        rq_id="RQ1",
        scenario_name="rq1_effectiveness",
        data_pool_name="classical_selected_19",
        total_datasets=2,
        dataset_names=("2_annthyroid", "14_glass"),
        model_names=("SFF_OD", "IForest"),
        model_devices={"SFF_OD": "cpu", "IForest": "cpu"},
        hardware_profile_name="nvidia_cuda",
        hardware_device="cuda:0",
        amp_enabled=True,
        vram_limit_gb=8.0,
        n_splits=5,
        stochastic_seeds=(42,),
        calibration_nu=0.1,
        scaler="StandardScaler",
    )
    state = ProgressState(
        run_id="dash_test_01",
        status="RUNNING",
        started_at_iso="2026-11-12T08:00:00+00:00",
        updated_at_iso="2026-11-12T08:00:10+00:00",
        elapsed_sec=10.0,
        eta_sec=15.0,
        avg_unit_sec=2.5,
        setup=setup,
        cursor=ExecutionCursor(
            dataset_name="14_glass",
            dataset_index=2,
            dataset_total=2,
            n_samples=214,
            n_features=9,
            outlier_count=9,
            model_name="SFF_OD",
            model_index=1,
            model_total=2,
            model_family="spectral",
            model_device="cpu",
            fold_index=3,
            fold_total=5,
            seed=42,
            seed_index=1,
            seed_total=1,
            phase="FITTING",
            step_elapsed_sec=0.8,
        ),
        counters=ProgressCounters(total_units=10, completed_units=4, succeeded_units=4),
        model_progress={
            "SFF_OD": ModelProgressSummary(
                model_name="SFF_OD",
                device="cpu",
                total_units=5,
                completed_units=3,
                succeeded_units=3,
                status="RUNNING",
            ),
            "IForest": ModelProgressSummary(
                model_name="IForest",
                device="cpu",
                total_units=5,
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
                    aucpr=0.63,
                    aucroc=0.92,
                    mcc=0.54,
                    f1=0.58,
                    time_total=0.42,
                    peak_memory_mb=46.8,
                ),
                sff_od_units_done=5,
                best_baseline_name="IForest",
                best_baseline_metrics=ModelMetricsSnapshot(
                    aucpr=0.49,
                    aucroc=0.83,
                    mcc=0.41,
                    f1=0.45,
                    time_total=1.15,
                    peak_memory_mb=82.4,
                ),
                baselines_done=1,
                is_current=False,
            ),
        ),
    )
    store.write_snapshot(state)

    dash_cfg = load_dashboard_config(REPO_ROOT / "configs" / "external" / "dashboard.yaml")
    live_view = reader.read_view(now_utc=datetime(2026, 11, 12, 8, 0, 12, tzinfo=timezone.utc))
    assert live_view.lifecycle == "RUNNING"
    live_text = _render_to_text(live_view, config=dash_cfg)
    assert "Hardware Telemetry & Resource Health" in live_text
    assert "Processors" in live_text
    assert "CPU Thermal" in live_text
    assert "Memory RSS" in live_text
    assert "System RAM" in live_text
    assert "Overall Progress & Success Rate" in live_text
    assert "Happening Right Now" in live_text
    assert "Model Loading" in live_text
    assert "60.0% done-ok" in live_text
    assert "SFF_OD vs. Highest Baseline Comparison" in live_text
    assert "AUCPR" in live_text
    assert "AUCROC" in live_text
    assert "MCC" in live_text
    assert "Time" in live_text
    assert "RAM" in live_text
    assert "SFF_OD" in live_text
    assert "IForest" in live_text
    assert "63.0%" in live_text
    assert "49.0%" in live_text
    assert "0.540" in live_text
    assert "0.42s" in live_text
    assert "46.8MB" in live_text
    assert "2_annthyroid" in live_text
    assert "Recent Unit Outcomes" not in live_text

    stale_view = reader.read_view(now_utc=datetime(2026, 11, 12, 8, 1, 0, tzinfo=timezone.utc))
    assert stale_view.lifecycle == "STALE"
    assert "STALE" in _render_to_text(stale_view, config=dash_cfg)


def test_render_dashboard_frame_respects_custom_dashboard_config(tmp_path: Path) -> None:
    snap_path = tmp_path / "custom_state.json"
    store = JsonProgressSnapshotStore(snap_path)
    state = ProgressState(
        run_id="run_custom",
        status="RUNNING",
        updated_at_iso="2026-11-12T08:00:10Z",
        setup=ExperimentSetupSummary(run_id="run_custom", model_names=("SFF_OD", "KNN")),
        counters=ProgressCounters(total_units=2, completed_units=2, succeeded_units=2),
        dataset_comparisons=(
            DatasetComparisonSummary(
                dataset_name="1_ALOI",
                ranking_metric="aucroc",
                sff_od_metrics=ModelMetricsSnapshot(aucroc=0.91, mcc=0.52, time_total=0.40),
                best_baseline_name="KNN",
                best_baseline_metrics=ModelMetricsSnapshot(aucroc=0.82, mcc=0.39, time_total=0.90),
            ),
            DatasetComparisonSummary(
                dataset_name="14_glass",
                ranking_metric="aucroc",
                sff_od_metrics=ModelMetricsSnapshot(aucroc=0.88, mcc=0.48, time_total=0.31),
                best_baseline_name="KNN",
                best_baseline_metrics=ModelMetricsSnapshot(aucroc=0.80, mcc=0.35, time_total=0.65),
                is_current=True,
            ),
        ),
    )
    store.write_snapshot(state)
    reader = DashboardStateReader(snapshot_store=store, snapshot_location=str(snap_path), stale_after_sec=60.0)
    view = reader.read_view(now_utc=datetime(2026, 11, 12, 8, 0, 11, tzinfo=timezone.utc))

    custom_cfg = DashboardConfig(
        comparison_panel=DashboardComparisonConfig(
            title="Custom Metric View",
            ranking_metric="aucroc",
            visible_metrics=("aucroc", "mcc", "time_total"),
            score_as_percent=False,
            max_datasets_shown=1,
        ),
        theme=DashboardThemeConfig(borders={"comparison": "bright_magenta"}),
    )
    rendered = _render_to_text(view, config=custom_cfg)
    assert "Custom Metric View (ranked by AUCROC)" in rendered
    assert "Showing latest 1 of 2 datasets" in rendered
    assert "14_glass" in rendered
    assert "1_ALOI" not in rendered
    assert "0.880" in rendered
    assert "0.800" in rendered
    assert "Peak RAM" not in rendered


def test_dashboard_cli_executes_cleanly(tmp_path: Path) -> None:
    snap_path = tmp_path / "progress_state.json"
    now_iso = datetime.now(timezone.utc).isoformat()
    setup = ExperimentSetupSummary(
        run_id="dash_cli_01",
        mode="BENCHMARK",
        preset_name="quick_smoke",
        rq_id="RQ1",
        scenario_name="rq1_effectiveness",
        data_pool_name="classical_selected_19",
        total_datasets=1,
        dataset_names=("14_glass",),
        model_names=("SFF_OD", "IForest"),
        model_devices={"SFF_OD": "cpu", "IForest": "cpu"},
        hardware_profile_name="cpu_only",
        hardware_device="cpu",
        amp_enabled=False,
        vram_limit_gb=None,
        n_splits=2,
        stochastic_seeds=(42,),
        calibration_nu=0.1,
        scaler="StandardScaler",
    )
    state = ProgressState(
        run_id="dash_cli_01",
        status="COMPLETED",
        started_at_iso=now_iso,
        updated_at_iso=now_iso,
        elapsed_sec=2.0,
        eta_sec=0.0,
        avg_unit_sec=0.5,
        setup=setup,
        cursor=ExecutionCursor(
            dataset_name="14_glass",
            dataset_index=1,
            dataset_total=1,
            n_samples=214,
            n_features=9,
            outlier_count=9,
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
            phase="COMPLETED",
            step_elapsed_sec=0.2,
        ),
        counters=ProgressCounters(total_units=4, completed_units=4, succeeded_units=4),
        model_progress={
            "SFF_OD": ModelProgressSummary(
                model_name="SFF_OD",
                device="cpu",
                total_units=2,
                completed_units=2,
                succeeded_units=2,
                status="DONE",
            ),
            "IForest": ModelProgressSummary(
                model_name="IForest",
                device="cpu",
                total_units=2,
                completed_units=2,
                succeeded_units=2,
                status="DONE",
            ),
        },
        dataset_comparisons=(
            DatasetComparisonSummary(
                dataset_name="14_glass",
                ranking_metric="aucpr",
                sff_od_metrics=ModelMetricsSnapshot(
                    aucpr=0.63,
                    aucroc=0.92,
                    mcc=0.54,
                    f1=0.58,
                    time_total=0.42,
                    peak_memory_mb=46.8,
                ),
                sff_od_units_done=2,
                best_baseline_name="IForest",
                best_baseline_metrics=ModelMetricsSnapshot(
                    aucpr=0.49,
                    aucroc=0.83,
                    mcc=0.41,
                    f1=0.45,
                    time_total=1.15,
                    peak_memory_mb=82.4,
                ),
                baselines_done=1,
                is_current=False,
            ),
        ),
    )
    JsonProgressSnapshotStore(snap_path).write_snapshot(state)

    dash = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_dashboard.py"),
            "--dashboard-config",
            str(REPO_ROOT / "configs" / "external" / "dashboard.yaml"),
            "--snapshot",
            str(snap_path),
            "--once",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "COMPLETED" in dash.stdout
    assert "SFF_OD vs. Highest Baseline Comparison" in dash.stdout
    assert "Model Loading" in dash.stdout
    assert "AUCPR" in dash.stdout
    assert "RAM" in dash.stdout


def test_dashboard_realtime_hardware_tracking(tmp_path: Path) -> None:
    from src.domain.entities.observability import HardwareTelemetry

    class _MockHwTracker:
        def capture_telemetry(
            self,
            *,
            allocated_processors: int,
            policy_label: str,
            data_loading_rss_mb: float = 0.0,
            model_runtime_rss_mb: float = 0.0,
        ) -> HardwareTelemetry:
            return HardwareTelemetry(
                cpu_temperature_c=81.4,
                thermal_status="WARM",
                is_throttled=False,
                allocated_processors=allocated_processors,
                max_allowed_processors=2,
                policy_label=policy_label,
                cpu_percent=33.5,
                total_ram_gb=16.0,
                used_ram_gb=8.2,
                system_ram_percent=51.2,
                is_memory_critical=False,
                data_loading_rss_mb=data_loading_rss_mb,
                model_runtime_rss_mb=model_runtime_rss_mb,
            )

        def query_cpu_temperature(self) -> tuple[float | None, bool, str]:
            return 81.4, False, "WARM"

        def check_safety_tripwires(
            self, *, ram_limit_pct: float = 90.0, thermal_limit_c: float = 90.0
        ) -> None:
            pass

    snap_path = tmp_path / "progress_state.json"
    store = JsonProgressSnapshotStore(snap_path)
    hw_tracker = _MockHwTracker()
    reader = DashboardStateReader(
        snapshot_store=store,
        snapshot_location=str(snap_path),
        hardware_tracker=hw_tracker,
    )

    # 1. Waiting view with live hardware telemetry
    waiting_view = reader.read_view()
    assert waiting_view.lifecycle == "WAITING"
    assert waiting_view.live_hardware is not None
    assert waiting_view.live_hardware.cpu_temperature_c == 81.4
    waiting_text = _render_to_text(waiting_view)
    assert "Live Hardware" in waiting_text
    assert "81.4°C" in waiting_text

    # 2. Running view with live hardware telemetry
    setup = ExperimentSetupSummary(
        run_id="realtime_01",
        dataset_names=("14_glass",),
        model_names=("SFF_OD",),
    )
    state = ProgressState(
        run_id="realtime_01",
        status="RUNNING",
        setup=setup,
        hardware=HardwareTelemetry(
            allocated_processors=2,
            policy_label="CRITICAL_MAX_2",
            data_loading_rss_mb=12.0,
            model_runtime_rss_mb=45.0,
        ),
    )
    store.write_snapshot(state)

    live_view = reader.read_view()
    assert live_view.state is not None
    assert live_view.state.hardware.cpu_temperature_c == 81.4
    assert live_view.state.hardware.data_loading_rss_mb == 12.0
    live_text = _render_to_text(live_view)
    assert "[REALTIME]" in live_text
    assert "81.4°C" in live_text
    assert "+8.6°C" in live_text
    assert "Margin" in live_text

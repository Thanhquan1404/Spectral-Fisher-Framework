"""Unit tests for Channel 1 StructuredTerminalLogger and TwoChannelProgressMonitor."""

from __future__ import annotations

from pathlib import Path

from rich.console import Console

from src.domain.entities.observability import (
    ExperimentSetupSummary,
    LogEvent,
    ProgressCounters,
    ProgressState,
)
from src.external.logging.progress_monitor import TwoChannelProgressMonitor
from src.external.logging.structured_logger import StructuredTerminalLogger
from src.infrastructure.persistence.progress_snapshot_store import JsonProgressSnapshotStore


def test_structured_logger_writes_setup_events_and_clean_logfile(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "run_001.log"
    snapshot_path = tmp_path / "logs" / "progress_state.json"
    out_dir = tmp_path / "outputs" / "experiments"

    console = Console(record=True, width=120, force_terminal=True)
    logger = StructuredTerminalLogger(log_file_path=log_path, console=console)
    store = JsonProgressSnapshotStore(snapshot_path)
    monitor = TwoChannelProgressMonitor(logger=logger, snapshot_store=store, archive_on_finish=True)

    setup = ExperimentSetupSummary(
        run_id="run_001",
        mode="BENCHMARK",
        preset_name="quick_smoke",
        rq_id="RQ1",
        scenario_name="rq1_effectiveness",
        data_pool_name="classical_selected_19",
        total_datasets=2,
        dataset_names=("2_annthyroid", "14_glass"),
        model_names=("SFF_OD",),
        model_devices={"SFF_OD": "cpu"},
        output_dir=str(out_dir),
        log_path=str(log_path),
    )
    init_state = ProgressState(
        run_id="run_001",
        status="RUNNING",
        setup=setup,
        counters=ProgressCounters(total_units=2),
    )
    monitor.on_run_start(setup, init_state)
    monitor.emit_log(
        LogEvent(
            timestamp_iso="2026-11-12T15:10:00+00:00",
            level="SUCCESS",
            category="MODEL",
            message="Completed SFF_OD on 2_annthyroid",
            context={"AUCROC": "0.9120", "AUCPR": "0.6100"},
        )
    )
    final_state = ProgressState(
        run_id="run_001",
        status="COMPLETED",
        elapsed_sec=1.25,
        setup=setup,
        counters=ProgressCounters(total_units=2, completed_units=2, succeeded_units=2),
    )
    monitor.on_run_finish(final_state)

    stdout_text = console.export_text()
    assert "SFF-OD Resolved Experiment Setup" in stdout_text
    assert "classical_selected_19" in stdout_text
    assert "Completed SFF_OD on 2_annthyroid" in stdout_text
    assert "COMPLETED" in stdout_text

    file_text = log_path.read_text(encoding="utf-8")
    assert "\x1b[" not in file_text  # Clean uncolored plain text
    assert "SFF-OD RESOLVED EXPERIMENT SETUP" in file_text
    assert "AUCROC=0.9120" in file_text
    assert (out_dir / "run_001" / "progress_state.json").exists()

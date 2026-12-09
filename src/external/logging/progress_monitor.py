"""Composite ExternalMonitorPort adapter linking Terminal 1 logs and Channel 2 snapshots."""

from __future__ import annotations

from pathlib import Path

from src.domain.entities.observability import ExperimentSetupSummary, LogEvent, ProgressState
from src.domain.ports.observability_ports import ProgressSnapshotStorePort
from src.external.logging.structured_logger import StructuredTerminalLogger


class TwoChannelProgressMonitor:
    """Coordinates Channel 1 StructuredTerminalLogger and Channel 2 ProgressSnapshotStorePort."""

    def __init__(
        self,
        *,
        logger: StructuredTerminalLogger,
        snapshot_store: ProgressSnapshotStorePort,
        archive_on_finish: bool = True,
    ) -> None:
        self.logger = logger
        self.snapshot_store = snapshot_store
        self.archive_on_finish = archive_on_finish

    def on_run_start(self, setup: ExperimentSetupSummary, initial_state: ProgressState) -> None:
        """Print resolved setup banner in Terminal 1 and publish initial ProgressState."""
        self.logger.write_setup_banner(setup, initial_state.counters.total_units)
        self.snapshot_store.write_snapshot(initial_state)

    def emit_log(self, event: LogEvent) -> None:
        """Forward structured log event to Terminal 1 console and plain-text archive."""
        self.logger.log_event(event)

    def update_progress(self, state: ProgressState) -> None:
        """Publish updated ProgressState atomically for Terminal 2 Rich dashboard."""
        self.snapshot_store.write_snapshot(state)

    def on_run_finish(self, final_state: ProgressState) -> None:
        """Persist final snapshot, optionally archive run copy, and close logger."""
        self.snapshot_store.write_snapshot(final_state)
        if self.archive_on_finish and final_state.setup.output_dir:
            dest_dir = Path(final_state.setup.output_dir)
            if dest_dir.name != final_state.run_id:
                dest_dir = dest_dir / final_state.run_id
            self.snapshot_store.archive_snapshot(final_state, str(dest_dir))
        self.logger.write_finish_banner(final_state)
        self.logger.close()

"""Abstract domain ports for two-channel terminal observability and progress snapshots."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from src.domain.entities.observability import ExperimentSetupSummary, LogEvent, ProgressState


@runtime_checkable
class ProgressSnapshotStorePort(Protocol):
    """Port for atomic persistence and retrieval of shared ProgressState snapshots."""

    def write_snapshot(self, state: ProgressState) -> None:
        """Atomically persist the latest ProgressState snapshot."""

    def read_snapshot(self) -> ProgressState | None:
        """Read the latest valid ProgressState snapshot, or None when absent/unreadable."""

    def archive_snapshot(self, state: ProgressState, destination_dir: str) -> str:
        """Persist a final copy of ProgressState inside destination_dir and return its path."""


@runtime_checkable
class ExternalMonitorPort(Protocol):
    """Port connecting Application orchestrators to Channel 1 logs and Channel 2 state."""

    def on_run_start(self, setup: ExperimentSetupSummary, initial_state: ProgressState) -> None:
        """Announce resolved experiment/HPO configuration and initialize progress tracking."""

    def emit_log(self, event: LogEvent) -> None:
        """Emit a structured process log event to Channel 1."""

    def update_progress(self, state: ProgressState) -> None:
        """Publish an updated ProgressState snapshot for Channel 2 dashboard consumers."""

    def on_run_finish(self, final_state: ProgressState) -> None:
        """Flush final run summary to Channel 1 and persist/archive final state."""

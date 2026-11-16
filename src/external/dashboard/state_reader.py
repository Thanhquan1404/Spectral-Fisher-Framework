"""Channel 2 snapshot reader and heartbeat staleness detector."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from datetime import datetime, timezone

from src.domain.entities.observability import HardwareTelemetry, ProgressState
from src.domain.ports.hardware_telemetry_ports import HardwareTelemetryPort
from src.domain.ports.observability_ports import ProgressSnapshotStorePort


@dataclass(frozen=True)
class DashboardSnapshotView:
    """View wrapper passed to Rich dashboard renderer."""

    lifecycle: str
    state: ProgressState | None
    heartbeat_age_sec: float | None
    snapshot_location: str
    live_hardware: HardwareTelemetry | None = None


def _parse_iso_age_seconds(updated_at_iso: str, now_utc: datetime) -> float | None:
    if not updated_at_iso:
        return None
    try:
        parsed = datetime.fromisoformat(updated_at_iso.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return max((now_utc - parsed).total_seconds(), 0.0)
    except ValueError:
        return None


class DashboardStateReader:
    """Polls ProgressSnapshotStorePort and classifies WAITING / RUNNING / STALE / terminal state."""

    def __init__(
        self,
        *,
        snapshot_store: ProgressSnapshotStorePort,
        snapshot_location: str,
        stale_after_sec: float = 15.0,
        hardware_tracker: HardwareTelemetryPort | None = None,
    ) -> None:
        self.snapshot_store = snapshot_store
        self.snapshot_location = snapshot_location
        self.stale_after_sec = stale_after_sec
        self.hardware_tracker = hardware_tracker

    def read_view(self, *, now_utc: datetime | None = None) -> DashboardSnapshotView:
        """Read latest snapshot and classify current run lifecycle state."""
        state = self.snapshot_store.read_snapshot()
        live_hw: HardwareTelemetry | None = None
        if self.hardware_tracker is not None:
            if state is not None:
                hw = state.hardware
                live_hw = self.hardware_tracker.capture_telemetry(
                    allocated_processors=hw.allocated_processors,
                    policy_label=hw.policy_label,
                    data_loading_rss_mb=hw.data_loading_rss_mb,
                    model_runtime_rss_mb=hw.model_runtime_rss_mb,
                )
                state = dataclasses.replace(state, hardware=live_hw)
            else:
                live_hw = self.hardware_tracker.capture_telemetry(
                    allocated_processors=1,
                    policy_label="STANDARD_MAX_3",
                    data_loading_rss_mb=0.0,
                    model_runtime_rss_mb=0.0,
                )

        if state is None:
            return DashboardSnapshotView(
                lifecycle="WAITING",
                state=None,
                heartbeat_age_sec=None,
                snapshot_location=self.snapshot_location,
                live_hardware=live_hw,
            )

        current_time = now_utc if now_utc is not None else datetime.now(timezone.utc)
        age_sec = _parse_iso_age_seconds(state.updated_at_iso, current_time)
        lifecycle = state.status
        if (
            state.status in ("INITIALIZING", "RUNNING")
            and age_sec is not None
            and age_sec > self.stale_after_sec
        ):
            lifecycle = "STALE"

        return DashboardSnapshotView(
            lifecycle=lifecycle,
            state=state,
            heartbeat_age_sec=age_sec,
            snapshot_location=self.snapshot_location,
            live_hardware=live_hw,
        )

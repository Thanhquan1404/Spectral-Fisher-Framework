"""Domain port for querying real-time hardware telemetry and safety tripwires.

Zero external framework dependencies (standard library typing and Domain entities only).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from src.domain.entities.observability import HardwareTelemetry


@runtime_checkable
class HardwareTelemetryPort(Protocol):
    """Port measuring system hardware status (CPU thermal, processor allocation, RAM)."""

    def capture_telemetry(
        self,
        *,
        allocated_processors: int,
        policy_label: str,
        data_loading_rss_mb: float = 0.0,
        model_runtime_rss_mb: float = 0.0,
    ) -> HardwareTelemetry:
        """Capture and return the current hardware state snapshot."""

    def query_cpu_temperature(self) -> tuple[float | None, bool, str]:
        """Query CPU temperature (°C), throttling status, and thermal alert level."""

    def check_safety_tripwires(
        self,
        *,
        ram_limit_pct: float = 90.0,
        thermal_limit_c: float = 90.0,
    ) -> None:
        """Check hardware safety tripwires.

        Raises:
            MemoryPressureExceededException: If system RAM usage reaches or exceeds ram_limit_pct.
            ThermalThresholdExceededException: If CPU temperature reaches or exceeds thermal_limit_c.
        """

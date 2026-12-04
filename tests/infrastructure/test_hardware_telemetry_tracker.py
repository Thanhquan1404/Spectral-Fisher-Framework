"""Unit tests for HardwareTelemetryTracker and safety tripwires."""

from __future__ import annotations

import pytest

from src.domain.entities.hardware_exceptions import (
    MemoryPressureExceededException,
    ThermalThresholdExceededException,
)
from src.domain.entities.observability import HardwareTelemetry
from src.domain.ports.hardware_telemetry_ports import HardwareTelemetryPort
from src.infrastructure.tracking.hardware_telemetry_tracker import HardwareTelemetryTracker


def test_hardware_telemetry_tracker_capture() -> None:
    tracker = HardwareTelemetryTracker(ram_limit_pct=90.0, thermal_limit_c=90.0)
    assert isinstance(tracker, HardwareTelemetryPort)

    telemetry = tracker.capture_telemetry(
        allocated_processors=2,
        policy_label="CRITICAL_MAX_2",
        data_loading_rss_mb=45.5,
        model_runtime_rss_mb=82.3,
    )
    assert isinstance(telemetry, HardwareTelemetry)
    assert telemetry.allocated_processors == 2
    assert telemetry.policy_label == "CRITICAL_MAX_2"
    assert telemetry.data_loading_rss_mb == 45.5
    assert telemetry.model_runtime_rss_mb == 82.3
    assert telemetry.total_ram_gb > 0.0
    assert 0.0 <= telemetry.system_ram_percent <= 100.0


def test_hardware_safety_tripwires_raise() -> None:
    tracker = HardwareTelemetryTracker(ram_limit_pct=90.0, thermal_limit_c=90.0)

    # Tripwire with 0% limit to verify RAM exception triggers
    with pytest.raises(MemoryPressureExceededException, match="CRITICAL SAFETY TRIPWIRE: System RAM"):
        tracker.check_safety_tripwires(ram_limit_pct=0.0)

    # Mock query_cpu_temperature to return critical
    tracker.query_cpu_temperature = lambda: (95.0, True, "CRITICAL")  # type: ignore[assignment]
    with pytest.raises(ThermalThresholdExceededException, match="CRITICAL SAFETY TRIPWIRE: CPU temperature"):
        tracker.check_safety_tripwires(ram_limit_pct=100.0, thermal_limit_c=90.0)


def test_smctemp_workaround_40c_and_temperature_tiers(monkeypatch: pytest.MonkeyPatch) -> None:
    tracker = HardwareTelemetryTracker(ram_limit_pct=90.0, thermal_limit_c=90.0, smctemp_bin="/mock/smctemp")
    tracker._os_type = "Darwin"

    # 1. Test 40°C glitch workaround (thermal.py logic)
    calls = ["40.0", "82.5"]
    def mock_check_output(cmd: list[str], **kwargs) -> str:
        return calls.pop(0)

    import subprocess
    monkeypatch.setattr(subprocess, "check_output", mock_check_output)
    temp, is_throttled, status = tracker.query_cpu_temperature()
    assert temp == 82.5
    assert not is_throttled
    assert status == "WARM"

    # 2. Test Critical threshold tier (>= 90°C)
    monkeypatch.setattr(subprocess, "check_output", lambda cmd, **kwargs: "93.4")
    temp_crit, throttled_crit, status_crit = tracker.query_cpu_temperature()
    assert temp_crit == 93.4
    assert throttled_crit is True
    assert status_crit == "CRITICAL"

    # 3. Test Normal tier (< 75°C)
    monkeypatch.setattr(subprocess, "check_output", lambda cmd, **kwargs: "62.0")
    temp_norm, throttled_norm, status_norm = tracker.query_cpu_temperature()
    assert temp_norm == 62.0
    assert throttled_norm is False
    assert status_norm == "NORMAL"


def test_smctemp_fallback_when_process_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess
    tracker = HardwareTelemetryTracker(ram_limit_pct=90.0, thermal_limit_c=90.0, smctemp_bin="/mock/smctemp")
    tracker._os_type = "Darwin"

    def mock_fail(cmd: list[str], **kwargs) -> str:
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(subprocess, "check_output", mock_fail)
    # Should fall back cleanly without raising unhandled exception
    temp, is_throttled, status = tracker.query_cpu_temperature()
    assert status in ("NORMAL", "CRITICAL")

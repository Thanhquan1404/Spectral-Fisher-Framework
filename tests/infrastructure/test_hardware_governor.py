"""Verification tests for HardwareGovernor and two-tier <=90% ceiling."""

from __future__ import annotations

import pytest

from src.domain.entities.experiment_config import HardwareProfile
from src.domain.entities.hardware_exceptions import (
    GpuPressureExceededException,
    MemoryPressureExceededException,
    ThermalThresholdExceededException,
)
from src.domain.entities.observability import HardwareTelemetry
from src.infrastructure.tracking.hardware_governor import HardwareGovernor
from src.infrastructure.tracking.hardware_telemetry_tracker import HardwareTelemetryTracker


def test_hardware_governor_process_caps_under_90_pct() -> None:
    profile = HardwareProfile(
        name="test_gov",
        device="cuda:0",
        max_hardware_usage_pct=90.0,
        cpu_thread_cap_pct=90.0,
    )
    gov = HardwareGovernor(profile)
    caps = gov.apply_process_caps()

    assert caps["max_hw_pct"] == 90.0
    assert caps["thread_cap"] <= caps["total_cpus"]
    assert caps["thread_cap"] >= 1


def test_hardware_governor_dynamic_m_calculation() -> None:
    profile = HardwareProfile(
        name="test_gov",
        device="cuda:0",
        max_batched_models=25,
        max_hardware_usage_pct=90.0,
    )
    gov = HardwareGovernor(profile)
    m = gov.compute_dynamic_m(n_samples=500, n_features=20, base_m=25)
    assert 1 <= m <= 25


def test_hardware_governor_tripwire_exceptions() -> None:
    tracker = HardwareTelemetryTracker(
        ram_limit_pct=90.0,
        thermal_limit_c=90.0,
        gpu_thermal_limit_c=90.0,
        vram_limit_pct=90.0,
    )

    # Fake query_gpu_telemetry reporting 95% VRAM
    tracker.query_gpu_telemetry = lambda: {
        "gpu_temperature_c": 60.0,
        "gpu_utilization_pct": 50.0,
        "vram_total_mb": 6144.0,
        "vram_used_mb": 5900.0,
        "vram_system_pct": 96.0,  # exceeds 90%
        "vram_hard_cap_mb": 5529.6,
        "vram_headroom_mb": 0.0,
        "gpu_thermal_status": "CRITICAL",
    }

    with pytest.raises(GpuPressureExceededException) as exc:
        tracker.check_safety_tripwires(vram_limit_pct=90.0)
    assert "GPU VRAM" in str(exc.value)

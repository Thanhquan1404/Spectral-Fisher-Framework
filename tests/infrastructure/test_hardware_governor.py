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


def test_hardware_governor_dynamic_m_respects_neutral_ad_d_squared(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    # Simulate 6 GB GPU with ~4.0 GB free
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda *_args: (int(4.0 * 1024**3), int(6.0 * 1024**3)),
    )

    profile = HardwareProfile(
        name="nvidia_cuda_6gb",
        device="cuda:0",
        max_batched_models=5,
        max_hardware_usage_pct=90.0,
    )
    gov = HardwareGovernor(profile)

    m_small = gov.compute_dynamic_m(n_samples=10_000, n_features=20, base_m=5, model_name="NeuTraL_AD")
    m_huge_d = gov.compute_dynamic_m(n_samples=10_000, n_features=4500, base_m=5, model_name="NeuTraL_AD")
    assert m_small == 5
    assert m_huge_d < m_small
    assert m_huge_d >= 1


def test_hardware_governor_two_stage_vram_reclaim(monkeypatch: pytest.MonkeyPatch) -> None:
    import time as time_mod

    monkeypatch.setattr(time_mod, "sleep", lambda *_args: None)

    tracker = HardwareTelemetryTracker(
        ram_limit_pct=90.0,
        thermal_limit_c=90.0,
        gpu_thermal_limit_c=90.0,
        vram_limit_pct=90.0,
    )

    reclaimed = {"called": False}

    def _reclaim() -> None:
        reclaimed["called"] = True

    calls = {"n": 0}

    def _fake_telemetry() -> dict:
        calls["n"] += 1
        # Initial pre-check and first tripwire report 92%, after reclaim drops to 55%
        pct = 92.0 if not reclaimed["called"] else 55.0
        return {
            "gpu_temperature_c": 50.0,
            "gpu_utilization_pct": 20.0,
            "vram_total_mb": 6144.0,
            "vram_used_mb": 6144.0 * pct / 100.0,
            "vram_system_pct": pct,
            "vram_hard_cap_mb": 5529.6,
            "vram_headroom_mb": 0.0,
            "gpu_thermal_status": "NORMAL",
        }

    tracker.query_gpu_telemetry = _fake_telemetry  # type: ignore[method-assign]
    profile = HardwareProfile(name="nvidia_cuda_6gb", device="cuda:0", max_hardware_usage_pct=90.0)
    gov = HardwareGovernor(profile, telemetry_tracker=tracker)

    action = gov.gate_before_step("test_unit", reclaim_callback=_reclaim)
    assert reclaimed["called"] is True
    assert action == "STEADY"

    # When VRAM stays >=90% even after reclaim, tripwire must still raise
    tracker.query_gpu_telemetry = lambda: {  # type: ignore[method-assign]
        "gpu_temperature_c": 50.0,
        "gpu_utilization_pct": 20.0,
        "vram_total_mb": 6144.0,
        "vram_used_mb": 5900.0,
        "vram_system_pct": 96.0,
        "vram_hard_cap_mb": 5529.6,
        "vram_headroom_mb": 0.0,
        "gpu_thermal_status": "NORMAL",
    }
    with pytest.raises(GpuPressureExceededException):
        gov.gate_before_step("test_unit", reclaim_callback=_reclaim)

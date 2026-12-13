"""Infrastructure tests for high-frequency RSS polling, IsolatedUnitRunner, and hardware provenance."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.domain.entities.experiment_config import HardwareProfile, ModelSpec
from src.infrastructure.models.isolated_unit_runner import IsolatedUnitRunner
from src.infrastructure.tracking.resource_tracker import PsutilResourceTracker
from src.shared_helpers.hardware_resolver import collect_hardware_declaration, resolve_host_tag


def test_resource_tracker_captures_transient_spike(monkeypatch: Any) -> None:
    tracker = PsutilResourceTracker(run_gc=False)

    # 1. Deterministic transient-spike test for background RSS poller
    class _MemInfo:
        def __init__(self, rss_bytes: int) -> None:
            self.rss = rss_bytes

    rss_readings = iter(
        [
            100 * 1024 * 1024,  # rss_before: 100 MB
            220 * 1024 * 1024,  # mid-call transient peak: 220 MB
            105 * 1024 * 1024,  # rss_after: 105 MB
        ]
    )
    last_val = 105 * 1024 * 1024

    def _fake_mem_info() -> _MemInfo:
        nonlocal last_val
        try:
            last_val = next(rss_readings)
        except StopIteration:
            pass
        return _MemInfo(last_val)

    monkeypatch.setattr(tracker._process, "memory_info", _fake_mem_info)

    res, elapsed, peak_rss, rss_delta, peak_delta, peak_vram = tracker.measure_call_detailed(
        lambda: (time.sleep(0.03), 42)[1],
        sync_cuda=False,
        poll_interval_ms=5.0,
        track_vram=False,
    )
    assert res == 42
    assert elapsed >= 0.02
    assert peak_rss == 220.0
    assert rss_delta == 5.0
    assert peak_delta == 120.0
    assert peak_vram is None

    # 2. Real psutil integration sanity check (without OS malloc-cache assumptions)
    real_tracker = PsutilResourceTracker(run_gc=True)
    r2, el2, pk2, d2, pd2, _ = real_tracker.measure_call_detailed(
        lambda: int(np.ones((1000,), dtype=np.float32).sum()),
        sync_cuda=False,
        poll_interval_ms=5.0,
        track_vram=False,
    )
    assert r2 == 1000
    assert el2 >= 0.0
    assert pk2 > 0.0
    assert pd2 >= 0.0


def test_hardware_declaration_contains_reproducibility_metadata() -> None:
    profile = HardwareProfile(name="cpu_only", device="cpu", num_workers=2)
    details, text = collect_hardware_declaration(profile)
    assert "os_platform" in details
    assert "cpu_count" in details
    assert "library_versions" in details
    assert details["library_versions"]["numpy"] is not None
    assert len(text) > 20
    tag = resolve_host_tag("win_gtx1660s")
    assert tag == "win_gtx1660s"


def test_isolated_unit_runner_in_process_and_subprocess_and_timeout() -> None:
    rng = np.random.default_rng(42)
    X_tr = rng.standard_normal((60, 4)).astype(np.float32)
    X_te = rng.standard_normal((20, 4)).astype(np.float32)
    y_te = np.array([0] * 16 + [1] * 4, dtype=np.int32)

    spec = ModelSpec(
        name="SFF_OD",
        group="sff_od",
        family="spectral",
        adapter="sff_od",
        deterministic=True,
        device_policy="cpu",
        params={"k_neighbors": 5, "gamma": 1e-3, "metric": "binary"},
    )
    hw = HardwareProfile(name="cpu_only", device="cpu", num_workers=1)
    runner = IsolatedUnitRunner()

    # 1. In-process execution
    out_inproc = runner.execute_unit(
        spec=spec,
        hardware=hw,
        seed=42,
        X_train_normal=X_tr,
        X_test=X_te,
        y_test=y_te,
        calibration_nu=0.1,
        effective_processors=1,
        use_subprocess=False,
    )
    assert out_inproc.status == "OK"
    assert out_inproc.metrics is not None
    assert out_inproc.resources is not None
    assert out_inproc.resources.train_throughput_sps is not None
    assert out_inproc.resources.train_throughput_sps > 0

    # 2. Subprocess spawn execution
    out_sub = runner.execute_unit(
        spec=spec,
        hardware=hw,
        seed=42,
        X_train_normal=X_tr,
        X_test=X_te,
        y_test=y_te,
        calibration_nu=0.1,
        effective_processors=1,
        fit_timeout_sec=30.0,
        predict_timeout_sec=30.0,
        use_subprocess=True,
    )
    assert out_sub.status == "OK"
    assert out_sub.metrics is not None
    assert out_sub.resources is not None
    assert out_sub.resources.peak_memory_mb > 0


def test_isolated_unit_runner_catches_oom_cleanly() -> None:
    class _OomDetector:
        model_name = "FakeOOM"
        model_family = "classical"
        resolved_device = "cpu"

        def fit(self, X: Any) -> "_OomDetector":
            raise MemoryError("Simulated OOM during fit")

        def decision_function(self, X: Any) -> np.ndarray:
            return np.zeros(len(X))

    class _OomFactory:
        def create_detector(self, spec: ModelSpec, **kwargs: Any) -> _OomDetector:
            return _OomDetector()

    runner = IsolatedUnitRunner(model_factory=_OomFactory())  # type: ignore[arg-type]
    spec = ModelSpec(
        name="FakeOOM",
        group="g",
        family="classical",
        adapter="pyod_pca",
        deterministic=True,
        device_policy="cpu",
    )
    hw = HardwareProfile(name="cpu_only", device="cpu", num_workers=1)
    out = runner.execute_unit(
        spec=spec,
        hardware=hw,
        seed=42,
        X_train_normal=np.ones((10, 4), dtype=np.float32),
        X_test=np.ones((5, 4), dtype=np.float32),
        y_test=np.array([0, 0, 0, 1, 1], dtype=np.int32),
        calibration_nu=0.1,
        effective_processors=1,
        use_subprocess=False,
    )
    assert out.status == "OOM"
    assert out.error_message is not None and "Simulated OOM" in out.error_message


def test_isolated_unit_runner_enforces_timeout_in_process() -> None:
    class _SlowDetector:
        model_name = "FakeSlow"
        model_family = "classical"
        resolved_device = "cpu"

        def fit(self, X: Any) -> "_SlowDetector":
            time.sleep(0.15)
            return self

        def decision_function(self, X: Any) -> np.ndarray:
            return np.zeros(len(X))

    class _SlowFactory:
        def create_detector(self, spec: ModelSpec, **kwargs: Any) -> _SlowDetector:
            return _SlowDetector()

    runner = IsolatedUnitRunner(model_factory=_SlowFactory())  # type: ignore[arg-type]
    spec = ModelSpec(
        name="FakeSlow",
        group="g",
        family="classical",
        adapter="pyod_pca",
        deterministic=True,
        device_policy="cpu",
    )
    hw = HardwareProfile(name="cpu_only", device="cpu", num_workers=1)
    out = runner.execute_unit(
        spec=spec,
        hardware=hw,
        seed=42,
        X_train_normal=np.ones((10, 4), dtype=np.float32),
        X_test=np.ones((5, 4), dtype=np.float32),
        y_test=np.array([0, 0, 0, 1, 1], dtype=np.int32),
        calibration_nu=0.1,
        effective_processors=1,
        fit_timeout_sec=0.05,
        use_subprocess=False,
    )
    assert out.status == "TIMEOUT"
    assert out.error_message is not None and "fit_timeout_sec" in out.error_message

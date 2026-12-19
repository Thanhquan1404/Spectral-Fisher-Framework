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


def test_persistent_worker_3phase_ram_no_torch_and_ecod_copod_guard(tmp_path: Path) -> None:
    from pathlib import Path as _Path
    from src.infrastructure.models.isolated_unit_runner import (
        resolve_cpu_worker_topology,
        resolve_effective_model_n_jobs,
        run_parallel_calibration,
    )

    rng = np.random.default_rng(123)
    X_tr = rng.standard_normal((120, 6)).astype(np.float32)
    X_te = rng.standard_normal((40, 6)).astype(np.float32)
    y_te = np.array([0] * 34 + [1] * 6, dtype=np.int32)

    folds_path = _Path(tmp_path) / "folds.npz"
    runner = IsolatedUnitRunner()
    runner.prepare_folds_bundle(folds_path, [(1, X_tr, X_te, y_te)])

    # ECOD & COPOD must always stay locked to n_jobs=1 regardless of model_threads
    ecod_spec = ModelSpec(
        name="ECOD",
        group="classical_baselines",
        family="classical",
        adapter="pyod_ecod",
        deterministic=True,
        device_policy="cpu",
        params={"n_jobs": 1},
    )
    copod_spec = ModelSpec(
        name="COPOD",
        group="classical_baselines",
        family="classical",
        adapter="pyod_copod",
        deterministic=True,
        device_policy="cpu",
        params={"n_jobs": 1},
    )
    sff_spec = ModelSpec(
        name="SFF_OD",
        group="sff_od",
        family="spectral",
        adapter="sff_od",
        deterministic=True,
        device_policy="cpu",
        params={"k_neighbors": 5, "gamma": 1e-3, "metric": "binary"},
    )
    assert resolve_effective_model_n_jobs(ecod_spec, 4) == 1
    assert resolve_effective_model_n_jobs(copod_spec, 4) == 1
    assert resolve_effective_model_n_jobs(sff_spec, 4) == 4

    w_auto, phys_cores = resolve_cpu_worker_topology(max_cpu_workers=0, model_threads=1)
    assert w_auto >= 1 and len(phys_cores) >= 1

    hw = HardwareProfile(name="cpu_only", device="cpu", num_workers=1)
    # Run ECOD + SFF_OD in persistent worker; verify fast completion, 3-phase RAM, and no phantom torch RSS
    for spec in (ecod_spec, sff_spec):
        t0 = time.monotonic()
        outs = runner.execute_model_batch(
            spec=spec,
            hardware=hw,
            folds_npz_path=folds_path,
            units_todo=[(1, 1, 42), (1, 2, 42)],
            calibration_nu=0.1,
            model_threads=1,
            core_ids=[phys_cores[0]],
            concurrent_workers=1,
            warmup_runs=1,
            fit_timeout_sec=15.0,
            predict_timeout_sec=15.0,
            heap_drift_recycle_mb=64.0,
        )
        assert time.monotonic() - t0 < 15.0
        assert len(outs) == 2
        for _, _, _, o in outs:
            assert o.status == "OK"
            assert o.resources is not None
            assert o.resources.baseline_rss_mb is not None
            # Without eager torch import (+342 MB), CPU baseline stays well below 300 MB
            assert o.resources.baseline_rss_mb < 300.0
            assert o.resources.load_time_sec is not None and o.resources.load_time_sec >= 0.0
            assert o.resources.load_peak_rss_mb is not None
            assert o.resources.load_memory_delta_mb is not None
            assert o.resources.fit_peak_rss_mb is not None
            assert o.resources.fit_peak_memory_delta_mb is not None
            assert o.resources.predict_peak_rss_mb is not None
            assert o.resources.predict_peak_memory_delta_mb is not None
            assert o.resources.worker_core_id == phys_cores[0]
            assert o.resources.model_threads == 1

    # Forced heap-drift recycle check: heap_drift_recycle_mb=0.0001 triggers clean worker recycle
    recycled_outs = runner.execute_model_batch(
        spec=sff_spec,
        hardware=hw,
        folds_npz_path=folds_path,
        units_todo=[(1, 1, 42), (1, 2, 42)],
        calibration_nu=0.1,
        model_threads=1,
        core_ids=[phys_cores[0]],
        concurrent_workers=1,
        warmup_runs=0,
        heap_drift_recycle_mb=0.0001,
    )
    assert len(recycled_outs) == 2 and all(o.status == "OK" for _, _, _, o in recycled_outs)

    # Parallel calibration check (and step-down when max_drift_pct is impossibly tight)
    if len(phys_cores) >= 2:
        cal_ok = run_parallel_calibration(
            runner,
            requested_workers=2,
            phys_cores=phys_cores,
            model_threads=1,
            max_drift_pct=200.0,
            sample_size=600,
            repeats=2,
        )
        assert cal_ok.effective_workers == 2
        assert cal_ok.serial_time_sec is not None and cal_ok.parallel_time_sec is not None

        cal_step = run_parallel_calibration(
            runner,
            requested_workers=2,
            phys_cores=phys_cores,
            model_threads=1,
            max_drift_pct=-100.0,
            sample_size=400,
            repeats=2,
        )
        assert cal_step.stepped_down is True
        assert cal_step.effective_workers == 1
        assert cal_step.status == "STEPPED_DOWN"


def test_outcome_from_json_ignores_unknown_schema_fields() -> None:
    from src.infrastructure.models.isolated_unit_runner import _outcome_from_json

    raw = {
        "status": "OK",
        "execution_device": "cpu",
        "threshold": 0.42,
        "metrics": {
            "aucroc": 0.95,
            "aucpr": 0.85,
            "accuracy": 0.91,
            "mcc": 0.62,
            "f1": 0.70,
            "precision": 0.75,
            "recall": 0.66,
            "future_metric_field": 123.0,
        },
        "resources": {
            "time_train": 1.0,
            "time_test": 0.2,
            "time_total": 1.2,
            "peak_memory_mb": 200.0,
            "memory_delta_mb": 10.0,
            "baseline_rss_mb": 180.0,
            "future_telemetry_field": 999.0,
        },
        "error_message": None,
    }
    outcome = _outcome_from_json(raw)
    assert outcome.status == "OK"
    assert outcome.metrics is not None and outcome.metrics.aucroc == 0.95
    assert outcome.resources is not None and outcome.resources.baseline_rss_mb == 180.0

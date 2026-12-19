"""Cross-platform isolated execution runner for RQ4 timing, 3-phase RSS/VRAM profiling, and OOM/timeout guards."""

from __future__ import annotations

import gc
import json
import multiprocessing
import os
import queue
import statistics
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from src.domain.entities.experiment_config import HardwareProfile, ModelSpec
from src.domain.entities.experiment_results import (
    EvaluationMetrics,
    RQ4ParallelCalibrationReport,
    UnitExecutionOutcome,
    UnitResourceMetrics,
)
from src.domain.ports.experiment_ports import MetricEvaluatorPort
from src.domain.ports.model_ports import ModelAdapterFactoryPort
from src.infrastructure.models.adapter_factory import ModelAdapterFactory
from src.infrastructure.tracking.metric_evaluator import SklearnMetricEvaluator
from src.infrastructure.tracking.resource_tracker import PsutilResourceTracker
from src.shared_helpers.quantile_calibration import compute_quantile_threshold

_STARTUP_GRACE_SEC = 90.0
_PHASE_INIT = 0
_PHASE_LOADING = 1
_PHASE_FITTING = 2
_PHASE_SCORING = 3
_PHASE_DONE = 4

_THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
)
_SPAWN_ENV_LOCK = threading.Lock()


def resolve_physical_core_ids() -> list[int]:
    """Return logical CPU indices corresponding to disjoint physical CPU cores."""
    logical = os.cpu_count() or 1
    try:
        physical = psutil.cpu_count(logical=False) or logical
    except Exception:
        physical = logical
    physical = max(1, min(int(physical), int(logical)))
    if logical > physical and logical % physical == 0:
        stride = logical // physical
        return [i * stride for i in range(physical)]
    return list(range(physical))


def resolve_cpu_worker_topology(
    *,
    max_cpu_workers: int = 0,
    model_threads: int = 1,
) -> tuple[int, list[int]]:
    """Resolve safe parallel CPU worker count and physical core list.

    Auto mode (`max_cpu_workers <= 0`) reserves up to 2 physical cores on >=6-core hosts
    (1 on 3-5 core hosts) for OS, UI, and GPU host coordination, and caps auto workers at 4.
    """
    phys_cores = resolve_physical_core_ids()
    threads = max(1, int(model_threads))
    n_phys = len(phys_cores)

    if max_cpu_workers <= 0:
        reserved = 2 if n_phys >= 6 else (1 if n_phys >= 3 else 0)
        usable_phys = max(1, n_phys - reserved)
        workers = max(1, min(4, usable_phys // threads))
    else:
        workers = max(1, min(int(max_cpu_workers), max(1, n_phys // threads)))
    return workers, phys_cores


def resolve_effective_model_n_jobs(spec: ModelSpec, model_threads: int) -> int:
    """Resolve safe per-model `n_jobs`, forcing n_jobs=1 for ECOD/COPOD to avoid loky hangs."""
    if spec.name.upper() in ("ECOD", "COPOD") or spec.adapter in ("pyod_ecod", "pyod_copod"):
        return 1
    return max(1, int(model_threads))


def _apply_worker_isolation_env(
    *,
    model_threads: int,
    core_ids: list[int] | None,
    is_deep: bool,
) -> None:
    """Pin process CPU affinity and enforce BLAS/OpenMP/PyTorch thread limits."""
    t_str = str(max(1, int(model_threads)))
    for var in _THREAD_ENV_VARS:
        os.environ[var] = t_str

    if core_ids:
        try:
            proc = psutil.Process()
            if hasattr(proc, "cpu_affinity"):
                proc.cpu_affinity([int(c) for c in core_ids])
        except Exception:
            pass

    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=max(1, int(model_threads)))
    except Exception:
        pass

    if is_deep or "torch" in sys.modules:
        try:
            import torch

            torch.set_num_threads(max(1, int(model_threads)))
            if hasattr(torch, "set_num_interop_threads"):
                try:
                    torch.set_num_interop_threads(1)
                except Exception:
                    pass
        except Exception:
            pass


def is_oom_exception(exc: BaseException) -> bool:
    """Detect Python MemoryError, NumPy allocation failures, and PyTorch CUDA OOM errors."""
    if isinstance(exc, MemoryError):
        return True
    if "torch" in sys.modules:
        try:
            import torch

            oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
            if oom_cls is not None and isinstance(exc, oom_cls):
                return True
        except Exception:
            pass
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "out of memory",
            "cuda out of memory",
            "unable to allocate",
            "cannot allocate memory",
            "std::bad_alloc",
            "memoryerror",
        )
    )


def _clear_memory(device: str) -> None:
    gc.collect()
    if "cuda" in device and "torch" in sys.modules:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _execute_in_current_process(
    *,
    spec: ModelSpec,
    hardware: HardwareProfile,
    seed: int,
    X_train_normal: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    calibration_nu: float,
    effective_processors: int,
    fit_timeout_sec: float | None,
    predict_timeout_sec: float | None,
    poll_interval_ms: float,
    is_warmup: bool,
    model_factory: ModelAdapterFactoryPort,
    resource_tracker: PsutilResourceTracker,
    metric_evaluator: MetricEvaluatorPort,
    phase_state: Any | None = None,
    anchor_baseline_rss_mb: float | None = None,
    worker_core_id: int | None = None,
    model_threads: int | None = None,
    concurrent_workers: int | None = None,
) -> UnitExecutionOutcome:
    n_features = int(X_train_normal.shape[1])
    n_train = int(X_train_normal.shape[0])
    n_test = int(X_test.shape[0])
    resolved_device = hardware.device
    safe_n_jobs = resolve_effective_model_n_jobs(spec, effective_processors)
    detector: Any = None

    try:
        gc.collect()
        pre_load_rss = resource_tracker.current_rss_mb()
        baseline_anchor = (
            float(anchor_baseline_rss_mb)
            if anchor_baseline_rss_mb is not None
            else pre_load_rss
        )

        if phase_state is not None:
            phase_state.value = _PHASE_LOADING

        (
            detector,
            load_time_sec,
            load_peak_rss,
            load_delta_rss,
            load_peak_delta,
            _,
        ) = resource_tracker.measure_call_detailed(
            lambda: model_factory.create_detector(
                spec,
                hardware=hardware,
                seed=seed,
                params_override={
                    "in_features": n_features,
                    "n_features": n_features,
                    "n_jobs": safe_n_jobs,
                },
            ),
            sync_cuda=False,
            poll_interval_ms=poll_interval_ms,
            track_vram=False,
        )
        resolved_device = detector.resolved_device
        use_cuda = "cuda" in resolved_device
        anchored_load_delta = max(0.0, load_peak_rss - baseline_anchor, load_peak_delta, load_delta_rss)

        if phase_state is not None:
            phase_state.value = _PHASE_FITTING

        (
            _,
            time_train,
            fit_peak_rss,
            fit_delta_rss,
            fit_peak_delta,
            fit_vram,
        ) = resource_tracker.measure_call_detailed(
            lambda: detector.fit(X_train_normal),
            sync_cuda=use_cuda,
            poll_interval_ms=poll_interval_ms,
            track_vram=use_cuda,
        )
        anchored_fit_peak_delta = max(0.0, fit_peak_rss - baseline_anchor, fit_peak_delta)

        if fit_timeout_sec is not None and time_train > fit_timeout_sec:
            return UnitExecutionOutcome(
                status="TIMEOUT",
                execution_device=resolved_device,
                error_message=(
                    f"fit() exceeded fit_timeout_sec={fit_timeout_sec:.1f}s "
                    f"(elapsed={time_train:.2f}s)"
                ),
            )

        if phase_state is not None:
            phase_state.value = _PHASE_SCORING

        train_score_fn = getattr(detector, "training_scores", detector.decision_function)
        train_scores = train_score_fn(X_train_normal)
        threshold = compute_quantile_threshold(train_scores, calibration_nu)

        (
            test_scores,
            time_test,
            predict_peak_rss,
            predict_delta_rss,
            predict_peak_delta,
            predict_vram,
        ) = resource_tracker.measure_call_detailed(
            lambda: detector.decision_function(X_test),
            sync_cuda=use_cuda,
            poll_interval_ms=poll_interval_ms,
            track_vram=use_cuda,
        )
        anchored_predict_peak_delta = max(
            0.0, predict_peak_rss - baseline_anchor, predict_peak_delta
        )

        if predict_timeout_sec is not None and time_test > predict_timeout_sec:
            return UnitExecutionOutcome(
                status="TIMEOUT",
                execution_device=resolved_device,
                error_message=(
                    f"decision_function() exceeded predict_timeout_sec={predict_timeout_sec:.1f}s "
                    f"(elapsed={time_test:.2f}s)"
                ),
            )

        if phase_state is not None:
            phase_state.value = _PHASE_DONE

        metrics = (
            None
            if is_warmup
            else metric_evaluator.evaluate(y_test, test_scores, threshold=threshold)
        )

        peak_vram_vals = [v for v in (fit_vram, predict_vram) if v is not None]
        peak_vram_mb = max(peak_vram_vals) if peak_vram_vals else None
        train_sps = float(n_train / max(time_train, 1e-9))
        test_sps = float(n_test / max(time_test, 1e-9))

        resources = UnitResourceMetrics(
            time_train=time_train,
            time_test=time_test,
            time_total=time_train + time_test,
            peak_memory_mb=max(load_peak_rss, fit_peak_rss, predict_peak_rss),
            memory_delta_mb=max(load_delta_rss, fit_delta_rss, predict_delta_rss, 0.0),
            peak_memory_delta_mb=max(
                anchored_load_delta, anchored_fit_peak_delta, anchored_predict_peak_delta, 0.0
            ),
            peak_vram_mb=peak_vram_mb,
            train_throughput_sps=train_sps,
            test_throughput_sps=test_sps,
            baseline_rss_mb=baseline_anchor,
            load_time_sec=load_time_sec,
            load_peak_rss_mb=load_peak_rss,
            load_memory_delta_mb=anchored_load_delta,
            fit_peak_rss_mb=fit_peak_rss,
            fit_memory_delta_mb=max(fit_delta_rss, 0.0),
            fit_peak_memory_delta_mb=anchored_fit_peak_delta,
            fit_peak_vram_mb=fit_vram,
            predict_peak_rss_mb=predict_peak_rss,
            predict_memory_delta_mb=max(predict_delta_rss, 0.0),
            predict_peak_memory_delta_mb=anchored_predict_peak_delta,
            predict_peak_vram_mb=predict_vram,
            worker_core_id=worker_core_id,
            model_threads=model_threads if model_threads is not None else safe_n_jobs,
            concurrent_workers=concurrent_workers,
        )
        return UnitExecutionOutcome(
            status="OK",
            execution_device=resolved_device,
            threshold=threshold,
            metrics=metrics,
            resources=resources,
        )
    except BaseException as exc:
        if isinstance(exc, KeyboardInterrupt):
            raise
        if is_oom_exception(exc):
            return UnitExecutionOutcome(
                status="OOM",
                execution_device=resolved_device,
                error_message=f"Out of memory: {type(exc).__name__}: {exc}",
            )
        return UnitExecutionOutcome(
            status="FAILED",
            execution_device=resolved_device,
            error_message=f"{type(exc).__name__}: {exc}",
        )
    finally:
        if hasattr(detector, "release_resources"):
            try:
                detector.release_resources()
            except Exception:
                pass
        detector = None
        _clear_memory(resolved_device)


def _outcome_to_dict(outcome: UnitExecutionOutcome) -> dict[str, Any]:
    return {
        "status": outcome.status,
        "execution_device": outcome.execution_device,
        "threshold": outcome.threshold,
        "metrics": asdict(outcome.metrics) if outcome.metrics is not None else None,
        "resources": asdict(outcome.resources) if outcome.resources is not None else None,
        "error_message": outcome.error_message,
    }


_EVAL_METRICS_FIELDS: frozenset[str] = frozenset(f.name for f in fields(EvaluationMetrics))
_UNIT_RESOURCE_FIELDS: frozenset[str] = frozenset(f.name for f in fields(UnitResourceMetrics))


def _outcome_from_json(raw: dict[str, Any]) -> UnitExecutionOutcome:
    m_raw = raw.get("metrics")
    metrics = (
        EvaluationMetrics(**{k: v for k, v in m_raw.items() if k in _EVAL_METRICS_FIELDS})
        if isinstance(m_raw, dict)
        else None
    )
    r_raw = raw.get("resources")
    resources = (
        UnitResourceMetrics(**{k: v for k, v in r_raw.items() if k in _UNIT_RESOURCE_FIELDS})
        if isinstance(r_raw, dict)
        else None
    )
    return UnitExecutionOutcome(
        status=str(raw.get("status", "FAILED")),
        execution_device=str(raw.get("execution_device", "cpu")),
        threshold=float(raw["threshold"]) if raw.get("threshold") is not None else None,
        metrics=metrics,
        resources=resources,
        error_message=raw.get("error_message"),
    )


def _rq4_subprocess_worker(
    task_json_path: str,
    data_npz_path: str,
    result_json_path: str,
    phase_state: Any,
) -> None:
    """Top-level spawn worker executing a single isolated unit and writing JSON output."""
    try:
        task = json.loads(Path(task_json_path).read_text(encoding="utf-8"))
        repo_root = task.get("repo_root")
        if repo_root and repo_root not in sys.path:
            sys.path.insert(0, repo_root)

        spec = ModelSpec(**task["spec"])
        hardware = HardwareProfile(**task["hardware"])
        _apply_worker_isolation_env(
            model_threads=int(task.get("effective_processors", 1)),
            core_ids=task.get("core_ids"),
            is_deep=(spec.family == "deep"),
        )

        with np.load(data_npz_path, allow_pickle=False) as arr:
            X_train = np.array(arr["X_train"], copy=True)
            X_test = np.array(arr["X_test"], copy=True)
            y_test = np.array(arr["y_test"], copy=True)

        core_ids = task.get("core_ids")
        worker_core = int(core_ids[0]) if core_ids else None
        outcome = _execute_in_current_process(
            spec=spec,
            hardware=hardware,
            seed=int(task["seed"]),
            X_train_normal=X_train,
            X_test=X_test,
            y_test=y_test,
            calibration_nu=float(task["calibration_nu"]),
            effective_processors=int(task["effective_processors"]),
            fit_timeout_sec=(
                float(task["fit_timeout_sec"])
                if task.get("fit_timeout_sec") is not None
                else None
            ),
            predict_timeout_sec=(
                float(task["predict_timeout_sec"])
                if task.get("predict_timeout_sec") is not None
                else None
            ),
            poll_interval_ms=float(task["poll_interval_ms"]),
            is_warmup=bool(task["is_warmup"]),
            model_factory=ModelAdapterFactory(),
            resource_tracker=PsutilResourceTracker(run_gc=True),
            metric_evaluator=SklearnMetricEvaluator(),
            phase_state=phase_state,
            worker_core_id=worker_core,
            model_threads=int(task["effective_processors"]),
            concurrent_workers=int(task.get("concurrent_workers", 1)),
        )
        Path(result_json_path).write_text(
            json.dumps(_outcome_to_dict(outcome)), encoding="utf-8"
        )
    except BaseException as exc:
        status = "OOM" if is_oom_exception(exc) else "FAILED"
        payload = {
            "status": status,
            "execution_device": "unknown",
            "threshold": None,
            "metrics": None,
            "resources": None,
            "error_message": f"{type(exc).__name__}: {exc}",
        }
        Path(result_json_path).write_text(json.dumps(payload), encoding="utf-8")


def _rq4_persistent_model_worker(
    task_json_path: str,
    folds_npz_path: str,
    result_queue: Any,
    phase_state: Any,
    unit_seq: Any,
    sync_barrier: Any | None = None,
) -> None:
    """Persistent model-scoped worker running warmup + sequential units with heap-drift recycle."""
    try:
        task = json.loads(Path(task_json_path).read_text(encoding="utf-8"))
        repo_root = task.get("repo_root")
        if repo_root and repo_root not in sys.path:
            sys.path.insert(0, repo_root)

        spec = ModelSpec(**task["spec"])
        hardware = HardwareProfile(**task["hardware"])
        model_threads = int(task.get("model_threads", 1))
        core_ids = task.get("core_ids")
        concurrent_workers = int(task.get("concurrent_workers", 1))
        _apply_worker_isolation_env(
            model_threads=model_threads,
            core_ids=core_ids,
            is_deep=(spec.family == "deep"),
        )

        # Load shared pre-split folds for this dataset/size once into worker memory
        folds_data: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        with np.load(folds_npz_path, allow_pickle=False) as arr:
            fold_indices = sorted(
                {int(k.split("_")[-1]) for k in arr.files if k.startswith("X_train_")}
            )
            for f_idx in fold_indices:
                folds_data[f_idx] = (
                    np.asarray(arr[f"X_train_{f_idx}"], dtype=np.float32),
                    np.asarray(arr[f"X_test_{f_idx}"], dtype=np.float32),
                    np.asarray(arr[f"y_test_{f_idx}"]),
                )

        model_factory = ModelAdapterFactory()
        resource_tracker = PsutilResourceTracker(run_gc=True)
        metric_evaluator = SklearnMetricEvaluator()
        worker_core_id = int(core_ids[0]) if core_ids else None

        gc.collect()
        anchor_baseline_rss_mb = resource_tracker.current_rss_mb()

        if sync_barrier is not None:
            try:
                sync_barrier.wait(timeout=30.0)
            except Exception:
                pass

        units_todo: list[list[int]] = list(task["units_todo"])
        warmup_runs = int(task.get("warmup_runs", 0))
        calibration_nu = float(task["calibration_nu"])
        fit_timeout_sec = (
            float(task["fit_timeout_sec"]) if task.get("fit_timeout_sec") is not None else None
        )
        predict_timeout_sec = (
            float(task["predict_timeout_sec"])
            if task.get("predict_timeout_sec") is not None
            else None
        )
        poll_interval_ms = float(task.get("poll_interval_ms", 15.0))
        heap_drift_recycle_mb = float(task.get("heap_drift_recycle_mb", 64.0))

        # 1. In-process warmup pass (warms BLAS, Cython, and CUDA kernels)
        if warmup_runs > 0 and units_todo:
            w_fold, _, w_seed = units_todo[0]
            X_tr, X_te, y_te = folds_data[int(w_fold)]
            for _ in range(warmup_runs):
                unit_seq.value = 0
                phase_state.value = _PHASE_INIT
                w_out = _execute_in_current_process(
                    spec=spec,
                    hardware=hardware,
                    seed=int(w_seed),
                    X_train_normal=X_tr,
                    X_test=X_te,
                    y_test=y_te,
                    calibration_nu=calibration_nu,
                    effective_processors=model_threads,
                    fit_timeout_sec=fit_timeout_sec,
                    predict_timeout_sec=predict_timeout_sec,
                    poll_interval_ms=poll_interval_ms,
                    is_warmup=True,
                    model_factory=model_factory,
                    resource_tracker=resource_tracker,
                    metric_evaluator=metric_evaluator,
                    phase_state=phase_state,
                    anchor_baseline_rss_mb=anchor_baseline_rss_mb,
                    worker_core_id=worker_core_id,
                    model_threads=model_threads,
                    concurrent_workers=concurrent_workers,
                )
                if w_out.status != "OK":
                    result_queue.put(("WARMUP_FAIL", _outcome_to_dict(w_out)))
                    result_queue.put(("DONE", None))
                    return
            gc.collect()
            # Re-anchor if warmup loaded shared DLLs/CUDA context cleanly, keeping baseline accurate
            post_warmup_rss = resource_tracker.current_rss_mb()
            if post_warmup_rss > anchor_baseline_rss_mb:
                anchor_baseline_rss_mb = post_warmup_rss

        # 2. Execute timed units sequentially inside this clean persistent worker
        for idx, (f_idx, r_idx, seed) in enumerate(units_todo):
            unit_seq.value = idx + 1
            phase_state.value = _PHASE_INIT
            X_tr, X_te, y_te = folds_data[int(f_idx)]
            outcome = _execute_in_current_process(
                spec=spec,
                hardware=hardware,
                seed=int(seed),
                X_train_normal=X_tr,
                X_test=X_te,
                y_test=y_te,
                calibration_nu=calibration_nu,
                effective_processors=model_threads,
                fit_timeout_sec=fit_timeout_sec,
                predict_timeout_sec=predict_timeout_sec,
                poll_interval_ms=poll_interval_ms,
                is_warmup=False,
                model_factory=model_factory,
                resource_tracker=resource_tracker,
                metric_evaluator=metric_evaluator,
                phase_state=phase_state,
                anchor_baseline_rss_mb=anchor_baseline_rss_mb,
                worker_core_id=worker_core_id,
                model_threads=model_threads,
                concurrent_workers=concurrent_workers,
            )

            gc.collect()
            post_gc_rss = resource_tracker.current_rss_mb()
            needs_recycle = (
                heap_drift_recycle_mb > 0.0
                and idx + 1 < len(units_todo)
                and (post_gc_rss - anchor_baseline_rss_mb) > heap_drift_recycle_mb
            )
            result_queue.put(
                ("UNIT", idx, int(f_idx), int(r_idx), int(seed), _outcome_to_dict(outcome), needs_recycle)
            )
            if outcome.status in ("OOM", "TIMEOUT") or needs_recycle:
                break

        result_queue.put(("DONE", None))
    except BaseException as exc:
        status = "OOM" if is_oom_exception(exc) else "FAILED"
        result_queue.put(
            (
                "WORKER_ERROR",
                {
                    "status": status,
                    "execution_device": "unknown",
                    "threshold": None,
                    "metrics": None,
                    "resources": None,
                    "error_message": f"{type(exc).__name__}: {exc}",
                },
            )
        )
        result_queue.put(("DONE", None))


def _save_folds_bundle(
    path: Path,
    prepared_folds: list[tuple[int, Any, Any, Any]],
) -> None:
    """Serialize pre-split fold arrays once per dataset/size into an uncompressed .npz bundle."""
    arrays: dict[str, np.ndarray] = {}
    for f_idx, X_tr, X_te, y_te in prepared_folds:
        arrays[f"X_train_{f_idx}"] = np.asarray(X_tr, dtype=np.float32)
        arrays[f"X_test_{f_idx}"] = np.asarray(X_te, dtype=np.float32)
        arrays[f"y_test_{f_idx}"] = np.asarray(y_te)
    np.savez(path, **arrays)


class IsolatedUnitRunner:
    """Executes RQ4 units in-process, single-unit spawn, or persistent model-scoped workers."""

    def __init__(
        self,
        *,
        model_factory: ModelAdapterFactoryPort | None = None,
        resource_tracker: PsutilResourceTracker | None = None,
        metric_evaluator: MetricEvaluatorPort | None = None,
        repo_root: str | Path | None = None,
    ) -> None:
        self._model_factory = model_factory if model_factory is not None else ModelAdapterFactory()
        self._resource_tracker = (
            resource_tracker if resource_tracker is not None else PsutilResourceTracker(run_gc=True)
        )
        self._metric_evaluator = (
            metric_evaluator if metric_evaluator is not None else SklearnMetricEvaluator()
        )
        self._repo_root = str(
            Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[3]
        )

    @staticmethod
    def resolve_worker_topology(
        *,
        max_cpu_workers: int = 0,
        model_threads: int = 1,
    ) -> tuple[int, list[int]]:
        """Resolve disjoint physical-core CPU worker count and core IDs."""
        return resolve_cpu_worker_topology(
            max_cpu_workers=max_cpu_workers,
            model_threads=model_threads,
        )

    @staticmethod
    def prepare_folds_bundle(
        bundle_path: str | Path,
        prepared_folds: list[tuple[int, Any, Any, Any]],
    ) -> None:
        """Persist pre-split folds once per dataset/size for zero-copy sharing across model workers."""
        _save_folds_bundle(Path(bundle_path), prepared_folds)

    def calibrate_parallel(
        self,
        *,
        requested_workers: int,
        phys_cores: list[int],
        model_threads: int = 1,
        max_drift_pct: float = 15.0,
    ) -> RQ4ParallelCalibrationReport:
        """Measure serial (W=1) vs. disjoint physical-core parallel timing drift."""
        return run_parallel_calibration(
            self,
            requested_workers=requested_workers,
            phys_cores=phys_cores,
            model_threads=model_threads,
            max_drift_pct=max_drift_pct,
        )

    def execute_unit(
        self,
        *,
        spec: ModelSpec,
        hardware: HardwareProfile,
        seed: int,
        X_train_normal: Any,
        X_test: Any,
        y_test: Any,
        calibration_nu: float,
        effective_processors: int,
        fit_timeout_sec: float | None = None,
        predict_timeout_sec: float | None = None,
        poll_interval_ms: float = 15.0,
        use_subprocess: bool = False,
        is_warmup: bool = False,
        core_ids: list[int] | None = None,
        concurrent_workers: int = 1,
    ) -> UnitExecutionOutcome:
        X_tr = np.asarray(X_train_normal, dtype=np.float32)
        X_te = np.asarray(X_test, dtype=np.float32)
        y_te = np.asarray(y_test)

        if not use_subprocess:
            return _execute_in_current_process(
                spec=spec,
                hardware=hardware,
                seed=seed,
                X_train_normal=X_tr,
                X_test=X_te,
                y_test=y_te,
                calibration_nu=calibration_nu,
                effective_processors=effective_processors,
                fit_timeout_sec=fit_timeout_sec,
                predict_timeout_sec=predict_timeout_sec,
                poll_interval_ms=poll_interval_ms,
                is_warmup=is_warmup,
                model_factory=self._model_factory,
                resource_tracker=self._resource_tracker,
                metric_evaluator=self._metric_evaluator,
                worker_core_id=int(core_ids[0]) if core_ids else None,
                model_threads=resolve_effective_model_n_jobs(spec, effective_processors),
                concurrent_workers=concurrent_workers,
            )

        return self._execute_in_spawn_subprocess(
            spec=spec,
            hardware=hardware,
            seed=seed,
            X_train_normal=X_tr,
            X_test=X_te,
            y_test=y_te,
            calibration_nu=calibration_nu,
            effective_processors=effective_processors,
            fit_timeout_sec=fit_timeout_sec,
            predict_timeout_sec=predict_timeout_sec,
            poll_interval_ms=poll_interval_ms,
            is_warmup=is_warmup,
            core_ids=core_ids,
            concurrent_workers=concurrent_workers,
        )

    def execute_model_batch(
        self,
        *,
        spec: ModelSpec,
        hardware: HardwareProfile,
        folds_npz_path: str | Path,
        units_todo: list[tuple[int, int, int]],
        calibration_nu: float,
        model_threads: int = 1,
        core_ids: list[int] | None = None,
        concurrent_workers: int = 1,
        warmup_runs: int = 1,
        fit_timeout_sec: float | None = None,
        predict_timeout_sec: float | None = None,
        poll_interval_ms: float = 15.0,
        heap_drift_recycle_mb: float = 64.0,
        sync_barrier: Any | None = None,
        on_unit_complete: Callable[[int, int, int, UnitExecutionOutcome], None] | None = None,
    ) -> list[tuple[int, int, int, UnitExecutionOutcome]]:
        """Execute all pending units for one model in a persistent, core-pinned worker process."""
        if not units_todo:
            return []

        ctx = multiprocessing.get_context("spawn")
        completed: list[tuple[int, int, int, UnitExecutionOutcome]] = []
        cursor_idx = 0
        remaining_warmup = max(0, int(warmup_runs))

        while cursor_idx < len(units_todo):
            slice_todo = units_todo[cursor_idx:]
            batch_out, next_rel_idx, stop_all = self._run_persistent_worker_slice(
                ctx=ctx,
                spec=spec,
                hardware=hardware,
                folds_npz_path=str(folds_npz_path),
                units_todo=slice_todo,
                calibration_nu=calibration_nu,
                model_threads=model_threads,
                core_ids=core_ids,
                concurrent_workers=concurrent_workers,
                warmup_runs=remaining_warmup,
                fit_timeout_sec=fit_timeout_sec,
                predict_timeout_sec=predict_timeout_sec,
                poll_interval_ms=poll_interval_ms,
                heap_drift_recycle_mb=heap_drift_recycle_mb,
                sync_barrier=sync_barrier if cursor_idx == 0 else None,
                on_unit_complete=on_unit_complete,
            )
            completed.extend(batch_out)
            remaining_warmup = 0  # Warmup already ran on the initial worker slice
            if stop_all or next_rel_idx >= len(slice_todo):
                break
            cursor_idx += next_rel_idx

        return completed

    def _run_persistent_worker_slice(
        self,
        *,
        ctx: multiprocessing.context.BaseContext,
        spec: ModelSpec,
        hardware: HardwareProfile,
        folds_npz_path: str,
        units_todo: list[tuple[int, int, int]],
        calibration_nu: float,
        model_threads: int,
        core_ids: list[int] | None,
        concurrent_workers: int,
        warmup_runs: int,
        fit_timeout_sec: float | None,
        predict_timeout_sec: float | None,
        poll_interval_ms: float,
        heap_drift_recycle_mb: float,
        sync_barrier: Any | None,
        on_unit_complete: Callable[[int, int, int, UnitExecutionOutcome], None] | None,
    ) -> tuple[list[tuple[int, int, int, UnitExecutionOutcome]], int, bool]:
        results: list[tuple[int, int, int, UnitExecutionOutcome]] = []
        with tempfile.TemporaryDirectory(prefix="sff_rq4_pmw_") as tmp_dir:
            task_json = Path(tmp_dir) / "task.json"
            safe_threads = resolve_effective_model_n_jobs(spec, model_threads)
            task_payload = {
                "repo_root": self._repo_root,
                "spec": asdict(spec),
                "hardware": asdict(hardware),
                "units_todo": [[int(f), int(r), int(s)] for (f, r, s) in units_todo],
                "calibration_nu": float(calibration_nu),
                "model_threads": safe_threads,
                "core_ids": list(core_ids) if core_ids else None,
                "concurrent_workers": int(concurrent_workers),
                "warmup_runs": int(warmup_runs),
                "fit_timeout_sec": fit_timeout_sec,
                "predict_timeout_sec": predict_timeout_sec,
                "poll_interval_ms": float(poll_interval_ms),
                "heap_drift_recycle_mb": float(heap_drift_recycle_mb),
            }
            task_json.write_text(json.dumps(task_payload), encoding="utf-8")

            result_queue = ctx.Queue()
            phase_state = ctx.Value("i", _PHASE_INIT)
            unit_seq = ctx.Value("i", 0)
            proc = ctx.Process(
                target=_rq4_persistent_model_worker,
                args=(str(task_json), folds_npz_path, result_queue, phase_state, unit_seq, sync_barrier),
            )
            with _SPAWN_ENV_LOCK:
                t_str = str(safe_threads)
                prev_env = {k: os.environ.get(k) for k in _THREAD_ENV_VARS}
                try:
                    for k in _THREAD_ENV_VARS:
                        os.environ[k] = t_str
                    proc.start()
                finally:
                    for k, old_v in prev_env.items():
                        if old_v is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = old_v

            last_seq = -1
            last_phase = _PHASE_INIT
            phase_started_at = time.monotonic()
            timed_out_msg: str | None = None
            worker_done = False
            needs_recycle = False
            warmup_failed_outcome: UnitExecutionOutcome | None = None
            worker_error_outcome: UnitExecutionOutcome | None = None
            next_idx = 0

            def _drain_queue() -> None:
                nonlocal worker_done, needs_recycle, warmup_failed_outcome, worker_error_outcome, next_idx
                while True:
                    try:
                        msg = result_queue.get_nowait()
                    except queue.Empty:
                        break
                    tag = msg[0]
                    if tag == "UNIT":
                        _, idx, f_idx, r_idx, seed, raw_out, rec_flag = msg
                        outcome = _outcome_from_json(raw_out)
                        results.append((int(f_idx), int(r_idx), int(seed), outcome))
                        if on_unit_complete is not None:
                            on_unit_complete(int(f_idx), int(r_idx), int(seed), outcome)
                        next_idx = max(next_idx, int(idx) + 1)
                        if rec_flag:
                            needs_recycle = True
                    elif tag == "WARMUP_FAIL":
                        warmup_failed_outcome = _outcome_from_json(msg[1])
                    elif tag == "WORKER_ERROR":
                        worker_error_outcome = _outcome_from_json(msg[1])
                    elif tag == "DONE":
                        worker_done = True

            while proc.is_alive():
                try:
                    msg = result_queue.get(timeout=0.08)
                    tag = msg[0]
                    if tag == "UNIT":
                        _, idx, f_idx, r_idx, seed, raw_out, rec_flag = msg
                        outcome = _outcome_from_json(raw_out)
                        results.append((int(f_idx), int(r_idx), int(seed), outcome))
                        if on_unit_complete is not None:
                            on_unit_complete(int(f_idx), int(r_idx), int(seed), outcome)
                        next_idx = max(next_idx, int(idx) + 1)
                        if rec_flag:
                            needs_recycle = True
                    elif tag == "WARMUP_FAIL":
                        warmup_failed_outcome = _outcome_from_json(msg[1])
                    elif tag == "WORKER_ERROR":
                        worker_error_outcome = _outcome_from_json(msg[1])
                    elif tag == "DONE":
                        worker_done = True
                        break
                except queue.Empty:
                    pass

                cur_seq = int(unit_seq.value)
                cur_phase = int(phase_state.value)
                now = time.monotonic()
                if cur_seq != last_seq or cur_phase != last_phase:
                    last_seq = cur_seq
                    last_phase = cur_phase
                    phase_started_at = now
                elapsed_phase = now - phase_started_at

                if cur_seq == 0 and cur_phase == _PHASE_INIT and elapsed_phase > _STARTUP_GRACE_SEC:
                    timed_out_msg = (
                        f"Persistent worker exceeded startup grace {_STARTUP_GRACE_SEC:.0f}s."
                    )
                elif (
                    cur_phase == _PHASE_FITTING
                    and fit_timeout_sec is not None
                    and elapsed_phase > fit_timeout_sec
                ):
                    timed_out_msg = (
                        f"Subprocess fit() exceeded fit_timeout_sec={fit_timeout_sec:.1f}s "
                        f"(wall={elapsed_phase:.1f}s)."
                    )
                elif (
                    cur_phase == _PHASE_SCORING
                    and predict_timeout_sec is not None
                    and elapsed_phase > predict_timeout_sec
                ):
                    timed_out_msg = (
                        f"Subprocess predict() exceeded predict_timeout_sec={predict_timeout_sec:.1f}s "
                        f"(wall={elapsed_phase:.1f}s)."
                    )

                if timed_out_msg is not None:
                    proc.terminate()
                    proc.join(timeout=2.0)
                    if proc.is_alive():
                        proc.kill()
                        proc.join(timeout=2.0)
                    break

            proc.join(timeout=5.0)
            _drain_queue()
            try:
                result_queue.close()
                result_queue.join_thread()
            except Exception:
                pass

            if timed_out_msg is not None:
                bd_outcome = UnitExecutionOutcome(
                    status="TIMEOUT",
                    execution_device=hardware.device,
                    error_message=timed_out_msg,
                )
                self._fill_remaining_after_breakdown(
                    units_todo[next_idx:], bd_outcome, results, on_unit_complete
                )
                return results, len(units_todo), True

            if warmup_failed_outcome is not None:
                self._fill_remaining_after_breakdown(
                    units_todo[next_idx:], warmup_failed_outcome, results, on_unit_complete
                )
                return results, len(units_todo), True

            if worker_error_outcome is not None:
                self._fill_remaining_after_breakdown(
                    units_todo[next_idx:], worker_error_outcome, results, on_unit_complete
                )
                return results, len(units_todo), True

            if results and results[-1][3].status in ("OOM", "TIMEOUT"):
                bd = results[-1][3]
                self._fill_remaining_after_breakdown(
                    units_todo[next_idx:], bd, results, on_unit_complete, first_as_skipped=True
                )
                return results, len(units_todo), True

            if not worker_done and next_idx < len(units_todo):
                exit_code = proc.exitcode
                if exit_code in (-9, 137, -1073741571, -1073741819):
                    crash_out = UnitExecutionOutcome(
                        status="OOM",
                        execution_device=hardware.device,
                        error_message=f"Worker process killed by OS (exitcode={exit_code}, likely OOM).",
                    )
                else:
                    crash_out = UnitExecutionOutcome(
                        status="FAILED",
                        execution_device=hardware.device,
                        error_message=f"Worker process exited prematurely (exitcode={exit_code}).",
                    )
                self._fill_remaining_after_breakdown(
                    units_todo[next_idx:], crash_out, results, on_unit_complete
                )
                return results, len(units_todo), True

            if needs_recycle and next_idx < len(units_todo):
                return results, next_idx, False

            return results, len(units_todo), True

    @staticmethod
    def _fill_remaining_after_breakdown(
        remaining: list[tuple[int, int, int]],
        first_outcome: UnitExecutionOutcome,
        results: list[tuple[int, int, int, UnitExecutionOutcome]],
        on_unit_complete: Callable[[int, int, int, UnitExecutionOutcome], None] | None,
        *,
        first_as_skipped: bool = False,
    ) -> None:
        for i, (f_idx, r_idx, seed) in enumerate(remaining):
            if i == 0 and not first_as_skipped:
                out = first_outcome
            else:
                out = UnitExecutionOutcome(
                    status="SKIPPED_AFTER_FAILURE",
                    execution_device=first_outcome.execution_device,
                    error_message=first_outcome.error_message,
                )
            results.append((int(f_idx), int(r_idx), int(seed), out))
            if on_unit_complete is not None:
                on_unit_complete(int(f_idx), int(r_idx), int(seed), out)

    def _execute_in_spawn_subprocess(
        self,
        *,
        spec: ModelSpec,
        hardware: HardwareProfile,
        seed: int,
        X_train_normal: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        calibration_nu: float,
        effective_processors: int,
        fit_timeout_sec: float | None,
        predict_timeout_sec: float | None,
        poll_interval_ms: float,
        is_warmup: bool,
        core_ids: list[int] | None = None,
        concurrent_workers: int = 1,
    ) -> UnitExecutionOutcome:
        ctx = multiprocessing.get_context("spawn")
        safe_threads = resolve_effective_model_n_jobs(spec, effective_processors)
        with tempfile.TemporaryDirectory(prefix="sff_rq4_iso_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            data_npz = tmp_path / "data.npz"
            task_json = tmp_path / "task.json"
            result_json = tmp_path / "result.json"

            np.savez(data_npz, X_train=X_train_normal, X_test=X_test, y_test=y_test)
            task_payload = {
                "repo_root": self._repo_root,
                "spec": asdict(spec),
                "hardware": asdict(hardware),
                "seed": int(seed),
                "calibration_nu": float(calibration_nu),
                "effective_processors": int(safe_threads),
                "core_ids": list(core_ids) if core_ids else None,
                "concurrent_workers": int(concurrent_workers),
                "fit_timeout_sec": fit_timeout_sec,
                "predict_timeout_sec": predict_timeout_sec,
                "poll_interval_ms": float(poll_interval_ms),
                "is_warmup": bool(is_warmup),
            }
            task_json.write_text(json.dumps(task_payload), encoding="utf-8")

            phase_state = ctx.Value("i", _PHASE_INIT)
            proc = ctx.Process(
                target=_rq4_subprocess_worker,
                args=(str(task_json), str(data_npz), str(result_json), phase_state),
            )
            with _SPAWN_ENV_LOCK:
                t_str = str(safe_threads)
                prev_env = {k: os.environ.get(k) for k in _THREAD_ENV_VARS}
                try:
                    for k in _THREAD_ENV_VARS:
                        os.environ[k] = t_str
                    proc.start()
                finally:
                    for k, old_v in prev_env.items():
                        if old_v is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = old_v

            last_phase = _PHASE_INIT
            phase_started_at = time.monotonic()
            timed_out_msg: str | None = None

            while proc.is_alive():
                proc.join(timeout=0.1)
                cur_phase = int(phase_state.value)
                now = time.monotonic()
                if cur_phase != last_phase:
                    last_phase = cur_phase
                    phase_started_at = now
                elapsed_phase = now - phase_started_at

                if cur_phase == _PHASE_INIT and elapsed_phase > _STARTUP_GRACE_SEC:
                    timed_out_msg = (
                        f"Subprocess worker exceeded startup grace {_STARTUP_GRACE_SEC:.0f}s."
                    )
                elif (
                    cur_phase == _PHASE_FITTING
                    and fit_timeout_sec is not None
                    and elapsed_phase > fit_timeout_sec
                ):
                    timed_out_msg = (
                        f"Subprocess fit() exceeded fit_timeout_sec={fit_timeout_sec:.1f}s "
                        f"(wall={elapsed_phase:.1f}s)."
                    )
                elif (
                    cur_phase == _PHASE_SCORING
                    and predict_timeout_sec is not None
                    and elapsed_phase > predict_timeout_sec
                ):
                    timed_out_msg = (
                        f"Subprocess predict() exceeded predict_timeout_sec={predict_timeout_sec:.1f}s "
                        f"(wall={elapsed_phase:.1f}s)."
                    )

                if timed_out_msg is not None:
                    proc.terminate()
                    proc.join(timeout=2.0)
                    if proc.is_alive():
                        proc.kill()
                        proc.join(timeout=2.0)
                    return UnitExecutionOutcome(
                        status="TIMEOUT",
                        execution_device=hardware.device,
                        error_message=timed_out_msg,
                    )

            if result_json.is_file():
                try:
                    raw = json.loads(result_json.read_text(encoding="utf-8"))
                    return _outcome_from_json(raw)
                except Exception as exc:
                    return UnitExecutionOutcome(
                        status="FAILED",
                        execution_device=hardware.device,
                        error_message=f"Corrupt subprocess result JSON: {exc}",
                    )

            exit_code = proc.exitcode
            if exit_code in (-9, 137, -1073741571, -1073741819):
                return UnitExecutionOutcome(
                    status="OOM",
                    execution_device=hardware.device,
                    error_message=f"Worker process killed by OS (exitcode={exit_code}, likely OOM).",
                )
            return UnitExecutionOutcome(
                status="FAILED",
                execution_device=hardware.device,
                error_message=f"Worker process exited without result (exitcode={exit_code}).",
            )


def run_parallel_calibration(
    unit_runner: IsolatedUnitRunner,
    *,
    requested_workers: int,
    phys_cores: list[int],
    model_threads: int = 1,
    max_drift_pct: float = 15.0,
    sample_size: int = 3_000,
    n_features: int = 10,
    repeats: int = 4,
) -> RQ4ParallelCalibrationReport:
    """Empirically verify timing drift between serial (W=1) and W disjoint physical-core workers."""
    if requested_workers <= 1:
        return RQ4ParallelCalibrationReport(
            requested_workers=1,
            effective_workers=1,
            model_threads=model_threads,
            reference_model="SFF_OD",
            sample_size=sample_size,
            serial_time_sec=None,
            parallel_time_sec=None,
            drift_pct=0.0,
            stepped_down=False,
            status="SKIPPED",
            notes="Serial mode (W=1); parallel drift calibration skipped.",
        )

    rng = np.random.default_rng(42)
    n_train = int(sample_size * 0.8)
    n_test = sample_size - n_train
    X_tr = rng.standard_normal((n_train, n_features)).astype(np.float32)
    X_te = rng.standard_normal((n_test, n_features)).astype(np.float32)
    y_te = np.zeros(n_test, dtype=np.int32)
    y_te[: max(2, n_test // 10)] = 1

    cal_spec = ModelSpec(
        name="SFF_OD",
        group="sff_od",
        family="spectral",
        adapter="sff_od",
        deterministic=True,
        device_policy="cpu",
        params={"k_neighbors": 10, "gamma": 1e-3, "metric": "binary"},
    )
    cal_hw = HardwareProfile(name="cpu_only", device="cpu", num_workers=model_threads)
    units_todo = [(1, r, 42) for r in range(1, max(2, repeats) + 1)]

    with tempfile.TemporaryDirectory(prefix="sff_rq4_cal_") as tmp_dir:
        folds_path = Path(tmp_dir) / "cal_folds.npz"
        _save_folds_bundle(folds_path, [(1, X_tr, X_te, y_te)])

        # 1. Serial baseline (W=1) on first physical core
        serial_outcomes = unit_runner.execute_model_batch(
            spec=cal_spec,
            hardware=cal_hw,
            folds_npz_path=folds_path,
            units_todo=units_todo,
            calibration_nu=0.1,
            model_threads=model_threads,
            core_ids=phys_cores[:model_threads],
            concurrent_workers=1,
            warmup_runs=1,
            poll_interval_ms=25.0,
        )
        serial_times = [
            o.resources.time_total
            for _, _, _, o in serial_outcomes
            if o.status == "OK" and o.resources is not None
        ]
        if not serial_times:
            return RQ4ParallelCalibrationReport(
                requested_workers=requested_workers,
                effective_workers=1,
                model_threads=model_threads,
                reference_model="SFF_OD",
                sample_size=sample_size,
                serial_time_sec=None,
                parallel_time_sec=None,
                drift_pct=None,
                stepped_down=True,
                status="STEPPED_DOWN",
                notes="Serial calibration probe produced no valid timings; falling back to W=1.",
            )
        serial_med = float(statistics.median(serial_times))

        # 2. Parallel probe across candidate W, stepping down by 1 if drift > max_drift_pct
        cand_w = requested_workers
        last_par_med: float | None = None
        last_drift: float | None = None
        while cand_w > 1:
            from concurrent.futures import ThreadPoolExecutor

            ctx = multiprocessing.get_context("spawn")
            barrier = ctx.Barrier(cand_w)

            def _run_slot(slot_idx: int) -> list[float]:
                c_slice = phys_cores[slot_idx * model_threads : (slot_idx + 1) * model_threads]
                outs = unit_runner.execute_model_batch(
                    spec=cal_spec,
                    hardware=cal_hw,
                    folds_npz_path=folds_path,
                    units_todo=units_todo,
                    calibration_nu=0.1,
                    model_threads=model_threads,
                    core_ids=c_slice,
                    concurrent_workers=cand_w,
                    warmup_runs=1,
                    poll_interval_ms=25.0,
                    sync_barrier=barrier,
                )
                return [
                    o.resources.time_total
                    for _, _, _, o in outs
                    if o.status == "OK" and o.resources is not None
                ]

            with ThreadPoolExecutor(max_workers=cand_w) as pool:
                slot_lists = list(pool.map(_run_slot, range(cand_w)))
            par_times = [t for lst in slot_lists for t in lst]
            if not par_times:
                cand_w -= 1
                continue

            par_med = float(statistics.median(par_times))
            drift_pct = ((par_med - serial_med) / max(serial_med, 1e-6)) * 100.0
            last_par_med = par_med
            last_drift = drift_pct
            if drift_pct <= max_drift_pct:
                stepped = cand_w < requested_workers
                return RQ4ParallelCalibrationReport(
                    requested_workers=requested_workers,
                    effective_workers=cand_w,
                    model_threads=model_threads,
                    reference_model="SFF_OD",
                    sample_size=sample_size,
                    serial_time_sec=serial_med,
                    parallel_time_sec=par_med,
                    drift_pct=drift_pct,
                    stepped_down=stepped,
                    status="STEPPED_DOWN" if stepped else "OK",
                    notes=(
                        f"Verified W={cand_w} disjoint physical-core workers: "
                        f"serial={serial_med:.4f}s vs parallel={par_med:.4f}s "
                        f"(drift={drift_pct:+.2f}% <= {max_drift_pct:.1f}%)."
                    ),
                )
            cand_w -= 1

        return RQ4ParallelCalibrationReport(
            requested_workers=requested_workers,
            effective_workers=1,
            model_threads=model_threads,
            reference_model="SFF_OD",
            sample_size=sample_size,
            serial_time_sec=serial_med,
            parallel_time_sec=last_par_med,
            drift_pct=last_drift,
            stepped_down=True,
            status="STEPPED_DOWN",
            notes=(
                f"Parallel drift exceeded {max_drift_pct:.1f}% (last drift={last_drift:+.2f}%); "
                "auto-stepped down to W=1."
                if last_drift is not None
                else "Auto-stepped down to W=1."
            ),
        )

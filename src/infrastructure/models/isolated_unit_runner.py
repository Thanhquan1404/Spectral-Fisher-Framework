"""Cross-platform isolated execution runner for RQ4 timing, RSS/VRAM profiling, and OOM/timeout guards."""

from __future__ import annotations

import gc
import json
import multiprocessing
import os
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from src.domain.entities.experiment_config import HardwareProfile, ModelSpec
from src.domain.entities.experiment_results import (
    EvaluationMetrics,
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
_PHASE_FITTING = 1
_PHASE_SCORING = 2
_PHASE_DONE = 3


def is_oom_exception(exc: BaseException) -> bool:
    """Detect Python MemoryError, NumPy allocation failures, and PyTorch CUDA OOM errors."""
    if isinstance(exc, MemoryError):
        return True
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
    if "cuda" in device:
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
) -> UnitExecutionOutcome:
    n_features = int(X_train_normal.shape[1])
    n_train = int(X_train_normal.shape[0])
    n_test = int(X_test.shape[0])
    resolved_device = hardware.device

    try:
        detector = model_factory.create_detector(
            spec,
            hardware=hardware,
            seed=seed,
            params_override={
                "in_features": n_features,
                "n_features": n_features,
                "n_jobs": effective_processors,
            },
        )
        resolved_device = detector.resolved_device

        if phase_state is not None:
            phase_state.value = _PHASE_FITTING

        (
            _,
            time_train,
            train_peak_rss,
            train_delta_rss,
            train_peak_delta,
            train_vram,
        ) = resource_tracker.measure_call_detailed(
            lambda: detector.fit(X_train_normal),
            sync_cuda=True,
            poll_interval_ms=poll_interval_ms,
            track_vram=("cuda" in resolved_device),
        )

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
            test_peak_rss,
            test_delta_rss,
            test_peak_delta,
            test_vram,
        ) = resource_tracker.measure_call_detailed(
            lambda: detector.decision_function(X_test),
            sync_cuda=True,
            poll_interval_ms=poll_interval_ms,
            track_vram=("cuda" in resolved_device),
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

        peak_vram_vals = [v for v in (train_vram, test_vram) if v is not None]
        peak_vram_mb = max(peak_vram_vals) if peak_vram_vals else None
        train_sps = float(n_train / max(time_train, 1e-9))
        test_sps = float(n_test / max(time_test, 1e-9))

        resources = UnitResourceMetrics(
            time_train=time_train,
            time_test=time_test,
            time_total=time_train + time_test,
            peak_memory_mb=max(train_peak_rss, test_peak_rss),
            memory_delta_mb=max(train_delta_rss, test_delta_rss, 0.0),
            peak_memory_delta_mb=max(train_peak_delta, test_peak_delta, 0.0),
            peak_vram_mb=peak_vram_mb,
            train_throughput_sps=train_sps,
            test_throughput_sps=test_sps,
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
        _clear_memory(resolved_device)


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

        with np.load(data_npz_path, allow_pickle=False) as arr:
            X_train = np.array(arr["X_train"], copy=True)
            X_test = np.array(arr["X_test"], copy=True)
            y_test = np.array(arr["y_test"], copy=True)

        spec = ModelSpec(**task["spec"])
        hardware = HardwareProfile(**task["hardware"])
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
        )
        payload = {
            "status": outcome.status,
            "execution_device": outcome.execution_device,
            "threshold": outcome.threshold,
            "metrics": asdict(outcome.metrics) if outcome.metrics is not None else None,
            "resources": asdict(outcome.resources) if outcome.resources is not None else None,
            "error_message": outcome.error_message,
        }
        Path(result_json_path).write_text(json.dumps(payload), encoding="utf-8")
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


def _outcome_from_json(raw: dict[str, Any]) -> UnitExecutionOutcome:
    m_raw = raw.get("metrics")
    metrics = EvaluationMetrics(**m_raw) if isinstance(m_raw, dict) else None
    r_raw = raw.get("resources")
    resources = UnitResourceMetrics(**r_raw) if isinstance(r_raw, dict) else None
    return UnitExecutionOutcome(
        status=str(raw.get("status", "FAILED")),
        execution_device=str(raw.get("execution_device", "cpu")),
        threshold=float(raw["threshold"]) if raw.get("threshold") is not None else None,
        metrics=metrics,
        resources=resources,
        error_message=raw.get("error_message"),
    )


class IsolatedUnitRunner:
    """Executes RQ4 fit/predict units in-process or in a cross-platform spawn subprocess."""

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
        )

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
    ) -> UnitExecutionOutcome:
        ctx = multiprocessing.get_context("spawn")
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
                "effective_processors": int(effective_processors),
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
            proc.start()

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
            # -9 (SIGKILL) / 137 (128+9) on Linux/macOS or Windows memory/abort codes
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

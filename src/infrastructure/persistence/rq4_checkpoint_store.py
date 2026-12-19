"""Atomic thread-safe append-only JSONL checkpoint store for RQ4 units with resume support."""

from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.domain.entities.experiment_results import (
    EvaluationMetrics,
    RQ4UnitResult,
    UnitResourceMetrics,
)

RQ4UnitKey = tuple[str, str, int, str, int, int, int]


def make_rq4_unit_key(unit: RQ4UnitResult) -> RQ4UnitKey:
    """Return canonical deduplication key for one RQ4 unit."""
    return (
        unit.rq4_mode,
        unit.dataset_name,
        int(unit.sample_size),
        unit.model_name,
        int(unit.fold_index),
        int(unit.repeat_index),
        int(unit.seed),
    )


def _opt_float(raw: dict[str, Any], key: str) -> float | None:
    val = raw.get(key)
    return float(val) if val is not None else None


def _opt_int(raw: dict[str, Any], key: str) -> int | None:
    val = raw.get(key)
    return int(val) if val is not None else None


def _dict_to_rq4_unit(raw: dict[str, Any]) -> RQ4UnitResult:
    m_raw = raw.get("metrics")
    metrics = (
        EvaluationMetrics(
            aucroc=float(m_raw["aucroc"]) if m_raw.get("aucroc") is not None else None,
            aucpr=float(m_raw["aucpr"]) if m_raw.get("aucpr") is not None else None,
            accuracy=float(m_raw.get("accuracy", 0.0)),
            mcc=float(m_raw.get("mcc", 0.0)),
            f1=float(m_raw.get("f1", 0.0)),
            precision=float(m_raw.get("precision", 0.0)),
            recall=float(m_raw.get("recall", 0.0)),
        )
        if isinstance(m_raw, dict)
        else None
    )

    r_raw = raw.get("resources")
    resources = (
        UnitResourceMetrics(
            time_train=float(r_raw.get("time_train", 0.0)),
            time_test=float(r_raw.get("time_test", 0.0)),
            time_total=float(r_raw.get("time_total", 0.0)),
            peak_memory_mb=float(r_raw.get("peak_memory_mb", 0.0)),
            memory_delta_mb=float(r_raw.get("memory_delta_mb", 0.0)),
            peak_memory_delta_mb=_opt_float(r_raw, "peak_memory_delta_mb"),
            peak_vram_mb=_opt_float(r_raw, "peak_vram_mb"),
            train_throughput_sps=_opt_float(r_raw, "train_throughput_sps"),
            test_throughput_sps=_opt_float(r_raw, "test_throughput_sps"),
            baseline_rss_mb=_opt_float(r_raw, "baseline_rss_mb"),
            load_time_sec=_opt_float(r_raw, "load_time_sec"),
            load_peak_rss_mb=_opt_float(r_raw, "load_peak_rss_mb"),
            load_memory_delta_mb=_opt_float(r_raw, "load_memory_delta_mb"),
            fit_peak_rss_mb=_opt_float(r_raw, "fit_peak_rss_mb"),
            fit_memory_delta_mb=_opt_float(r_raw, "fit_memory_delta_mb"),
            fit_peak_memory_delta_mb=_opt_float(r_raw, "fit_peak_memory_delta_mb"),
            fit_peak_vram_mb=_opt_float(r_raw, "fit_peak_vram_mb"),
            predict_peak_rss_mb=_opt_float(r_raw, "predict_peak_rss_mb"),
            predict_memory_delta_mb=_opt_float(r_raw, "predict_memory_delta_mb"),
            predict_peak_memory_delta_mb=_opt_float(r_raw, "predict_peak_memory_delta_mb"),
            predict_peak_vram_mb=_opt_float(r_raw, "predict_peak_vram_mb"),
            worker_core_id=_opt_int(r_raw, "worker_core_id"),
            model_threads=_opt_int(r_raw, "model_threads"),
            concurrent_workers=_opt_int(r_raw, "concurrent_workers"),
        )
        if isinstance(r_raw, dict)
        else None
    )

    return RQ4UnitResult(
        run_id=str(raw["run_id"]),
        rq4_mode=str(raw["rq4_mode"]),
        dataset_name=str(raw["dataset_name"]),
        sample_size=int(raw["sample_size"]),
        n_train_samples=int(raw.get("n_train_samples", 0)),
        n_test_samples=int(raw.get("n_test_samples", 0)),
        n_features=int(raw.get("n_features", 0)),
        model_name=str(raw["model_name"]),
        model_family=str(raw.get("model_family", "")),
        deterministic=bool(raw.get("deterministic", False)),
        fold_index=int(raw["fold_index"]),
        repeat_index=int(raw.get("repeat_index", 1)),
        seed=int(raw["seed"]),
        host_tag=str(raw.get("host_tag", "default")),
        execution_device=str(raw.get("execution_device", "cpu")),
        threshold=float(raw["threshold"]) if raw.get("threshold") is not None else None,
        metrics=metrics,
        resources=resources,
        status=str(raw.get("status", "OK")),
        error_message=raw.get("error_message"),
    )


class RQ4CheckpointStore:
    """Manages crash-resilient, thread-safe streaming JSONL checkpointing of RQ4 unit results."""

    def __init__(self, checkpoints_dir: str | Path) -> None:
        self.dir = Path(checkpoints_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()

    def _file_path(self, rq4_mode: str) -> Path:
        return self.dir / f"rq4_{rq4_mode}_units.jsonl"

    def record_unit(self, unit: RQ4UnitResult) -> None:
        """Atomically append a single RQ4 unit result to the mode-specific JSONL ledger."""
        path = self._file_path(unit.rq4_mode)
        line = json.dumps(asdict(unit), ensure_ascii=False) + "\n"
        with self._write_lock:
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())

    def load_completed_units(self, rq4_mode: str) -> dict[RQ4UnitKey, RQ4UnitResult]:
        """Load previously completed RQ4 units keyed by canonical 7-tuple."""
        path = self._file_path(rq4_mode)
        completed: dict[RQ4UnitKey, RQ4UnitResult] = {}
        if not path.is_file():
            return completed

        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    raw = json.loads(stripped)
                    unit = _dict_to_rq4_unit(raw)
                    completed[make_rq4_unit_key(unit)] = unit
                except Exception:
                    continue
        return completed

    def drop_incomplete_units(self, rq4_mode: str) -> tuple[int, int]:
        """Atomically prune non-OK units from the JSONL ledger for clean retry on resume.

        Returns ``(kept_ok_count, dropped_non_ok_count)``.
        """
        path = self._file_path(rq4_mode)
        if not path.is_file():
            return 0, 0

        with self._write_lock:
            completed: dict[RQ4UnitKey, RQ4UnitResult] = {}
            with open(path, "r", encoding="utf-8") as handle:
                for line in handle:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        raw = json.loads(stripped)
                        unit = _dict_to_rq4_unit(raw)
                        completed[make_rq4_unit_key(unit)] = unit
                    except Exception:
                        continue

            ok_units = [u for u in completed.values() if u.status == "OK"]
            dropped = len(completed) - len(ok_units)
            if dropped > 0:
                tmp_path = path.with_suffix(".jsonl.tmp")
                with open(tmp_path, "w", encoding="utf-8") as handle:
                    for unit in ok_units:
                        handle.write(json.dumps(asdict(unit), ensure_ascii=False) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp_path, path)
            return len(ok_units), dropped

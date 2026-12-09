"""Atomic append-only JSONL checkpoint store for RQ2 robustness units with resume support."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.domain.entities.experiment_results import (
    EvaluationMetrics,
    RQ2UnitResult,
    UnitResourceMetrics,
)


def _unit_to_dict(unit: RQ2UnitResult) -> dict[str, Any]:
    raw = asdict(unit)
    return raw


def _dict_to_unit(raw: dict[str, Any]) -> RQ2UnitResult:
    m_raw = raw.get("metrics")
    metrics = (
        EvaluationMetrics(
            aucpr=float(m_raw["aucpr"]) if m_raw.get("aucpr") is not None else 0.0,
            aucroc=float(m_raw["aucroc"]) if m_raw.get("aucroc") is not None else 0.0,
            accuracy=float(m_raw.get("accuracy", 0.0)),
            mcc=float(m_raw.get("mcc", 0.0)),
            f1=float(m_raw.get("f1", 0.0)),
            precision=float(m_raw.get("precision", 0.0)),
            recall=float(m_raw.get("recall", 0.0)),
        )
        if m_raw is not None
        else None
    )

    r_raw = raw.get("resources")
    resources = (
        UnitResourceMetrics(
            time_train=float(r_raw.get("time_train", r_raw.get("fit_time_sec", 0.0))),
            time_test=float(r_raw.get("time_test", r_raw.get("test_time_sec", 0.0))),
            time_total=float(r_raw.get("time_total", r_raw.get("total_time_sec", 0.0))),
            peak_memory_mb=float(r_raw.get("peak_memory_mb", 0.0)),
            memory_delta_mb=float(r_raw.get("memory_delta_mb", 0.0)),
        )
        if r_raw is not None
        else None
    )

    return RQ2UnitResult(
        run_id=str(raw["run_id"]),
        dataset_name=str(raw["dataset_name"]),
        model_name=str(raw["model_name"]),
        model_family=str(raw.get("model_family", "")),
        deterministic=bool(raw.get("deterministic", False)),
        stressor=str(raw["stressor"]),
        noise_level=float(raw["noise_level"]),
        fold_index=int(raw["fold_index"]),
        seed=int(raw["seed"]),
        threshold=float(raw["threshold"]) if raw.get("threshold") is not None else None,
        metrics=metrics,
        resources=resources,
        status=str(raw.get("status", "OK")),
        error_message=raw.get("error_message"),
    )


class RQ2CheckpointStore:
    """Manages crash-resilient streaming checkpointing of RQ2 unit results."""

    def __init__(self, checkpoints_dir: str | Path) -> None:
        self.dir = Path(checkpoints_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _file_path(self, stressor_name: str) -> Path:
        return self.dir / f"{stressor_name}_units.jsonl"

    def record_unit(self, unit: RQ2UnitResult) -> None:
        """Atomically append a single unit result to the stressor JSONL ledger."""
        path = self._file_path(unit.stressor)
        payload = _unit_to_dict(unit)
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())

    def load_completed_units(self, stressor_name: str) -> dict[tuple[str, str, float, int, int], RQ2UnitResult]:
        """Load previously completed units keyed by (dataset, model, noise_level, fold, seed)."""
        path = self._file_path(stressor_name)
        completed: dict[tuple[str, str, float, int, int], RQ2UnitResult] = {}
        if not path.exists():
            return completed

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    unit = _dict_to_unit(data)
                    key = (unit.dataset_name, unit.model_name, unit.noise_level, unit.fold_index, unit.seed)
                    completed[key] = unit
                except Exception:
                    continue
        return completed

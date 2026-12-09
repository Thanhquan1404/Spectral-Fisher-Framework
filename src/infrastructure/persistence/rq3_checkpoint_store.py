"""Atomic append-only JSONL checkpoint store for RQ3 synthetic units with resume support."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.domain.entities.experiment_results import (
    EvaluationMetrics,
    RQ3UnitResult,
    UnitResourceMetrics,
)


def _unit_to_dict(unit: RQ3UnitResult) -> dict[str, Any]:
    return asdict(unit)


def _dict_to_unit(raw: dict[str, Any]) -> RQ3UnitResult:
    m_raw = raw.get("metrics")
    metrics = (
        EvaluationMetrics(
            aucpr=float(m_raw["aucpr"]) if m_raw.get("aucpr") is not None else None,
            aucroc=float(m_raw["aucroc"]) if m_raw.get("aucroc") is not None else None,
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

    return RQ3UnitResult(
        run_id=str(raw["run_id"]),
        dataset_name=str(raw["dataset_name"]),
        archetype=str(raw["archetype"]),
        model_name=str(raw["model_name"]),
        model_family=str(raw.get("model_family", "")),
        deterministic=bool(raw.get("deterministic", False)),
        fold_index=int(raw["fold_index"]),
        seed=int(raw["seed"]),
        threshold=float(raw["threshold"]) if raw.get("threshold") is not None else None,
        metrics=metrics,
        resources=resources,
        status=str(raw.get("status", "OK")),
        error_message=raw.get("error_message"),
    )


class RQ3CheckpointStore:
    """Manages crash-resilient streaming checkpointing of RQ3 unit results."""

    def __init__(self, checkpoints_dir: str | Path) -> None:
        self.dir = Path(checkpoints_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _file_path(self, archetype: str) -> Path:
        return self.dir / f"{archetype}_units.jsonl"

    def record_unit(self, unit: RQ3UnitResult) -> None:
        """Atomically append a single unit result to the archetype JSONL ledger."""
        path = self._file_path(unit.archetype)
        payload = _unit_to_dict(unit)
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())

    def load_completed_units(
        self, archetype: str
    ) -> dict[tuple[str, str, int, int], RQ3UnitResult]:
        """Load previously completed units keyed by (dataset_name, model_name, fold_index, seed)."""
        path = self._file_path(archetype)
        completed: dict[tuple[str, str, int, int], RQ3UnitResult] = {}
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
                    key = (unit.dataset_name, unit.model_name, unit.fold_index, unit.seed)
                    completed[key] = unit
                except Exception:
                    continue
        return completed

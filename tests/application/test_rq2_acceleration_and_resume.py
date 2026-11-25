"""Verification tests for RQ2 checkpoint streaming, resume support, and fit-reuse."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from src.domain.entities.experiment_results import (
    EvaluationMetrics,
    RQ2UnitResult,
    UnitResourceMetrics,
)
from src.infrastructure.persistence.rq2_checkpoint_store import RQ2CheckpointStore


def test_checkpoint_store_append_and_load(tmp_path: Path) -> None:
    store = RQ2CheckpointStore(checkpoints_dir=tmp_path / "checkpoints")

    unit1 = RQ2UnitResult(
        run_id="run_test",
        dataset_name="1_ALOI",
        model_name="DRLAD",
        model_family="deep",
        deterministic=False,
        stressor="duplicate_features",
        noise_level=1.0,
        fold_index=1,
        seed=42,
        threshold=0.85,
        metrics=EvaluationMetrics(
            aucpr=0.91,
            aucroc=0.95,
            accuracy=0.88,
            mcc=0.75,
            f1=0.82,
            precision=0.80,
            recall=0.84,
        ),
        resources=UnitResourceMetrics(
            time_train=0.25,
            time_test=0.05,
            time_total=0.30,
            peak_memory_mb=120.0,
            memory_delta_mb=5.0,
        ),
        status="OK",
    )

    store.record_unit(unit1)

    completed = store.load_completed_units("duplicate_features")
    assert len(completed) == 1
    key = ("1_ALOI", "DRLAD", 1.0, 1, 42)
    assert key in completed
    loaded_unit = completed[key]
    assert loaded_unit.dataset_name == "1_ALOI"
    assert loaded_unit.metrics is not None
    assert loaded_unit.metrics.aucpr == pytest.approx(0.91)
    assert loaded_unit.resources is not None
    assert loaded_unit.resources.time_train == pytest.approx(0.25)

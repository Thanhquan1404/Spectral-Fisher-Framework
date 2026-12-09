"""Atomic JSON persistence for ProgressState snapshots shared with Terminal 2 dashboard."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

from src.domain.entities.observability import (
    CANONICAL_DASHBOARD_METRICS,
    DatasetComparisonSummary,
    ExecutionCursor,
    ExperimentSetupSummary,
    HardwareTelemetry,
    ModelMetricsSnapshot,
    ModelProgressSummary,
    ProgressCounters,
    ProgressState,
)

import time

def safe_replace(src_path: Path, dst_path: Path) -> None:
    max_retries = 20
    for attempt in range(max_retries):
        try:
            os.replace(src_path, dst_path)
            return
        except PermissionError:
            if attempt == max_retries - 1:
                return  # Gracefully drop this frame on Windows file lock contention
            time.sleep(0.05 * (attempt + 1))


def _atomic_write_json(target_path: Path, payload: Mapping[str, Any]) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target_path.parent),
        prefix=f".{target_path.stem}_",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        safe_replace(tmp_path, target_path)
    except PermissionError:
        pass  # On Windows, never abort experiment due to dashboard lock contention
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _state_to_dict(state: ProgressState) -> dict[str, Any]:
    raw = asdict(state)
    raw["setup"]["dataset_names"] = list(state.setup.dataset_names)
    raw["setup"]["model_names"] = list(state.setup.model_names)
    raw["setup"]["stochastic_seeds"] = list(state.setup.stochastic_seeds)
    raw["setup"]["scenario_highlights"] = list(state.setup.scenario_highlights)
    raw["dataset_comparisons"] = [asdict(item) for item in state.dataset_comparisons]
    return raw


def _dict_to_metrics_snapshot(raw: Any) -> ModelMetricsSnapshot | None:
    if not isinstance(raw, Mapping):
        return None
    parsed: dict[str, float | None] = {}
    for key in CANONICAL_DASHBOARD_METRICS:
        val = raw.get(key)
        parsed[key] = float(val) if val is not None else None
    return ModelMetricsSnapshot(**parsed)


def _comparison_from_dict(item: Mapping[str, Any]) -> DatasetComparisonSummary:
    ranking_raw = str(item.get("ranking_metric", item.get("primary_metric", "aucpr")))
    ranking_metric = {"pr_auc": "aucpr", "roc_auc": "aucroc"}.get(ranking_raw, ranking_raw)
    return DatasetComparisonSummary(
        dataset_name=str(item["dataset_name"]),
        sweep_label=str(item.get("sweep_label", "baseline")),
        ranking_metric=ranking_metric,
        sff_od_metrics=_dict_to_metrics_snapshot(item.get("sff_od_metrics")),
        sff_od_units_done=int(item.get("sff_od_units_done", 0)),
        best_baseline_name=item.get("best_baseline_name"),
        best_baseline_metrics=_dict_to_metrics_snapshot(item.get("best_baseline_metrics")),
        baselines_done=int(item.get("baselines_done", 0)),
        is_current=bool(item.get("is_current", False)),
    )


def _dict_to_state(raw: Mapping[str, Any]) -> ProgressState:
    setup_raw = raw["setup"]
    setup = ExperimentSetupSummary(
        run_id=str(setup_raw["run_id"]),
        mode=str(setup_raw.get("mode", "BENCHMARK")),
        preset_name=setup_raw.get("preset_name"),
        rq_id=str(setup_raw.get("rq_id", "RQ1")),
        scenario_name=str(setup_raw.get("scenario_name", "")),
        scenario_description=str(setup_raw.get("scenario_description", "")),
        scenario_highlights=tuple(str(x) for x in setup_raw.get("scenario_highlights", [])),
        data_pool_name=str(setup_raw.get("data_pool_name", "")),
        total_datasets=int(setup_raw.get("total_datasets", 0)),
        dataset_names=tuple(str(x) for x in setup_raw.get("dataset_names", [])),
        max_samples=int(setup_raw["max_samples"]) if setup_raw.get("max_samples") is not None else None,
        model_names=tuple(str(x) for x in setup_raw.get("model_names", [])),
        model_devices={str(k): str(v) for k, v in setup_raw.get("model_devices", {}).items()},
        hardware_profile_name=str(setup_raw.get("hardware_profile_name", "cpu_only")),
        hardware_device=str(setup_raw.get("hardware_device", "cpu")),
        amp_enabled=bool(setup_raw.get("amp_enabled", False)),
        max_deep_batch_size=int(setup_raw.get("max_deep_batch_size", 256)),
        vram_limit_gb=(
            float(setup_raw["vram_limit_gb"]) if setup_raw.get("vram_limit_gb") is not None else None
        ),
        n_splits=int(setup_raw.get("n_splits", 5)),
        stochastic_seeds=tuple(int(s) for s in setup_raw.get("stochastic_seeds", [42])),
        calibration_nu=float(setup_raw.get("calibration_nu", 0.1)),
        scaler=str(setup_raw.get("scaler", "StandardScaler")),
        output_dir=str(setup_raw.get("output_dir", "outputs/experiments")),
        log_path=str(setup_raw.get("log_path", "")),
        hardware_details=dict(setup_raw.get("hardware_details", {})),
        hardware_declaration=str(setup_raw.get("hardware_declaration", "")),
    )

    cursor_raw = raw.get("cursor", {})
    cursor = ExecutionCursor(
        dataset_name=str(cursor_raw.get("dataset_name", "")),
        dataset_index=int(cursor_raw.get("dataset_index", 0)),
        dataset_total=int(cursor_raw.get("dataset_total", 0)),
        n_samples=int(cursor_raw.get("n_samples", 0)),
        n_features=int(cursor_raw.get("n_features", 0)),
        outlier_count=int(cursor_raw.get("outlier_count", 0)),
        model_name=str(cursor_raw.get("model_name", "")),
        model_index=int(cursor_raw.get("model_index", 0)),
        model_total=int(cursor_raw.get("model_total", 0)),
        model_family=str(cursor_raw.get("model_family", "")),
        model_device=str(cursor_raw.get("model_device", "cpu")),
        fold_index=int(cursor_raw.get("fold_index", 0)),
        fold_total=int(cursor_raw.get("fold_total", 0)),
        seed=int(cursor_raw.get("seed", 42)),
        seed_index=int(cursor_raw.get("seed_index", 0)),
        seed_total=int(cursor_raw.get("seed_total", 0)),
        sweep_label=str(cursor_raw.get("sweep_label", "baseline")),
        phase=str(cursor_raw.get("phase", "INITIALIZING")),
        step_elapsed_sec=float(cursor_raw.get("step_elapsed_sec", 0.0)),
    )

    counters_raw = raw.get("counters", {})
    counters = ProgressCounters(
        total_units=int(counters_raw.get("total_units", 0)),
        completed_units=int(counters_raw.get("completed_units", 0)),
        succeeded_units=int(counters_raw.get("succeeded_units", 0)),
        failed_units=int(counters_raw.get("failed_units", 0)),
        skipped_units=int(counters_raw.get("skipped_units", 0)),
    )

    models_raw = raw.get("model_progress", {})
    model_progress: dict[str, ModelProgressSummary] = {}
    for name, item in models_raw.items():
        model_progress[str(name)] = ModelProgressSummary(
            model_name=str(item.get("model_name", name)),
            device=str(item.get("device", "cpu")),
            total_units=int(item.get("total_units", 0)),
            completed_units=int(item.get("completed_units", 0)),
            succeeded_units=int(item.get("succeeded_units", 0)),
            failed_units=int(item.get("failed_units", 0)),
            skipped_units=int(item.get("skipped_units", 0)),
            status=str(item.get("status", "PENDING")),
        )

    comparisons = tuple(
        _comparison_from_dict(item)
        for item in raw.get("dataset_comparisons", [])
    )

    hw_raw = raw.get("hardware")
    hardware = (
        HardwareTelemetry(
            cpu_temperature_c=(
                float(hw_raw["cpu_temperature_c"])
                if hw_raw.get("cpu_temperature_c") is not None
                else None
            ),
            thermal_status=str(hw_raw.get("thermal_status", "NORMAL")),
            is_throttled=bool(hw_raw.get("is_throttled", False)),
            allocated_processors=int(hw_raw.get("allocated_processors", 1)),
            max_allowed_processors=int(hw_raw.get("max_allowed_processors", 3)),
            policy_label=str(hw_raw.get("policy_label", "STANDARD_MAX_3")),
            cpu_percent=float(hw_raw.get("cpu_percent", 0.0)),
            total_ram_gb=float(hw_raw.get("total_ram_gb", 0.0)),
            used_ram_gb=float(hw_raw.get("used_ram_gb", 0.0)),
            system_ram_percent=float(hw_raw.get("system_ram_percent", 0.0)),
            is_memory_critical=bool(hw_raw.get("is_memory_critical", False)),
            data_loading_rss_mb=float(hw_raw.get("data_loading_rss_mb", 0.0)),
            model_runtime_rss_mb=float(hw_raw.get("model_runtime_rss_mb", 0.0)),
            gpu_temperature_c=(
                float(hw_raw["gpu_temperature_c"])
                if hw_raw.get("gpu_temperature_c") is not None
                else None
            ),
            gpu_utilization_pct=(
                float(hw_raw["gpu_utilization_pct"])
                if hw_raw.get("gpu_utilization_pct") is not None
                else None
            ),
            vram_total_mb=(
                float(hw_raw["vram_total_mb"])
                if hw_raw.get("vram_total_mb") is not None
                else None
            ),
            vram_used_mb=(
                float(hw_raw["vram_used_mb"])
                if hw_raw.get("vram_used_mb") is not None
                else None
            ),
            vram_system_pct=(
                float(hw_raw["vram_system_pct"])
                if hw_raw.get("vram_system_pct") is not None
                else None
            ),
            vram_hard_cap_mb=(
                float(hw_raw["vram_hard_cap_mb"])
                if hw_raw.get("vram_hard_cap_mb") is not None
                else None
            ),
            vram_headroom_mb=(
                float(hw_raw["vram_headroom_mb"])
                if hw_raw.get("vram_headroom_mb") is not None
                else None
            ),
            gpu_thermal_status=str(hw_raw.get("gpu_thermal_status", "NORMAL")),
            active_batched_models=int(hw_raw.get("active_batched_models", 1)),
            cuda_graphs_active=bool(hw_raw.get("cuda_graphs_active", False)),
            governor_action=str(hw_raw.get("governor_action", "STEADY")),
        )
        if isinstance(hw_raw, Mapping)
        else HardwareTelemetry()
    )

    return ProgressState(
        schema_version=str(raw.get("schema_version", "1.0")),
        run_id=str(raw["run_id"]),
        status=str(raw.get("status", "INITIALIZING")),
        started_at_iso=str(raw.get("started_at_iso", "")),
        updated_at_iso=str(raw.get("updated_at_iso", "")),
        elapsed_sec=float(raw.get("elapsed_sec", 0.0)),
        eta_sec=float(raw["eta_sec"]) if raw.get("eta_sec") is not None else None,
        avg_unit_sec=float(raw["avg_unit_sec"]) if raw.get("avg_unit_sec") is not None else None,
        setup=setup,
        cursor=cursor,
        counters=counters,
        model_progress=model_progress,
        dataset_comparisons=comparisons,
        hardware=hardware,
        error_summary=raw.get("error_summary"),
    )


class JsonProgressSnapshotStore:
    """Atomic JSON file repository implementing ProgressSnapshotStorePort."""

    def __init__(self, snapshot_path: str | Path = "logs/progress_state.json") -> None:
        self.snapshot_path = Path(snapshot_path)

    def write_snapshot(self, state: ProgressState) -> None:
        """Atomically persist ProgressState to disk."""
        _atomic_write_json(self.snapshot_path, _state_to_dict(state))

    def read_snapshot(self) -> ProgressState | None:
        """Safely read ProgressState, returning None when missing or malformed."""
        if not self.snapshot_path.exists():
            return None
        try:
            with self.snapshot_path.open("r", encoding="utf-8") as handle:
                raw = json.load(handle)
            if not isinstance(raw, Mapping):
                return None
            return _dict_to_state(raw)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            return None

    def archive_snapshot(self, state: ProgressState, destination_dir: str) -> str:
        """Persist a final copy inside destination_dir and return its path."""
        archive_path = Path(destination_dir) / self.snapshot_path.name
        _atomic_write_json(archive_path, _state_to_dict(state))
        return str(archive_path)

"""Pure Application progress, ETA, and SFF_OD vs. baseline comparison coordinator."""

from __future__ import annotations

import time
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

from src.domain.entities.experiment_config import ExperimentBundle, HPOBundle, ModelSpec
from src.shared_helpers.hardware_resolver import collect_hardware_declaration
from src.domain.entities.observability import (
    CANONICAL_DASHBOARD_METRICS,
    LOWER_IS_BETTER_METRICS,
    DatasetComparisonSummary,
    ExecutionCursor,
    ExperimentSetupSummary,
    HardwareTelemetry,
    LogEvent,
    ModelMetricsSnapshot,
    ModelProgressSummary,
    ProgressCounters,
    ProgressState,
)
from src.domain.ports.observability_ports import ExternalMonitorPort


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _extract_scenario_highlights(bundle: ExperimentBundle) -> tuple[str, ...]:
    highlights: list[str] = []
    sc = bundle.scenario
    if sc.stressors:
        irrel = sc.stressors.get("irrelevant_features", {}).get("ratios")
        dups = sc.stressors.get("duplicate_features", {}).get("factors")
        flips = sc.stressors.get("label_contamination", {}).get("ratios")
        if irrel:
            highlights.append(f"irrelevant_ratios={irrel}")
        if dups:
            highlights.append(f"duplicate_factors={dups}")
        if flips:
            highlights.append(f"label_flips={flips}")
    opts = sc.options
    for key in (
        "k_neighbors_sweep",
        "weight_schemes",
        "gamma_modes",
        "irrelevant_feature_ratios",
        "archetypes",
        "donors_subset_sizes",
    ):
        if key in opts:
            highlights.append(f"{key}={opts[key]}")
    return tuple(highlights)


def resolve_model_device(spec: ModelSpec, bundle: ExperimentBundle) -> str:
    """Resolve effective execution device string for display in setup summary and logs."""
    if spec.device_policy == "cpu" or (
        bundle.hardware.classical_models_force_cpu and spec.family != "deep"
    ):
        return "cpu"
    return bundle.hardware.device


def build_setup_summary_from_experiment(
    bundle: ExperimentBundle,
    *,
    run_id: str,
    log_path: str = "",
) -> ExperimentSetupSummary:
    """Project an ExperimentBundle into a compact setup summary for observability."""
    active_datasets = bundle.data_pool.active_datasets()
    model_names = tuple(bundle.models.keys())
    model_devices = {name: resolve_model_device(spec, bundle) for name, spec in bundle.models.items()}
    hw_details, hw_declaration = collect_hardware_declaration(bundle.hardware)
    return ExperimentSetupSummary(
        run_id=run_id,
        mode="BENCHMARK",
        preset_name=bundle.preset_name,
        rq_id=bundle.scenario.rq_id,
        scenario_name=bundle.scenario.scenario_name,
        scenario_description=bundle.scenario.description,
        scenario_highlights=_extract_scenario_highlights(bundle),
        data_pool_name=bundle.data_pool.pool_name,
        total_datasets=len(active_datasets),
        dataset_names=active_datasets,
        max_samples=bundle.data_pool.max_samples,
        model_names=model_names,
        model_devices=model_devices,
        hardware_profile_name=bundle.hardware.name,
        hardware_device=bundle.hardware.device,
        amp_enabled=bundle.hardware.amp_enabled,
        max_deep_batch_size=bundle.hardware.max_deep_batch_size,
        vram_limit_gb=bundle.hardware.vram_limit_gb,
        n_splits=bundle.protocol.n_splits,
        stochastic_seeds=bundle.protocol.stochastic_seeds,
        calibration_nu=bundle.protocol.calibration_nu,
        scaler=bundle.protocol.preprocessing.scaler,
        output_dir=bundle.paths.outputs_experiments_dir,
        log_path=log_path,
        hardware_details=hw_details,
        hardware_declaration=hw_declaration,
    )


def build_setup_summary_from_hpo(
    hpo: HPOBundle,
    *,
    run_id: str,
    dataset_names: tuple[str, ...],
    model_names: tuple[str, ...],
    log_path: str = "",
) -> ExperimentSetupSummary:
    """Project an isolated HPOBundle into ExperimentSetupSummary."""
    hw_details, hw_declaration = collect_hardware_declaration(hpo.hardware)
    return ExperimentSetupSummary(
        run_id=run_id,
        mode="HPO_ISOLATED",
        preset_name=hpo.study_prefix,
        rq_id="HPO",
        scenario_name=f"{hpo.objective.primary_metric}_{hpo.study.sampler}",
        scenario_description=(
            f"Isolated {int(hpo.split.train_ratio*100)}/{int(hpo.split.val_ratio*100)}/"
            f"{int(hpo.split.test_ratio*100)} HPO optimizing {hpo.objective.primary_metric}"
        ),
        scenario_highlights=(
            f"n_trials={hpo.study.n_trials}",
            f"direction={hpo.objective.direction}",
        ),
        data_pool_name="hpo_isolated",
        total_datasets=len(dataset_names),
        dataset_names=dataset_names,
        model_names=model_names,
        model_devices={name: hpo.hardware.device for name in model_names},
        hardware_profile_name=hpo.hardware.name,
        hardware_device=hpo.hardware.device,
        amp_enabled=hpo.hardware.amp_enabled,
        max_deep_batch_size=hpo.hardware.max_deep_batch_size,
        vram_limit_gb=hpo.hardware.vram_limit_gb,
        n_splits=1,
        stochastic_seeds=(hpo.split.random_state,),
        calibration_nu=0.1,
        scaler="StandardScaler",
        output_dir=hpo.output_dir,
        log_path=log_path,
        hardware_details=hw_details,
        hardware_declaration=hw_declaration,
    )


_METRIC_ALIASES: dict[str, str] = {
    "pr_auc": "aucpr",
    "roc_auc": "aucroc",
}


def _normalize_metric_key(key: str) -> str:
    return _METRIC_ALIASES.get(key, key)


class _RunningMetricAccumulator:
    """Internal mean aggregator across completed folds/seeds for all canonical metrics."""

    def __init__(self) -> None:
        self.count: int = 0
        self._sums: dict[str, float] = {key: 0.0 for key in CANONICAL_DASHBOARD_METRICS}
        self._counts: dict[str, int] = {key: 0 for key in CANONICAL_DASHBOARD_METRICS}

    def add(self, values: dict[str, float | None]) -> None:
        self.count += 1
        for key in CANONICAL_DASHBOARD_METRICS:
            val = values.get(key)
            if val is not None:
                self._sums[key] += float(val)
                self._counts[key] += 1

    def snapshot(self) -> ModelMetricsSnapshot:
        averaged: dict[str, float | None] = {}
        for key in CANONICAL_DASHBOARD_METRICS:
            n = self._counts[key]
            averaged[key] = (self._sums[key] / n) if n > 0 else None
        return ModelMetricsSnapshot(**averaged)


class ProgressTracker:
    """Tracks unit completion, success rates, ETA, and SFF_OD vs. best baseline comparisons."""

    def __init__(
        self,
        *,
        setup: ExperimentSetupSummary,
        monitor: ExternalMonitorPort,
        model_total_units: dict[str, int] | None = None,
        total_units: int | None = None,
        ranking_metric: str = "aucpr",
        comparison_metric: str | None = None,
        sff_od_key: str = "SFF_OD",
    ) -> None:
        self.setup = setup
        self.monitor = monitor
        chosen_metric = _normalize_metric_key(
            comparison_metric if comparison_metric is not None else ranking_metric
        )
        if chosen_metric not in CANONICAL_DASHBOARD_METRICS:
            raise ValueError(f"Unsupported ranking_metric: {chosen_metric!r}")
        self.ranking_metric = chosen_metric
        self.sff_od_key = sff_od_key

        computed_model_totals = dict(model_total_units or {})
        if not computed_model_totals and setup.model_names:
            default_per_model = max(len(setup.dataset_names), 1) * max(setup.n_splits, 1)
            computed_model_totals = {name: default_per_model for name in setup.model_names}

        resolved_total = (
            total_units if total_units is not None else sum(computed_model_totals.values())
        )
        self._start_monotonic: float = time.monotonic()
        self._step_start_monotonic: float = self._start_monotonic
        self._ema_unit_sec: float | None = None

        self._model_progress: dict[str, ModelProgressSummary] = {
            name: ModelProgressSummary(
                model_name=name,
                device=setup.model_devices.get(name, "cpu"),
                total_units=computed_model_totals.get(name, 0),
                status="PENDING",
            )
            for name in setup.model_names
        }
        # Store metrics indexed by (dataset_name, sweep_label) -> model_name -> accumulator
        self._dataset_metrics: dict[tuple[str, str], dict[str, _RunningMetricAccumulator]] = {}
        self._dataset_order: list[tuple[str, str]] = []
        self._hardware_telemetry = HardwareTelemetry()

        self._state = ProgressState(
            run_id=setup.run_id,
            status="INITIALIZING",
            started_at_iso=_utc_now_iso(),
            updated_at_iso=_utc_now_iso(),
            setup=setup,
            cursor=ExecutionCursor(
                dataset_total=setup.total_datasets,
                model_total=len(setup.model_names),
                fold_total=setup.n_splits,
                seed_total=len(setup.stochastic_seeds),
            ),
            counters=ProgressCounters(total_units=resolved_total),
            model_progress=dict(self._model_progress),
            hardware=self._hardware_telemetry,
        )

    @property
    def state(self) -> ProgressState:
        """Return the latest immutable ProgressState snapshot."""
        return self._state

    def start(self) -> ProgressState:
        """Mark run active, announce setup banner, and publish initial snapshot."""
        self._start_monotonic = time.monotonic()
        self._step_start_monotonic = self._start_monotonic
        self._state = replace(
            self._state,
            status="RUNNING",
            started_at_iso=_utc_now_iso(),
            updated_at_iso=_utc_now_iso(),
            elapsed_sec=0.0,
        )
        self.monitor.on_run_start(self.setup, self._state)
        return self._state

    def log(
        self,
        level: str,
        category: str,
        message: str,
        context: dict[str, Any] | None = None,
    ) -> None:
        """Emit a structured log event exclusively to Channel 1."""
        self.monitor.emit_log(
            LogEvent(
                timestamp_iso=_utc_now_iso(),
                level=level,
                category=category,
                message=message,
                context=dict(context or {}),
            )
        )

    def begin_dataset(
        self,
        *,
        dataset_name: str,
        dataset_index: int,
        n_samples: int,
        n_features: int,
        outlier_count: int,
        sweep_label: str = "baseline",
    ) -> None:
        """Update cursor for newly loaded dataset and log dataset statistics."""
        key = (dataset_name, sweep_label)
        if key not in self._dataset_metrics:
            self._dataset_metrics[key] = {}
            self._dataset_order.append(key)

        cursor = replace(
            self._state.cursor,
            dataset_name=dataset_name,
            dataset_index=dataset_index,
            dataset_total=self.setup.total_datasets,
            n_samples=n_samples,
            n_features=n_features,
            outlier_count=outlier_count,
            sweep_label=sweep_label,
            phase="LOADING_DATA",
            step_elapsed_sec=0.0,
        )
        self._refresh_and_publish(cursor=cursor)
        self.log(
            "STAGE",
            "DATA",
            f"Loaded dataset [{dataset_index}/{self.setup.total_datasets}] {dataset_name}",
            {
                "n_samples": n_samples,
                "n_features": n_features,
                "outliers": outlier_count,
                "outlier_pct": f"{cursor.outlier_ratio_pct:.2f}%",
                "sweep": sweep_label,
            },
        )

    def begin_step(
        self,
        *,
        model_name: str,
        model_index: int,
        model_family: str,
        fold_index: int,
        fold_total: int,
        seed: int,
        seed_index: int,
        seed_total: int,
        sweep_label: str | None = None,
        phase: str = "FITTING",
    ) -> None:
        """Advance live execution cursor to active model/fold/seed step."""
        self._step_start_monotonic = time.monotonic()
        active_sweep = sweep_label if sweep_label is not None else self._state.cursor.sweep_label
        key = (self._state.cursor.dataset_name, active_sweep)
        if self._state.cursor.dataset_name and key not in self._dataset_metrics:
            self._dataset_metrics[key] = {}
            self._dataset_order.append(key)

        if model_name in self._model_progress:
            prev = self._model_progress[model_name]
            if prev.status == "PENDING":
                self._model_progress[model_name] = replace(prev, status="RUNNING")

        cursor = replace(
            self._state.cursor,
            model_name=model_name,
            model_index=model_index,
            model_total=len(self.setup.model_names),
            model_family=model_family,
            model_device=self.setup.model_devices.get(model_name, "cpu"),
            fold_index=fold_index,
            fold_total=fold_total,
            seed=seed,
            seed_index=seed_index,
            seed_total=seed_total,
            sweep_label=active_sweep,
            phase=phase,
            step_elapsed_sec=0.0,
        )
        self._refresh_and_publish(cursor=cursor)

    def update_phase(self, phase: str) -> None:
        """Update active phase label (e.g. SCALING, STRESSOR, SCORING, CALIBRATING)."""
        cursor = replace(
            self._state.cursor,
            phase=phase,
            step_elapsed_sec=round(time.monotonic() - self._step_start_monotonic, 2),
        )
        self._refresh_and_publish(cursor=cursor)

    def record_unit_success(
        self,
        *,
        aucpr: float | None = None,
        aucroc: float | None = None,
        accuracy: float | None = None,
        mcc: float | None = None,
        f1: float | None = None,
        precision: float | None = None,
        recall: float | None = None,
        time_train: float | None = None,
        time_test: float | None = None,
        time_total: float | None = None,
        peak_memory_mb: float | None = None,
        memory_delta_mb: float | None = None,
        # Backward-compatible keyword aliases
        roc_auc: float | None = None,
        pr_auc: float | None = None,
        fit_sec: float | None = None,
        infer_sec: float | None = None,
        rss_mb: float | None = None,
    ) -> ProgressState:
        """Record successful completion of active unit and refresh comparison table."""
        unit_elapsed = max(time.monotonic() - self._step_start_monotonic, 0.001)
        resolved_aucpr = aucpr if aucpr is not None else pr_auc
        resolved_aucroc = aucroc if aucroc is not None else roc_auc
        resolved_t_train = time_train if time_train is not None else fit_sec
        resolved_t_test = time_test if time_test is not None else infer_sec
        resolved_t_total = (
            time_total
            if time_total is not None
            else (
                (resolved_t_train + resolved_t_test)
                if resolved_t_train is not None and resolved_t_test is not None
                else None
            )
        )
        resolved_ram = peak_memory_mb if peak_memory_mb is not None else rss_mb

        metrics_payload: dict[str, float | None] = {
            "aucpr": resolved_aucpr,
            "aucroc": resolved_aucroc,
            "accuracy": accuracy,
            "mcc": mcc,
            "f1": f1,
            "precision": precision,
            "recall": recall,
            "time_train": resolved_t_train,
            "time_test": resolved_t_test,
            "time_total": resolved_t_total,
            "peak_memory_mb": resolved_ram,
            "memory_delta_mb": memory_delta_mb,
        }

        cursor = self._state.cursor
        model_name = cursor.model_name
        dataset_name = cursor.dataset_name
        sweep_label = cursor.sweep_label

        if dataset_name and model_name and any(v is not None for v in metrics_payload.values()):
            key = (dataset_name, sweep_label)
            if key not in self._dataset_metrics:
                self._dataset_metrics[key] = {}
                self._dataset_order.append(key)
            acc = self._dataset_metrics[key].setdefault(model_name, _RunningMetricAccumulator())
            acc.add(metrics_payload)

        self._update_eta(unit_elapsed)
        counters = ProgressCounters(
            total_units=self._state.counters.total_units,
            completed_units=self._state.counters.completed_units + 1,
            succeeded_units=self._state.counters.succeeded_units + 1,
            failed_units=self._state.counters.failed_units,
            skipped_units=self._state.counters.skipped_units,
        )
        self._increment_model_counter(model_name, succeeded=1)

        ctx: dict[str, Any] = {
            "dataset": dataset_name,
            "model": model_name,
            "fold": f"{cursor.fold_index}/{cursor.fold_total}",
            "seed": cursor.seed,
            "sweep": sweep_label,
        }
        if resolved_aucroc is not None:
            ctx["AUCROC"] = f"{resolved_aucroc:.4f}"
        if resolved_aucpr is not None:
            ctx["AUCPR"] = f"{resolved_aucpr:.4f}"
        if mcc is not None:
            ctx["MCC"] = f"{mcc:.4f}"
        if f1 is not None:
            ctx["F1"] = f"{f1:.4f}"
        if resolved_t_train is not None:
            ctx["fit_s"] = f"{resolved_t_train:.3f}"
        if resolved_t_test is not None:
            ctx["infer_s"] = f"{resolved_t_test:.3f}"
        if resolved_ram is not None:
            ctx["ram_mb"] = f"{resolved_ram:.1f}"

        self.log("SUCCESS", "MODEL", f"Completed {model_name} on {dataset_name}", ctx)
        return self._refresh_and_publish(counters=counters)

    def record_unit_failure(self, *, error_message: str, skipped: bool = False) -> ProgressState:
        """Record failed/skipped unit, emit ERROR/WARNING log, and update success percentage."""
        unit_elapsed = max(time.monotonic() - self._step_start_monotonic, 0.001)
        self._update_eta(unit_elapsed)

        cursor = self._state.cursor
        counters = ProgressCounters(
            total_units=self._state.counters.total_units,
            completed_units=self._state.counters.completed_units + 1,
            succeeded_units=self._state.counters.succeeded_units,
            failed_units=self._state.counters.failed_units + (0 if skipped else 1),
            skipped_units=self._state.counters.skipped_units + (1 if skipped else 0),
        )
        self._increment_model_counter(
            cursor.model_name,
            failed=0 if skipped else 1,
            skipped=1 if skipped else 0,
        )
        self.log(
            "WARNING" if skipped else "ERROR",
            "FAIL",
            error_message,
            {
                "dataset": cursor.dataset_name,
                "model": cursor.model_name,
                "fold": f"{cursor.fold_index}/{cursor.fold_total}",
                "seed": cursor.seed,
                "sweep": cursor.sweep_label,
                "action": "SKIPPED_UNIT" if skipped else "FAILED_UNIT",
            },
        )
        return self._refresh_and_publish(counters=counters, error_summary=error_message)

    def finish(self, *, status: str = "COMPLETED", error_summary: str | None = None) -> ProgressState:
        """Finalize run state, publish summary snapshot, and archive output copy."""
        final_cursor = replace(self._state.cursor, phase=status, step_elapsed_sec=0.0)
        final_state = self._build_next_state(
            status=status,
            cursor=final_cursor,
            eta_sec=0.0 if status == "COMPLETED" else self._state.eta_sec,
            error_summary=error_summary if error_summary is not None else self._state.error_summary,
        )
        self._state = final_state
        self.monitor.on_run_finish(final_state)
        return final_state

    def update_hardware_telemetry(self, telemetry: HardwareTelemetry) -> ProgressState:
        """Update hardware telemetry status and publish refreshed state."""
        self._hardware_telemetry = telemetry
        self._state = replace(self._state, hardware=telemetry, updated_at_iso=_utc_now_iso())
        self.monitor.update_progress(self._state)
        return self._state

    def _increment_model_counter(
        self,
        model_name: str,
        *,
        succeeded: int = 0,
        failed: int = 0,
        skipped: int = 0,
    ) -> None:
        if not model_name:
            return
        current = self._model_progress.get(
            model_name,
            ModelProgressSummary(
                model_name=model_name,
                device=self.setup.model_devices.get(model_name, "cpu"),
            ),
        )
        new_completed = current.completed_units + succeeded + failed + skipped
        new_succeeded = current.succeeded_units + succeeded
        new_failed = current.failed_units + failed
        new_skipped = current.skipped_units + skipped
        is_finished = current.total_units > 0 and new_completed >= current.total_units
        if new_failed > 0 and is_finished:
            next_status = "HAS_FAILURES"
        elif is_finished:
            next_status = "DONE"
        else:
            next_status = "RUNNING"
        self._model_progress[model_name] = ModelProgressSummary(
            model_name=model_name,
            device=current.device,
            total_units=current.total_units,
            completed_units=new_completed,
            succeeded_units=new_succeeded,
            failed_units=new_failed,
            skipped_units=new_skipped,
            status=next_status,
        )

    def _update_eta(self, unit_elapsed: float) -> None:
        alpha = 0.25
        if self._ema_unit_sec is None:
            self._ema_unit_sec = unit_elapsed
        else:
            self._ema_unit_sec = alpha * unit_elapsed + (1.0 - alpha) * self._ema_unit_sec

    def _build_comparisons(self) -> tuple[DatasetComparisonSummary, ...]:
        current_key = (self._state.cursor.dataset_name, self._state.cursor.sweep_label)
        minimize = self.ranking_metric in LOWER_IS_BETTER_METRICS
        rows: list[DatasetComparisonSummary] = []

        for dataset_name, sweep_label in self._dataset_order:
            per_model = self._dataset_metrics.get((dataset_name, sweep_label), {})
            sff_acc = per_model.get(self.sff_od_key)
            sff_snapshot = sff_acc.snapshot() if sff_acc and sff_acc.count > 0 else None

            best_name: str | None = None
            best_snapshot: ModelMetricsSnapshot | None = None
            best_score: float | None = None
            baselines_done = 0

            for m_name, acc in per_model.items():
                if m_name == self.sff_od_key or acc.count == 0:
                    continue
                baselines_done += 1
                snap = acc.snapshot()
                cand_score = snap.get(self.ranking_metric)
                if best_snapshot is None:
                    best_name = m_name
                    best_snapshot = snap
                    best_score = cand_score
                elif cand_score is not None and (
                    best_score is None
                    or (cand_score < best_score if minimize else cand_score > best_score)
                ):
                    best_name = m_name
                    best_snapshot = snap
                    best_score = cand_score

            rows.append(
                DatasetComparisonSummary(
                    dataset_name=dataset_name,
                    sweep_label=sweep_label,
                    ranking_metric=self.ranking_metric,
                    sff_od_metrics=sff_snapshot,
                    sff_od_units_done=sff_acc.count if sff_acc else 0,
                    best_baseline_name=best_name,
                    best_baseline_metrics=best_snapshot,
                    baselines_done=baselines_done,
                    is_current=(dataset_name, sweep_label) == current_key,
                )
            )
        return tuple(rows)

    def _build_next_state(
        self,
        *,
        status: str | None = None,
        cursor: ExecutionCursor | None = None,
        counters: ProgressCounters | None = None,
        eta_sec: float | None = None,
        error_summary: str | None = None,
    ) -> ProgressState:
        elapsed = round(time.monotonic() - self._start_monotonic, 2)
        next_counters = counters if counters is not None else self._state.counters
        computed_eta = eta_sec
        if computed_eta is None and self._ema_unit_sec is not None:
            computed_eta = round(self._ema_unit_sec * next_counters.remaining_units, 2)
        return ProgressState(
            schema_version=self._state.schema_version,
            run_id=self.setup.run_id,
            status=status if status is not None else self._state.status,
            started_at_iso=self._state.started_at_iso,
            updated_at_iso=_utc_now_iso(),
            elapsed_sec=elapsed,
            eta_sec=computed_eta,
            avg_unit_sec=round(self._ema_unit_sec, 3) if self._ema_unit_sec is not None else None,
            setup=self.setup,
            cursor=cursor if cursor is not None else self._state.cursor,
            counters=next_counters,
            model_progress=dict(self._model_progress),
            dataset_comparisons=self._build_comparisons(),
            hardware=self._hardware_telemetry,
            error_summary=error_summary if error_summary is not None else self._state.error_summary,
        )

    def _refresh_and_publish(
        self,
        *,
        cursor: ExecutionCursor | None = None,
        counters: ProgressCounters | None = None,
        error_summary: str | None = None,
    ) -> ProgressState:
        self._state = self._build_next_state(
            cursor=cursor,
            counters=counters,
            error_summary=error_summary,
        )
        self.monitor.update_progress(self._state)
        return self._state

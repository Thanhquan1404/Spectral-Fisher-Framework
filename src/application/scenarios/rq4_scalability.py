"""Application use case orchestrating RQ4A multi-dataset efficiency & RQ4B 11_donors scaling."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.application.services.fold_preparation import filter_normal_inliers
from src.application.services.progress_tracker import ProgressTracker
from src.application.services.rq4_aggregation import (
    aggregate_rq4_efficiency_summaries,
    aggregate_rq4_scale_summaries,
    compute_cross_host_calibrations,
    compute_rq4_scaling_exponents,
)
from src.domain.entities.experiment_config import ExperimentBundle, ModelSpec
from src.domain.entities.experiment_results import (
    DataFold,
    RQ4RunSummary,
    RQ4UnitResult,
)
from src.domain.ports.experiment_ports import (
    CVSplitterPort,
    DataRepositoryPort,
    PreprocessorPort,
    ResultPersistencePort,
    RQ4ReportingPort,
    UnitExecutionPort,
)
from src.domain.ports.hardware_telemetry_ports import HardwareTelemetryPort
from src.shared_helpers.hardware_resolver import collect_hardware_declaration, resolve_host_tag

_DEFAULT_DONORS_LADDER: tuple[int, ...] = (
    10_000,
    25_000,
    50_000,
    100_000,
    150_000,
    200_000,
    250_000,
    300_000,
    350_000,
    400_000,
    450_000,
    500_000,
)


@dataclass(frozen=True)
class _PreparedRQ4Fold:
    fold: DataFold
    X_train_normal: Any
    X_test: Any
    n_train_samples: int
    n_test_samples: int
    n_features: int


def compute_rq4_model_unit_totals(
    models: dict[str, ModelSpec] | Any,
    *,
    rq4_mode: str,
    n_datasets: int,
    sample_sizes: tuple[int, ...] | list[int],
    n_splits: int,
    timing_repeats: int,
) -> dict[str, int]:
    """Compute exact unit count per model for ProgressTracker."""
    n_tasks = len(sample_sizes) if rq4_mode == "donors_ladder" else max(n_datasets, 1)
    per_model = n_tasks * max(n_splits, 1) * max(timing_repeats, 1)
    return {name: per_model for name in models.keys()}


def _resolve_repeat_seed(spec: ModelSpec, repeat_index: int, bundle: ExperimentBundle) -> int:
    if spec.deterministic:
        return int(bundle.protocol.base_seed)
    seeds = bundle.protocol.stochastic_seeds
    return int(seeds[(repeat_index - 1) % len(seeds)])


def _rq4_unit_key(unit: RQ4UnitResult) -> tuple[str, str, int, str, int, int, int]:
    return (
        unit.rq4_mode,
        unit.dataset_name,
        int(unit.sample_size),
        unit.model_name,
        int(unit.fold_index),
        int(unit.repeat_index),
        int(unit.seed),
    )


class RQ4ScalabilityUseCase:
    """Executes RQ4A (19/47 datasets <= 10k) and RQ4B (11_donors 10k..500k) with OOM/timeout guards."""

    def __init__(
        self,
        *,
        data_repository: DataRepositoryPort,
        cv_splitter: CVSplitterPort,
        preprocessor: PreprocessorPort,
        unit_runner: UnitExecutionPort,
        result_store: ResultPersistencePort,
        reporting: RQ4ReportingPort | None = None,
        hardware_tracker: HardwareTelemetryPort | None = None,
        governor: Any | None = None,
        checkpoint_store: Any | None = None,
        resume: bool = False,
    ) -> None:
        self.data_repository = data_repository
        self.cv_splitter = cv_splitter
        self.preprocessor = preprocessor
        self.unit_runner = unit_runner
        self.result_store = result_store
        self.reporting = reporting
        self.hardware_tracker = hardware_tracker
        self.governor = governor
        self.checkpoint_store = checkpoint_store
        self.resume = resume

    @staticmethod
    def resolve_rq4_mode(bundle: ExperimentBundle) -> str:
        mode = str(bundle.scenario.options.get("rq4_mode", "donors_ladder")).strip()
        if mode not in ("dataset_efficiency", "donors_ladder"):
            raise ValueError(
                f"Unsupported rq4_mode={mode!r}. Expected 'dataset_efficiency' or 'donors_ladder'."
            )
        return mode

    @staticmethod
    def resolve_sample_sizes(bundle: ExperimentBundle) -> tuple[int, ...]:
        pool_sizes = bundle.data_pool.subset_sizes
        if pool_sizes:
            return tuple(sorted(int(s) for s in pool_sizes))
        opts_sizes = bundle.scenario.options.get("donors_subset_sizes")
        if opts_sizes:
            return tuple(sorted(int(s) for s in opts_sizes))
        return _DEFAULT_DONORS_LADDER

    def execute(
        self,
        bundle: ExperimentBundle,
        *,
        run_id: str,
        host_tag: str | None = None,
        tracker: ProgressTracker | None = None,
        render_figures: bool = True,
        fail_fast: bool = False,
        force_subprocess: bool | None = None,
    ) -> RQ4RunSummary:
        rq4_mode = self.resolve_rq4_mode(bundle)
        resolved_host_tag = resolve_host_tag(host_tag)
        run_dir = self.result_store.resolve_run_dir(
            bundle.paths.outputs_experiments_dir, bundle.scenario.rq_id, run_id
        )

        opts = bundle.scenario.options
        timing_repeats = int(opts.get("timing_repeats", bundle.protocol.timing_repeats))
        warmup_runs = int(opts.get("warmup_runs", 1))
        rss_poll_ms = float(opts.get("rss_poll_interval_ms", 15.0))
        fit_timeout_sec = (
            float(opts["fit_timeout_sec"]) if opts.get("fit_timeout_sec") is not None else None
        )
        predict_timeout_sec = (
            float(opts["predict_timeout_sec"])
            if opts.get("predict_timeout_sec") is not None
            else None
        )
        skip_larger_on_failure = bool(opts.get("skip_larger_on_failure", True))
        isolate_min_samples = int(opts.get("isolate_subprocess_min_samples", 50_000))

        datasets = bundle.data_pool.active_datasets()
        if not datasets:
            raise ValueError("RQ4ScalabilityUseCase requires at least one dataset in data_pool.")

        sample_sizes = self.resolve_sample_sizes(bundle) if rq4_mode == "donors_ladder" else ()

        completed_map: dict[tuple[str, str, int, str, int, int, int], RQ4UnitResult] = {}
        breakdown_by_model: dict[str, tuple[int, str]] = {}
        if self.resume and self.checkpoint_store is not None:
            completed_map = dict(self.checkpoint_store.load_completed_units(rq4_mode))
            for u in completed_map.values():
                if u.status in ("OOM", "TIMEOUT"):
                    prev = breakdown_by_model.get(u.model_name)
                    if prev is None or u.sample_size < prev[0]:
                        breakdown_by_model[u.model_name] = (u.sample_size, u.status)

        if tracker is not None:
            tracker.start()
            if completed_map:
                tracker.log(
                    "INFO",
                    "RESUME",
                    f"Loaded {len(completed_map)} checkpointed RQ4 ({rq4_mode}) units.",
                    {"run_id": run_id, "host_tag": resolved_host_tag},
                )

        unit_results: list[RQ4UnitResult] = []
        try:
            if rq4_mode == "donors_ladder":
                dataset_name = datasets[0]
                for sz_idx, sample_size in enumerate(sample_sizes, start=1):
                    units = self._run_task_group(
                        bundle=bundle,
                        run_id=run_id,
                        rq4_mode=rq4_mode,
                        dataset_name=dataset_name,
                        dataset_index=sz_idx,
                        requested_max_samples=sample_size,
                        host_tag=resolved_host_tag,
                        timing_repeats=timing_repeats,
                        warmup_runs=warmup_runs,
                        rss_poll_ms=rss_poll_ms,
                        fit_timeout_sec=fit_timeout_sec,
                        predict_timeout_sec=predict_timeout_sec,
                        skip_larger_on_failure=skip_larger_on_failure,
                        isolate_min_samples=isolate_min_samples,
                        force_subprocess=force_subprocess,
                        completed_map=completed_map,
                        breakdown_by_model=breakdown_by_model,
                        tracker=tracker,
                        fail_fast=fail_fast,
                    )
                    unit_results.extend(units)
            else:
                for ds_idx, dataset_name in enumerate(datasets, start=1):
                    units = self._run_task_group(
                        bundle=bundle,
                        run_id=run_id,
                        rq4_mode=rq4_mode,
                        dataset_name=dataset_name,
                        dataset_index=ds_idx,
                        requested_max_samples=bundle.data_pool.max_samples,
                        host_tag=resolved_host_tag,
                        timing_repeats=timing_repeats,
                        warmup_runs=warmup_runs,
                        rss_poll_ms=rss_poll_ms,
                        fit_timeout_sec=fit_timeout_sec,
                        predict_timeout_sec=predict_timeout_sec,
                        skip_larger_on_failure=False,
                        isolate_min_samples=isolate_min_samples,
                        force_subprocess=force_subprocess,
                        completed_map=completed_map,
                        breakdown_by_model=breakdown_by_model,
                        tracker=tracker,
                        fail_fast=fail_fast,
                    )
                    unit_results.extend(units)

            scale_summaries = aggregate_rq4_scale_summaries(unit_results)
            efficiency_summaries = (
                aggregate_rq4_efficiency_summaries(scale_summaries, reference_model="SFF_OD")
                if rq4_mode == "dataset_efficiency"
                else ()
            )
            scaling_exponents = (
                compute_rq4_scaling_exponents(scale_summaries)
                if rq4_mode == "donors_ladder"
                else ()
            )
            cross_host_cals = compute_cross_host_calibrations(unit_results)

            hw_details, hw_declaration = collect_hardware_declaration(bundle.hardware)
            model_hosts = {
                m_name: resolved_host_tag for m_name in bundle.models.keys()
            }
            setup_metadata: dict[str, Any] = {
                "run_id": run_id,
                "rq_id": bundle.scenario.rq_id,
                "rq4_mode": rq4_mode,
                "preset_name": bundle.preset_name,
                "host_tag": resolved_host_tag,
                "hosts": {resolved_host_tag: hw_details},
                "model_hosts": model_hosts,
                "hardware_details": hw_details,
                "hardware_declaration": hw_declaration,
                "n_splits": bundle.protocol.n_splits,
                "timing_repeats": timing_repeats,
                "warmup_runs": warmup_runs,
                "total_timed_runs_per_point": bundle.protocol.n_splits * timing_repeats,
                "fit_timeout_sec": fit_timeout_sec,
                "predict_timeout_sec": predict_timeout_sec,
                "skip_larger_on_failure": skip_larger_on_failure,
                "isolate_subprocess_min_samples": isolate_min_samples,
                "datasets": list(datasets),
                "sample_sizes": list(sample_sizes),
                "max_samples_cap": bundle.data_pool.max_samples,
                "models": list(bundle.models.keys()),
                "scaler": bundle.protocol.preprocessing.scaler,
                "calibration_nu": bundle.protocol.calibration_nu,
            }

            artifact_paths = self.result_store.save_rq4_results(
                run_dir=run_dir,
                rq4_mode=rq4_mode,
                setup_metadata=setup_metadata,
                unit_results=unit_results,
                scale_summaries=scale_summaries,
                efficiency_summaries=efficiency_summaries,
                scaling_exponents=scaling_exponents,
                cross_host_calibrations=cross_host_cals,
            )

            if render_figures and self.reporting is not None:
                figs_dir = str(Path(run_dir) / "statistic" / "figures")
                rendered = self.reporting.render_rq4_figures(
                    figures_dir=figs_dir,
                    rq4_mode=rq4_mode,
                    scale_summaries=scale_summaries,
                    efficiency_summaries=efficiency_summaries,
                    scaling_exponents=scaling_exponents,
                )
                artifact_paths.update(rendered)

            succeeded = sum(1 for u in unit_results if u.status == "OK")
            oom_cnt = sum(1 for u in unit_results if u.status == "OOM")
            timeout_cnt = sum(1 for u in unit_results if u.status == "TIMEOUT")
            skipped_cnt = sum(1 for u in unit_results if u.status == "SKIPPED_AFTER_FAILURE")
            failed_cnt = sum(1 for u in unit_results if u.status == "FAILED")

            if tracker is not None:
                tracker.finish(status="COMPLETED")

            return RQ4RunSummary(
                run_id=run_id,
                rq_id=bundle.scenario.rq_id,
                rq4_mode=rq4_mode,
                preset_name=bundle.preset_name,
                output_dir=run_dir,
                total_units=len(unit_results),
                succeeded_units=succeeded,
                failed_units=failed_cnt,
                oom_units=oom_cnt,
                timeout_units=timeout_cnt,
                skipped_units=skipped_cnt,
                scale_summaries=scale_summaries,
                efficiency_summaries=efficiency_summaries,
                scaling_exponents=scaling_exponents,
                artifact_paths=artifact_paths,
            )
        except KeyboardInterrupt:
            if tracker is not None:
                tracker.finish(status="INTERRUPTED", error_summary="Interrupted by user (Ctrl+C)")
            raise
        except Exception as exc:
            if tracker is not None:
                tracker.finish(status="FAILED", error_summary=str(exc))
            raise

    def _run_task_group(
        self,
        *,
        bundle: ExperimentBundle,
        run_id: str,
        rq4_mode: str,
        dataset_name: str,
        dataset_index: int,
        requested_max_samples: int | None,
        host_tag: str,
        timing_repeats: int,
        warmup_runs: int,
        rss_poll_ms: float,
        fit_timeout_sec: float | None,
        predict_timeout_sec: float | None,
        skip_larger_on_failure: bool,
        isolate_min_samples: int,
        force_subprocess: bool | None,
        completed_map: dict[tuple[str, str, int, str, int, int, int], RQ4UnitResult],
        breakdown_by_model: dict[str, tuple[int, str]],
        tracker: ProgressTracker | None,
        fail_fast: bool,
    ) -> list[RQ4UnitResult]:
        protocol = bundle.protocol
        expected_size_hint = requested_max_samples or 0
        sweep_label_hint = (
            f"N={expected_size_hint:,}"
            if rq4_mode == "donors_ladder" and expected_size_hint > 0
            else "efficiency"
        )

        # Fast-skip check if every unit for this task group is already checkpointed
        if completed_map:
            cached_by_ds: dict[tuple[str, int, int, int], RQ4UnitResult] = {}
            for u in completed_map.values():
                if u.rq4_mode == rq4_mode and u.dataset_name == dataset_name:
                    if rq4_mode == "donors_ladder" and u.sample_size != expected_size_hint:
                        continue
                    cached_by_ds[(u.model_name, u.fold_index, u.repeat_index, u.seed)] = u

            all_cached: list[RQ4UnitResult] = []
            missing_any = False
            for spec in bundle.models.values():
                for f_idx in range(1, protocol.n_splits + 1):
                    for r_idx in range(1, timing_repeats + 1):
                        seed = _resolve_repeat_seed(spec, r_idx, bundle)
                        c_key = (spec.name, f_idx, r_idx, seed)
                        if c_key in cached_by_ds:
                            all_cached.append(cached_by_ds[c_key])
                        else:
                            missing_any = True
                            break
                    if missing_any:
                        break
                if missing_any:
                    break
            if not missing_any and all_cached:
                if tracker is not None:
                    ref_u = all_cached[0]
                    tracker.begin_dataset(
                        dataset_name=dataset_name,
                        dataset_index=dataset_index,
                        n_samples=ref_u.sample_size,
                        n_features=max(ref_u.n_features, 1),
                        outlier_count=0,
                        sweep_label=sweep_label_hint,
                    )
                    model_idx_map = {name: i for i, name in enumerate(bundle.models.keys(), start=1)}
                    for u in all_cached:
                        self._emit_tracker_from_unit(
                            tracker,
                            u,
                            model_index=model_idx_map.get(u.model_name, 1),
                            fold_total=protocol.n_splits,
                            timing_repeats=timing_repeats,
                        )
                return all_cached

        loaded = self.data_repository.load_dataset(
            bundle.data_pool.subdir,
            dataset_name,
            max_samples=requested_max_samples,
            seed=protocol.base_seed,
        )
        effective_size = int(loaded.n_samples)
        folds = self.cv_splitter.split_stratified(
            loaded.X,
            loaded.y,
            n_splits=protocol.n_splits,
            shuffle=protocol.stratified,
            seed=protocol.base_seed,
        )

        if tracker is not None:
            sweep_label = f"N={effective_size:,}" if rq4_mode == "donors_ladder" else "efficiency"
            tracker.begin_dataset(
                dataset_name=loaded.name,
                dataset_index=dataset_index,
                n_samples=loaded.n_samples,
                n_features=loaded.n_features,
                outlier_count=loaded.outlier_count,
                sweep_label=sweep_label,
            )

        prepared_folds: list[_PreparedRQ4Fold] = []
        for fold in folds:
            X_train_norm = filter_normal_inliers(fold.X_train, fold.y_train)
            X_train_clean, X_test_clean, _ = self.preprocessor.fit_transform_fold(
                X_train_norm,
                fold.X_test,
                scaler_name=protocol.preprocessing.scaler,
                seed=protocol.base_seed,
                drop_constant=True,
            )
            n_tr = int(X_train_clean.shape[0])
            n_te = int(X_test_clean.shape[0])
            n_feat = int(X_train_clean.shape[1])
            prepared_folds.append(
                _PreparedRQ4Fold(
                    fold=fold,
                    X_train_normal=X_train_clean,
                    X_test=X_test_clean,
                    n_train_samples=n_tr,
                    n_test_samples=n_te,
                    n_features=n_feat,
                )
            )

        del loaded, folds
        gc.collect()

        use_subprocess = (
            force_subprocess
            if force_subprocess is not None
            else (effective_size >= isolate_min_samples)
        )
        effective_processors = (
            2 if effective_size >= 150_000 else min(bundle.hardware.num_workers, 4)
        )

        results: list[RQ4UnitResult] = []
        for m_idx, (model_name, spec) in enumerate(bundle.models.items(), start=1):
            # Check if this model already broke down at a smaller sample size
            prior_fail = breakdown_by_model.get(model_name)
            if (
                skip_larger_on_failure
                and rq4_mode == "donors_ladder"
                and prior_fail is not None
                and effective_size > prior_fail[0]
            ):
                skip_reason = (
                    f"Auto-skipped at N={effective_size:,} after {prior_fail[1]} at N={prior_fail[0]:,}."
                )
                for prep in prepared_folds:
                    for r_idx in range(1, timing_repeats + 1):
                        seed = _resolve_repeat_seed(spec, r_idx, bundle)
                        key = (
                            rq4_mode,
                            dataset_name,
                            effective_size,
                            model_name,
                            prep.fold.fold_index,
                            r_idx,
                            seed,
                        )
                        if key in completed_map:
                            unit = completed_map[key]
                        else:
                            unit = RQ4UnitResult(
                                run_id=run_id,
                                rq4_mode=rq4_mode,
                                dataset_name=dataset_name,
                                sample_size=effective_size,
                                n_train_samples=prep.n_train_samples,
                                n_test_samples=prep.n_test_samples,
                                n_features=prep.n_features,
                                model_name=model_name,
                                model_family=spec.family,
                                deterministic=spec.deterministic,
                                fold_index=prep.fold.fold_index,
                                repeat_index=r_idx,
                                seed=seed,
                                host_tag=host_tag,
                                execution_device=bundle.hardware.device,
                                status="SKIPPED_AFTER_FAILURE",
                                error_message=skip_reason,
                            )
                            self._persist_unit(unit)
                        results.append(unit)
                        if tracker is not None:
                            self._emit_tracker_from_unit(
                                tracker,
                                unit,
                                model_index=m_idx,
                                fold_total=len(prepared_folds),
                                timing_repeats=timing_repeats,
                            )
                continue

            # Determine if any unit in this (model, dataset/size) is still uncached
            pending_any = any(
                (
                    rq4_mode,
                    dataset_name,
                    effective_size,
                    model_name,
                    prep.fold.fold_index,
                    r_idx,
                    _resolve_repeat_seed(spec, r_idx, bundle),
                )
                not in completed_map
                for prep in prepared_folds
                for r_idx in range(1, timing_repeats + 1)
            )

            local_breakdown: tuple[str, str] | None = None
            if pending_any and warmup_runs > 0 and prepared_folds:
                warmup_fold = prepared_folds[0]
                warmup_seed = _resolve_repeat_seed(spec, 1, bundle)
                for _ in range(warmup_runs):
                    if self.governor is not None:
                        self.governor.gate_before_step(f"{dataset_name}:{effective_size}:{model_name}:warmup")
                    w_out = self.unit_runner.execute_unit(
                        spec=spec,
                        hardware=bundle.hardware,
                        seed=warmup_seed,
                        X_train_normal=warmup_fold.X_train_normal,
                        X_test=warmup_fold.X_test,
                        y_test=warmup_fold.fold.y_test,
                        calibration_nu=protocol.calibration_nu,
                        effective_processors=effective_processors,
                        fit_timeout_sec=fit_timeout_sec,
                        predict_timeout_sec=predict_timeout_sec,
                        poll_interval_ms=rss_poll_ms,
                        use_subprocess=use_subprocess,
                        is_warmup=True,
                    )
                    if w_out.status != "OK":
                        local_breakdown = (
                            w_out.status,
                            w_out.error_message or f"Warmup failed with {w_out.status}",
                        )
                        if w_out.status in ("OOM", "TIMEOUT"):
                            breakdown_by_model[model_name] = (effective_size, w_out.status)
                        if fail_fast and w_out.status == "FAILED":
                            raise RuntimeError(local_breakdown[1])
                        break

            first_failure_recorded = False
            for prep in prepared_folds:
                for r_idx in range(1, timing_repeats + 1):
                    seed = _resolve_repeat_seed(spec, r_idx, bundle)
                    key = (
                        rq4_mode,
                        dataset_name,
                        effective_size,
                        model_name,
                        prep.fold.fold_index,
                        r_idx,
                        seed,
                    )
                    if key in completed_map:
                        unit = completed_map[key]
                        results.append(unit)
                        if tracker is not None:
                            self._emit_tracker_from_unit(
                                tracker,
                                unit,
                                model_index=m_idx,
                                fold_total=len(prepared_folds),
                                timing_repeats=timing_repeats,
                            )
                        continue

                    if local_breakdown is not None:
                        bd_status, bd_msg = local_breakdown
                        unit_status = (
                            bd_status if not first_failure_recorded else "SKIPPED_AFTER_FAILURE"
                        )
                        first_failure_recorded = True
                        unit = RQ4UnitResult(
                            run_id=run_id,
                            rq4_mode=rq4_mode,
                            dataset_name=dataset_name,
                            sample_size=effective_size,
                            n_train_samples=prep.n_train_samples,
                            n_test_samples=prep.n_test_samples,
                            n_features=prep.n_features,
                            model_name=model_name,
                            model_family=spec.family,
                            deterministic=spec.deterministic,
                            fold_index=prep.fold.fold_index,
                            repeat_index=r_idx,
                            seed=seed,
                            host_tag=host_tag,
                            execution_device=bundle.hardware.device,
                            status=unit_status,
                            error_message=bd_msg,
                        )
                        self._persist_unit(unit)
                        results.append(unit)
                        if tracker is not None:
                            self._emit_tracker_from_unit(
                                tracker,
                                unit,
                                model_index=m_idx,
                                fold_total=len(prepared_folds),
                                timing_repeats=timing_repeats,
                            )
                        continue

                    if tracker is not None:
                        tracker.begin_step(
                            model_name=spec.name,
                            model_index=m_idx,
                            model_family=spec.family,
                            fold_index=prep.fold.fold_index,
                            fold_total=len(prepared_folds),
                            seed=seed,
                            seed_index=r_idx,
                            seed_total=timing_repeats,
                            phase="FITTING",
                        )

                    if self.governor is not None:
                        self.governor.gate_before_step(f"{dataset_name}:{effective_size}:{model_name}")
                    elif self.hardware_tracker is not None:
                        self.hardware_tracker.check_safety_tripwires()

                    outcome = self.unit_runner.execute_unit(
                        spec=spec,
                        hardware=bundle.hardware,
                        seed=seed,
                        X_train_normal=prep.X_train_normal,
                        X_test=prep.X_test,
                        y_test=prep.fold.y_test,
                        calibration_nu=protocol.calibration_nu,
                        effective_processors=effective_processors,
                        fit_timeout_sec=fit_timeout_sec,
                        predict_timeout_sec=predict_timeout_sec,
                        poll_interval_ms=rss_poll_ms,
                        use_subprocess=use_subprocess,
                        is_warmup=False,
                    )

                    unit = RQ4UnitResult(
                        run_id=run_id,
                        rq4_mode=rq4_mode,
                        dataset_name=dataset_name,
                        sample_size=effective_size,
                        n_train_samples=prep.n_train_samples,
                        n_test_samples=prep.n_test_samples,
                        n_features=prep.n_features,
                        model_name=model_name,
                        model_family=spec.family,
                        deterministic=spec.deterministic,
                        fold_index=prep.fold.fold_index,
                        repeat_index=r_idx,
                        seed=seed,
                        host_tag=host_tag,
                        execution_device=outcome.execution_device,
                        threshold=outcome.threshold,
                        metrics=outcome.metrics,
                        resources=outcome.resources,
                        status=outcome.status,
                        error_message=outcome.error_message,
                    )
                    self._persist_unit(unit)
                    results.append(unit)
                    if tracker is not None:
                        self._emit_tracker_from_unit(
                            tracker,
                            unit,
                            model_index=m_idx,
                            fold_total=len(prepared_folds),
                            timing_repeats=timing_repeats,
                            already_began=True,
                        )

                    if outcome.status in ("OOM", "TIMEOUT"):
                        local_breakdown = (
                            outcome.status,
                            outcome.error_message or f"Aborted on {outcome.status}",
                        )
                        first_failure_recorded = True
                        breakdown_by_model.setdefault(model_name, (effective_size, outcome.status))
                    elif outcome.status == "FAILED" and fail_fast:
                        raise RuntimeError(outcome.error_message or f"{model_name} failed")

        del prepared_folds
        gc.collect()
        return results

    def _persist_unit(self, unit: RQ4UnitResult) -> None:
        if self.checkpoint_store is not None:
            self.checkpoint_store.record_unit(unit)

    @staticmethod
    def _emit_tracker_from_unit(
        tracker: ProgressTracker,
        unit: RQ4UnitResult,
        *,
        model_index: int = 1,
        fold_total: int = 5,
        timing_repeats: int = 5,
        already_began: bool = False,
    ) -> None:
        if not already_began:
            tracker.begin_step(
                model_name=unit.model_name,
                model_index=model_index,
                model_family=unit.model_family,
                fold_index=unit.fold_index,
                fold_total=fold_total,
                seed=unit.seed,
                seed_index=unit.repeat_index,
                seed_total=timing_repeats,
                phase="CACHED" if unit.status == "OK" else unit.status,
            )
        if unit.status == "OK" and unit.metrics is not None and unit.resources is not None:
            tracker.record_unit_success(
                aucpr=unit.metrics.aucpr,
                aucroc=unit.metrics.aucroc,
                accuracy=unit.metrics.accuracy,
                mcc=unit.metrics.mcc,
                f1=unit.metrics.f1,
                precision=unit.metrics.precision,
                recall=unit.metrics.recall,
                time_train=unit.resources.time_train,
                time_test=unit.resources.time_test,
                peak_memory_mb=unit.resources.peak_memory_mb,
                memory_delta_mb=unit.resources.memory_delta_mb,
            )
        else:
            tracker.record_unit_failure(
                error_message=f"{unit.status}: {unit.error_message or ''}".strip(),
                skipped=(unit.status == "SKIPPED_AFTER_FAILURE"),
            )

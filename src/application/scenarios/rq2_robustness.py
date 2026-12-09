"""Application use case orchestrating clean RQ2 robustness benchmark execution across data stressors."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.application.services.fold_preparation import (
    aggregate_rq2_noise_summaries,
    aggregate_total_summaries,
    compute_rq2_degradation_summaries,
    filter_normal_inliers,
    normalize_stat_metric_names,
    resolve_seeds_for_model,
)
from src.application.services.progress_tracker import ProgressTracker
from src.domain.entities.experiment_config import ExperimentBundle, ModelSpec
from src.domain.entities.experiment_results import (
    DataFold,
    RQ1UnitResult,
    RQ2DegradationSummary,
    RQ2NoiseLevelSummary,
    RQ2RunSummary,
    RQ2UnitResult,
    StatisticalTestReport,
    UnitResourceMetrics,
)
from src.domain.ports.experiment_ports import (
    CVSplitterPort,
    DataRepositoryPort,
    MetricEvaluatorPort,
    NoiseInjectorPort,
    PreprocessorPort,
    ReportingPort,
    ResourceTrackerPort,
    ResultPersistencePort,
    StatisticalTestPort,
)
from src.domain.entities.model_runtime import BatchedUnitResult, BatchedUnitSpec
from src.domain.ports.hardware_telemetry_ports import HardwareTelemetryPort
from src.domain.ports.model_ports import ModelAdapterFactoryPort
from src.shared_helpers.hardware_resolver import collect_hardware_declaration
from src.shared_helpers.quantile_calibration import compute_quantile_threshold


@dataclass(frozen=True)
class _StressedFold:
    fold: DataFold
    X_train_normal: Any
    X_test: Any
    y_test: Any
    dropped_const_cols: int


class RQ2RobustnessUseCase:
    """Executes leak-free RQ2 benchmark across data stressors, noise levels, models, folds, and seeds."""

    def __init__(
        self,
        *,
        data_repository: DataRepositoryPort,
        cv_splitter: CVSplitterPort,
        preprocessor: PreprocessorPort,
        noise_injector: NoiseInjectorPort,
        model_factory: ModelAdapterFactoryPort,
        resource_tracker: ResourceTrackerPort,
        metric_evaluator: MetricEvaluatorPort,
        statistical_tester: StatisticalTestPort,
        result_store: ResultPersistencePort,
        reporting: ReportingPort | None = None,
        hardware_tracker: HardwareTelemetryPort | None = None,
        governor: Any | None = None,
        batched_runner: Any | None = None,
        checkpoint_store: Any | None = None,
        use_fit_reuse: bool = True,
        resume: bool = False,
    ) -> None:
        self.data_repository = data_repository
        self.cv_splitter = cv_splitter
        self.preprocessor = preprocessor
        self.noise_injector = noise_injector
        self.model_factory = model_factory
        self.resource_tracker = resource_tracker
        self.metric_evaluator = metric_evaluator
        self.statistical_tester = statistical_tester
        self.result_store = result_store
        self.reporting = reporting
        self.hardware_tracker = hardware_tracker
        self.governor = governor
        self.batched_runner = batched_runner
        self.checkpoint_store = checkpoint_store
        self.use_fit_reuse = use_fit_reuse
        self.resume = resume
        self._fitted_model_cache: dict[tuple[str, str, int, int], tuple[Any, float, float, float, float]] = {}
        self._units_since_cache_clear: int = 0

    def _reclaim_runtime_memory(self) -> None:
        """Release cached fitted detectors and clear CUDA memory pools under pressure."""
        for det, *_ in list(self._fitted_model_cache.values()):
            if hasattr(det, "release_resources"):
                try:
                    det.release_resources()
                except Exception:
                    pass
        self._fitted_model_cache.clear()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    @staticmethod
    def _clear_cuda_cache_if_needed(bundle: ExperimentBundle) -> None:
        if "cuda" in bundle.hardware.device:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        gc.collect()

    def execute(
        self,
        bundle: ExperimentBundle,
        *,
        run_id: str,
        tracker: ProgressTracker | None = None,
        render_figures: bool = True,
        fail_fast: bool = False,
        selected_stressor: str | None = None,
    ) -> RQ2RunSummary:
        """Run the full RQ2 robustness workflow across stressors, persist tables/figures, and return summary."""
        configured_stressors = bundle.scenario.stressors
        stressor_names: list[str] = []
        if selected_stressor:
            if selected_stressor not in configured_stressors:
                raise ValueError(
                    f"Selected stressor {selected_stressor!r} not in configured stressors: "
                    f"{list(configured_stressors.keys())}"
                )
            stressor_names = [selected_stressor]
        else:
            stressor_names = [
                name for name, cfg in configured_stressors.items() if cfg.get("enabled", True)
            ]

        if not stressor_names:
            raise ValueError("No active stressors found to execute for RQ2.")

        if tracker is not None:
            tracker.start()

        all_unit_results: list[RQ2UnitResult] = []
        all_noise_summaries: list[RQ2NoiseLevelSummary] = []
        all_degradation_summaries: list[RQ2DegradationSummary] = []
        all_statistical_reports: list[StatisticalTestReport] = []
        all_artifact_paths: dict[str, str] = {}

        try:
            for stressor_name in stressor_names:
                stressor_cfg = configured_stressors[stressor_name]
                noise_levels: list[float] = [
                    float(lvl)
                    for lvl in (stressor_cfg.get("ratios") or stressor_cfg.get("factors") or [0.0])
                ]

                stressor_run_dir = Path(
                    bundle.paths.outputs_experiments_dir,
                    bundle.scenario.rq_id,
                    run_id,
                    stressor_name,
                ).as_posix()

                stressor_units: list[RQ2UnitResult] = []
                for noise_level in noise_levels:
                    level_units = self._run_noise_level(
                        bundle=bundle,
                        run_id=run_id,
                        stressor_name=stressor_name,
                        noise_level=noise_level,
                        tracker=tracker,
                        fail_fast=fail_fast,
                    )
                    stressor_units.extend(level_units)
                    all_unit_results.extend(level_units)

                # Aggregate stressor summaries
                if tracker is not None:
                    tracker.update_phase("AGGREGATING")
                    tracker.log(
                        "STAGE",
                        "STAT",
                        f"Aggregating summaries and statistical tests for stressor {stressor_name}",
                        {"stressor": stressor_name, "units": len(stressor_units)},
                    )

                noise_summaries = aggregate_rq2_noise_summaries(stressor_units)
                degradation_summaries = compute_rq2_degradation_summaries(noise_summaries)
                all_noise_summaries.extend(noise_summaries)
                all_degradation_summaries.extend(degradation_summaries)

                # Statistical comparisons evaluated at maximum stress level
                max_level = max(noise_levels)
                high_stress_units = [u for u in stressor_units if u.noise_level == max_level]
                # Convert to pseudo RQ1 units for total summary aggregation
                pseudo_rq1_units = [
                    RQ1UnitResult(
                        run_id=u.run_id,
                        dataset_name=u.dataset_name,
                        model_name=u.model_name,
                        model_family=u.model_family,
                        deterministic=u.deterministic,
                        fold_index=u.fold_index,
                        seed=u.seed,
                        threshold=u.threshold,
                        metrics=u.metrics,
                        resources=u.resources,
                        status=u.status,
                        error_message=u.error_message,
                    )
                    for u in high_stress_units
                ]
                total_summaries = aggregate_total_summaries(pseudo_rq1_units)
                stat_metrics = normalize_stat_metric_names(bundle.scenario.metrics)
                stat_tests = bundle.scenario.statistical_tests or ("friedman", "nemenyi", "wilcoxon")
                statistical_reports = self.statistical_tester.analyze(
                    total_summaries,
                    reference_model="SFF_OD",
                    metrics=stat_metrics,
                    alpha=0.05,
                    tests=stat_tests,
                )
                all_statistical_reports.extend(statistical_reports)

                # Persist per-stressor results
                hw_details, hw_declaration = collect_hardware_declaration(bundle.hardware)
                setup_metadata = {
                    "rq_id": bundle.scenario.rq_id,
                    "scenario": bundle.scenario.scenario_name,
                    "stressor": stressor_name,
                    "noise_levels": noise_levels,
                    "preset": bundle.preset_name,
                    "models": list(bundle.models.keys()),
                    "datasets": list(bundle.data_pool.active_datasets()),
                    "scaler": bundle.protocol.preprocessing.scaler,
                    "nu": bundle.protocol.calibration_nu,
                    "n_splits": bundle.protocol.n_splits,
                    "seeds": list(bundle.protocol.stochastic_seeds),
                    "base_seed": bundle.protocol.base_seed,
                    "hardware_profile": bundle.hardware.name,
                    "hardware_details": hw_details,
                    "hardware_declaration": hw_declaration,
                }
                saved_files = self.result_store.save_rq2_results(
                    run_dir=stressor_run_dir,
                    stressor_name=stressor_name,
                    setup_metadata=setup_metadata,
                    unit_results=stressor_units,
                    noise_summaries=noise_summaries,
                    degradation_summaries=degradation_summaries,
                    statistical_reports=statistical_reports,
                )
                all_artifact_paths.update(saved_files)

                # Render figures
                if render_figures and self.reporting is not None:
                    figs_dir = Path(stressor_run_dir, "statistic", "figures").as_posix()
                    rendered_figs = self.reporting.render_rq2_figures(
                        figures_dir=figs_dir,
                        stressor_name=stressor_name,
                        noise_summaries=noise_summaries,
                        statistical_reports=statistical_reports,
                    )
                    all_artifact_paths.update(rendered_figs)

            if tracker is not None:
                tracker.finish(status="COMPLETED")

        except Exception as exc:
            if tracker is not None:
                tracker.finish(status="FAILED", error_summary=str(exc))
            raise
        finally:
            self._reclaim_runtime_memory()

        succeeded = sum(1 for u in all_unit_results if u.status == "OK")
        failed = sum(1 for u in all_unit_results if u.status != "OK")

        return RQ2RunSummary(
            run_id=run_id,
            rq_id=bundle.scenario.rq_id,
            preset_name=bundle.preset_name,
            output_dir=Path(bundle.paths.outputs_experiments_dir, bundle.scenario.rq_id, run_id).as_posix(),
            stressors=tuple(stressor_names),
            total_units=len(all_unit_results),
            succeeded_units=succeeded,
            failed_units=failed,
            noise_summaries=tuple(all_noise_summaries),
            degradation_summaries=tuple(all_degradation_summaries),
            statistical_reports=tuple(all_statistical_reports),
            artifact_paths=all_artifact_paths,
        )

    def _run_noise_level(
        self,
        *,
        bundle: ExperimentBundle,
        run_id: str,
        stressor_name: str,
        noise_level: float,
        tracker: ProgressTracker | None,
        fail_fast: bool,
    ) -> list[RQ2UnitResult]:
        active_datasets = bundle.data_pool.active_datasets()
        units: list[RQ2UnitResult] = []

        completed_map: dict[tuple[str, str, float, int, int], RQ2UnitResult] = {}
        if self.checkpoint_store and self.resume:
            completed_map = self.checkpoint_store.load_completed_units(stressor_name)

        for ds_idx, ds_name in enumerate(active_datasets, start=1):
            protocol = bundle.protocol
            sweep_label = f"{stressor_name}:{noise_level:g}"

            # Fast-skip dataset load/split/preprocessing if all units are already checkpointed.
            if self.resume and completed_map:
                resumed_ds_units: list[RQ2UnitResult] = []
                all_present = True
                for model_name, model_spec in bundle.models.items():
                    seeds = resolve_seeds_for_model(model_spec, protocol)
                    for fold_i in range(1, protocol.n_splits + 1):
                        for seed in seeds:
                            ckey = (ds_name, model_name, noise_level, fold_i, seed)
                            if ckey not in completed_map:
                                all_present = False
                                break
                            resumed_ds_units.append(completed_map[ckey])
                        if not all_present:
                            break
                    if not all_present:
                        break

                if all_present:
                    if tracker is not None:
                        tracker.begin_dataset(
                            dataset_name=ds_name,
                            dataset_index=ds_idx,
                            n_samples=0,
                            n_features=0,
                            outlier_count=0,
                            sweep_label=sweep_label,
                        )
                        idx_cursor = 0
                        for model_idx, (model_name, model_spec) in enumerate(bundle.models.items(), start=1):
                            seeds = resolve_seeds_for_model(model_spec, protocol)
                            for fold_i in range(1, protocol.n_splits + 1):
                                for seed_idx, seed in enumerate(seeds, start=1):
                                    unit = resumed_ds_units[idx_cursor]
                                    idx_cursor += 1
                                    tracker.begin_step(
                                        model_name=model_name,
                                        model_index=model_idx,
                                        model_family=model_spec.family,
                                        fold_index=fold_i,
                                        fold_total=protocol.n_splits,
                                        seed=seed,
                                        seed_index=seed_idx,
                                        seed_total=len(seeds),
                                        phase="RESUMED",
                                    )
                                    if unit.status == "OK" and unit.metrics and unit.resources:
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
                                            error_message=unit.error_message or "Resumed failure"
                                        )
                    units.extend(resumed_ds_units)
                    continue

            if self.governor is not None:
                self.governor.gate_before_step(
                    f"load:{ds_name}",
                    reclaim_callback=self._reclaim_runtime_memory,
                )
            elif self.hardware_tracker is not None:
                self.hardware_tracker.check_safety_tripwires()

            try:
                loaded = self.data_repository.load_dataset(
                    bundle.data_pool.subdir,
                    ds_name,
                    max_samples=bundle.data_pool.max_samples,
                    seed=protocol.base_seed,
                )
                folds = self.cv_splitter.split_stratified(
                    loaded.X,
                    loaded.y,
                    n_splits=protocol.n_splits,
                    shuffle=protocol.stratified,
                    seed=protocol.base_seed,
                )
            except Exception as exc:
                if fail_fast:
                    raise
                # Dataset level failure across models
                for model_name, model_spec in bundle.models.items():
                    for fold_i in range(1, protocol.n_splits + 1):
                        for seed in resolve_seeds_for_model(model_spec, protocol):
                            failed_unit = RQ2UnitResult(
                                run_id=run_id,
                                dataset_name=ds_name,
                                model_name=model_name,
                                model_family=model_spec.family,
                                deterministic=model_spec.deterministic,
                                stressor=stressor_name,
                                noise_level=noise_level,
                                fold_index=fold_i,
                                seed=seed,
                                status="FAILED",
                                error_message=f"Dataset split failed on {ds_name}: {exc}",
                            )
                            units.append(failed_unit)
                            if tracker is not None:
                                tracker.begin_step(
                                    model_name=model_name,
                                    model_index=1,
                                    model_family=model_spec.family,
                                    fold_index=fold_i,
                                    fold_total=protocol.n_splits,
                                    seed=seed,
                                    seed_index=1,
                                    seed_total=1,
                                    phase="SKIPPED",
                                )
                                tracker.record_unit_failure(error_message=str(exc))
                continue

            ds_loaded_name = loaded.name
            if tracker is not None:
                tracker.begin_dataset(
                    dataset_name=ds_loaded_name,
                    dataset_index=ds_idx,
                    n_samples=loaded.n_samples,
                    n_features=loaded.n_features,
                    outlier_count=loaded.outlier_count,
                    sweep_label=sweep_label,
                )

            prepared_folds = self._prepare_stressed_folds(
                folds=folds,
                stressor_name=stressor_name,
                noise_level=noise_level,
                scaler_name=protocol.preprocessing.scaler,
                base_seed=protocol.base_seed,
            )
            # Release raw loaded dataset and unscaled folds immediately; keep only 5 unique prepared folds in RAM.
            del loaded, folds
            gc.collect()

            ds_units = self._run_models_on_folds(
                bundle=bundle,
                run_id=run_id,
                dataset_name=ds_loaded_name,
                stressor_name=stressor_name,
                noise_level=noise_level,
                prepared_folds=prepared_folds,
                tracker=tracker,
                fail_fast=fail_fast,
                completed_map=completed_map,
            )
            units.extend(ds_units)
            del prepared_folds
            gc.collect()

        return units

    def _prepare_stressed_folds(
        self,
        *,
        folds: list[DataFold],
        stressor_name: str,
        noise_level: float,
        scaler_name: str,
        base_seed: int,
    ) -> list[_StressedFold]:
        prepared: list[_StressedFold] = []
        for fold in folds:
            fold_seed = base_seed + fold.fold_index

            if stressor_name == "irrelevant_features":
                X_tr_noisy, X_te_noisy, _ = self.noise_injector.inject_irrelevant_features(
                    fold.X_train,
                    fold.X_test,
                    noise_ratio=float(noise_level),
                    seed=fold_seed,
                )
                X_tr_norm = filter_normal_inliers(X_tr_noisy, fold.y_train)
                X_tr_clean, X_te_clean, n_dropped = self.preprocessor.fit_transform_fold(
                    X_tr_norm,
                    X_te_noisy,
                    scaler_name=scaler_name,
                    seed=base_seed,
                    drop_constant=True,
                )
                prepared.append(
                    _StressedFold(
                        fold=fold,
                        X_train_normal=X_tr_clean,
                        X_test=X_te_clean,
                        y_test=fold.y_test,
                        dropped_const_cols=n_dropped,
                    )
                )

            elif stressor_name in ("duplicate_features", "duplicated_anomalies"):
                X_tr_norm = filter_normal_inliers(fold.X_train, fold.y_train)
                X_tr_clean, X_te_clean, n_dropped = self.preprocessor.fit_transform_fold(
                    X_tr_norm,
                    fold.X_test,
                    scaler_name=scaler_name,
                    seed=base_seed,
                    drop_constant=True,
                )
                X_te_dup, y_te_dup = self.noise_injector.inject_duplicated_anomalies(
                    X_te_clean,
                    fold.y_test,
                    duplicate_factor=int(noise_level),
                )
                prepared.append(
                    _StressedFold(
                        fold=fold,
                        X_train_normal=X_tr_clean,
                        X_test=X_te_dup,
                        y_test=y_te_dup,
                        dropped_const_cols=n_dropped,
                    )
                )

            elif stressor_name == "label_contamination":
                _, y_tr_flipped = self.noise_injector.inject_label_contamination(
                    fold.X_train,
                    fold.y_train,
                    contamination_ratio=float(noise_level),
                    seed=fold_seed,
                )
                X_tr_norm = filter_normal_inliers(fold.X_train, y_tr_flipped)
                X_tr_clean, X_te_clean, n_dropped = self.preprocessor.fit_transform_fold(
                    X_tr_norm,
                    fold.X_test,
                    scaler_name=scaler_name,
                    seed=base_seed,
                    drop_constant=True,
                )
                prepared.append(
                    _StressedFold(
                        fold=fold,
                        X_train_normal=X_tr_clean,
                        X_test=X_te_clean,
                        y_test=fold.y_test,
                        dropped_const_cols=n_dropped,
                    )
                )
            else:
                raise ValueError(f"Unsupported stressor name: {stressor_name!r}")

        return prepared

    def _run_models_on_folds(
        self,
        *,
        bundle: ExperimentBundle,
        run_id: str,
        dataset_name: str,
        stressor_name: str,
        noise_level: float,
        prepared_folds: list[_StressedFold],
        tracker: ProgressTracker | None,
        fail_fast: bool,
        completed_map: dict[tuple[str, str, float, int, int], RQ2UnitResult] | None = None,
    ) -> list[RQ2UnitResult]:
        protocol = bundle.protocol
        units: list[RQ2UnitResult] = []
        comp_map = completed_map or {}

        for model_idx, (model_name, model_spec) in enumerate(bundle.models.items(), start=1):
            seeds = resolve_seeds_for_model(model_spec, protocol)

            can_batch = (
                self.batched_runner is not None
                and "cuda" in bundle.hardware.device
                and model_name in ("DRLAD", "DeepSVDD", "AutoEncoder", "NeuTraL_AD")
            )

            # -------------------------------------------------------------
            # Path A: Inter-Fold & Inter-Seed GPU Batching (M <= 25)
            # -------------------------------------------------------------
            if can_batch:
                pending_items: list[tuple[_StressedFold, int]] = []
                for fold_struct in prepared_folds:
                    fold_idx = fold_struct.fold.fold_index
                    for seed_idx, seed in enumerate(seeds, start=1):
                        ckey = (dataset_name, model_name, noise_level, fold_idx, seed)
                        if ckey in comp_map:
                            unit = comp_map[ckey]
                            units.append(unit)
                            if tracker is not None:
                                tracker.begin_step(
                                    model_name=model_name,
                                    model_index=model_idx,
                                    model_family=model_spec.family,
                                    fold_index=fold_idx,
                                    fold_total=len(prepared_folds),
                                    seed=seed,
                                    seed_index=seed_idx,
                                    seed_total=len(seeds),
                                    phase="RESUMED",
                                )
                                if unit.status == "OK" and unit.metrics and unit.resources:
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
                                    tracker.record_unit_failure(error_message=unit.error_message or "Resumed failure")
                        else:
                            pending_items.append((fold_struct, seed))

                # Check fit-reuse for duplicate_features
                if self.use_fit_reuse and stressor_name == "duplicate_features":
                    remaining_after_reuse: list[tuple[_StressedFold, int]] = []
                    for fold_struct, seed in pending_items:
                        fold_idx = fold_struct.fold.fold_index
                        cache_key = (dataset_name, model_name, fold_idx, seed)
                        if cache_key in self._fitted_model_cache:
                            det, thresh, t_train, p_fit, d_fit = self._fitted_model_cache[cache_key]
                            if tracker is not None:
                                tracker.begin_step(
                                    model_name=model_name,
                                    model_index=model_idx,
                                    model_family=model_spec.family,
                                    fold_index=fold_idx,
                                    fold_total=len(prepared_folds),
                                    seed=seed,
                                    seed_index=seeds.index(seed) + 1,
                                    seed_total=len(seeds),
                                    phase="INFER_REUSE",
                                )
                            te_scores, t_test, p_test, d_test = self.resource_tracker.measure_call(
                                lambda: det.decision_function(fold_struct.X_test)
                            )
                            m = self.metric_evaluator.evaluate(fold_struct.y_test, te_scores, threshold=thresh)
                            res_metrics = UnitResourceMetrics(
                                time_train=0.0,
                                time_test=t_test,
                                time_total=t_test,
                                peak_memory_mb=max(p_fit, p_test),
                                memory_delta_mb=max(d_fit, d_test, 0.0),
                            )
                            unit = RQ2UnitResult(
                                run_id=run_id,
                                dataset_name=dataset_name,
                                model_name=model_name,
                                model_family=model_spec.family,
                                deterministic=model_spec.deterministic,
                                stressor=stressor_name,
                                noise_level=noise_level,
                                fold_index=fold_idx,
                                seed=seed,
                                threshold=thresh,
                                metrics=m,
                                resources=res_metrics,
                                status="OK",
                            )
                            units.append(unit)
                            if self.checkpoint_store:
                                self.checkpoint_store.record_unit(unit)
                            if tracker is not None:
                                tracker.record_unit_success(
                                    aucpr=m.aucpr,
                                    aucroc=m.aucroc,
                                    accuracy=m.accuracy,
                                    mcc=m.mcc,
                                    f1=m.f1,
                                    precision=m.precision,
                                    recall=m.recall,
                                    time_train=0.0,
                                    time_test=t_test,
                                    peak_memory_mb=res_metrics.peak_memory_mb,
                                    memory_delta_mb=res_metrics.memory_delta_mb,
                                )
                        else:
                            remaining_after_reuse.append((fold_struct, seed))
                    pending_items = remaining_after_reuse

                # Group by (N, fold_index) on 6GB (M=5 per-fold seed batching) or by N on higher-M GPUs.
                max_allowed = bundle.hardware.max_batched_models or 25
                batch_by_fold = max_allowed <= max(1, len(seeds))
                size_groups: dict[tuple[int, int], list[tuple[_StressedFold, int]]] = {}
                for fold_struct, seed in pending_items:
                    group_key = (
                        len(fold_struct.X_train_normal),
                        fold_struct.fold.fold_index if batch_by_fold else 0,
                    )
                    size_groups.setdefault(group_key, []).append((fold_struct, seed))

                model_bs = int(model_spec.params.get("batch_size", 64))
                unbatched_fallback: list[tuple[_StressedFold, int]] = []
                for (n_tr, _fold_key), group_items in size_groups.items():
                    curr_items = list(group_items)
                    while curr_items:
                        d_feat = curr_items[0][0].X_train_normal.shape[1]
                        m_cap = (
                            self.governor.compute_dynamic_m(
                                n_tr,
                                d_feat,
                                base_m=len(curr_items),
                                model_name=model_name,
                                batch_size=model_bs,
                            )
                            if self.governor
                            else len(curr_items)
                        )
                        m_cap = max(1, min(m_cap, max_allowed, len(curr_items)))

                        batch_slice = curr_items[:m_cap]
                        specs = [
                            BatchedUnitSpec(
                                unit_id=f"{dataset_name}_{model_name}_{fs.fold.fold_index}_{s}",
                                model_name=model_name,
                                seed=s,
                                X_train=fs.X_train_normal,
                                X_test=fs.X_test,
                                params=dict(model_spec.params),
                            )
                            for fs, s in batch_slice
                        ]

                        if tracker is not None:
                            first_fs, first_s = batch_slice[0]
                            tracker.begin_step(
                                model_name=model_name,
                                model_index=model_idx,
                                model_family=model_spec.family,
                                fold_index=first_fs.fold.fold_index,
                                fold_total=len(prepared_folds),
                                seed=first_s,
                                seed_index=1,
                                seed_total=len(seeds),
                                phase=f"BATCH_M={len(specs)}",
                            )

                        if self.governor is not None:
                            self.governor.gate_before_step(
                                f"{dataset_name}:{model_name}",
                                reclaim_callback=self._reclaim_runtime_memory,
                            )

                        try:
                            batch_res, el_sec, p_mb, d_mb = self.resource_tracker.measure_call(
                                lambda: self.batched_runner.run_slice(specs)
                            )
                            unit_t = el_sec / max(1, len(specs))

                            for (fs, s), b_item in zip(batch_slice, batch_res):
                                m = self.metric_evaluator.evaluate(
                                    fs.y_test, b_item.test_scores, threshold=b_item.threshold
                                )
                                res_metrics = UnitResourceMetrics(
                                    time_train=unit_t,
                                    time_test=0.0,
                                    time_total=unit_t,
                                    peak_memory_mb=p_mb,
                                    memory_delta_mb=d_mb,
                                )
                                unit = RQ2UnitResult(
                                    run_id=run_id,
                                    dataset_name=dataset_name,
                                    model_name=model_name,
                                    model_family=model_spec.family,
                                    deterministic=model_spec.deterministic,
                                    stressor=stressor_name,
                                    noise_level=noise_level,
                                    fold_index=fs.fold.fold_index,
                                    seed=s,
                                    threshold=b_item.threshold,
                                    metrics=m,
                                    resources=res_metrics,
                                    status="OK",
                                )
                                units.append(unit)
                                if self.checkpoint_store:
                                    self.checkpoint_store.record_unit(unit)
                                if tracker is not None:
                                    tracker.record_unit_success(
                                        aucpr=m.aucpr,
                                        aucroc=m.aucroc,
                                        accuracy=m.accuracy,
                                        mcc=m.mcc,
                                        f1=m.f1,
                                        precision=m.precision,
                                        recall=m.recall,
                                        time_train=unit_t,
                                        time_test=0.0,
                                        peak_memory_mb=p_mb,
                                        memory_delta_mb=d_mb,
                                    )

                            curr_items = curr_items[len(batch_slice):]
                            self._units_since_cache_clear += len(batch_slice)

                            if self.hardware_tracker is not None and tracker is not None:
                                live_hw = self.hardware_tracker.capture_telemetry(
                                    allocated_processors=bundle.hardware.num_workers,
                                    policy_label="GPU_GOVERNED_90",
                                    active_batched_models=len(specs),
                                    cuda_graphs_active=self.batched_runner.use_cuda_graphs,
                                    governor_action=self.governor.last_action if self.governor else "STEADY",
                                )
                                tracker.update_hardware_telemetry(live_hw)

                        except Exception:
                            # Add remainder of group to fallback and exit batching
                            unbatched_fallback.extend(curr_items)
                            break

                # Execute any unbatched fallback units individually
                for fs, seed in unbatched_fallback:
                    fold_idx = fs.fold.fold_index
                    seed_idx = seeds.index(seed) + 1
                    if tracker is not None:
                        tracker.begin_step(
                            model_name=model_name,
                            model_index=model_idx,
                            model_family=model_spec.family,
                            fold_index=fold_idx,
                            fold_total=len(prepared_folds),
                            seed=seed,
                            seed_index=seed_idx,
                            seed_total=len(seeds),
                            phase="FITTING_FALLBACK",
                        )
                    if self.governor is not None:
                        self.governor.gate_before_step(
                            f"{dataset_name}:{model_name}",
                            reclaim_callback=self._reclaim_runtime_memory,
                        )
                    unit, detector = self._run_single_unit_with_detector(
                        bundle=bundle,
                        run_id=run_id,
                        dataset_name=dataset_name,
                        model_name=model_name,
                        model_spec=model_spec,
                        stressor_name=stressor_name,
                        noise_level=noise_level,
                        fold_index=fold_idx,
                        seed=seed,
                        X_train=fs.X_train_normal,
                        X_test=fs.X_test,
                        y_test=fs.y_test,
                        calibration_nu=protocol.calibration_nu,
                    )
                    units.append(unit)
                    if self.checkpoint_store:
                        self.checkpoint_store.record_unit(unit)
                    if detector is not None and hasattr(detector, "release_resources"):
                        detector.release_resources()
                    self._units_since_cache_clear += 1

                clear_thresh = bundle.hardware.clear_cuda_cache_every_n_units
                if self._units_since_cache_clear >= clear_thresh:
                    self._clear_cuda_cache_if_needed(bundle)
                    self._units_since_cache_clear = 0
                else:
                    gc.collect()

                continue

            # -------------------------------------------------------------
            # Path B: Standard Per-Fold Execution (Classical / DIF / LUNAR)
            # -------------------------------------------------------------
            for fold_struct in prepared_folds:
                fold_idx = fold_struct.fold.fold_index
                X_tr_norm = fold_struct.X_train_normal
                X_te = fold_struct.X_test
                y_te = fold_struct.y_test

                # 1. Filter out seeds already recorded in checkpoint ledger
                uncompleted_seeds: list[int] = []
                for seed_idx, seed in enumerate(seeds, start=1):
                    ckey = (dataset_name, model_name, noise_level, fold_idx, seed)
                    if ckey in comp_map:
                        unit = comp_map[ckey]
                        units.append(unit)
                        if tracker is not None:
                            tracker.begin_step(
                                model_name=model_name,
                                model_index=model_idx,
                                model_family=model_spec.family,
                                fold_index=fold_idx,
                                fold_total=len(prepared_folds),
                                seed=seed,
                                seed_index=seed_idx,
                                seed_total=len(seeds),
                                phase="RESUMED",
                            )
                            if unit.status == "OK" and unit.metrics and unit.resources:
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
                                tracker.record_unit_failure(error_message=unit.error_message or "Resumed failure")
                    else:
                        uncompleted_seeds.append(seed)

                if not uncompleted_seeds:
                    continue

                # 2. Check for fit-reuse on duplicate_features (normal train fold is identical across factors)
                if self.use_fit_reuse and stressor_name == "duplicate_features":
                    remaining_after_reuse_single: list[int] = []
                    for seed in uncompleted_seeds:
                        cache_key = (dataset_name, model_name, fold_idx, seed)
                        if cache_key in self._fitted_model_cache:
                            det, thresh, t_train, p_fit, d_fit = self._fitted_model_cache[cache_key]
                            if tracker is not None:
                                tracker.begin_step(
                                    model_name=model_name,
                                    model_index=model_idx,
                                    model_family=model_spec.family,
                                    fold_index=fold_idx,
                                    fold_total=len(prepared_folds),
                                    seed=seed,
                                    seed_index=seeds.index(seed) + 1,
                                    seed_total=len(seeds),
                                    phase="INFER_REUSE",
                                )
                            te_scores, t_test, p_test, d_test = self.resource_tracker.measure_call(
                                lambda: det.decision_function(X_te)
                            )
                            m = self.metric_evaluator.evaluate(y_te, te_scores, threshold=thresh)
                            res_metrics = UnitResourceMetrics(
                                time_train=0.0,
                                time_test=t_test,
                                time_total=t_test,
                                peak_memory_mb=max(p_fit, p_test),
                                memory_delta_mb=max(d_fit, d_test, 0.0),
                            )
                            unit = RQ2UnitResult(
                                run_id=run_id,
                                dataset_name=dataset_name,
                                model_name=model_name,
                                model_family=model_spec.family,
                                deterministic=model_spec.deterministic,
                                stressor=stressor_name,
                                noise_level=noise_level,
                                fold_index=fold_idx,
                                seed=seed,
                                threshold=thresh,
                                metrics=m,
                                resources=res_metrics,
                                status="OK",
                            )
                            units.append(unit)
                            if self.checkpoint_store:
                                self.checkpoint_store.record_unit(unit)
                            if tracker is not None:
                                tracker.record_unit_success(
                                    aucpr=m.aucpr,
                                    aucroc=m.aucroc,
                                    accuracy=m.accuracy,
                                    mcc=m.mcc,
                                    f1=m.f1,
                                    precision=m.precision,
                                    recall=m.recall,
                                    time_train=0.0,
                                    time_test=t_test,
                                    peak_memory_mb=res_metrics.peak_memory_mb,
                                    memory_delta_mb=res_metrics.memory_delta_mb,
                                )
                        else:
                            remaining_after_reuse_single.append(seed)
                    uncompleted_seeds = remaining_after_reuse_single

                if not uncompleted_seeds:
                    continue

                # 3. Standard single unit execution for remaining seeds
                for seed in uncompleted_seeds:
                    seed_idx = seeds.index(seed) + 1
                    if tracker is not None:
                        tracker.begin_step(
                            model_name=model_name,
                            model_index=model_idx,
                            model_family=model_spec.family,
                            fold_index=fold_idx,
                            fold_total=len(prepared_folds),
                            seed=seed,
                            seed_index=seed_idx,
                            seed_total=len(seeds),
                            phase="FITTING",
                        )

                    if self.governor is not None:
                        self.governor.gate_before_step(
                            f"{dataset_name}:{model_name}",
                            reclaim_callback=self._reclaim_runtime_memory,
                        )

                    unit, detector = self._run_single_unit_with_detector(
                        bundle=bundle,
                        run_id=run_id,
                        dataset_name=dataset_name,
                        model_name=model_name,
                        model_spec=model_spec,
                        stressor_name=stressor_name,
                        noise_level=noise_level,
                        fold_index=fold_idx,
                        seed=seed,
                        X_train=X_tr_norm,
                        X_test=X_te,
                        y_test=y_te,
                        calibration_nu=protocol.calibration_nu,
                    )
                    units.append(unit)
                    if self.checkpoint_store:
                        self.checkpoint_store.record_unit(unit)

                    if (
                        self.use_fit_reuse
                        and stressor_name == "duplicate_features"
                        and detector is not None
                        and unit.status == "OK"
                    ):
                        # Offload PyTorch weights to Host RAM while cached so VRAM remains free.
                        if hasattr(detector, "offload_to_cpu"):
                            try:
                                detector.offload_to_cpu()
                            except Exception:
                                pass
                        if len(self._fitted_model_cache) >= 50:
                            oldest_key = next(iter(self._fitted_model_cache))
                            old_det, *_ = self._fitted_model_cache.pop(oldest_key)
                            if hasattr(old_det, "release_resources"):
                                old_det.release_resources()
                        self._fitted_model_cache[(dataset_name, model_name, fold_idx, seed)] = (
                            detector,
                            unit.threshold or 0.0,
                            unit.resources.time_train if unit.resources else 0.0,
                            unit.resources.peak_memory_mb if unit.resources else 0.0,
                            unit.resources.memory_delta_mb if unit.resources else 0.0,
                        )
                    elif detector is not None and hasattr(detector, "release_resources"):
                        detector.release_resources()

                    if tracker is not None:
                        if unit.status == "OK" and unit.metrics and unit.resources:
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
                            tracker.record_unit_failure(error_message=unit.error_message or "Unit failed")

                    if unit.status != "OK" and fail_fast:
                        raise RuntimeError(
                            f"Fail-fast triggered by {model_name} on {dataset_name} "
                            f"fold {fold_idx} seed {seed} stressor {stressor_name} "
                            f"level {noise_level}: {unit.error_message}"
                        )

                    self._units_since_cache_clear += 1

                # Periodic CUDA cache clear
                clear_thresh = bundle.hardware.clear_cuda_cache_every_n_units
                if self._units_since_cache_clear >= clear_thresh and "cuda" in bundle.hardware.device:
                    try:
                        import torch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        self._units_since_cache_clear = 0
                    except Exception:
                        pass
                gc.collect()

        return units

    def _run_single_unit_with_detector(
        self,
        *,
        bundle: ExperimentBundle,
        run_id: str,
        dataset_name: str,
        model_name: str,
        model_spec: ModelSpec,
        stressor_name: str,
        noise_level: float,
        fold_index: int,
        seed: int,
        X_train: Any,
        X_test: Any,
        y_test: Any,
        calibration_nu: float,
    ) -> tuple[RQ2UnitResult, Any | None]:
        detector = None
        try:
            n_features = int(X_train.shape[1] if hasattr(X_train, "shape") else len(X_train[0]))
            detector = self.model_factory.create_detector(
                model_spec,
                hardware=bundle.hardware,
                seed=seed,
                params_override={
                    "in_features": n_features,
                    "n_features": n_features,
                },
            )

            _, time_train, peak_fit, delta_fit = self.resource_tracker.measure_call(
                lambda: detector.fit(X_train)
            )

            train_score_fn = getattr(detector, "training_scores", detector.decision_function)
            train_scores = train_score_fn(X_train)
            threshold = compute_quantile_threshold(train_scores, calibration_nu=calibration_nu)

            test_scores, time_test, peak_test, delta_test = self.resource_tracker.measure_call(
                lambda: detector.decision_function(X_test)
            )

            metrics = self.metric_evaluator.evaluate(y_test, test_scores, threshold=threshold)
            resources = UnitResourceMetrics(
                time_train=time_train,
                time_test=time_test,
                time_total=time_train + time_test,
                peak_memory_mb=max(peak_fit, peak_test),
                memory_delta_mb=max(delta_fit, delta_test, 0.0),
            )

            unit = RQ2UnitResult(
                run_id=run_id,
                dataset_name=dataset_name,
                model_name=model_name,
                model_family=model_spec.family,
                deterministic=model_spec.deterministic,
                stressor=stressor_name,
                noise_level=noise_level,
                fold_index=fold_index,
                seed=seed,
                threshold=threshold,
                metrics=metrics,
                resources=resources,
                status="OK",
            )
            return unit, detector

        except Exception as exc:
            unit = RQ2UnitResult(
                run_id=run_id,
                dataset_name=dataset_name,
                model_name=model_name,
                model_family=model_spec.family,
                deterministic=model_spec.deterministic,
                stressor=stressor_name,
                noise_level=noise_level,
                fold_index=fold_index,
                seed=seed,
                status="FAILED",
                error_message=str(exc),
            )
            return unit, None

    def _run_single_unit(
        self,
        *,
        bundle: ExperimentBundle,
        run_id: str,
        dataset_name: str,
        model_name: str,
        model_spec: ModelSpec,
        stressor_name: str,
        noise_level: float,
        fold_index: int,
        seed: int,
        X_train: Any,
        X_test: Any,
        y_test: Any,
        calibration_nu: float,
    ) -> RQ2UnitResult:
        unit, _ = self._run_single_unit_with_detector(
            bundle=bundle,
            run_id=run_id,
            dataset_name=dataset_name,
            model_name=model_name,
            model_spec=model_spec,
            stressor_name=stressor_name,
            noise_level=noise_level,
            fold_index=fold_index,
            seed=seed,
            X_train=X_train,
            X_test=X_test,
            y_test=y_test,
            calibration_nu=calibration_nu,
        )
        return unit

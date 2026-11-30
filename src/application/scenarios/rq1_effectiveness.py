"""Application use case orchestrating clean RQ1 effectiveness benchmark execution."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.application.services.fold_preparation import (
    aggregate_kfold_summaries,
    aggregate_seed_summaries,
    aggregate_total_summaries,
    filter_normal_inliers,
    normalize_stat_metric_names,
    resolve_seeds_for_model,
)
from src.application.services.progress_tracker import ProgressTracker
from src.domain.entities.experiment_config import ExperimentBundle, ModelSpec
from src.domain.entities.experiment_results import (
    DataFold,
    RQ1RunSummary,
    RQ1UnitResult,
    UnitResourceMetrics,
)
from src.domain.ports.experiment_ports import (
    CVSplitterPort,
    DataRepositoryPort,
    MetricEvaluatorPort,
    PreprocessorPort,
    ReportingPort,
    ResourceTrackerPort,
    ResultPersistencePort,
    StatisticalTestPort,
)
from src.domain.ports.hardware_telemetry_ports import HardwareTelemetryPort
from src.domain.ports.model_ports import ModelAdapterFactoryPort
from src.shared_helpers.hardware_resolver import collect_hardware_declaration
from src.shared_helpers.quantile_calibration import compute_quantile_threshold


@dataclass(frozen=True)
class _PreparedFold:
    fold: DataFold
    X_train_normal: Any
    X_test: Any
    dropped_const_cols: int


class RQ1EffectivenessUseCase:
    """Executes leak-free CV evaluation across datasets, models, folds, and seeds."""

    def __init__(
        self,
        *,
        data_repository: DataRepositoryPort,
        cv_splitter: CVSplitterPort,
        preprocessor: PreprocessorPort,
        model_factory: ModelAdapterFactoryPort,
        resource_tracker: ResourceTrackerPort,
        metric_evaluator: MetricEvaluatorPort,
        statistical_tester: StatisticalTestPort,
        result_store: ResultPersistencePort,
        reporting: ReportingPort | None = None,
        hardware_tracker: HardwareTelemetryPort | None = None,
        governor: Any | None = None,
    ) -> None:
        self.data_repository = data_repository
        self.cv_splitter = cv_splitter
        self.preprocessor = preprocessor
        self.model_factory = model_factory
        self.resource_tracker = resource_tracker
        self.metric_evaluator = metric_evaluator
        self.statistical_tester = statistical_tester
        self.result_store = result_store
        self.reporting = reporting
        self.hardware_tracker = hardware_tracker
        self.governor = governor

    def execute(
        self,
        bundle: ExperimentBundle,
        *,
        run_id: str,
        tracker: ProgressTracker | None = None,
        render_figures: bool = True,
        fail_fast: bool = False,
    ) -> RQ1RunSummary:
        """Run the full RQ1 effectiveness workflow, persist tables/figures, and return summary."""
        run_dir = self.result_store.resolve_run_dir(
            bundle.paths.outputs_experiments_dir,
            bundle.scenario.rq_id,
            run_id,
        )
        active_datasets = bundle.data_pool.active_datasets()
        unit_results: list[RQ1UnitResult] = []

        if tracker is not None:
            tracker.start()

        try:
            for ds_idx, ds_name in enumerate(active_datasets, start=1):
                ds_units = self._run_single_dataset(
                    bundle=bundle,
                    run_id=run_id,
                    dataset_name=ds_name,
                    dataset_index=ds_idx,
                    tracker=tracker,
                    fail_fast=fail_fast,
                )
                unit_results.extend(ds_units)

            if tracker is not None:
                tracker.update_phase("AGGREGATING")
                tracker.log(
                    "STAGE",
                    "STAT",
                    "Aggregating k-fold, seed, and total summaries + statistical tests",
                    {"units": len(unit_results)},
                )

            kfold_summaries = aggregate_kfold_summaries(unit_results)
            seed_summaries = aggregate_seed_summaries(unit_results)
            total_summaries = aggregate_total_summaries(unit_results)

            stat_metrics = normalize_stat_metric_names(bundle.scenario.metrics)
            stat_tests = bundle.scenario.statistical_tests or ("friedman", "nemenyi", "wilcoxon")
            statistical_reports = self.statistical_tester.analyze(
                total_summaries,
                reference_model="SFF_OD",
                metrics=stat_metrics,
                tests=stat_tests,
            )

            setup_metadata = _build_setup_metadata(bundle, run_id=run_id)
            artifact_paths = dict(
                self.result_store.save_rq1_results(
                    run_dir=run_dir,
                    setup_metadata=setup_metadata,
                    unit_results=unit_results,
                    kfold_summaries=kfold_summaries,
                    seed_summaries=seed_summaries,
                    total_summaries=total_summaries,
                    statistical_reports=statistical_reports,
                )
            )

            if render_figures and self.reporting is not None:
                figures_dir = Path(run_dir, "statistic", "figures").as_posix()
                figure_paths = self.reporting.render_rq1_figures(
                    figures_dir=figures_dir,
                    total_summaries=total_summaries,
                    statistical_reports=statistical_reports,
                )
                artifact_paths.update(figure_paths)

            succeeded = sum(1 for u in unit_results if u.status == "OK")
            failed = sum(1 for u in unit_results if u.status != "OK")

            if tracker is not None:
                tracker.log(
                    "SUCCESS",
                    "PERSIST",
                    f"Persisted RQ1 outputs to {run_dir}",
                    {"succeeded": succeeded, "failed": failed, "artifacts": len(artifact_paths)},
                )
                tracker.finish(status="COMPLETED")

            return RQ1RunSummary(
                run_id=run_id,
                rq_id=bundle.scenario.rq_id,
                preset_name=bundle.preset_name,
                output_dir=run_dir,
                total_units=len(unit_results),
                succeeded_units=succeeded,
                failed_units=failed,
                dataset_summaries=total_summaries,
                statistical_reports=statistical_reports,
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

    def _run_single_dataset(
        self,
        *,
        bundle: ExperimentBundle,
        run_id: str,
        dataset_name: str,
        dataset_index: int,
        tracker: ProgressTracker | None,
        fail_fast: bool,
    ) -> list[RQ1UnitResult]:
        if self.hardware_tracker is not None:
            self.hardware_tracker.check_safety_tripwires()

        protocol = bundle.protocol
        try:
            loaded = self.data_repository.load_dataset(
                bundle.data_pool.subdir,
                dataset_name,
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
            return self._record_dataset_level_failure(
                bundle=bundle,
                run_id=run_id,
                dataset_name=dataset_name,
                dataset_index=dataset_index,
                error_message=f"Dataset load/split failed on {dataset_name}: {exc}",
                tracker=tracker,
            )

        # Adaptive processor allocation policy based on dataset scale
        raw_data_mb = float(getattr(loaded.X, "nbytes", 0)) / (1024.0 * 1024.0)
        is_critical = loaded.n_samples >= 150_000 or loaded.n_features >= 100 or raw_data_mb >= 500.0
        effective_processors = 2 if is_critical else min(bundle.hardware.num_workers, 3)
        policy_label = "CRITICAL_MAX_2" if is_critical else "STANDARD_MAX_3"
        data_loading_mb = raw_data_mb

        if self.hardware_tracker is not None:
            telemetry = self.hardware_tracker.capture_telemetry(
                allocated_processors=effective_processors,
                policy_label=policy_label,
                data_loading_rss_mb=data_loading_mb,
                model_runtime_rss_mb=0.0,
            )
            if tracker is not None:
                tracker.update_hardware_telemetry(telemetry)

        dataset_name_loaded = loaded.name
        if tracker is not None:
            tracker.begin_dataset(
                dataset_name=dataset_name_loaded,
                dataset_index=dataset_index,
                n_samples=loaded.n_samples,
                n_features=loaded.n_features,
                outlier_count=loaded.outlier_count,
                sweep_label="clean",
            )

        prepared_folds: list[_PreparedFold] = []
        total_dropped = 0
        for fold in folds:
            X_train_norm = filter_normal_inliers(fold.X_train, fold.y_train)
            X_train_clean, X_test_clean, n_dropped = self.preprocessor.fit_transform_fold(
                X_train_norm,
                fold.X_test,
                scaler_name=protocol.preprocessing.scaler,
                seed=protocol.base_seed,
                drop_constant=True,
            )
            total_dropped = max(total_dropped, n_dropped)
            prepared_folds.append(
                _PreparedFold(
                    fold=fold,
                    X_train_normal=X_train_clean,
                    X_test=X_test_clean,
                    dropped_const_cols=n_dropped,
                )
            )

        # Free raw loaded dataset and unscaled folds; keep only 5 unique prepared folds in Host RAM.
        del loaded, folds
        gc.collect()

        if tracker is not None:
            tracker.log(
                "INFO",
                "PREP",
                (
                    f"Applied VarianceThreshold + {protocol.preprocessing.scaler} "
                    f"(fit strictly on train y==0 inliers) | Cores={effective_processors} ({policy_label})"
                ),
                {
                    "dataset": dataset_name_loaded,
                    "folds": len(prepared_folds),
                    "max_dropped_const": total_dropped,
                    "allocated_processors": effective_processors,
                    "policy": policy_label,
                },
            )

        results: list[RQ1UnitResult] = []
        for m_idx, (model_name, spec) in enumerate(bundle.models.items(), start=1):
            seeds = resolve_seeds_for_model(spec, protocol)
            for prep in prepared_folds:
                for s_idx, seed in enumerate(seeds, start=1):
                    unit = self._run_single_unit(
                        bundle=bundle,
                        run_id=run_id,
                        dataset_name=dataset_name_loaded,
                        model_index=m_idx,
                        spec=spec,
                        prepared=prep,
                        fold_total=len(prepared_folds),
                        seed=seed,
                        seed_index=s_idx,
                        seed_total=len(seeds),
                        tracker=tracker,
                        fail_fast=fail_fast,
                        effective_processors=effective_processors,
                        policy_label=policy_label,
                        data_loading_mb=data_loading_mb,
                    )
                    results.append(unit)
                # Garbage collect after fold execution and clear CUDA VRAM cache
                gc.collect()
                if bundle.hardware.clear_cuda_cache_per_fold and "cuda" in bundle.hardware.device:
                    try:
                        import torch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass
        del prepared_folds
        gc.collect()
        return results

    def _run_single_unit(
        self,
        *,
        bundle: ExperimentBundle,
        run_id: str,
        dataset_name: str,
        model_index: int,
        spec: ModelSpec,
        prepared: _PreparedFold,
        fold_total: int,
        seed: int,
        seed_index: int,
        seed_total: int,
        tracker: ProgressTracker | None,
        fail_fast: bool,
        effective_processors: int = 2,
        policy_label: str = "CRITICAL_MAX_2",
        data_loading_mb: float = 0.0,
    ) -> RQ1UnitResult:
        if tracker is not None:
            tracker.begin_step(
                model_name=spec.name,
                model_index=model_index,
                model_family=spec.family,
                fold_index=prepared.fold.fold_index,
                fold_total=fold_total,
                seed=seed,
                seed_index=seed_index,
                seed_total=seed_total,
                phase="FITTING",
            )

        detector = None
        try:
            if self.governor is not None:
                self.governor.gate_before_step(f"{dataset_name}:{spec.name}")
            elif self.hardware_tracker is not None:
                self.hardware_tracker.check_safety_tripwires()

            n_features = int(
                prepared.X_train_normal.shape[1]
                if hasattr(prepared.X_train_normal, "shape")
                else len(prepared.X_train_normal[0])
            )
            detector = self.model_factory.create_detector(
                spec,
                hardware=bundle.hardware,
                seed=seed,
                params_override={
                    "in_features": n_features,
                    "n_features": n_features,
                    "n_jobs": effective_processors,
                },
            )
            _, time_train, train_peak_mb, train_delta_mb = self.resource_tracker.measure_call(
                lambda: detector.fit(prepared.X_train_normal)
            )

            if tracker is not None:
                tracker.update_phase("SCORING")

            train_score_fn = getattr(detector, "training_scores", detector.decision_function)
            train_scores = train_score_fn(prepared.X_train_normal)
            threshold = compute_quantile_threshold(train_scores, bundle.protocol.calibration_nu)

            test_scores, time_test, test_peak_mb, test_delta_mb = self.resource_tracker.measure_call(
                lambda: detector.decision_function(prepared.X_test)
            )
            metrics = self.metric_evaluator.evaluate(
                prepared.fold.y_test,
                test_scores,
                threshold=threshold,
            )
            peak_memory_mb = max(train_peak_mb, test_peak_mb)
            memory_delta_mb = max(train_delta_mb, test_delta_mb, 0.0)
            resources = UnitResourceMetrics(
                time_train=time_train,
                time_test=time_test,
                time_total=time_train + time_test,
                peak_memory_mb=peak_memory_mb,
                memory_delta_mb=memory_delta_mb,
            )

            if self.hardware_tracker is not None:
                telemetry = self.hardware_tracker.capture_telemetry(
                    allocated_processors=effective_processors,
                    policy_label=policy_label,
                    data_loading_rss_mb=data_loading_mb,
                    model_runtime_rss_mb=peak_memory_mb,
                )
                if tracker is not None:
                    tracker.update_hardware_telemetry(telemetry)

            if tracker is not None:
                tracker.record_unit_success(
                    aucpr=metrics.aucpr,
                    aucroc=metrics.aucroc,
                    accuracy=metrics.accuracy,
                    mcc=metrics.mcc,
                    f1=metrics.f1,
                    precision=metrics.precision,
                    recall=metrics.recall,
                    time_train=resources.time_train,
                    time_test=resources.time_test,
                    peak_memory_mb=resources.peak_memory_mb,
                    memory_delta_mb=resources.memory_delta_mb,
                )

            return RQ1UnitResult(
                run_id=run_id,
                dataset_name=dataset_name,
                model_name=spec.name,
                model_family=spec.family,
                deterministic=spec.deterministic,
                fold_index=prepared.fold.fold_index,
                seed=seed,
                threshold=threshold,
                metrics=metrics,
                resources=resources,
                status="OK",
            )
        except Exception as exc:
            if fail_fast:
                raise
            err_msg = f"{spec.name} failed on {dataset_name} fold={prepared.fold.fold_index} seed={seed}: {exc}"
            if tracker is not None:
                tracker.record_unit_failure(error_message=err_msg)
            return RQ1UnitResult(
                run_id=run_id,
                dataset_name=dataset_name,
                model_name=spec.name,
                model_family=spec.family,
                deterministic=spec.deterministic,
                fold_index=prepared.fold.fold_index,
                seed=seed,
                status="FAILED",
                error_message=str(exc),
            )
        finally:
            if detector is not None and hasattr(detector, "release_resources"):
                try:
                    detector.release_resources()
                except Exception:
                    pass

    def _record_dataset_level_failure(
        self,
        *,
        bundle: ExperimentBundle,
        run_id: str,
        dataset_name: str,
        dataset_index: int,
        error_message: str,
        tracker: ProgressTracker | None,
    ) -> list[RQ1UnitResult]:
        if tracker is not None:
            tracker.begin_dataset(
                dataset_name=dataset_name,
                dataset_index=dataset_index,
                n_samples=0,
                n_features=0,
                outlier_count=0,
                sweep_label="clean",
            )
        failures: list[RQ1UnitResult] = []
        for m_idx, (model_name, spec) in enumerate(bundle.models.items(), start=1):
            seeds = resolve_seeds_for_model(spec, bundle.protocol)
            for fold_index in range(1, bundle.protocol.n_splits + 1):
                for s_idx, seed in enumerate(seeds, start=1):
                    if tracker is not None:
                        tracker.begin_step(
                            model_name=model_name,
                            model_index=m_idx,
                            model_family=spec.family,
                            fold_index=fold_index,
                            fold_total=bundle.protocol.n_splits,
                            seed=seed,
                            seed_index=s_idx,
                            seed_total=len(seeds),
                            phase="FAILED",
                        )
                        tracker.record_unit_failure(error_message=error_message)
                    failures.append(
                        RQ1UnitResult(
                            run_id=run_id,
                            dataset_name=dataset_name,
                            model_name=model_name,
                            model_family=spec.family,
                            deterministic=spec.deterministic,
                            fold_index=fold_index,
                            seed=seed,
                            status="FAILED",
                            error_message=error_message,
                        )
                    )
        return failures


def _build_setup_metadata(bundle: ExperimentBundle, *, run_id: str) -> dict[str, Any]:
    hw_details, hw_declaration = collect_hardware_declaration(bundle.hardware)
    return {
        "run_id": run_id,
        "rq_id": bundle.scenario.rq_id,
        "scenario_name": bundle.scenario.scenario_name,
        "preset_name": bundle.preset_name,
        "data_pool_name": bundle.data_pool.pool_name,
        "datasets": list(bundle.data_pool.active_datasets()),
        "max_samples": bundle.data_pool.max_samples,
        "n_splits": bundle.protocol.n_splits,
        "base_seed": bundle.protocol.base_seed,
        "stochastic_seeds": list(bundle.protocol.stochastic_seeds),
        "calibration_nu": bundle.protocol.calibration_nu,
        "scaler": bundle.protocol.preprocessing.scaler,
        "hardware_profile": bundle.hardware.name,
        "hardware_details": hw_details,
        "hardware_declaration": hw_declaration,
        "models": list(bundle.models.keys()),
    }

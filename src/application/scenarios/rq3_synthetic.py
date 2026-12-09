"""Application use case orchestrating clean RQ3 synthetic archetype benchmark execution."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.application.services.fold_preparation import (
    aggregate_kfold_summaries,
    aggregate_rq3_archetype_summaries,
    aggregate_total_summaries,
    convert_rq3_to_rq1_units,
    filter_normal_inliers,
    normalize_stat_metric_names,
    resolve_seeds_for_model,
)
from src.application.services.progress_tracker import ProgressTracker
from src.domain.entities.experiment_config import ExperimentBundle, ModelSpec
from src.domain.entities.experiment_results import (
    DataFold,
    RQ3ArchetypeSummary,
    RQ3RunSummary,
    RQ3UnitResult,
    StatisticalTestReport,
    UnitResourceMetrics,
)
from src.domain.entities.model_runtime import BatchedUnitResult, BatchedUnitSpec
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

_DEFAULT_ARCHETYPE_SUBDIRS: dict[str, str] = {
    "global": "Synthetic_datasets/global_outliers_datasets",
    "cluster": "Synthetic_datasets/cluster_outliers_datasets",
    "local": "Synthetic_datasets/local_outliers_datasets",
    "dependency": "Synthetic_datasets/dependency_outliers_datasets",
}


@dataclass(frozen=True)
class _PreparedRQ3Fold:
    fold: DataFold
    X_train_normal: Any
    X_test: Any
    y_test: Any
    dropped_const_cols: int


class RQ3SyntheticUseCase:
    """Executes leak-free RQ3 benchmark across Global, Cluster, Local, and Dependency archetypes."""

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
        batched_runner: Any | None = None,
        checkpoint_store: Any | None = None,
        resume: bool = False,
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
        self.batched_runner = batched_runner
        self.checkpoint_store = checkpoint_store
        self.resume = resume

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

    @staticmethod
    def _resolve_archetypes(
        bundle: ExperimentBundle, selected_archetypes: list[str] | tuple[str, ...] | None
    ) -> list[str]:
        configured = list(
            bundle.scenario.options.get(
                "archetypes", ["global", "cluster", "local", "dependency"]
            )
        )
        if selected_archetypes:
            invalid = [a for a in selected_archetypes if a not in configured]
            if invalid:
                raise ValueError(
                    f"Unknown archetypes {invalid!r}; configured: {configured!r}"
                )
            return list(selected_archetypes)
        return configured

    def execute(
        self,
        bundle: ExperimentBundle,
        *,
        run_id: str,
        tracker: ProgressTracker | None = None,
        render_figures: bool = True,
        fail_fast: bool = False,
        selected_archetypes: list[str] | tuple[str, ...] | None = None,
    ) -> RQ3RunSummary:
        """Run the full RQ3 synthetic archetype workflow, persist tables/figures, and return summary."""
        archetypes = self._resolve_archetypes(bundle, selected_archetypes)
        if not archetypes:
            raise ValueError("No active archetypes found to execute for RQ3.")

        subdir_map: dict[str, str] = {
            **_DEFAULT_ARCHETYPE_SUBDIRS,
            **dict(bundle.scenario.options.get("archetype_subdirs", {})),
        }

        if tracker is not None:
            tracker.start()

        all_unit_results: list[RQ3UnitResult] = []
        reports_by_archetype: dict[str, tuple[StatisticalTestReport, ...]] = {}
        all_statistical_reports: list[StatisticalTestReport] = []
        all_artifact_paths: dict[str, str] = {}

        run_root = Path(
            bundle.paths.outputs_experiments_dir,
            bundle.scenario.rq_id,
            run_id,
        ).as_posix()

        try:
            for archetype in archetypes:
                subdir = subdir_map.get(
                    archetype, f"Synthetic_datasets/{archetype}_outliers_datasets"
                )
                arch_dir = Path(run_root, archetype).as_posix()

                arch_units = self._run_archetype(
                    bundle=bundle,
                    run_id=run_id,
                    archetype=archetype,
                    subdir=subdir,
                    tracker=tracker,
                    fail_fast=fail_fast,
                )
                all_unit_results.extend(arch_units)

                if tracker is not None:
                    tracker.update_phase("AGGREGATING")
                    tracker.log(
                        "STAGE",
                        "STAT",
                        f"Aggregating summaries and statistical tests for archetype {archetype}",
                        {"archetype": archetype, "units": len(arch_units)},
                    )

                rq1_equiv = convert_rq3_to_rq1_units(arch_units)
                kfold_summaries = aggregate_kfold_summaries(rq1_equiv)
                total_summaries = aggregate_total_summaries(rq1_equiv)

                stat_metrics = normalize_stat_metric_names(bundle.scenario.metrics)
                stat_tests = bundle.scenario.statistical_tests or (
                    "friedman",
                    "nemenyi",
                    "wilcoxon",
                )
                stat_reports = tuple(
                    self.statistical_tester.analyze(
                        total_summaries,
                        reference_model="SFF_OD",
                        metrics=stat_metrics,
                        alpha=0.05,
                        tests=stat_tests,
                    )
                )
                reports_by_archetype[archetype] = stat_reports
                all_statistical_reports.extend(stat_reports)

                hw_details, hw_declaration = collect_hardware_declaration(bundle.hardware)
                setup_metadata = {
                    "rq_id": bundle.scenario.rq_id,
                    "scenario": bundle.scenario.scenario_name,
                    "archetype": archetype,
                    "subdir": subdir,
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
                saved_arch = self.result_store.save_rq3_results(
                    run_dir=arch_dir,
                    archetype=archetype,
                    setup_metadata=setup_metadata,
                    unit_results=arch_units,
                    kfold_summaries=kfold_summaries,
                    total_summaries=total_summaries,
                    statistical_reports=stat_reports,
                )
                all_artifact_paths.update(saved_arch)

            archetype_summaries = aggregate_rq3_archetype_summaries(all_unit_results)
            hw_details, hw_declaration = collect_hardware_declaration(bundle.hardware)
            cross_meta = {
                "rq_id": bundle.scenario.rq_id,
                "scenario": bundle.scenario.scenario_name,
                "archetypes": archetypes,
                "preset": bundle.preset_name,
                "models": list(bundle.models.keys()),
                "datasets": list(bundle.data_pool.active_datasets()),
                "scaler": bundle.protocol.preprocessing.scaler,
                "nu": bundle.protocol.calibration_nu,
                "n_splits": bundle.protocol.n_splits,
                "seeds": list(bundle.protocol.stochastic_seeds),
                "hardware_profile": bundle.hardware.name,
                "hardware_details": hw_details,
                "hardware_declaration": hw_declaration,
            }
            saved_cross = self.result_store.save_rq3_cross_archetype_summary(
                run_dir=run_root,
                setup_metadata=cross_meta,
                archetype_summaries=archetype_summaries,
            )
            all_artifact_paths.update(saved_cross)

            if render_figures and self.reporting is not None:
                figs_dir = Path(run_root, "summary", "figures").as_posix()
                rendered_figs = self.reporting.render_rq3_figures(
                    figures_dir=figs_dir,
                    archetype_summaries=archetype_summaries,
                    statistical_reports_by_archetype=reports_by_archetype,
                )
                all_artifact_paths.update(rendered_figs)

            if tracker is not None:
                tracker.finish(status="COMPLETED")

        except Exception as exc:
            if tracker is not None:
                tracker.finish(status="FAILED", error_summary=str(exc))
            raise
        finally:
            self._clear_cuda_cache_if_needed(bundle)

        succeeded = sum(1 for u in all_unit_results if u.status == "OK")
        failed = sum(1 for u in all_unit_results if u.status != "OK")

        return RQ3RunSummary(
            run_id=run_id,
            rq_id=bundle.scenario.rq_id,
            preset_name=bundle.preset_name,
            output_dir=run_root,
            archetypes=tuple(archetypes),
            total_units=len(all_unit_results),
            succeeded_units=succeeded,
            failed_units=failed,
            archetype_summaries=archetype_summaries,
            statistical_reports=tuple(all_statistical_reports),
            artifact_paths=all_artifact_paths,
        )

    def _run_archetype(
        self,
        *,
        bundle: ExperimentBundle,
        run_id: str,
        archetype: str,
        subdir: str,
        tracker: ProgressTracker | None,
        fail_fast: bool,
    ) -> list[RQ3UnitResult]:
        datasets = bundle.data_pool.active_datasets()
        protocol = bundle.protocol
        units: list[RQ3UnitResult] = []
        sweep_label = f"archetype={archetype}"

        completed_map: dict[tuple[str, str, int, int], RQ3UnitResult] = {}
        if self.resume and self.checkpoint_store is not None:
            completed_map = self.checkpoint_store.load_completed_units(archetype)

        if tracker is not None:
            tracker.log(
                "STAGE",
                "ARCHETYPE",
                f"Starting RQ3 archetype={archetype} ({subdir})",
                {"archetype": archetype, "datasets": len(datasets), "resumed": len(completed_map)},
            )

        for ds_idx, ds_name in enumerate(datasets, start=1):
            expected_keys: list[tuple[str, str, int, int]] = []
            for model_name, model_spec in bundle.models.items():
                seeds = resolve_seeds_for_model(model_spec, protocol)
                for fold_idx in range(1, protocol.n_splits + 1):
                    for seed in seeds:
                        expected_keys.append((ds_name, model_name, fold_idx, seed))

            if completed_map and all(k in completed_map for k in expected_keys):
                if tracker is not None:
                    tracker.begin_dataset(
                        dataset_name=ds_name,
                        dataset_index=ds_idx,
                        n_samples=0,
                        n_features=0,
                        outlier_count=0,
                        sweep_label=sweep_label,
                    )
                for k in expected_keys:
                    unit = completed_map[k]
                    units.append(unit)
                    if tracker is not None:
                        m_idx = list(bundle.models.keys()).index(unit.model_name) + 1
                        m_spec = bundle.models[unit.model_name]
                        seeds = resolve_seeds_for_model(m_spec, protocol)
                        s_idx = (seeds.index(unit.seed) + 1) if unit.seed in seeds else 1
                        tracker.begin_step(
                            model_name=unit.model_name,
                            model_index=m_idx,
                            model_family=unit.model_family,
                            fold_index=unit.fold_index,
                            fold_total=protocol.n_splits,
                            seed=unit.seed,
                            seed_index=s_idx,
                            seed_total=len(seeds),
                            sweep_label=sweep_label,
                            phase="RESUMED",
                        )
                        self._record_tracker_unit(tracker, unit)
                if tracker is not None:
                    tracker.log(
                        "INFO",
                        "RESUME",
                        f"Fast-skipped completed dataset {ds_name} (archetype={archetype})",
                        {"dataset": ds_name, "units": len(expected_keys)},
                    )
                continue

            if tracker is not None:
                tracker.log(
                    "INFO",
                    "DATA",
                    f"Loading {ds_name} from {subdir}",
                    {"dataset": ds_name, "archetype": archetype},
                )

            loaded = self.data_repository.load_dataset(
                subdir,
                ds_name,
                max_samples=bundle.data_pool.max_samples,
                seed=protocol.base_seed,
            )
            if self.hardware_tracker is not None and hasattr(self.hardware_tracker, "record_data_loading_rss"):
                self.hardware_tracker.record_data_loading_rss()

            if tracker is not None:
                tracker.begin_dataset(
                    dataset_name=loaded.name,
                    dataset_index=ds_idx,
                    n_samples=loaded.n_samples,
                    n_features=loaded.n_features,
                    outlier_count=loaded.outlier_count,
                    sweep_label=sweep_label,
                )

            folds = self.cv_splitter.split_stratified(
                loaded.X,
                loaded.y,
                n_splits=protocol.n_splits,
                shuffle=protocol.stratified,
                seed=protocol.base_seed,
            )
            prepared_folds = self._prepare_folds(
                folds=folds,
                scaler_name=protocol.preprocessing.scaler,
                base_seed=protocol.base_seed,
            )
            del loaded, folds
            gc.collect()

            ds_units = self._run_models_on_folds(
                bundle=bundle,
                run_id=run_id,
                dataset_name=ds_name,
                archetype=archetype,
                sweep_label=sweep_label,
                prepared_folds=prepared_folds,
                tracker=tracker,
                fail_fast=fail_fast,
                completed_map=completed_map,
            )
            units.extend(ds_units)
            del prepared_folds
            gc.collect()

        return units

    def _prepare_folds(
        self,
        *,
        folds: list[DataFold],
        scaler_name: str,
        base_seed: int,
    ) -> list[_PreparedRQ3Fold]:
        prepared: list[_PreparedRQ3Fold] = []
        for fold in folds:
            X_tr_norm = filter_normal_inliers(fold.X_train, fold.y_train)
            X_tr_clean, X_te_clean, n_dropped = self.preprocessor.fit_transform_fold(
                X_tr_norm,
                fold.X_test,
                scaler_name=scaler_name,
                seed=base_seed,
                drop_constant=True,
            )
            prepared.append(
                _PreparedRQ3Fold(
                    fold=fold,
                    X_train_normal=X_tr_clean,
                    X_test=X_te_clean,
                    y_test=fold.y_test,
                    dropped_const_cols=n_dropped,
                )
            )
        return prepared

    def _run_models_on_folds(
        self,
        *,
        bundle: ExperimentBundle,
        run_id: str,
        dataset_name: str,
        archetype: str,
        sweep_label: str,
        prepared_folds: list[_PreparedRQ3Fold],
        tracker: ProgressTracker | None,
        fail_fast: bool,
        completed_map: dict[tuple[str, str, int, int], RQ3UnitResult] | None = None,
    ) -> list[RQ3UnitResult]:
        protocol = bundle.protocol
        units: list[RQ3UnitResult] = []
        comp_map = completed_map or {}

        for model_idx, (model_name, model_spec) in enumerate(bundle.models.items(), start=1):
            seeds = resolve_seeds_for_model(model_spec, protocol)
            can_batch = (
                self.batched_runner is not None
                and "cuda" in bundle.hardware.device
                and model_name in ("DRLAD", "DeepSVDD", "AutoEncoder", "NeuTraL_AD")
            )

            if can_batch:
                pending: list[tuple[_PreparedRQ3Fold, int]] = []
                for pf in prepared_folds:
                    for seed_idx, seed in enumerate(seeds, start=1):
                        key = (dataset_name, model_name, pf.fold.fold_index, seed)
                        if key in comp_map:
                            u = comp_map[key]
                            units.append(u)
                            if tracker is not None:
                                tracker.begin_step(
                                    model_name=model_name,
                                    model_index=model_idx,
                                    model_family=model_spec.family,
                                    fold_index=pf.fold.fold_index,
                                    fold_total=protocol.n_splits,
                                    seed=seed,
                                    seed_index=seed_idx,
                                    seed_total=len(seeds),
                                    sweep_label=sweep_label,
                                    phase="RESUMED",
                                )
                                self._record_tracker_unit(tracker, u)
                        else:
                            pending.append((pf, seed))

                if pending:
                    batch_units = self._execute_batched_deep(
                        bundle=bundle,
                        run_id=run_id,
                        dataset_name=dataset_name,
                        archetype=archetype,
                        sweep_label=sweep_label,
                        model_idx=model_idx,
                        model_spec=model_spec,
                        pending_items=pending,
                        seeds=seeds,
                        tracker=tracker,
                        fail_fast=fail_fast,
                    )
                    units.extend(batch_units)
                continue

            for pf in prepared_folds:
                fold_idx = pf.fold.fold_index
                for seed_idx, seed in enumerate(seeds, start=1):
                    key = (dataset_name, model_name, fold_idx, seed)
                    if key in comp_map:
                        u = comp_map[key]
                        units.append(u)
                        if tracker is not None:
                            tracker.begin_step(
                                model_name=model_name,
                                model_index=model_idx,
                                model_family=model_spec.family,
                                fold_index=fold_idx,
                                fold_total=protocol.n_splits,
                                seed=seed,
                                seed_index=seed_idx,
                                seed_total=len(seeds),
                                sweep_label=sweep_label,
                                phase="RESUMED",
                            )
                            self._record_tracker_unit(tracker, u)
                        continue

                    if tracker is not None:
                        tracker.begin_step(
                            model_name=model_name,
                            model_index=model_idx,
                            model_family=model_spec.family,
                            fold_index=fold_idx,
                            fold_total=protocol.n_splits,
                            seed=seed,
                            seed_index=seed_idx,
                            seed_total=len(seeds),
                            sweep_label=sweep_label,
                            phase="FITTING",
                        )

                    unit = self._execute_single_unit(
                        bundle=bundle,
                        run_id=run_id,
                        dataset_name=dataset_name,
                        archetype=archetype,
                        model_spec=model_spec,
                        prepared_fold=pf,
                        seed=seed,
                        tracker=tracker,
                    )
                    units.append(unit)
                    if self.checkpoint_store is not None:
                        self.checkpoint_store.record_unit(unit)
                    if tracker is not None:
                        self._record_tracker_unit(tracker, unit)
                    if unit.status == "FAILED" and fail_fast:
                        raise RuntimeError(unit.error_message or "RQ3 unit failed under fail_fast.")

        return units

    @staticmethod
    def _record_tracker_unit(tracker: ProgressTracker, unit: RQ3UnitResult) -> None:
        if unit.status == "OK" and unit.metrics is not None:
            r = unit.resources
            m = unit.metrics
            tracker.record_unit_success(
                aucpr=m.aucpr,
                aucroc=m.aucroc,
                accuracy=m.accuracy,
                mcc=m.mcc,
                f1=m.f1,
                precision=m.precision,
                recall=m.recall,
                time_train=r.time_train if r else None,
                time_test=r.time_test if r else None,
                time_total=r.time_total if r else None,
                peak_memory_mb=r.peak_memory_mb if r else None,
                memory_delta_mb=r.memory_delta_mb if r else None,
            )
        else:
            tracker.record_unit_failure(
                error_message=unit.error_message or "RQ3 unit failed",
            )

    @staticmethod
    def _resolve_device(spec: ModelSpec, bundle: ExperimentBundle) -> str:
        if spec.device_policy == "cpu" or (
            bundle.hardware.classical_models_force_cpu and spec.family != "deep"
        ):
            return "cpu"
        return bundle.hardware.device

    def _execute_single_unit(
        self,
        *,
        bundle: ExperimentBundle,
        run_id: str,
        dataset_name: str,
        archetype: str,
        model_spec: ModelSpec,
        prepared_fold: _PreparedRQ3Fold,
        seed: int,
        tracker: ProgressTracker | None,
    ) -> RQ3UnitResult:
        fold_idx = prepared_fold.fold.fold_index
        try:
            if self.governor is not None and hasattr(self.governor, "gate_before_step"):
                self.governor.gate_before_step(f"{dataset_name}:{model_spec.name}")

            detector = self.model_factory.create_detector(
                model_spec,
                hardware=bundle.hardware,
                seed=seed,
                params_override={"in_features": int(prepared_fold.X_train_normal.shape[1])},
            )

            _, fit_sec, fit_peak_mb, fit_delta_mb = self.resource_tracker.measure_call(
                lambda: detector.fit(prepared_fold.X_train_normal)
            )
            if tracker is not None:
                tracker.update_phase("SCORING")

            train_scores, _, _, _ = self.resource_tracker.measure_call(
                lambda: detector.decision_function(prepared_fold.X_train_normal)
            )
            threshold = compute_quantile_threshold(
                train_scores, calibration_nu=bundle.protocol.calibration_nu
            )

            test_scores, test_sec, test_peak_mb, test_delta_mb = self.resource_tracker.measure_call(
                lambda: detector.decision_function(prepared_fold.X_test)
            )
            if hasattr(detector, "release_resources"):
                try:
                    detector.release_resources()
                except Exception:
                    pass

            metrics = self.metric_evaluator.evaluate(
                prepared_fold.y_test,
                test_scores,
                threshold=threshold,
            )
            resources = UnitResourceMetrics(
                time_train=fit_sec,
                time_test=test_sec,
                time_total=fit_sec + test_sec,
                peak_memory_mb=max(fit_peak_mb, test_peak_mb),
                memory_delta_mb=fit_delta_mb + test_delta_mb,
            )
            return RQ3UnitResult(
                run_id=run_id,
                dataset_name=dataset_name,
                archetype=archetype,
                model_name=model_spec.name,
                model_family=model_spec.family,
                deterministic=model_spec.deterministic,
                fold_index=fold_idx,
                seed=seed,
                threshold=threshold,
                metrics=metrics,
                resources=resources,
                status="OK",
            )
        except Exception as exc:
            return RQ3UnitResult(
                run_id=run_id,
                dataset_name=dataset_name,
                archetype=archetype,
                model_name=model_spec.name,
                model_family=model_spec.family,
                deterministic=model_spec.deterministic,
                fold_index=fold_idx,
                seed=seed,
                status="FAILED",
                error_message=f"{type(exc).__name__}: {exc}",
            )

    def _execute_batched_deep(
        self,
        *,
        bundle: ExperimentBundle,
        run_id: str,
        dataset_name: str,
        archetype: str,
        sweep_label: str,
        model_idx: int,
        model_spec: ModelSpec,
        pending_items: list[tuple[_PreparedRQ3Fold, int]],
        seeds: tuple[int, ...],
        tracker: ProgressTracker | None,
        fail_fast: bool,
    ) -> list[RQ3UnitResult]:
        units: list[RQ3UnitResult] = []
        max_allowed = max(1, bundle.hardware.max_batched_models)
        batch_size = int(model_spec.params.get("batch_size", bundle.hardware.max_deep_batch_size))

        # Group by exact training sample count so all units in a slice share (n_samples, n_features).
        size_groups: dict[int, list[tuple[_PreparedRQ3Fold, int]]] = {}
        for pf, seed in pending_items:
            size_groups.setdefault(int(pf.X_train_normal.shape[0]), []).append((pf, seed))

        for n_samples, group_items in size_groups.items():
            n_features = int(group_items[0][0].X_train_normal.shape[1])
            if self.governor is not None and hasattr(self.governor, "compute_dynamic_m"):
                slice_size = self.governor.compute_dynamic_m(
                    n_samples=n_samples,
                    n_features=n_features,
                    base_m=min(max_allowed, len(group_items)),
                    model_name=model_spec.name,
                    batch_size=batch_size,
                )
            else:
                slice_size = max_allowed
            slice_size = max(1, min(slice_size, max_allowed, len(group_items)))

            for start in range(0, len(group_items), slice_size):
                chunk = group_items[start : start + slice_size]
                specs: list[BatchedUnitSpec] = [
                    BatchedUnitSpec(
                        unit_id=f"{dataset_name}_{archetype}_{model_spec.name}_f{pf.fold.fold_index}_s{seed}",
                        model_name=model_spec.name,
                        seed=seed,
                        X_train=pf.X_train_normal,
                        X_test=pf.X_test,
                        params=dict(model_spec.params),
                    )
                    for pf, seed in chunk
                ]

                if tracker is not None:
                    first_pf, first_seed = chunk[0]
                    tracker.begin_step(
                        model_name=model_spec.name,
                        model_index=model_idx,
                        model_family=model_spec.family,
                        fold_index=first_pf.fold.fold_index,
                        fold_total=bundle.protocol.n_splits,
                        seed=first_seed,
                        seed_index=1,
                        seed_total=len(seeds),
                        sweep_label=sweep_label,
                        phase=f"BATCH_M={len(specs)}",
                    )

                if self.governor is not None and hasattr(self.governor, "gate_before_step"):
                    self.governor.gate_before_step(f"{dataset_name}:{model_spec.name}")

                try:
                    batch_results, el_sec, peak_mb, delta_mb = self.resource_tracker.measure_call(
                        lambda: self.batched_runner.run_slice(specs)
                    )
                    unit_t = el_sec / max(1, len(specs))

                    for (pf, seed), br in zip(chunk, batch_results):
                        fold_idx = pf.fold.fold_index
                        threshold = compute_quantile_threshold(
                            br.train_scores, calibration_nu=bundle.protocol.calibration_nu
                        )
                        metrics = self.metric_evaluator.evaluate(
                            pf.y_test,
                            br.test_scores,
                            threshold=threshold,
                        )
                        resources = UnitResourceMetrics(
                            time_train=unit_t,
                            time_test=0.0,
                            time_total=unit_t,
                            peak_memory_mb=peak_mb,
                            memory_delta_mb=delta_mb,
                        )
                        unit = RQ3UnitResult(
                            run_id=run_id,
                            dataset_name=dataset_name,
                            archetype=archetype,
                            model_name=model_spec.name,
                            model_family=model_spec.family,
                            deterministic=model_spec.deterministic,
                            fold_index=fold_idx,
                            seed=seed,
                            threshold=threshold,
                            metrics=metrics,
                            resources=resources,
                            status="OK",
                        )
                        units.append(unit)
                        if self.checkpoint_store is not None:
                            self.checkpoint_store.record_unit(unit)
                        if tracker is not None:
                            s_idx = (seeds.index(seed) + 1) if seed in seeds else 1
                            tracker.begin_step(
                                model_name=model_spec.name,
                                model_index=model_idx,
                                model_family=model_spec.family,
                                fold_index=fold_idx,
                                fold_total=bundle.protocol.n_splits,
                                seed=seed,
                                seed_index=s_idx,
                                seed_total=len(seeds),
                                sweep_label=sweep_label,
                                phase=f"BATCH_M={len(specs)}",
                            )
                            self._record_tracker_unit(tracker, unit)

                except Exception:
                    # Fall back to single-unit execution for this slice if batched execution fails.
                    for pf, seed in chunk:
                        fold_idx = pf.fold.fold_index
                        if tracker is not None:
                            s_idx = (seeds.index(seed) + 1) if seed in seeds else 1
                            tracker.begin_step(
                                model_name=model_spec.name,
                                model_index=model_idx,
                                model_family=model_spec.family,
                                fold_index=fold_idx,
                                fold_total=bundle.protocol.n_splits,
                                seed=seed,
                                seed_index=s_idx,
                                seed_total=len(seeds),
                                sweep_label=sweep_label,
                                phase="FITTING_FALLBACK",
                            )
                        unit = self._execute_single_unit(
                            bundle=bundle,
                            run_id=run_id,
                            dataset_name=dataset_name,
                            archetype=archetype,
                            model_spec=model_spec,
                            prepared_fold=pf,
                            seed=seed,
                            tracker=tracker,
                        )
                        units.append(unit)
                        if self.checkpoint_store is not None:
                            self.checkpoint_store.record_unit(unit)
                        if tracker is not None:
                            self._record_tracker_unit(tracker, unit)
                        if unit.status == "FAILED" and fail_fast:
                            raise RuntimeError(unit.error_message or "RQ3 fallback unit failed.")

        return units

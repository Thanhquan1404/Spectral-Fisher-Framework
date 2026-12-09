"""Pure application helpers for fold filtering, seed scheduling, and multi-level summaries."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import statistics
from typing import Any

from src.domain.entities.experiment_config import ModelSpec, ProtocolConfig
from src.domain.entities.experiment_results import (
    DatasetModelSummary,
    ModelKFoldSummary,
    ModelSeedSummary,
    RQ1UnitResult,
    RQ2DegradationSummary,
    RQ2NoiseLevelSummary,
    RQ2UnitResult,
    RQ3ArchetypeSummary,
    RQ3UnitResult,
)

_METRIC_NAME_ALIASES: dict[str, str] = {
    "roc_auc": "aucroc",
    "aucroc": "aucroc",
    "pr_auc": "aucpr",
    "aucpr": "aucpr",
    "accuracy": "accuracy",
    "mcc": "mcc",
    "f1": "f1",
    "precision": "precision",
    "recall": "recall",
}


def filter_normal_inliers(X_train: Any, y_train: Any) -> Any:
    """Filter nominal inlier samples (y == 0) from training fold without leaking anomalies."""
    normal_indices = [idx for idx, label in enumerate(y_train) if int(label) == 0]
    if not normal_indices:
        raise ValueError("Training fold contains zero normal (y == 0) samples.")
    if isinstance(X_train, (list, tuple)):
        return [X_train[idx] for idx in normal_indices]
    return X_train[normal_indices]


def resolve_seeds_for_model(spec: ModelSpec, protocol: ProtocolConfig) -> tuple[int, ...]:
    """Return single base seed for deterministic models or multi-seed list for stochastic models."""
    if spec.deterministic:
        return (int(protocol.base_seed),)
    return tuple(int(s) for s in protocol.stochastic_seeds)


def compute_model_unit_totals(
    models: Mapping[str, ModelSpec],
    n_datasets: int,
    protocol: ProtocolConfig,
) -> dict[str, int]:
    """Compute exact total execution units per model across datasets, folds, and seeds."""
    totals: dict[str, int] = {}
    for model_name, spec in models.items():
        seeds_count = len(resolve_seeds_for_model(spec, protocol))
        totals[model_name] = n_datasets * protocol.n_splits * seeds_count
    return totals


def normalize_stat_metric_names(metrics: Sequence[str]) -> tuple[str, ...]:
    """Map scenario metric identifiers (e.g. roc_auc, pr_auc) to EvaluationMetrics field names."""
    resolved: list[str] = []
    for raw_name in metrics:
        canonical = _METRIC_NAME_ALIASES.get(raw_name.lower(), raw_name.lower())
        if canonical not in resolved:
            resolved.append(canonical)
    return tuple(resolved) if resolved else ("aucpr", "aucroc", "f1")


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    mean_val = float(statistics.mean(values))
    std_val = float(statistics.stdev(values)) if len(values) >= 2 else 0.0
    return mean_val, std_val


def _optional_mean_std(values: Sequence[float | None]) -> tuple[float | None, float | None]:
    present = [float(v) for v in values if v is not None]
    if not present:
        return None, None
    return _mean_std(present)


def _mean(values: Sequence[float]) -> float:
    return float(statistics.mean(values))


def _successful_units(unit_results: Sequence[RQ1UnitResult]) -> list[RQ1UnitResult]:
    return [
        unit
        for unit in unit_results
        if unit.status == "OK" and unit.metrics is not None and unit.resources is not None
    ]


def aggregate_kfold_summaries(unit_results: Sequence[RQ1UnitResult]) -> tuple[ModelKFoldSummary, ...]:
    """Aggregate successful unit results by (dataset_name, model_name, fold_index) across seeds."""
    grouped: dict[tuple[str, str, int], list[RQ1UnitResult]] = defaultdict(list)
    for unit in _successful_units(unit_results):
        grouped[(unit.dataset_name, unit.model_name, unit.fold_index)].append(unit)

    summaries: list[ModelKFoldSummary] = []
    for (dataset_name, model_name, fold_index) in sorted(grouped):
        items = grouped[(dataset_name, model_name, fold_index)]
        aucroc_m, aucroc_s = _optional_mean_std([u.metrics.aucroc for u in items if u.metrics])
        aucpr_m, aucpr_s = _optional_mean_std([u.metrics.aucpr for u in items if u.metrics])
        acc_m, acc_s = _mean_std([u.metrics.accuracy for u in items if u.metrics])
        mcc_m, mcc_s = _mean_std([u.metrics.mcc for u in items if u.metrics])
        f1_m, f1_s = _mean_std([u.metrics.f1 for u in items if u.metrics])
        prec_m, prec_s = _mean_std([u.metrics.precision for u in items if u.metrics])
        rec_m, rec_s = _mean_std([u.metrics.recall for u in items if u.metrics])

        summaries.append(
            ModelKFoldSummary(
                dataset_name=dataset_name,
                model_name=model_name,
                fold_index=fold_index,
                n_seeds=len(items),
                aucroc_mean=aucroc_m,
                aucroc_std=aucroc_s,
                aucpr_mean=aucpr_m,
                aucpr_std=aucpr_s,
                accuracy_mean=acc_m,
                accuracy_std=acc_s,
                mcc_mean=mcc_m,
                mcc_std=mcc_s,
                f1_mean=f1_m,
                f1_std=f1_s,
                precision_mean=prec_m,
                precision_std=prec_s,
                recall_mean=rec_m,
                recall_std=rec_s,
                time_train_mean=_mean([u.resources.time_train for u in items if u.resources]),
                time_test_mean=_mean([u.resources.time_test for u in items if u.resources]),
                time_total_mean=_mean([u.resources.time_total for u in items if u.resources]),
                peak_memory_mb_mean=_mean([u.resources.peak_memory_mb for u in items if u.resources]),
                memory_delta_mb_mean=_mean([u.resources.memory_delta_mb for u in items if u.resources]),
            )
        )
    return tuple(summaries)


def _build_seed_summary(
    *,
    scope: str,
    dataset_name: str,
    model_name: str,
    seed: int,
    items: Sequence[RQ1UnitResult],
) -> ModelSeedSummary:
    aucroc_m, aucroc_s = _optional_mean_std([u.metrics.aucroc for u in items if u.metrics])
    aucpr_m, aucpr_s = _optional_mean_std([u.metrics.aucpr for u in items if u.metrics])
    return ModelSeedSummary(
        scope=scope,
        dataset_name=dataset_name,
        model_name=model_name,
        seed=seed,
        n_units=len(items),
        aucroc_mean=aucroc_m,
        aucroc_std=aucroc_s,
        aucpr_mean=aucpr_m,
        aucpr_std=aucpr_s,
        accuracy_mean=_mean([u.metrics.accuracy for u in items if u.metrics]),
        mcc_mean=_mean([u.metrics.mcc for u in items if u.metrics]),
        f1_mean=_mean([u.metrics.f1 for u in items if u.metrics]),
        precision_mean=_mean([u.metrics.precision for u in items if u.metrics]),
        recall_mean=_mean([u.metrics.recall for u in items if u.metrics]),
        time_total_mean=_mean([u.resources.time_total for u in items if u.resources]),
        peak_memory_mb_mean=_mean([u.resources.peak_memory_mb for u in items if u.resources]),
    )


def aggregate_seed_summaries(unit_results: Sequence[RQ1UnitResult]) -> tuple[ModelSeedSummary, ...]:
    """Aggregate successful units per seed within each dataset and globally across datasets."""
    successful = _successful_units(unit_results)
    per_ds_groups: dict[tuple[str, str, int], list[RQ1UnitResult]] = defaultdict(list)
    overall_groups: dict[tuple[str, int], list[RQ1UnitResult]] = defaultdict(list)

    for unit in successful:
        per_ds_groups[(unit.dataset_name, unit.model_name, unit.seed)].append(unit)
        overall_groups[(unit.model_name, unit.seed)].append(unit)

    summaries: list[ModelSeedSummary] = []
    for (dataset_name, model_name, seed) in sorted(per_ds_groups):
        summaries.append(
            _build_seed_summary(
                scope="per_dataset",
                dataset_name=dataset_name,
                model_name=model_name,
                seed=seed,
                items=per_ds_groups[(dataset_name, model_name, seed)],
            )
        )
    for (model_name, seed) in sorted(overall_groups):
        summaries.append(
            _build_seed_summary(
                scope="overall",
                dataset_name="ALL",
                model_name=model_name,
                seed=seed,
                items=overall_groups[(model_name, seed)],
            )
        )
    return tuple(summaries)


def aggregate_total_summaries(unit_results: Sequence[RQ1UnitResult]) -> tuple[DatasetModelSummary, ...]:
    """Aggregate successful units across all folds and seeds into (dataset, model) summaries."""
    grouped: dict[tuple[str, str], list[RQ1UnitResult]] = defaultdict(list)
    for unit in _successful_units(unit_results):
        grouped[(unit.dataset_name, unit.model_name)].append(unit)

    summaries: list[DatasetModelSummary] = []
    for (dataset_name, model_name) in sorted(grouped):
        items = grouped[(dataset_name, model_name)]
        aucroc_m, aucroc_s = _optional_mean_std([u.metrics.aucroc for u in items if u.metrics])
        aucpr_m, aucpr_s = _optional_mean_std([u.metrics.aucpr for u in items if u.metrics])
        acc_m, acc_s = _mean_std([u.metrics.accuracy for u in items if u.metrics])
        mcc_m, mcc_s = _mean_std([u.metrics.mcc for u in items if u.metrics])
        f1_m, f1_s = _mean_std([u.metrics.f1 for u in items if u.metrics])
        prec_m, prec_s = _mean_std([u.metrics.precision for u in items if u.metrics])
        rec_m, rec_s = _mean_std([u.metrics.recall for u in items if u.metrics])

        summaries.append(
            DatasetModelSummary(
                dataset_name=dataset_name,
                model_name=model_name,
                n_folds=len({u.fold_index for u in items}),
                n_seeds=len({u.seed for u in items}),
                aucroc_mean=aucroc_m,
                aucroc_std=aucroc_s,
                aucpr_mean=aucpr_m,
                aucpr_std=aucpr_s,
                accuracy_mean=acc_m,
                accuracy_std=acc_s,
                mcc_mean=mcc_m,
                mcc_std=mcc_s,
                f1_mean=f1_m,
                f1_std=f1_s,
                precision_mean=prec_m,
                precision_std=prec_s,
                recall_mean=rec_m,
                recall_std=rec_s,
                time_train_mean=_mean([u.resources.time_train for u in items if u.resources]),
                time_test_mean=_mean([u.resources.time_test for u in items if u.resources]),
                time_total_mean=_mean([u.resources.time_total for u in items if u.resources]),
                peak_memory_mb_mean=_mean([u.resources.peak_memory_mb for u in items if u.resources]),
                memory_delta_mb_mean=_mean([u.resources.memory_delta_mb for u in items if u.resources]),
            )
        )
    return tuple(summaries)


def compute_rq2_model_unit_totals(
    models: Mapping[str, ModelSpec],
    n_datasets: int,
    protocol: ProtocolConfig,
    stressors: Mapping[str, Any],
    selected_stressor: str | None = None,
) -> dict[str, int]:
    """Compute exact total execution units per model across stressors, noise levels, datasets, folds, seeds."""
    total_levels = 0
    for stressor_name, cfg in stressors.items():
        if selected_stressor is not None and stressor_name != selected_stressor:
            continue
        if not cfg.get("enabled", True):
            continue
        levels = cfg.get("ratios") or cfg.get("factors") or [0.0]
        total_levels += len(levels)

    totals: dict[str, int] = {}
    for model_name, spec in models.items():
        seeds_count = len(resolve_seeds_for_model(spec, protocol))
        totals[model_name] = total_levels * n_datasets * protocol.n_splits * seeds_count
    return totals


def aggregate_rq2_noise_summaries(
    unit_results: Sequence[RQ2UnitResult],
) -> tuple[RQ2NoiseLevelSummary, ...]:
    """Aggregate successful units by (model_name, stressor, noise_level) across datasets, folds, seeds."""
    grouped: dict[tuple[str, str, float], list[RQ2UnitResult]] = defaultdict(list)
    for unit in unit_results:
        if unit.status == "OK" and unit.metrics is not None:
            grouped[(unit.model_name, unit.stressor, float(unit.noise_level))].append(unit)

    summaries: list[RQ2NoiseLevelSummary] = []
    for (model_name, stressor, noise_level) in sorted(grouped):
        items = grouped[(model_name, stressor, noise_level)]
        datasets = {u.dataset_name for u in items}
        aucroc_m, aucroc_s = _optional_mean_std([u.metrics.aucroc for u in items if u.metrics])
        aucpr_m, aucpr_s = _optional_mean_std([u.metrics.aucpr for u in items if u.metrics])
        acc_m, acc_s = _mean_std([u.metrics.accuracy for u in items if u.metrics])
        mcc_m, mcc_s = _mean_std([u.metrics.mcc for u in items if u.metrics])
        f1_m, f1_s = _mean_std([u.metrics.f1 for u in items if u.metrics])
        prec_m, prec_s = _mean_std([u.metrics.precision for u in items if u.metrics])
        rec_m, rec_s = _mean_std([u.metrics.recall for u in items if u.metrics])

        summaries.append(
            RQ2NoiseLevelSummary(
                model_name=model_name,
                stressor=stressor,
                noise_level=noise_level,
                n_datasets=len(datasets),
                n_units=len(items),
                aucroc_mean=aucroc_m,
                aucroc_std=aucroc_s,
                aucpr_mean=aucpr_m,
                aucpr_std=aucpr_s,
                accuracy_mean=acc_m,
                accuracy_std=acc_s,
                mcc_mean=mcc_m,
                mcc_std=mcc_s,
                f1_mean=f1_m,
                f1_std=f1_s,
                precision_mean=prec_m,
                precision_std=prec_s,
                recall_mean=rec_m,
                recall_std=rec_s,
                time_train_mean=_mean([u.resources.time_train for u in items if u.resources]),
                time_test_mean=_mean([u.resources.time_test for u in items if u.resources]),
                time_total_mean=_mean([u.resources.time_total for u in items if u.resources]),
            )
        )
    return tuple(summaries)


def compute_rq2_degradation_summaries(
    noise_summaries: Sequence[RQ2NoiseLevelSummary],
) -> tuple[RQ2DegradationSummary, ...]:
    """Compute relative degradation compared to baseline (min noise_level for that model and stressor)."""
    by_model_stressor: dict[tuple[str, str], list[RQ2NoiseLevelSummary]] = defaultdict(list)
    for s in noise_summaries:
        by_model_stressor[(s.model_name, s.stressor)].append(s)

    degradations: list[RQ2DegradationSummary] = []
    for (model_name, stressor), group in sorted(by_model_stressor.items()):
        sorted_group = sorted(group, key=lambda x: x.noise_level)
        baseline = sorted_group[0]
        base_aucroc = baseline.aucroc_mean
        base_aucpr = baseline.aucpr_mean
        base_f1 = baseline.f1_mean

        for item in sorted_group:
            delta_aucroc = (
                (item.aucroc_mean - base_aucroc)
                if (item.aucroc_mean is not None and base_aucroc is not None)
                else None
            )
            delta_aucpr = (
                (item.aucpr_mean - base_aucpr)
                if (item.aucpr_mean is not None and base_aucpr is not None)
                else None
            )
            delta_f1 = (item.f1_mean - base_f1) if (item.f1_mean is not None and base_f1 is not None) else None

            ret_aucroc = (
                (item.aucroc_mean / base_aucroc)
                if (item.aucroc_mean is not None and base_aucroc and base_aucroc > 0)
                else None
            )
            ret_aucpr = (
                (item.aucpr_mean / base_aucpr)
                if (item.aucpr_mean is not None and base_aucpr and base_aucpr > 0)
                else None
            )

            degradations.append(
                RQ2DegradationSummary(
                    model_name=model_name,
                    stressor=stressor,
                    noise_level=item.noise_level,
                    delta_aucroc=delta_aucroc,
                    delta_aucpr=delta_aucpr,
                    delta_f1=delta_f1,
                    retention_rate_aucroc=ret_aucroc,
                    retention_rate_aucpr=ret_aucpr,
                )
            )
    return tuple(degradations)


def compute_rq3_model_unit_totals(
    models: Mapping[str, ModelSpec],
    n_datasets: int,
    n_archetypes: int,
    protocol: ProtocolConfig,
) -> dict[str, int]:
    """Compute exact total execution units per model across archetypes, datasets, folds, seeds."""
    totals: dict[str, int] = {}
    for model_name, spec in models.items():
        seeds_count = len(resolve_seeds_for_model(spec, protocol))
        totals[model_name] = n_archetypes * n_datasets * protocol.n_splits * seeds_count
    return totals


def convert_rq3_to_rq1_units(unit_results: Sequence[RQ3UnitResult]) -> list[RQ1UnitResult]:
    """Project RQ3UnitResult records into RQ1UnitResult for shared kfold/total aggregation."""
    return [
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
        for u in unit_results
    ]


def aggregate_rq3_archetype_summaries(
    unit_results: Sequence[RQ3UnitResult],
) -> tuple[RQ3ArchetypeSummary, ...]:
    """Aggregate successful RQ3 units by (model_name, archetype) across datasets, folds, and seeds."""
    grouped: dict[tuple[str, str], list[RQ3UnitResult]] = defaultdict(list)
    for unit in unit_results:
        if unit.status == "OK" and unit.metrics is not None:
            grouped[(unit.model_name, unit.archetype)].append(unit)

    summaries: list[RQ3ArchetypeSummary] = []
    for (model_name, archetype) in sorted(grouped):
        items = grouped[(model_name, archetype)]
        datasets = {u.dataset_name for u in items}
        aucroc_m, aucroc_s = _optional_mean_std([u.metrics.aucroc for u in items if u.metrics])
        aucpr_m, aucpr_s = _optional_mean_std([u.metrics.aucpr for u in items if u.metrics])
        acc_m, acc_s = _mean_std([u.metrics.accuracy for u in items if u.metrics])
        mcc_m, mcc_s = _mean_std([u.metrics.mcc for u in items if u.metrics])
        f1_m, f1_s = _mean_std([u.metrics.f1 for u in items if u.metrics])
        prec_m, prec_s = _mean_std([u.metrics.precision for u in items if u.metrics])
        rec_m, rec_s = _mean_std([u.metrics.recall for u in items if u.metrics])

        summaries.append(
            RQ3ArchetypeSummary(
                model_name=model_name,
                archetype=archetype,
                n_datasets=len(datasets),
                n_units=len(items),
                aucroc_mean=aucroc_m,
                aucroc_std=aucroc_s,
                aucpr_mean=aucpr_m,
                aucpr_std=aucpr_s,
                accuracy_mean=acc_m,
                accuracy_std=acc_s,
                mcc_mean=mcc_m,
                mcc_std=mcc_s,
                f1_mean=f1_m,
                f1_std=f1_s,
                precision_mean=prec_m,
                precision_std=prec_s,
                recall_mean=rec_m,
                recall_std=rec_s,
                time_train_mean=_mean([u.resources.time_train for u in items if u.resources]),
                time_test_mean=_mean([u.resources.time_test for u in items if u.resources]),
                time_total_mean=_mean([u.resources.time_total for u in items if u.resources]),
            )
        )
    return tuple(summaries)

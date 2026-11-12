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

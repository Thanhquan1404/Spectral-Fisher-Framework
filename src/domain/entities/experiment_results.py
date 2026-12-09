"""Pure domain value objects for RQ1 datasets, splits, normalized metrics, stats, and summaries.

Zero external framework or I/O dependencies (standard library only).
Metrics persist in canonical normalized scales:
  - aucroc, aucpr, accuracy, f1, precision, recall: [0.0, 1.0]
  - mcc: [-1.0, 1.0]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

_UNIT_INTERVAL_TOL = 1e-7


def _check_unit_metric(name: str, value: float | None) -> None:
    if value is None:
        return
    if not (-_UNIT_INTERVAL_TOL <= value <= 1.0 + _UNIT_INTERVAL_TOL):
        raise ValueError(f"Metric {name} must lie in [0, 1], got {value!r}.")


@dataclass(frozen=True)
class LoadedDataset:
    """Dataset container loaded from DataRepositoryPort."""

    name: str
    subdir: str
    X: Any
    y: Any
    n_samples: int
    n_features: int
    outlier_count: int

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("LoadedDataset.name must be non-empty.")
        if self.n_samples < 1 or self.n_features < 1:
            raise ValueError("LoadedDataset requires positive n_samples and n_features.")
        if self.outlier_count < 0 or self.outlier_count > self.n_samples:
            raise ValueError("LoadedDataset.outlier_count must be within [0, n_samples].")


@dataclass(frozen=True)
class DataFold:
    """Single cross-validation split before train-only filtering and preprocessing."""

    fold_index: int
    X_train: Any
    y_train: Any
    X_test: Any
    y_test: Any

    def __post_init__(self) -> None:
        if self.fold_index < 1:
            raise ValueError("DataFold.fold_index must be 1-based (>= 1).")


@dataclass(frozen=True)
class EvaluationMetrics:
    """Seven unified AD evaluation metrics stored in normalized [0, 1] scale (MCC in [-1, 1])."""

    aucroc: float | None
    aucpr: float | None
    accuracy: float
    mcc: float
    f1: float
    precision: float
    recall: float

    def __post_init__(self) -> None:
        _check_unit_metric("aucroc", self.aucroc)
        _check_unit_metric("aucpr", self.aucpr)
        _check_unit_metric("accuracy", self.accuracy)
        _check_unit_metric("f1", self.f1)
        _check_unit_metric("precision", self.precision)
        _check_unit_metric("recall", self.recall)
        if not (-1.0 - _UNIT_INTERVAL_TOL <= self.mcc <= 1.0 + _UNIT_INTERVAL_TOL):
            raise ValueError(f"Metric mcc must lie in [-1, 1], got {self.mcc!r}.")


@dataclass(frozen=True)
class UnitResourceMetrics:
    """Measured runtime and RSS memory consumption for one fit+evaluation unit."""

    time_train: float
    time_test: float
    time_total: float
    peak_memory_mb: float
    memory_delta_mb: float

    def __post_init__(self) -> None:
        if min(self.time_train, self.time_test, self.time_total, self.peak_memory_mb) < 0.0:
            raise ValueError("Times and peak_memory_mb must be non-negative.")


@dataclass(frozen=True)
class RQ1UnitResult:
    """Raw outcome of one (dataset, model, fold, seed) RQ1 execution unit."""

    run_id: str
    dataset_name: str
    model_name: str
    model_family: str
    deterministic: bool
    fold_index: int
    seed: int
    threshold: float | None = None
    metrics: EvaluationMetrics | None = None
    resources: UnitResourceMetrics | None = None
    status: str = "OK"
    error_message: str | None = None

    def __post_init__(self) -> None:
        if self.status not in ("OK", "FAILED"):
            raise ValueError(f"RQ1UnitResult.status must be 'OK' or 'FAILED', got {self.status!r}.")
        if self.fold_index < 1:
            raise ValueError("RQ1UnitResult.fold_index must be >= 1.")


@dataclass(frozen=True)
class ModelKFoldSummary:
    """Per-(dataset, model, fold) statistics aggregated across stochastic seeds."""

    dataset_name: str
    model_name: str
    fold_index: int
    n_seeds: int
    aucroc_mean: float | None
    aucroc_std: float | None
    aucpr_mean: float | None
    aucpr_std: float | None
    accuracy_mean: float
    accuracy_std: float
    mcc_mean: float
    mcc_std: float
    f1_mean: float
    f1_std: float
    precision_mean: float
    precision_std: float
    recall_mean: float
    recall_std: float
    time_train_mean: float
    time_test_mean: float
    time_total_mean: float
    peak_memory_mb_mean: float
    memory_delta_mb_mean: float


@dataclass(frozen=True)
class ModelSeedSummary:
    """Per-(model, seed) summary scoped either per-dataset or globally across datasets."""

    scope: str
    dataset_name: str
    model_name: str
    seed: int
    n_units: int
    aucroc_mean: float | None
    aucroc_std: float | None
    aucpr_mean: float | None
    aucpr_std: float | None
    accuracy_mean: float
    mcc_mean: float
    f1_mean: float
    precision_mean: float
    recall_mean: float
    time_total_mean: float
    peak_memory_mb_mean: float


@dataclass(frozen=True)
class DatasetModelSummary:
    """Overall per-(dataset, model) summary aggregated over folds and seeds."""

    dataset_name: str
    model_name: str
    n_folds: int
    n_seeds: int
    aucroc_mean: float | None
    aucroc_std: float | None
    aucpr_mean: float | None
    aucpr_std: float | None
    accuracy_mean: float
    accuracy_std: float
    mcc_mean: float
    mcc_std: float
    f1_mean: float
    f1_std: float
    precision_mean: float
    precision_std: float
    recall_mean: float
    recall_std: float
    time_train_mean: float
    time_test_mean: float
    time_total_mean: float
    peak_memory_mb_mean: float
    memory_delta_mb_mean: float


@dataclass(frozen=True)
class PairwiseStatComparison:
    """Pairwise Holm-Wilcoxon signed-rank test comparing reference_model vs baseline_name."""

    reference_model: str
    baseline_name: str
    metric: str
    n_datasets: int
    statistic: float | None
    p_value_raw: float | None
    p_value_holm: float | None
    significant_holm: bool
    wins: int
    ties: int
    losses: int
    mean_diff: float


@dataclass(frozen=True)
class StatisticalTestReport:
    """Friedman, Nemenyi Critical Difference, average ranks, and Holm-Wilcoxon results for one metric."""

    metric: str
    n_datasets: int
    n_models: int
    friedman_stat: float | None
    friedman_p: float | None
    nemenyi_cd: float | None
    alpha: float = 0.05
    avg_ranks: dict[str, float] = field(default_factory=dict)
    pairwise_wilcoxon: tuple[PairwiseStatComparison, ...] = ()


@dataclass(frozen=True)
class RQ1RunSummary:
    """Final return object summarizing one complete RQ1 benchmark execution."""

    run_id: str
    rq_id: str
    preset_name: str | None
    output_dir: str
    total_units: int
    succeeded_units: int
    failed_units: int
    dataset_summaries: tuple[DatasetModelSummary, ...] = ()
    statistical_reports: tuple[StatisticalTestReport, ...] = ()
    artifact_paths: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class RQ2UnitResult:
    """Raw outcome of one (dataset, model, stressor, noise_level, fold, seed) execution unit."""

    run_id: str
    dataset_name: str
    model_name: str
    model_family: str
    deterministic: bool
    stressor: str
    noise_level: float
    fold_index: int
    seed: int
    threshold: float | None = None
    metrics: EvaluationMetrics | None = None
    resources: UnitResourceMetrics | None = None
    status: str = "OK"
    error_message: str | None = None

    def __post_init__(self) -> None:
        if self.status not in ("OK", "FAILED"):
            raise ValueError(f"RQ2UnitResult.status must be 'OK' or 'FAILED', got {self.status!r}.")
        if self.fold_index < 1:
            raise ValueError("RQ2UnitResult.fold_index must be >= 1.")
        if not self.stressor:
            raise ValueError("RQ2UnitResult.stressor must be non-empty.")
        if self.noise_level < 0:
            raise ValueError("RQ2UnitResult.noise_level must be non-negative.")


@dataclass(frozen=True)
class RQ2NoiseLevelSummary:
    """Aggregated metrics across datasets, folds, and seeds for a (model, stressor, noise_level)."""

    model_name: str
    stressor: str
    noise_level: float
    n_datasets: int
    n_units: int
    aucroc_mean: float | None
    aucroc_std: float | None
    aucpr_mean: float | None
    aucpr_std: float | None
    accuracy_mean: float
    accuracy_std: float
    mcc_mean: float
    mcc_std: float
    f1_mean: float
    f1_std: float
    precision_mean: float
    precision_std: float
    recall_mean: float
    recall_std: float
    time_train_mean: float
    time_test_mean: float
    time_total_mean: float


@dataclass(frozen=True)
class RQ2DegradationSummary:
    """Performance degradation metrics relative to clean baseline (noise=0.0 / factor=1)."""

    model_name: str
    stressor: str
    noise_level: float
    delta_aucroc: float | None
    delta_aucpr: float | None
    delta_f1: float | None
    retention_rate_aucroc: float | None
    retention_rate_aucpr: float | None


@dataclass(frozen=True)
class RQ2RunSummary:
    """Final return object summarizing complete RQ2 execution."""

    run_id: str
    rq_id: str
    preset_name: str | None
    output_dir: str
    stressors: tuple[str, ...]
    total_units: int
    succeeded_units: int
    failed_units: int
    noise_summaries: tuple[RQ2NoiseLevelSummary, ...] = ()
    degradation_summaries: tuple[RQ2DegradationSummary, ...] = ()
    statistical_reports: tuple[StatisticalTestReport, ...] = ()
    artifact_paths: dict[str, str] = field(default_factory=dict)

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
    """Measured runtime and 3-phase (load/fit/predict) RSS/VRAM consumption for one unit."""

    time_train: float
    time_test: float
    time_total: float
    peak_memory_mb: float
    memory_delta_mb: float
    peak_memory_delta_mb: float | None = None
    peak_vram_mb: float | None = None
    train_throughput_sps: float | None = None
    test_throughput_sps: float | None = None
    # 3-phase (loading, fit, predict) & isolation telemetry (optional for backward compatibility)
    baseline_rss_mb: float | None = None
    load_time_sec: float | None = None
    load_peak_rss_mb: float | None = None
    load_memory_delta_mb: float | None = None
    fit_peak_rss_mb: float | None = None
    fit_memory_delta_mb: float | None = None
    fit_peak_memory_delta_mb: float | None = None
    fit_peak_vram_mb: float | None = None
    predict_peak_rss_mb: float | None = None
    predict_memory_delta_mb: float | None = None
    predict_peak_memory_delta_mb: float | None = None
    predict_peak_vram_mb: float | None = None
    worker_core_id: int | None = None
    model_threads: int | None = None
    concurrent_workers: int | None = None

    def __post_init__(self) -> None:
        if min(self.time_train, self.time_test, self.time_total, self.peak_memory_mb) < 0.0:
            raise ValueError("Times and peak_memory_mb must be non-negative.")
        if self.peak_memory_delta_mb is not None and self.peak_memory_delta_mb < 0.0:
            raise ValueError("peak_memory_delta_mb must be non-negative when set.")
        if self.peak_vram_mb is not None and self.peak_vram_mb < 0.0:
            raise ValueError("peak_vram_mb must be non-negative when set.")
        if self.load_time_sec is not None and self.load_time_sec < 0.0:
            raise ValueError("load_time_sec must be non-negative when set.")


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


_VALID_SYNTHETIC_ARCHETYPES: tuple[str, ...] = ("global", "cluster", "local", "dependency")


@dataclass(frozen=True)
class SyntheticGenerationSpec:
    """Configuration contract for ADBench 4-archetype synthetic dataset generation."""

    archetypes: tuple[str, ...] = _VALID_SYNTHETIC_ARCHETYPES
    seed: int = 42
    gmm_max_components: int = 5
    alpha_cluster: float = 5.0
    alpha_local: float = 5.0
    global_margin: float = 0.1
    max_fit_samples: int = 50_000
    max_samples: int | None = None
    dependency_mode: str = "gaussian_copula"

    def __post_init__(self) -> None:
        if not self.archetypes:
            raise ValueError("SyntheticGenerationSpec.archetypes must not be empty.")
        invalid = [a for a in self.archetypes if a not in _VALID_SYNTHETIC_ARCHETYPES]
        if invalid:
            raise ValueError(
                f"Unsupported synthetic archetypes {invalid!r}. Valid: {_VALID_SYNTHETIC_ARCHETYPES}"
            )
        if self.gmm_max_components < 1:
            raise ValueError("SyntheticGenerationSpec.gmm_max_components must be >= 1.")
        if self.alpha_cluster <= 0.0 or self.alpha_local <= 0.0:
            raise ValueError("alpha_cluster and alpha_local must be positive.")
        if self.global_margin < 0.0:
            raise ValueError("SyntheticGenerationSpec.global_margin must be non-negative.")
        if self.max_fit_samples < 10:
            raise ValueError("SyntheticGenerationSpec.max_fit_samples must be >= 10.")
        if self.max_samples is not None and self.max_samples < 10:
            raise ValueError("SyntheticGenerationSpec.max_samples must be >= 10 when set.")


@dataclass(frozen=True)
class SyntheticDatasetArtifact:
    """Metadata describing one generated synthetic dataset written to disk."""

    dataset_name: str
    archetype: str
    output_path: str
    n_samples: int
    n_features: int
    n_normal: int
    n_outliers: int
    generator_method: str
    seed: int


@dataclass(frozen=True)
class RQ3UnitResult:
    """Raw outcome of one (dataset, archetype, model, fold, seed) RQ3 execution unit."""

    run_id: str
    dataset_name: str
    archetype: str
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
            raise ValueError(f"RQ3UnitResult.status must be 'OK' or 'FAILED', got {self.status!r}.")
        if self.fold_index < 1:
            raise ValueError("RQ3UnitResult.fold_index must be >= 1.")
        if self.archetype not in _VALID_SYNTHETIC_ARCHETYPES:
            raise ValueError(
                f"RQ3UnitResult.archetype must be one of {_VALID_SYNTHETIC_ARCHETYPES}, got {self.archetype!r}."
            )


@dataclass(frozen=True)
class RQ3ArchetypeSummary:
    """Aggregated metrics across datasets, folds, and seeds for a (model, archetype)."""

    model_name: str
    archetype: str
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
class RQ3RunSummary:
    """Final return object summarizing complete RQ3 execution."""

    run_id: str
    rq_id: str
    preset_name: str | None
    output_dir: str
    archetypes: tuple[str, ...]
    total_units: int
    succeeded_units: int
    failed_units: int
    archetype_summaries: tuple[RQ3ArchetypeSummary, ...] = ()
    statistical_reports: tuple[StatisticalTestReport, ...] = ()
    artifact_paths: dict[str, str] = field(default_factory=dict)


_VALID_RQ4_MODES: tuple[str, ...] = ("dataset_efficiency", "donors_ladder")
_VALID_RQ4_STATUSES: tuple[str, ...] = (
    "OK",
    "FAILED",
    "OOM",
    "TIMEOUT",
    "SKIPPED_AFTER_FAILURE",
)


@dataclass(frozen=True)
class RQ4UnitResult:
    """Raw outcome of one (dataset, sample_size, model, fold, repeat, seed) RQ4 execution unit."""

    run_id: str
    rq4_mode: str
    dataset_name: str
    sample_size: int
    n_train_samples: int
    n_test_samples: int
    n_features: int
    model_name: str
    model_family: str
    deterministic: bool
    fold_index: int
    repeat_index: int
    seed: int
    host_tag: str = "default"
    execution_device: str = "cpu"
    threshold: float | None = None
    metrics: EvaluationMetrics | None = None
    resources: UnitResourceMetrics | None = None
    status: str = "OK"
    error_message: str | None = None

    def __post_init__(self) -> None:
        if self.rq4_mode not in _VALID_RQ4_MODES:
            raise ValueError(
                f"RQ4UnitResult.rq4_mode must be one of {_VALID_RQ4_MODES}, got {self.rq4_mode!r}."
            )
        if self.status not in _VALID_RQ4_STATUSES:
            raise ValueError(
                f"RQ4UnitResult.status must be one of {_VALID_RQ4_STATUSES}, got {self.status!r}."
            )
        if self.fold_index < 1 or self.repeat_index < 1:
            raise ValueError("RQ4UnitResult.fold_index and repeat_index must be >= 1.")
        if self.sample_size < 1:
            raise ValueError("RQ4UnitResult.sample_size must be >= 1.")


@dataclass(frozen=True)
class RQ4ScaleSummary:
    """Aggregated timing, memory, throughput, and detection stats over (dataset, sample_size, model)."""

    dataset_name: str
    sample_size: int
    n_train_samples: int
    n_test_samples: int
    n_features: int
    model_name: str
    model_family: str
    host_tag: str
    execution_device: str
    n_runs_ok: int
    n_runs_total: int
    failure_status: str | None
    time_train_mean: float | None
    time_train_std: float | None
    time_train_median: float | None
    time_train_iqr: float | None
    time_test_mean: float | None
    time_test_std: float | None
    time_test_median: float | None
    time_test_iqr: float | None
    time_total_mean: float | None
    time_total_std: float | None
    peak_memory_mb_mean: float | None
    peak_memory_mb_std: float | None
    memory_delta_mb_mean: float | None
    peak_memory_delta_mb_mean: float | None
    peak_memory_delta_mb_std: float | None
    peak_vram_mb_mean: float | None
    train_throughput_sps_mean: float | None
    test_throughput_sps_mean: float | None
    aucroc_mean: float | None
    aucroc_std: float | None
    aucpr_mean: float | None
    aucpr_std: float | None
    f1_mean: float | None
    recall_mean: float | None
    load_time_mean: float | None = None
    load_memory_delta_mb_mean: float | None = None
    fit_peak_rss_mb_mean: float | None = None
    fit_peak_memory_delta_mb_mean: float | None = None
    predict_peak_rss_mb_mean: float | None = None
    predict_peak_memory_delta_mb_mean: float | None = None


@dataclass(frozen=True)
class RQ4ScalingExponent:
    """Empirical log-log scaling fit T(N) ~ c * N^alpha and breakdown point on 11_donors."""

    model_name: str
    model_family: str
    phase: str
    alpha: float | None
    intercept_log10: float | None
    r_squared: float | None
    n_points_fitted: int
    max_completed_size: int | None
    breakdown_size: int | None
    breakdown_reason: str | None


@dataclass(frozen=True)
class RQ4ModelEfficiencySummary:
    """Cross-dataset computational efficiency & accuracy summary for RQ4A (19 or 47 datasets)."""

    model_name: str
    model_family: str
    host_tag: str
    execution_device: str
    n_datasets: int
    n_runs_ok: int
    time_train_mean: float
    time_train_std: float
    time_test_mean: float
    time_test_std: float
    time_total_mean: float
    time_total_std: float
    peak_memory_mb_mean: float
    memory_delta_mb_mean: float
    peak_memory_delta_mb_mean: float
    peak_vram_mb_mean: float | None
    train_throughput_sps_mean: float
    test_throughput_sps_mean: float
    train_speedup_vs_ref: float | None
    test_speedup_vs_ref: float | None
    aucroc_mean: float | None
    aucpr_mean: float | None
    is_pareto_aucroc: bool = False
    is_pareto_aucpr: bool = False
    time_train_median: float | None = None
    time_train_iqr: float | None = None
    time_train_p90: float | None = None
    time_train_min: float | None = None
    time_train_max: float | None = None
    time_test_median: float | None = None
    time_test_iqr: float | None = None
    time_test_p90: float | None = None
    time_test_min: float | None = None
    time_test_max: float | None = None
    time_total_median: float | None = None
    time_total_iqr: float | None = None
    time_total_p90: float | None = None
    load_memory_delta_mb_mean: float | None = None
    fit_peak_memory_delta_mb_mean: float | None = None
    predict_peak_memory_delta_mb_mean: float | None = None


@dataclass(frozen=True)
class RQ4ParallelCalibrationReport:
    """Result of startup serial (W=1) vs. disjoint physical-core parallel (W>1) drift check."""

    requested_workers: int
    effective_workers: int
    model_threads: int
    reference_model: str
    sample_size: int
    serial_time_sec: float | None
    parallel_time_sec: float | None
    drift_pct: float | None
    stepped_down: bool = False
    status: str = "OK"
    notes: str = ""


@dataclass(frozen=True)
class RQ4CrossHostCalibration:
    """Comparison of a shared anchor model (e.g. SFF_OD) measured across two execution hosts."""

    model_name: str
    rq4_mode: str
    dataset_name: str
    sample_size: int
    host_a: str
    host_b: str
    host_a_train_sec: float
    host_b_train_sec: float
    train_ratio_a_over_b: float
    host_a_test_sec: float
    host_b_test_sec: float
    test_ratio_a_over_b: float


@dataclass(frozen=True)
class UnitExecutionOutcome:
    """Result of executing one isolated fit+predict+evaluate unit (in-process or subprocess)."""

    status: str
    execution_device: str = "cpu"
    threshold: float | None = None
    metrics: EvaluationMetrics | None = None
    resources: UnitResourceMetrics | None = None
    error_message: str | None = None

    def __post_init__(self) -> None:
        if self.status not in _VALID_RQ4_STATUSES:
            raise ValueError(
                f"UnitExecutionOutcome.status must be one of {_VALID_RQ4_STATUSES}, got {self.status!r}."
            )


@dataclass(frozen=True)
class RQ4RunSummary:
    """Final return object summarizing one complete RQ4 execution."""

    run_id: str
    rq_id: str
    rq4_mode: str
    preset_name: str | None
    output_dir: str
    total_units: int
    succeeded_units: int
    failed_units: int
    oom_units: int = 0
    timeout_units: int = 0
    skipped_units: int = 0
    scale_summaries: tuple[RQ4ScaleSummary, ...] = ()
    efficiency_summaries: tuple[RQ4ModelEfficiencySummary, ...] = ()
    scaling_exponents: tuple[RQ4ScalingExponent, ...] = ()
    parallel_calibration: RQ4ParallelCalibrationReport | None = None
    artifact_paths: dict[str, str] = field(default_factory=dict)

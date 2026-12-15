"""Abstract domain ports for data, preprocessing, evaluation, stats, persistence, and figures."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Protocol, TypeVar, runtime_checkable

from src.domain.entities.experiment_config import HardwareProfile, ModelSpec
from src.domain.entities.experiment_results import (
    DataFold,
    DatasetModelSummary,
    EvaluationMetrics,
    LoadedDataset,
    ModelKFoldSummary,
    ModelSeedSummary,
    RQ1UnitResult,
    RQ2DegradationSummary,
    RQ2NoiseLevelSummary,
    RQ2UnitResult,
    RQ3ArchetypeSummary,
    RQ3UnitResult,
    RQ4CrossHostCalibration,
    RQ4ModelEfficiencySummary,
    RQ4ScaleSummary,
    RQ4ScalingExponent,
    RQ4UnitResult,
    StatisticalTestReport,
    SyntheticGenerationSpec,
    UnitExecutionOutcome,
)

_T = TypeVar("_T")


@runtime_checkable
class DataRepositoryPort(Protocol):
    """Port for loading benchmark datasets from configured data pools."""

    def list_available_datasets(self, subdir: str) -> tuple[str, ...]:
        """List dataset stems available under subdir."""

    def load_dataset(
        self,
        subdir: str,
        dataset_name: str,
        *,
        max_samples: int | None = None,
        seed: int = 42,
    ) -> LoadedDataset:
        """Load dataset arrays (X, y) applying optional stratified sampling only when max_samples is set."""


@runtime_checkable
class CVSplitterPort(Protocol):
    """Port for cross-validation fold generation."""

    def split_stratified(
        self,
        X: Any,
        y: Any,
        *,
        n_splits: int,
        shuffle: bool = True,
        seed: int = 42,
    ) -> list[DataFold]:
        """Generate 1-based stratified CV folds."""


@runtime_checkable
class PreprocessorPort(Protocol):
    """Port for fit-on-train / transform-on-test feature cleaning and scaling."""

    def fit_transform_fold(
        self,
        X_train: Any,
        X_test: Any,
        *,
        scaler_name: str,
        seed: int = 42,
        drop_constant: bool = True,
    ) -> tuple[Any, Any, int]:
        """Fit variance filter and scaler strictly on X_train; return (X_train_out, X_test_out, n_dropped)."""


@runtime_checkable
class NoiseInjectorPort(Protocol):
    """Port for RQ2 data stressors: irrelevant features, anomaly duplication, and label contamination."""

    def inject_irrelevant_features(
        self,
        X_train: Any,
        X_test: Any,
        *,
        noise_ratio: float,
        seed: int = 42,
    ) -> tuple[Any, Any, int]:
        """Append floor(rho / (1 - rho) * d) uniform noise features fitted strictly on X_train.

        Returns (X_train_noisy, X_test_noisy, n_added_dims).
        """

    def inject_duplicated_anomalies(
        self,
        X_test: Any,
        y_test: Any,
        *,
        duplicate_factor: int,
    ) -> tuple[Any, Any]:
        """Replicate test anomaly instances (y_test == 1) duplicate_factor times total.

        Returns (X_test_dup, y_test_dup).
        """

    def inject_label_contamination(
        self,
        X_train: Any,
        y_train: Any,
        *,
        contamination_ratio: float,
        seed: int = 42,
    ) -> tuple[Any, Any]:
        """Contaminate training fold by flipping a fraction of anomalies to nominal (and nominals to anomaly).

        Returns (X_train, y_train_flipped).
        """


@runtime_checkable
class SyntheticGeneratorPort(Protocol):
    """Port for generating controlled ADBench synthetic outlier archetypes."""

    def generate_archetype(
        self,
        X: Any,
        y: Any,
        *,
        dataset_name: str,
        archetype: str,
        spec: SyntheticGenerationSpec,
    ) -> tuple[Any, Any, dict[str, Any]]:
        """Generate (X_syn, y_syn, metadata) for one archetype from base dataset (X, y)."""


@runtime_checkable
class MetricEvaluatorPort(Protocol):
    """Port computing unified normalized [0, 1] / MCC [-1, 1] evaluation metrics."""

    def evaluate(
        self,
        y_true: Any,
        scores: Any,
        *,
        threshold: float,
    ) -> EvaluationMetrics:
        """Compute threshold-free (scores) and thresholded (scores > threshold) evaluation metrics."""


@runtime_checkable
class ResourceTrackerPort(Protocol):
    """Port measuring elapsed execution duration and RSS memory utilization."""

    def measure_call(
        self, fn: Callable[[], _T]
    ) -> tuple[_T, float, float, float]:
        """Run fn() and return (result, elapsed_sec, peak_memory_mb, memory_delta_mb)."""


@runtime_checkable
class UnitExecutionPort(Protocol):
    """Port executing a single RQ4 model fit+score+evaluate unit with OOM/timeout isolation."""

    def execute_unit(
        self,
        *,
        spec: ModelSpec,
        hardware: HardwareProfile,
        seed: int,
        X_train_normal: Any,
        X_test: Any,
        y_test: Any,
        calibration_nu: float,
        effective_processors: int,
        fit_timeout_sec: float | None = None,
        predict_timeout_sec: float | None = None,
        poll_interval_ms: float = 15.0,
        use_subprocess: bool = False,
        is_warmup: bool = False,
    ) -> UnitExecutionOutcome:
        """Run fit + threshold calibration + decision_function + evaluation with safety guards."""


@runtime_checkable
class StatisticalTestPort(Protocol):
    """Port executing Friedman, Nemenyi CD, and Holm-Wilcoxon tests over dataset summaries."""

    def analyze(
        self,
        dataset_summaries: Sequence[DatasetModelSummary],
        *,
        reference_model: str = "SFF_OD",
        metrics: Sequence[str] = ("aucpr", "aucroc", "f1"),
        alpha: float = 0.05,
        tests: Sequence[str] = ("friedman", "nemenyi", "wilcoxon"),
    ) -> tuple[StatisticalTestReport, ...]:
        """Compute multi-dataset statistical comparisons across models."""


@runtime_checkable
class ResultPersistencePort(Protocol):
    """Port persisting RQ1 folds CSVs and statistic summary tables cleanly."""

    def resolve_run_dir(self, base_output_dir: str, rq_id: str, run_id: str) -> str:
        """Resolve and return the canonical run output directory (e.g. outputs/RQ1/{run_id})."""

    def save_rq1_results(
        self,
        *,
        run_dir: str,
        setup_metadata: dict[str, Any],
        unit_results: Sequence[RQ1UnitResult],
        kfold_summaries: Sequence[ModelKFoldSummary],
        seed_summaries: Sequence[ModelSeedSummary],
        total_summaries: Sequence[DatasetModelSummary],
        statistical_reports: Sequence[StatisticalTestReport],
    ) -> dict[str, str]:
        """Persist folds/*_rq1_experiment.csv and statistic/* tables; return saved file paths."""

    def save_rq2_results(
        self,
        *,
        run_dir: str,
        stressor_name: str,
        setup_metadata: dict[str, Any],
        unit_results: Sequence[RQ2UnitResult],
        noise_summaries: Sequence[RQ2NoiseLevelSummary],
        degradation_summaries: Sequence[RQ2DegradationSummary],
        statistical_reports: Sequence[StatisticalTestReport],
    ) -> dict[str, str]:
        """Persist RQ2 folds and statistic tables for a stressor; return saved file paths."""

    def save_rq3_results(
        self,
        *,
        run_dir: str,
        archetype: str,
        setup_metadata: dict[str, Any],
        unit_results: Sequence[RQ3UnitResult],
        kfold_summaries: Sequence[ModelKFoldSummary],
        total_summaries: Sequence[DatasetModelSummary],
        statistical_reports: Sequence[StatisticalTestReport],
    ) -> dict[str, str]:
        """Persist RQ3 folds and statistic tables for one synthetic archetype; return saved file paths."""

    def save_rq3_cross_archetype_summary(
        self,
        *,
        run_dir: str,
        setup_metadata: dict[str, Any],
        archetype_summaries: Sequence[RQ3ArchetypeSummary],
    ) -> dict[str, str]:
        """Persist unified cross-archetype comparison tables under summary/; return saved file paths."""

    def save_rq4_results(
        self,
        *,
        run_dir: str,
        rq4_mode: str,
        setup_metadata: dict[str, Any],
        unit_results: Sequence[RQ4UnitResult],
        scale_summaries: Sequence[RQ4ScaleSummary],
        efficiency_summaries: Sequence[RQ4ModelEfficiencySummary] = (),
        scaling_exponents: Sequence[RQ4ScalingExponent] = (),
        cross_host_calibrations: Sequence[RQ4CrossHostCalibration] = (),
    ) -> dict[str, str]:
        """Persist RQ4 folds, scale/efficiency summaries, exponents, and environment protocol docs."""


@runtime_checkable
class ReportingPort(Protocol):
    """Port generating RQ1, RQ2, and RQ3 statistical visualization figures."""

    def render_rq1_figures(
        self,
        *,
        figures_dir: str,
        total_summaries: Sequence[DatasetModelSummary],
        statistical_reports: Sequence[StatisticalTestReport],
    ) -> dict[str, str]:
        """Render CD diagrams and comparison distributions; return saved figure paths."""

    def render_rq2_figures(
        self,
        *,
        figures_dir: str,
        stressor_name: str,
        noise_summaries: Sequence[RQ2NoiseLevelSummary],
        statistical_reports: Sequence[StatisticalTestReport],
    ) -> dict[str, str]:
        """Render RQ2 degradation curves and high-stress CD diagrams; return saved figure paths."""

    def render_rq3_figures(
        self,
        *,
        figures_dir: str,
        archetype_summaries: Sequence[RQ3ArchetypeSummary],
        statistical_reports_by_archetype: dict[str, Sequence[StatisticalTestReport]],
    ) -> dict[str, str]:
        """Render RQ3 radar charts, grouped bars, heatmaps, and per-archetype CD diagrams."""


@runtime_checkable
class RQ4ReportingPort(Protocol):
    """Port generating RQ4 scalability, memory, Pareto, and throughput figures."""

    def render_rq4_figures(
        self,
        *,
        figures_dir: str,
        rq4_mode: str,
        scale_summaries: Sequence[RQ4ScaleSummary],
        efficiency_summaries: Sequence[RQ4ModelEfficiencySummary] = (),
        scaling_exponents: Sequence[RQ4ScalingExponent] = (),
    ) -> dict[str, str]:
        """Render RQ4 temporal/memory/resilience scaling curves, Pareto frontier, and throughput bars."""

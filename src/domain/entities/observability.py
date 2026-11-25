"""Pure domain observability, comparison metrics, and dashboard config contracts.

Contains zero I/O, framework, logging, or terminal UI dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

_VALID_LOG_LEVELS: tuple[str, ...] = ("INFO", "SUCCESS", "WARNING", "ERROR", "STAGE")
_VALID_RUN_STATUSES: tuple[str, ...] = (
    "INITIALIZING",
    "RUNNING",
    "COMPLETED",
    "FAILED",
    "INTERRUPTED",
)
_VALID_MODEL_STATUSES: tuple[str, ...] = ("PENDING", "RUNNING", "DONE", "HAS_FAILURES")
_VALID_THERMAL_STATUSES: tuple[str, ...] = ("NORMAL", "WARM", "CRITICAL")
_VALID_POLICY_LABELS: tuple[str, ...] = ("STANDARD_MAX_3", "CRITICAL_MAX_2", "GPU_GOVERNED_90")

CANONICAL_DASHBOARD_METRICS: tuple[str, ...] = (
    "aucpr",
    "aucroc",
    "accuracy",
    "mcc",
    "f1",
    "precision",
    "recall",
    "time_train",
    "time_test",
    "time_total",
    "peak_memory_mb",
    "memory_delta_mb",
)
LOWER_IS_BETTER_METRICS: frozenset[str] = frozenset(
    {
        "time_train",
        "time_test",
        "time_total",
        "peak_memory_mb",
        "memory_delta_mb",
    }
)


@dataclass(frozen=True)
class ExperimentSetupSummary:
    """Resolved runtime configuration displayed in Terminal 1 banner and Terminal 2 dashboard."""

    run_id: str
    mode: str = "BENCHMARK"
    preset_name: str | None = None
    rq_id: str = "RQ1"
    scenario_name: str = ""
    scenario_description: str = ""
    scenario_highlights: tuple[str, ...] = ()
    data_pool_name: str = ""
    total_datasets: int = 0
    dataset_names: tuple[str, ...] = ()
    max_samples: int | None = None
    model_names: tuple[str, ...] = ()
    model_devices: dict[str, str] = field(default_factory=dict)
    hardware_profile_name: str = "cpu_only"
    hardware_device: str = "cpu"
    amp_enabled: bool = False
    max_deep_batch_size: int = 256
    vram_limit_gb: float | None = None
    n_splits: int = 5
    stochastic_seeds: tuple[int, ...] = (42,)
    calibration_nu: float = 0.1
    scaler: str = "StandardScaler"
    output_dir: str = "outputs/experiments"
    log_path: str = ""
    hardware_details: dict[str, Any] = field(default_factory=dict)
    hardware_declaration: str = ""


@dataclass(frozen=True)
class ExecutionCursor:
    """Live pointer describing what dataset, model, fold, seed, and phase is active now."""

    dataset_name: str = ""
    dataset_index: int = 0
    dataset_total: int = 0
    n_samples: int = 0
    n_features: int = 0
    outlier_count: int = 0
    model_name: str = ""
    model_index: int = 0
    model_total: int = 0
    model_family: str = ""
    model_device: str = "cpu"
    fold_index: int = 0
    fold_total: int = 0
    seed: int = 42
    seed_index: int = 0
    seed_total: int = 0
    sweep_label: str = "baseline"
    phase: str = "INITIALIZING"
    step_elapsed_sec: float = 0.0

    @property
    def outlier_ratio_pct(self) -> float:
        """Percentage of anomalies in the active dataset."""
        return (self.outlier_count / self.n_samples * 100.0) if self.n_samples > 0 else 0.0


@dataclass(frozen=True)
class ProgressCounters:
    """Global work-unit counters and derived completion/success percentages."""

    total_units: int = 0
    completed_units: int = 0
    succeeded_units: int = 0
    failed_units: int = 0
    skipped_units: int = 0

    def __post_init__(self) -> None:
        if min(
            self.total_units,
            self.completed_units,
            self.succeeded_units,
            self.failed_units,
            self.skipped_units,
        ) < 0:
            raise ValueError("ProgressCounters counts must be non-negative.")
        if self.succeeded_units + self.failed_units + self.skipped_units != self.completed_units:
            raise ValueError(
                "completed_units must equal succeeded_units + failed_units + skipped_units."
            )

    @property
    def remaining_units(self) -> int:
        """Number of pending units left in the run."""
        return max(self.total_units - self.completed_units, 0)

    @property
    def completion_pct(self) -> float:
        """Overall progress percentage across total scheduled units."""
        return (self.completed_units / self.total_units * 100.0) if self.total_units > 0 else 0.0

    @property
    def success_rate_pct(self) -> float:
        """Percentage of finished units that succeeded cleanly."""
        return (
            (self.succeeded_units / self.completed_units * 100.0)
            if self.completed_units > 0
            else 0.0
        )

    @property
    def failure_rate_pct(self) -> float:
        """Percentage of finished units that failed."""
        return (
            (self.failed_units / self.completed_units * 100.0)
            if self.completed_units > 0
            else 0.0
        )


@dataclass(frozen=True)
class ModelProgressSummary:
    """Per-model execution counts and success percentage for roster and Happening Now bars."""

    model_name: str
    device: str = "cpu"
    total_units: int = 0
    completed_units: int = 0
    succeeded_units: int = 0
    failed_units: int = 0
    skipped_units: int = 0
    status: str = "PENDING"

    def __post_init__(self) -> None:
        if self.status not in _VALID_MODEL_STATUSES:
            raise ValueError(f"Unsupported ModelProgressSummary.status: {self.status!r}")
        if self.succeeded_units + self.failed_units + self.skipped_units != self.completed_units:
            raise ValueError(
                "ModelProgressSummary.completed_units must equal succeeded + failed + skipped."
            )

    @property
    def completion_pct(self) -> float:
        """Fraction of total units assigned to this model that have finished."""
        return (self.completed_units / self.total_units * 100.0) if self.total_units > 0 else 0.0

    @property
    def success_loading_pct(self) -> float:
        """Succeeded units over total scheduled units for this model (loading bar fill)."""
        return (self.succeeded_units / self.total_units * 100.0) if self.total_units > 0 else 0.0

    @property
    def success_rate_pct(self) -> float:
        """Success rate among already-completed units for this model."""
        return (
            (self.succeeded_units / self.completed_units * 100.0)
            if self.completed_units > 0
            else 0.0
        )


@dataclass(frozen=True)
class ModelMetricsSnapshot:
    """Aggregated result metrics for one model on one dataset matching evaluate_model & result files.

    Classification/curve metrics are stored in normalized [0, 1] fractions; time in seconds;
    memory in megabytes (MB).
    """

    aucpr: float | None = None
    aucroc: float | None = None
    accuracy: float | None = None
    mcc: float | None = None
    f1: float | None = None
    precision: float | None = None
    recall: float | None = None
    time_train: float | None = None
    time_test: float | None = None
    time_total: float | None = None
    peak_memory_mb: float | None = None
    memory_delta_mb: float | None = None

    def get(self, metric_key: str) -> float | None:
        """Retrieve canonical metric value by key."""
        if metric_key not in CANONICAL_DASHBOARD_METRICS:
            raise ValueError(
                f"Unsupported metric key {metric_key!r}. Valid: {CANONICAL_DASHBOARD_METRICS}"
            )
        return getattr(self, metric_key)


@dataclass(frozen=True)
class DatasetComparisonSummary:
    """Live per-dataset comparison between SFF_OD and the highest-scoring baseline."""

    dataset_name: str
    sweep_label: str = "baseline"
    ranking_metric: str = "aucpr"
    sff_od_metrics: ModelMetricsSnapshot | None = None
    sff_od_units_done: int = 0
    best_baseline_name: str | None = None
    best_baseline_metrics: ModelMetricsSnapshot | None = None
    baselines_done: int = 0
    is_current: bool = False

    def __post_init__(self) -> None:
        if self.ranking_metric not in CANONICAL_DASHBOARD_METRICS:
            raise ValueError(f"Unsupported ranking_metric: {self.ranking_metric!r}")

    @property
    def sff_od_primary(self) -> float | None:
        """SFF_OD mean value on ranking_metric."""
        return self.sff_od_metrics.get(self.ranking_metric) if self.sff_od_metrics else None

    @property
    def best_baseline_primary(self) -> float | None:
        """Best baseline mean value on ranking_metric."""
        return (
            self.best_baseline_metrics.get(self.ranking_metric)
            if self.best_baseline_metrics
            else None
        )

    @property
    def primary_delta(self) -> float | None:
        """Signed difference (SFF_OD - best baseline) on ranking_metric."""
        if self.sff_od_primary is None or self.best_baseline_primary is None:
            return None
        return self.sff_od_primary - self.best_baseline_primary


@dataclass(frozen=True)
class HardwareTelemetry:
    """Real-time hardware status: thermal, CPU cores, split memory tracking."""

    cpu_temperature_c: float | None = None
    thermal_status: str = "NORMAL"
    is_throttled: bool = False
    allocated_processors: int = 2
    max_allowed_processors: int = 2
    policy_label: str = "CRITICAL_MAX_2"
    cpu_percent: float = 0.0
    total_ram_gb: float = 16.0
    used_ram_gb: float = 0.0
    system_ram_percent: float = 0.0
    is_memory_critical: bool = False
    data_loading_rss_mb: float = 0.0
    model_runtime_rss_mb: float = 0.0

    # GPU telemetry fields (NVIDIA CUDA GTX 1660 / 6GB governor)
    gpu_temperature_c: float | None = None
    gpu_utilization_pct: float | None = None
    vram_total_mb: float | None = None
    vram_used_mb: float | None = None
    vram_system_pct: float | None = None
    vram_hard_cap_mb: float | None = None
    vram_headroom_mb: float | None = None
    gpu_thermal_status: str = "NORMAL"
    active_batched_models: int = 1
    cuda_graphs_active: bool = False
    governor_action: str = "STEADY"

    def __post_init__(self) -> None:
        if self.thermal_status not in _VALID_THERMAL_STATUSES:
            raise ValueError(f"Unsupported HardwareTelemetry.thermal_status: {self.thermal_status!r}")
        if self.gpu_thermal_status not in _VALID_THERMAL_STATUSES:
            raise ValueError(f"Unsupported HardwareTelemetry.gpu_thermal_status: {self.gpu_thermal_status!r}")
        if self.policy_label not in _VALID_POLICY_LABELS:
            raise ValueError(f"Unsupported HardwareTelemetry.policy_label: {self.policy_label!r}")
        if self.allocated_processors < 1:
            raise ValueError("HardwareTelemetry.allocated_processors must be >= 1.")
        if self.system_ram_percent < 0.0 or self.system_ram_percent > 100.0:
            raise ValueError("HardwareTelemetry.system_ram_percent must be in [0.0, 100.0].")


@dataclass(frozen=True)
class ProgressState:
    """Immutable snapshot published atomically to Terminal 2 Rich dashboard."""

    schema_version: str = "1.0"
    run_id: str = ""
    status: str = "INITIALIZING"
    started_at_iso: str = ""
    updated_at_iso: str = ""
    elapsed_sec: float = 0.0
    eta_sec: float | None = None
    avg_unit_sec: float | None = None
    setup: ExperimentSetupSummary = field(default_factory=lambda: ExperimentSetupSummary(run_id=""))
    cursor: ExecutionCursor = field(default_factory=ExecutionCursor)
    counters: ProgressCounters = field(default_factory=ProgressCounters)
    model_progress: dict[str, ModelProgressSummary] = field(default_factory=dict)
    dataset_comparisons: tuple[DatasetComparisonSummary, ...] = ()
    hardware: HardwareTelemetry = field(default_factory=HardwareTelemetry)
    error_summary: str | None = None

    def __post_init__(self) -> None:
        if self.status not in _VALID_RUN_STATUSES:
            raise ValueError(f"Unsupported ProgressState.status: {self.status!r}")


@dataclass(frozen=True)
class LogEvent:
    """Structured process log event emitted exclusively to Channel 1 terminal/log file."""

    timestamp_iso: str
    level: str
    category: str
    message: str
    context: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.level not in _VALID_LOG_LEVELS:
            raise ValueError(f"Unsupported LogEvent.level: {self.level!r}")
        if not self.category:
            raise ValueError("LogEvent.category must be non-empty.")
        if not self.message:
            raise ValueError("LogEvent.message must be non-empty.")


@dataclass(frozen=True)
class DashboardComparisonConfig:
    """Configuration controlling the two-line per-dataset comparison panel."""

    title: str = "SFF_OD vs. Highest Baseline Comparison"
    ranking_metric: str = "aucpr"
    visible_metrics: tuple[str, ...] = (
        "aucpr",
        "aucroc",
        "mcc",
        "f1",
        "time_total",
        "peak_memory_mb",
    )
    score_as_percent: bool = True
    max_datasets_shown: int | None = 8

    def __post_init__(self) -> None:
        if self.ranking_metric not in CANONICAL_DASHBOARD_METRICS:
            raise ValueError(f"Unsupported ranking_metric: {self.ranking_metric!r}")
        if not self.visible_metrics:
            raise ValueError("DashboardComparisonConfig.visible_metrics must not be empty.")
        invalid = [m for m in self.visible_metrics if m not in CANONICAL_DASHBOARD_METRICS]
        if invalid:
            raise ValueError(
                f"Unsupported visible_metrics: {invalid}. Valid: {CANONICAL_DASHBOARD_METRICS}"
            )
        if self.max_datasets_shown is not None and self.max_datasets_shown < 1:
            raise ValueError("DashboardComparisonConfig.max_datasets_shown must be >= 1.")


@dataclass(frozen=True)
class DashboardThemeConfig:
    """Color styles loaded from configs/external/dashboard.yaml."""

    borders: dict[str, str] = field(
        default_factory=lambda: {
            "waiting": "gold1",
            "setup": "deep_sky_blue2",
            "progress": "dodger_blue2",
            "happening_now": "medium_purple2",
            "comparison": "spring_green3",
        }
    )
    lifecycle_badges: dict[str, str] = field(
        default_factory=lambda: {
            "WAITING": "bold gold1",
            "INITIALIZING": "bold deep_sky_blue2",
            "RUNNING": "bold black on turquoise2",
            "STALE": "bold black on gold1",
            "COMPLETED": "bold black on spring_green3",
            "FAILED": "bold white on orange_red1",
            "INTERRUPTED": "bold black on orange_red1",
        }
    )
    accents: dict[str, str] = field(
        default_factory=lambda: {
            "header_key": "bold turquoise2",
            "dataset_active": "bold deep_sky_blue1",
            "model_active": "bold gold1",
            "phase_active": "bold spring_green3",
            "progress_bar": "turquoise2",
            "progress_bar_done": "spring_green3",
            "model_bar_ok": "spring_green3",
            "model_bar_warn": "gold1",
            "sff_od_label": "bold bright_cyan",
            "baseline_label": "bold gold1",
            "win_metric": "bold spring_green3",
            "lose_metric": "bold orange_red1",
            "tie_metric": "turquoise2",
        }
    )


@dataclass(frozen=True)
class DashboardConfig:
    """Complete Channel 2 Rich dashboard runtime and visual configuration."""

    refresh_hz: float = 4.0
    stale_after_sec: float = 15.0
    comparison_panel: DashboardComparisonConfig = field(default_factory=DashboardComparisonConfig)
    theme: DashboardThemeConfig = field(default_factory=DashboardThemeConfig)

    def __post_init__(self) -> None:
        if self.refresh_hz <= 0:
            raise ValueError("DashboardConfig.refresh_hz must be positive.")
        if self.stale_after_sec <= 0:
            raise ValueError("DashboardConfig.stale_after_sec must be positive.")

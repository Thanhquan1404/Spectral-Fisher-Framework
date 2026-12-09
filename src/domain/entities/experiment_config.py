"""Pure domain configuration value objects for SFF-OD.

Zero external framework or I/O dependencies (standard library only).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

_VALID_HARDWARE_DEVICES: tuple[str, ...] = ("cpu", "mps", "cuda", "cuda:0", "cuda:1")


@dataclass(frozen=True)
class HardwareProfile:
    """Resolved execution resource profile for deep vs. classical detectors."""

    name: str
    device: str
    num_workers: int = 4
    vram_limit_gb: float | None = None
    amp_enabled: bool = False
    max_deep_batch_size: int = 256
    pin_memory: bool = False
    clear_cuda_cache_per_fold: bool = False
    mps_fallback_to_cpu: bool = False
    classical_models_force_cpu: bool = True
    max_hardware_usage_pct: float = 90.0
    max_batched_models: int = 25
    use_cuda_graphs: bool = True
    cpu_thread_cap_pct: float = 90.0
    gpu_thermal_soft_limit_c: float = 83.0
    gpu_thermal_hard_limit_c: float = 90.0
    clear_cuda_cache_every_n_units: int = 25
    allow_tf32: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("HardwareProfile.name must be non-empty.")
        if self.num_workers < 0:
            raise ValueError("HardwareProfile.num_workers must be >= 0.")
        if self.max_deep_batch_size < 1:
            raise ValueError("HardwareProfile.max_deep_batch_size must be >= 1.")
        if self.vram_limit_gb is not None and self.vram_limit_gb <= 0:
            raise ValueError("HardwareProfile.vram_limit_gb must be positive when set.")
        if not (10.0 <= self.max_hardware_usage_pct <= 95.0):
            raise ValueError("HardwareProfile.max_hardware_usage_pct must be between 10.0 and 95.0.")
        if self.max_batched_models < 1:
            raise ValueError("HardwareProfile.max_batched_models must be >= 1.")
        if not (self.device in _VALID_HARDWARE_DEVICES or self.device.startswith("cuda:")):
            raise ValueError(f"Unsupported device string: {self.device!r}")


@dataclass(frozen=True)
class PreprocessingConfig:
    """Leakage-free fold preprocessing configuration."""

    scaler: str = "StandardScaler"
    fit_on_train_only: bool = True
    available_scalers: tuple[str, ...] = ("StandardScaler",)
    float_precision: str = "float32"

    def __post_init__(self) -> None:
        if not self.fit_on_train_only:
            raise ValueError("Leakage invariant violated: fit_on_train_only must remain True.")
        if self.available_scalers and self.scaler not in self.available_scalers:
            raise ValueError(
                f"Scaler {self.scaler!r} not in available_scalers {self.available_scalers}."
            )
        if self.float_precision not in ("float32", "float64"):
            raise ValueError(
                f"Unsupported float_precision: {self.float_precision!r}. Expected 'float32' or 'float64'."
            )


@dataclass(frozen=True)
class ProtocolConfig:
    """Shared cross-validation, seeding, and threshold calibration protocol."""

    n_splits: int = 5
    stratified: bool = True
    base_seed: int = 42
    stochastic_seeds: tuple[int, ...] = (42, 43, 44, 45, 46)
    timing_repeats: int = 5
    calibration_nu: float = 0.1
    threshold_mode: str = "quantile"
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)

    def __post_init__(self) -> None:
        if self.n_splits < 2:
            raise ValueError("ProtocolConfig.n_splits must be >= 2.")
        if not (0.0 < self.calibration_nu < 1.0):
            raise ValueError("ProtocolConfig.calibration_nu must lie strictly in (0, 1).")
        if self.timing_repeats < 1:
            raise ValueError("ProtocolConfig.timing_repeats must be >= 1.")
        if not self.stochastic_seeds:
            raise ValueError("ProtocolConfig.stochastic_seeds must not be empty.")


@dataclass(frozen=True)
class PathsConfig:
    """Relative repository workspace paths for data, models, outputs, and logs."""

    data_root: str = "adbench"
    models_dir: str = "models"
    outputs_experiments_dir: str = "outputs"
    outputs_hpo_dir: str = "outputs/hpo"
    logs_dir: str = "logs"


@dataclass(frozen=True)
class MonitoringConfig:
    """Observability configuration for the two-terminal logger and Rich dashboard."""

    progress_state_filename: str = "progress_state.json"
    refresh_hz: float = 4.0
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        if self.refresh_hz <= 0:
            raise ValueError("MonitoringConfig.refresh_hz must be positive.")


@dataclass(frozen=True)
class DataPoolConfig:
    """Dataset pool specification aligned with configs/data/*.yaml."""

    pool_name: str
    subdir: str
    enabled: bool = True
    max_samples: int | None = None
    datasets: tuple[str, ...] = ()
    selected_datasets: tuple[str, ...] = ()
    subset_sizes: tuple[int, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.pool_name:
            raise ValueError("DataPoolConfig.pool_name must be non-empty.")
        if self.max_samples is not None and self.max_samples < 1:
            raise ValueError("DataPoolConfig.max_samples must be positive when set.")
        unknown = [d for d in self.selected_datasets if self.datasets and d not in self.datasets]
        if unknown:
            raise ValueError(
                f"selected_datasets contains entries absent from pool {self.pool_name!r}: {unknown}"
            )

    def active_datasets(self) -> tuple[str, ...]:
        """Return filtered datasets when selected_datasets is non-empty, else full pool."""
        return self.selected_datasets if self.selected_datasets else self.datasets


@dataclass(frozen=True)
class ModelSpec:
    """Single detector configuration resolved from configs/model/*.yaml."""

    name: str
    group: str
    family: str
    adapter: str
    deterministic: bool
    device_policy: str
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.device_policy not in ("cpu", "profile"):
            raise ValueError(f"ModelSpec.device_policy must be 'cpu' or 'profile', got {self.device_policy!r}.")


@dataclass(frozen=True)
class ScenarioConfig:
    """Research question protocol configuration from configs/scenario/*.yaml."""

    scenario_name: str
    rq_id: str
    description: str = ""
    metrics: tuple[str, ...] = ("roc_auc", "pr_auc", "f1")
    statistical_tests: tuple[str, ...] = ()
    stressors: dict[str, Any] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.scenario_name or not self.rq_id:
            raise ValueError("ScenarioConfig requires non-empty scenario_name and rq_id.")


@dataclass(frozen=True)
class ExperimentBundle:
    """Composed, validated benchmark configuration ready for application scenarios."""

    preset_name: str | None
    hardware: HardwareProfile
    protocol: ProtocolConfig
    paths: PathsConfig
    monitoring: MonitoringConfig
    data_pool: DataPoolConfig
    models: dict[str, ModelSpec]
    scenario: ScenarioConfig


@dataclass(frozen=True)
class HPOSplitConfig:
    """Strict 60/20/20 data split contract for isolated HPO."""

    train_ratio: float = 0.60
    val_ratio: float = 0.20
    test_ratio: float = 0.20
    stratified: bool = True
    random_state: int = 42

    def __post_init__(self) -> None:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"HPO split ratios must sum to 1.0, got {total}.")
        if min(self.train_ratio, self.val_ratio, self.test_ratio) <= 0:
            raise ValueError("All HPO split ratios must be positive.")


@dataclass(frozen=True)
class HPOObjectiveConfig:
    """Validation objective contract for HPO."""

    primary_metric: str = "pr_auc"
    fallback_metric: str = "f1"
    direction: str = "maximize"

    def __post_init__(self) -> None:
        if self.direction not in ("maximize", "minimize"):
            raise ValueError(f"Unsupported HPO direction: {self.direction!r}")


@dataclass(frozen=True)
class HPOStudyConfig:
    """Study sampler and trial budget settings."""

    sampler: str = "tpe"
    n_trials: int = 30
    timeout_sec: int | None = None
    n_jobs: int = 1

    def __post_init__(self) -> None:
        if self.n_trials < 1:
            raise ValueError("HPOStudyConfig.n_trials must be >= 1.")


@dataclass(frozen=True)
class HPOBundle:
    """Strictly isolated HPO configuration bundle (decoupled from RQ experiments)."""

    isolated: bool
    study_prefix: str
    output_dir: str
    hardware: HardwareProfile
    split: HPOSplitConfig
    objective: HPOObjectiveConfig
    study: HPOStudyConfig
    search_spaces: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.isolated:
            raise ValueError("HPOBundle.isolated must be True to maintain HPO separation.")

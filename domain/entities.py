"""
Domain Entities and Value Objects for SFF-OD Experimentation.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, Optional
import numpy as np


@dataclass(frozen=True)
class DatasetItem:
    """Represents a loaded anomaly detection dataset."""
    name: str
    domain: str
    X: np.ndarray
    y: np.ndarray

    def __post_init__(self):
        if len(self.X) != len(self.y):
            raise ValueError(f"X samples ({len(self.X)}) and y labels ({len(self.y)}) length mismatch.")

    @property
    def n_samples(self) -> int:
        return len(self.X)

    @property
    def n_features(self) -> int:
        return self.X.shape[1] if self.X.ndim > 1 else 1



@dataclass
class FoldTrialRecord:
    """
    Tier 1 Raw Execution Record for a single seed and fold trial.
    Contains 30+ granular parameters and evaluation metrics.
    """
    experiment_id: str
    timestamp: str
    rq_name: str
    domain: str
    dataset: str
    model: str
    seed: int
    fold: int
    scaler: str
    variance_threshold: float
    noise_type: str
    noise_value: float
    n_train_normal: int
    n_test_normal: int
    n_test_anomaly: int
    n_features_raw: int
    n_features_proc: int
    contamination_rate: float
    hyperparams: str
    aucroc: float
    aucpr: float
    accuracy: float
    mcc: float
    f1_score: float
    precision: float
    recall: float
    normal_dispersion_radius: float
    anomaly_mean_dist_centroid: float
    inlier_mean_dist_centroid: float
    anomaly_mean_rel_offset_pct: float
    centroid_contrast_ratio: float
    centroid_separation_margin: float
    recall_near_5_15pct: float
    recall_near_15_30pct: float
    recall_medium_30_60pct: float
    recall_far_60pct_plus: float
    spectral_amplification_factor: float
    time_train_sec: float
    time_test_sec: float
    peak_memory_mb: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class StabilitySummaryRecord:
    """
    Tier 2 Aggregated Stability Record across folds and seeds.
    Quantifies mean, std, CV, CI-95, and variance decomposition.
    """
    rq_name: str
    domain: str
    dataset: str
    model: str
    noise_type: str
    noise_value: float
    n_runs: int
    n_seeds: int
    n_folds: int

    # Core performance metrics (Mean ± Std, CV, CI-95)
    mean_aucroc: float
    std_aucroc: float
    cv_aucroc: float
    ci95_aucroc: float
    fold_var_aucroc: float
    seed_var_aucroc: float

    mean_aucpr: float
    std_aucpr: float
    cv_aucpr: float
    ci95_aucpr: float

    mean_mcc: float
    std_mcc: float
    cv_mcc: float
    ci95_mcc: float

    mean_accuracy: float
    std_accuracy: float

    mean_f1_score: float
    std_f1_score: float

    # Multi-dimensional Spectral Distance metrics
    mean_normal_radius: float
    mean_anomaly_dist: float
    mean_inlier_dist: float
    mean_centroid_contrast_ratio: float
    std_centroid_contrast_ratio: float

    # Distance-banded recalls (near vs far)
    mean_recall_near_5_15pct: float
    std_recall_near_5_15pct: float
    mean_recall_near_15_30pct: float
    std_recall_near_15_30pct: float
    mean_recall_medium_30_60pct: float
    std_recall_medium_30_60pct: float
    mean_recall_far_60pct_plus: float
    std_recall_far_60pct_plus: float

    mean_spectral_amplification: float
    std_spectral_amplification: float

    mean_time_train_sec: float
    mean_time_test_sec: float

    def to_dict(self) -> Dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class FriedmanResult:
    """Statistical output of Friedman test & Nemenyi post-hoc analysis."""
    metric: str
    k_models: int
    n_datasets: int
    chi2_stat: float
    p_value_chi2: float
    iman_davenport_f: float
    p_value_f: float
    h0_rejected: bool
    nemenyi_cd: float
    average_ranks: Dict[str, float]


@dataclass
class WilcoxonPairwiseResult:
    """Pairwise Wilcoxon signed-rank test comparing control against a baseline."""
    metric: str
    control_model: str
    baseline_model: str
    w_plus: float
    w_minus: float
    p_value: float
    holm_alpha: float
    significant: bool
    win_tie_loss: str


@dataclass
class TelemetryStats:
    """Hardware computing telemetry snapshot."""
    os: str
    cpu_percent: float
    ram_percent: float
    ram_used_gb: float
    ram_total_gb: float
    gpu_available: bool
    gpu_name: str
    vram_used_gb: float
    vram_total_gb: float
    vram_percent: float

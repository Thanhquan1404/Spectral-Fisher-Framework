"""
Pure Domain Layer for SFF-OD Anomaly Detection Framework.
"""

from domain.base_detector import BaseAnomalyDetector
from domain.entities import (
    DatasetItem, FoldTrialRecord, StabilitySummaryRecord,
    FriedmanResult, WilcoxonPairwiseResult, TelemetryStats
)
from domain.manifold import construct_W
from domain.noise import NoiseTechnique
from domain.metrics import compute_metrics
from domain.spectral_calculator import compute_spectral_centroid_metrics

__all__ = [
    "BaseAnomalyDetector",
    "DatasetItem",
    "FoldTrialRecord",
    "StabilitySummaryRecord",
    "FriedmanResult",
    "WilcoxonPairwiseResult",
    "TelemetryStats",
    "construct_W",
    "NoiseTechnique",
    "compute_metrics",
    "compute_spectral_centroid_metrics",
]

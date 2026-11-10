"""
Pipelines Module for Spectral-Fisher-Framework (SFF-OD).

Provides orchestration, cross-validation execution, noise stress sweeps,
results serialization (3-tier hierarchy), and Tier 3 statistical testing.
"""
from pipelines.preprocessor import DataPreprocessor
from pipelines.exporter import ResultsExporter, METRIC_COLUMNS
from pipelines.kfold_runner import KFoldRunner
from pipelines.noise_runner import NoiseStressRunner
from pipelines.benchmark import BenchmarkOrchestrator
from pipelines.statistical_tester import StatisticalTester, StatisticalSuite

__all__ = [
    "DataPreprocessor",
    "ResultsExporter",
    "METRIC_COLUMNS",
    "KFoldRunner",
    "NoiseStressRunner",
    "BenchmarkOrchestrator",
    "StatisticalTester",
    "StatisticalSuite",
]

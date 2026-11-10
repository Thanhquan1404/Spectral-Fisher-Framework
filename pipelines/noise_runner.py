"""
Noise Stress Testing Pipeline Runner (RQ2).
Orchestrates sweeps over irrelevant features, duplicated anomalies, and label contamination.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np
from domain.entities import DatasetItem
from domain.noise import NoiseTechnique
from data_loaders.registry import DatasetRegistry
from utils.logger import setup_logger
from .kfold_runner import KFoldRunner


class NoiseStressRunner:
    """Orchestrates noise corruption sweeps and evaluation across K-Fold splits."""

    def __init__(
        self,
        results_dir: str = "results",
        n_splits: int = 5,
        seed: int = 42,
        scaler_name: str = "StandardScaler",
    ):
        self.results_dir = results_dir
        self.n_splits = n_splits
        self.seed = seed
        self.scaler_name = scaler_name
        self.logger = setup_logger("SFF_OD")
        self.registry = DatasetRegistry()
        self.kfold_runner = KFoldRunner(
            n_splits=self.n_splits,
            seed=self.seed,
            scaler_name=self.scaler_name,
            results_dir=self.results_dir,
        )

    def run_noise_sweep(
        self,
        dataset_names: List[str],
        model_names: List[str],
        noise_type: str = "irrelevant_features",
        ratios: Optional[List[float]] = None,
        duplicate_factors: Optional[List[int]] = None,
    ) -> None:
        """Run noise sweep across specified datasets and models."""
        if noise_type == "duplicated_anomalies":
            sweep_values = duplicate_factors or [2, 3, 5, 8, 10]
        else:
            sweep_values = ratios or [0.01, 0.03, 0.05, 0.08, 0.10]

        self.logger.info(f"Starting Noise Stress Experiment: {noise_type} over {sweep_values}")

        for val in sweep_values:
            for d_name in dataset_names:
                item = self.registry.load_dataset(d_name, domain="Classical")
                if item is None:
                    continue

                X_corrupted, y_corrupted = item.X.copy(), item.y.copy()

                if noise_type == "irrelevant_features":
                    X_corrupted, y_corrupted = NoiseTechnique.add_irrelevant_features(
                        X_corrupted, y_corrupted, noise_ratio=float(val)
                    )
                elif noise_type == "duplicated_anomalies":
                    X_corrupted, y_corrupted = NoiseTechnique.add_duplicated_anomalies(
                        X_corrupted, y_corrupted, duplicate_times=int(val)
                    )
                elif noise_type == "label_contamination":
                    X_corrupted, y_corrupted = NoiseTechnique.add_label_contamination(
                        X_corrupted, y_corrupted, noise_ratio=float(val)
                    )

                corrupted_item = DatasetItem(
                    name=item.name,
                    domain=item.domain,
                    X=X_corrupted,
                    y=y_corrupted,
                )

                for m_name in model_names:
                    self.kfold_runner.run_kfold(
                        item=corrupted_item,
                        model_name=m_name,
                        rq_name="RQ2_realworld_noise_experiment_result",
                        noise_type=noise_type,
                        noise_value=float(val),
                    )

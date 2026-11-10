"""
Synthetic Datasets Generation Pipeline Orchestrator.
Iterates over source benchmarks, applies generation algorithms, and saves CSV pairs.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from data_loaders.registry import DatasetRegistry
from .modes import generate_scenario_dataset

SCENARIO_DIRS = {
    "cluster": "cluster_outliers_datasets",
    "local": "local_outliers_datasets",
    "global": "global_outliers_datasets",
    "dependency": "dependency_outliers_datasets",
}

SCENARIO_DEFAULTS = {
    "global": {"alpha": 1.1, "percentage": 0.1},
    "cluster": {"alpha": 5.0, "percentage": 0.1},
    "local": {"alpha": 5.0, "percentage": 0.1},
    "dependency": {"alpha": 1.1, "percentage": 0.1},
}


class SyntheticDataGenerator:
    """Orchestrates generation and caching of the 4 synthetic scenarios to disk."""


    def __init__(
        self,
        output_base_dir: str | Path = "data/Synthetic_datasets",
        source_domain: str = "Classical",
        max_samples: int = 10000,
        seed: int = 42,
    ):
        self.output_base = Path(output_base_dir).resolve()
        self.source_domain = source_domain
        self.max_samples = max_samples
        self.seed = seed
        self.registry = DatasetRegistry()
        self.logger = logging.getLogger("SFF_OD")

        # Create output directories
        for sdir in SCENARIO_DIRS.values():
            (self.output_base / sdir).mkdir(parents=True, exist_ok=True)

    def generate_single_dataset(
        self,
        dataset_name: str,
        scenarios: Optional[List[str]] = None,
    ) -> None:
        """Generate synthetic scenarios for a specific benchmark dataset."""
        if scenarios is None:
            scenarios = list(SCENARIO_DIRS.keys())

        item = self.registry.load_dataset(dataset_name, domain=self.source_domain)
        if item is None:
            self.logger.warning(f"Could not load source dataset '{dataset_name}'. Skipping.")
            return

        X, y = item.X, item.y
        if len(y) > self.max_samples:
            df_X, df_y = pd.DataFrame(X), pd.Series(y)
            _, df_X, _, df_y = train_test_split(
                df_X, df_y, test_size=self.max_samples, random_state=self.seed, stratify=df_y
            )
            X, y = df_X.to_numpy(), df_y.to_numpy()

        for mode in scenarios:
            if mode not in SCENARIO_DIRS:
                continue

            params = SCENARIO_DEFAULTS[mode]
            try:
                X_gen, y_gen = generate_scenario_dataset(
                    X=X,
                    y=y,
                    mode=mode,
                    alpha=params["alpha"],
                    percentage=params["percentage"],
                    seed=self.seed,
                )

                target_dir = self.output_base / SCENARIO_DIRS[mode]
                pd.DataFrame(X_gen).to_csv(target_dir / f"{dataset_name}_X.csv", index=False)
                pd.DataFrame(y_gen).to_csv(target_dir / f"{dataset_name}_y.csv", index=False)
                self.logger.info(f"Generated {mode} scenario for {dataset_name} -> {target_dir.name}")
            except Exception as e:
                self.logger.error(f"Error generating {mode} for {dataset_name}: {e}")

    def generate_all(
        self,
        dataset_names: Optional[List[str]] = None,
        scenarios: Optional[List[str]] = None,
    ) -> None:
        """Generate synthetic scenarios for all or a list of benchmark datasets."""
        if dataset_names is None:
            dataset_names = self.registry.list_datasets(self.source_domain)

        self.logger.info(f"Starting synthetic generation across {len(dataset_names)} datasets...")
        for name in dataset_names:
            self.generate_single_dataset(name, scenarios=scenarios)


# Convenience alias
SyntheticScenarioGenerator = SyntheticDataGenerator


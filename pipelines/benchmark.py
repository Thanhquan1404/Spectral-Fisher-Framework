"""
Benchmark Orchestration Engine.
Runs multi-dataset, multi-model execution suites across Classical, CV, NLP, and Synthetic.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from data_loaders.registry import DatasetRegistry
from utils.logger import setup_logger
from .kfold_runner import KFoldRunner


class BenchmarkOrchestrator:
    """Orchestrates benchmark runs across models and dataset suites."""

    def __init__(
        self,
        config: Dict[str, Any],
        event_callback: Optional[Any] = None,
    ):
        self.config = config
        self.logger = setup_logger("SFF_OD")
        self.registry = DatasetRegistry()

        cv_cfg = config.get("cross_validation", {})
        prep_cfg = config.get("preprocessing", {})
        out_cfg = config.get("output", {})

        self.kfold_runner = KFoldRunner(
            n_splits=cv_cfg.get("n_splits", 5),
            shuffle=cv_cfg.get("shuffle", True),
            seed=cv_cfg.get("seed", 42),
            scaler_name=prep_cfg.get("scaler", "StandardScaler"),
            variance_threshold=prep_cfg.get("variance_threshold", 1e-6),
            max_samples=prep_cfg.get("max_samples", 10000),
            results_dir=out_cfg.get("results_dir", "results"),
            event_callback=event_callback,
        )

    def run_suite(
        self,
        models: List[str],
        datasets: List[str],
        domain: str = "Classical",
        rq_name: str = "RQ1_realworld",
    ) -> None:
        """Execute benchmark suite over given models and datasets."""
        self.logger.info(f"Initiating Benchmark Suite: {rq_name} | {len(models)} Models | {len(datasets)} Datasets")

        for d_name in datasets:
            item = self.registry.load_dataset(d_name, domain=domain)
            if item is None:
                self.logger.warning(f"Dataset {d_name} not found in {domain}. Skipping.")
                continue

            for m_name in models:
                m_params = self.config.get("models", {}).get(m_name, {}).get("params", {})
                try:
                    self.kfold_runner.run_kfold(
                        item=item,
                        model_name=m_name,
                        rq_name=rq_name,
                        model_params=m_params,
                    )
                except Exception as e:
                    self.logger.error(f"Error evaluating {m_name} on {d_name}: {e}")
                    import traceback
                    traceback.print_exc()

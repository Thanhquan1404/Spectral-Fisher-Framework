"""
Execution CLI for Noise Stress Testing Experiments (RQ2).
Executes noise corruption sweeps (irrelevant features, duplicated anomalies, label contamination)
across ALL 5 benchmark models.
Usage:
    python scripts/run_noise_experiment.py --noise-type irrelevant_features --datasets 14_glass
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_loaders.registry import DatasetRegistry
from pipelines.noise_runner import NoiseStressRunner
from utils.config_loader import load_yaml_config
from utils.logger import setup_logger
from utils.seeding import seed_everything

ALL_MODELS = ["SFF_OD", "DVM_AD", "KNFST", "NeuTraLAD", "DRLAD"]


def main() -> None:
    parser = argparse.ArgumentParser(description="RQ2 Noise Stress Testing Runner")
    parser.add_argument("--noise-type", type=str, choices=["irrelevant_features", "duplicated_anomalies", "label_contamination", "all"], default="all", help="Noise corruption technique")
    parser.add_argument("--models", nargs="+", default=["all"], help="Models to evaluate (default: all 5 models)")
    parser.add_argument("--datasets", nargs="+", default=["14_glass", "15_Hepatitis", "42_WBC", "45_wine"], help="Datasets for noise stress")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--n_splits", type=int, default=5, help="Number of CV folds")
    parser.add_argument("--scaler", type=str, default="StandardScaler", help="Scaler")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    logger = setup_logger("SFF_OD")
    logger.info("Initializing RQ2 Noise Stress Testing Suite")

    seed_everything(args.seed)
    noise_cfg = load_yaml_config("configs/noise.yaml")

    target_models = ALL_MODELS if ("all" in [m.lower() for m in args.models]) else args.models
    target_datasets = args.datasets

    runner = NoiseStressRunner(
        results_dir="results",
        n_splits=args.n_splits,
        seed=args.seed,
        scaler_name=args.scaler,
    )

    noise_types = ["irrelevant_features", "duplicated_anomalies", "label_contamination"] if args.noise_type == "all" else [args.noise_type]

    for n_type in noise_types:
        sweep_vals = noise_cfg.get(n_type, {}).get("sweep_values", None)
        logger.info(f"Executing sweep for {n_type} with values {sweep_vals} on models {target_models}")
        
        if n_type == "duplicated_anomalies":
            runner.run_noise_sweep(
                dataset_names=target_datasets,
                model_names=target_models,
                noise_type=n_type,
                duplicate_factors=[int(v) for v in sweep_vals] if sweep_vals else None,
            )
        else:
            runner.run_noise_sweep(
                dataset_names=target_datasets,
                model_names=target_models,
                noise_type=n_type,
                ratios=[float(v) for v in sweep_vals] if sweep_vals else None,
            )

    logger.info("Noise stress experiment suite completed!")


if __name__ == "__main__":
    main()

"""
Execution CLI for SFF-OD Benchmark Experiments.
Runs multi-model, multi-dataset K-Fold trials with optional embedded real-time dashboard.
Usage:
    python scripts/run_experiment.py --models all --datasets 14_glass --rq RQ1_realworld --dashboard
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_loaders.registry import DatasetRegistry
from pipelines.kfold_runner import KFoldRunner
from utils.config_loader import load_yaml
from utils.logger import setup_logger
from utils.seeding import set_seed

ALL_MODELS = ["SFF_OD", "DVM_AD", "KNFST", "NeuTraLAD", "DRLAD"]


def launch_embedded_dashboard(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Launches the FastAPI research portal server in a background daemon thread."""
    import uvicorn
    from dashboard.app import app

    server_thread = threading.Thread(
        target=uvicorn.run,
        args=(app,),
        kwargs={"host": host, "port": port, "log_level": "warning"},
        daemon=True,
    )
    server_thread.start()
    time.sleep(1.0)
    dashboard_url = f"http://{host}:{port}"
    print(f"[+] Embedded Research Portal live at: {dashboard_url}")
    try:
        webbrowser.open(dashboard_url)
    except Exception:
        pass


def resolve_models(model_args: Optional[List[str]]) -> List[str]:
    """Resolves models list, defaulting to all 5 standard benchmark models."""
    if not model_args or "all" in [m.lower() for m in model_args]:
        return ALL_MODELS
    return model_args


def resolve_datasets(
    registry: DatasetRegistry,
    domain: str,
    dataset_args: Optional[List[str]],
    datasets_cfg: Dict[str, Any],
) -> List[str]:
    """Resolves dataset names based on CLI flags or configs/datasets.yaml."""
    if dataset_args and "all" not in [d.lower() for d in dataset_args]:
        return dataset_args

    domains = datasets_cfg.get("domains", datasets_cfg)
    domain_cfg = domains.get(domain, {})
    if not domain_cfg.get("enabled", True):
        return []

    selected = domain_cfg.get("selected_datasets", [])
    if selected:
        return selected

    # Return all available datasets in domain
    # return registry.list_available(domain=domain)


def main() -> None:
    parser = argparse.ArgumentParser(description="SFF-OD Benchmark Execution CLI")
    parser.add_argument("--models", nargs="+", default=["all"], help="Models to evaluate (or 'all')")
    parser.add_argument("--datasets", nargs="+", default=None, help="Datasets to evaluate (default: from config)")
    parser.add_argument("--domain", type=str, default="Classical", help="Domain: Classical, CV_by_Res18, NLP_by_BERT, Synthetic_datasets")
    parser.add_argument("--rq", type=str, default="RQ1_realworld", help="Research question tag")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Random seeds (default: [42])")
    parser.add_argument("--n_splits", type=int, default=None, help="Number of folds (default: 5)")
    parser.add_argument("--scaler", type=str, default=None, help="Scaler: StandardScaler, RobustScaler, MinMaxScaler, Normalizer, QuantileTransformer, MaxAbsScaler")
    parser.add_argument("--dashboard", action="store_true", help="Launch live web dashboard")
    parser.add_argument("--port", type=int, default=8000, help="Dashboard port (default: 8000)")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    logger = setup_logger("SFF_OD")
    logger.info("Initializing SFF-OD Experiment Runner")

    # Load configuration
    cfg = load_yaml(args.config)
    datasets_cfg = load_yaml("configs/datasets.yaml")
    models_cfg = load_yaml("configs/models.yaml")

    # Resolve settings
    n_splits = args.n_splits or cfg.get("cross_validation", {}).get("n_splits", 5)
    scaler_name = args.scaler or cfg.get("preprocessing", {}).get("scaler", "StandardScaler")
    variance_thresh = cfg.get("preprocessing", {}).get("variance_threshold", 1e-6)
    max_samples = cfg.get("preprocessing", {}).get("max_samples", 10000)
    results_dir = cfg.get("output", {}).get("results_dir", "results")
    seeds = args.seeds or cfg.get("cross_validation", {}).get("seeds", [42])

    event_cb = None
    if args.dashboard:
        from dashboard.broadcaster import broadcaster
        launch_embedded_dashboard(port=args.port)
        event_cb = broadcaster.broadcast_sync

    registry = DatasetRegistry(datasets_config=datasets_cfg)
    target_models = resolve_models(args.models)
    target_datasets = resolve_datasets(registry, args.domain, args.datasets, datasets_cfg)

    logger.info(f"Execution Target: Domain={args.domain} | Datasets={len(target_datasets)} | Models={target_models} | Seeds={seeds}")

    if not target_datasets:
        logger.warning(f"No datasets enabled or selected for domain: {args.domain}. Exiting.")
        return

    for seed in seeds:
        set_seed(seed)
        runner = KFoldRunner(
            n_splits=n_splits,
            shuffle=True,
            seed=seed,
            scaler_name=scaler_name,
            variance_threshold=variance_thresh,
            max_samples=max_samples,
            results_dir=results_dir,
            event_callback=event_cb,
        )

        for d_name in target_datasets:
            item = registry.load_dataset(d_name, domain=args.domain)
            if item is None:
                logger.warning(f"Could not load dataset {d_name} in {args.domain}. Skipping.")
                continue

            for m_name in target_models:
                m_params = models_cfg.get(m_name, {}).get("params", {})
                logger.info(f"Running {m_name} on {d_name} (Domain: {args.domain}, Seed: {seed})")
                try:
                    runner.run_kfold(
                        item=item,
                        model_name=m_name,
                        rq_name=args.rq,
                        model_params=m_params,
                    )
                except Exception as e:
                    logger.error(f"Error running {m_name} on {d_name}: {e}")
                    import traceback
                    traceback.print_exc()

    logger.info("All experiment trials successfully completed!")


if __name__ == "__main__":
    main()

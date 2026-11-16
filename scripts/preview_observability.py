"""Terminal 1 CLI preview runner exercising structured logs + live dashboard snapshots.

Loads a real configuration preset from configs/ and runs through the Channel 1 logger and
Channel 2 atomic ProgressState snapshot pipeline so both terminals can be inspected live.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.application.services.progress_tracker import (
    ProgressTracker,
    build_setup_summary_from_experiment,
)
from src.external.logging.progress_monitor import TwoChannelProgressMonitor
from src.external.logging.structured_logger import StructuredTerminalLogger
from src.infrastructure.persistence.progress_snapshot_store import JsonProgressSnapshotStore
from src.infrastructure.tracking.hardware_telemetry_tracker import HardwareTelemetryTracker
from src.shared_helpers.config_loader import load_experiment_bundle
from src.shared_helpers.dashboard_config_loader import load_dashboard_config


def _simulated_dataset_shape(name: str, cap: int | None) -> tuple[int, int, int]:
    catalog: dict[str, tuple[int, int, int]] = {
        "2_annthyroid": (7200, 6, 534),
        "14_glass": (214, 9, 9),
        "6_cardio": (1831, 21, 176),
    }
    n_samples, n_features, outliers = catalog.get(name, (1500, 12, 75))
    if cap is not None and n_samples > cap:
        ratio = outliers / max(n_samples, 1)
        n_samples = cap
        outliers = max(int(round(cap * ratio)), 1)
    return n_samples, n_features, outliers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run SFF-OD Terminal 1 structured logging + snapshot emission preview."
    )
    parser.add_argument(
        "--preset",
        default="experiment/quick_smoke.yaml",
        help="Experiment preset under configs/ (default: experiment/quick_smoke.yaml).",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Run key when using a multi-run manifest such as paper_rq1_to_rq6.yaml.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.15,
        help="Pause in seconds between simulated phases so Terminal 2 can be observed live.",
    )
    parser.add_argument(
        "--simulate-failure",
        action="store_true",
        help="Inject one non-fatal unit failure to verify FAIL log and dashboard success %% bar.",
    )
    parser.add_argument(
        "--snapshot",
        default=None,
        help="Override snapshot path (defaults to paths.logs_dir / progress_state_filename).",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Override directory for plain-text .log file output (defaults to paths.logs_dir).",
    )
    parser.add_argument(
        "--no-archive",
        action="store_true",
        help="Skip archiving a final snapshot copy under outputs/experiments/.",
    )
    args = parser.parse_args(argv)

    bundle = load_experiment_bundle(
        config_root="configs",
        preset_config=args.preset,
        run_name=args.run_name,
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_id = f"preview_{bundle.scenario.rq_id.lower()}_{stamp}"
    logs_dir = Path(args.log_dir) if args.log_dir else Path(bundle.paths.logs_dir)
    log_path = logs_dir / f"{run_id}.log"
    snapshot_path = (
        Path(args.snapshot)
        if args.snapshot
        else logs_dir / bundle.monitoring.progress_state_filename
    )

    setup = build_setup_summary_from_experiment(
        bundle,
        run_id=run_id,
        log_path=str(log_path),
    )

    active_datasets = bundle.data_pool.active_datasets()
    n_splits = bundle.protocol.n_splits
    model_totals: dict[str, int] = {}
    for model_name, spec in bundle.models.items():
        seeds_count = 1 if spec.deterministic else len(bundle.protocol.stochastic_seeds)
        model_totals[model_name] = len(active_datasets) * n_splits * seeds_count

    logger = StructuredTerminalLogger(log_file_path=log_path)
    store = JsonProgressSnapshotStore(snapshot_path)
    monitor = TwoChannelProgressMonitor(
        logger=logger,
        snapshot_store=store,
        archive_on_finish=not args.no_archive,
    )
    dash_cfg = load_dashboard_config()
    tracker = ProgressTracker(
        setup=setup,
        monitor=monitor,
        model_total_units=model_totals,
        ranking_metric=dash_cfg.comparison_panel.ranking_metric,
    )

    rng = random.Random(bundle.protocol.base_seed)
    hw_tracker = HardwareTelemetryTracker()
    tracker.start()

    try:
        for ds_idx, ds_name in enumerate(active_datasets, start=1):
            n_samples, n_features, outliers = _simulated_dataset_shape(
                ds_name, bundle.data_pool.max_samples
            )
            tracker.update_hardware_telemetry(
                hw_tracker.capture_telemetry(
                    allocated_processors=2,
                    policy_label="STANDARD_MAX_3",
                    data_loading_rss_mb=2.4,
                    model_runtime_rss_mb=0.0,
                )
            )
            tracker.begin_dataset(
                dataset_name=ds_name,
                dataset_index=ds_idx,
                n_samples=n_samples,
                n_features=n_features,
                outlier_count=outliers,
                sweep_label="baseline",
            )
            tracker.log(
                "INFO",
                "PREP",
                f"Applied VarianceThreshold + {bundle.protocol.preprocessing.scaler} (fit on train only)",
                {"dataset": ds_name, "dropped_const_cols": 0},
            )
            if args.delay > 0:
                time.sleep(args.delay)

            for m_idx, (model_name, spec) in enumerate(bundle.models.items(), start=1):
                seeds = (
                    (bundle.protocol.base_seed,)
                    if spec.deterministic
                    else bundle.protocol.stochastic_seeds
                )
                for fold in range(1, n_splits + 1):
                    for s_idx, seed in enumerate(seeds, start=1):
                        tracker.begin_step(
                            model_name=model_name,
                            model_index=m_idx,
                            model_family=spec.family,
                            fold_index=fold,
                            fold_total=n_splits,
                            seed=seed,
                            seed_index=s_idx,
                            seed_total=len(seeds),
                            phase="FITTING",
                        )
                        if args.delay > 0:
                            time.sleep(args.delay * 0.5)

                        if (
                            args.simulate_failure
                            and ds_idx == 1
                            and model_name != "SFF_OD"
                            and m_idx == 2
                            and fold == 1
                            and s_idx == 1
                        ):
                            tracker.record_unit_failure(
                                error_message=f"Simulated numerical failure on {ds_name}/{model_name}"
                            )
                            continue

                        tracker.update_phase("SCORING")
                        if args.delay > 0:
                            time.sleep(args.delay * 0.5)

                        is_sff = model_name == "SFF_OD"
                        base_pr = 0.61 if is_sff else 0.44 + (m_idx % 4) * 0.03
                        base_roc = 0.91 if is_sff else 0.81 + (m_idx % 4) * 0.02
                        pr_auc = min(max(base_pr + rng.uniform(-0.025, 0.025), 0.05), 0.99)
                        roc_auc = min(max(base_roc + rng.uniform(-0.02, 0.02), 0.50), 0.995)
                        f1 = min(max(pr_auc - 0.04 + rng.uniform(-0.02, 0.02), 0.05), 0.95)
                        mcc = min(max(f1 - 0.05 + rng.uniform(-0.02, 0.02), -0.2), 0.95)
                        accuracy = min(max(roc_auc - 0.03 + rng.uniform(-0.015, 0.015), 0.40), 0.99)
                        precision = min(max(f1 + 0.02, 0.05), 0.98)
                        recall = min(max(f1 - 0.02, 0.05), 0.98)
                        fit_s = 0.035 if is_sff else 0.095 + (m_idx % 3) * 0.025
                        infer_s = 0.010 if is_sff else 0.022
                        ram_mb = (132.0 if is_sff else 142.0 + m_idx * 3.0) + rng.uniform(-2.0, 2.0)
                        delta_ram_mb = (8.5 if is_sff else 14.2 + m_idx * 1.5) + rng.uniform(-1.0, 1.0)
                        tracker.record_unit_success(
                            aucpr=pr_auc,
                            aucroc=roc_auc,
                            accuracy=accuracy,
                            mcc=mcc,
                            f1=f1,
                            precision=precision,
                            recall=recall,
                            time_train=fit_s,
                            time_test=infer_s,
                            peak_memory_mb=ram_mb,
                            memory_delta_mb=delta_ram_mb,
                        )
                        tracker.update_hardware_telemetry(
                            hw_tracker.capture_telemetry(
                                allocated_processors=2,
                                policy_label="STANDARD_MAX_3",
                                data_loading_rss_mb=2.4,
                                model_runtime_rss_mb=ram_mb,
                            )
                        )
    except KeyboardInterrupt:
        tracker.finish(status="INTERRUPTED", error_summary="Interrupted by user (Ctrl+C)")
        return 130

    tracker.finish(status="COMPLETED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

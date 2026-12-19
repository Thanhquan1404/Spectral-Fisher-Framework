"""Terminal 1 CLI runner for RQ4 Computational Efficiency & Large-Scale Scalability.

Supports two dedicated modes:
  - RQ4A (`dataset_efficiency`): 19 or 47 ADBench Classical datasets capped at max_samples=10,000.
  - RQ4B (`donors_ladder`): 11_donors sample-size ladder [10k, 25k, 50k, 100k, ..., 500k] with OOM/timeout guards.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import os
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.application.scenarios.rq4_scalability import (
    RQ4ScalabilityUseCase,
    compute_rq4_model_unit_totals,
)
from src.application.services.progress_tracker import (
    ProgressTracker,
    build_setup_summary_from_experiment,
)
from src.domain.entities.experiment_config import ExperimentBundle, ModelSpec
from src.external.logging.progress_monitor import TwoChannelProgressMonitor
from src.external.logging.structured_logger import StructuredTerminalLogger
from src.infrastructure.data.adbench_repository import AdbenchDataRepository
from src.infrastructure.data.fold_preprocessor import SklearnFoldPreprocessor
from src.infrastructure.data.stratified_splitter import SklearnStratifiedSplitter
from src.infrastructure.models.adapter_factory import ModelAdapterFactory
from src.infrastructure.models.isolated_unit_runner import IsolatedUnitRunner
from src.infrastructure.models.storage_model_loader import StorageModelLoader
from src.infrastructure.persistence.experiment_result_store import FileExperimentResultStore
from src.infrastructure.persistence.progress_snapshot_store import JsonProgressSnapshotStore
from src.infrastructure.persistence.rq4_checkpoint_store import RQ4CheckpointStore
from src.infrastructure.reporting.rq4_figure_exporter import MatplotlibRQ4FigureExporter
from src.infrastructure.tracking.hardware_governor import HardwareGovernor
from src.infrastructure.tracking.hardware_telemetry_tracker import HardwareTelemetryTracker
from src.infrastructure.tracking.metric_evaluator import SklearnMetricEvaluator
from src.infrastructure.tracking.resource_tracker import PsutilResourceTracker
from src.shared_helpers.config_loader import load_experiment_bundle, load_yaml_file
from src.shared_helpers.dashboard_config_loader import load_dashboard_config


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for RQ4 efficiency and scalability execution."""
    parser = argparse.ArgumentParser(
        description="Run SFF-OD RQ4 Efficiency & Scalability Benchmark with OOM/timeout isolation."
    )
    parser.add_argument("--config-root", default="configs", help="Root configuration directory.")
    parser.add_argument(
        "--preset",
        default="experiment/paper_rq1_to_rq6.yaml",
        help="Experiment preset under configs/ (default: experiment/paper_rq1_to_rq6.yaml).",
    )
    parser.add_argument(
        "--run-name",
        default="rq4_scalability_donors",
        help="Preset run key (e.g. rq4_efficiency_19, rq4_efficiency_47, rq4_scalability_donors).",
    )
    parser.add_argument(
        "--mode",
        default=None,
        choices=["dataset_efficiency", "donors_ladder"],
        help="Override RQ4 execution mode.",
    )
    parser.add_argument("--scenario", default=None, help="Override scenario YAML.")
    parser.add_argument("--data-config", default=None, help="Override data pool YAML.")
    parser.add_argument("--model-configs", nargs="+", default=None, help="Override model group YAMLs.")
    parser.add_argument("--models", nargs="+", default=None, help="Filter specific model names.")
    parser.add_argument(
        "--evolution",
        default=None,
        choices=["sff_v1_2", "sff_od_v1_2", "sff_v2", "sff_od_v2", "sff_v2_2", "sff_od_v2_2", "all"],
        help="Inject SFF-OD evolution model(s).",
    )
    parser.add_argument("--datasets", nargs="+", default=None, help="Filter dataset stems for RQ4A.")
    parser.add_argument(
        "--sample-sizes",
        type=int,
        nargs="+",
        default=None,
        help="Override 11_donors sample-size ladder (e.g. 10000 25000 50000 ... 500000).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Override max_samples cap for RQ4A (>0), or 0 for full dataset.",
    )
    parser.add_argument("--n-splits", type=int, default=None, help="Override CV fold count (>=2).")
    parser.add_argument(
        "--timing-repeats",
        type=int,
        default=None,
        help="Timing repeats per fold (default: 5; 5x5=25 runs).",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=None,
        help="Untimed warmup runs per model & dataset/size (default: 1).",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Override stochastic seeds.")
    parser.add_argument("--scaler", default=None, help="Override preprocessing scaler.")
    parser.add_argument("--nu", type=float, default=None, help="Override quantile calibration nu.")
    parser.add_argument(
        "--fit-timeout-sec",
        type=float,
        default=None,
        help="Per-unit fit() timeout guard in seconds (0 disables).",
    )
    parser.add_argument(
        "--predict-timeout-sec",
        type=float,
        default=None,
        help="Per-unit decision_function() timeout guard in seconds (0 disables).",
    )
    parser.add_argument(
        "--no-skip-larger-on-failure",
        action="store_true",
        help="Continue attempting larger sample sizes even after OOM/TIMEOUT.",
    )
    parser.add_argument(
        "--isolate-subprocess",
        dest="isolate_subprocess",
        action="store_true",
        default=None,
        help="Force spawn subprocess isolation for every unit regardless of sample size.",
    )
    parser.add_argument(
        "--no-isolate-subprocess",
        dest="isolate_subprocess",
        action="store_false",
        help="Disable subprocess isolation (run all units in-process).",
    )
    parser.add_argument(
        "--isolate-min-samples",
        type=int,
        default=None,
        help="Sample threshold above which subprocess isolation activates (default: 1).",
    )
    parser.add_argument(
        "--model-threads",
        type=int,
        default=None,
        help="Threads per CPU model inside isolated worker (default: 1; ECOD/COPOD locked to 1).",
    )
    parser.add_argument(
        "--max-cpu-workers",
        type=int,
        default=None,
        help="Disjoint physical-core CPU workers for N <= parallel-max-samples (0 = auto).",
    )
    parser.add_argument(
        "--parallel-max-samples",
        type=int,
        default=None,
        help="Sample threshold above which CPU execution switches to strict W=1 serial (default: 25000).",
    )
    parser.add_argument(
        "--heap-drift-recycle-mb",
        type=float,
        default=None,
        help="Post-GC RSS drift threshold (MB) triggering persistent worker recycling (default: 64.0).",
    )
    parser.add_argument(
        "--skip-calibration",
        action="store_true",
        help="Skip startup serial-vs-parallel drift calibration when W > 1.",
    )
    parser.add_argument(
        "--no-concurrent-gpu-lane",
        action="store_true",
        help="Disable running deep GPU models concurrently alongside CPU workers.",
    )
    parser.add_argument(
        "--uncap-knfst",
        action="store_true",
        help="Remove KNFST max_train_size=3000 cap to test full O(N^2) kernel scaling.",
    )
    parser.add_argument(
        "--hardware",
        default=None,
        help="Hardware profile (auto, cpu_only, nvidia_cuda_6gb, nvidia_cuda_t4, ...).",
    )
    parser.add_argument(
        "--host-tag",
        default=None,
        help="Explicit host label (e.g. win_gtx1660s, gcp_t4_highram) stored on every unit.",
    )
    parser.add_argument(
        "--processors",
        type=int,
        default=None,
        help="Hardware worker count (0 = auto all host CPU cores).",
    )
    parser.add_argument("--max-hw-pct", type=float, default=90.0, help="Hardware governor ceiling %%.")
    parser.add_argument("--run-id", default=None, help="Explicit run_id folder under outputs/RQ4/.")
    parser.add_argument("--output-dir", default=None, help="Override root outputs directory.")
    parser.add_argument("--snapshot", default=None, help="Override Terminal 2 JSON snapshot path.")
    parser.add_argument("--log-dir", default=None, help="Override logs directory.")
    parser.add_argument("--no-figures", action="store_true", help="Skip rendering RQ4 PNG/PDF figures.")
    parser.add_argument("--no-archive", action="store_true", help="Skip archiving progress_state.json.")
    parser.add_argument("--fail-fast", action="store_true", help="Abort on first non-OOM/non-timeout failure.")
    parser.add_argument("--resume", action="store_true", help="Resume from JSONL checkpoint ledger.")
    parser.add_argument(
        "--retry-incomplete",
        action="store_true",
        help="With --resume, prune non-OK (FAILED/TIMEOUT/OOM/SKIPPED_AFTER_FAILURE) entries and re-run them.",
    )
    return parser


def _apply_cli_overrides(bundle: ExperimentBundle, args: argparse.Namespace) -> ExperimentBundle:
    models: dict[str, ModelSpec] = dict(bundle.models)
    if getattr(args, "evolution", None):
        evo_choice = str(args.evolution).lower().strip()
        configs_to_load: list[str] = []
        if evo_choice in ("sff_v1_2", "sff_od_v1_2"):
            configs_to_load.append("sff_od_v1_2.yaml")
        elif evo_choice in ("sff_v2", "sff_od_v2"):
            configs_to_load.append("sff_od_v2.yaml")
        elif evo_choice in ("sff_v2_2", "sff_od_v2_2"):
            configs_to_load.append("sff_od_v2_2.yaml")
        elif evo_choice == "all":
            configs_to_load.extend(["sff_od_v1_2.yaml", "sff_od_v2.yaml", "sff_od_v2_2.yaml"])

        for cfg_filename in configs_to_load:
            raw_evo = load_yaml_file(Path(args.config_root) / "model" / cfg_filename)
            group = str(raw_evo.get("group", cfg_filename.replace(".yaml", "")))
            for m_name, cfg in raw_evo.get("models", {}).items():
                models[m_name] = ModelSpec(
                    name=m_name,
                    group=group,
                    family=str(cfg["family"]),
                    adapter=str(cfg["adapter"]),
                    deterministic=bool(cfg.get("deterministic", True)),
                    device_policy=str(cfg.get("device_policy", "cpu")),
                    params=dict(cfg.get("params", {})),
                )

    if args.uncap_knfst and "KNFST" in models:
        k_spec = models["KNFST"]
        new_params = dict(k_spec.params)
        new_params["max_train_size"] = None
        models["KNFST"] = replace(k_spec, params=new_params)

    if args.models:
        missing = [m for m in args.models if m not in models]
        if missing:
            raise ValueError(
                f"Unknown model names in --models: {missing}. Available: {list(models.keys())}"
            )
        models = {m: models[m] for m in args.models}

    data_pool = bundle.data_pool
    if args.datasets:
        merged_pool = tuple(dict.fromkeys([*data_pool.datasets, *args.datasets]))
        data_pool = replace(
            data_pool,
            datasets=merged_pool,
            selected_datasets=tuple(args.datasets),
        )
    if args.max_samples is not None:
        resolved_cap = None if args.max_samples <= 0 else args.max_samples
        data_pool = replace(data_pool, max_samples=resolved_cap)
    if args.sample_sizes:
        data_pool = replace(data_pool, subset_sizes=tuple(sorted(int(s) for s in args.sample_sizes)))

    options = dict(bundle.scenario.options)
    if args.mode:
        options["rq4_mode"] = args.mode
    if args.sample_sizes:
        options["donors_subset_sizes"] = sorted(int(s) for s in args.sample_sizes)
    if args.timing_repeats is not None:
        options["timing_repeats"] = int(args.timing_repeats)
    if args.warmup_runs is not None:
        options["warmup_runs"] = int(args.warmup_runs)
    if args.fit_timeout_sec is not None:
        options["fit_timeout_sec"] = (
            None if args.fit_timeout_sec <= 0 else float(args.fit_timeout_sec)
        )
    if args.predict_timeout_sec is not None:
        options["predict_timeout_sec"] = (
            None if args.predict_timeout_sec <= 0 else float(args.predict_timeout_sec)
        )
    if args.no_skip_larger_on_failure:
        options["skip_larger_on_failure"] = False
    if args.isolate_min_samples is not None:
        options["isolate_subprocess_min_samples"] = int(args.isolate_min_samples)
    if getattr(args, "model_threads", None) is not None:
        options["model_threads"] = max(1, int(args.model_threads))
    if getattr(args, "max_cpu_workers", None) is not None:
        options["max_cpu_workers"] = max(0, int(args.max_cpu_workers))
    elif getattr(args, "processors", None) is not None and int(args.processors) == 1:
        options["max_cpu_workers"] = 1
    if getattr(args, "parallel_max_samples", None) is not None:
        options["parallel_max_samples"] = max(1, int(args.parallel_max_samples))
    if getattr(args, "heap_drift_recycle_mb", None) is not None:
        options["heap_drift_recycle_mb"] = max(0.0, float(args.heap_drift_recycle_mb))
    if getattr(args, "skip_calibration", False):
        options["calibrate_parallel"] = False
    if getattr(args, "no_concurrent_gpu_lane", False):
        options["concurrent_gpu_lane"] = False

    scenario = replace(bundle.scenario, options=options)

    preprocessing = bundle.protocol.preprocessing
    if args.scaler is not None:
        avail = tuple(dict.fromkeys([*preprocessing.available_scalers, args.scaler]))
        preprocessing = replace(preprocessing, scaler=args.scaler, available_scalers=avail)

    protocol = replace(
        bundle.protocol,
        n_splits=args.n_splits if args.n_splits is not None else bundle.protocol.n_splits,
        timing_repeats=(
            args.timing_repeats
            if args.timing_repeats is not None
            else int(options.get("timing_repeats", bundle.protocol.timing_repeats))
        ),
        calibration_nu=args.nu if args.nu is not None else bundle.protocol.calibration_nu,
        stochastic_seeds=(
            tuple(args.seeds) if args.seeds is not None else bundle.protocol.stochastic_seeds
        ),
        preprocessing=preprocessing,
    )

    paths = bundle.paths
    if args.output_dir is not None:
        paths = replace(paths, outputs_experiments_dir=args.output_dir)

    hardware = bundle.hardware
    if getattr(args, "processors", None) is not None:
        proc_val = int(args.processors)
        resolved_workers = (os.cpu_count() or 1) if proc_val <= 0 else proc_val
        hardware = replace(hardware, num_workers=resolved_workers)
    if getattr(args, "max_hw_pct", None) is not None:
        hardware = replace(hardware, max_hardware_usage_pct=float(args.max_hw_pct))

    return replace(
        bundle,
        protocol=protocol,
        paths=paths,
        hardware=hardware,
        data_pool=data_pool,
        models=models,
        scenario=scenario,
    )


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments, wire RQ4 Clean Architecture components, and execute."""
    args = build_parser().parse_args(argv)
    bundle = load_experiment_bundle(
        config_root=args.config_root,
        preset_config=args.preset,
        run_name=args.run_name,
        data_config=args.data_config,
        model_configs=args.model_configs,
        scenario_config=args.scenario,
        hardware_profile=args.hardware,
    )
    bundle = _apply_cli_overrides(bundle, args)

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    logs_dir = Path(args.log_dir) if args.log_dir else Path(bundle.paths.logs_dir)
    log_path = logs_dir / f"rq4_{run_id}.log"
    snapshot_path = (
        Path(args.snapshot)
        if args.snapshot
        else logs_dir / bundle.monitoring.progress_state_filename
    )

    rq4_mode = RQ4ScalabilityUseCase.resolve_rq4_mode(bundle)
    sample_sizes = (
        RQ4ScalabilityUseCase.resolve_sample_sizes(bundle)
        if rq4_mode == "donors_ladder"
        else ()
    )
    timing_repeats = int(bundle.scenario.options.get("timing_repeats", bundle.protocol.timing_repeats))

    setup = build_setup_summary_from_experiment(bundle, run_id=run_id, log_path=str(log_path))
    rq_output_root = str(
        Path(bundle.paths.outputs_experiments_dir) / bundle.scenario.rq_id / run_id
    )
    setup = replace(setup, output_dir=rq_output_root)

    model_totals = compute_rq4_model_unit_totals(
        bundle.models,
        rq4_mode=rq4_mode,
        n_datasets=len(bundle.data_pool.active_datasets()),
        sample_sizes=sample_sizes,
        n_splits=bundle.protocol.n_splits,
        timing_repeats=timing_repeats,
    )

    logger = StructuredTerminalLogger(log_file_path=log_path)
    snapshot_store = JsonProgressSnapshotStore(snapshot_path)
    monitor = TwoChannelProgressMonitor(
        logger=logger,
        snapshot_store=snapshot_store,
        archive_on_finish=not args.no_archive,
    )
    dash_cfg = load_dashboard_config()
    tracker = ProgressTracker(
        setup=setup,
        monitor=monitor,
        model_total_units=model_totals,
        ranking_metric=dash_cfg.comparison_panel.ranking_metric,
    )

    hw_tracker = HardwareTelemetryTracker(
        ram_limit_pct=bundle.hardware.max_hardware_usage_pct,
        thermal_limit_c=bundle.hardware.gpu_thermal_hard_limit_c,
        gpu_thermal_limit_c=bundle.hardware.gpu_thermal_hard_limit_c,
        vram_limit_pct=bundle.hardware.max_hardware_usage_pct,
    )
    governor = HardwareGovernor(profile=bundle.hardware, telemetry_tracker=hw_tracker)
    governor.apply_process_caps()

    model_factory = ModelAdapterFactory(StorageModelLoader(models_dir=bundle.paths.models_dir))
    resource_tracker = PsutilResourceTracker(run_gc=True)
    metric_evaluator = SklearnMetricEvaluator()
    unit_runner = IsolatedUnitRunner(
        model_factory=model_factory,
        resource_tracker=resource_tracker,
        metric_evaluator=metric_evaluator,
        repo_root=_REPO_ROOT,
    )
    checkpoint_store = RQ4CheckpointStore(checkpoints_dir=Path(rq_output_root) / "checkpoints")

    use_case = RQ4ScalabilityUseCase(
        data_repository=AdbenchDataRepository(data_root=bundle.paths.data_root),
        cv_splitter=SklearnStratifiedSplitter(),
        preprocessor=SklearnFoldPreprocessor(),
        unit_runner=unit_runner,
        result_store=FileExperimentResultStore(),
        reporting=None if args.no_figures else MatplotlibRQ4FigureExporter(),
        hardware_tracker=hw_tracker,
        governor=governor,
        checkpoint_store=checkpoint_store,
        resume=args.resume,
        retry_incomplete=args.retry_incomplete,
    )

    try:
        summary = use_case.execute(
            bundle,
            run_id=run_id,
            host_tag=args.host_tag,
            tracker=tracker,
            render_figures=not args.no_figures,
            fail_fast=args.fail_fast,
            force_subprocess=args.isolate_subprocess,
        )
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"[RQ4] Error during execution: {exc}", file=sys.stderr)
        return 1

    print(
        f"[RQ4] Done run_id={summary.run_id} | mode={summary.rq4_mode} "
        f"| ok={summary.succeeded_units}/{summary.total_units} "
        f"| oom={summary.oom_units} timeout={summary.timeout_units} "
        f"skipped={summary.skipped_units} failed={summary.failed_units} "
        f"| output={summary.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

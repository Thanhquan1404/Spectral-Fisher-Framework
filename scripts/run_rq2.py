"""Terminal 1 CLI runner for RQ2 Robustness Benchmark with live Terminal 2 observability.

Composes YAML configuration presets/overrides from configs/, wires Clean Architecture
Infrastructure adapters and /models definitions into RQ2RobustnessUseCase, streams
structured color logs (Channel 1), and publishes live ProgressState snapshots (Channel 2).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.application.scenarios.rq2_robustness import RQ2RobustnessUseCase
from src.application.services.fold_preparation import compute_rq2_model_unit_totals
from src.application.services.progress_tracker import (
    ProgressTracker,
    build_setup_summary_from_experiment,
)
from src.domain.entities.experiment_config import ExperimentBundle, ModelSpec
from src.external.logging.progress_monitor import TwoChannelProgressMonitor
from src.external.logging.structured_logger import StructuredTerminalLogger
from src.infrastructure.data.adbench_repository import AdbenchDataRepository
from src.infrastructure.data.fold_preprocessor import SklearnFoldPreprocessor
from src.infrastructure.data.noise_injector import AdbenchNoiseInjector
from src.infrastructure.data.stratified_splitter import SklearnStratifiedSplitter
from src.infrastructure.models.adapter_factory import ModelAdapterFactory
from src.infrastructure.models.batched_gpu_deep_runner import BatchedGpuDeepRunner
from src.infrastructure.models.storage_model_loader import StorageModelLoader
from src.infrastructure.persistence.experiment_result_store import FileExperimentResultStore
from src.infrastructure.persistence.progress_snapshot_store import JsonProgressSnapshotStore
from src.infrastructure.persistence.rq2_checkpoint_store import RQ2CheckpointStore
from src.infrastructure.reporting.rq2_figure_exporter import MatplotlibRQ2FigureExporter
from src.infrastructure.tracking.hardware_governor import HardwareGovernor
from src.infrastructure.tracking.hardware_telemetry_tracker import HardwareTelemetryTracker
from src.infrastructure.tracking.metric_evaluator import SklearnMetricEvaluator
from src.infrastructure.tracking.resource_tracker import PsutilResourceTracker
from src.infrastructure.tracking.statistical_analyzer import ScipyStatisticalAnalyzer
from src.shared_helpers.config_loader import load_experiment_bundle, load_yaml_file
from src.shared_helpers.dashboard_config_loader import load_dashboard_config


def build_parser() -> argparse.ArgumentParser:
    """Create argument parser supporting clean preset and modular override execution modes."""
    parser = argparse.ArgumentParser(
        description="Run SFF-OD RQ2 Robustness & Contamination Benchmark with live observability."
    )
    parser.add_argument(
        "--config-root",
        default="configs",
        help="Root configuration directory (default: configs).",
    )
    parser.add_argument(
        "--preset",
        default="experiment/paper_rq1_to_rq6.yaml",
        help="Experiment preset under configs/ (default: experiment/paper_rq1_to_rq6.yaml).",
    )
    parser.add_argument(
        "--run-name",
        default="rq2_selected_19",
        help="Run key inside a multi-run preset (default: rq2_robustness).",
    )
    parser.add_argument(
        "--stressor",
        default=None,
        choices=["irrelevant_features", "duplicate_features", "duplicated_anomalies", "label_contamination"],
        help="Filter execution strictly to one stressor (default: run all enabled stressors sequentially).",
    )
    parser.add_argument(
        "--noise-levels",
        nargs="+",
        type=float,
        default=None,
        help="Override noise levels/ratios/factors for active stressor(s) (e.g. 0.0 0.10 0.50 or 1 2 4).",
    )
    parser.add_argument(
        "--scenario",
        default=None,
        help="Override scenario YAML relative to config-root (e.g. scenario/rq2_robustness.yaml).",
    )
    parser.add_argument(
        "--data-config",
        default=None,
        help="Override data pool YAML (e.g. adbench/classical_selected_19.yaml).",
    )
    parser.add_argument(
        "--model-configs",
        nargs="+",
        default=None,
        help="Override list of model group YAMLs (e.g. model/sff_od.yaml model/spectral_baselines.yaml).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Filter to specific configured model names (e.g. SFF_OD DVM_AD KNFST).",
    )
    parser.add_argument(
        "--evolution",
        default=None,
        choices=["sff_v1_2", "sff_od_v1_2", "sff_v2", "sff_od_v2", "sff_v2_2", "sff_od_v2_2", "all"],
        help="Inject SFF-OD evolution model into the benchmark roster ('sff_v1_2', 'sff_v2', 'sff_v2_2', or 'all').",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Filter to specific dataset stems (e.g. 2_annthyroid 14_glass).",
    )
    parser.add_argument(
        "--hardware",
        default=None,
        help="Override hardware profile (auto, cpu_dev, mac_m4_mps, rtx3090_cuda).",
    )
    parser.add_argument(
        "--scaler",
        default=None,
        help="Override preprocessing scaler (e.g. StandardScaler, RobustScaler, MinMaxScaler).",
    )
    parser.add_argument(
        "--nu",
        type=float,
        default=None,
        help="Override quantile calibration parameter nu strictly in (0, 1) (default from config: 0.1).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Override stochastic seed list (e.g. 42 43 44).",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=None,
        help="Override stratified CV fold count (>= 2).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Cap samples per dataset (>0), or 0 to disable cap and use full datasets.",
    )
    parser.add_argument(
        "--processors",
        type=int,
        default=None,
        choices=[1, 2, 3, 4],
        help="Override hardware processor count (1, 2, 3, or 4 workers).",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Explicit run_time_id folder name under outputs/RQ2/ (default: UTC YYYYMMDD_HHMMSS).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override root outputs directory (defaults to paths.outputs_experiments_dir).",
    )
    parser.add_argument(
        "--snapshot",
        default=None,
        help="Override live JSON snapshot path for Terminal 2 dashboard.",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Override directory for plain-text .log output (defaults to paths.logs_dir).",
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip rendering degradation curves & high-stress CD diagrams.",
    )
    parser.add_argument(
        "--no-archive",
        action="store_true",
        help="Skip archiving progress_state.json inside outputs/RQ2/.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Abort immediately on first unit failure instead of logging FAIL and continuing.",
    )
    parser.add_argument(
        "--max-hw-pct",
        type=float,
        default=90.0,
        help="Enforce hardware governor ceiling percentage across RAM, VRAM, and CPU (default: 90.0).",
    )
    parser.add_argument(
        "--max-batched-models",
        type=int,
        default=25,
        help="Maximum parallel models batched simultaneously along leading dimension on CUDA (default: 25).",
    )
    parser.add_argument(
        "--no-cuda-graphs",
        action="store_true",
        help="Disable CUDAGraph capture and replay, running eager batched steps instead.",
    )
    parser.add_argument(
        "--no-fit-reuse",
        action="store_true",
        help="Disable fit-once reuse for duplicate_features stressor.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume execution from existing incremental JSONL checkpoint ledger if available.",
    )
    parser.add_argument(
        "--order",
        default="default",
        choices=["default", "sjf"],
        help="Dataset execution order: 'sjf' (Shortest-Job-First by sample count N) or 'default' (pool manifest order).",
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
            evo_config_path = Path(args.config_root) / "model" / cfg_filename
            raw_evo = load_yaml_file(evo_config_path)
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

    if getattr(args, "order", "default") == "sjf":
        def _get_dataset_size(name: str) -> int:
            p = Path(bundle.paths.data_root) / data_pool.subdir / f"{name}.npz"
            if p.exists():
                try:
                    import numpy as np
                    with np.load(p, mmap_mode="r") as arr:
                        return int(arr["X"].shape[0])
                except Exception:
                    pass
            return 9999999

        sorted_datasets = tuple(sorted(data_pool.datasets, key=_get_dataset_size))
        sorted_selected = tuple(sorted(data_pool.selected_datasets, key=_get_dataset_size)) if data_pool.selected_datasets else ()
        data_pool = replace(data_pool, datasets=sorted_datasets, selected_datasets=sorted_selected)

    preprocessing = bundle.protocol.preprocessing
    if args.scaler is not None:
        avail = tuple(dict.fromkeys([*preprocessing.available_scalers, args.scaler]))
        preprocessing = replace(
            preprocessing,
            scaler=args.scaler,
            available_scalers=avail,
        )

    protocol = replace(
        bundle.protocol,
        n_splits=args.n_splits if args.n_splits is not None else bundle.protocol.n_splits,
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
        hardware = replace(hardware, num_workers=int(args.processors))
    if getattr(args, "max_hw_pct", None) is not None:
        hardware = replace(hardware, max_hardware_usage_pct=float(args.max_hw_pct))
    if getattr(args, "max_batched_models", None) is not None:
        hardware = replace(hardware, max_batched_models=int(args.max_batched_models))
    if getattr(args, "no_cuda_graphs", False):
        hardware = replace(hardware, use_cuda_graphs=False)

    # Stressor overrides
    scenario = bundle.scenario
    if args.noise_levels:
        stressors = dict(scenario.stressors)
        target_stressor = args.stressor or list(stressors.keys())[0]
        if target_stressor in stressors:
            updated_st = dict(stressors[target_stressor])
            if "ratios" in updated_st:
                updated_st["ratios"] = [float(x) for x in args.noise_levels]
            elif "factors" in updated_st:
                updated_st["factors"] = [int(x) for x in args.noise_levels]
            stressors[target_stressor] = updated_st
            scenario = replace(scenario, stressors=stressors)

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
    """Parse CLI arguments, build RQ2 dependencies, execute benchmark, and return exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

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
    log_path = logs_dir / f"rq2_{run_id}.log"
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
    rq_output_root = str(
        Path(bundle.paths.outputs_experiments_dir) / bundle.scenario.rq_id / run_id
    )
    setup = replace(setup, output_dir=rq_output_root)

    active_datasets = bundle.data_pool.active_datasets()
    model_totals = compute_rq2_model_unit_totals(
        bundle.models,
        len(active_datasets),
        bundle.protocol,
        bundle.scenario.stressors,
        selected_stressor=args.stressor,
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

    batched_runner = (
        BatchedGpuDeepRunner(
            device=bundle.hardware.device,
            use_cuda_graphs=bundle.hardware.use_cuda_graphs,
            max_batched_models=bundle.hardware.max_batched_models,
        )
        if "cuda" in bundle.hardware.device
        else None
    )

    checkpoints_dir = Path(rq_output_root) / "checkpoints"
    checkpoint_store = RQ2CheckpointStore(checkpoints_dir=checkpoints_dir)

    use_case = RQ2RobustnessUseCase(
        data_repository=AdbenchDataRepository(data_root=bundle.paths.data_root),
        cv_splitter=SklearnStratifiedSplitter(),
        preprocessor=SklearnFoldPreprocessor(),
        noise_injector=AdbenchNoiseInjector(),
        model_factory=ModelAdapterFactory(
            StorageModelLoader(models_dir=bundle.paths.models_dir)
        ),
        resource_tracker=PsutilResourceTracker(),
        metric_evaluator=SklearnMetricEvaluator(),
        statistical_tester=ScipyStatisticalAnalyzer(),
        result_store=FileExperimentResultStore(),
        reporting=None if args.no_figures else MatplotlibRQ2FigureExporter(),
        hardware_tracker=hw_tracker,
        governor=governor,
        batched_runner=batched_runner,
        checkpoint_store=checkpoint_store,
        use_fit_reuse=not args.no_fit_reuse,
        resume=args.resume,
    )

    try:
        summary = use_case.execute(
            bundle,
            run_id=run_id,
            tracker=tracker,
            render_figures=not args.no_figures,
            fail_fast=args.fail_fast,
            selected_stressor=args.stressor,
        )
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"[RQ2] Error during execution: {exc}", file=sys.stderr)
        return 1

    print(
        f"[RQ2] Done run_id={summary.run_id} | stressors={list(summary.stressors)} "
        f"| succeeded={summary.succeeded_units}/{summary.total_units} "
        f"| failed={summary.failed_units} | output={summary.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

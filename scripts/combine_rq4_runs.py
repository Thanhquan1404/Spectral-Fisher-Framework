"""Combine RQ4A and/or RQ4B runs across multiple hosts (e.g. Windows 1660 Super + GCP T4 High-RAM)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.application.services.rq4_aggregation import (
    aggregate_rq4_efficiency_summaries,
    aggregate_rq4_scale_summaries,
    compute_cross_host_calibrations,
    compute_rq4_scaling_exponents,
)
from src.domain.entities.experiment_results import (
    EvaluationMetrics,
    RQ4UnitResult,
    UnitResourceMetrics,
)
from src.infrastructure.persistence.experiment_result_store import FileExperimentResultStore
from src.infrastructure.persistence.rq4_checkpoint_store import (
    RQ4CheckpointStore,
    RQ4UnitKey,
    make_rq4_unit_key,
)
from src.infrastructure.reporting.rq4_figure_exporter import MatplotlibRQ4FigureExporter


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def _opt_float(row: Any, key: str) -> float | None:
    val = row.get(key)
    if val is None or pd.isna(val) or str(val).strip() == "":
        return None
    return float(val)


def _opt_int(row: Any, key: str) -> int | None:
    val = row.get(key)
    if val is None or pd.isna(val) or str(val).strip() == "":
        return None
    return int(float(val))


def _load_rq4_units_from_csv(csv_path: Path) -> list[RQ4UnitResult]:
    df = pd.read_csv(csv_path)
    if df.empty:
        return []
    units: list[RQ4UnitResult] = []
    for _, row in df.iterrows():
        status = str(row["status"])
        metrics = None
        if status == "OK" and pd.notna(row.get("accuracy")):
            metrics = EvaluationMetrics(
                aucroc=_opt_float(row, "aucroc"),
                aucpr=_opt_float(row, "aucpr"),
                accuracy=float(row["accuracy"]),
                mcc=float(row["mcc"]),
                f1=float(row["f1"]),
                precision=float(row["precision"]),
                recall=float(row["recall"]),
            )
        resources = None
        if status == "OK" and pd.notna(row.get("time_total")):
            resources = UnitResourceMetrics(
                time_train=float(row.get("time_train", 0.0)),
                time_test=float(row.get("time_test", 0.0)),
                time_total=float(row.get("time_total", 0.0)),
                peak_memory_mb=float(row.get("peak_memory_mb", 0.0)),
                memory_delta_mb=float(row.get("memory_delta_mb", 0.0)),
                peak_memory_delta_mb=_opt_float(row, "peak_memory_delta_mb"),
                peak_vram_mb=_opt_float(row, "peak_vram_mb"),
                train_throughput_sps=_opt_float(row, "train_throughput_sps"),
                test_throughput_sps=_opt_float(row, "test_throughput_sps"),
                baseline_rss_mb=_opt_float(row, "baseline_rss_mb"),
                load_time_sec=_opt_float(row, "load_time_sec"),
                load_peak_rss_mb=_opt_float(row, "load_peak_rss_mb"),
                load_memory_delta_mb=_opt_float(row, "load_memory_delta_mb"),
                fit_peak_rss_mb=_opt_float(row, "fit_peak_rss_mb"),
                fit_memory_delta_mb=_opt_float(row, "fit_memory_delta_mb"),
                fit_peak_memory_delta_mb=_opt_float(row, "fit_peak_memory_delta_mb"),
                fit_peak_vram_mb=_opt_float(row, "fit_peak_vram_mb"),
                predict_peak_rss_mb=_opt_float(row, "predict_peak_rss_mb"),
                predict_memory_delta_mb=_opt_float(row, "predict_memory_delta_mb"),
                predict_peak_memory_delta_mb=_opt_float(row, "predict_peak_memory_delta_mb"),
                predict_peak_vram_mb=_opt_float(row, "predict_peak_vram_mb"),
                worker_core_id=_opt_int(row, "worker_core_id"),
                model_threads=_opt_int(row, "model_threads"),
                concurrent_workers=_opt_int(row, "concurrent_workers"),
            )
        units.append(
            RQ4UnitResult(
                run_id=str(row["run_id"]),
                rq4_mode=str(row["rq4_mode"]),
                dataset_name=str(row["dataset"]),
                sample_size=int(row["sample_size"]),
                n_train_samples=int(row.get("n_train_samples", 0)),
                n_test_samples=int(row.get("n_test_samples", 0)),
                n_features=int(row.get("n_features", 0)),
                model_name=str(row["model"]),
                model_family=str(row.get("model_family", "")),
                deterministic=_parse_bool(row.get("deterministic", False)),
                fold_index=int(row["kfold"]),
                repeat_index=int(row.get("repeat_index", 1)),
                seed=int(row["seed"]),
                host_tag=str(row.get("host_tag", "default")),
                execution_device=str(row.get("execution_device", "cpu")),
                threshold=_opt_float(row, "threshold"),
                metrics=metrics,
                resources=resources,
                status=status,
                error_message=str(row["error_message"]) if pd.notna(row.get("error_message")) and str(row.get("error_message")).strip() else None,
            )
        )
    return units


def _load_run_metadata(run_dir: Path) -> dict[str, Any]:
    meta_path = run_dir / "run_metadata.json"
    if meta_path.is_file():
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def _load_units_from_run(run_dir: Path, expected_mode: str | None = None) -> list[RQ4UnitResult]:
    units: list[RQ4UnitResult] = []
    folds_dir = run_dir / "folds"
    if folds_dir.is_dir():
        for csv_path in sorted(folds_dir.glob("*.csv")):
            units.extend(_load_rq4_units_from_csv(csv_path))

    if not units:
        ckpt_dir = run_dir / "checkpoints"
        if ckpt_dir.is_dir():
            store = RQ4CheckpointStore(ckpt_dir)
            modes = (
                (expected_mode,)
                if expected_mode
                else ("dataset_efficiency", "donors_ladder")
            )
            for mode in modes:
                units.extend(store.load_completed_units(mode).values())

    if expected_mode is not None:
        units = [u for u in units if u.rq4_mode == expected_mode]
    return units


def _merge_shard_group(
    run_dirs: Sequence[Path],
    rq4_mode: str,
) -> tuple[list[RQ4UnitResult], list[RQ4UnitResult], dict[str, Any]]:
    """Load, record raw cross-host units, and deduplicate by canonical key (first valid host wins)."""
    raw_all: list[RQ4UnitResult] = []
    by_key: dict[RQ4UnitKey, RQ4UnitResult] = {}
    merged_hosts: dict[str, dict[str, Any]] = {}
    model_hosts: dict[str, str] = {}
    source_runs: list[str] = []
    n_splits_vals: list[int] = []
    repeats_vals: list[int] = []
    warmup_vals: list[int] = []
    fit_timeouts: list[float] = []
    predict_timeouts: list[float] = []
    execution_policies: dict[str, Any] = {}
    parallel_calibrations: dict[str, Any] = {}

    for r_dir in run_dirs:
        r_path = Path(r_dir)
        loaded = _load_units_from_run(r_path, expected_mode=rq4_mode)
        if not loaded:
            continue
        source_runs.append(str(r_path))
        meta = _load_run_metadata(r_path)
        for h_tag, hw in meta.get("hosts", {}).items():
            merged_hosts[h_tag] = hw
        if not meta.get("hosts") and meta.get("hardware_details"):
            merged_hosts[str(meta.get("host_tag", "default"))] = meta["hardware_details"]
        if meta.get("n_splits"):
            n_splits_vals.append(int(meta["n_splits"]))
        if meta.get("timing_repeats"):
            repeats_vals.append(int(meta["timing_repeats"]))
        if meta.get("warmup_runs") is not None:
            warmup_vals.append(int(meta["warmup_runs"]))
        if meta.get("fit_timeout_sec") is not None:
            fit_timeouts.append(float(meta["fit_timeout_sec"]))
        if meta.get("predict_timeout_sec") is not None:
            predict_timeouts.append(float(meta["predict_timeout_sec"]))
        h_label = str(meta.get("host_tag", r_path.name))
        if isinstance(meta.get("execution_policy"), dict):
            execution_policies[h_label] = meta["execution_policy"]
        if isinstance(meta.get("parallel_calibration"), dict):
            parallel_calibrations[h_label] = meta["parallel_calibration"]

        for unit in loaded:
            raw_all.append(unit)
            key = make_rq4_unit_key(unit)
            existing = by_key.get(key)
            if existing is None or (existing.status != "OK" and unit.status == "OK"):
                by_key[key] = unit
                model_hosts[unit.model_name] = unit.host_tag

    dedup_units = list(by_key.values())
    for u in dedup_units:
        model_hosts.setdefault(u.model_name, u.host_tag)

    merged_meta: dict[str, Any] = {
        "rq_id": "RQ4",
        "rq4_mode": rq4_mode,
        "source_runs": source_runs,
        "hosts": merged_hosts,
        "model_hosts": model_hosts,
        "n_splits": max(n_splits_vals) if n_splits_vals else 5,
        "timing_repeats": max(repeats_vals) if repeats_vals else 5,
        "warmup_runs": max(warmup_vals) if warmup_vals else 1,
        "fit_timeout_sec": max(fit_timeouts) if fit_timeouts else None,
        "predict_timeout_sec": max(predict_timeouts) if predict_timeouts else None,
        "execution_policies": execution_policies,
        "parallel_calibrations": parallel_calibrations,
        "models": sorted({u.model_name for u in dedup_units}),
        "datasets": sorted({u.dataset_name for u in dedup_units}),
    }
    return dedup_units, raw_all, merged_meta


def combine_rq4_runs(
    *,
    output_dir: Path,
    rq4a_runs: Sequence[Path] = (),
    rq4b_runs: Sequence[Path] = (),
    reference_model: str = "SFF_OD",
    render_figures: bool = True,
) -> dict[str, Any]:
    """Combine multi-host RQ4A and/or RQ4B shards, compute calibrations/exponents, and export figures."""
    if not rq4a_runs and not rq4b_runs:
        raise ValueError("Provide at least one directory via --rq4a-runs or --rq4b-runs.")

    output_dir.mkdir(parents=True, exist_ok=True)
    store = FileExperimentResultStore()
    exporter = MatplotlibRQ4FigureExporter()
    artifacts: dict[str, str] = {}

    rq4a_eff = ()
    rq4a_scale = ()
    rq4b_scale = ()
    rq4b_exp = ()
    all_raw_units: list[RQ4UnitResult] = []
    combined_hosts: dict[str, dict[str, Any]] = {}
    combined_model_hosts: dict[str, str] = {}

    if rq4a_runs:
        units_a, raw_a, meta_a = _merge_shard_group(rq4a_runs, "dataset_efficiency")
        if units_a:
            all_raw_units.extend(raw_a)
            combined_hosts.update(meta_a.get("hosts", {}))
            combined_model_hosts.update(meta_a.get("model_hosts", {}))
            rq4a_scale = aggregate_rq4_scale_summaries(units_a)
            rq4a_eff = aggregate_rq4_efficiency_summaries(rq4a_scale, reference_model=reference_model)
            cals_a = compute_cross_host_calibrations(raw_a)
            sub_dir_a = output_dir / "rq4a_efficiency"
            saved_a = store.save_rq4_results(
                run_dir=str(sub_dir_a),
                rq4_mode="dataset_efficiency",
                setup_metadata=meta_a,
                unit_results=units_a,
                scale_summaries=rq4a_scale,
                efficiency_summaries=rq4a_eff,
                cross_host_calibrations=cals_a,
            )
            artifacts.update({f"rq4a_{k}": v for k, v in saved_a.items()})
            if render_figures:
                figs_a = exporter.render_rq4_figures(
                    figures_dir=str(sub_dir_a / "statistic" / "figures"),
                    rq4_mode="dataset_efficiency",
                    scale_summaries=rq4a_scale,
                    efficiency_summaries=rq4a_eff,
                )
                artifacts.update({f"rq4a_{k}": v for k, v in figs_a.items()})

    if rq4b_runs:
        units_b, raw_b, meta_b = _merge_shard_group(rq4b_runs, "donors_ladder")
        if units_b:
            all_raw_units.extend(raw_b)
            combined_hosts.update(meta_b.get("hosts", {}))
            combined_model_hosts.update(meta_b.get("model_hosts", {}))
            rq4b_scale = aggregate_rq4_scale_summaries(units_b)
            rq4b_exp = compute_rq4_scaling_exponents(rq4b_scale)
            cals_b = compute_cross_host_calibrations(raw_b)
            sub_dir_b = output_dir / "rq4b_scalability"
            saved_b = store.save_rq4_results(
                run_dir=str(sub_dir_b),
                rq4_mode="donors_ladder",
                setup_metadata=meta_b,
                unit_results=units_b,
                scale_summaries=rq4b_scale,
                scaling_exponents=rq4b_exp,
                cross_host_calibrations=cals_b,
            )
            artifacts.update({f"rq4b_{k}": v for k, v in saved_b.items()})
            if render_figures:
                figs_b = exporter.render_rq4_figures(
                    figures_dir=str(sub_dir_b / "statistic" / "figures"),
                    rq4_mode="donors_ladder",
                    scale_summaries=rq4b_scale,
                    scaling_exponents=rq4b_exp,
                )
                artifacts.update({f"rq4b_{k}": v for k, v in figs_b.items()})

    if not all_raw_units:
        raise ValueError("No valid RQ4 units found across provided run directories.")

    # Unified combined figure gallery at output_dir/figures
    if render_figures:
        if rq4a_scale and rq4b_scale:
            unified_mode = "combined"
        elif rq4a_scale:
            unified_mode = "dataset_efficiency"
        else:
            unified_mode = "donors_ladder"
        unified_figs = exporter.render_rq4_figures(
            figures_dir=str(output_dir / "figures"),
            rq4_mode=unified_mode,
            scale_summaries=tuple(rq4b_scale) + tuple(rq4a_scale),
            efficiency_summaries=rq4a_eff,
            scaling_exponents=rq4b_exp,
        )
        artifacts.update({f"unified_{k}": v for k, v in unified_figs.items()})

    if len(combined_hosts) > 1:
        print(
            f"[combine_rq4] Multi-host merge detected: hosts={sorted(combined_hosts.keys())}. "
            "Environment disclosure and cross-host calibration generated."
        )

    return {
        "output_dir": str(output_dir),
        "hosts": sorted(combined_hosts.keys()),
        "rq4a_models": len(rq4a_eff),
        "rq4b_summaries": len(rq4b_scale),
        "artifacts": artifacts,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Combine multi-host RQ4A and RQ4B runs, generate calibration, summary tables, and figures."
    )
    parser.add_argument(
        "--rq4a-runs",
        nargs="+",
        default=[],
        help="Source RQ4A (dataset_efficiency) run directories (first host wins on anchor duplicates).",
    )
    parser.add_argument(
        "--rq4b-runs",
        nargs="+",
        default=[],
        help="Source RQ4B (donors_ladder) run directories (first host wins on anchor duplicates).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Target output directory (default: outputs/RQ4/<run-id>).",
    )
    parser.add_argument(
        "--run-id",
        default="combined",
        help="Combined folder name under outputs/RQ4/ when --output-dir is omitted.",
    )
    parser.add_argument("--reference-model", default="SFF_OD", help="Reference model (default: SFF_OD).")
    parser.add_argument("--no-figures", action="store_true", help="Skip rendering figures.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else Path("outputs") / "RQ4" / args.run_id
    )
    res = combine_rq4_runs(
        output_dir=out_dir,
        rq4a_runs=[Path(p) for p in args.rq4a_runs],
        rq4b_runs=[Path(p) for p in args.rq4b_runs],
        reference_model=args.reference_model,
        render_figures=not args.no_figures,
    )
    print(
        f"[combine_rq4] Done -> {res['output_dir']} | hosts={res['hosts']} "
        f"| rq4a_models={res['rq4a_models']} | rq4b_points={res['rq4b_summaries']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

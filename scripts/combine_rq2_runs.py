"""Combine RQ2 experimental results across multiple runs for all discovered stressors.

Reads per-model fold CSVs from multiple RQ2 run directories (either parent run
directories containing ``<stressor>/folds/`` or direct stressor directories
containing ``folds/``), automatically discovers all stressors present, deduplicates
unit records without mutating any source directory, and writes unified fold CSVs,
noise-level summaries, relative degradation tables, high-stress statistical tests,
and publication figures per stressor under ``<output_dir>/<stressor>/``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import math
from pathlib import Path
import sys
from typing import Any

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.application.services.fold_preparation import (
    aggregate_rq2_noise_summaries,
    aggregate_total_summaries,
    compute_rq2_degradation_summaries,
    normalize_stat_metric_names,
)
from src.domain.entities.experiment_results import (
    EvaluationMetrics,
    RQ1UnitResult,
    RQ2UnitResult,
    UnitResourceMetrics,
)
from src.infrastructure.persistence.experiment_result_store import FileExperimentResultStore
from src.infrastructure.reporting.rq2_figure_exporter import MatplotlibRQ2FigureExporter
from src.infrastructure.tracking.statistical_analyzer import ScipyStatisticalAnalyzer


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def _resolve_stressor_dir(run_dir: Path, stressor: str) -> Path:
    """Resolve either a direct stressor folder or a parent RQ2 run folder."""
    if (run_dir / "folds").is_dir():
        return run_dir
    nested = run_dir / stressor
    if (nested / "folds").is_dir():
        return nested
    raise FileNotFoundError(
        f"Could not locate folds/ directory under '{run_dir}' or '{nested}'."
    )


def _discover_stressors(run_dirs: Sequence[Path]) -> list[str]:
    """Discover all RQ2 stressor names present across parent or direct run directories."""
    found: set[str] = set()
    for raw_dir in run_dirs:
        run_dir = Path(raw_dir)
        if not run_dir.is_dir():
            continue
        if (run_dir / "folds").is_dir():
            for csv_file in sorted((run_dir / "folds").glob("*.csv")):
                try:
                    df = pd.read_csv(csv_file, usecols=["stressor"])
                    found.update(str(v) for v in df["stressor"].dropna().unique())
                except Exception:
                    continue
        else:
            for child in sorted(run_dir.iterdir()):
                if child.is_dir() and (child / "folds").is_dir():
                    found.add(child.name)
    return sorted(found)


def _load_rq2_units_from_csv(csv_path: Path, stressor: str) -> list[RQ2UnitResult]:
    """Load RQ2UnitResult rows matching the requested stressor from a fold CSV."""
    df = pd.read_csv(csv_path)
    if df.empty:
        return []

    if "stressor" not in df.columns:
        raise ValueError(f"CSV '{csv_path}' is missing required 'stressor' column.")

    filtered = df[df["stressor"].astype(str) == stressor]
    units: list[RQ2UnitResult] = []
    for _, row in filtered.iterrows():
        status = str(row["status"])
        metrics = None
        if status == "OK" and pd.notna(row.get("accuracy")):
            metrics = EvaluationMetrics(
                aucroc=float(row["aucroc"]) if pd.notna(row.get("aucroc")) else None,
                aucpr=float(row["aucpr"]) if pd.notna(row.get("aucpr")) else None,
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
            )

        units.append(
            RQ2UnitResult(
                run_id=str(row["run_id"]),
                dataset_name=str(row["dataset"]),
                model_name=str(row["model"]),
                model_family=str(row["model_family"]),
                deterministic=_parse_bool(row["deterministic"]),
                stressor=str(row["stressor"]),
                noise_level=float(row["noise_level"]),
                fold_index=int(row["kfold"]),
                seed=int(row["seed"]),
                status=status,
                threshold=float(row["threshold"]) if pd.notna(row.get("threshold")) else None,
                metrics=metrics,
                resources=resources,
                error_message=str(row["error_message"]) if pd.notna(row.get("error_message")) else None,
            )
        )
    return units


def _read_source_metadata(stressor_dir: Path) -> dict[str, Any] | None:
    for candidate in (stressor_dir / "setup_metadata.json", stressor_dir / "statistic" / "run_setup.json"):
        if candidate.is_file():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                continue
    return None


def _build_combined_metadata(
    *,
    stressor: str,
    resolved_dirs: Sequence[Path],
    all_units: Sequence[RQ2UnitResult],
    stat_noise_level: float,
    common_datasets_for_stats: Sequence[str],
    excluded_incomplete_datasets: Sequence[str],
    common_datasets_only: bool,
) -> dict[str, Any]:
    source_metas = [m for d in resolved_dirs if (m := _read_source_metadata(d)) is not None]
    first_meta = source_metas[0] if source_metas else {}

    models = sorted({u.model_name for u in all_units})
    datasets = sorted({u.dataset_name for u in all_units})
    noise_levels = sorted({float(u.noise_level) for u in all_units})
    seeds = sorted({int(u.seed) for u in all_units})
    n_splits = max((int(u.fold_index) for u in all_units), default=0)

    source_hw = []
    for d, m in zip(resolved_dirs, source_metas):
        if "hardware_profile" in m or "hardware_declaration" in m:
            source_hw.append(
                {
                    "source_dir": str(d),
                    "hardware_profile": m.get("hardware_profile"),
                    "hardware_details": m.get("hardware_details"),
                    "hardware_declaration": m.get("hardware_declaration"),
                }
            )

    return {
        "rq_id": "RQ2",
        "scenario": first_meta.get("scenario", "rq2_robustness"),
        "stressor": stressor,
        "description": f"Unified RQ2 robustness benchmark for '{stressor}' combining {len(resolved_dirs)} source runs",
        "source_runs": [str(d) for d in resolved_dirs],
        "noise_levels": noise_levels,
        "stat_noise_level": stat_noise_level,
        "preset": first_meta.get("preset", "combined"),
        "models": models,
        "datasets": datasets,
        "n_models": len(models),
        "n_datasets": len(datasets),
        "common_datasets_for_stats": list(common_datasets_for_stats),
        "excluded_incomplete_datasets": list(excluded_incomplete_datasets),
        "common_datasets_only": common_datasets_only,
        "scaler": first_meta.get("scaler", "StandardScaler"),
        "nu": first_meta.get("nu", 0.1),
        "n_splits": first_meta.get("n_splits", n_splits),
        "seeds": seeds,
        "base_seed": first_meta.get("base_seed", min(seeds) if seeds else 42),
        "total_units": len(all_units),
        "ok_units": sum(1 for u in all_units if u.status == "OK"),
        "failed_units": sum(1 for u in all_units if u.status != "OK"),
        "source_hardware": source_hw,
    }


def combine_rq2_runs(
    run_dirs: Sequence[Path],
    stressor: str,
    output_dir: Path,
    *,
    reference_model: str = "SFF_OD",
    metrics: Sequence[str] = ("aucroc", "aucpr", "f1"),
    stat_noise_level: float | None = None,
    common_datasets_only: bool = False,
    render_figures: bool = True,
) -> dict[str, Any]:
    """Combine multiple RQ2 stressor runs into unified folds, summaries, statistical tests, and figures."""
    if not run_dirs:
        raise ValueError("At least one run directory must be provided.")

    resolved_dirs = [_resolve_stressor_dir(Path(d), stressor) for d in run_dirs]
    all_units_by_key: dict[tuple[str, str, str, float, int, int], RQ2UnitResult] = {}
    duplicates_skipped = 0

    for s_dir in resolved_dirs:
        folds_dir = s_dir / "folds"
        dir_units_count = 0
        for csv_file in sorted(folds_dir.glob("*.csv")):
            file_units = _load_rq2_units_from_csv(csv_file, stressor=stressor)
            dir_units_count += len(file_units)
            for unit in file_units:
                key = (
                    unit.dataset_name,
                    unit.model_name,
                    unit.stressor,
                    float(unit.noise_level),
                    unit.fold_index,
                    unit.seed,
                )
                existing = all_units_by_key.get(key)
                if existing is not None:
                    # Prefer an OK unit with metrics when replacing a failed/incomplete duplicate.
                    if existing.status != "OK" and unit.status == "OK":
                        all_units_by_key[key] = unit
                    duplicates_skipped += 1
                    continue
                all_units_by_key[key] = unit

        if dir_units_count == 0:
            raise ValueError(
                f"No rows found for stressor '{stressor}' inside '{folds_dir}'."
            )

    all_units = list(all_units_by_key.values())

    ok_units = [u for u in all_units if u.status == "OK" and u.metrics is not None]
    if not ok_units:
        raise ValueError(f"No successful ('OK') units found for stressor '{stressor}'.")

    datasets_by_model: dict[str, set[str]] = {}
    for unit in ok_units:
        datasets_by_model.setdefault(unit.model_name, set()).add(unit.dataset_name)

    all_dataset_names = sorted({u.dataset_name for u in all_units})
    all_ok_models = sorted(datasets_by_model.keys())
    common_ok_datasets = (
        sorted(set.intersection(*(datasets_by_model[m] for m in all_ok_models)))
        if all_ok_models
        else []
    )
    common_ok_set = set(common_ok_datasets)
    excluded_incomplete = sorted(set(all_dataset_names) - common_ok_set)

    model_counts: dict[str, int] = {}
    for unit in all_units:
        model_counts[unit.model_name] = model_counts.get(unit.model_name, 0) + 1

    print(
        f"[combine_rq2] Stressor={stressor} | loaded={len(all_units)} units "
        f"(ok={len(ok_units)}, skipped_dups={duplicates_skipped}) across {len(resolved_dirs)} runs."
    )
    print(f"[combine_rq2] Models ({len(model_counts)}): {model_counts}")
    if excluded_incomplete:
        print(
            f"[combine_rq2] Incomplete datasets across all models ({len(excluded_incomplete)}): "
            f"{excluded_incomplete}"
        )

    units_for_summary = (
        [u for u in all_units if u.dataset_name in common_ok_set]
        if common_datasets_only
        else all_units
    )
    noise_summaries = aggregate_rq2_noise_summaries(units_for_summary)
    degradation_summaries = compute_rq2_degradation_summaries(noise_summaries)

    available_levels = sorted({float(u.noise_level) for u in ok_units})
    target_stat_level = (
        float(stat_noise_level) if stat_noise_level is not None else max(available_levels)
    )
    high_stress_units = [
        u
        for u in ok_units
        if math.isclose(float(u.noise_level), target_stat_level, rel_tol=0.0, abs_tol=1e-9)
    ]
    if not high_stress_units:
        raise ValueError(
            f"No OK units found at statistical noise level {target_stat_level}. "
            f"Available levels: {available_levels}."
        )

    pseudo_rq1_units = [
        RQ1UnitResult(
            run_id=u.run_id,
            dataset_name=u.dataset_name,
            model_name=u.model_name,
            model_family=u.model_family,
            deterministic=u.deterministic,
            fold_index=u.fold_index,
            seed=u.seed,
            threshold=u.threshold,
            metrics=u.metrics,
            resources=u.resources,
            status=u.status,
            error_message=u.error_message,
        )
        for u in high_stress_units
    ]
    total_summaries = aggregate_total_summaries(pseudo_rq1_units)

    # Intersect datasets across all models at target_stat_level so incomplete datasets
    # do not cause ScipyStatisticalAnalyzer.extract_complete_matrix() to drop whole models.
    stat_ds_by_model: dict[str, set[str]] = {}
    for s in total_summaries:
        stat_ds_by_model.setdefault(s.model_name, set()).add(s.dataset_name)
    stat_models = sorted(stat_ds_by_model.keys())
    stat_common_datasets = (
        sorted(set.intersection(*(stat_ds_by_model[m] for m in stat_models)))
        if stat_models
        else []
    )
    stat_common_set = set(stat_common_datasets)
    stat_excluded = sorted(
        {s.dataset_name for s in total_summaries} - stat_common_set
    )
    if stat_excluded:
        print(
            f"[combine_rq2] Restricting statistical tests at level={target_stat_level} to "
            f"{len(stat_common_datasets)} common datasets across {len(stat_models)} models "
            f"(excluded: {stat_excluded})."
        )
    stat_summaries = [s for s in total_summaries if s.dataset_name in stat_common_set]

    stat_metrics = normalize_stat_metric_names(metrics)
    analyzer = ScipyStatisticalAnalyzer()
    statistical_reports = analyzer.analyze(
        stat_summaries,
        reference_model=reference_model,
        metrics=stat_metrics,
        alpha=0.05,
        tests=("friedman", "nemenyi", "wilcoxon"),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = _build_combined_metadata(
        stressor=stressor,
        resolved_dirs=resolved_dirs,
        all_units=all_units,
        stat_noise_level=target_stat_level,
        common_datasets_for_stats=stat_common_datasets,
        excluded_incomplete_datasets=stat_excluded,
        common_datasets_only=common_datasets_only,
    )

    store = FileExperimentResultStore()
    artifacts = store.save_rq2_results(
        run_dir=str(output_dir),
        stressor_name=stressor,
        setup_metadata=metadata,
        unit_results=all_units,
        noise_summaries=noise_summaries,
        degradation_summaries=degradation_summaries,
        statistical_reports=statistical_reports,
    )

    if render_figures:
        figures_dir = output_dir / "statistic" / "figures"
        exporter = MatplotlibRQ2FigureExporter()
        rendered_figs = exporter.render_rq2_figures(
            figures_dir=str(figures_dir),
            stressor_name=stressor,
            noise_summaries=noise_summaries,
            statistical_reports=statistical_reports,
        )
        artifacts.update(rendered_figs)
        print(f"[combine_rq2] Rendered {len(rendered_figs)} figures to {figures_dir}.")

    print(f"[combine_rq2] Combined RQ2 artifacts saved to {output_dir}.")
    return {
        "stressor": stressor,
        "output_dir": str(output_dir),
        "total_units": len(all_units),
        "ok_units": len(ok_units),
        "models": sorted(model_counts.keys()),
        "stat_noise_level": target_stat_level,
        "stat_common_datasets": stat_common_datasets,
        "noise_summaries": noise_summaries,
        "statistical_reports": statistical_reports,
        "artifacts": artifacts,
    }


def combine_all_rq2_runs(
    run_dirs: Sequence[Path],
    output_dir: Path,
    *,
    reference_model: str = "SFF_OD",
    metrics: Sequence[str] = ("aucroc", "aucpr", "f1"),
    stat_noise_level: float | None = None,
    common_datasets_only: bool = False,
    render_figures: bool = True,
) -> dict[str, Any]:
    """Discover and combine all RQ2 stressors across multiple run directories."""
    if not run_dirs:
        raise ValueError("At least one run directory must be provided.")

    stressors = _discover_stressors(run_dirs)
    if not stressors:
        raise ValueError(
            f"No RQ2 stressors with folds/ CSVs found under {[str(d) for d in run_dirs]}."
        )

    per_stressor: dict[str, dict[str, Any]] = {}
    for stressor in stressors:
        matching_dirs: list[Path] = []
        for raw_dir in run_dirs:
            d = Path(raw_dir)
            if (d / stressor / "folds").is_dir():
                matching_dirs.append(d)
            elif (d / "folds").is_dir():
                # Include direct stressor folder only if it contains rows for this stressor
                has_rows = False
                for csv_file in (d / "folds").glob("*.csv"):
                    try:
                        df_col = pd.read_csv(csv_file, usecols=["stressor"])
                        if (df_col["stressor"].astype(str) == stressor).any():
                            has_rows = True
                            break
                    except Exception:
                        continue
                if has_rows:
                    matching_dirs.append(d)

        if not matching_dirs:
            continue

        stressor_out = Path(output_dir) / stressor
        per_stressor[stressor] = combine_rq2_runs(
            run_dirs=matching_dirs,
            stressor=stressor,
            output_dir=stressor_out,
            reference_model=reference_model,
            metrics=metrics,
            stat_noise_level=stat_noise_level,
            common_datasets_only=common_datasets_only,
            render_figures=render_figures,
        )

    if not per_stressor:
        raise ValueError(
            f"No valid RQ2 units found for any discovered stressor under {[str(d) for d in run_dirs]}."
        )

    combined_grid_path: str | None = None
    if render_figures:
        all_noise_summaries = [
            s for res in per_stressor.values() for s in res.get("noise_summaries", ())
        ]
        if all_noise_summaries:
            combined_figs_dir = Path(output_dir) / "figures"
            combined_figs_dir.mkdir(parents=True, exist_ok=True)
            exporter = MatplotlibRQ2FigureExporter()
            grid = exporter._render_degradation_curve(
                out_dir=combined_figs_dir,
                noise_summaries=all_noise_summaries,
            )
            if grid is not None:
                combined_grid_path = str(grid)
                print(f"[combine_rq2] Rendered combined degradation grid to {grid}.")

    return {
        "output_dir": str(output_dir),
        "stressors": sorted(per_stressor.keys()),
        "results_by_stressor": per_stressor,
        "combined_degradation_grid": combined_grid_path,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Combine multiple RQ2 runs across all discovered stressors into unified folds, statistics, and figures."
    )
    parser.add_argument(
        "--run-dirs",
        nargs="+",
        required=True,
        help="Source RQ2 run directories (parent run directories or direct <stressor> folders).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Target base output directory (default: outputs/RQ2/combined).",
    )
    parser.add_argument(
        "--reference-model",
        default="SFF_OD",
        help="Reference model for Holm-Wilcoxon pairwise tests (default: SFF_OD).",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["aucroc", "aucpr", "f1"],
        help="Metrics for statistical tests (default: aucroc aucpr f1).",
    )
    parser.add_argument(
        "--stat-noise-level",
        type=float,
        default=None,
        help="Noise level at which statistical tests are computed (default: max evaluated noise level).",
    )
    parser.add_argument(
        "--common-datasets-only",
        action="store_true",
        help="Restrict noise summaries and degradation tables to datasets present across all models.",
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip rendering PNG figures.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    run_paths = [Path(p) for p in args.run_dirs]
    out_path = (
        Path(args.output_dir)
        if args.output_dir is not None
        else Path("outputs") / "RQ2" / "combined"
    )
    combine_all_rq2_runs(
        run_dirs=run_paths,
        output_dir=out_path,
        reference_model=args.reference_model,
        metrics=args.metrics,
        stat_noise_level=args.stat_noise_level,
        common_datasets_only=args.common_datasets_only,
        render_figures=not args.no_figures,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

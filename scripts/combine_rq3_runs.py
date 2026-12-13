"""Combine RQ3 experimental results across multiple runs (e.g., local CPU + Colab GPU)."""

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

from src.application.services.fold_preparation import (
    aggregate_kfold_summaries,
    aggregate_rq3_archetype_summaries,
    aggregate_total_summaries,
    convert_rq3_to_rq1_units,
    normalize_stat_metric_names,
)
from src.domain.entities.experiment_results import (
    EvaluationMetrics,
    RQ3UnitResult,
    StatisticalTestReport,
    UnitResourceMetrics,
)
from src.infrastructure.persistence.experiment_result_store import FileExperimentResultStore
from src.infrastructure.persistence.rq3_checkpoint_store import RQ3CheckpointStore
from src.infrastructure.reporting.rq3_figure_exporter import MatplotlibRQ3FigureExporter
from src.infrastructure.tracking.statistical_analyzer import ScipyStatisticalAnalyzer

_DEFAULT_ARCHETYPES: tuple[str, ...] = ("global", "cluster", "local", "dependency")


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def _resolve_archetype_dir(run_dir: Path, archetype: str) -> Path | None:
    if (run_dir / "folds").is_dir() and run_dir.name == archetype:
        return run_dir
    nested = run_dir / archetype
    if (nested / "folds").is_dir():
        return nested
    return None


def _load_archetype_units_from_run(run_dir: Path, archetype: str) -> list[RQ3UnitResult]:
    """Load RQ3UnitResult records from <run>/<arch>/folds/*.csv or fallback checkpoints."""
    adir = _resolve_archetype_dir(run_dir, archetype)
    if adir is not None:
        units: list[RQ3UnitResult] = []
        for csv_file in sorted((adir / "folds").glob("*.csv")):
            units.extend(_load_rq3_units_from_csv(csv_file, archetype))
        if units:
            return units

    ckpt_dir = run_dir / "checkpoints"
    if (ckpt_dir / f"{archetype}_units.jsonl").is_file():
        return list(RQ3CheckpointStore(ckpt_dir).load_completed_units(archetype).values())
    return []


def _load_rq3_units_from_csv(csv_path: Path, archetype: str) -> list[RQ3UnitResult]:
    df = pd.read_csv(csv_path)
    if df.empty:
        return []
    if "archetype" in df.columns:
        df = df[df["archetype"].astype(str) == archetype]

    units: list[RQ3UnitResult] = []
    for _, row in df.iterrows():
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
            RQ3UnitResult(
                run_id=str(row["run_id"]),
                dataset_name=str(row["dataset"]),
                archetype=archetype,
                model_name=str(row["model"]),
                model_family=str(row.get("model_family", "")),
                deterministic=_parse_bool(row.get("deterministic", False)),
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


def combine_rq3_runs(
    run_dirs: Sequence[Path],
    output_dir: Path,
    *,
    archetypes: Sequence[str] = _DEFAULT_ARCHETYPES,
    reference_model: str = "SFF_OD",
    metrics: Sequence[str] = ("aucroc", "aucpr", "f1"),
    common_datasets_only: bool = False,
    render_figures: bool = True,
) -> dict[str, Any]:
    """Combine multiple RQ3 runs into unified folds, per-archetype stats, cross-archetype summary, and figures."""
    if not run_dirs:
        raise ValueError("At least one run directory must be provided.")

    store = FileExperimentResultStore()
    analyzer = ScipyStatisticalAnalyzer()
    stat_metrics = normalize_stat_metric_names(metrics)

    all_units: list[RQ3UnitResult] = []
    reports_by_arch: dict[str, tuple[StatisticalTestReport, ...]] = {}
    artifacts: dict[str, str] = {}
    output_dir.mkdir(parents=True, exist_ok=True)

    for arch in archetypes:
        by_key: dict[tuple[str, str, int, int], RQ3UnitResult] = {}
        source_dirs_used: list[str] = []
        duplicates_skipped = 0

        for r in run_dirs:
            r_path = Path(r)
            loaded_units = _load_archetype_units_from_run(r_path, arch)
            if not loaded_units:
                continue
            source_dirs_used.append(str(r_path))
            for unit in loaded_units:
                key = (unit.dataset_name, unit.model_name, unit.fold_index, unit.seed)
                existing = by_key.get(key)
                if existing is not None:
                    if existing.status != "OK" and unit.status == "OK":
                        by_key[key] = unit
                    duplicates_skipped += 1
                    continue
                by_key[key] = unit

        if not by_key:
            continue

        arch_units = list(by_key.values())
        ok_units = [u for u in arch_units if u.status == "OK" and u.metrics is not None]
        if not ok_units:
            continue

        ds_by_model: dict[str, set[str]] = {}
        for u in ok_units:
            ds_by_model.setdefault(u.model_name, set()).add(u.dataset_name)
        common_ds = sorted(set.intersection(*(ds_by_model[m] for m in ds_by_model)))
        common_set = set(common_ds)

        print(
            f"[combine_rq3] Archetype={arch} | loaded={len(arch_units)} units "
            f"(ok={len(ok_units)}, skipped_dups={duplicates_skipped}) | "
            f"models={len(ds_by_model)} | common_datasets={len(common_ds)}"
        )

        if common_datasets_only:
            arch_units = [u for u in arch_units if u.dataset_name in common_set]

        all_units.extend(arch_units)
        rq1_eq = convert_rq3_to_rq1_units(arch_units)
        kfolds = aggregate_kfold_summaries(rq1_eq)
        totals = aggregate_total_summaries(rq1_eq)
        stat_totals = [t for t in totals if t.dataset_name in common_set]
        reports = tuple(
            analyzer.analyze(
                stat_totals,
                reference_model=reference_model,
                metrics=stat_metrics,
                alpha=0.05,
                tests=("friedman", "nemenyi", "wilcoxon"),
            )
        )
        reports_by_arch[arch] = reports

        meta = {
            "rq_id": "RQ3",
            "archetype": arch,
            "source_runs": source_dirs_used,
            "models": sorted({u.model_name for u in arch_units}),
            "datasets": sorted({u.dataset_name for u in arch_units}),
            "common_datasets_for_stats": common_ds,
            "common_datasets_only": common_datasets_only,
        }
        saved = store.save_rq3_results(
            run_dir=str(output_dir / arch),
            archetype=arch,
            setup_metadata=meta,
            unit_results=arch_units,
            kfold_summaries=kfolds,
            total_summaries=totals,
            statistical_reports=reports,
        )
        artifacts.update(saved)

    if not all_units:
        raise ValueError("No valid RQ3 units found across provided run directories.")

    arch_summaries = aggregate_rq3_archetype_summaries(all_units)
    cross_meta = {
        "rq_id": "RQ3",
        "source_runs": [str(r) for r in run_dirs],
        "archetypes": sorted({u.archetype for u in all_units}),
        "models": sorted({u.model_name for u in all_units}),
        "total_units": len(all_units),
    }
    saved_cross = store.save_rq3_cross_archetype_summary(
        run_dir=str(output_dir),
        setup_metadata=cross_meta,
        archetype_summaries=arch_summaries,
    )
    artifacts.update(saved_cross)

    if render_figures:
        figs_dir = output_dir / "summary" / "figures"
        exporter = MatplotlibRQ3FigureExporter()
        rendered = exporter.render_rq3_figures(
            figures_dir=str(figs_dir),
            archetype_summaries=arch_summaries,
            statistical_reports_by_archetype=reports_by_arch,
        )
        artifacts.update(rendered)
        print(f"[combine_rq3] Rendered {len(rendered)} figures to {figs_dir}.")

    return {
        "output_dir": str(output_dir),
        "total_units": len(all_units),
        "archetypes": sorted({u.archetype for u in all_units}),
        "models": sorted({u.model_name for u in all_units}),
        "artifacts": artifacts,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Combine multiple RQ3 runs into unified folds, statistics, cross-archetype tables, and figures."
    )
    parser.add_argument("--run-dirs", nargs="+", required=True, help="Source RQ3 run directories.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Target output directory (default: outputs/RQ3/<run-id> or outputs/RQ3/combined).",
    )
    parser.add_argument(
        "--run-id",
        default="combined",
        help="Combined run folder name under outputs/RQ3/ when --output-dir is omitted (default: combined).",
    )
    parser.add_argument(
        "--archetypes",
        nargs="+",
        default=list(_DEFAULT_ARCHETYPES),
        choices=list(_DEFAULT_ARCHETYPES),
        help="Archetypes to combine (default: all 4).",
    )
    parser.add_argument("--reference-model", default="SFF_OD", help="Reference model (default: SFF_OD).")
    parser.add_argument("--metrics", nargs="+", default=["aucroc", "aucpr", "f1"], help="Statistical metrics.")
    parser.add_argument("--common-datasets-only", action="store_true", help="Restrict summaries to common datasets.")
    parser.add_argument("--no-figures", action="store_true", help="Skip rendering PNG figures.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else Path("outputs") / "RQ3" / args.run_id
    )
    res = combine_rq3_runs(
        run_dirs=[Path(p) for p in args.run_dirs],
        output_dir=out_dir,
        archetypes=args.archetypes,
        reference_model=args.reference_model,
        metrics=args.metrics,
        common_datasets_only=args.common_datasets_only,
        render_figures=not args.no_figures,
    )
    print(f"[combine_rq3] Combined {res['total_units']} units into {res['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

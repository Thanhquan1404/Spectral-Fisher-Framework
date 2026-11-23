#!/usr/bin/env python3
"""CLI utility to re-generate publication-quality figures for RQ1 or RQ2 from existing output data.

Enables researchers to iterate on figure styling, colormaps, axis scaling, and CD layouts
without re-running model training or statistical tests.

Usage Examples:
    python scripts/regenerate_figures.py --rq RQ2 --run-dir outputs/RQ2/20261123_113056
    python scripts/regenerate_figures.py --rq RQ2 --run-dir outputs/RQ2/20261123_113056/irrelevant_features
    python scripts/regenerate_figures.py --rq RQ1 --run-dir outputs/RQ1/20261119_120900
    python scripts/regenerate_figures.py --rq RQ2 --run-dir outputs/RQ2/20261123_113056 --figures-dir custom-figures/
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.domain.entities.experiment_results import (
    DatasetModelSummary,
    PairwiseStatComparison,
    RQ2NoiseLevelSummary,
    StatisticalTestReport,
)
from src.infrastructure.reporting.rq1_figure_exporter import MatplotlibRQ1FigureExporter
from src.infrastructure.reporting.rq2_figure_exporter import MatplotlibRQ2FigureExporter


def _load_statistical_reports_from_json(json_path: Path) -> list[StatisticalTestReport]:
    with json_path.open(encoding="utf-8") as f:
        data = json.load(f)
    reports: list[StatisticalTestReport] = []
    for item in data:
        pairwise = []
        for pw in item.get("pairwise_wilcoxon", []):
            pairwise.append(
                PairwiseStatComparison(
                    reference_model=pw["reference_model"],
                    baseline_name=pw["baseline_name"],
                    metric=pw["metric"],
                    n_datasets=pw["n_datasets"],
                    statistic=pw.get("statistic"),
                    p_value_raw=pw.get("p_value_raw"),
                    p_value_holm=pw.get("p_value_holm"),
                    significant_holm=pw.get("significant_holm", False),
                    wins=pw.get("wins", 0),
                    ties=pw.get("ties", 0),
                    losses=pw.get("losses", 0),
                    mean_diff=pw.get("mean_diff", 0.0),
                )
            )
        reports.append(
            StatisticalTestReport(
                metric=item["metric"],
                n_datasets=item["n_datasets"],
                n_models=item["n_models"],
                friedman_stat=item.get("friedman_stat"),
                friedman_p=item.get("friedman_p"),
                nemenyi_cd=item.get("nemenyi_cd"),
                alpha=item.get("alpha", 0.05),
                avg_ranks=item.get("avg_ranks", {}),
                pairwise_wilcoxon=tuple(pairwise),
            )
        )
    return reports


def _load_statistical_reports_from_csv(csv_path: Path) -> list[StatisticalTestReport]:
    reports_by_metric: dict[str, dict[str, Any]] = {}
    with csv_path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            metric = row["metric"]
            if metric not in reports_by_metric:
                reports_by_metric[metric] = {
                    "metric": metric,
                    "n_datasets": int(row.get("n_datasets", 0)),
                    "n_models": int(row.get("n_models", 0)),
                    "friedman_stat": float(row["friedman_stat"]) if row.get("friedman_stat") else None,
                    "friedman_p": float(row["friedman_p"]) if row.get("friedman_p") else None,
                    "nemenyi_cd": float(row["nemenyi_cd"]) if row.get("nemenyi_cd") else None,
                    "avg_ranks": {},
                    "pairwise": [],
                }
            entry = reports_by_metric[metric]
            ref_m = row.get("reference_model")
            base_m = row.get("baseline_name")
            if ref_m and row.get("ref_avg_rank"):
                entry["avg_ranks"][ref_m] = float(row["ref_avg_rank"])
            if base_m and row.get("baseline_avg_rank"):
                entry["avg_ranks"][base_m] = float(row["baseline_avg_rank"])
            if ref_m and base_m:
                entry["pairwise"].append(
                    PairwiseStatComparison(
                        reference_model=ref_m,
                        baseline_name=base_m,
                        metric=metric,
                        n_datasets=int(row.get("n_datasets", 0)),
                        statistic=float(row["wilcoxon_stat"]) if row.get("wilcoxon_stat") else None,
                        p_value_raw=float(row["p_value_raw"]) if row.get("p_value_raw") else None,
                        p_value_holm=float(row["p_value_holm"]) if row.get("p_value_holm") else None,
                        significant_holm=row.get("significant_holm", "").lower() in ("true", "1"),
                        wins=int(row.get("wins", 0)),
                        ties=int(row.get("ties", 0)),
                        losses=int(row.get("losses", 0)),
                        mean_diff=float(row.get("mean_diff", 0.0)),
                    )
                )

    reports = []
    for d in reports_by_metric.values():
        reports.append(
            StatisticalTestReport(
                metric=d["metric"],
                n_datasets=d["n_datasets"],
                n_models=d["n_models"],
                friedman_stat=d["friedman_stat"],
                friedman_p=d["friedman_p"],
                nemenyi_cd=d["nemenyi_cd"],
                avg_ranks=d["avg_ranks"],
                pairwise_wilcoxon=tuple(d["pairwise"]),
            )
        )
    return reports


def _load_rq2_noise_summaries(csv_path: Path) -> list[RQ2NoiseLevelSummary]:
    summaries: list[RQ2NoiseLevelSummary] = []
    with csv_path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            def _to_float(k: str) -> float | None:
                v = r.get(k)
                if v is None or v == "" or v.lower() in ("none", "nan"):
                    return None
                try:
                    return float(v)
                except ValueError:
                    return None

            summaries.append(
                RQ2NoiseLevelSummary(
                    model_name=r["model"],
                    stressor=r["stressor"],
                    noise_level=float(r["noise_level"]),
                    n_datasets=int(r.get("n_datasets", 1)),
                    n_units=int(r.get("n_units", 1)),
                    aucroc_mean=_to_float("aucroc_mean"),
                    aucroc_std=_to_float("aucroc_std"),
                    aucpr_mean=_to_float("aucpr_mean"),
                    aucpr_std=_to_float("aucpr_std"),
                    accuracy_mean=_to_float("accuracy_mean") or 0.0,
                    accuracy_std=_to_float("accuracy_std") or 0.0,
                    mcc_mean=_to_float("mcc_mean") or 0.0,
                    mcc_std=_to_float("mcc_std") or 0.0,
                    f1_mean=_to_float("f1_mean") or 0.0,
                    f1_std=_to_float("f1_std") or 0.0,
                    precision_mean=_to_float("precision_mean") or 0.0,
                    precision_std=_to_float("precision_std") or 0.0,
                    recall_mean=_to_float("recall_mean") or 0.0,
                    recall_std=_to_float("recall_std") or 0.0,
                    time_train_mean=_to_float("time_train_mean") or 0.0,
                    time_test_mean=_to_float("time_test_mean") or 0.0,
                    time_total_mean=_to_float("time_total_mean") or 0.0,
                )
            )
    return summaries


def _load_rq1_total_summaries(csv_path: Path) -> list[DatasetModelSummary]:
    summaries: list[DatasetModelSummary] = []
    with csv_path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if r.get("scope") == "global":
                continue  # RQ1 score boxplots evaluate per_dataset distribution
            def _to_float(k: str) -> float | None:
                v = r.get(k)
                if v is None or v == "" or v.lower() in ("none", "nan"):
                    return None
                try:
                    return float(v)
                except ValueError:
                    return None

            summaries.append(
                DatasetModelSummary(
                    dataset_name=r.get("dataset", "unknown"),
                    model_name=r.get("model", "unknown"),
                    n_folds=int(r.get("n_folds", 1)),
                    n_seeds=int(r.get("n_seeds", 1)),
                    aucroc_mean=_to_float("aucroc_mean"),
                    aucroc_std=_to_float("aucroc_std"),
                    aucpr_mean=_to_float("aucpr_mean"),
                    aucpr_std=_to_float("aucpr_std"),
                    accuracy_mean=_to_float("accuracy_mean") or 0.0,
                    accuracy_std=_to_float("accuracy_std") or 0.0,
                    mcc_mean=_to_float("mcc_mean") or 0.0,
                    mcc_std=_to_float("mcc_std") or 0.0,
                    f1_mean=_to_float("f1_mean") or 0.0,
                    f1_std=_to_float("f1_std") or 0.0,
                    precision_mean=_to_float("precision_mean") or 0.0,
                    precision_std=_to_float("precision_std") or 0.0,
                    recall_mean=_to_float("recall_mean") or 0.0,
                    recall_std=_to_float("recall_std") or 0.0,
                    time_train_mean=_to_float("time_train_mean") or 0.0,
                    time_test_mean=_to_float("time_test_mean") or 0.0,
                    time_total_mean=_to_float("time_total_mean") or 0.0,
                    peak_memory_mb_mean=_to_float("peak_memory_mb_mean") or 0.0,
                    memory_delta_mb_mean=_to_float("memory_delta_mb_mean") or 0.0,
                )
            )
    return summaries


def regenerate_rq2(run_dir: Path, custom_figures_dir: Path | None = None) -> dict[str, str]:
    """Find all stressor folders in run_dir and regenerate degradation curves, heatmaps, and CD diagrams."""
    # Check if run_dir itself is a single stressor folder or a parent containing stressor folders
    stressor_dirs: list[tuple[str, Path]] = []

    # Check if run_dir directly has statistic/
    direct_summary = list((run_dir / "statistic").glob("*_by_noise_level_summary.csv")) if (run_dir / "statistic").is_dir() else []
    if direct_summary:
        stressor_name = direct_summary[0].name.replace("_by_noise_level_summary.csv", "")
        stressor_dirs.append((stressor_name, run_dir))
    else:
        # Check subdirectories
        for sub in sorted(run_dir.iterdir()):
            if sub.is_dir() and (sub / "statistic").is_dir():
                summaries = list((sub / "statistic").glob("*_by_noise_level_summary.csv"))
                if summaries:
                    stressor_name = summaries[0].name.replace("_by_noise_level_summary.csv", "")
                    stressor_dirs.append((stressor_name, sub))

    if not stressor_dirs:
        raise FileNotFoundError(
            f"No RQ2 summary CSVs found under '{run_dir}'. "
            f"Expected 'statistic/<stressor>_by_noise_level_summary.csv'."
        )

    exporter = MatplotlibRQ2FigureExporter()
    all_rendered: dict[str, str] = {}

    for stressor_name, s_dir in stressor_dirs:
        stat_dir = s_dir / "statistic"
        noise_csv = stat_dir / f"{stressor_name}_by_noise_level_summary.csv"
        noise_summaries = _load_rq2_noise_summaries(noise_csv)

        # Statistical reports
        json_stat = stat_dir / f"{stressor_name}_statistical_tests.json"
        csv_stat = stat_dir / f"{stressor_name}_statistical_tests.csv"
        reports: list[StatisticalTestReport] = []
        if json_stat.is_file():
            reports = _load_statistical_reports_from_json(json_stat)
        elif csv_stat.is_file():
            reports = _load_statistical_reports_from_csv(csv_stat)

        # Target directory: new-figures/
        if custom_figures_dir is not None:
            if len(stressor_dirs) > 1:
                target_figs_dir = custom_figures_dir / stressor_name
            else:
                target_figs_dir = custom_figures_dir
        else:
            # Place in new-figures under the stressor directory and link to run_dir/new-figures
            target_figs_dir = s_dir / "new-figures"

        target_figs_dir.mkdir(parents=True, exist_ok=True)

        rendered = exporter.render_rq2_figures(
            figures_dir=str(target_figs_dir),
            stressor_name=stressor_name,
            noise_summaries=noise_summaries,
            statistical_reports=reports,
        )
        all_rendered.update(rendered)

    return all_rendered


def regenerate_rq1(run_dir: Path, custom_figures_dir: Path | None = None) -> dict[str, str]:
    """Regenerate RQ1 CD diagrams and score boxplots from existing run_dir."""
    stat_dir = run_dir / "statistic" if (run_dir / "statistic").is_dir() else run_dir
    total_csv = stat_dir / "models_total_summary.csv"
    if not total_csv.is_file():
        raise FileNotFoundError(f"RQ1 total summary not found at '{total_csv}'.")

    total_summaries = _load_rq1_total_summaries(total_csv)

    json_stat = stat_dir / "statistical_tests.json"
    csv_stat = stat_dir / "statistical_tests.csv"
    reports: list[StatisticalTestReport] = []
    if json_stat.is_file():
        reports = _load_statistical_reports_from_json(json_stat)
    elif csv_stat.is_file():
        reports = _load_statistical_reports_from_csv(csv_stat)

    if custom_figures_dir is not None:
        target_figs_dir = custom_figures_dir
    else:
        target_figs_dir = run_dir / "new-figures"

    target_figs_dir.mkdir(parents=True, exist_ok=True)
    exporter = MatplotlibRQ1FigureExporter()

    rendered = exporter.render_rq1_figures(
        figures_dir=str(target_figs_dir),
        total_summaries=total_summaries,
        statistical_reports=reports,
    )
    return rendered


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Re-generate figures for RQ1 or RQ2 from existing output results."
    )
    parser.add_argument(
        "--rq",
        required=True,
        choices=["RQ1", "RQ2", "rq1", "rq2"],
        help="Research Question tag determining figure type and input structure (RQ1 or RQ2).",
    )
    parser.add_argument(
        "--run-dir",
        "--input-dir",
        required=True,
        type=Path,
        dest="run_dir",
        help="Path to the output run directory containing statistic/ summaries.",
    )
    parser.add_argument(
        "--figures-dir",
        "--output-dir",
        type=Path,
        default=None,
        dest="figures_dir",
        help="Optional custom output directory for newly generated figures (defaults to '<run-dir>/new-figures').",
    )

    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    if not run_dir.exists():
        print(f"Error: Run directory '{run_dir}' does not exist.", file=sys.stderr)
        return 1

    rq_upper = args.rq.upper()
    print(f"Re-generating figures for {rq_upper} from: {run_dir}")

    try:
        if rq_upper == "RQ2":
            rendered = regenerate_rq2(run_dir=run_dir, custom_figures_dir=args.figures_dir)
        else:
            rendered = regenerate_rq1(run_dir=run_dir, custom_figures_dir=args.figures_dir)

        print(f"\nSuccessfully generated {len(rendered)} figure(s):")
        for key, p in sorted(rendered.items()):
            print(f"  - [{key}]: {p}")
        return 0

    except Exception as exc:
        print(f"\nError regenerating figures: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

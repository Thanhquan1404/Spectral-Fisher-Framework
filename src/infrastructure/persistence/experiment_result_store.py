"""Filesystem persistence store writing structured RQ1 folds/ and statistic/ outputs."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from src.domain.entities.experiment_results import (
    DatasetModelSummary,
    ModelKFoldSummary,
    ModelSeedSummary,
    RQ1UnitResult,
    RQ2DegradationSummary,
    RQ2NoiseLevelSummary,
    RQ2UnitResult,
    RQ3ArchetypeSummary,
    RQ3UnitResult,
    StatisticalTestReport,
)


def _fmt(val: float | None, decimals: int = 6) -> str | float:
    if val is None:
        return ""
    return round(float(val), decimals)


class FileExperimentResultStore:
    """Persists per-model fold CSVs and multi-level statistical CSV/JSON artifacts."""

    def resolve_run_dir(self, base_output_dir: str, rq_id: str, run_id: str) -> str:
        return Path(base_output_dir, rq_id, run_id).as_posix()

    def _write_csv(self, path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def save_rq1_results(
        self,
        *,
        run_dir: str,
        setup_metadata: dict[str, Any],
        unit_results: Sequence[RQ1UnitResult],
        kfold_summaries: Sequence[ModelKFoldSummary],
        seed_summaries: Sequence[ModelSeedSummary],
        total_summaries: Sequence[DatasetModelSummary],
        statistical_reports: Sequence[StatisticalTestReport],
    ) -> dict[str, str]:
        root = Path(run_dir)
        folds_dir = root / "folds"
        stat_dir = root / "statistic"
        figures_dir = stat_dir / "figures"
        folds_dir.mkdir(parents=True, exist_ok=True)
        figures_dir.mkdir(parents=True, exist_ok=True)

        artifacts: dict[str, str] = {}

        # 1. Per-model raw fold/seed results: folds/{model_name}_rq1_experiment.csv
        by_model: dict[str, list[RQ1UnitResult]] = defaultdict(list)
        for unit in unit_results:
            by_model[unit.model_name].append(unit)

        fold_fields = [
            "run_id",
            "dataset",
            "model",
            "model_family",
            "deterministic",
            "kfold",
            "seed",
            "status",
            "threshold",
            "aucroc",
            "aucpr",
            "accuracy",
            "mcc",
            "f1",
            "precision",
            "recall",
            "time_train",
            "time_test",
            "time_total",
            "peak_memory_mb",
            "memory_delta_mb",
            "error_message",
        ]
        for model_name, units in sorted(by_model.items()):
            rows = []
            for u in units:
                m = u.metrics
                r = u.resources
                rows.append(
                    {
                        "run_id": u.run_id,
                        "dataset": u.dataset_name,
                        "model": u.model_name,
                        "model_family": u.model_family,
                        "deterministic": u.deterministic,
                        "kfold": u.fold_index,
                        "seed": u.seed,
                        "status": u.status,
                        "threshold": _fmt(u.threshold),
                        "aucroc": _fmt(m.aucroc if m else None),
                        "aucpr": _fmt(m.aucpr if m else None),
                        "accuracy": _fmt(m.accuracy if m else None),
                        "mcc": _fmt(m.mcc if m else None),
                        "f1": _fmt(m.f1 if m else None),
                        "precision": _fmt(m.precision if m else None),
                        "recall": _fmt(m.recall if m else None),
                        "time_train": _fmt(r.time_train if r else None),
                        "time_test": _fmt(r.time_test if r else None),
                        "time_total": _fmt(r.time_total if r else None),
                        "peak_memory_mb": _fmt(r.peak_memory_mb if r else None, decimals=3),
                        "memory_delta_mb": _fmt(r.memory_delta_mb if r else None, decimals=3),
                        "error_message": u.error_message or "",
                    }
                )
            csv_path = folds_dir / f"{model_name}_rq1_experiment.csv"
            self._write_csv(csv_path, fold_fields, rows)
            artifacts[f"folds_{model_name}"] = str(csv_path)

        # 2. statistic/models_kfold_summary.csv
        kfold_fields = [
            "dataset",
            "model",
            "kfold",
            "n_seeds",
            "aucroc_mean",
            "aucroc_std",
            "aucpr_mean",
            "aucpr_std",
            "accuracy_mean",
            "accuracy_std",
            "mcc_mean",
            "mcc_std",
            "f1_mean",
            "f1_std",
            "precision_mean",
            "precision_std",
            "recall_mean",
            "recall_std",
            "time_train_mean",
            "time_test_mean",
            "time_total_mean",
            "peak_memory_mb_mean",
            "memory_delta_mb_mean",
        ]
        kfold_rows = [
            {
                "dataset": k.dataset_name,
                "model": k.model_name,
                "kfold": k.fold_index,
                "n_seeds": k.n_seeds,
                "aucroc_mean": _fmt(k.aucroc_mean),
                "aucroc_std": _fmt(k.aucroc_std),
                "aucpr_mean": _fmt(k.aucpr_mean),
                "aucpr_std": _fmt(k.aucpr_std),
                "accuracy_mean": _fmt(k.accuracy_mean),
                "accuracy_std": _fmt(k.accuracy_std),
                "mcc_mean": _fmt(k.mcc_mean),
                "mcc_std": _fmt(k.mcc_std),
                "f1_mean": _fmt(k.f1_mean),
                "f1_std": _fmt(k.f1_std),
                "precision_mean": _fmt(k.precision_mean),
                "precision_std": _fmt(k.precision_std),
                "recall_mean": _fmt(k.recall_mean),
                "recall_std": _fmt(k.recall_std),
                "time_train_mean": _fmt(k.time_train_mean),
                "time_test_mean": _fmt(k.time_test_mean),
                "time_total_mean": _fmt(k.time_total_mean),
                "peak_memory_mb_mean": _fmt(k.peak_memory_mb_mean, decimals=3),
                "memory_delta_mb_mean": _fmt(k.memory_delta_mb_mean, decimals=3),
            }
            for k in kfold_summaries
        ]
        kfold_path = stat_dir / "models_kfold_summary.csv"
        self._write_csv(kfold_path, kfold_fields, kfold_rows)
        artifacts["models_kfold_summary"] = str(kfold_path)

        # 3. statistic/models_seed_summary.csv
        seed_fields = [
            "scope",
            "dataset",
            "model",
            "seed",
            "n_units",
            "aucroc_mean",
            "aucroc_std",
            "aucpr_mean",
            "aucpr_std",
            "accuracy_mean",
            "mcc_mean",
            "f1_mean",
            "precision_mean",
            "recall_mean",
            "time_total_mean",
            "peak_memory_mb_mean",
        ]
        seed_rows = [
            {
                "scope": s.scope,
                "dataset": s.dataset_name,
                "model": s.model_name,
                "seed": s.seed,
                "n_units": s.n_units,
                "aucroc_mean": _fmt(s.aucroc_mean),
                "aucroc_std": _fmt(s.aucroc_std),
                "aucpr_mean": _fmt(s.aucpr_mean),
                "aucpr_std": _fmt(s.aucpr_std),
                "accuracy_mean": _fmt(s.accuracy_mean),
                "mcc_mean": _fmt(s.mcc_mean),
                "f1_mean": _fmt(s.f1_mean),
                "precision_mean": _fmt(s.precision_mean),
                "recall_mean": _fmt(s.recall_mean),
                "time_total_mean": _fmt(s.time_total_mean),
                "peak_memory_mb_mean": _fmt(s.peak_memory_mb_mean, decimals=3),
            }
            for s in seed_summaries
        ]
        seed_path = stat_dir / "models_seed_summary.csv"
        self._write_csv(seed_path, seed_fields, seed_rows)
        artifacts["models_seed_summary"] = str(seed_path)

        # 4. statistic/models_total_summary.csv (per-dataset + global average rows)
        rank_lookup = {
            metric_report.metric: metric_report.avg_ranks for metric_report in statistical_reports
        }
        total_fields = [
            "scope",
            "dataset",
            "model",
            "n_folds",
            "n_seeds",
            "aucroc_mean",
            "aucroc_std",
            "aucpr_mean",
            "aucpr_std",
            "accuracy_mean",
            "accuracy_std",
            "mcc_mean",
            "mcc_std",
            "f1_mean",
            "f1_std",
            "precision_mean",
            "precision_std",
            "recall_mean",
            "recall_std",
            "time_train_mean",
            "time_test_mean",
            "time_total_mean",
            "peak_memory_mb_mean",
            "memory_delta_mb_mean",
            "global_rank_aucpr",
            "global_rank_aucroc",
            "global_rank_f1",
        ]
        total_rows: list[dict[str, Any]] = []
        for t in total_summaries:
            total_rows.append(
                {
                    "scope": "per_dataset",
                    "dataset": t.dataset_name,
                    "model": t.model_name,
                    "n_folds": t.n_folds,
                    "n_seeds": t.n_seeds,
                    "aucroc_mean": _fmt(t.aucroc_mean),
                    "aucroc_std": _fmt(t.aucroc_std),
                    "aucpr_mean": _fmt(t.aucpr_mean),
                    "aucpr_std": _fmt(t.aucpr_std),
                    "accuracy_mean": _fmt(t.accuracy_mean),
                    "accuracy_std": _fmt(t.accuracy_std),
                    "mcc_mean": _fmt(t.mcc_mean),
                    "mcc_std": _fmt(t.mcc_std),
                    "f1_mean": _fmt(t.f1_mean),
                    "f1_std": _fmt(t.f1_std),
                    "precision_mean": _fmt(t.precision_mean),
                    "precision_std": _fmt(t.precision_std),
                    "recall_mean": _fmt(t.recall_mean),
                    "recall_std": _fmt(t.recall_std),
                    "time_train_mean": _fmt(t.time_train_mean),
                    "time_test_mean": _fmt(t.time_test_mean),
                    "time_total_mean": _fmt(t.time_total_mean),
                    "peak_memory_mb_mean": _fmt(t.peak_memory_mb_mean, decimals=3),
                    "memory_delta_mb_mean": _fmt(t.memory_delta_mb_mean, decimals=3),
                    "global_rank_aucpr": "",
                    "global_rank_aucroc": "",
                    "global_rank_f1": "",
                }
            )

        grouped_total: dict[str, list[DatasetModelSummary]] = defaultdict(list)
        for t in total_summaries:
            grouped_total[t.model_name].append(t)

        for model_name, items in sorted(grouped_total.items()):
            def _mean_opt(attr: str) -> float | None:
                vals = [float(getattr(x, attr)) for x in items if getattr(x, attr) is not None]
                return float(np.mean(vals)) if vals else None

            def _std_opt(attr: str) -> float | None:
                vals = [float(getattr(x, attr)) for x in items if getattr(x, attr) is not None]
                return float(np.std(vals, ddof=0)) if vals else None

            total_rows.append(
                {
                    "scope": "global",
                    "dataset": "ALL_DATASETS",
                    "model": model_name,
                    "n_folds": sum(x.n_folds for x in items),
                    "n_seeds": max((x.n_seeds for x in items), default=0),
                    "aucroc_mean": _fmt(_mean_opt("aucroc_mean")),
                    "aucroc_std": _fmt(_std_opt("aucroc_mean")),
                    "aucpr_mean": _fmt(_mean_opt("aucpr_mean")),
                    "aucpr_std": _fmt(_std_opt("aucpr_mean")),
                    "accuracy_mean": _fmt(_mean_opt("accuracy_mean")),
                    "accuracy_std": _fmt(_std_opt("accuracy_mean")),
                    "mcc_mean": _fmt(_mean_opt("mcc_mean")),
                    "mcc_std": _fmt(_std_opt("mcc_mean")),
                    "f1_mean": _fmt(_mean_opt("f1_mean")),
                    "f1_std": _fmt(_std_opt("f1_mean")),
                    "precision_mean": _fmt(_mean_opt("precision_mean")),
                    "precision_std": _fmt(_std_opt("precision_mean")),
                    "recall_mean": _fmt(_mean_opt("recall_mean")),
                    "recall_std": _fmt(_std_opt("recall_mean")),
                    "time_train_mean": _fmt(_mean_opt("time_train_mean")),
                    "time_test_mean": _fmt(_mean_opt("time_test_mean")),
                    "time_total_mean": _fmt(_mean_opt("time_total_mean")),
                    "peak_memory_mb_mean": _fmt(_mean_opt("peak_memory_mb_mean"), decimals=3),
                    "memory_delta_mb_mean": _fmt(_mean_opt("memory_delta_mb_mean"), decimals=3),
                    "global_rank_aucpr": _fmt(rank_lookup.get("aucpr", {}).get(model_name), decimals=3),
                    "global_rank_aucroc": _fmt(rank_lookup.get("aucroc", {}).get(model_name), decimals=3),
                    "global_rank_f1": _fmt(rank_lookup.get("f1", {}).get(model_name), decimals=3),
                }
            )
        total_path = stat_dir / "models_total_summary.csv"
        self._write_csv(total_path, total_fields, total_rows)
        artifacts["models_total_summary"] = str(total_path)

        # 5. statistic/statistical_tests.csv & statistical_tests.json
        stat_fields = [
            "metric",
            "reference_model",
            "baseline_name",
            "n_datasets",
            "n_models",
            "friedman_stat",
            "friedman_p",
            "nemenyi_cd",
            "ref_avg_rank",
            "baseline_avg_rank",
            "wilcoxon_stat",
            "p_value_raw",
            "p_value_holm",
            "significant_holm",
            "wins",
            "ties",
            "losses",
            "mean_diff",
        ]
        stat_csv_rows: list[dict[str, Any]] = []
        for report in statistical_reports:
            if not report.pairwise_wilcoxon:
                stat_csv_rows.append(
                    {
                        "metric": report.metric,
                        "reference_model": "SFF_OD",
                        "baseline_name": "",
                        "n_datasets": report.n_datasets,
                        "n_models": report.n_models,
                        "friedman_stat": _fmt(report.friedman_stat),
                        "friedman_p": _fmt(report.friedman_p),
                        "nemenyi_cd": _fmt(report.nemenyi_cd),
                        "ref_avg_rank": _fmt(report.avg_ranks.get("SFF_OD"), decimals=3),
                        "baseline_avg_rank": "",
                        "wilcoxon_stat": "",
                        "p_value_raw": "",
                        "p_value_holm": "",
                        "significant_holm": "",
                        "wins": "",
                        "ties": "",
                        "losses": "",
                        "mean_diff": "",
                    }
                )
            else:
                for pw in report.pairwise_wilcoxon:
                    stat_csv_rows.append(
                        {
                            "metric": report.metric,
                            "reference_model": pw.reference_model,
                            "baseline_name": pw.baseline_name,
                            "n_datasets": pw.n_datasets,
                            "n_models": report.n_models,
                            "friedman_stat": _fmt(report.friedman_stat),
                            "friedman_p": _fmt(report.friedman_p),
                            "nemenyi_cd": _fmt(report.nemenyi_cd),
                            "ref_avg_rank": _fmt(report.avg_ranks.get(pw.reference_model), decimals=3),
                            "baseline_avg_rank": _fmt(report.avg_ranks.get(pw.baseline_name), decimals=3),
                            "wilcoxon_stat": _fmt(pw.statistic),
                            "p_value_raw": _fmt(pw.p_value_raw),
                            "p_value_holm": _fmt(pw.p_value_holm),
                            "significant_holm": pw.significant_holm,
                            "wins": pw.wins,
                            "ties": pw.ties,
                            "losses": pw.losses,
                            "mean_diff": _fmt(pw.mean_diff),
                        }
                    )

        stat_csv_path = stat_dir / "statistical_tests.csv"
        self._write_csv(stat_csv_path, stat_fields, stat_csv_rows)
        artifacts["statistical_tests_csv"] = str(stat_csv_path)

        stat_json_path = stat_dir / "statistical_tests.json"
        stat_json_path.write_text(
            json.dumps([asdict(r) for r in statistical_reports], indent=2),
            encoding="utf-8",
        )
        artifacts["statistical_tests_json"] = str(stat_json_path)

        # 6. run_metadata.json and statistic/run_setup.json
        meta_content = json.dumps(setup_metadata, indent=2)
        meta_path = root / "run_metadata.json"
        meta_path.write_text(meta_content, encoding="utf-8")
        setup_json_path = stat_dir / "run_setup.json"
        setup_json_path.write_text(meta_content, encoding="utf-8")
        artifacts["run_metadata"] = str(meta_path)
        artifacts["run_setup_json"] = str(setup_json_path)
        artifacts["figures_dir"] = str(figures_dir)

        return artifacts

    def save_rq2_results(
        self,
        *,
        run_dir: str,
        stressor_name: str,
        setup_metadata: dict[str, Any],
        unit_results: Sequence[RQ2UnitResult],
        noise_summaries: Sequence[RQ2NoiseLevelSummary],
        degradation_summaries: Sequence[RQ2DegradationSummary],
        statistical_reports: Sequence[StatisticalTestReport],
    ) -> dict[str, str]:
        root = Path(run_dir)
        folds_dir = root / "folds"
        stat_dir = root / "statistic"
        figures_dir = stat_dir / "figures"
        folds_dir.mkdir(parents=True, exist_ok=True)
        figures_dir.mkdir(parents=True, exist_ok=True)

        artifacts: dict[str, str] = {}

        # 1. Per-model raw fold CSV: folds/{model}_{stressor}_rq2_experiment.csv
        by_model: dict[str, list[RQ2UnitResult]] = defaultdict(list)
        for unit in unit_results:
            by_model[unit.model_name].append(unit)

        fold_fields = [
            "run_id",
            "dataset",
            "model",
            "model_family",
            "deterministic",
            "stressor",
            "noise_level",
            "kfold",
            "seed",
            "status",
            "threshold",
            "aucroc",
            "aucpr",
            "accuracy",
            "mcc",
            "f1",
            "precision",
            "recall",
            "time_train",
            "time_test",
            "time_total",
            "peak_memory_mb",
            "memory_delta_mb",
            "error_message",
        ]

        for model_name, units in sorted(by_model.items()):
            rows = []
            for u in units:
                m = u.metrics
                r = u.resources
                rows.append(
                    {
                        "run_id": u.run_id,
                        "dataset": u.dataset_name,
                        "model": u.model_name,
                        "model_family": u.model_family,
                        "deterministic": u.deterministic,
                        "stressor": u.stressor,
                        "noise_level": _fmt(u.noise_level),
                        "kfold": u.fold_index,
                        "seed": u.seed,
                        "status": u.status,
                        "threshold": _fmt(u.threshold),
                        "aucroc": _fmt(m.aucroc if m else None),
                        "aucpr": _fmt(m.aucpr if m else None),
                        "accuracy": _fmt(m.accuracy if m else None),
                        "mcc": _fmt(m.mcc if m else None),
                        "f1": _fmt(m.f1 if m else None),
                        "precision": _fmt(m.precision if m else None),
                        "recall": _fmt(m.recall if m else None),
                        "time_train": _fmt(r.time_train if r else None),
                        "time_test": _fmt(r.time_test if r else None),
                        "time_total": _fmt(r.time_total if r else None),
                        "peak_memory_mb": _fmt(r.peak_memory_mb if r else None, decimals=3),
                        "memory_delta_mb": _fmt(r.memory_delta_mb if r else None, decimals=3),
                        "error_message": u.error_message or "",
                    }
                )
            csv_path = folds_dir / f"{model_name}_{stressor_name}_rq2_experiment.csv"
            self._write_csv(csv_path, fold_fields, rows)
            artifacts[f"folds_{model_name}"] = str(csv_path)

        # 2. statistic/{stressor}_by_noise_level_summary.csv
        noise_fields = [
            "model",
            "stressor",
            "noise_level",
            "n_datasets",
            "n_units",
            "aucroc_mean",
            "aucroc_std",
            "aucpr_mean",
            "aucpr_std",
            "accuracy_mean",
            "accuracy_std",
            "mcc_mean",
            "mcc_std",
            "f1_mean",
            "f1_std",
            "precision_mean",
            "precision_std",
            "recall_mean",
            "recall_std",
            "time_train_mean",
            "time_test_mean",
            "time_total_mean",
        ]
        noise_rows = []
        for s in noise_summaries:
            noise_rows.append(
                {
                    "model": s.model_name,
                    "stressor": s.stressor,
                    "noise_level": _fmt(s.noise_level),
                    "n_datasets": s.n_datasets,
                    "n_units": s.n_units,
                    "aucroc_mean": _fmt(s.aucroc_mean),
                    "aucroc_std": _fmt(s.aucroc_std),
                    "aucpr_mean": _fmt(s.aucpr_mean),
                    "aucpr_std": _fmt(s.aucpr_std),
                    "accuracy_mean": _fmt(s.accuracy_mean),
                    "accuracy_std": _fmt(s.accuracy_std),
                    "mcc_mean": _fmt(s.mcc_mean),
                    "mcc_std": _fmt(s.mcc_std),
                    "f1_mean": _fmt(s.f1_mean),
                    "f1_std": _fmt(s.f1_std),
                    "precision_mean": _fmt(s.precision_mean),
                    "precision_std": _fmt(s.precision_std),
                    "recall_mean": _fmt(s.recall_mean),
                    "recall_std": _fmt(s.recall_std),
                    "time_train_mean": _fmt(s.time_train_mean),
                    "time_test_mean": _fmt(s.time_test_mean),
                    "time_total_mean": _fmt(s.time_total_mean),
                }
            )
        noise_csv_path = stat_dir / f"{stressor_name}_by_noise_level_summary.csv"
        self._write_csv(noise_csv_path, noise_fields, noise_rows)
        artifacts[f"{stressor_name}_noise_summary_csv"] = str(noise_csv_path)

        # 3. statistic/{stressor}_relative_degradation.csv
        degrad_fields = [
            "model",
            "stressor",
            "noise_level",
            "delta_aucroc",
            "delta_aucpr",
            "delta_f1",
            "retention_rate_aucroc",
            "retention_rate_aucpr",
        ]
        degrad_rows = []
        for d in degradation_summaries:
            degrad_rows.append(
                {
                    "model": d.model_name,
                    "stressor": d.stressor,
                    "noise_level": _fmt(d.noise_level),
                    "delta_aucroc": _fmt(d.delta_aucroc),
                    "delta_aucpr": _fmt(d.delta_aucpr),
                    "delta_f1": _fmt(d.delta_f1),
                    "retention_rate_aucroc": _fmt(d.retention_rate_aucroc),
                    "retention_rate_aucpr": _fmt(d.retention_rate_aucpr),
                }
            )
        degrad_csv_path = stat_dir / f"{stressor_name}_relative_degradation.csv"
        self._write_csv(degrad_csv_path, degrad_fields, degrad_rows)
        artifacts[f"{stressor_name}_degradation_csv"] = str(degrad_csv_path)

        # 4. statistic/{stressor}_statistical_tests.csv & json
        stat_fields = [
            "metric",
            "reference_model",
            "baseline_name",
            "n_datasets",
            "n_models",
            "friedman_stat",
            "friedman_p",
            "nemenyi_cd",
            "ref_avg_rank",
            "baseline_avg_rank",
            "wilcoxon_stat",
            "p_value_raw",
            "p_value_holm",
            "significant_holm",
            "wins",
            "ties",
            "losses",
            "mean_diff",
        ]
        stat_rows = []
        for report in statistical_reports:
            for pw in report.pairwise_wilcoxon:
                stat_rows.append(
                    {
                        "metric": report.metric,
                        "reference_model": pw.reference_model,
                        "baseline_name": pw.baseline_name,
                        "n_datasets": pw.n_datasets,
                        "n_models": report.n_models,
                        "friedman_stat": _fmt(report.friedman_stat),
                        "friedman_p": _fmt(report.friedman_p),
                        "nemenyi_cd": _fmt(report.nemenyi_cd),
                        "ref_avg_rank": _fmt(report.avg_ranks.get(pw.reference_model), decimals=3),
                        "baseline_avg_rank": _fmt(report.avg_ranks.get(pw.baseline_name), decimals=3),
                        "wilcoxon_stat": _fmt(pw.statistic),
                        "p_value_raw": _fmt(pw.p_value_raw),
                        "p_value_holm": _fmt(pw.p_value_holm),
                        "significant_holm": pw.significant_holm,
                        "wins": pw.wins,
                        "ties": pw.ties,
                        "losses": pw.losses,
                        "mean_diff": _fmt(pw.mean_diff),
                    }
                )
        stat_csv_path = stat_dir / f"{stressor_name}_statistical_tests.csv"
        self._write_csv(stat_csv_path, stat_fields, stat_rows)
        artifacts[f"{stressor_name}_stat_tests_csv"] = str(stat_csv_path)

        # 5. Metadata
        meta_content = json.dumps(setup_metadata, indent=2)
        meta_path = root / "setup_metadata.json"
        meta_path.write_text(meta_content, encoding="utf-8")
        setup_json_path = stat_dir / "run_setup.json"
        setup_json_path.write_text(meta_content, encoding="utf-8")
        artifacts[f"{stressor_name}_metadata"] = str(meta_path)
        artifacts[f"{stressor_name}_run_setup_json"] = str(setup_json_path)
        artifacts["figures_dir"] = str(figures_dir)

        return artifacts

    def save_rq3_results(
        self,
        *,
        run_dir: str,
        archetype: str,
        setup_metadata: dict[str, Any],
        unit_results: Sequence[RQ3UnitResult],
        kfold_summaries: Sequence[ModelKFoldSummary],
        total_summaries: Sequence[DatasetModelSummary],
        statistical_reports: Sequence[StatisticalTestReport],
    ) -> dict[str, str]:
        """Persist RQ3 folds and statistic tables for one synthetic archetype."""
        root = Path(run_dir)
        folds_dir = root / "folds"
        stat_dir = root / "statistic"
        figures_dir = stat_dir / "figures"
        folds_dir.mkdir(parents=True, exist_ok=True)
        figures_dir.mkdir(parents=True, exist_ok=True)

        artifacts: dict[str, str] = {}

        # 1. Per-model raw fold/seed results: folds/{model_name}_rq3_experiment.csv
        by_model: dict[str, list[RQ3UnitResult]] = defaultdict(list)
        for unit in unit_results:
            by_model[unit.model_name].append(unit)

        fold_fields = [
            "run_id",
            "dataset",
            "archetype",
            "model",
            "model_family",
            "deterministic",
            "kfold",
            "seed",
            "status",
            "threshold",
            "aucroc",
            "aucpr",
            "accuracy",
            "mcc",
            "f1",
            "precision",
            "recall",
            "time_train",
            "time_test",
            "time_total",
            "peak_memory_mb",
            "memory_delta_mb",
            "error_message",
        ]
        for model_name, units in sorted(by_model.items()):
            rows = []
            for u in units:
                m = u.metrics
                r = u.resources
                rows.append(
                    {
                        "run_id": u.run_id,
                        "dataset": u.dataset_name,
                        "archetype": u.archetype,
                        "model": u.model_name,
                        "model_family": u.model_family,
                        "deterministic": u.deterministic,
                        "kfold": u.fold_index,
                        "seed": u.seed,
                        "status": u.status,
                        "threshold": _fmt(u.threshold),
                        "aucroc": _fmt(m.aucroc if m else None),
                        "aucpr": _fmt(m.aucpr if m else None),
                        "accuracy": _fmt(m.accuracy if m else None),
                        "mcc": _fmt(m.mcc if m else None),
                        "f1": _fmt(m.f1 if m else None),
                        "precision": _fmt(m.precision if m else None),
                        "recall": _fmt(m.recall if m else None),
                        "time_train": _fmt(r.time_train if r else None),
                        "time_test": _fmt(r.time_test if r else None),
                        "time_total": _fmt(r.time_total if r else None),
                        "peak_memory_mb": _fmt(r.peak_memory_mb if r else None, decimals=3),
                        "memory_delta_mb": _fmt(r.memory_delta_mb if r else None, decimals=3),
                        "error_message": u.error_message or "",
                    }
                )
            csv_path = folds_dir / f"{model_name}_rq3_experiment.csv"
            self._write_csv(csv_path, fold_fields, rows)
            artifacts[f"{archetype}_folds_{model_name}"] = str(csv_path)

        # 2. statistic/models_kfold_summary.csv
        kfold_fields = [
            "dataset",
            "model",
            "kfold",
            "n_seeds",
            "aucroc_mean",
            "aucroc_std",
            "aucpr_mean",
            "aucpr_std",
            "accuracy_mean",
            "accuracy_std",
            "mcc_mean",
            "mcc_std",
            "f1_mean",
            "f1_std",
            "precision_mean",
            "precision_std",
            "recall_mean",
            "recall_std",
            "time_train_mean",
            "time_test_mean",
            "time_total_mean",
            "peak_memory_mb_mean",
            "memory_delta_mb_mean",
        ]
        kfold_rows = [
            {
                "dataset": k.dataset_name,
                "model": k.model_name,
                "kfold": k.fold_index,
                "n_seeds": k.n_seeds,
                "aucroc_mean": _fmt(k.aucroc_mean),
                "aucroc_std": _fmt(k.aucroc_std),
                "aucpr_mean": _fmt(k.aucpr_mean),
                "aucpr_std": _fmt(k.aucpr_std),
                "accuracy_mean": _fmt(k.accuracy_mean),
                "accuracy_std": _fmt(k.accuracy_std),
                "mcc_mean": _fmt(k.mcc_mean),
                "mcc_std": _fmt(k.mcc_std),
                "f1_mean": _fmt(k.f1_mean),
                "f1_std": _fmt(k.f1_std),
                "precision_mean": _fmt(k.precision_mean),
                "precision_std": _fmt(k.precision_std),
                "recall_mean": _fmt(k.recall_mean),
                "recall_std": _fmt(k.recall_std),
                "time_train_mean": _fmt(k.time_train_mean),
                "time_test_mean": _fmt(k.time_test_mean),
                "time_total_mean": _fmt(k.time_total_mean),
                "peak_memory_mb_mean": _fmt(k.peak_memory_mb_mean, decimals=3),
                "memory_delta_mb_mean": _fmt(k.memory_delta_mb_mean, decimals=3),
            }
            for k in kfold_summaries
        ]
        kfold_path = stat_dir / "models_kfold_summary.csv"
        self._write_csv(kfold_path, kfold_fields, kfold_rows)
        artifacts[f"{archetype}_kfold_summary"] = str(kfold_path)

        # 3. statistic/models_total_summary.csv
        total_fields = [
            "dataset",
            "model",
            "n_folds",
            "n_seeds",
            "aucroc_mean",
            "aucroc_std",
            "aucpr_mean",
            "aucpr_std",
            "accuracy_mean",
            "accuracy_std",
            "mcc_mean",
            "mcc_std",
            "f1_mean",
            "f1_std",
            "precision_mean",
            "precision_std",
            "recall_mean",
            "recall_std",
            "time_train_mean",
            "time_test_mean",
            "time_total_mean",
            "peak_memory_mb_mean",
            "memory_delta_mb_mean",
        ]
        total_rows = [
            {
                "dataset": t.dataset_name,
                "model": t.model_name,
                "n_folds": t.n_folds,
                "n_seeds": t.n_seeds,
                "aucroc_mean": _fmt(t.aucroc_mean),
                "aucroc_std": _fmt(t.aucroc_std),
                "aucpr_mean": _fmt(t.aucpr_mean),
                "aucpr_std": _fmt(t.aucpr_std),
                "accuracy_mean": _fmt(t.accuracy_mean),
                "accuracy_std": _fmt(t.accuracy_std),
                "mcc_mean": _fmt(t.mcc_mean),
                "mcc_std": _fmt(t.mcc_std),
                "f1_mean": _fmt(t.f1_mean),
                "f1_std": _fmt(t.f1_std),
                "precision_mean": _fmt(t.precision_mean),
                "precision_std": _fmt(t.precision_std),
                "recall_mean": _fmt(t.recall_mean),
                "recall_std": _fmt(t.recall_std),
                "time_train_mean": _fmt(t.time_train_mean),
                "time_test_mean": _fmt(t.time_test_mean),
                "time_total_mean": _fmt(t.time_total_mean),
                "peak_memory_mb_mean": _fmt(t.peak_memory_mb_mean, decimals=3),
                "memory_delta_mb_mean": _fmt(t.memory_delta_mb_mean, decimals=3),
            }
            for t in total_summaries
        ]
        total_path = stat_dir / "models_total_summary.csv"
        self._write_csv(total_path, total_fields, total_rows)
        artifacts[f"{archetype}_total_summary"] = str(total_path)

        # 4. statistic/friedman_nemenyi_wilcoxon.json & .csv
        stat_json_path = stat_dir / "friedman_nemenyi_wilcoxon.json"
        stat_json_path.write_text(
            json.dumps([asdict(r) for r in statistical_reports], indent=2),
            encoding="utf-8",
        )
        artifacts[f"{archetype}_stat_json"] = str(stat_json_path)

        stat_fields = [
            "metric",
            "reference_model",
            "baseline_name",
            "n_datasets",
            "n_models",
            "friedman_stat",
            "friedman_p",
            "nemenyi_cd",
            "ref_avg_rank",
            "baseline_avg_rank",
            "wilcoxon_stat",
            "p_value_raw",
            "p_value_holm",
            "significant_holm",
            "wins",
            "ties",
            "losses",
            "mean_diff",
        ]
        stat_rows = []
        for report in statistical_reports:
            for pw in report.pairwise_wilcoxon:
                stat_rows.append(
                    {
                        "metric": report.metric,
                        "reference_model": pw.reference_model,
                        "baseline_name": pw.baseline_name,
                        "n_datasets": pw.n_datasets,
                        "n_models": report.n_models,
                        "friedman_stat": _fmt(report.friedman_stat),
                        "friedman_p": _fmt(report.friedman_p),
                        "nemenyi_cd": _fmt(report.nemenyi_cd),
                        "ref_avg_rank": _fmt(report.avg_ranks.get(pw.reference_model), decimals=3),
                        "baseline_avg_rank": _fmt(report.avg_ranks.get(pw.baseline_name), decimals=3),
                        "wilcoxon_stat": _fmt(pw.statistic),
                        "p_value_raw": _fmt(pw.p_value_raw),
                        "p_value_holm": _fmt(pw.p_value_holm),
                        "significant_holm": pw.significant_holm,
                        "wins": pw.wins,
                        "ties": pw.ties,
                        "losses": pw.losses,
                        "mean_diff": _fmt(pw.mean_diff),
                    }
                )
        stat_csv_path = stat_dir / "friedman_nemenyi_wilcoxon.csv"
        self._write_csv(stat_csv_path, stat_fields, stat_rows)
        artifacts[f"{archetype}_stat_csv"] = str(stat_csv_path)

        setup_json_path = stat_dir / "run_setup.json"
        setup_json_path.write_text(json.dumps(setup_metadata, indent=2), encoding="utf-8")
        artifacts[f"{archetype}_run_setup_json"] = str(setup_json_path)
        artifacts[f"{archetype}_figures_dir"] = str(figures_dir)
        return artifacts

    def save_rq3_cross_archetype_summary(
        self,
        *,
        run_dir: str,
        setup_metadata: dict[str, Any],
        archetype_summaries: Sequence[RQ3ArchetypeSummary],
    ) -> dict[str, str]:
        """Persist unified cross-archetype comparison tables under summary/."""
        root = Path(run_dir)
        summary_dir = root / "summary"
        figs_dir = summary_dir / "figures"
        summary_dir.mkdir(parents=True, exist_ok=True)
        figs_dir.mkdir(parents=True, exist_ok=True)

        artifacts: dict[str, str] = {}

        fields = [
            "model",
            "archetype",
            "n_datasets",
            "n_units",
            "aucroc_mean",
            "aucroc_std",
            "aucpr_mean",
            "aucpr_std",
            "accuracy_mean",
            "accuracy_std",
            "mcc_mean",
            "mcc_std",
            "f1_mean",
            "f1_std",
            "precision_mean",
            "precision_std",
            "recall_mean",
            "recall_std",
            "time_train_mean",
            "time_test_mean",
            "time_total_mean",
        ]
        rows = [
            {
                "model": s.model_name,
                "archetype": s.archetype,
                "n_datasets": s.n_datasets,
                "n_units": s.n_units,
                "aucroc_mean": _fmt(s.aucroc_mean),
                "aucroc_std": _fmt(s.aucroc_std),
                "aucpr_mean": _fmt(s.aucpr_mean),
                "aucpr_std": _fmt(s.aucpr_std),
                "accuracy_mean": _fmt(s.accuracy_mean),
                "accuracy_std": _fmt(s.accuracy_std),
                "mcc_mean": _fmt(s.mcc_mean),
                "mcc_std": _fmt(s.mcc_std),
                "f1_mean": _fmt(s.f1_mean),
                "f1_std": _fmt(s.f1_std),
                "precision_mean": _fmt(s.precision_mean),
                "precision_std": _fmt(s.precision_std),
                "recall_mean": _fmt(s.recall_mean),
                "recall_std": _fmt(s.recall_std),
                "time_train_mean": _fmt(s.time_train_mean),
                "time_test_mean": _fmt(s.time_test_mean),
                "time_total_mean": _fmt(s.time_total_mean),
            }
            for s in archetype_summaries
        ]
        summary_csv = summary_dir / "archetype_model_summary.csv"
        self._write_csv(summary_csv, fields, rows)
        artifacts["cross_archetype_summary_csv"] = str(summary_csv)

        # Cross-archetype average rank/score table across archetypes
        by_model: dict[str, list[RQ3ArchetypeSummary]] = defaultdict(list)
        for s in archetype_summaries:
            by_model[s.model_name].append(s)

        rank_fields = [
            "model",
            "n_archetypes",
            "aucroc_mean_across_archetypes",
            "aucpr_mean_across_archetypes",
            "f1_mean_across_archetypes",
            "mcc_mean_across_archetypes",
        ]
        rank_rows = []
        for model_name, items in sorted(by_model.items()):
            rocs = [i.aucroc_mean for i in items if i.aucroc_mean is not None]
            prs = [i.aucpr_mean for i in items if i.aucpr_mean is not None]
            f1s = [i.f1_mean for i in items]
            mccs = [i.mcc_mean for i in items]
            rank_rows.append(
                {
                    "model": model_name,
                    "n_archetypes": len(items),
                    "aucroc_mean_across_archetypes": _fmt(float(np.mean(rocs)) if rocs else None),
                    "aucpr_mean_across_archetypes": _fmt(float(np.mean(prs)) if prs else None),
                    "f1_mean_across_archetypes": _fmt(float(np.mean(f1s)) if f1s else None),
                    "mcc_mean_across_archetypes": _fmt(float(np.mean(mccs)) if mccs else None),
                }
            )
        rank_csv = summary_dir / "cross_archetype_ranking.csv"
        self._write_csv(rank_csv, rank_fields, rank_rows)
        artifacts["cross_archetype_ranking_csv"] = str(rank_csv)

        meta_path = root / "setup_metadata.json"
        meta_path.write_text(json.dumps(setup_metadata, indent=2), encoding="utf-8")
        artifacts["setup_metadata_json"] = str(meta_path)
        artifacts["summary_figures_dir"] = str(figs_dir)
        return artifacts

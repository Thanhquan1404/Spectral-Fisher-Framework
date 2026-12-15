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
    RQ4CrossHostCalibration,
    RQ4ModelEfficiencySummary,
    RQ4ScaleSummary,
    RQ4ScalingExponent,
    RQ4UnitResult,
    StatisticalTestReport,
)


def _build_rq4_environment_protocol_md(
    setup_metadata: dict[str, Any],
    *,
    cross_host_calibrations: Sequence[RQ4CrossHostCalibration] = (),
) -> str:
    """Generate Markdown environment and run-count protocol disclosure (no LaTeX)."""
    n_splits = int(setup_metadata.get("n_splits", 5))
    timing_repeats = int(setup_metadata.get("timing_repeats", 5))
    warmup_runs = int(setup_metadata.get("warmup_runs", 1))
    total_timed = n_splits * timing_repeats
    rq4_mode = str(setup_metadata.get("rq4_mode", "donors_ladder"))
    fit_timeout = setup_metadata.get("fit_timeout_sec")
    predict_timeout = setup_metadata.get("predict_timeout_sec")
    hosts: dict[str, dict[str, Any]] = dict(setup_metadata.get("hosts", {}))
    model_hosts: dict[str, str] = dict(setup_metadata.get("model_hosts", {}))
    exec_policy = setup_metadata.get("execution_policy")
    parallel_cal = setup_metadata.get("parallel_calibration")
    parallel_cals = setup_metadata.get("parallel_calibrations", {})

    md_lines = [
        "# RQ4 Experimental Environment & Run-Count Protocol",
        "",
        f"- **Scenario Mode:** `{rq4_mode}`",
        f"- **Timed Runs per Setting:** `{n_splits}` stratified folds x `{timing_repeats}` repeats = **`{total_timed}` timed runs** (+ `{warmup_runs}` untimed warmup run)",
        f"- **Timeout Guards:** `fit_timeout_sec={fit_timeout}`, `predict_timeout_sec={predict_timeout}`",
    ]
    if isinstance(exec_policy, dict):
        md_lines.append(
            f"- **Execution Policy:** `{exec_policy.get('mode', 'adaptive_hybrid')}` "
            f"(`model_threads={exec_policy.get('model_threads', 1)}`, "
            f"`cpu_workers={exec_policy.get('resolved_cpu_workers', 1)}` for N <= {exec_policy.get('parallel_max_samples', 25000):,}, "
            f"strict `W=1` above; `heap_drift_recycle_mb={exec_policy.get('heap_drift_recycle_mb', 64.0)}`)"
        )
    if isinstance(parallel_cal, dict):
        md_lines.append(
            f"- **Parallel Drift Calibration:** `status={parallel_cal.get('status')}` | "
            f"`effective_workers={parallel_cal.get('effective_workers')}` | "
            f"`drift_pct={parallel_cal.get('drift_pct')}` | {parallel_cal.get('notes', '')}"
        )
    elif isinstance(parallel_cals, dict) and parallel_cals:
        for h_k, cal_d in sorted(parallel_cals.items()):
            md_lines.append(
                f"- **Parallel Drift Calibration (`{h_k}`):** `status={cal_d.get('status')}` | "
                f"`effective_workers={cal_d.get('effective_workers')}` | `drift_pct={cal_d.get('drift_pct')}`"
            )

    md_lines.extend(["", "## Execution Hosts"])
    if not hosts:
        hw = setup_metadata.get("hardware_details", {})
        if hw:
            hosts[str(setup_metadata.get("host_tag", "default"))] = hw

    for h_tag, hw in sorted(hosts.items()):
        os_str = f"{hw.get('os_name', 'Unknown')} {hw.get('os_release', '')}".strip()
        cpu_str = hw.get("cpu_brand") or f"{hw.get('cpu_count', '?')} logical cores"
        cores_str = (
            f"{hw.get('cpu_physical_cores')} physical / {hw.get('cpu_count')} logical cores"
            if hw.get("cpu_physical_cores")
            else f"{hw.get('cpu_count', '?')} logical cores"
        )
        ram_str = f"{hw.get('host_ram_gb')} GB RAM" if hw.get("host_ram_gb") else "RAM unknown"
        gpu_str = (
            f"{hw.get('gpu_name')} ({hw.get('gpu_vram_gb')} GB VRAM, CUDA {hw.get('cuda_version')})"
            if hw.get("gpu_name")
            else "CPU-only"
        )
        libs = hw.get("library_versions", {})
        lib_str = ", ".join(f"{k}=={v}" for k, v in libs.items() if v is not None)
        assigned_models = sorted(m for m, ht in model_hosts.items() if ht == h_tag)
        md_lines.extend(
            [
                f"### Host `{h_tag}`",
                f"- **OS:** {os_str}",
                f"- **CPU:** {cpu_str} ({cores_str})",
                f"- **Host Memory:** {ram_str}",
                f"- **GPU:** {gpu_str}",
                f"- **Python:** `{hw.get('python_version', 'unknown')}`",
                f"- **Libraries:** {lib_str or 'N/A'}",
                f"- **Models Executed:** {', '.join(assigned_models) if assigned_models else 'All active models'}",
                "",
            ]
        )

    if cross_host_calibrations:
        md_lines.extend(["## Cross-Host Calibration Anchor", ""])
        for cal in cross_host_calibrations:
            md_lines.append(
                f"- `{cal.model_name}` on `{cal.dataset_name}` (N={cal.sample_size:,}): "
                f"`{cal.host_a}` train={cal.host_a_train_sec:.4f}s vs `{cal.host_b}` train={cal.host_b_train_sec:.4f}s "
                f"(ratio={cal.train_ratio_a_over_b:.2f}x); "
                f"test={cal.host_a_test_sec:.4f}s vs {cal.host_b_test_sec:.4f}s (ratio={cal.test_ratio_a_over_b:.2f}x)"
            )
        md_lines.append("")

    return "\n".join(md_lines)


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

    def save_rq4_results(
        self,
        *,
        run_dir: str,
        rq4_mode: str,
        setup_metadata: dict[str, Any],
        unit_results: Sequence[RQ4UnitResult],
        scale_summaries: Sequence[RQ4ScaleSummary],
        efficiency_summaries: Sequence[RQ4ModelEfficiencySummary] = (),
        scaling_exponents: Sequence[RQ4ScalingExponent] = (),
        cross_host_calibrations: Sequence[RQ4CrossHostCalibration] = (),
    ) -> dict[str, str]:
        """Persist RQ4 folds CSVs, statistical summaries, scaling exponents, and protocol docs."""
        root = Path(run_dir)
        folds_dir = root / "folds"
        stat_dir = root / "statistic"
        figures_dir = stat_dir / "figures"
        folds_dir.mkdir(parents=True, exist_ok=True)
        figures_dir.mkdir(parents=True, exist_ok=True)

        artifacts: dict[str, str] = {}

        # 1. Per-model raw fold/repeat results
        by_model: dict[str, list[RQ4UnitResult]] = defaultdict(list)
        for u in unit_results:
            by_model[u.model_name].append(u)

        fold_fields = [
            "run_id",
            "rq4_mode",
            "dataset",
            "sample_size",
            "n_train_samples",
            "n_test_samples",
            "n_features",
            "model",
            "model_family",
            "deterministic",
            "kfold",
            "repeat_index",
            "seed",
            "host_tag",
            "execution_device",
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
            "peak_memory_delta_mb",
            "peak_vram_mb",
            "train_throughput_sps",
            "test_throughput_sps",
            "baseline_rss_mb",
            "load_time_sec",
            "load_peak_rss_mb",
            "load_memory_delta_mb",
            "fit_peak_rss_mb",
            "fit_memory_delta_mb",
            "fit_peak_memory_delta_mb",
            "fit_peak_vram_mb",
            "predict_peak_rss_mb",
            "predict_memory_delta_mb",
            "predict_peak_memory_delta_mb",
            "predict_peak_vram_mb",
            "worker_core_id",
            "model_threads",
            "concurrent_workers",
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
                        "rq4_mode": u.rq4_mode,
                        "dataset": u.dataset_name,
                        "sample_size": u.sample_size,
                        "n_train_samples": u.n_train_samples,
                        "n_test_samples": u.n_test_samples,
                        "n_features": u.n_features,
                        "model": u.model_name,
                        "model_family": u.model_family,
                        "deterministic": u.deterministic,
                        "kfold": u.fold_index,
                        "repeat_index": u.repeat_index,
                        "seed": u.seed,
                        "host_tag": u.host_tag,
                        "execution_device": u.execution_device,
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
                        "peak_memory_delta_mb": _fmt(r.peak_memory_delta_mb if r else None, decimals=3),
                        "peak_vram_mb": _fmt(r.peak_vram_mb if r else None, decimals=3),
                        "train_throughput_sps": _fmt(r.train_throughput_sps if r else None, decimals=2),
                        "test_throughput_sps": _fmt(r.test_throughput_sps if r else None, decimals=2),
                        "baseline_rss_mb": _fmt(r.baseline_rss_mb if r else None, decimals=3),
                        "load_time_sec": _fmt(r.load_time_sec if r else None),
                        "load_peak_rss_mb": _fmt(r.load_peak_rss_mb if r else None, decimals=3),
                        "load_memory_delta_mb": _fmt(r.load_memory_delta_mb if r else None, decimals=3),
                        "fit_peak_rss_mb": _fmt(r.fit_peak_rss_mb if r else None, decimals=3),
                        "fit_memory_delta_mb": _fmt(r.fit_memory_delta_mb if r else None, decimals=3),
                        "fit_peak_memory_delta_mb": _fmt(r.fit_peak_memory_delta_mb if r else None, decimals=3),
                        "fit_peak_vram_mb": _fmt(r.fit_peak_vram_mb if r else None, decimals=3),
                        "predict_peak_rss_mb": _fmt(r.predict_peak_rss_mb if r else None, decimals=3),
                        "predict_memory_delta_mb": _fmt(r.predict_memory_delta_mb if r else None, decimals=3),
                        "predict_peak_memory_delta_mb": _fmt(r.predict_peak_memory_delta_mb if r else None, decimals=3),
                        "predict_peak_vram_mb": _fmt(r.predict_peak_vram_mb if r else None, decimals=3),
                        "worker_core_id": r.worker_core_id if (r and r.worker_core_id is not None) else "",
                        "model_threads": r.model_threads if (r and r.model_threads is not None) else "",
                        "concurrent_workers": r.concurrent_workers if (r and r.concurrent_workers is not None) else "",
                        "error_message": u.error_message or "",
                    }
                )
            csv_path = folds_dir / f"{model_name}_rq4_{rq4_mode}.csv"
            self._write_csv(csv_path, fold_fields, rows)
            artifacts[f"folds_{model_name}"] = str(csv_path)

        # 2. Scale / per-dataset summary CSV
        scale_fields = [
            "dataset",
            "sample_size",
            "n_train_samples",
            "n_test_samples",
            "n_features",
            "model",
            "model_family",
            "host_tag",
            "execution_device",
            "n_runs_ok",
            "n_runs_total",
            "failure_status",
            "time_train_mean",
            "time_train_std",
            "time_train_median",
            "time_train_iqr",
            "time_test_mean",
            "time_test_std",
            "time_test_median",
            "time_test_iqr",
            "time_total_mean",
            "time_total_std",
            "peak_memory_mb_mean",
            "peak_memory_mb_std",
            "memory_delta_mb_mean",
            "peak_memory_delta_mb_mean",
            "peak_memory_delta_mb_std",
            "peak_vram_mb_mean",
            "train_throughput_sps_mean",
            "test_throughput_sps_mean",
            "aucroc_mean",
            "aucroc_std",
            "aucpr_mean",
            "aucpr_std",
            "f1_mean",
            "recall_mean",
            "load_time_mean",
            "load_memory_delta_mb_mean",
            "fit_peak_rss_mb_mean",
            "fit_peak_memory_delta_mb_mean",
            "predict_peak_rss_mb_mean",
            "predict_peak_memory_delta_mb_mean",
        ]
        scale_rows = [
            {
                "dataset": s.dataset_name,
                "sample_size": s.sample_size,
                "n_train_samples": s.n_train_samples,
                "n_test_samples": s.n_test_samples,
                "n_features": s.n_features,
                "model": s.model_name,
                "model_family": s.model_family,
                "host_tag": s.host_tag,
                "execution_device": s.execution_device,
                "n_runs_ok": s.n_runs_ok,
                "n_runs_total": s.n_runs_total,
                "failure_status": s.failure_status or "",
                "time_train_mean": _fmt(s.time_train_mean),
                "time_train_std": _fmt(s.time_train_std),
                "time_train_median": _fmt(s.time_train_median),
                "time_train_iqr": _fmt(s.time_train_iqr),
                "time_test_mean": _fmt(s.time_test_mean),
                "time_test_std": _fmt(s.time_test_std),
                "time_test_median": _fmt(s.time_test_median),
                "time_test_iqr": _fmt(s.time_test_iqr),
                "time_total_mean": _fmt(s.time_total_mean),
                "time_total_std": _fmt(s.time_total_std),
                "peak_memory_mb_mean": _fmt(s.peak_memory_mb_mean, decimals=3),
                "peak_memory_mb_std": _fmt(s.peak_memory_mb_std, decimals=3),
                "memory_delta_mb_mean": _fmt(s.memory_delta_mb_mean, decimals=3),
                "peak_memory_delta_mb_mean": _fmt(s.peak_memory_delta_mb_mean, decimals=3),
                "peak_memory_delta_mb_std": _fmt(s.peak_memory_delta_mb_std, decimals=3),
                "peak_vram_mb_mean": _fmt(s.peak_vram_mb_mean, decimals=3),
                "train_throughput_sps_mean": _fmt(s.train_throughput_sps_mean, decimals=2),
                "test_throughput_sps_mean": _fmt(s.test_throughput_sps_mean, decimals=2),
                "aucroc_mean": _fmt(s.aucroc_mean),
                "aucroc_std": _fmt(s.aucroc_std),
                "aucpr_mean": _fmt(s.aucpr_mean),
                "aucpr_std": _fmt(s.aucpr_std),
                "f1_mean": _fmt(s.f1_mean),
                "recall_mean": _fmt(s.recall_mean),
                "load_time_mean": _fmt(s.load_time_mean),
                "load_memory_delta_mb_mean": _fmt(s.load_memory_delta_mb_mean, decimals=3),
                "fit_peak_rss_mb_mean": _fmt(s.fit_peak_rss_mb_mean, decimals=3),
                "fit_peak_memory_delta_mb_mean": _fmt(s.fit_peak_memory_delta_mb_mean, decimals=3),
                "predict_peak_rss_mb_mean": _fmt(s.predict_peak_rss_mb_mean, decimals=3),
                "predict_peak_memory_delta_mb_mean": _fmt(s.predict_peak_memory_delta_mb_mean, decimals=3),
            }
            for s in scale_summaries
        ]
        scale_filename = (
            "rq4b_donors_scale_summary.csv"
            if rq4_mode == "donors_ladder"
            else "rq4a_dataset_model_summary.csv"
        )
        scale_path = stat_dir / scale_filename
        self._write_csv(scale_path, scale_fields, scale_rows)
        artifacts["scale_summary_csv"] = str(scale_path)

        # 3. RQ4A efficiency summary CSV
        if efficiency_summaries:
            eff_fields = [
                "model",
                "model_family",
                "host_tag",
                "execution_device",
                "n_datasets",
                "n_runs_ok",
                "time_train_mean",
                "time_train_std",
                "time_test_mean",
                "time_test_std",
                "time_total_mean",
                "time_total_std",
                "peak_memory_mb_mean",
                "memory_delta_mb_mean",
                "peak_memory_delta_mb_mean",
                "peak_vram_mb_mean",
                "train_throughput_sps_mean",
                "test_throughput_sps_mean",
                "train_speedup_vs_ref",
                "test_speedup_vs_ref",
                "aucroc_mean",
                "aucpr_mean",
                "is_pareto_aucroc",
                "is_pareto_aucpr",
                "time_train_median",
                "time_train_iqr",
                "time_train_p90",
                "time_train_min",
                "time_train_max",
                "time_test_median",
                "time_test_iqr",
                "time_test_p90",
                "time_test_min",
                "time_test_max",
                "time_total_median",
                "time_total_iqr",
                "time_total_p90",
                "load_memory_delta_mb_mean",
                "fit_peak_memory_delta_mb_mean",
                "predict_peak_memory_delta_mb_mean",
            ]
            eff_rows = [
                {
                    "model": e.model_name,
                    "model_family": e.model_family,
                    "host_tag": e.host_tag,
                    "execution_device": e.execution_device,
                    "n_datasets": e.n_datasets,
                    "n_runs_ok": e.n_runs_ok,
                    "time_train_mean": _fmt(e.time_train_mean),
                    "time_train_std": _fmt(e.time_train_std),
                    "time_test_mean": _fmt(e.time_test_mean),
                    "time_test_std": _fmt(e.time_test_std),
                    "time_total_mean": _fmt(e.time_total_mean),
                    "time_total_std": _fmt(e.time_total_std),
                    "peak_memory_mb_mean": _fmt(e.peak_memory_mb_mean, decimals=3),
                    "memory_delta_mb_mean": _fmt(e.memory_delta_mb_mean, decimals=3),
                    "peak_memory_delta_mb_mean": _fmt(e.peak_memory_delta_mb_mean, decimals=3),
                    "peak_vram_mb_mean": _fmt(e.peak_vram_mb_mean, decimals=3),
                    "train_throughput_sps_mean": _fmt(e.train_throughput_sps_mean, decimals=2),
                    "test_throughput_sps_mean": _fmt(e.test_throughput_sps_mean, decimals=2),
                    "train_speedup_vs_ref": _fmt(e.train_speedup_vs_ref, decimals=3),
                    "test_speedup_vs_ref": _fmt(e.test_speedup_vs_ref, decimals=3),
                    "aucroc_mean": _fmt(e.aucroc_mean),
                    "aucpr_mean": _fmt(e.aucpr_mean),
                    "is_pareto_aucroc": e.is_pareto_aucroc,
                    "is_pareto_aucpr": e.is_pareto_aucpr,
                    "time_train_median": _fmt(e.time_train_median),
                    "time_train_iqr": _fmt(e.time_train_iqr),
                    "time_train_p90": _fmt(e.time_train_p90),
                    "time_train_min": _fmt(e.time_train_min),
                    "time_train_max": _fmt(e.time_train_max),
                    "time_test_median": _fmt(e.time_test_median),
                    "time_test_iqr": _fmt(e.time_test_iqr),
                    "time_test_p90": _fmt(e.time_test_p90),
                    "time_test_min": _fmt(e.time_test_min),
                    "time_test_max": _fmt(e.time_test_max),
                    "time_total_median": _fmt(e.time_total_median),
                    "time_total_iqr": _fmt(e.time_total_iqr),
                    "time_total_p90": _fmt(e.time_total_p90),
                    "load_memory_delta_mb_mean": _fmt(e.load_memory_delta_mb_mean, decimals=3),
                    "fit_peak_memory_delta_mb_mean": _fmt(e.fit_peak_memory_delta_mb_mean, decimals=3),
                    "predict_peak_memory_delta_mb_mean": _fmt(e.predict_peak_memory_delta_mb_mean, decimals=3),
                }
                for e in efficiency_summaries
            ]
            eff_path = stat_dir / "rq4a_model_efficiency_summary.csv"
            self._write_csv(eff_path, eff_fields, eff_rows)
            artifacts["efficiency_summary_csv"] = str(eff_path)

        # 4. RQ4B scaling exponents CSV
        if scaling_exponents:
            exp_fields = [
                "model",
                "model_family",
                "phase",
                "alpha",
                "intercept_log10",
                "r_squared",
                "n_points_fitted",
                "max_completed_size",
                "breakdown_size",
                "breakdown_reason",
            ]
            exp_rows = [
                {
                    "model": ex.model_name,
                    "model_family": ex.model_family,
                    "phase": ex.phase,
                    "alpha": _fmt(ex.alpha, decimals=4),
                    "intercept_log10": _fmt(ex.intercept_log10, decimals=4),
                    "r_squared": _fmt(ex.r_squared, decimals=4),
                    "n_points_fitted": ex.n_points_fitted,
                    "max_completed_size": ex.max_completed_size if ex.max_completed_size is not None else "",
                    "breakdown_size": ex.breakdown_size if ex.breakdown_size is not None else "",
                    "breakdown_reason": ex.breakdown_reason or "",
                }
                for ex in scaling_exponents
            ]
            exp_path = stat_dir / "rq4b_scaling_exponents.csv"
            self._write_csv(exp_path, exp_fields, exp_rows)
            artifacts["scaling_exponents_csv"] = str(exp_path)

        # 5. Cross-host calibration table
        if cross_host_calibrations:
            cal_fields = [
                "model",
                "rq4_mode",
                "dataset",
                "sample_size",
                "host_a",
                "host_b",
                "host_a_train_sec",
                "host_b_train_sec",
                "train_ratio_a_over_b",
                "host_a_test_sec",
                "host_b_test_sec",
                "test_ratio_a_over_b",
            ]
            cal_rows = [
                {
                    "model": c.model_name,
                    "rq4_mode": c.rq4_mode,
                    "dataset": c.dataset_name,
                    "sample_size": c.sample_size,
                    "host_a": c.host_a,
                    "host_b": c.host_b,
                    "host_a_train_sec": _fmt(c.host_a_train_sec),
                    "host_b_train_sec": _fmt(c.host_b_train_sec),
                    "train_ratio_a_over_b": _fmt(c.train_ratio_a_over_b, decimals=4),
                    "host_a_test_sec": _fmt(c.host_a_test_sec),
                    "host_b_test_sec": _fmt(c.host_b_test_sec),
                    "test_ratio_a_over_b": _fmt(c.test_ratio_a_over_b, decimals=4),
                }
                for c in cross_host_calibrations
            ]
            cal_path = stat_dir / "rq4_cross_host_calibration.csv"
            self._write_csv(cal_path, cal_fields, cal_rows)
            artifacts["cross_host_calibration_csv"] = str(cal_path)

        # 6. Environment & run-count protocol doc (Markdown only)
        env_md = _build_rq4_environment_protocol_md(
            setup_metadata, cross_host_calibrations=cross_host_calibrations
        )
        env_md_path = stat_dir / "rq4_environment_protocol.md"
        env_md_path.write_text(env_md, encoding="utf-8")
        artifacts["environment_protocol_md"] = str(env_md_path)

        # 7. Parallel calibration report & Run metadata JSON
        if isinstance(setup_metadata.get("parallel_calibration"), dict):
            cal_json_path = stat_dir / "parallel_calibration.json"
            cal_json_path.write_text(
                json.dumps(setup_metadata["parallel_calibration"], indent=2),
                encoding="utf-8",
            )
            artifacts["parallel_calibration_json"] = str(cal_json_path)

        meta_path = root / "run_metadata.json"
        meta_path.write_text(json.dumps(setup_metadata, indent=2), encoding="utf-8")
        artifacts["run_metadata_json"] = str(meta_path)
        artifacts["figures_dir"] = str(figures_dir)
        return artifacts

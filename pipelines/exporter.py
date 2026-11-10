"""
Results Exporter & Stability Aggregator for the 3-Tier Results Hierarchy.

Manages:
- Tier 1 (raw_folds): Appends granular fold records.
- Tier 2 (aggregated): Computes stability metrics (Mean, Std, CV, CI-95, Fold/Seed Variance).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List
import numpy as np
import pandas as pd

from domain.entities import FoldTrialRecord

METRIC_COLUMNS = [
    "aucroc", "aucpr", "accuracy", "mcc", "f1_score", "precision", "recall",
    "centroid_contrast_ratio", "centroid_separation_margin",
    "recall_near_5_15pct", "recall_near_15_30pct", "recall_medium_30_60pct", "recall_far_60pct_plus",
    "spectral_amplification_factor", "time_train_sec", "time_test_sec"
]


class ResultsExporter:
    """Handles serialization and aggregation across the 3-tier results directory."""

    def __init__(self, results_root: str | Path = "results"):
        self.results_root = Path(results_root).resolve()

    def record_trial(self, record: FoldTrialRecord) -> None:
        """
        Record a single fold trial into Tier 1 raw_folds and trigger Tier 2 aggregation.
        """
        # Tier 1: raw_folds/{domain}/{model}_folds.csv
        target_dir = self.results_root / record.rq_name / "raw_folds" / record.domain
        target_dir.mkdir(parents=True, exist_ok=True)
        file_path = target_dir / f"{record.model}_folds.csv"

        df_row = pd.DataFrame([record.to_dict()])
        header = not file_path.is_file()
        df_row.to_csv(file_path, mode="a", index=False, header=header)

        # Trigger automatic Tier 2 stability summary update
        self.update_stability_summary(record.rq_name, record.domain)

    def update_stability_summary(self, rq_name: str, domain: str) -> None:
        """
        Aggregate all fold records in domain into Tier 2 stability summary CSV.
        Computes Mean, Std, CV (%), CI-95, and Fold vs Seed variance decomposition.
        """
        raw_dir = self.results_root / rq_name / "raw_folds" / domain
        if not raw_dir.is_dir():
            return

        all_files = list(raw_dir.glob("*_folds.csv"))
        if not all_files:
            return

        dfs = [pd.read_csv(f) for f in all_files]
        df_combined = pd.concat(dfs, ignore_index=True)

        group_keys = ["rq_name", "domain", "dataset", "model", "noise_type", "noise_value"]
        summary_rows = []

        for keys, group in df_combined.groupby(group_keys):
            row_dict = {
                "rq_name": keys[0],
                "domain": keys[1],
                "dataset": keys[2],
                "model": keys[3],
                "noise_type": keys[4],
                "noise_value": keys[5],
                "n_runs": len(group),
                "n_seeds": group["seed"].nunique(),
                "n_folds": group["fold"].nunique(),
            }

            for col in METRIC_COLUMNS:
                if col in group.columns:
                    vals = group[col].dropna().to_numpy()
                    if len(vals) > 0:
                        mean_val = float(np.mean(vals))
                        std_val = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                        cv_val = float((std_val / max(abs(mean_val), 1e-8)) * 100.0)
                        ci95_val = float(1.96 * (std_val / np.sqrt(len(vals))))

                        row_dict[f"mean_{col}"] = round(mean_val, 4)
                        row_dict[f"std_{col}"] = round(std_val, 4)
                        row_dict[f"cv_{col}"] = round(cv_val, 2)
                        row_dict[f"ci95_{col}"] = round(ci95_val, 4)
                        row_dict[f"min_{col}"] = round(float(np.min(vals)), 4)
                        row_dict[f"max_{col}"] = round(float(np.max(vals)), 4)

                        # Variance decomposition
                        fold_means = group.groupby("fold")[col].mean().values
                        row_dict[f"fold_var_{col}"] = round(float(np.var(fold_means, ddof=1)) if len(fold_means) > 1 else 0.0, 6)

                        seed_means = group.groupby("seed")[col].mean().values
                        row_dict[f"seed_var_{col}"] = round(float(np.var(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0, 6)

            summary_rows.append(row_dict)

        agg_dir = self.results_root / rq_name / "aggregated"
        agg_dir.mkdir(parents=True, exist_ok=True)
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(agg_dir / f"{domain}_stability_summary.csv", index=False)

"""Tests for scripts/regenerate_figures.py CLI and figure regeneration capabilities."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.regenerate_figures import (
    main,
    regenerate_rq1,
    regenerate_rq2,
    _load_rq1_total_summaries,
    _load_rq2_noise_summaries,
    _load_statistical_reports_from_csv,
    _load_statistical_reports_from_json,
)
from src.infrastructure.reporting.rq2_figure_exporter import format_noise_level


def test_format_noise_level() -> None:
    # Ratios (e.g. irrelevant features, label contamination)
    assert format_noise_level(0.0, "irrelevant_features") == "0%"
    assert format_noise_level(0.01, "irrelevant_features") == "1%"
    assert format_noise_level(0.05, "irrelevant_features") == "5%"
    assert format_noise_level(0.10, "irrelevant_features") == "10%"
    assert format_noise_level(0.25, "irrelevant_features") == "25%"
    assert format_noise_level(0.50, "irrelevant_features") == "50%"

    # Duplication factors
    assert format_noise_level(1.0, "duplicate_features") == "1×"
    assert format_noise_level(2.0, "duplicate_features") == "2×"
    assert format_noise_level(5.0, "duplicated_anomalies") == "5×"


def test_regenerate_rq2_end_to_end(tmp_path: Path) -> None:
    run_dir = tmp_path / "RQ2" / "test_run" / "irrelevant_features"
    stat_dir = run_dir / "statistic"
    stat_dir.mkdir(parents=True, exist_ok=True)

    # 1. Noise summary CSV
    noise_csv = stat_dir / "irrelevant_features_by_noise_level_summary.csv"
    with noise_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "model", "stressor", "noise_level", "n_datasets", "n_units",
            "aucroc_mean", "aucroc_std", "aucpr_mean", "aucpr_std",
            "accuracy_mean", "accuracy_std", "mcc_mean", "mcc_std",
            "f1_mean", "f1_std", "precision_mean", "precision_std",
            "recall_mean", "recall_std", "time_train_mean", "time_test_mean", "time_total_mean"
        ])
        writer.writerow(["SFF_OD", "irrelevant_features", "0.0", "1", "1", "0.92", "0.0", "0.68", "0.0", "0.9", "0.0", "0.5", "0.0", "0.6", "0.0", "0.7", "0.0", "0.6", "0.0", "0.1", "0.01", "0.11"])
        writer.writerow(["SFF_OD", "irrelevant_features", "0.1", "1", "1", "0.88", "0.01", "0.62", "0.01", "0.85", "0.0", "0.45", "0.0", "0.55", "0.0", "0.65", "0.0", "0.55", "0.0", "0.1", "0.01", "0.11"])
        writer.writerow(["DVM_AD", "irrelevant_features", "0.0", "1", "1", "0.85", "0.0", "0.55", "0.0", "0.85", "0.0", "0.4", "0.0", "0.5", "0.0", "0.6", "0.0", "0.5", "0.0", "0.1", "0.01", "0.11"])
        writer.writerow(["DVM_AD", "irrelevant_features", "0.1", "1", "1", "0.80", "0.02", "0.48", "0.02", "0.80", "0.0", "0.35", "0.0", "0.45", "0.0", "0.55", "0.0", "0.45", "0.0", "0.1", "0.01", "0.11"])

    # 2. Statistical tests CSV
    stat_csv = stat_dir / "irrelevant_features_statistical_tests.csv"
    with stat_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "metric", "reference_model", "baseline_name", "n_datasets", "n_models",
            "friedman_stat", "friedman_p", "nemenyi_cd", "ref_avg_rank", "baseline_avg_rank",
            "wilcoxon_stat", "p_value_raw", "p_value_holm", "significant_holm",
            "wins", "ties", "losses", "mean_diff"
        ])
        writer.writerow([
            "aucpr", "SFF_OD", "DVM_AD", "1", "2",
            "1.0", "0.317", "0.8", "1.0", "2.0",
            "0.0", "0.5", "0.5", "False",
            "1", "0", "0", "0.13"
        ])

    rendered = regenerate_rq2(run_dir=run_dir)

    # Must contain degradation line curves, heatmaps, and high-stress CD
    assert "irrelevant_features_aucpr_degradation" in rendered
    assert "irrelevant_features_aucroc_degradation" in rendered
    assert "irrelevant_features_f1_degradation" in rendered
    assert "irrelevant_features_aucpr_heatmap" in rendered
    assert "irrelevant_features_aucroc_heatmap" in rendered
    assert "irrelevant_features_f1_heatmap" in rendered
    assert "irrelevant_features_high_stress_cd_aucpr" in rendered

    for name, path_str in rendered.items():
        p = Path(path_str)
        assert p.is_file()
        assert p.stat().st_size > 1000


def test_regenerate_rq1_end_to_end(tmp_path: Path) -> None:
    run_dir = tmp_path / "RQ1" / "test_run"
    stat_dir = run_dir / "statistic"
    stat_dir.mkdir(parents=True, exist_ok=True)

    # 1. Total summary CSV
    total_csv = stat_dir / "models_total_summary.csv"
    with total_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "scope", "dataset", "model", "n_folds", "n_seeds",
            "aucroc_mean", "aucroc_std", "aucpr_mean", "aucpr_std",
            "accuracy_mean", "accuracy_std", "mcc_mean", "mcc_std",
            "f1_mean", "f1_std", "precision_mean", "precision_std",
            "recall_mean", "recall_std", "time_train_mean", "time_test_mean",
            "time_total_mean", "peak_memory_mb_mean", "memory_delta_mb_mean"
        ])
        writer.writerow(["per_dataset", "14_glass", "SFF_OD", "2", "1", "0.93", "0.01", "0.55", "0.02", "0.9", "0.0", "0.4", "0.0", "0.5", "0.0", "0.6", "0.0", "0.5", "0.0", "0.03", "0.01", "0.04", "100.0", "1.0"])
        writer.writerow(["per_dataset", "14_glass", "DVM_AD", "2", "1", "0.90", "0.01", "0.45", "0.02", "0.85", "0.0", "0.35", "0.0", "0.45", "0.0", "0.55", "0.0", "0.45", "0.0", "0.04", "0.01", "0.05", "105.0", "1.2"])

    # 2. Statistical tests JSON
    json_path = stat_dir / "statistical_tests.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump([
            {
                "metric": "aucpr",
                "n_datasets": 1,
                "n_models": 2,
                "friedman_stat": 1.0,
                "friedman_p": 0.317,
                "nemenyi_cd": 0.8,
                "avg_ranks": {"SFF_OD": 1.0, "DVM_AD": 2.0},
                "pairwise_wilcoxon": [
                    {
                        "reference_model": "SFF_OD",
                        "baseline_name": "DVM_AD",
                        "metric": "aucpr",
                        "n_datasets": 1,
                        "statistic": 0.0,
                        "p_value_raw": 0.5,
                        "p_value_holm": 0.5,
                        "significant_holm": False,
                        "wins": 1,
                        "ties": 0,
                        "losses": 0,
                        "mean_diff": 0.10,
                    }
                ],
            }
        ], f)

    rendered = regenerate_rq1(run_dir=run_dir)
    assert "figure_cd_aucpr" in rendered
    assert "figure_models_score_comparison" in rendered

    for name, path_str in rendered.items():
        p = Path(path_str)
        assert p.is_file()
        assert p.stat().st_size > 1000


def test_main_cli_dispatch_and_errors(tmp_path: Path) -> None:
    # Test invalid directory
    with patch("sys.argv", ["regenerate_figures.py", "--rq", "RQ2", "--run-dir", str(tmp_path / "non_existent")]):
        assert main() == 1

    # Test valid RQ2 run via CLI
    run_dir = tmp_path / "test_run" / "irrelevant_features"
    stat_dir = run_dir / "statistic"
    stat_dir.mkdir(parents=True, exist_ok=True)
    noise_csv = stat_dir / "irrelevant_features_by_noise_level_summary.csv"
    with noise_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "stressor", "noise_level", "n_datasets", "n_units", "aucroc_mean", "aucroc_std", "aucpr_mean", "aucpr_std", "accuracy_mean", "accuracy_std", "mcc_mean", "mcc_std", "f1_mean", "f1_std", "precision_mean", "precision_std", "recall_mean", "recall_std", "time_train_mean", "time_test_mean", "time_total_mean"])
        writer.writerow(["SFF_OD", "irrelevant_features", "0.0", "1", "1", "0.9", "0.0", "0.6", "0.0", "0.9", "0.0", "0.5", "0.0", "0.6", "0.0", "0.7", "0.0", "0.6", "0.0", "0.1", "0.01", "0.11"])

    with patch("sys.argv", ["regenerate_figures.py", "--rq", "RQ2", "--run-dir", str(tmp_path / "test_run")]):
        assert main() == 0

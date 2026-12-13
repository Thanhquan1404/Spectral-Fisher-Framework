"""Tests for scripts/combine_rq2_runs.py combining RQ2 stressor runs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from scripts.combine_rq2_runs import combine_all_rq2_runs, combine_rq2_runs, main


def _write_rq2_fold_csv(
    csv_path: Path,
    rows: list[dict[str, object]],
) -> None:
    fields = [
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
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _make_row(
    *,
    run_id: str,
    dataset: str,
    model: str,
    model_family: str,
    stressor: str,
    noise_level: float,
    kfold: int,
    seed: int,
    aucroc: float,
    aucpr: float,
    f1: float,
    status: str = "OK",
) -> dict[str, object]:
    if status != "OK":
        return {
            "run_id": run_id,
            "dataset": dataset,
            "model": model,
            "model_family": model_family,
            "deterministic": False,
            "stressor": stressor,
            "noise_level": noise_level,
            "kfold": kfold,
            "seed": seed,
            "status": status,
            "threshold": "",
            "aucroc": "",
            "aucpr": "",
            "accuracy": "",
            "mcc": "",
            "f1": "",
            "precision": "",
            "recall": "",
            "time_train": "",
            "time_test": "",
            "time_total": "",
            "peak_memory_mb": "",
            "memory_delta_mb": "",
            "error_message": "Simulated failure",
        }
    return {
        "run_id": run_id,
        "dataset": dataset,
        "model": model,
        "model_family": model_family,
        "deterministic": model_family == "spectral",
        "stressor": stressor,
        "noise_level": noise_level,
        "kfold": kfold,
        "seed": seed,
        "status": "OK",
        "threshold": 0.5,
        "aucroc": aucroc,
        "aucpr": aucpr,
        "accuracy": 0.85,
        "mcc": 0.45,
        "f1": f1,
        "precision": 0.6,
        "recall": 0.55,
        "time_train": 0.1,
        "time_test": 0.02,
        "time_total": 0.12,
        "peak_memory_mb": 100.0,
        "memory_delta_mb": 1.0,
        "error_message": "",
    }


def test_combine_rq2_runs_merges_models_deduplicates_and_handles_partial_failure(
    tmp_path: Path,
) -> None:
    stressor = "duplicate_features"
    ml_dir = tmp_path / "ml_run" / stressor
    deep_dir = tmp_path / "deep_run" / stressor
    out_dir = tmp_path / "combined" / stressor

    # 3 datasets for ML models (SFF_OD, KNN), 2 noise levels (1.0, 2.0), 2 folds
    ml_sff_rows = []
    ml_knn_rows = []
    for ds_idx, ds in enumerate(["1_ALOI", "2_annthyroid", "13_fraud"]):
        for lvl in (1.0, 2.0):
            for fold in (1, 2):
                ml_sff_rows.append(
                    _make_row(
                        run_id="ml_run",
                        dataset=ds,
                        model="SFF_OD",
                        model_family="spectral",
                        stressor=stressor,
                        noise_level=lvl,
                        kfold=fold,
                        seed=42,
                        aucroc=0.92 - 0.02 * lvl + 0.01 * ds_idx,
                        aucpr=0.75 - 0.03 * lvl,
                        f1=0.65 - 0.02 * lvl,
                    )
                )
                ml_knn_rows.append(
                    _make_row(
                        run_id="ml_run",
                        dataset=ds,
                        model="KNN",
                        model_family="classical",
                        stressor=stressor,
                        noise_level=lvl,
                        kfold=fold,
                        seed=42,
                        aucroc=0.82 - 0.03 * lvl + 0.01 * ds_idx,
                        aucpr=0.58 - 0.04 * lvl,
                        f1=0.50 - 0.03 * lvl,
                    )
                )

    # Deep model (AutoEncoder) succeeds on 1_ALOI and 2_annthyroid, fails on 13_fraud
    # Plus an overlapping duplicate SFF_OD CSV in deep_dir to test deduplication
    deep_ae_rows = []
    for ds_idx, ds in enumerate(["1_ALOI", "2_annthyroid", "13_fraud"]):
        for lvl in (1.0, 2.0):
            for fold in (1, 2):
                deep_ae_rows.append(
                    _make_row(
                        run_id="deep_run",
                        dataset=ds,
                        model="AutoEncoder",
                        model_family="deep",
                        stressor=stressor,
                        noise_level=lvl,
                        kfold=fold,
                        seed=42,
                        aucroc=0.80 - 0.04 * lvl + 0.01 * ds_idx,
                        aucpr=0.52 - 0.04 * lvl,
                        f1=0.45 - 0.04 * lvl,
                        status="FAILED" if ds == "13_fraud" else "OK",
                    )
                )

    _write_rq2_fold_csv(ml_dir / "folds" / "SFF_OD_duplicate_features_rq2_experiment.csv", ml_sff_rows)
    _write_rq2_fold_csv(ml_dir / "folds" / "KNN_duplicate_features_rq2_experiment.csv", ml_knn_rows)
    _write_rq2_fold_csv(deep_dir / "folds" / "AutoEncoder_duplicate_features_rq2_experiment.csv", deep_ae_rows)
    _write_rq2_fold_csv(deep_dir / "folds" / "SFF_OD_duplicate_features_rq2_experiment.csv", ml_sff_rows[:2])

    (ml_dir / "setup_metadata.json").write_text(
        json.dumps({"scaler": "StandardScaler", "nu": 0.1, "hardware_profile": "cpu_only"}),
        encoding="utf-8",
    )
    (deep_dir / "setup_metadata.json").write_text(
        json.dumps({"scaler": "StandardScaler", "nu": 0.1, "hardware_profile": "nvidia_cuda"}),
        encoding="utf-8",
    )

    result = combine_rq2_runs(
        # Also verify passing a parent run_dir (deep_dir.parent) resolves nested stressor
        run_dirs=[ml_dir, deep_dir.parent],
        stressor=stressor,
        output_dir=out_dir,
    )

    assert result["models"] == ["AutoEncoder", "KNN", "SFF_OD"]
    # 13_fraud excluded for statistical tests so AutoEncoder is not dropped
    assert result["stat_common_datasets"] == ["1_ALOI", "2_annthyroid"]
    assert result["total_units"] == 36  # 3 models * 3 datasets * 2 levels * 2 folds

    # Verify folds CSVs exist for all 3 models
    for m in ("SFF_OD", "KNN", "AutoEncoder"):
        assert (out_dir / "folds" / f"{m}_{stressor}_rq2_experiment.csv").is_file()

    # Verify statistical tests include SFF_OD vs both KNN and AutoEncoder across 3 models
    stat_csv = out_dir / "statistic" / f"{stressor}_statistical_tests.csv"
    assert stat_csv.is_file()
    with stat_csv.open("r", encoding="utf-8") as handle:
        stat_rows = list(csv.DictReader(handle))
    baselines = {r["baseline_name"] for r in stat_rows}
    assert baselines == {"AutoEncoder", "KNN"}
    assert all(r["n_models"] == "3" for r in stat_rows)
    assert all(r["n_datasets"] == "2" for r in stat_rows)

    # Verify figures rendered
    figs_dir = out_dir / "statistic" / "figures"
    assert (figs_dir / "rq2_degradation_grid.png").is_file()
    assert (figs_dir / f"{stressor}_aucpr_heatmap.png").is_file()
    assert (figs_dir / f"high_stress_cd_{stressor}_aucpr.png").is_file()


def test_combine_rq2_runs_cli_and_missing_stressor_error(tmp_path: Path) -> None:
    stressor = "irrelevant_features"
    run_dir = tmp_path / "run1" / stressor
    out_dir = tmp_path / "out" / stressor
    _write_rq2_fold_csv(
        run_dir / "folds" / "SFF_OD_irrelevant_features_rq2_experiment.csv",
        [
            _make_row(
                run_id="r1",
                dataset="14_glass",
                model="SFF_OD",
                model_family="spectral",
                stressor=stressor,
                noise_level=0.0,
                kfold=1,
                seed=42,
                aucroc=0.9,
                aucpr=0.7,
                f1=0.6,
            ),
            _make_row(
                run_id="r1",
                dataset="14_glass",
                model="SFF_OD",
                model_family="spectral",
                stressor=stressor,
                noise_level=0.5,
                kfold=1,
                seed=42,
                aucroc=0.85,
                aucpr=0.65,
                f1=0.55,
            ),
        ],
    )

    rc = main(
        [
            "--run-dirs",
            str(run_dir),
            "--output-dir",
            str(out_dir),
            "--no-figures",
        ]
    )
    assert rc == 0
    assert (out_dir / stressor / "statistic" / f"{stressor}_by_noise_level_summary.csv").is_file()

    with pytest.raises(ValueError, match="No rows found for stressor"):
        combine_rq2_runs(
            run_dirs=[run_dir],
            stressor="label_contamination",
            output_dir=tmp_path / "bad_out",
            render_figures=False,
        )


def test_combine_all_rq2_runs_discovers_and_combines_multiple_stressors(tmp_path: Path) -> None:
    run_cpu = tmp_path / "run_cpu"
    run_gpu = tmp_path / "run_gpu"
    out_dir = tmp_path / "combined_all"

    for stressor, lvl in (("irrelevant_features", 0.0), ("duplicate_features", 1.0), ("label_contamination", 0.0)):
        _write_rq2_fold_csv(
            run_cpu / stressor / "folds" / f"SFF_OD_{stressor}_rq2_experiment.csv",
            [
                _make_row(
                    run_id="cpu",
                    dataset="14_glass",
                    model="SFF_OD",
                    model_family="spectral",
                    stressor=stressor,
                    noise_level=lvl,
                    kfold=1,
                    seed=42,
                    aucroc=0.92,
                    aucpr=0.78,
                    f1=0.65,
                )
            ],
        )
        _write_rq2_fold_csv(
            run_gpu / stressor / "folds" / f"DRLAD_{stressor}_rq2_experiment.csv",
            [
                _make_row(
                    run_id="gpu",
                    dataset="14_glass",
                    model="DRLAD",
                    model_family="deep",
                    stressor=stressor,
                    noise_level=lvl,
                    kfold=1,
                    seed=42,
                    aucroc=0.84,
                    aucpr=0.68,
                    f1=0.55,
                )
            ],
        )

    res = combine_all_rq2_runs([run_cpu, run_gpu], out_dir, render_figures=True)
    assert res["stressors"] == ["duplicate_features", "irrelevant_features", "label_contamination"]
    for stressor in res["stressors"]:
        assert (out_dir / stressor / "folds" / f"SFF_OD_{stressor}_rq2_experiment.csv").is_file()
        assert (out_dir / stressor / "folds" / f"DRLAD_{stressor}_rq2_experiment.csv").is_file()
        assert (out_dir / stressor / "statistic" / f"{stressor}_statistical_tests.csv").is_file()
    assert (out_dir / "figures" / "rq2_degradation_grid.png").is_file()


def test_combine_rq2_runs_preserves_ok_rows_with_nan_auc(tmp_path: Path) -> None:
    stressor = "irrelevant_features"
    run_dir = tmp_path / "run_nan" / stressor
    out_dir = tmp_path / "out_nan" / stressor

    row_ok = _make_row(
        run_id="r1",
        dataset="34_smtp",
        model="SFF_OD",
        model_family="spectral",
        stressor=stressor,
        noise_level=0.0,
        kfold=1,
        seed=42,
        aucroc=0.95,
        aucpr=0.80,
        f1=0.60,
    )
    row_nan_auc = _make_row(
        run_id="r1",
        dataset="34_smtp",
        model="SFF_OD",
        model_family="spectral",
        stressor=stressor,
        noise_level=0.0,
        kfold=2,
        seed=42,
        aucroc=0.95,
        aucpr=0.80,
        f1=0.0,
    )
    row_nan_auc["aucroc"] = ""
    row_nan_auc["aucpr"] = ""

    _write_rq2_fold_csv(
        run_dir / "folds" / "SFF_OD_irrelevant_features_rq2_experiment.csv",
        [row_ok, row_nan_auc],
    )

    res = combine_rq2_runs(
        run_dirs=[run_dir],
        stressor=stressor,
        output_dir=out_dir,
        render_figures=False,
    )
    assert res["ok_units"] == 2
    with (out_dir / "statistic" / f"{stressor}_by_noise_level_summary.csv").open(
        "r", encoding="utf-8"
    ) as handle:
        summary_rows = list(csv.DictReader(handle))
    assert len(summary_rows) == 1
    assert summary_rows[0]["n_units"] == "2"
    assert float(summary_rows[0]["f1_mean"]) == pytest.approx(0.3)


def test_combine_rq2_runs_prefers_ok_unit_over_failed_duplicate(tmp_path: Path) -> None:
    stressor = "duplicate_features"
    failed_dir = tmp_path / "failed_run" / stressor
    patch_dir = tmp_path / "patch_run" / stressor
    out_dir = tmp_path / "merged" / stressor

    _write_rq2_fold_csv(
        failed_dir / "folds" / "AutoEncoder_duplicate_features_rq2_experiment.csv",
        [
            _make_row(
                run_id="r1",
                dataset="13_fraud",
                model="AutoEncoder",
                model_family="deep",
                stressor=stressor,
                noise_level=1.0,
                kfold=1,
                seed=42,
                aucroc=0.0,
                aucpr=0.0,
                f1=0.0,
                status="FAILED",
            )
        ],
    )
    _write_rq2_fold_csv(
        patch_dir / "folds" / "AutoEncoder_duplicate_features_rq2_experiment.csv",
        [
            _make_row(
                run_id="patch",
                dataset="13_fraud",
                model="AutoEncoder",
                model_family="deep",
                stressor=stressor,
                noise_level=1.0,
                kfold=1,
                seed=42,
                aucroc=0.95,
                aucpr=0.70,
                f1=0.50,
                status="OK",
            )
        ],
    )

    res = combine_rq2_runs(
        run_dirs=[failed_dir, patch_dir],
        stressor=stressor,
        output_dir=out_dir,
        render_figures=False,
    )
    assert res["total_units"] == 1
    assert res["ok_units"] == 1

"""Integration tests for RQ1 data, leakage-free preprocessing, metrics, tracking, persistence, and figures."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from src.domain.entities.experiment_results import (
    DatasetModelSummary,
    EvaluationMetrics,
    ModelKFoldSummary,
    ModelSeedSummary,
    RQ1UnitResult,
    UnitResourceMetrics,
)
from src.domain.ports.experiment_ports import (
    CVSplitterPort,
    DataRepositoryPort,
    MetricEvaluatorPort,
    PreprocessorPort,
    ReportingPort,
    ResourceTrackerPort,
    ResultPersistencePort,
    StatisticalTestPort,
)
from src.infrastructure.data.adbench_repository import AdbenchDataRepository
from src.infrastructure.data.fold_preprocessor import SklearnFoldPreprocessor
from src.infrastructure.data.stratified_splitter import SklearnStratifiedSplitter
from src.infrastructure.persistence.experiment_result_store import FileExperimentResultStore
from src.infrastructure.reporting.rq1_figure_exporter import MatplotlibRQ1FigureExporter
from src.infrastructure.tracking.metric_evaluator import SklearnMetricEvaluator
from src.infrastructure.tracking.resource_tracker import PsutilResourceTracker
from src.infrastructure.tracking.statistical_analyzer import ScipyStatisticalAnalyzer

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_adbench_loader_splitter_and_leakage_free_preprocessor() -> None:
    repo = AdbenchDataRepository(REPO_ROOT / "adbench")
    splitter = SklearnStratifiedSplitter()
    prep = SklearnFoldPreprocessor()

    assert isinstance(repo, DataRepositoryPort)
    assert isinstance(splitter, CVSplitterPort)
    assert isinstance(prep, PreprocessorPort)

    ds = repo.load_dataset("Classical", "14_glass", max_samples=None)
    assert ds.n_samples == 214
    assert ds.outlier_count == 9
    assert ds.X.dtype == np.float32
    assert ds.y.dtype == np.int32

    ds_cap = repo.load_dataset("Classical", "2_annthyroid", max_samples=500, seed=42)
    assert ds_cap.n_samples == 500
    assert ds_cap.X.dtype == np.float32

    folds = splitter.split_stratified(ds.X, ds.y, n_splits=5, shuffle=True, seed=42)
    assert len(folds) == 5

    # Strict leakage-free check: fit scaler on train only; shifted test features must stay offset
    X_train = np.array([[0.0, 5.0], [2.0, 5.0], [4.0, 5.0], [6.0, 5.0]], dtype=np.float32)
    X_test = np.array([[100.0, 99.0], [102.0, 99.0]], dtype=np.float32)
    X_tr_scaled, X_te_scaled, dropped = prep.fit_transform_fold(
        X_train, X_test, scaler_name="StandardScaler", drop_constant=True
    )
    assert dropped == 1  # Constant second column (5.0) dropped based solely on X_train!
    assert X_tr_scaled.shape == (4, 1)
    assert X_tr_scaled.dtype == np.float32
    assert X_te_scaled.dtype == np.float32
    assert np.mean(X_tr_scaled) == pytest.approx(0.0, abs=1e-6)
    assert np.std(X_tr_scaled) == pytest.approx(1.0, abs=1e-6)
    assert float(np.mean(X_te_scaled)) > 30.0


def test_metric_evaluator_resource_tracker_and_output_hierarchy(tmp_path: Path) -> None:
    evaluator = SklearnMetricEvaluator()
    tracker = PsutilResourceTracker()
    analyzer = ScipyStatisticalAnalyzer()
    store = FileExperimentResultStore()
    exporter = MatplotlibRQ1FigureExporter()

    assert isinstance(evaluator, MetricEvaluatorPort)
    assert isinstance(tracker, ResourceTrackerPort)
    assert isinstance(analyzer, StatisticalTestPort)
    assert isinstance(store, ResultPersistencePort)
    assert isinstance(exporter, ReportingPort)

    y_true = np.array([0, 0, 0, 1, 1], dtype=np.int64)
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9], dtype=np.float64)
    metrics = evaluator.evaluate(y_true, scores, threshold=0.5)
    assert metrics.aucroc == pytest.approx(1.0)
    assert metrics.aucpr == pytest.approx(1.0)
    assert metrics.accuracy == pytest.approx(1.0)
    assert metrics.mcc == pytest.approx(1.0)
    assert 0.0 <= metrics.f1 <= 1.0

    # Single-class edge case returns None for threshold-free AUC metrics
    single_metrics = evaluator.evaluate(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]), threshold=0.5)
    assert single_metrics.aucroc is None
    assert single_metrics.aucpr is None

    val, elapsed, peak_mb, _delta_mb = tracker.measure_call(lambda: sum(range(1000)))
    assert val == 499500
    assert elapsed >= 0.0
    assert peak_mb > 0.0

    # Persistence + Stats + Figures into outputs/RQ1/{run_time_id}/{folds,statistic/figures}/
    run_id = "20261112_163500"
    run_dir = store.resolve_run_dir(str(tmp_path / "outputs"), "RQ1", run_id)
    assert run_dir.endswith(f"outputs/RQ1/{run_id}")

    unit_rows = [
        RQ1UnitResult(
            run_id=run_id,
            dataset_name=ds_name,
            model_name=model_name,
            model_family="spectral",
            deterministic=(model_name == "SFF_OD"),
            fold_index=1,
            seed=42,
            threshold=0.5,
            metrics=EvaluationMetrics(
                aucroc=score,
                aucpr=score - 0.05,
                accuracy=0.9,
                mcc=0.6,
                f1=score - 0.1,
                precision=0.7,
                recall=0.65,
            ),
            resources=UnitResourceMetrics(0.1, 0.02, 0.12, 120.0, 2.5),
        )
        for idx, ds_name in enumerate(["ds_1", "ds_2", "ds_3", "ds_4", "ds_5", "ds_6"])
        for model_name, score in [("SFF_OD", 0.90 + 0.005 * idx), ("KNN", 0.80 + 0.005 * idx), ("IForest", 0.70 + 0.005 * idx)]
    ]
    kfold_rows = [
        ModelKFoldSummary(
            u.dataset_name, u.model_name, u.fold_index, 1,
            u.metrics.aucroc, 0.0, u.metrics.aucpr, 0.0, u.metrics.accuracy, 0.0,
            u.metrics.mcc, 0.0, u.metrics.f1, 0.0, u.metrics.precision, 0.0,
            u.metrics.recall, 0.0, 0.1, 0.02, 0.12, 120.0, 2.5,
        )
        for u in unit_rows
    ]
    seed_rows = [
        ModelSeedSummary(
            "global", "ALL_DATASETS", m_name, 42, 6,
            0.85, 0.01, 0.80, 0.01, 0.9, 0.6, 0.75, 0.7, 0.65, 0.12, 120.0,
        )
        for m_name in ("SFF_OD", "KNN", "IForest")
    ]
    total_rows = [
        DatasetModelSummary(
            u.dataset_name, u.model_name, 1, 1,
            u.metrics.aucroc, 0.0, u.metrics.aucpr, 0.0, u.metrics.accuracy, 0.0,
            u.metrics.mcc, 0.0, u.metrics.f1, 0.0, u.metrics.precision, 0.0,
            u.metrics.recall, 0.0, 0.1, 0.02, 0.12, 120.0, 2.5,
        )
        for u in unit_rows
    ]

    reports = analyzer.analyze(total_rows, reference_model="SFF_OD", metrics=("aucpr", "aucroc", "f1"))
    saved = store.save_rq1_results(
        run_dir=run_dir,
        setup_metadata={"run_id": run_id, "rq_id": "RQ1"},
        unit_results=unit_rows,
        kfold_summaries=kfold_rows,
        seed_summaries=seed_rows,
        total_summaries=total_rows,
        statistical_reports=reports,
    )
    figs = exporter.render_rq1_figures(
        figures_dir=saved["figures_dir"],
        total_summaries=total_rows,
        statistical_reports=reports,
    )

    root = Path(run_dir)
    assert (root / "folds" / "SFF_OD_rq1_experiment.csv").is_file()
    assert (root / "folds" / "KNN_rq1_experiment.csv").is_file()
    assert (root / "statistic" / "models_kfold_summary.csv").is_file()
    assert (root / "statistic" / "models_seed_summary.csv").is_file()
    assert (root / "statistic" / "models_total_summary.csv").is_file()
    assert (root / "statistic" / "statistical_tests.csv").is_file()
    assert (root / "statistic" / "statistical_tests.json").is_file()
    assert (root / "statistic" / "figures" / "cd_diagram_aucpr.png").stat().st_size > 1000
    assert (root / "statistic" / "figures" / "models_score_comparison.png").stat().st_size > 1000
    assert "figure_cd_aucpr" in figs

    # Verify normalized [0, 1] values inside folds CSV
    with (root / "folds" / "SFF_OD_rq1_experiment.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
        assert len(rows) == 6
        assert 0.0 <= float(rows[0]["aucpr"]) <= 1.0
        assert -1.0 <= float(rows[0]["mcc"]) <= 1.0

    stat_payload = json.loads((root / "statistic" / "statistical_tests.json").read_text(encoding="utf-8"))
    assert stat_payload[0]["metric"] == "aucpr"

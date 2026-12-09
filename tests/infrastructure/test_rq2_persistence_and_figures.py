"""Integration tests for RQ2 persistence store and figure exporter."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from src.domain.entities.experiment_results import (
    EvaluationMetrics,
    RQ2DegradationSummary,
    RQ2NoiseLevelSummary,
    RQ2UnitResult,
    StatisticalTestReport,
    UnitResourceMetrics,
)
from src.infrastructure.persistence.experiment_result_store import FileExperimentResultStore
from src.infrastructure.reporting.rq2_figure_exporter import MatplotlibRQ2FigureExporter


@pytest.fixture
def sample_rq2_data() -> tuple[list[RQ2UnitResult], list[RQ2NoiseLevelSummary], list[RQ2DegradationSummary], list[StatisticalTestReport]]:
    units = [
        RQ2UnitResult(
            run_id="test_run",
            dataset_name="14_glass",
            model_name="SFF_OD",
            model_family="spectral",
            deterministic=True,
            stressor="irrelevant_features",
            noise_level=0.0,
            fold_index=1,
            seed=42,
            threshold=0.5,
            metrics=EvaluationMetrics(
                aucroc=0.92,
                aucpr=0.68,
                accuracy=0.91,
                mcc=0.50,
                f1=0.65,
                precision=0.70,
                recall=0.61,
            ),
            resources=UnitResourceMetrics(
                time_train=0.1,
                time_test=0.02,
                time_total=0.12,
                peak_memory_mb=100.0,
                memory_delta_mb=5.0,
            ),
            status="OK",
        ),
        RQ2UnitResult(
            run_id="test_run",
            dataset_name="14_glass",
            model_name="SFF_OD",
            model_family="spectral",
            deterministic=True,
            stressor="irrelevant_features",
            noise_level=0.25,
            fold_index=1,
            seed=42,
            threshold=0.5,
            metrics=EvaluationMetrics(
                aucroc=0.89,
                aucpr=0.61,
                accuracy=0.88,
                mcc=0.45,
                f1=0.60,
                precision=0.65,
                recall=0.56,
            ),
            resources=UnitResourceMetrics(
                time_train=0.12,
                time_test=0.02,
                time_total=0.14,
                peak_memory_mb=105.0,
                memory_delta_mb=6.0,
            ),
            status="OK",
        ),
    ]

    noise_summaries = [
        RQ2NoiseLevelSummary(
            model_name="SFF_OD",
            stressor="irrelevant_features",
            noise_level=0.0,
            n_datasets=1,
            n_units=1,
            aucroc_mean=0.92,
            aucroc_std=0.0,
            aucpr_mean=0.68,
            aucpr_std=0.0,
            accuracy_mean=0.91,
            accuracy_std=0.0,
            mcc_mean=0.50,
            mcc_std=0.0,
            f1_mean=0.65,
            f1_std=0.0,
            precision_mean=0.70,
            precision_std=0.0,
            recall_mean=0.61,
            recall_std=0.0,
            time_train_mean=0.10,
            time_test_mean=0.02,
            time_total_mean=0.12,
        ),
        RQ2NoiseLevelSummary(
            model_name="SFF_OD",
            stressor="irrelevant_features",
            noise_level=0.25,
            n_datasets=1,
            n_units=1,
            aucroc_mean=0.89,
            aucroc_std=0.02,
            aucpr_mean=0.61,
            aucpr_std=0.03,
            accuracy_mean=0.88,
            accuracy_std=0.02,
            mcc_mean=0.45,
            mcc_std=0.03,
            f1_mean=0.60,
            f1_std=0.02,
            precision_mean=0.65,
            precision_std=0.03,
            recall_mean=0.56,
            recall_std=0.04,
            time_train_mean=0.12,
            time_test_mean=0.02,
            time_total_mean=0.14,
        ),
    ]

    degradations = [
        RQ2DegradationSummary(
            model_name="SFF_OD",
            stressor="irrelevant_features",
            noise_level=0.0,
            delta_aucroc=0.0,
            delta_aucpr=0.0,
            delta_f1=0.0,
            retention_rate_aucroc=1.0,
            retention_rate_aucpr=1.0,
        ),
        RQ2DegradationSummary(
            model_name="SFF_OD",
            stressor="irrelevant_features",
            noise_level=0.25,
            delta_aucroc=-0.03,
            delta_aucpr=-0.07,
            delta_f1=-0.05,
            retention_rate_aucroc=0.967,
            retention_rate_aucpr=0.897,
        ),
    ]

    stat_reports = [
        StatisticalTestReport(
            metric="aucroc",
            n_datasets=1,
            n_models=2,
            friedman_stat=0.0,
            friedman_p=1.0,
            nemenyi_cd=0.8,
            avg_ranks={"SFF_OD": 1.0, "DVM_AD": 2.0},
        )
    ]

    return units, noise_summaries, degradations, stat_reports


def test_save_rq2_results(tmp_path: Path, sample_rq2_data: Any) -> None:
    units, noise_summaries, degradations, stat_reports = sample_rq2_data
    store = FileExperimentResultStore()
    run_dir = str(tmp_path / "RQ2" / "run_01" / "irrelevant_features")

    artifacts = store.save_rq2_results(
        run_dir=run_dir,
        stressor_name="irrelevant_features",
        setup_metadata={"run_id": "test_run", "scenario": "rq2_robustness"},
        unit_results=units,
        noise_summaries=noise_summaries,
        degradation_summaries=degradations,
        statistical_reports=stat_reports,
    )

    assert "folds_SFF_OD" in artifacts
    assert "irrelevant_features_noise_summary_csv" in artifacts
    assert "irrelevant_features_degradation_csv" in artifacts

    # Check that CSV file exists and has headers and 2 data rows
    noise_csv = Path(artifacts["irrelevant_features_noise_summary_csv"])
    assert noise_csv.exists()
    with noise_csv.open(encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
        assert len(reader) == 2
        assert reader[0]["model"] == "SFF_OD"
        assert float(reader[0]["noise_level"]) == 0.0


def test_render_rq2_figures(tmp_path: Path, sample_rq2_data: Any) -> None:
    _, noise_summaries, _, stat_reports = sample_rq2_data
    exporter = MatplotlibRQ2FigureExporter()
    figs_dir = str(tmp_path / "figures")

    rendered = exporter.render_rq2_figures(
        figures_dir=figs_dir,
        stressor_name="irrelevant_features",
        noise_summaries=noise_summaries,
        statistical_reports=stat_reports,
    )

    assert "irrelevant_features_aucroc_degradation" in rendered
    assert "irrelevant_features_aucpr_degradation" in rendered
    assert "irrelevant_features_high_stress_cd_aucroc" in rendered

    for key, path_str in rendered.items():
        p = Path(path_str)
        assert p.exists()
        assert p.stat().st_size > 1000  # Non-trivial image


def test_evolution_models_have_distinct_colors() -> None:
    from src.infrastructure.reporting.rq2_figure_exporter import _resolve_model_style

    models = ["SFF_OD", "SFF_OD_v1_2", "SFF_OD_v2", "SFF_OD_v2_2"]
    colors = set()
    for m in models:
        style, is_sff = _resolve_model_style(m, 0)
        assert is_sff is True
        colors.add(style["color"])

    # Must have 4 distinct colors
    assert len(colors) == 4
    # SFF_OD must retain the original green
    sff_style, _ = _resolve_model_style("SFF_OD", 0)
    assert sff_style["color"] == "#15803d"


def test_format_noise_level() -> None:
    from src.infrastructure.reporting.rq2_figure_exporter import format_noise_level

    assert format_noise_level(0.0, "irrelevant_features") == "0%"
    assert format_noise_level(0.01, "irrelevant_features") == "1%"
    assert format_noise_level(0.05, "irrelevant_features") == "5%"
    assert format_noise_level(0.10, "irrelevant_features") == "10%"
    assert format_noise_level(0.25, "irrelevant_features") == "25%"
    assert format_noise_level(0.50, "irrelevant_features") == "50%"

    assert format_noise_level(1.0, "duplicate_features") == "1×"
    assert format_noise_level(2.0, "duplicate_features") == "2×"
    assert format_noise_level(5.0, "duplicated_anomalies") == "5×"


def test_heatmap_highlights_best_bold_second_underline_and_black_sff(
    tmp_path: Path,
) -> None:
    from unittest.mock import patch
    import matplotlib.pyplot as plt
    from src.domain.entities.experiment_results import RQ2NoiseLevelSummary

    def _ns(model: str, level: float, aucroc: float) -> RQ2NoiseLevelSummary:
        return RQ2NoiseLevelSummary(
            model_name=model,
            stressor="irrelevant_features",
            noise_level=level,
            n_datasets=5,
            n_units=5,
            aucroc_mean=aucroc,
            aucroc_std=0.01,
            aucpr_mean=aucroc - 0.1,
            aucpr_std=0.01,
            accuracy_mean=0.9,
            accuracy_std=0.01,
            mcc_mean=0.5,
            mcc_std=0.01,
            f1_mean=0.6,
            f1_std=0.01,
            precision_mean=0.6,
            precision_std=0.01,
            recall_mean=0.6,
            recall_std=0.01,
            time_train_mean=0.1,
            time_test_mean=0.01,
            time_total_mean=0.11,
        )

    noise_summaries = [
        _ns("SFF_OD", 0.0, 0.95),
        _ns("SFF_OD", 0.5, 0.90),
        _ns("DVM_AD", 0.0, 0.91),
        _ns("DVM_AD", 0.5, 0.87),
        _ns("KNN", 0.0, 0.82),
        _ns("KNN", 0.5, 0.78),
    ]

    exporter = MatplotlibRQ2FigureExporter()
    captured: dict[str, Any] = {}
    orig_subplots = plt.subplots

    def spy_subplots(*args: Any, **kwargs: Any) -> Any:
        fig, ax = orig_subplots(*args, **kwargs)
        captured["ax"] = ax
        return fig, ax

    with patch("matplotlib.pyplot.subplots", side_effect=spy_subplots):
        out_path = exporter._render_heatmap(
            out_dir=tmp_path,
            stressor_name="irrelevant_features",
            noise_summaries=noise_summaries,
            metric_field="aucroc",
            metric_title="AUCROC",
        )

    assert out_path is not None and out_path.is_file()
    ax = captured["ax"]
    ytick_labels = ax.get_yticklabels()
    assert [lbl.get_text() for lbl in ytick_labels] == ["SFF_OD", "DVM_AD", "KNN"]
    assert ytick_labels[0].get_fontweight() == "bold"
    assert ytick_labels[1].get_fontweight() == "normal"
    assert ytick_labels[2].get_fontweight() == "normal"
    for lbl in ytick_labels:
        assert lbl.get_color() == "#0f172a"
    # Underline lines: 1 for y-tick[1] (DVM_AD) + 2 for second-best cells (one per column)
    assert len(ax.lines) == 3

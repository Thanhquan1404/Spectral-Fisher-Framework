"""Unit tests for MatplotlibRQ3FigureExporter."""

from __future__ import annotations

from pathlib import Path

from src.domain.entities.experiment_results import RQ3ArchetypeSummary, StatisticalTestReport
from src.domain.ports.experiment_ports import ReportingPort
from src.infrastructure.reporting.rq3_figure_exporter import MatplotlibRQ3FigureExporter


def _make_summary(model: str, archetype: str, aucroc: float, aucpr: float, f1: float) -> RQ3ArchetypeSummary:
    return RQ3ArchetypeSummary(
        model_name=model,
        archetype=archetype,
        n_datasets=5,
        n_units=25,
        aucroc_mean=aucroc,
        aucroc_std=0.02,
        aucpr_mean=aucpr,
        aucpr_std=0.03,
        accuracy_mean=0.90,
        accuracy_std=0.02,
        mcc_mean=0.65,
        mcc_std=0.03,
        f1_mean=f1,
        f1_std=0.02,
        precision_mean=0.75,
        precision_std=0.03,
        recall_mean=0.74,
        recall_std=0.03,
        time_train_mean=0.1,
        time_test_mean=0.02,
        time_total_mean=0.12,
    )


def test_rq3_figure_exporter_renders_radar_bar_heatmap_and_cd(tmp_path: Path) -> None:
    exporter = MatplotlibRQ3FigureExporter()
    assert isinstance(exporter, ReportingPort)

    summaries = [
        _make_summary("SFF_OD", "global", 0.96, 0.90, 0.85),
        _make_summary("SFF_OD", "cluster", 0.94, 0.88, 0.83),
        _make_summary("SFF_OD", "local", 0.91, 0.82, 0.77),
        _make_summary("SFF_OD", "dependency", 0.89, 0.79, 0.75),
        _make_summary("IForest", "global", 0.90, 0.80, 0.74),
        _make_summary("IForest", "cluster", 0.88, 0.77, 0.72),
        _make_summary("IForest", "local", 0.72, 0.55, 0.50),
        _make_summary("IForest", "dependency", 0.65, 0.45, 0.42),
    ]
    reports_by_arch = {
        "global": [
            StatisticalTestReport(
                metric="aucpr",
                n_datasets=5,
                n_models=2,
                friedman_stat=3.0,
                friedman_p=0.08,
                nemenyi_cd=0.88,
                avg_ranks={"SFF_OD": 1.0, "IForest": 2.0},
            )
        ]
    }

    rendered = exporter.render_rq3_figures(
        figures_dir=str(tmp_path),
        archetype_summaries=summaries,
        statistical_reports_by_archetype=reports_by_arch,
    )
    assert "rq3_radar_aucpr" in rendered
    assert "rq3_grouped_bar_aucpr" in rendered
    assert "rq3_heatmap_aucpr" in rendered
    assert "rq3_cd_global_aucpr" in rendered
    for path_str in rendered.values():
        assert Path(path_str).is_file()

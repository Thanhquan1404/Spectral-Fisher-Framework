"""Unit tests for scripts/combine_rq3_runs.py."""

from __future__ import annotations

from pathlib import Path

from scripts.combine_rq3_runs import combine_rq3_runs
from src.application.services.fold_preparation import (
    aggregate_kfold_summaries,
    aggregate_total_summaries,
    convert_rq3_to_rq1_units,
)
from src.domain.entities.experiment_results import (
    EvaluationMetrics,
    RQ3UnitResult,
    UnitResourceMetrics,
)
from src.infrastructure.persistence.experiment_result_store import FileExperimentResultStore


def _unit(ds: str, arch: str, model: str, aucpr: float) -> RQ3UnitResult:
    return RQ3UnitResult(
        run_id="r",
        dataset_name=ds,
        archetype=arch,
        model_name=model,
        model_family="spectral",
        deterministic=True,
        fold_index=1,
        seed=42,
        threshold=0.5,
        metrics=EvaluationMetrics(
            aucroc=0.90,
            aucpr=aucpr,
            accuracy=0.88,
            mcc=0.60,
            f1=0.75,
            precision=0.76,
            recall=0.74,
        ),
        resources=UnitResourceMetrics(0.1, 0.02, 0.12, 100.0, 2.0),
        status="OK",
    )


def test_combine_rq3_runs_merges_two_runs(tmp_path: Path) -> None:
    store = FileExperimentResultStore()
    run1 = tmp_path / "run_cpu"
    run2 = tmp_path / "run_gpu"

    for arch in ("global", "cluster", "local", "dependency"):
        u_cpu = [_unit("14_glass", arch, "SFF_OD", 0.90), _unit("6_cardio", arch, "SFF_OD", 0.88)]
        eq1 = convert_rq3_to_rq1_units(u_cpu)
        store.save_rq3_results(
            run_dir=str(run1 / arch),
            archetype=arch,
            setup_metadata={"archetype": arch},
            unit_results=u_cpu,
            kfold_summaries=aggregate_kfold_summaries(eq1),
            total_summaries=aggregate_total_summaries(eq1),
            statistical_reports=[],
        )

        u_gpu = [_unit("14_glass", arch, "DRLAD", 0.78), _unit("6_cardio", arch, "DRLAD", 0.80)]
        eq2 = convert_rq3_to_rq1_units(u_gpu)
        store.save_rq3_results(
            run_dir=str(run2 / arch),
            archetype=arch,
            setup_metadata={"archetype": arch},
            unit_results=u_gpu,
            kfold_summaries=aggregate_kfold_summaries(eq2),
            total_summaries=aggregate_total_summaries(eq2),
            statistical_reports=[],
        )

    out_dir = tmp_path / "combined"
    res = combine_rq3_runs([run1, run2], out_dir, render_figures=True)
    assert res["total_units"] == 16
    assert set(res["models"]) == {"SFF_OD", "DRLAD"}
    assert (out_dir / "summary" / "archetype_model_summary.csv").is_file()
    assert (out_dir / "summary" / "figures" / "rq3_radar_aucpr.png").is_file()
    assert (out_dir / "summary" / "figures" / "rq3_cd_grid_aucpr.png").is_file()
    assert (out_dir / "summary" / "figures" / "rq3_cd_grid_aucroc.png").is_file()

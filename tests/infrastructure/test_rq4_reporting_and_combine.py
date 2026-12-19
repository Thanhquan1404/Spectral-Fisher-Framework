"""Infrastructure tests for RQ4 log-log exponents, figure export, LaTeX snippets, CLI, and combiner."""

from __future__ import annotations

from pathlib import Path

from scripts.combine_rq4_runs import combine_rq4_runs
from scripts.run_rq4 import build_parser
from src.application.services.rq4_aggregation import (
    aggregate_rq4_efficiency_summaries,
    aggregate_rq4_scale_summaries,
    compute_rq4_scaling_exponents,
)
from src.domain.entities.experiment_results import (
    EvaluationMetrics,
    RQ4UnitResult,
    UnitResourceMetrics,
)
from src.infrastructure.persistence.experiment_result_store import FileExperimentResultStore
from src.infrastructure.reporting.rq4_figure_exporter import MatplotlibRQ4FigureExporter


def _make_unit(
    *,
    run_id: str,
    rq4_mode: str,
    dataset_name: str,
    sample_size: int,
    model_name: str,
    model_family: str,
    fold: int,
    repeat: int,
    host_tag: str,
    time_train: float,
    time_test: float,
    peak_rss: float,
    aucroc: float = 0.90,
    aucpr: float = 0.78,
    status: str = "OK",
) -> RQ4UnitResult:
    return RQ4UnitResult(
        run_id=run_id,
        rq4_mode=rq4_mode,
        dataset_name=dataset_name,
        sample_size=sample_size,
        n_train_samples=int(sample_size * 0.75),
        n_test_samples=int(sample_size * 0.25),
        n_features=10,
        model_name=model_name,
        model_family=model_family,
        deterministic=(model_name in ("SFF_OD", "KNFST", "PCA")),
        fold_index=fold,
        repeat_index=repeat,
        seed=42 if model_name in ("SFF_OD", "KNFST", "PCA") else 41 + repeat,
        host_tag=host_tag,
        execution_device="cuda:0" if model_family == "deep" else "cpu",
        threshold=0.5 if status == "OK" else None,
        metrics=(
            EvaluationMetrics(
                aucroc=aucroc,
                aucpr=aucpr,
                accuracy=0.90,
                mcc=0.65,
                f1=0.72,
                precision=0.75,
                recall=0.70,
            )
            if status == "OK"
            else None
        ),
        resources=(
            UnitResourceMetrics(
                time_train=time_train,
                time_test=time_test,
                time_total=time_train + time_test,
                peak_memory_mb=peak_rss,
                memory_delta_mb=peak_rss * 0.1,
                peak_memory_delta_mb=peak_rss * 0.15,
                peak_vram_mb=512.0 if model_family == "deep" else None,
                train_throughput_sps=(sample_size * 0.75) / max(time_train, 1e-6),
                test_throughput_sps=(sample_size * 0.25) / max(time_test, 1e-6),
            )
            if status == "OK"
            else None
        ),
        status=status,
        error_message=None if status == "OK" else f"Simulated {status}",
    )


def test_scaling_exponents_and_6_figures_and_multihost_combine(tmp_path: Path) -> None:
    sizes = (10_000, 25_000, 50_000, 100_000, 250_000, 500_000)

    # Host A (Windows GTX 1660 Super): SFF_OD (O(N)), KNFST (capped @ 3k), OCSVM (O(N^2) -> TIMEOUT@100k)
    win_b_units: list[RQ4UnitResult] = []
    for sz in sizes:
        for f in (1, 2):
            for r in (1, 2):
                win_b_units.append(
                    _make_unit(
                        run_id="win_b",
                        rq4_mode="donors_ladder",
                        dataset_name="11_donors",
                        sample_size=sz,
                        model_name="SFF_OD",
                        model_family="spectral",
                        fold=f,
                        repeat=r,
                        host_tag="win_gtx1660s",
                        time_train=0.05 * (sz / 10_000),
                        time_test=0.01 * (sz / 10_000),
                        peak_rss=150.0 + 0.4 * (sz / 1000.0),
                        aucroc=0.93,
                        aucpr=0.81,
                    )
                )
                win_b_units.append(
                    _make_unit(
                        run_id="win_b",
                        rq4_mode="donors_ladder",
                        dataset_name="11_donors",
                        sample_size=sz,
                        model_name="KNFST",
                        model_family="spectral",
                        fold=f,
                        repeat=r,
                        host_tag="win_gtx1660s",
                        time_train=1.2,
                        time_test=0.04 * (sz / 10_000),
                        peak_rss=220.0,
                        aucroc=0.82,
                        aucpr=0.55,
                    )
                )
                if sz < 100_000:
                    win_b_units.append(
                        _make_unit(
                            run_id="win_b",
                            rq4_mode="donors_ladder",
                            dataset_name="11_donors",
                            sample_size=sz,
                            model_name="OCSVM",
                            model_family="classical",
                            fold=f,
                            repeat=r,
                            host_tag="win_gtx1660s",
                            time_train=0.4 * ((sz / 10_000) ** 2),
                            time_test=0.1 * (sz / 10_000),
                            peak_rss=200.0 + 2.0 * (sz / 1000.0),
                            aucroc=0.80,
                            aucpr=0.50,
                        )
                    )
                elif sz == 100_000:
                    win_b_units.append(
                        _make_unit(
                            run_id="win_b",
                            rq4_mode="donors_ladder",
                            dataset_name="11_donors",
                            sample_size=sz,
                            model_name="OCSVM",
                            model_family="classical",
                            fold=f,
                            repeat=r,
                            host_tag="win_gtx1660s",
                            time_train=0.0,
                            time_test=0.0,
                            peak_rss=0.0,
                            status="TIMEOUT" if (f == 1 and r == 1) else "SKIPPED_AFTER_FAILURE",
                        )
                    )

    # Host B (GCP T4 High-RAM): AutoEncoder + SFF_OD calibration anchor
    gcp_b_units: list[RQ4UnitResult] = []
    for sz in sizes:
        for f in (1, 2):
            for r in (1, 2):
                gcp_b_units.append(
                    _make_unit(
                        run_id="gcp_b",
                        rq4_mode="donors_ladder",
                        dataset_name="11_donors",
                        sample_size=sz,
                        model_name="AutoEncoder",
                        model_family="deep",
                        fold=f,
                        repeat=r,
                        host_tag="gcp_t4_highram",
                        time_train=1.5 * (sz / 10_000),
                        time_test=0.02 * (sz / 10_000),
                        peak_rss=450.0 + 0.5 * (sz / 1000.0),
                        aucroc=0.86,
                        aucpr=0.64,
                    )
                )
                if sz == 10_000:
                    gcp_b_units.append(
                        _make_unit(
                            run_id="gcp_b",
                            rq4_mode="donors_ladder",
                            dataset_name="11_donors",
                            sample_size=sz,
                            model_name="SFF_OD",
                            model_family="spectral",
                            fold=f,
                            repeat=r,
                            host_tag="gcp_t4_highram",
                            time_train=0.08,
                            time_test=0.015,
                            peak_rss=160.0,
                            aucroc=0.93,
                            aucpr=0.81,
                        )
                    )

    # RQ4A datasets (win_a + gcp_a)
    win_a_units = [
        _make_unit(
            run_id="win_a",
            rq4_mode="dataset_efficiency",
            dataset_name=ds,
            sample_size=5000,
            model_name=m,
            model_family=fam,
            fold=1,
            repeat=1,
            host_tag="win_gtx1660s",
            time_train=t_tr,
            time_test=t_te,
            peak_rss=140.0,
            aucroc=roc,
            aucpr=pr,
        )
        for ds in ("2_annthyroid", "14_glass")
        for m, fam, t_tr, t_te, roc, pr in (
            ("SFF_OD", "spectral", 0.25, 0.02, 0.92, 0.78),
            ("PCA", "spectral", 0.06, 0.01, 0.79, 0.51),
        )
    ]
    gcp_a_units = [
        _make_unit(
            run_id="gcp_a",
            rq4_mode="dataset_efficiency",
            dataset_name=ds,
            sample_size=5000,
            model_name="DRLAD",
            model_family="deep",
            fold=1,
            repeat=1,
            host_tag="gcp_t4_highram",
            time_train=12.0,
            time_test=0.04,
            peak_rss=620.0,
            aucroc=0.84,
            aucpr=0.60,
        )
        for ds in ("2_annthyroid", "14_glass")
    ]

    store = FileExperimentResultStore()
    win_b_dir = tmp_path / "win_b"
    gcp_b_dir = tmp_path / "gcp_b"
    win_a_dir = tmp_path / "win_a"
    gcp_a_dir = tmp_path / "gcp_a"

    for r_dir, mode, units, h_tag in (
        (win_b_dir, "donors_ladder", win_b_units, "win_gtx1660s"),
        (gcp_b_dir, "donors_ladder", gcp_b_units, "gcp_t4_highram"),
        (win_a_dir, "dataset_efficiency", win_a_units, "win_gtx1660s"),
        (gcp_a_dir, "dataset_efficiency", gcp_a_units, "gcp_t4_highram"),
    ):
        sc = aggregate_rq4_scale_summaries(units)
        eff = aggregate_rq4_efficiency_summaries(sc) if mode == "dataset_efficiency" else ()
        exp = compute_rq4_scaling_exponents(sc) if mode == "donors_ladder" else ()
        store.save_rq4_results(
            run_dir=str(r_dir),
            rq4_mode=mode,
            setup_metadata={
                "host_tag": h_tag,
                "hosts": {h_tag: {"os_name": "Windows" if "win" in h_tag else "Linux", "cpu_count": 8}},
                "n_splits": 2,
                "timing_repeats": 2,
                "warmup_runs": 1,
            },
            unit_results=units,
            scale_summaries=sc,
            efficiency_summaries=eff,
            scaling_exponents=exp,
        )

    # Verify exact scaling exponent recovery on OCSVM (alpha ~ 2.0) and SFF_OD (alpha ~ 1.0)
    win_sc = aggregate_rq4_scale_summaries(win_b_units)
    win_exp = compute_rq4_scaling_exponents(win_sc)
    sff_exp = next(e for e in win_exp if e.model_name == "SFF_OD" and e.phase == "train")
    ocsvm_exp = next(e for e in win_exp if e.model_name == "OCSVM" and e.phase == "train")
    assert sff_exp.alpha is not None and abs(sff_exp.alpha - 1.0) < 0.05
    assert sff_exp.r_squared is not None and sff_exp.r_squared > 0.99
    assert ocsvm_exp.alpha is not None and abs(ocsvm_exp.alpha - 2.0) < 0.05
    assert ocsvm_exp.breakdown_size == 100_000
    assert ocsvm_exp.breakdown_reason == "TIMEOUT"

    # Combine across hosts and verify figures + cross-host calibration (no LaTeX files)
    combined_dir = tmp_path / "combined"
    res = combine_rq4_runs(
        output_dir=combined_dir,
        rq4a_runs=[win_a_dir, gcp_a_dir],
        rq4b_runs=[win_b_dir, gcp_b_dir],
        render_figures=True,
    )
    assert set(res["hosts"]) == {"gcp_t4_highram", "win_gtx1660s"}
    figs_dir = combined_dir / "figures"
    for stem in (
        "rq4b_temporal_scaling_curves",
        "rq4b_temporal_scaling_lightweight",
        "rq4b_memory_scaling_curves",
        "rq4b_scale_resilience_curves",
        "rq4a_accuracy_efficiency_pareto",
        "rq4a_time_comparison_vs_sff",
        "rq4a_memory_comparison_vs_sff",
        "rq4a_memory_spike_comparison_vs_sff",
        "rq4a_time_distribution_47datasets",
        "rq4a_memory_distribution_47datasets",
    ):
        assert (figs_dir / f"{stem}.png").is_file()
        assert (figs_dir / f"{stem}.pdf").is_file()

    # Also verify RQ4A distribution & relative comparison figures and summary CSVs
    rq4a_figs = combined_dir / "rq4a_efficiency" / "statistic" / "figures"
    assert (rq4a_figs / "rq4a_time_comparison_vs_sff.png").is_file()
    assert (rq4a_figs / "rq4a_memory_comparison_vs_sff.png").is_file()
    assert (rq4a_figs / "rq4a_time_distribution_47datasets.png").is_file()
    assert (rq4a_figs / "rq4a_memory_distribution_47datasets.png").is_file()

    assert list(combined_dir.rglob("*.tex")) == []
    assert (combined_dir / "rq4a_efficiency" / "statistic" / "rq4a_model_efficiency_summary.csv").is_file()
    assert (combined_dir / "rq4b_scalability" / "statistic" / "rq4_cross_host_calibration.csv").is_file()
    env_md = (combined_dir / "rq4b_scalability" / "statistic" / "rq4_environment_protocol.md").read_text()
    assert "`4` timed runs" in env_md
    assert "win_gtx1660s" in env_md
    assert "gcp_t4_highram" in env_md


def test_combine_rq4a_only_with_donors_dataset_does_not_render_rq4b(tmp_path: Path) -> None:
    units = [
        _make_unit(
            run_id="only_a",
            rq4_mode="dataset_efficiency",
            dataset_name=ds,
            sample_size=10_000,
            model_name=m,
            model_family=fam,
            fold=1,
            repeat=1,
            host_tag="host1",
            time_train=t_tr,
            time_test=t_te,
            peak_rss=rss,
        )
        for ds in ("11_donors", "2_annthyroid")
        for m, fam, t_tr, t_te, rss in (
            ("SFF_OD", "spectral", 0.25, 0.02, 180.0),
            ("PCA", "spectral", 0.06, 0.01, 200.0),
        )
    ]
    run_a = tmp_path / "run_a"
    sc = aggregate_rq4_scale_summaries(units)
    eff = aggregate_rq4_efficiency_summaries(sc)
    FileExperimentResultStore().save_rq4_results(
        run_dir=str(run_a),
        rq4_mode="dataset_efficiency",
        setup_metadata={"host_tag": "host1", "n_splits": 2, "timing_repeats": 1, "warmup_runs": 0},
        unit_results=units,
        scale_summaries=sc,
        efficiency_summaries=eff,
    )
    out_dir = tmp_path / "out_a"
    combine_rq4_runs(output_dir=out_dir, rq4a_runs=[run_a], render_figures=True)
    figs_dir = out_dir / "figures"
    assert (figs_dir / "rq4a_time_comparison_vs_sff.png").is_file()
    assert (figs_dir / "rq4a_memory_comparison_vs_sff.png").is_file()
    assert not any(p.name.startswith("rq4b_") for p in figs_dir.iterdir())
    assert list(out_dir.rglob("*.tex")) == []


def test_run_rq4_cli_parser_defaults() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "--run-name",
            "rq4_scalability_donors",
            "--host-tag",
            "win_gtx1660s",
            "--sample-sizes",
            "10000",
            "25000",
            "--timing-repeats",
            "5",
            "--resume",
            "--retry-incomplete",
        ]
    )
    assert args.run_name == "rq4_scalability_donors"
    assert args.host_tag == "win_gtx1660s"
    assert args.sample_sizes == [10000, 25000]
    assert args.timing_repeats == 5
    assert args.resume is True
    assert args.retry_incomplete is True


def test_rq4_checkpoint_store_backward_compatible_and_3phase(tmp_path: Path) -> None:
    import json
    from src.infrastructure.persistence.rq4_checkpoint_store import RQ4CheckpointStore

    store = RQ4CheckpointStore(tmp_path / "ckpts")
    legacy_row = {
        "run_id": "legacy",
        "rq4_mode": "dataset_efficiency",
        "dataset_name": "1_ALOI",
        "sample_size": 10000,
        "n_train_samples": 7756,
        "n_test_samples": 2000,
        "n_features": 27,
        "model_name": "SFF_OD",
        "model_family": "spectral",
        "deterministic": True,
        "fold_index": 1,
        "repeat_index": 1,
        "seed": 42,
        "host_tag": "old_host",
        "execution_device": "cpu",
        "threshold": 0.5,
        "metrics": {"aucroc": 0.9, "aucpr": 0.8, "accuracy": 0.9, "mcc": 0.6, "f1": 0.7, "precision": 0.7, "recall": 0.7},
        "resources": {"time_train": 0.2, "time_test": 0.02, "time_total": 0.22, "peak_memory_mb": 650.0, "memory_delta_mb": 10.0},
        "status": "OK",
    }
    ledger = tmp_path / "ckpts" / "rq4_dataset_efficiency_units.jsonl"
    ledger.write_text(json.dumps(legacy_row) + "\n", encoding="utf-8")

    loaded = store.load_completed_units("dataset_efficiency")
    assert len(loaded) == 1
    unit = next(iter(loaded.values()))
    assert unit.resources is not None
    assert unit.resources.peak_memory_mb == 650.0
    assert unit.resources.fit_peak_rss_mb is None

    # Efficiency summary computes distribution fields even on legacy units
    sc = aggregate_rq4_scale_summaries([unit])
    eff = aggregate_rq4_efficiency_summaries(sc)
    assert len(eff) == 1
    assert eff[0].time_train_median == 0.2
    assert eff[0].time_train_p90 == 0.2

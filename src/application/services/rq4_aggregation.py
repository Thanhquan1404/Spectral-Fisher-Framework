"""Pure Application aggregation service for RQ4 efficiency, scaling curves, and log-log complexity."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
import math
import statistics

from src.domain.entities.experiment_results import (
    RQ4CrossHostCalibration,
    RQ4ModelEfficiencySummary,
    RQ4ScaleSummary,
    RQ4ScalingExponent,
    RQ4UnitResult,
)


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Compute linear-interpolated percentile q in [0, 100] from sorted sequence."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = (q / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _distribution_stats(values: Sequence[float]) -> tuple[float, float, float, float, float]:
    """Return (median, iqr, p90, min_val, max_val) over non-empty float sequence."""
    ordered = sorted(float(v) for v in values)
    med = _percentile(ordered, 50.0)
    q25 = _percentile(ordered, 25.0)
    q75 = _percentile(ordered, 75.0)
    p90 = _percentile(ordered, 90.0)
    return med, max(0.0, q75 - q25), p90, ordered[0], ordered[-1]


def _mean_std_median_iqr(values: Sequence[float]) -> tuple[float, float, float, float]:
    ordered = sorted(float(v) for v in values)
    mean_v = float(statistics.mean(ordered))
    std_v = float(statistics.stdev(ordered)) if len(ordered) >= 2 else 0.0
    median_v = float(statistics.median(ordered))
    if len(ordered) >= 4:
        qs = statistics.quantiles(ordered, n=4, method="inclusive")
        iqr_v = float(qs[2] - qs[0])
    elif len(ordered) >= 2:
        iqr_v = float(ordered[-1] - ordered[0])
    else:
        iqr_v = 0.0
    return mean_v, std_v, median_v, iqr_v


def _optional_mean_std(values: Sequence[float | None]) -> tuple[float | None, float | None]:
    present = [float(v) for v in values if v is not None]
    if not present:
        return None, None
    mean_v = float(statistics.mean(present))
    std_v = float(statistics.stdev(present)) if len(present) >= 2 else 0.0
    return mean_v, std_v


def _mean_or_none(values: Sequence[float | None]) -> float | None:
    present = [float(v) for v in values if v is not None]
    if not present:
        return None
    return float(statistics.mean(present))


def _resolve_failure_status(units: Sequence[RQ4UnitResult]) -> str | None:
    statuses = [u.status for u in units if u.status != "OK"]
    if not statuses:
        return None
    for priority in ("OOM", "TIMEOUT", "FAILED", "SKIPPED_AFTER_FAILURE"):
        if priority in statuses:
            return priority
    return statuses[0]


def aggregate_rq4_scale_summaries(
    unit_results: Sequence[RQ4UnitResult],
) -> tuple[RQ4ScaleSummary, ...]:
    """Aggregate raw RQ4 units per (dataset_name, sample_size, model_name)."""
    grouped: dict[tuple[str, int, str], list[RQ4UnitResult]] = defaultdict(list)
    for unit in unit_results:
        grouped[(unit.dataset_name, int(unit.sample_size), unit.model_name)].append(unit)

    summaries: list[RQ4ScaleSummary] = []
    for (dataset_name, sample_size, model_name) in sorted(grouped):
        items = grouped[(dataset_name, sample_size, model_name)]
        ok_items = [u for u in items if u.status == "OK" and u.resources is not None]
        sample_ref = ok_items[0] if ok_items else items[0]
        failure_status = None if ok_items else _resolve_failure_status(items)

        if not ok_items:
            summaries.append(
                RQ4ScaleSummary(
                    dataset_name=dataset_name,
                    sample_size=sample_size,
                    n_train_samples=sample_ref.n_train_samples,
                    n_test_samples=sample_ref.n_test_samples,
                    n_features=sample_ref.n_features,
                    model_name=model_name,
                    model_family=sample_ref.model_family,
                    host_tag=sample_ref.host_tag,
                    execution_device=sample_ref.execution_device,
                    n_runs_ok=0,
                    n_runs_total=len(items),
                    failure_status=failure_status,
                    time_train_mean=None,
                    time_train_std=None,
                    time_train_median=None,
                    time_train_iqr=None,
                    time_test_mean=None,
                    time_test_std=None,
                    time_test_median=None,
                    time_test_iqr=None,
                    time_total_mean=None,
                    time_total_std=None,
                    peak_memory_mb_mean=None,
                    peak_memory_mb_std=None,
                    memory_delta_mb_mean=None,
                    peak_memory_delta_mb_mean=None,
                    peak_memory_delta_mb_std=None,
                    peak_vram_mb_mean=None,
                    train_throughput_sps_mean=None,
                    test_throughput_sps_mean=None,
                    aucroc_mean=None,
                    aucroc_std=None,
                    aucpr_mean=None,
                    aucpr_std=None,
                    f1_mean=None,
                    recall_mean=None,
                )
            )
            continue

        tr_m, tr_s, tr_med, tr_iqr = _mean_std_median_iqr(
            [u.resources.time_train for u in ok_items if u.resources is not None]
        )
        te_m, te_s, te_med, te_iqr = _mean_std_median_iqr(
            [u.resources.time_test for u in ok_items if u.resources is not None]
        )
        tot_m, tot_s, _, _ = _mean_std_median_iqr(
            [u.resources.time_total for u in ok_items if u.resources is not None]
        )
        rss_m, rss_s, _, _ = _mean_std_median_iqr(
            [u.resources.peak_memory_mb for u in ok_items if u.resources is not None]
        )
        delta_m = _mean_or_none(
            [u.resources.memory_delta_mb for u in ok_items if u.resources is not None]
        )
        pdelta_m, pdelta_s = _optional_mean_std(
            [
                u.resources.peak_memory_delta_mb
                if u.resources.peak_memory_delta_mb is not None
                else max(0.0, u.resources.memory_delta_mb)
                for u in ok_items
                if u.resources is not None
            ]
        )
        vram_m = _mean_or_none(
            [u.resources.peak_vram_mb for u in ok_items if u.resources is not None]
        )
        tr_sps_m = _mean_or_none(
            [u.resources.train_throughput_sps for u in ok_items if u.resources is not None]
        )
        te_sps_m = _mean_or_none(
            [u.resources.test_throughput_sps for u in ok_items if u.resources is not None]
        )
        aucroc_m, aucroc_s = _optional_mean_std(
            [u.metrics.aucroc for u in ok_items if u.metrics is not None]
        )
        aucpr_m, aucpr_s = _optional_mean_std(
            [u.metrics.aucpr for u in ok_items if u.metrics is not None]
        )
        f1_m = _mean_or_none([u.metrics.f1 for u in ok_items if u.metrics is not None])
        rec_m = _mean_or_none([u.metrics.recall for u in ok_items if u.metrics is not None])

        load_t_m = _mean_or_none([u.resources.load_time_sec for u in ok_items if u.resources is not None])
        load_d_m = _mean_or_none([u.resources.load_memory_delta_mb for u in ok_items if u.resources is not None])
        fit_rss_m = _mean_or_none([u.resources.fit_peak_rss_mb for u in ok_items if u.resources is not None])
        fit_pd_m = _mean_or_none([u.resources.fit_peak_memory_delta_mb for u in ok_items if u.resources is not None])
        pred_rss_m = _mean_or_none([u.resources.predict_peak_rss_mb for u in ok_items if u.resources is not None])
        pred_pd_m = _mean_or_none([u.resources.predict_peak_memory_delta_mb for u in ok_items if u.resources is not None])

        summaries.append(
            RQ4ScaleSummary(
                dataset_name=dataset_name,
                sample_size=sample_size,
                n_train_samples=sample_ref.n_train_samples,
                n_test_samples=sample_ref.n_test_samples,
                n_features=sample_ref.n_features,
                model_name=model_name,
                model_family=sample_ref.model_family,
                host_tag=sample_ref.host_tag,
                execution_device=sample_ref.execution_device,
                n_runs_ok=len(ok_items),
                n_runs_total=len(items),
                failure_status=None,
                time_train_mean=tr_m,
                time_train_std=tr_s,
                time_train_median=tr_med,
                time_train_iqr=tr_iqr,
                time_test_mean=te_m,
                time_test_std=te_s,
                time_test_median=te_med,
                time_test_iqr=te_iqr,
                time_total_mean=tot_m,
                time_total_std=tot_s,
                peak_memory_mb_mean=rss_m,
                peak_memory_mb_std=rss_s,
                memory_delta_mb_mean=delta_m,
                peak_memory_delta_mb_mean=pdelta_m,
                peak_memory_delta_mb_std=pdelta_s,
                peak_vram_mb_mean=vram_m,
                train_throughput_sps_mean=tr_sps_m,
                test_throughput_sps_mean=te_sps_m,
                aucroc_mean=aucroc_m,
                aucroc_std=aucroc_s,
                aucpr_mean=aucpr_m,
                aucpr_std=aucpr_s,
                f1_mean=f1_m,
                recall_mean=rec_m,
                load_time_mean=load_t_m,
                load_memory_delta_mb_mean=load_d_m,
                fit_peak_rss_mb_mean=fit_rss_m,
                fit_peak_memory_delta_mb_mean=fit_pd_m,
                predict_peak_rss_mb_mean=pred_rss_m,
                predict_peak_memory_delta_mb_mean=pred_pd_m,
            )
        )
    return tuple(summaries)


def compute_rq4_scaling_exponents(
    scale_summaries: Sequence[RQ4ScaleSummary],
    *,
    dataset_name: str | None = None,
) -> tuple[RQ4ScalingExponent, ...]:
    """Fit empirical log-log power law T(N) ~ c * N^alpha across sample sizes for each model."""
    by_model: dict[str, list[RQ4ScaleSummary]] = defaultdict(list)
    for s in scale_summaries:
        if dataset_name is not None and s.dataset_name != dataset_name:
            continue
        by_model[s.model_name].append(s)

    exponents: list[RQ4ScalingExponent] = []
    for model_name in sorted(by_model):
        rows = sorted(by_model[model_name], key=lambda r: r.sample_size)
        model_family = rows[0].model_family
        ok_rows = [r for r in rows if r.n_runs_ok > 0]
        failed_rows = [r for r in rows if r.n_runs_ok == 0 and r.failure_status is not None]

        max_completed = max((r.sample_size for r in ok_rows), default=None)
        first_fail = failed_rows[0] if failed_rows else None
        breakdown_size = first_fail.sample_size if first_fail else None
        breakdown_reason = first_fail.failure_status if first_fail else None

        for phase, attr in (
            ("train", "time_train_mean"),
            ("test", "time_test_mean"),
            ("total", "time_total_mean"),
        ):
            pts = [
                (math.log10(float(r.sample_size)), math.log10(max(float(getattr(r, attr)), 1e-9)))
                for r in ok_rows
                if getattr(r, attr) is not None and float(getattr(r, attr)) > 0.0
            ]
            if len(pts) < 3:
                exponents.append(
                    RQ4ScalingExponent(
                        model_name=model_name,
                        model_family=model_family,
                        phase=phase,
                        alpha=None,
                        intercept_log10=None,
                        r_squared=None,
                        n_points_fitted=len(pts),
                        max_completed_size=max_completed,
                        breakdown_size=breakdown_size,
                        breakdown_reason=breakdown_reason,
                    )
                )
                continue

            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            x_bar = statistics.mean(xs)
            y_bar = statistics.mean(ys)
            s_xx = sum((x - x_bar) ** 2 for x in xs)
            if s_xx <= 1e-12:
                alpha = None
                intercept = None
                r_sq = None
            else:
                alpha = sum((x - x_bar) * (y - y_bar) for x, y in pts) / s_xx
                intercept = y_bar - alpha * x_bar
                ss_tot = sum((y - y_bar) ** 2 for y in ys)
                ss_res = sum((y - (alpha * x + intercept)) ** 2 for x, y in pts)
                r_sq = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 1.0

            exponents.append(
                RQ4ScalingExponent(
                    model_name=model_name,
                    model_family=model_family,
                    phase=phase,
                    alpha=alpha,
                    intercept_log10=intercept,
                    r_squared=r_sq,
                    n_points_fitted=len(pts),
                    max_completed_size=max_completed,
                    breakdown_size=breakdown_size,
                    breakdown_reason=breakdown_reason,
                )
            )
    return tuple(exponents)


def _compute_pareto_flags(
    points: list[tuple[str, float, float | None]],
) -> set[str]:
    """Identify models non-dominated in (lower time_total_mean, higher metric_mean)."""
    valid = [(name, t, m) for name, t, m in points if m is not None and t >= 0.0]
    pareto: set[str] = set()
    for name_i, time_i, metric_i in valid:
        dominated = False
        for name_j, time_j, metric_j in valid:
            if name_j == name_i:
                continue
            assert metric_i is not None and metric_j is not None
            if time_j <= time_i and metric_j >= metric_i and (time_j < time_i or metric_j > metric_i):
                dominated = True
                break
        if not dominated:
            pareto.add(name_i)
    return pareto


def aggregate_rq4_efficiency_summaries(
    scale_summaries: Sequence[RQ4ScaleSummary],
    *,
    reference_model: str = "SFF_OD",
) -> tuple[RQ4ModelEfficiencySummary, ...]:
    """Aggregate per-dataset RQ4A scale summaries into global model efficiency & Pareto table."""
    by_model: dict[str, list[RQ4ScaleSummary]] = defaultdict(list)
    for row in scale_summaries:
        if row.n_runs_ok > 0 and row.time_train_mean is not None:
            by_model[row.model_name].append(row)

    if not by_model:
        return ()

    ref_rows = by_model.get(reference_model, [])
    ref_train_mean = (
        float(statistics.mean([r.time_train_mean for r in ref_rows if r.time_train_mean is not None]))
        if ref_rows
        else None
    )
    ref_test_mean = (
        float(statistics.mean([r.time_test_mean for r in ref_rows if r.time_test_mean is not None]))
        if ref_rows
        else None
    )

    drafts: list[dict[str, object]] = []
    for model_name in sorted(by_model):
        rows = by_model[model_name]
        tr_vals = [r.time_train_mean for r in rows if r.time_train_mean is not None]
        te_vals = [r.time_test_mean for r in rows if r.time_test_mean is not None]
        tot_vals = [r.time_total_mean for r in rows if r.time_total_mean is not None]

        tr_m = float(statistics.mean(tr_vals))
        tr_s = float(statistics.stdev(tr_vals)) if len(tr_vals) >= 2 else 0.0
        tr_med, tr_iqr, tr_p90, tr_min, tr_max = _distribution_stats(tr_vals)
        te_m = float(statistics.mean(te_vals))
        te_s = float(statistics.stdev(te_vals)) if len(te_vals) >= 2 else 0.0
        te_med, te_iqr, te_p90, te_min, te_max = _distribution_stats(te_vals)
        tot_m = float(statistics.mean(tot_vals))
        tot_s = float(statistics.stdev(tot_vals)) if len(tot_vals) >= 2 else 0.0
        tot_med, tot_iqr, tot_p90, _, _ = _distribution_stats(tot_vals)

        rss_m = float(statistics.mean([r.peak_memory_mb_mean or 0.0 for r in rows]))
        delta_m = float(statistics.mean([r.memory_delta_mb_mean or 0.0 for r in rows]))
        pdelta_m = float(statistics.mean([r.peak_memory_delta_mb_mean or 0.0 for r in rows]))
        load_d_m = _mean_or_none([r.load_memory_delta_mb_mean for r in rows])
        fit_pd_m = _mean_or_none([r.fit_peak_memory_delta_mb_mean for r in rows])
        pred_pd_m = _mean_or_none([r.predict_peak_memory_delta_mb_mean for r in rows])
        vram_m = _mean_or_none([r.peak_vram_mb_mean for r in rows])
        tr_sps = float(statistics.mean([r.train_throughput_sps_mean or 0.0 for r in rows]))
        te_sps = float(statistics.mean([r.test_throughput_sps_mean or 0.0 for r in rows]))

        aucroc_m = _mean_or_none([r.aucroc_mean for r in rows])
        aucpr_m = _mean_or_none([r.aucpr_mean for r in rows])

        # Speedup factor of reference_model over this model (>1 means SFF_OD is faster)
        tr_speedup = (
            float(tr_m / ref_train_mean)
            if ref_train_mean is not None and ref_train_mean > 0.0
            else None
        )
        te_speedup = (
            float(te_m / ref_test_mean)
            if ref_test_mean is not None and ref_test_mean > 0.0
            else None
        )

        drafts.append(
            {
                "model_name": model_name,
                "model_family": rows[0].model_family,
                "host_tag": rows[0].host_tag,
                "execution_device": rows[0].execution_device,
                "n_datasets": len(rows),
                "n_runs_ok": sum(r.n_runs_ok for r in rows),
                "time_train_mean": tr_m,
                "time_train_std": tr_s,
                "time_test_mean": te_m,
                "time_test_std": te_s,
                "time_total_mean": tot_m,
                "time_total_std": tot_s,
                "peak_memory_mb_mean": rss_m,
                "memory_delta_mb_mean": delta_m,
                "peak_memory_delta_mb_mean": pdelta_m,
                "peak_vram_mb_mean": vram_m,
                "train_throughput_sps_mean": tr_sps,
                "test_throughput_sps_mean": te_sps,
                "train_speedup_vs_ref": tr_speedup,
                "test_speedup_vs_ref": te_speedup,
                "aucroc_mean": aucroc_m,
                "aucpr_mean": aucpr_m,
                "time_train_median": tr_med,
                "time_train_iqr": tr_iqr,
                "time_train_p90": tr_p90,
                "time_train_min": tr_min,
                "time_train_max": tr_max,
                "time_test_median": te_med,
                "time_test_iqr": te_iqr,
                "time_test_p90": te_p90,
                "time_test_min": te_min,
                "time_test_max": te_max,
                "time_total_median": tot_med,
                "time_total_iqr": tot_iqr,
                "time_total_p90": tot_p90,
                "load_memory_delta_mb_mean": load_d_m,
                "fit_peak_memory_delta_mb_mean": fit_pd_m,
                "predict_peak_memory_delta_mb_mean": pred_pd_m,
            }
        )

    pareto_roc = _compute_pareto_flags(
        [(str(d["model_name"]), float(d["time_total_mean"]), d["aucroc_mean"]) for d in drafts]  # type: ignore[arg-type]
    )
    pareto_pr = _compute_pareto_flags(
        [(str(d["model_name"]), float(d["time_total_mean"]), d["aucpr_mean"]) for d in drafts]  # type: ignore[arg-type]
    )

    return tuple(
        RQ4ModelEfficiencySummary(
            model_name=str(d["model_name"]),
            model_family=str(d["model_family"]),
            host_tag=str(d["host_tag"]),
            execution_device=str(d["execution_device"]),
            n_datasets=int(d["n_datasets"]),  # type: ignore[arg-type]
            n_runs_ok=int(d["n_runs_ok"]),  # type: ignore[arg-type]
            time_train_mean=float(d["time_train_mean"]),  # type: ignore[arg-type]
            time_train_std=float(d["time_train_std"]),  # type: ignore[arg-type]
            time_test_mean=float(d["time_test_mean"]),  # type: ignore[arg-type]
            time_test_std=float(d["time_test_std"]),  # type: ignore[arg-type]
            time_total_mean=float(d["time_total_mean"]),  # type: ignore[arg-type]
            time_total_std=float(d["time_total_std"]),  # type: ignore[arg-type]
            peak_memory_mb_mean=float(d["peak_memory_mb_mean"]),  # type: ignore[arg-type]
            memory_delta_mb_mean=float(d["memory_delta_mb_mean"]),  # type: ignore[arg-type]
            peak_memory_delta_mb_mean=float(d["peak_memory_delta_mb_mean"]),  # type: ignore[arg-type]
            peak_vram_mb_mean=d["peak_vram_mb_mean"],  # type: ignore[arg-type]
            train_throughput_sps_mean=float(d["train_throughput_sps_mean"]),  # type: ignore[arg-type]
            test_throughput_sps_mean=float(d["test_throughput_sps_mean"]),  # type: ignore[arg-type]
            train_speedup_vs_ref=d["train_speedup_vs_ref"],  # type: ignore[arg-type]
            test_speedup_vs_ref=d["test_speedup_vs_ref"],  # type: ignore[arg-type]
            aucroc_mean=d["aucroc_mean"],  # type: ignore[arg-type]
            aucpr_mean=d["aucpr_mean"],  # type: ignore[arg-type]
            is_pareto_aucroc=str(d["model_name"]) in pareto_roc,
            is_pareto_aucpr=str(d["model_name"]) in pareto_pr,
            time_train_median=d["time_train_median"],  # type: ignore[arg-type]
            time_train_iqr=d["time_train_iqr"],  # type: ignore[arg-type]
            time_train_p90=d["time_train_p90"],  # type: ignore[arg-type]
            time_train_min=d["time_train_min"],  # type: ignore[arg-type]
            time_train_max=d["time_train_max"],  # type: ignore[arg-type]
            time_test_median=d["time_test_median"],  # type: ignore[arg-type]
            time_test_iqr=d["time_test_iqr"],  # type: ignore[arg-type]
            time_test_p90=d["time_test_p90"],  # type: ignore[arg-type]
            time_test_min=d["time_test_min"],  # type: ignore[arg-type]
            time_test_max=d["time_test_max"],  # type: ignore[arg-type]
            time_total_median=d["time_total_median"],  # type: ignore[arg-type]
            time_total_iqr=d["time_total_iqr"],  # type: ignore[arg-type]
            time_total_p90=d["time_total_p90"],  # type: ignore[arg-type]
            load_memory_delta_mb_mean=d["load_memory_delta_mb_mean"],  # type: ignore[arg-type]
            fit_peak_memory_delta_mb_mean=d["fit_peak_memory_delta_mb_mean"],  # type: ignore[arg-type]
            predict_peak_memory_delta_mb_mean=d["predict_peak_memory_delta_mb_mean"],  # type: ignore[arg-type]
        )
        for d in drafts
    )


def compute_cross_host_calibrations(
    unit_results: Sequence[RQ4UnitResult],
) -> tuple[RQ4CrossHostCalibration, ...]:
    """Compute timing ratios for any (model, dataset, sample_size) run on multiple hosts."""
    grouped: dict[tuple[str, str, int, str], dict[str, list[RQ4UnitResult]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for u in unit_results:
        if u.status == "OK" and u.resources is not None:
            grouped[(u.rq4_mode, u.dataset_name, int(u.sample_size), u.model_name)][u.host_tag].append(u)

    calibrations: list[RQ4CrossHostCalibration] = []
    for (rq4_mode, ds_name, sample_size, model_name), by_host in sorted(grouped.items()):
        hosts = sorted(by_host.keys())
        if len(hosts) < 2:
            continue
        host_a, host_b = hosts[0], hosts[1]
        a_train = statistics.mean([u.resources.time_train for u in by_host[host_a] if u.resources])
        b_train = statistics.mean([u.resources.time_train for u in by_host[host_b] if u.resources])
        a_test = statistics.mean([u.resources.time_test for u in by_host[host_a] if u.resources])
        b_test = statistics.mean([u.resources.time_test for u in by_host[host_b] if u.resources])
        calibrations.append(
            RQ4CrossHostCalibration(
                model_name=model_name,
                rq4_mode=rq4_mode,
                dataset_name=ds_name,
                sample_size=sample_size,
                host_a=host_a,
                host_b=host_b,
                host_a_train_sec=float(a_train),
                host_b_train_sec=float(b_train),
                train_ratio_a_over_b=float(a_train / max(b_train, 1e-9)),
                host_a_test_sec=float(a_test),
                host_b_test_sec=float(b_test),
                test_ratio_a_over_b=float(a_test / max(b_test, 1e-9)),
            )
        )
    return tuple(calibrations)

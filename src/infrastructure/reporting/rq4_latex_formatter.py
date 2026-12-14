"""LaTeX table and environment/run-count protocol formatter for RQ4 Section 4.4.1."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from src.domain.entities.experiment_results import (
    RQ4CrossHostCalibration,
    RQ4ModelEfficiencySummary,
    RQ4ScaleSummary,
    RQ4ScalingExponent,
)


def _tex_escape(text: str) -> str:
    return (
        text.replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def _display_model_tex(model_name: str, knfst_cap: int | None = 3000) -> str:
    escaped = _tex_escape(model_name)
    if model_name.upper() == "KNFST" and knfst_cap is not None:
        return f"\\texttt{{{escaped}}} ($\\le {knfst_cap:,}$)"
    return f"\\texttt{{{escaped}}}"


def build_environment_protocol_docs(
    setup_metadata: dict[str, Any],
    *,
    cross_host_calibrations: Sequence[RQ4CrossHostCalibration] = (),
) -> tuple[str, str]:
    """Generate both Markdown and drop-in LaTeX environment + run-count protocol disclosures."""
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
        md_lines.extend(
            [
                f"- **Execution Policy:** `{exec_policy.get('mode', 'adaptive_hybrid')}` (`model_threads={exec_policy.get('model_threads', 1)}`, `cpu_workers={exec_policy.get('resolved_cpu_workers', 1)}` for $N \\le {exec_policy.get('parallel_max_samples', 25000):,}$, strict `W=1` above; `heap_drift_recycle_mb={exec_policy.get('heap_drift_recycle_mb', 64.0)}`)",
            ]
        )
    if isinstance(parallel_cal, dict):
        md_lines.append(
            f"- **Parallel Drift Calibration:** `status={parallel_cal.get('status')}` | `effective_workers={parallel_cal.get('effective_workers')}` | `drift_pct={parallel_cal.get('drift_pct')}` | {parallel_cal.get('notes', '')}"
        )
    elif isinstance(parallel_cals, dict) and parallel_cals:
        for h_k, cal_d in sorted(parallel_cals.items()):
            md_lines.append(
                f"- **Parallel Drift Calibration (`{h_k}`):** `status={cal_d.get('status')}` | `effective_workers={cal_d.get('effective_workers')}` | `drift_pct={cal_d.get('drift_pct')}`"
            )
    md_lines.append("")
    md_lines.append("## Execution Hosts")
    if not hosts:
        hw = setup_metadata.get("hardware_details", {})
        if hw:
            hosts[str(setup_metadata.get("host_tag", "default"))] = hw

    host_tex_parts: list[str] = []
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
        lib_str = ", ".join(
            f"{k}=={v}" for k, v in libs.items() if v is not None
        )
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
        host_tex_parts.append(
            f"\\texttt{{{_tex_escape(h_tag)}}} ({_tex_escape(os_str)}, {_tex_escape(str(cpu_str))}, "
            f"{_tex_escape(cores_str)}, {_tex_escape(ram_str)}, {_tex_escape(gpu_str)})"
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

    hosts_tex = "; ".join(host_tex_parts) if host_tex_parts else "CPU/GPU host"
    cal_tex = ""
    if cross_host_calibrations:
        first = cross_host_calibrations[0]
        cal_tex = (
            f" Cross-host calibration via \\texttt{{{_tex_escape(first.model_name)}}} "
            f"yielded a train ratio of {first.train_ratio_a_over_b:.2f}$\\times$ "
            f"and test ratio of {first.test_ratio_a_over_b:.2f}$\\times$ "
            f"between \\texttt{{{_tex_escape(first.host_a)}}} and \\texttt{{{_tex_escape(first.host_b)}}}."
        )

    if isinstance(parallel_cal, dict) and parallel_cal.get("drift_pct") is not None:
        cal_tex += (
            f" Startup disjoint physical-core calibration ($W={parallel_cal.get('effective_workers', 1)}$, "
            f"1 thread/model) measured {float(parallel_cal['drift_pct']):+.2f}\\% timing drift vs. strict serial ($W=1$)."
        )

    tex_snippet = (
        "% Auto-generated RQ4 Environment & Run-Count Disclosure\n"
        f"Hardware and software: {hosts_tex}. "
        f"Each model and dataset/scale point is evaluated over {n_splits} stratified folds $\\times$ "
        f"{timing_repeats} timing repeats ({total_timed} timed runs after {warmup_runs} untimed warmup pass), "
        "reporting mean $\\pm$ standard deviation and cross-dataset median [IQR]."
        f"{cal_tex}\n"
    )
    return "\n".join(md_lines), tex_snippet


def build_rq4a_latex_table(
    efficiency_summaries: Sequence[RQ4ModelEfficiencySummary],
    setup_metadata: dict[str, Any],
) -> str:
    """Build drop-in LaTeX table for RQ4A multi-dataset computational efficiency."""
    if not efficiency_summaries:
        return "% No RQ4A efficiency summaries available.\n"

    n_splits = int(setup_metadata.get("n_splits", 5))
    timing_repeats = int(setup_metadata.get("timing_repeats", 5))
    total_runs = n_splits * timing_repeats

    fastest_train = min(s.time_train_mean for s in efficiency_summaries)
    fastest_test = min(s.time_test_mean for s in efficiency_summaries)

    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        (
            "\\caption{RQ4A Computational Efficiency across "
            f"{efficiency_summaries[0].n_datasets} ADBench Classical datasets (capped at $N\\le 10,000$). "
            f"Mean $\\pm$ std over {total_runs} timed runs ({n_splits} folds $\\times$ {timing_repeats} repeats).}}"
        ),
        "\\label{tab:rq4a_efficiency}",
        "\\scriptsize",
        "\\begin{tabular}{llcccccccc}",
        "\\toprule",
        "\\textbf{Model} & \\textbf{Host} & \\textbf{Train Mean (s)} $\\downarrow$ & \\textbf{Train Med [IQR]} & \\textbf{Test Mean (s)} $\\downarrow$ & \\textbf{Test Med [IQR]} & \\textbf{Peak RSS (MB)} $\\downarrow$ & \\textbf{Fit $\\Delta$ (MB)} $\\downarrow$ & \\textbf{AUCROC} $\\uparrow$ & \\textbf{AUCPR} $\\uparrow$ \\\\",
        "\\midrule",
    ]
    ordered = sorted(
        efficiency_summaries,
        key=lambda s: (0 if "SFF_OD" == s.model_name else 1, s.model_family, s.time_train_mean),
    )
    for row in ordered:
        tr_str = f"{row.time_train_mean:.3f}"
        te_str = f"{row.time_test_mean:.3f}"
        if abs(row.time_train_mean - fastest_train) < 1e-9:
            tr_str = f"\\textbf{{{tr_str}}}"
        if abs(row.time_test_mean - fastest_test) < 1e-9:
            te_str = f"\\textbf{{{te_str}}}"
        tr_med_str = (
            f"{row.time_train_median:.3f} [{(row.time_train_iqr or 0.0):.3f}]"
            if row.time_train_median is not None
            else "--"
        )
        te_med_str = (
            f"{row.time_test_median:.3f} [{(row.time_test_iqr or 0.0):.3f}]"
            if row.time_test_median is not None
            else "--"
        )
        fit_delta_val = (
            row.fit_peak_memory_delta_mb_mean
            if row.fit_peak_memory_delta_mb_mean is not None
            else row.peak_memory_delta_mb_mean
        )
        roc_str = f"{row.aucroc_mean:.3f}" if row.aucroc_mean is not None else "--"
        pr_str = f"{row.aucpr_mean:.3f}" if row.aucpr_mean is not None else "--"
        prefix = "\\rowcolor{gray!10} " if row.model_name.startswith("SFF") else ""
        lines.append(
            f"{prefix}{_display_model_tex(row.model_name, knfst_cap=None)} & "
            f"\\texttt{{{_tex_escape(row.host_tag)}}} & "
            f"{tr_str} & {tr_med_str} & {te_str} & {te_med_str} & "
            f"{row.peak_memory_mb_mean:.1f} & {fit_delta_val:.1f} & "
            f"{roc_str} & {pr_str} \\\\"
        )

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    return "\n".join(lines)


def build_rq4b_latex_table(
    scale_summaries: Sequence[RQ4ScaleSummary],
    scaling_exponents: Sequence[RQ4ScalingExponent],
    setup_metadata: dict[str, Any],
) -> str:
    """Build drop-in LaTeX table for RQ4B 11_donors sample ladder (10k..500k + exponent alpha)."""
    if not scale_summaries:
        return "% No RQ4B scale summaries available.\n"

    key_sizes = [10_000, 50_000, 100_000, 250_000, 500_000]
    available_sizes = sorted({s.sample_size for s in scale_summaries})
    selected_sizes = [sz for sz in key_sizes if sz in available_sizes]
    if not selected_sizes:
        selected_sizes = available_sizes[:5]

    lookup = {(s.model_name, s.sample_size): s for s in scale_summaries}
    exp_lookup = {
        (e.model_name, e.phase): e for e in scaling_exponents
    }
    models = sorted(
        {s.model_name for s in scale_summaries},
        key=lambda m: (0 if m == "SFF_OD" else 1, m),
    )

    n_splits = int(setup_metadata.get("n_splits", 5))
    timing_repeats = int(setup_metadata.get("timing_repeats", 5))
    size_headers = " & ".join(f"\\textbf{{{sz // 1000}k}}" for sz in selected_sizes)
    col_spec = "ll" + "c" * len(selected_sizes) + "cc"

    lines = [
        "\\begin{table*}[!htbp]",
        "\\centering",
        (
            "\\caption{RQ4B Temporal Scalability on \\textit{11\\_donors} (Train+Test total time in seconds, "
            f"mean over {n_splits * timing_repeats} runs: {n_splits} folds $\\times$ {timing_repeats} repeats) "
            "and empirical power-law exponent $\\hat{\\alpha}$ ($T(N)\\propto N^{\\hat{\\alpha}}$).}"
        ),
        "\\label{tab:rq4b_scalability}",
        "\\scriptsize",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        f"\\textbf{{Model}} & \\textbf{{Host}} & {size_headers} & \\textbf{{$\\hat{{\\alpha}}_{{\\text{{train}}}}$}} & \\textbf{{Max $N$}} \\\\",
        "\\midrule",
    ]

    for m_name in models:
        host_tag = next(
            (lookup[(m_name, sz)].host_tag for sz in available_sizes if (m_name, sz) in lookup),
            "default",
        )
        cells: list[str] = []
        for sz in selected_sizes:
            row = lookup.get((m_name, sz))
            if row is None:
                cells.append("--")
            elif row.n_runs_ok > 0 and row.time_total_mean is not None:
                cells.append(f"{row.time_total_mean:.2f}")
            else:
                cells.append(f"\\textit{{{_tex_escape(row.failure_status or 'FAIL')}}}")

        exp_tr = exp_lookup.get((m_name, "train"))
        alpha_str = f"{exp_tr.alpha:.2f}" if (exp_tr and exp_tr.alpha is not None) else "--"
        max_n_str = (
            f"{exp_tr.max_completed_size:,}"
            if (exp_tr and exp_tr.max_completed_size is not None)
            else "--"
        )
        prefix = "\\rowcolor{gray!10} " if m_name.startswith("SFF") else ""
        lines.append(
            f"{prefix}{_display_model_tex(m_name)} & \\texttt{{{_tex_escape(host_tag)}}} & "
            + " & ".join(cells)
            + f" & {alpha_str} & {max_n_str} \\\\"
        )

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    return "\n".join(lines)

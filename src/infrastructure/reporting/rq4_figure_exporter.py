"""Headless Matplotlib renderer exporting RQ4 scaling curves, memory, Pareto, and throughput figures."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from src.domain.entities.experiment_results import (
    RQ4ModelEfficiencySummary,
    RQ4ScaleSummary,
    RQ4ScalingExponent,
)

_SFF_STYLES: dict[str, dict[str, Any]] = {
    "SFF_OD": {"color": "#15803d", "marker": "o", "linewidth": 2.6, "markersize": 6.0, "zorder": 15},
    "SFF": {"color": "#15803d", "marker": "o", "linewidth": 2.6, "markersize": 6.0, "zorder": 15},
    "SFF_OD_V1_2": {"color": "#2563eb", "marker": "^", "linewidth": 2.2, "markersize": 5.2, "zorder": 13},
    "SFF_OD_V2": {"color": "#9333ea", "marker": "D", "linewidth": 2.2, "markersize": 5.2, "zorder": 13},
    "SFF_OD_V2_2": {"color": "#ea580c", "marker": "v", "linewidth": 2.2, "markersize": 5.2, "zorder": 13},
}

_PALETTE: list[str] = [
    "#0891b2",
    "#dc2626",
    "#4f46e5",
    "#b45309",
    "#475569",
    "#65a30d",
    "#db2777",
    "#0284c7",
    "#7c3aed",
    "#d97706",
    "#059669",
    "#334155",
    "#be123c",
    "#0f766e",
    "#6d28d9",
]

_FAMILY_COLORS: dict[str, str] = {
    "proposed": "#15803d",
    "spectral": "#2563eb",
    "classical": "#0891b2",
    "deep": "#dc2626",
}

_FAMILY_MARKERS: dict[str, str] = {
    "proposed": "*",
    "spectral": "D",
    "classical": "o",
    "deep": "^",
}


def _model_style(model_name: str, idx: int) -> tuple[dict[str, Any], bool]:
    norm = model_name.upper().replace("-", "_")
    if norm in _SFF_STYLES:
        return dict(_SFF_STYLES[norm]), True
    if "SFF" in norm:
        return {
            "color": "#16a34a",
            "marker": "o",
            "linewidth": 2.2,
            "markersize": 5.2,
            "zorder": 12,
        }, True
    return {
        "color": _PALETTE[idx % len(_PALETTE)],
        "marker": ["s", "^", "v", "D", "P", "X", "<", ">"][idx % 8],
        "linewidth": 1.5,
        "markersize": 4.2,
        "zorder": 4,
    }, False


def _display_label(model_name: str, alpha: float | None = None) -> str:
    label = model_name
    if model_name.upper() == "KNFST":
        label = "KNFST (capped @ 3k)"
    if alpha is not None:
        label = f"{label} ($\\alpha$={alpha:.2f})"
    return label


def _format_k_axis(ax: plt.Axes, sizes: Sequence[int]) -> None:
    if not sizes:
        return
    ax.set_xticks(list(sizes))
    ax.set_xticklabels(
        [f"{sz // 1000}k" if sz >= 1000 else str(sz) for sz in sizes],
        rotation=35,
        ha="right",
        fontsize=8,
    )
    ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.45)


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return {f"{stem}_png": str(png_path), f"{stem}_pdf": str(pdf_path)}


def _add_reference_slopes(ax: plt.Axes, sizes: Sequence[int], baseline_y: float) -> None:
    if len(sizes) < 2 or baseline_y <= 0.0:
        return
    xs = np.array(sizes, dtype=float)
    n0 = xs[0]
    # O(N log N) reference anchored at (n0, baseline_y)
    ref_nlogn = baseline_y * (xs * np.log2(np.maximum(xs, 2.0))) / (n0 * np.log2(max(n0, 2.0)))
    # O(N^2) reference anchored at (n0, baseline_y * 1.5)
    ref_n2 = (baseline_y * 1.5) * (xs / n0) ** 2
    ax.plot(xs, ref_nlogn, linestyle=":", color="#64748b", linewidth=1.2, label=r"Ref $O(N \log N)$")
    ax.plot(xs, ref_n2, linestyle="-.", color="#94a3b8", linewidth=1.2, label=r"Ref $O(N^2)$")


def _boxplot_horizontal(ax: plt.Axes, data: list[list[float]], positions: np.ndarray) -> dict[str, Any]:
    """Call ax.boxplot horizontally without triggering Matplotlib 3.11+ deprecation warnings."""
    import inspect

    kwargs: dict[str, Any] = {
        "positions": positions,
        "widths": 0.52,
        "patch_artist": True,
        "showfliers": False,
        "medianprops": {"color": "#0f172a", "linewidth": 1.8},
        "whiskerprops": {"linewidth": 1.0, "color": "#475569"},
        "capprops": {"linewidth": 1.0, "color": "#475569"},
    }
    if "orientation" in inspect.signature(ax.boxplot).parameters:
        kwargs["orientation"] = "horizontal"
    else:
        kwargs["vert"] = False
    return ax.boxplot(data, **kwargs)


class MatplotlibRQ4FigureExporter:
    """Renders RQ4 temporal scaling, memory scaling, scale resilience, Pareto, and throughput figures."""

    def render_rq4_figures(
        self,
        *,
        figures_dir: str,
        rq4_mode: str,
        scale_summaries: Sequence[RQ4ScaleSummary],
        efficiency_summaries: Sequence[RQ4ModelEfficiencySummary] = (),
        scaling_exponents: Sequence[RQ4ScalingExponent] = (),
    ) -> dict[str, str]:
        out_dir = Path(figures_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        artifacts: dict[str, str] = {}

        if rq4_mode in ("donors_ladder", "combined") and scale_summaries:
            donors_rows = [
                r
                for r in scale_summaries
                if rq4_mode == "donors_ladder" or "donor" in r.dataset_name.lower()
            ]
            if not donors_rows:
                donors_rows = list(scale_summaries)
            artifacts.update(
                self._render_temporal_scaling(
                    out_dir, donors_rows, scaling_exponents, lightweight_only=False
                )
            )
            artifacts.update(
                self._render_temporal_scaling(
                    out_dir, donors_rows, scaling_exponents, lightweight_only=True
                )
            )
            artifacts.update(self._render_memory_scaling(out_dir, donors_rows))
            artifacts.update(self._render_scale_resilience(out_dir, donors_rows))

        if rq4_mode in ("dataset_efficiency", "combined") and efficiency_summaries:
            artifacts.update(self._render_pareto_scatter(out_dir, efficiency_summaries))
            artifacts.update(self._render_throughput_speedup_bars(out_dir, efficiency_summaries))
            rq4a_rows = [
                r
                for r in scale_summaries
                if rq4_mode == "dataset_efficiency"
                or (r.sample_size <= 10_000 and "donor" not in r.dataset_name.lower())
            ]
            if rq4a_rows:
                artifacts.update(self._render_time_distribution_47datasets(out_dir, rq4a_rows))
                artifacts.update(self._render_memory_distribution_47datasets(out_dir, rq4a_rows))

        return artifacts

    def _render_temporal_scaling(
        self,
        out_dir: Path,
        rows: Sequence[RQ4ScaleSummary],
        exponents: Sequence[RQ4ScalingExponent],
        *,
        lightweight_only: bool,
    ) -> dict[str, str]:
        by_model: dict[str, list[RQ4ScaleSummary]] = defaultdict(list)
        for r in rows:
            by_model[r.model_name].append(r)

        if lightweight_only:
            # Keep SFF* plus models that complete at least the median max size without timing out early
            max_sz_all = max((r.sample_size for r in rows), default=0)
            selected: dict[str, list[RQ4ScaleSummary]] = {}
            for m_name, m_rows in by_model.items():
                ok_rows = [r for r in m_rows if r.n_runs_ok > 0]
                if not ok_rows:
                    continue
                max_done = max(r.sample_size for r in ok_rows)
                mean_tot = float(np.mean([r.time_total_mean or 0.0 for r in ok_rows]))
                if m_name.upper().startswith("SFF") or (
                    max_done >= max_sz_all * 0.5 and mean_tot < 120.0
                ):
                    selected[m_name] = m_rows
            if len(selected) >= 2:
                by_model = selected

        all_sizes = sorted({r.sample_size for r in rows})
        exp_map = {(e.model_name, e.phase): e.alpha for e in exponents}

        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharex=True)
        panel_specs = [
            (axes[0], "time_train_mean", "time_train_std", "Training Time (s)", "train"),
            (axes[1], "time_test_mean", "time_test_std", "Inference Time (s)", "test"),
        ]

        ordered_models = sorted(
            by_model.keys(),
            key=lambda m: (0 if m == "SFF_OD" else (1 if "SFF" in m.upper() else 2), m),
        )

        for ax, mean_attr, std_attr, ylabel, phase in panel_specs:
            sff_min_y: float | None = None
            for idx, m_name in enumerate(ordered_models):
                m_rows = sorted(by_model[m_name], key=lambda r: r.sample_size)
                ok_rows = [
                    r
                    for r in m_rows
                    if r.n_runs_ok > 0 and getattr(r, mean_attr) is not None
                ]
                if not ok_rows:
                    continue
                xs = np.array([r.sample_size for r in ok_rows], dtype=float)
                ys = np.array([max(float(getattr(r, mean_attr)), 1e-5) for r in ok_rows], dtype=float)
                stds = np.array([float(getattr(r, std_attr) or 0.0) for r in ok_rows], dtype=float)
                if m_name == "SFF_OD":
                    sff_min_y = float(ys[0])

                style, is_sff = _model_style(m_name, idx)
                alpha_val = exp_map.get((m_name, phase))
                lbl = _display_label(m_name, alpha_val)
                ax.plot(xs, ys, label=lbl, **style)
                lower = np.maximum(ys - stds, 1e-5)
                upper = ys + stds
                ax.fill_between(
                    xs,
                    lower,
                    upper,
                    color=style["color"],
                    alpha=0.16 if is_sff else 0.08,
                )

                # Breakdown marker at first failure point if present
                fail_rows = [
                    r for r in m_rows if r.n_runs_ok == 0 and r.failure_status in ("OOM", "TIMEOUT")
                ]
                if fail_rows and ok_rows:
                    fail_r = fail_rows[0]
                    ax.scatter(
                        [ok_rows[-1].sample_size],
                        [ys[-1]],
                        marker="X",
                        s=85,
                        color="#dc2626",
                        edgecolors="black",
                        linewidths=0.6,
                        zorder=20,
                    )
                    short_tag = "OOM" if fail_r.failure_status == "OOM" else "TO"
                    ax.annotate(
                        f"{short_tag}@{fail_r.sample_size // 1000}k",
                        xy=(ok_rows[-1].sample_size, ys[-1]),
                        xytext=(4, 4),
                        textcoords="offset points",
                        fontsize=7,
                        color="#991b1b",
                        fontweight="bold",
                    )

            if sff_min_y is not None and not lightweight_only:
                _add_reference_slopes(ax, all_sizes, sff_min_y)

            ax.set_yscale("log")
            ax.set_xlabel("Sample Size $N$ (11_donors)", fontsize=10)
            ax.set_ylabel(ylabel + " (log scale)", fontsize=10)
            ax.set_title(
                f"{'Training' if phase == 'train' else 'Inference'} Scalability",
                fontsize=11,
                fontweight="bold",
            )
            _format_k_axis(ax, all_sizes)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.14),
            ncol=4,
            fontsize=8,
            frameon=True,
        )
        title_suffix = " (Scalable / Lightweight Models)" if lightweight_only else " (All Models)"
        fig.suptitle(
            f"RQ4B Temporal Scalability on 11_donors{title_suffix}",
            fontsize=13,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        stem = (
            "rq4b_temporal_scaling_lightweight"
            if lightweight_only
            else "rq4b_temporal_scaling_curves"
        )
        return _save_both(fig, out_dir, stem)

    def _render_memory_scaling(
        self,
        out_dir: Path,
        rows: Sequence[RQ4ScaleSummary],
    ) -> dict[str, str]:
        by_model: dict[str, list[RQ4ScaleSummary]] = defaultdict(list)
        for r in rows:
            by_model[r.model_name].append(r)

        all_sizes = sorted({r.sample_size for r in rows})
        has_vram = any(r.peak_vram_mb_mean is not None for r in rows)
        has_3phase = any(
            r.fit_peak_memory_delta_mb_mean is not None
            or r.predict_peak_memory_delta_mb_mean is not None
            for r in rows
        )
        n_panels = 2 + (1 if has_3phase else 0) + (1 if has_vram else 0)
        fig, axes = plt.subplots(n_panels, 1, figsize=(10.5, 3.8 * n_panels), sharex=True)
        ax_idx = 0
        ax_rss = axes[ax_idx]; ax_idx += 1
        ax_fit_delta = axes[ax_idx]; ax_idx += 1
        ax_pred_delta = axes[ax_idx] if has_3phase else None
        if has_3phase:
            ax_idx += 1
        ax_vram = axes[ax_idx] if has_vram else None

        ordered_models = sorted(
            by_model.keys(),
            key=lambda m: (0 if m == "SFF_OD" else (1 if "SFF" in m.upper() else 2), m),
        )

        for idx, m_name in enumerate(ordered_models):
            m_rows = sorted(by_model[m_name], key=lambda r: r.sample_size)
            ok_rows = [r for r in m_rows if r.n_runs_ok > 0 and r.peak_memory_mb_mean is not None]
            if not ok_rows:
                continue
            xs = np.array([r.sample_size for r in ok_rows], dtype=float)
            rss_m = np.array([float(r.peak_memory_mb_mean or 0.0) for r in ok_rows], dtype=float)
            rss_s = np.array([float(r.peak_memory_mb_std or 0.0) for r in ok_rows], dtype=float)

            fit_d = np.array(
                [
                    float(
                        r.fit_peak_memory_delta_mb_mean
                        if r.fit_peak_memory_delta_mb_mean is not None
                        else (r.peak_memory_delta_mb_mean or 0.0)
                    )
                    for r in ok_rows
                ],
                dtype=float,
            )
            pdelta_s = np.array(
                [float(r.peak_memory_delta_mb_std or 0.0) for r in ok_rows], dtype=float
            )

            style, is_sff = _model_style(m_name, idx)
            lbl = _display_label(m_name)
            ax_rss.plot(xs, rss_m, label=lbl, **style)
            ax_rss.fill_between(
                xs,
                np.maximum(rss_m - rss_s, 0.0),
                rss_m + rss_s,
                color=style["color"],
                alpha=0.14 if is_sff else 0.07,
            )

            ax_fit_delta.plot(xs, fit_d, label=lbl, **style)
            ax_fit_delta.fill_between(
                xs,
                np.maximum(fit_d - pdelta_s, 0.0),
                fit_d + pdelta_s,
                color=style["color"],
                alpha=0.14 if is_sff else 0.07,
            )

            if ax_pred_delta is not None:
                pred_rows = [r for r in ok_rows if r.predict_peak_memory_delta_mb_mean is not None]
                if pred_rows:
                    p_xs = np.array([r.sample_size for r in pred_rows], dtype=float)
                    p_ys = np.array(
                        [float(r.predict_peak_memory_delta_mb_mean or 0.0) for r in pred_rows],
                        dtype=float,
                    )
                    ax_pred_delta.plot(p_xs, p_ys, label=lbl, **style)

            if ax_vram is not None:
                vram_rows = [r for r in ok_rows if r.peak_vram_mb_mean is not None]
                if vram_rows:
                    v_xs = np.array([r.sample_size for r in vram_rows], dtype=float)
                    v_ys = np.array([float(r.peak_vram_mb_mean or 0.0) for r in vram_rows], dtype=float)
                    ax_vram.plot(v_xs, v_ys, label=lbl, **style)

        ax_rss.set_ylabel("Peak RSS Memory (MB)", fontsize=10)
        ax_rss.set_title("Peak Process Resident Memory (RSS)", fontsize=11, fontweight="bold")
        _format_k_axis(ax_rss, all_sizes)

        ax_fit_delta.set_ylabel("Fit Peak Delta (MB)", fontsize=10)
        ax_fit_delta.set_title(
            "Fit-Phase Net Memory Spike Above Baseline"
            if has_3phase
            else "Transient Fit Memory Spike Above Baseline",
            fontsize=11,
            fontweight="bold",
        )
        _format_k_axis(ax_fit_delta, all_sizes)

        if ax_pred_delta is not None:
            ax_pred_delta.set_ylabel("Predict Peak Delta (MB)", fontsize=10)
            ax_pred_delta.set_title("Predict-Phase Net Memory Spike Above Baseline", fontsize=11, fontweight="bold")
            _format_k_axis(ax_pred_delta, all_sizes)

        if ax_vram is not None:
            ax_vram.set_ylabel("Peak GPU VRAM (MB)", fontsize=10)
            ax_vram.set_title("Peak CUDA Allocated VRAM (Deep Models)", fontsize=11, fontweight="bold")
            _format_k_axis(ax_vram, all_sizes)

        axes[-1].set_xlabel("Sample Size $N$ (11_donors)", fontsize=10)

        handles, labels = ax_rss.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.09),
            ncol=4,
            fontsize=8,
            frameon=True,
        )
        fig.suptitle(
            "RQ4B Memory Footprint Scalability on 11_donors",
            fontsize=13,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        return _save_both(fig, out_dir, "rq4b_memory_scaling_curves")

    def _render_scale_resilience(
        self,
        out_dir: Path,
        rows: Sequence[RQ4ScaleSummary],
    ) -> dict[str, str]:
        by_model: dict[str, list[RQ4ScaleSummary]] = defaultdict(list)
        for r in rows:
            by_model[r.model_name].append(r)
        all_sizes = sorted({r.sample_size for r in rows})

        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), sharex=True, sharey=False)
        ordered_models = sorted(
            by_model.keys(),
            key=lambda m: (0 if m == "SFF_OD" else (1 if "SFF" in m.upper() else 2), m),
        )

        for ax, m_attr, s_attr, title_metric in (
            (axes[0], "aucroc_mean", "aucroc_std", "AUCROC"),
            (axes[1], "aucpr_mean", "aucpr_std", "AUCPR"),
        ):
            for idx, m_name in enumerate(ordered_models):
                m_rows = sorted(by_model[m_name], key=lambda r: r.sample_size)
                ok_rows = [
                    r for r in m_rows if r.n_runs_ok > 0 and getattr(r, m_attr) is not None
                ]
                if not ok_rows:
                    continue
                xs = np.array([r.sample_size for r in ok_rows], dtype=float)
                ys = np.array([float(getattr(r, m_attr)) for r in ok_rows], dtype=float)
                stds = np.array([float(getattr(r, s_attr) or 0.0) for r in ok_rows], dtype=float)
                style, is_sff = _model_style(m_name, idx)
                ax.plot(xs, ys, label=_display_label(m_name), **style)
                ax.fill_between(
                    xs,
                    np.clip(ys - stds, 0.0, 1.0),
                    np.clip(ys + stds, 0.0, 1.0),
                    color=style["color"],
                    alpha=0.15 if is_sff else 0.07,
                )
            ax.set_ylim(0.0, 1.03)
            ax.set_xlabel("Sample Size $N$ (11_donors)", fontsize=10)
            ax.set_ylabel(title_metric, fontsize=10)
            ax.set_title(f"{title_metric} Resilience Across Scale", fontsize=11, fontweight="bold")
            _format_k_axis(ax, all_sizes)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.14),
            ncol=4,
            fontsize=8,
            frameon=True,
        )
        fig.suptitle(
            "RQ4B Detection Accuracy Stability Across 10k to 500k Samples",
            fontsize=13,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        return _save_both(fig, out_dir, "rq4b_scale_resilience_curves")

    def _render_pareto_scatter(
        self,
        out_dir: Path,
        efficiency_summaries: Sequence[RQ4ModelEfficiencySummary],
    ) -> dict[str, str]:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
        panels = (
            (axes[0], "aucroc_mean", "is_pareto_aucroc", "Mean AUCROC"),
            (axes[1], "aucpr_mean", "is_pareto_aucpr", "Mean AUCPR"),
        )

        for ax, metric_attr, pareto_attr, ylabel in panels:
            pareto_pts: list[tuple[float, float]] = []
            for row in efficiency_summaries:
                metric_val = getattr(row, metric_attr)
                if metric_val is None:
                    continue
                x_val = max(float(row.time_total_mean), 1e-4)
                y_val = float(metric_val)
                is_sff = row.model_name.upper().startswith("SFF")
                fam_key = "proposed" if is_sff else row.model_family.lower()
                color = _FAMILY_COLORS.get(fam_key, "#475569")
                marker = _FAMILY_MARKERS.get(fam_key, "o")
                size = 180 if is_sff else 75
                edge = "black" if getattr(row, pareto_attr) else "white"
                lw = 1.4 if getattr(row, pareto_attr) else 0.7

                ax.scatter(
                    [x_val],
                    [y_val],
                    c=color,
                    marker=marker,
                    s=size,
                    edgecolors=edge,
                    linewidths=lw,
                    zorder=15 if is_sff else 6,
                )
                ax.annotate(
                    row.model_name,
                    xy=(x_val, y_val),
                    xytext=(5, 4),
                    textcoords="offset points",
                    fontsize=7.5,
                    fontweight="bold" if is_sff else "normal",
                    color=color,
                )
                if getattr(row, pareto_attr):
                    pareto_pts.append((x_val, y_val))

            if len(pareto_pts) >= 2:
                pareto_pts.sort(key=lambda p: p[0])
                ax.plot(
                    [p[0] for p in pareto_pts],
                    [p[1] for p in pareto_pts],
                    linestyle="--",
                    color="#0f172a",
                    linewidth=1.3,
                    alpha=0.7,
                    label="Pareto Frontier",
                )

            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(mticker.NullFormatter())
            ax.set_xlabel("Mean Total Runtime (Train + Test, s, log scale)", fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            ax.set_title(f"{ylabel} vs. Total Latency", fontsize=11, fontweight="bold")
            ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.45)

        legend_handles = [
            plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#15803d", markersize=11, label="Proposed (SFF_OD)"),
            plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#2563eb", markersize=7, label="Spectral"),
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#0891b2", markersize=7, label="Classical"),
            plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#dc2626", markersize=8, label="Deep Learning"),
            plt.Line2D([0], [0], linestyle="--", color="#0f172a", label="Pareto Frontier (black outline)"),
        ]
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.09),
            ncol=5,
            fontsize=8.5,
            frameon=True,
        )
        n_ds = efficiency_summaries[0].n_datasets if efficiency_summaries else 0
        fig.suptitle(
            f"RQ4A Accuracy vs. Computational Efficiency Pareto Frontier ({n_ds} Datasets, N<=10k)",
            fontsize=13,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        return _save_both(fig, out_dir, "rq4a_accuracy_efficiency_pareto")

    def _render_throughput_speedup_bars(
        self,
        out_dir: Path,
        efficiency_summaries: Sequence[RQ4ModelEfficiencySummary],
    ) -> dict[str, str]:
        ordered = sorted(
            efficiency_summaries,
            key=lambda s: s.train_throughput_sps_mean,
            reverse=False,
        )
        models = [s.model_name for s in ordered]
        y_pos = np.arange(len(models))
        tr_sps = [max(s.train_throughput_sps_mean, 1.0) for s in ordered]
        te_sps = [max(s.test_throughput_sps_mean, 1.0) for s in ordered]
        colors = [
            "#15803d"
            if s.model_name.upper().startswith("SFF")
            else _FAMILY_COLORS.get(s.model_family.lower(), "#475569")
            for s in ordered
        ]

        fig, axes = plt.subplots(1, 2, figsize=(13.5, max(4.8, 0.36 * len(models) + 1.5)), sharey=True)

        # Left: Throughput (samples/sec)
        bar_h = 0.36
        axes[0].barh(y_pos + bar_h / 2, tr_sps, height=bar_h, color=colors, alpha=0.9)
        axes[0].barh(y_pos - bar_h / 2, te_sps, height=bar_h, color=colors, alpha=0.45, hatch="//")
        axes[0].set_xscale("log")
        axes[0].xaxis.set_minor_formatter(mticker.NullFormatter())
        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(models, fontsize=8.5)
        axes[0].set_xlabel("Throughput (samples / sec, log scale)", fontsize=10)
        axes[0].set_title("Training & Inference Throughput", fontsize=11, fontweight="bold")
        axes[0].grid(True, axis="x", linestyle="--", linewidth=0.5, alpha=0.45)
        from matplotlib.patches import Patch
        axes[0].legend(
            handles=[
                Patch(facecolor="#475569", alpha=0.9, label="Train (samples/s)"),
                Patch(facecolor="#475569", alpha=0.45, hatch="//", label="Inference (samples/s)"),
            ],
            loc="lower right",
            fontsize=8,
        )

        # Right: Speedup relative to SFF_OD (Model Train Time / SFF_OD Train Time)
        speedups = [
            max(float(s.train_speedup_vs_ref), 1e-3)
            if s.train_speedup_vs_ref is not None
            else 1.0
            for s in ordered
        ]
        axes[1].barh(y_pos, speedups, height=0.55, color=colors, alpha=0.88)
        axes[1].axvline(1.0, color="#15803d", linestyle="--", linewidth=1.5, label="SFF_OD baseline (1.0x)")
        axes[1].set_xscale("log")
        axes[1].xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2gx"))
        axes[1].xaxis.set_minor_formatter(mticker.NullFormatter())
        max_sp = max(speedups) if speedups else 1.0
        min_sp = min(speedups) if speedups else 1.0
        axes[1].set_xlim(min_sp * 0.65, max(max_sp * 2.2, 1.8))
        axes[1].set_xlabel("Train Time Ratio (Model / SFF_OD, log scale; >1 means SFF_OD is faster)", fontsize=9.5)
        axes[1].set_title("Relative Training Cost vs. SFF_OD", fontsize=11, fontweight="bold")
        axes[1].grid(True, axis="x", linestyle="--", linewidth=0.5, alpha=0.45)
        for y, val in zip(y_pos, speedups):
            axes[1].text(val * 1.08, y, f"{val:.2f}x", va="center", fontsize=7.5)
        axes[1].legend(loc="lower right", fontsize=8)

        n_ds = efficiency_summaries[0].n_datasets if efficiency_summaries else 0
        fig.suptitle(
            f"RQ4A Throughput & Speedup Comparison ({n_ds} Datasets, N<=10k)",
            fontsize=13,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        return _save_both(fig, out_dir, "rq4a_throughput_speedup_bars")

    def _render_time_distribution_47datasets(
        self,
        out_dir: Path,
        rows: Sequence[RQ4ScaleSummary],
    ) -> dict[str, str]:
        by_model: dict[str, list[RQ4ScaleSummary]] = defaultdict(list)
        for r in rows:
            if r.n_runs_ok > 0 and r.time_train_mean is not None and r.time_test_mean is not None:
                by_model[r.model_name].append(r)
        if not by_model:
            return {}

        ordered_models = sorted(
            by_model.keys(),
            key=lambda m: float(np.median([float(r.time_train_mean or 0.0) for r in by_model[m]])),
            reverse=True,
        )
        n_ds = max((len(v) for v in by_model.values()), default=0)
        fig, axes = plt.subplots(
            1,
            2,
            figsize=(14.0, max(5.0, 0.40 * len(ordered_models) + 1.8)),
            sharey=True,
        )
        rng = np.random.default_rng(42)

        for ax, attr, title_str in (
            (axes[0], "time_train_mean", "Training Time Distribution across Datasets"),
            (axes[1], "time_test_mean", "Inference Time Distribution across Datasets"),
        ):
            box_data = [
                [max(float(getattr(r, attr)), 1e-5) for r in by_model[m]]
                for m in ordered_models
            ]
            bp = _boxplot_horizontal(ax, box_data, np.arange(len(ordered_models)))
            for idx, (patch, m_name) in enumerate(zip(bp["boxes"], ordered_models)):
                is_sff = m_name.upper().startswith("SFF")
                fam_key = "proposed" if is_sff else by_model[m_name][0].model_family.lower()
                col = _FAMILY_COLORS.get(fam_key, "#475569")
                patch.set_facecolor(col)
                patch.set_alpha(0.45 if is_sff else 0.25)
                patch.set_edgecolor(col)
                patch.set_linewidth(1.6 if is_sff else 1.0)

                vals = np.array(box_data[idx], dtype=float)
                jitter = rng.uniform(-0.18, 0.18, size=len(vals))
                ax.scatter(
                    vals,
                    np.full(len(vals), idx, dtype=float) + jitter,
                    color=col,
                    alpha=0.55 if is_sff else 0.38,
                    s=16 if is_sff else 11,
                    zorder=5,
                )

            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(mticker.NullFormatter())
            ax.set_xlabel("Seconds per Fold (log scale)", fontsize=10)
            ax.set_title(title_str, fontsize=11, fontweight="bold")
            ax.grid(True, axis="x", which="both", linestyle="--", linewidth=0.5, alpha=0.45)

        axes[0].set_yticks(np.arange(len(ordered_models)))
        axes[0].set_yticklabels(ordered_models, fontsize=9)
        for tick_label in axes[0].get_yticklabels():
            if tick_label.get_text().upper().startswith("SFF"):
                tick_label.set_fontweight("bold")
                tick_label.set_color("#15803d")

        fig.suptitle(
            f"RQ4A Per-Model Runtime Distribution across {n_ds} Datasets (N<=10k)",
            fontsize=13,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        return _save_both(fig, out_dir, "rq4a_time_distribution_47datasets")

    def _render_memory_distribution_47datasets(
        self,
        out_dir: Path,
        rows: Sequence[RQ4ScaleSummary],
    ) -> dict[str, str]:
        by_model: dict[str, list[RQ4ScaleSummary]] = defaultdict(list)
        for r in rows:
            if r.n_runs_ok > 0 and r.peak_memory_mb_mean is not None:
                by_model[r.model_name].append(r)
        if not by_model:
            return {}

        ordered_models = sorted(
            by_model.keys(),
            key=lambda m: float(np.median([float(r.peak_memory_mb_mean or 0.0) for r in by_model[m]])),
            reverse=True,
        )
        n_ds = max((len(v) for v in by_model.values()), default=0)
        has_3phase = any(
            r.load_memory_delta_mb_mean is not None
            or r.fit_peak_memory_delta_mb_mean is not None
            or r.predict_peak_memory_delta_mb_mean is not None
            for r in rows
        )

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(14.0, max(5.0, 0.42 * len(ordered_models) + 1.8)),
            sharey=True,
        )
        rng = np.random.default_rng(7)
        y_pos = np.arange(len(ordered_models))

        # Left: Peak RSS distribution across datasets
        rss_data = [
            [float(r.peak_memory_mb_mean or 0.0) for r in by_model[m]]
            for m in ordered_models
        ]
        bp = _boxplot_horizontal(axes[0], rss_data, y_pos)
        for idx, (patch, m_name) in enumerate(zip(bp["boxes"], ordered_models)):
            is_sff = m_name.upper().startswith("SFF")
            fam_key = "proposed" if is_sff else by_model[m_name][0].model_family.lower()
            col = _FAMILY_COLORS.get(fam_key, "#475569")
            patch.set_facecolor(col)
            patch.set_alpha(0.45 if is_sff else 0.25)
            patch.set_edgecolor(col)
            vals = np.array(rss_data[idx], dtype=float)
            axes[0].scatter(
                vals,
                np.full(len(vals), idx, dtype=float) + rng.uniform(-0.18, 0.18, size=len(vals)),
                color=col,
                alpha=0.45,
                s=13,
                zorder=5,
            )
        axes[0].set_xlabel("Peak Resident Set Size (MB)", fontsize=10)
        axes[0].set_title("Peak Process RSS across Datasets", fontsize=11, fontweight="bold")
        axes[0].grid(True, axis="x", linestyle="--", linewidth=0.5, alpha=0.45)

        # Right: Median 3-phase net memory footprint breakdown (Loading / Fit / Predict)
        if has_3phase:
            load_meds = [
                float(np.median([float(r.load_memory_delta_mb_mean or 0.0) for r in by_model[m]]))
                for m in ordered_models
            ]
            fit_meds = [
                float(np.median([float(r.fit_peak_memory_delta_mb_mean or 0.0) for r in by_model[m]]))
                for m in ordered_models
            ]
            pred_meds = [
                float(np.median([float(r.predict_peak_memory_delta_mb_mean or 0.0) for r in by_model[m]]))
                for m in ordered_models
            ]
            bar_h = 0.25
            axes[1].barh(y_pos + bar_h, load_meds, height=bar_h, color="#64748b", label="Loading Peak Δ (MB)")
            axes[1].barh(y_pos, fit_meds, height=bar_h, color="#2563eb", label="Fit Peak Δ (MB)")
            axes[1].barh(y_pos - bar_h, pred_meds, height=bar_h, color="#16a34a", label="Predict Peak Δ (MB)")
            max_bar = max([*load_meds, *fit_meds, *pred_meds, 0.1])
            axes[1].set_xlim(0.0, max_bar * 1.15)
            axes[1].legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.14),
                ncol=3,
                fontsize=8.5,
                frameon=True,
            )
            axes[1].set_title("Median 3-Phase Net Memory Spike (Load / Fit / Predict)", fontsize=11, fontweight="bold")
        else:
            delta_meds = [
                float(np.median([float(r.peak_memory_delta_mb_mean or 0.0) for r in by_model[m]]))
                for m in ordered_models
            ]
            axes[1].barh(y_pos, delta_meds, height=0.52, color="#2563eb", alpha=0.8)
            axes[1].set_title("Median Net Memory Delta Above Baseline", fontsize=11, fontweight="bold")

        axes[1].set_xlabel("Net Memory Above Clean Baseline (MB)", fontsize=10)
        axes[1].grid(True, axis="x", linestyle="--", linewidth=0.5, alpha=0.45)

        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(ordered_models, fontsize=9)
        for tick_label in axes[0].get_yticklabels():
            if tick_label.get_text().upper().startswith("SFF"):
                tick_label.set_fontweight("bold")
                tick_label.set_color("#15803d")

        fig.suptitle(
            f"RQ4A Per-Model Memory Footprint across {n_ds} Datasets (N<=10k)",
            fontsize=13,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        return _save_both(fig, out_dir, "rq4a_memory_distribution_47datasets")

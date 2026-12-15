"""Headless Matplotlib renderer exporting RQ4 scaling, memory, Pareto, and 1.0x comparison figures."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
import inspect
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Patch
import numpy as np

from src.domain.entities.experiment_results import (
    RQ4ModelEfficiencySummary,
    RQ4ScaleSummary,
    RQ4ScalingExponent,
)

_SFF_GREEN = "#15803d"
_SFF_ROW_TINT = "#dcfce7"
_BASELINE_GRAY = "#64748b"
_BASELINE_BOX_FILL = "#94a3b8"
_BASELINE_EDGE = "#475569"
_DARK_SLATE = "#0f172a"

_SFF_STYLES: dict[str, dict[str, Any]] = {
    "SFF_OD": {"color": _SFF_GREEN, "marker": "o", "linestyle": "-", "linewidth": 2.6, "markersize": 6.0, "zorder": 15},
    "SFF": {"color": _SFF_GREEN, "marker": "o", "linestyle": "-", "linewidth": 2.6, "markersize": 6.0, "zorder": 15},
    "SFF_OD_V1_2": {"color": "#16a34a", "marker": "^", "linestyle": "--", "linewidth": 2.1, "markersize": 5.2, "zorder": 13},
    "SFF_OD_V2": {"color": "#059669", "marker": "D", "linestyle": "-.", "linewidth": 2.1, "markersize": 5.2, "zorder": 13},
    "SFF_OD_V2_2": {"color": "#166534", "marker": "v", "linestyle": ":", "linewidth": 2.2, "markersize": 5.2, "zorder": 13},
}

_BASELINE_LINE_PALETTE: list[str] = [
    "#334155",
    "#475569",
    "#64748b",
    "#71717a",
    "#94a3b8",
    "#52525b",
]
_BASELINE_LINESTYLES: list[str] = ["-", "--", "-.", ":"]
_BASELINE_MARKERS: list[str] = ["s", "^", "v", "D", "P", "X", "<", ">"]

# Research-paper palette: proposed SFF_OD in green, baseline families in neutral gray shades.
_FAMILY_COLORS: dict[str, str] = {
    "proposed": _SFF_GREEN,
    "spectral": "#334155",
    "classical": "#64748b",
    "deep": "#94a3b8",
}

_FAMILY_MARKERS: dict[str, str] = {
    "proposed": "*",
    "spectral": "D",
    "classical": "o",
    "deep": "^",
}


def _is_sff_model(model_name: str) -> bool:
    return model_name.upper().startswith("SFF")


def _model_style(model_name: str, idx: int) -> tuple[dict[str, Any], bool]:
    norm = model_name.upper().replace("-", "_")
    if norm in _SFF_STYLES:
        return dict(_SFF_STYLES[norm]), True
    if "SFF" in norm:
        return {
            "color": "#16a34a",
            "marker": "o",
            "linestyle": "-",
            "linewidth": 2.2,
            "markersize": 5.2,
            "zorder": 12,
        }, True
    return {
        "color": _BASELINE_LINE_PALETTE[idx % len(_BASELINE_LINE_PALETTE)],
        "marker": _BASELINE_MARKERS[idx % len(_BASELINE_MARKERS)],
        "linestyle": _BASELINE_LINESTYLES[(idx // len(_BASELINE_LINE_PALETTE)) % len(_BASELINE_LINESTYLES)],
        "linewidth": 1.4,
        "markersize": 4.0,
        "alpha": 0.85,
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


def _format_ratio_tick(val: float, _pos: Any = None) -> str:
    if val <= 0:
        return ""
    if val >= 10:
        return f"{val:.0f}x" if abs(val - round(val)) < 1e-6 else f"{val:.2g}x"
    if val >= 1:
        return f"{int(round(val))}x" if abs(val - round(val)) < 1e-6 else f"{val:.1f}x"
    return f"{val:.2g}x"


def _style_sff_yticks(ax: plt.Axes, ref_name: str = "SFF_OD") -> None:
    ref_upper = ref_name.upper()
    for tick_label in ax.get_yticklabels():
        txt = tick_label.get_text().upper()
        if txt == ref_upper or txt.startswith("SFF"):
            tick_label.set_fontweight("bold")
            tick_label.set_color(_SFF_GREEN)


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    # pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    # fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return {f"{stem}_png": str(png_path)}


def _add_reference_slopes(ax: plt.Axes, sizes: Sequence[int], baseline_y: float) -> None:
    if len(sizes) < 2 or baseline_y <= 0.0:
        return
    xs = np.array(sizes, dtype=float)
    n0 = xs[0]
    ref_nlogn = baseline_y * (xs * np.log2(np.maximum(xs, 2.0))) / (n0 * np.log2(max(n0, 2.0)))
    ref_n2 = (baseline_y * 1.5) * (xs / n0) ** 2
    ax.plot(xs, ref_nlogn, linestyle=":", color="#64748b", linewidth=1.2, label=r"Ref $O(N \log N)$")
    ax.plot(xs, ref_n2, linestyle="-.", color="#94a3b8", linewidth=1.2, label=r"Ref $O(N^2)$")


def _boxplot_horizontal(ax: plt.Axes, data: list[list[float]], positions: np.ndarray) -> dict[str, Any]:
    """Call ax.boxplot horizontally without triggering Matplotlib 3.11+ deprecation warnings."""
    kwargs: dict[str, Any] = {
        "positions": positions,
        "widths": 0.52,
        "patch_artist": True,
        "showfliers": False,
        "medianprops": {"color": _DARK_SLATE, "linewidth": 1.8},
        "whiskerprops": {"linewidth": 1.0, "color": _BASELINE_EDGE},
        "capprops": {"linewidth": 1.0, "color": _BASELINE_EDGE},
    }
    if "orientation" in inspect.signature(ax.boxplot).parameters:
        kwargs["orientation"] = "horizontal"
    else:
        kwargs["vert"] = False
    return ax.boxplot(data, **kwargs)


def _style_clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _place_pareto_labels(
    ax: plt.Axes,
    items: Sequence[tuple[float, float, str, bool, bool, str]],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> None:
    """Greedily place scatter point annotations to minimize overlaps in log-x / linear-y space."""
    log_x0, log_x1 = math.log10(max(xlim[0], 1e-9)), math.log10(max(xlim[1], 1e-8))
    span_lx = max(log_x1 - log_x0, 1e-6)
    span_y = max(ylim[1] - ylim[0], 1e-6)

    # Approximate normalized box size per character in [0, 1] plot space
    char_w = 0.011
    label_h = 0.036

    pt_coords = [((math.log10(max(x, 1e-9)) - log_x0) / span_lx, (y - ylim[0]) / span_y) for x, y, *_ in items]
    placed_boxes: list[tuple[float, float, float, float]] = []

    candidates: list[tuple[int, int, str, str]] = [
        (6, 5, "left", "bottom"),
        (6, -10, "left", "top"),
        (-6, 5, "right", "bottom"),
        (-6, -10, "right", "top"),
        (10, 14, "left", "bottom"),
        (-10, 14, "right", "bottom"),
        (10, -16, "left", "top"),
        (-10, -16, "right", "top"),
        (0, 16, "center", "bottom"),
        (0, -18, "center", "top"),
        (18, 0, "left", "center"),
        (-18, 0, "right", "center"),
        (16, 22, "left", "bottom"),
        (-16, -24, "right", "top"),
        (24, -10, "left", "top"),
        (-24, 10, "right", "bottom"),
    ]

    # Place SFF and Pareto items first so key points claim the cleanest positions
    order = sorted(
        range(len(items)),
        key=lambda i: (0 if items[i][3] else (1 if items[i][4] else 2), i),
    )

    # Convert 1 point ~= ~0.0028 normalized axis units (on ~6.5 x 5 in panel)
    pt_to_nx = 0.0026
    pt_to_ny = 0.0030

    for idx in order:
        x, y, name, is_sff, _is_pareto, txt_color = items[idx]
        nx, ny = pt_coords[idx]
        box_w = max(0.055, len(name) * char_w)

        best_score = -1e9
        best_cand = candidates[0]
        best_box = (nx, ny, nx + box_w, ny + label_h)

        for dx, dy, ha, va in candidates:
            cx = nx + dx * pt_to_nx
            cy = ny + dy * pt_to_ny
            bx0 = cx if ha == "left" else (cx - box_w if ha == "right" else cx - box_w / 2.0)
            bx1 = bx0 + box_w
            by0 = cy if va == "bottom" else (cy - label_h if va == "top" else cy - label_h / 2.0)
            by1 = by0 + label_h

            # Penalty for stepping outside plot frame
            out_pen = 0.0
            if bx0 < 0.01 or bx1 > 0.99 or by0 < 0.01 or by1 > 0.99:
                out_pen = 5.0

            # Penalty for overlapping any plotted marker
            pt_pen = 0.0
            for px, py in pt_coords:
                if (bx0 - 0.012) <= px <= (bx1 + 0.012) and (by0 - 0.012) <= py <= (by1 + 0.012):
                    pt_pen += 1.5

            # Penalty for overlapping previously placed label boxes
            box_pen = 0.0
            for ox0, oy0, ox1, oy1 in placed_boxes:
                ix = max(0.0, min(bx1, ox1) - max(bx0, ox0))
                iy = max(0.0, min(by1, oy1) - max(by0, oy0))
                if ix > 0 and iy > 0:
                    box_pen += 12.0 * (ix * iy) / (box_w * label_h) + 1.0

            dist_pen = 0.004 * math.hypot(dx, dy)
            score = -(out_pen + pt_pen + box_pen + dist_pen)
            if score > best_score:
                best_score = score
                best_cand = (dx, dy, ha, va)
                best_box = (bx0, by0, bx1, by1)

        placed_boxes.append(best_box)
        dx, dy, ha, va = best_cand
        arrow_kw = (
            {"arrowstyle": "-", "color": "#94a3b8", "lw": 0.65, "shrinkA": 0, "shrinkB": 3}
            if math.hypot(dx, dy) >= 14.0
            else None
        )
        ax.annotate(
            name,
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=7.5,
            fontweight="bold" if is_sff else "normal",
            color=txt_color,
            arrowprops=arrow_kw,
            zorder=20 if is_sff else 12,
        )


class MatplotlibRQ4FigureExporter:
    """Renders RQ4 scalability, memory, resilience, Pareto, and 1.0x relative comparison figures."""

    @staticmethod
    def _resolve_ref_summary(
        summaries: Sequence[RQ4ModelEfficiencySummary],
        ref_model: str = "SFF_OD",
    ) -> RQ4ModelEfficiencySummary:
        if not summaries:
            raise ValueError("Cannot resolve reference model from empty efficiency summaries.")
        target = ref_model.upper()
        for s in summaries:
            if s.model_name.upper() == target:
                return s
        for s in summaries:
            if s.model_name.upper() == "SFF":
                return s
        for s in summaries:
            if s.model_name.upper().startswith("SFF"):
                return s
        return min(summaries, key=lambda s: float(s.time_train_mean))

    @staticmethod
    def _bar_colors(ordered: Sequence[RQ4ModelEfficiencySummary]) -> list[str]:
        return [
            _SFF_GREEN if _is_sff_model(s.model_name) else _BASELINE_GRAY
            for s in ordered
        ]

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
            distinct_sizes = {r.sample_size for r in donors_rows}
            if rq4_mode == "donors_ladder" or len(distinct_sizes) >= 2:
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
            artifacts.update(
                self._render_memory_ratio_bars(
                    out_dir, efficiency_summaries, ratio_metric="peak_memory_mb_mean"
                )
            )
            artifacts.update(
                self._render_memory_ratio_bars(
                    out_dir, efficiency_summaries, ratio_metric="peak_memory_delta_mb_mean"
                )
            )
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

    def _render_relative_comparison_bars(
        self,
        *,
        out_dir: Path,
        stem: str,
        ordered: Sequence[RQ4ModelEfficiencySummary],
        ref_name: str,
        left_primary: Sequence[float],
        left_secondary: Sequence[float],
        left_primary_label: str,
        left_secondary_label: str,
        left_xlabel: str,
        left_title: str,
        ratios: Sequence[float],
        right_xlabel: str,
        right_title: str,
        suptitle: str,
    ) -> dict[str, str]:
        """Shared two-panel horizontal bar renderer anchored at ref_name = 1.0x."""
        models = [s.model_name for s in ordered]
        y_pos = np.arange(len(models))
        colors = self._bar_colors(ordered)
        is_sff_flags = [_is_sff_model(m) for m in models]

        fig_h = max(5.2, 0.39 * len(models) + 1.9)
        fig, axes = plt.subplots(1, 2, figsize=(13.8, fig_h), sharey=True)

        # Highlight the reference SFF_OD row softly across both panels
        for idx, m_name in enumerate(models):
            if m_name.upper() == ref_name.upper():
                for ax in axes:
                    ax.axhspan(idx - 0.44, idx + 0.44, color=_SFF_ROW_TINT, alpha=0.55, zorder=0)

        # Left panel: paired absolute metrics (log scale)
        bar_h = 0.36
        for idx, (y, pri, sec, col, is_sff) in enumerate(
            zip(y_pos, left_primary, left_secondary, colors, is_sff_flags)
        ):
            axes[0].barh(
                y + bar_h / 2,
                pri,
                height=bar_h,
                color=col,
                alpha=0.90 if is_sff else 0.80,
                zorder=3,
            )
            axes[0].barh(
                y - bar_h / 2,
                sec,
                height=bar_h,
                color=col,
                alpha=0.40 if is_sff else 0.36,
                hatch="//",
                edgecolor="#14532d" if is_sff else _BASELINE_EDGE,
                linewidth=0.45,
                zorder=3,
            )

        axes[0].set_xscale("log")
        axes[0].xaxis.set_minor_formatter(mticker.NullFormatter())
        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(models, fontsize=8.8)
        _style_sff_yticks(axes[0], ref_name)
        axes[0].set_xlabel(left_xlabel, fontsize=10, labelpad=6)
        axes[0].set_title(left_title, fontsize=11, fontweight="bold", pad=10)
        axes[0].grid(True, axis="x", linestyle="--", linewidth=0.5, alpha=0.45, zorder=1)
        _style_clean_axes(axes[0])

        legend_y = -0.10 - 0.24 / max(len(models), 4)
        axes[0].legend(
            handles=[
                Patch(facecolor=_BASELINE_GRAY, alpha=0.82, label=left_primary_label),
                Patch(
                    facecolor=_BASELINE_GRAY,
                    alpha=0.38,
                    hatch="//",
                    edgecolor=_BASELINE_EDGE,
                    label=left_secondary_label,
                ),
                Patch(facecolor=_SFF_GREEN, alpha=0.90, label=f"Proposed ({ref_name} / SFF*)"),
            ],
            loc="upper center",
            bbox_to_anchor=(0.5, legend_y),
            ncol=3,
            fontsize=8.0,
            frameon=True,
        )

        # Right panel: 1.0x relative ratio vs. reference model (log scale)
        safe_ratios = [max(float(r), 1e-3) for r in ratios]
        for y, val, col, is_sff in zip(y_pos, safe_ratios, colors, is_sff_flags):
            axes[1].barh(
                y,
                val,
                height=0.56,
                color=col,
                alpha=0.90 if is_sff else 0.80,
                zorder=3,
            )
            axes[1].text(
                val * 1.10,
                y,
                f"{val:.2f}x",
                va="center",
                fontsize=7.8,
                fontweight="bold" if is_sff else "normal",
                color=_SFF_GREEN if is_sff else "#334155",
                bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 0.6},
                zorder=6,
            )

        axes[1].axvline(
            1.0,
            color=_SFF_GREEN,
            linestyle="--",
            linewidth=1.6,
            zorder=5,
            label=f"{ref_name} (1.0x)",
        )
        axes[1].set_xscale("log")
        axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(_format_ratio_tick))
        axes[1].xaxis.set_minor_formatter(mticker.NullFormatter())
        max_r = max(safe_ratios) if safe_ratios else 1.0
        min_r = min(safe_ratios) if safe_ratios else 1.0
        axes[1].set_xlim(min_r * 0.60, max(max_r * 2.6, 2.2))
        axes[1].set_xlabel(right_xlabel, fontsize=10, labelpad=6)
        axes[1].set_title(right_title, fontsize=11, fontweight="bold", pad=10)
        axes[1].grid(True, axis="x", linestyle="--", linewidth=0.5, alpha=0.45, zorder=1)
        _style_clean_axes(axes[1])
        axes[1].legend(
            loc="upper center",
            bbox_to_anchor=(0.5, legend_y),
            ncol=1,
            fontsize=8.0,
            frameon=True,
        )

        fig.suptitle(suptitle, fontsize=13, fontweight="bold", y=1.01)
        fig.tight_layout()
        return _save_both(fig, out_dir, stem)

    def _render_throughput_speedup_bars(
        self,
        out_dir: Path,
        efficiency_summaries: Sequence[RQ4ModelEfficiencySummary],
        *,
        ref_model: str = "SFF_OD",
    ) -> dict[str, str]:
        """Time and throughput comparison anchored at SFF_OD = 1.0x."""
        if not efficiency_summaries:
            return {}

        ref = self._resolve_ref_summary(efficiency_summaries, ref_model)
        ref_time = max(float(ref.time_train_mean), 1e-9)

        ordered = sorted(
            efficiency_summaries,
            key=lambda s: s.train_throughput_sps_mean,
            reverse=False,
        )
        tr_sps = [max(float(s.train_throughput_sps_mean), 1.0) for s in ordered]
        te_sps = [max(float(s.test_throughput_sps_mean), 1.0) for s in ordered]
        ratios = [
            float(s.train_speedup_vs_ref)
            if s.train_speedup_vs_ref is not None
            else float(s.time_train_mean) / ref_time
            for s in ordered
        ]

        n_ds = efficiency_summaries[0].n_datasets
        return self._render_relative_comparison_bars(
            out_dir=out_dir,
            stem="rq4a_time_comparison_vs_sff",
            ordered=ordered,
            ref_name=ref.model_name,
            left_primary=tr_sps,
            left_secondary=te_sps,
            left_primary_label="Train (samples/s)",
            left_secondary_label="Inference (samples/s)",
            left_xlabel="Throughput (samples / sec, log scale)",
            left_title="Throughput (Train & Inference)",
            ratios=ratios,
            right_xlabel=f"Train Time Ratio vs. {ref.model_name} (log scale; >1 means {ref.model_name} is faster)",
            right_title=f"Relative Train Time ({ref.model_name} = 1.0x)",
            suptitle=f"Time Comparison vs. {ref.model_name} ({n_ds} Datasets)",
        )

    def _render_memory_ratio_bars(
        self,
        out_dir: Path,
        efficiency_summaries: Sequence[RQ4ModelEfficiencySummary],
        *,
        ref_model: str = "SFF_OD",
        ratio_metric: str = "peak_memory_mb_mean",
    ) -> dict[str, str]:
        """Memory footprint comparison anchored at SFF_OD = 1.0x."""
        if not efficiency_summaries:
            return {}

        valid_metrics = {
            "peak_memory_mb_mean": (
                "Relative Peak Memory",
                "Peak Memory Ratio",
                "rq4a_memory_comparison_vs_sff",
                "Peak Memory Comparison",
            ),
            "peak_memory_delta_mb_mean": (
                "Relative Memory Spike",
                "Memory Spike Ratio",
                "rq4a_memory_spike_comparison_vs_sff",
                "Peak Memory Spike Comparison",
            ),
        }
        if ratio_metric not in valid_metrics:
            raise ValueError(f"ratio_metric must be one of {tuple(valid_metrics)}, got '{ratio_metric}'.")

        right_title_prefix, right_xlabel_prefix, stem, suptitle_prefix = valid_metrics[ratio_metric]
        ref = self._resolve_ref_summary(efficiency_summaries, ref_model)
        ref_mem = max(float(getattr(ref, ratio_metric)), 1e-6)

        ordered = sorted(
            efficiency_summaries,
            key=lambda s: float(getattr(s, ratio_metric)),
            reverse=True,
        )
        peak_rss = [max(float(s.peak_memory_mb_mean), 0.5) for s in ordered]
        peak_delta = [max(float(s.peak_memory_delta_mb_mean), 0.5) for s in ordered]
        ratios = [max(float(getattr(s, ratio_metric)), 1e-6) / ref_mem for s in ordered]

        n_ds = efficiency_summaries[0].n_datasets
        return self._render_relative_comparison_bars(
            out_dir=out_dir,
            stem=stem,
            ordered=ordered,
            ref_name=ref.model_name,
            left_primary=peak_rss,
            left_secondary=peak_delta,
            left_primary_label="Peak RSS (MB)",
            left_secondary_label="Peak Spike (MB)",
            left_xlabel="Memory Usage (MB, log scale)",
            left_title="Memory Footprint (Peak RSS & Spike)",
            ratios=ratios,
            right_xlabel=f"{right_xlabel_prefix} vs. {ref.model_name} (log scale; >1 means {ref.model_name} uses less)",
            right_title=f"{right_title_prefix} ({ref.model_name} = 1.0x)",
            suptitle=f"{suptitle_prefix} vs. {ref.model_name} ({n_ds} Datasets)",
        )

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
                    alpha=0.16 if is_sff else 0.06,
                )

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
                        color="#334155",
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
                        color="#1e293b",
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
            _style_clean_axes(ax)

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
                alpha=0.14 if is_sff else 0.06,
            )

            ax_fit_delta.plot(xs, fit_d, label=lbl, **style)
            ax_fit_delta.fill_between(
                xs,
                np.maximum(fit_d - pdelta_s, 0.0),
                fit_d + pdelta_s,
                color=style["color"],
                alpha=0.14 if is_sff else 0.06,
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
        _style_clean_axes(ax_rss)

        ax_fit_delta.set_ylabel("Fit Peak Delta (MB)", fontsize=10)
        ax_fit_delta.set_title(
            "Fit-Phase Net Memory Spike Above Baseline"
            if has_3phase
            else "Transient Fit Memory Spike Above Baseline",
            fontsize=11,
            fontweight="bold",
        )
        _format_k_axis(ax_fit_delta, all_sizes)
        _style_clean_axes(ax_fit_delta)

        if ax_pred_delta is not None:
            ax_pred_delta.set_ylabel("Predict Peak Delta (MB)", fontsize=10)
            ax_pred_delta.set_title("Predict-Phase Net Memory Spike Above Baseline", fontsize=11, fontweight="bold")
            _format_k_axis(ax_pred_delta, all_sizes)
            _style_clean_axes(ax_pred_delta)

        if ax_vram is not None:
            ax_vram.set_ylabel("Peak GPU VRAM (MB)", fontsize=10)
            ax_vram.set_title("Peak CUDA Allocated VRAM (Deep Models)", fontsize=11, fontweight="bold")
            _format_k_axis(ax_vram, all_sizes)
            _style_clean_axes(ax_vram)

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
                    alpha=0.15 if is_sff else 0.06,
                )
            ax.set_ylim(0.0, 1.03)
            ax.set_xlabel("Sample Size $N$ (11_donors)", fontsize=10)
            ax.set_ylabel(title_metric, fontsize=10)
            ax.set_title(f"{title_metric} Resilience Across Scale", fontsize=11, fontweight="bold")
            _format_k_axis(ax, all_sizes)
            _style_clean_axes(ax)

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
        fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.8))
        panels = (
            (axes[0], "aucroc_mean", "is_pareto_aucroc", "Mean AUCROC"),
            (axes[1], "aucpr_mean", "is_pareto_aucpr", "Mean AUCPR"),
        )

        for ax, metric_attr, pareto_attr, ylabel in panels:
            pareto_pts: list[tuple[float, float]] = []
            label_items: list[tuple[float, float, str, bool, bool, str]] = []
            xs_all: list[float] = []
            ys_all: list[float] = []

            for row in efficiency_summaries:
                metric_val = getattr(row, metric_attr)
                if metric_val is None:
                    continue
                x_val = max(float(row.time_total_mean), 1e-4)
                y_val = float(metric_val)
                xs_all.append(x_val)
                ys_all.append(y_val)

                is_sff = _is_sff_model(row.model_name)
                fam_key = "proposed" if is_sff else row.model_family.lower()
                color = _FAMILY_COLORS.get(fam_key, _BASELINE_GRAY)
                marker = _FAMILY_MARKERS.get(fam_key, "o")
                size = 190 if is_sff else 72
                is_pareto = bool(getattr(row, pareto_attr))
                edge = "black" if is_pareto else ("#14532d" if is_sff else "#334155")
                lw = 1.4 if is_pareto else 0.7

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
                txt_color = _SFF_GREEN if is_sff else "#334155"
                label_items.append((x_val, y_val, row.model_name, is_sff, is_pareto, txt_color))
                if is_pareto:
                    pareto_pts.append((x_val, y_val))

            if len(pareto_pts) >= 2:
                pareto_pts.sort(key=lambda p: p[0])
                ax.plot(
                    [p[0] for p in pareto_pts],
                    [p[1] for p in pareto_pts],
                    linestyle="--",
                    color=_DARK_SLATE,
                    linewidth=1.3,
                    alpha=0.75,
                    zorder=8,
                )

            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(mticker.NullFormatter())
            if xs_all and ys_all:
                xlim = (min(xs_all) * 0.65, max(xs_all) * 1.9)
                y_min, y_max = min(ys_all), max(ys_all)
                y_pad = max((y_max - y_min) * 0.14, 0.015)
                ylim = (y_min - y_pad * 0.7, min(1.02, y_max + y_pad * 1.15))
                ax.set_xlim(*xlim)
                ax.set_ylim(*ylim)
                _place_pareto_labels(ax, label_items, xlim, ylim)

            ax.set_xlabel("Mean Total Runtime (Train + Test, s, log scale)", fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            ax.set_title(f"{ylabel} vs. Total Latency", fontsize=11, fontweight="bold")
            ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.45)
            _style_clean_axes(ax)

        legend_handles = [
            plt.Line2D([0], [0], marker="*", color="w", markerfacecolor=_SFF_GREEN, markeredgecolor="#14532d", markersize=11, label="Proposed (SFF_OD*)"),
            plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=_FAMILY_COLORS["spectral"], markeredgecolor="#1e293b", markersize=7, label="Spectral Baseline"),
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=_FAMILY_COLORS["classical"], markeredgecolor="#334155", markersize=7, label="Classical Baseline"),
            plt.Line2D([0], [0], marker="^", color="w", markerfacecolor=_FAMILY_COLORS["deep"], markeredgecolor="#334155", markersize=8, label="Deep Baseline"),
            plt.Line2D([0], [0], linestyle="--", color=_DARK_SLATE, label="Pareto Frontier (black outline)"),
        ]
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.07),
            ncol=5,
            fontsize=8.5,
            frameon=True,
        )
        n_ds = efficiency_summaries[0].n_datasets if efficiency_summaries else 0
        fig.suptitle(
            f"RQ4A Accuracy vs. Computational Efficiency Pareto Frontier ({n_ds} Datasets, N<=10k)",
            fontsize=13,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        return _save_both(fig, out_dir, "rq4a_accuracy_efficiency_pareto")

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
            figsize=(14.0, max(5.2, 0.40 * len(ordered_models) + 2.0)),
            sharey=True,
        )
        rng = np.random.default_rng(42)

        for idx_m, m_name in enumerate(ordered_models):
            if m_name.upper() == "SFF_OD":
                for ax in axes:
                    ax.axhspan(idx_m - 0.44, idx_m + 0.44, color=_SFF_ROW_TINT, alpha=0.55, zorder=0)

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
                is_sff = _is_sff_model(m_name)
                fill_col = _SFF_GREEN if is_sff else _BASELINE_BOX_FILL
                edge_col = _SFF_GREEN if is_sff else _BASELINE_EDGE
                dot_col = _SFF_GREEN if is_sff else _BASELINE_GRAY
                patch.set_facecolor(fill_col)
                patch.set_alpha(0.45 if is_sff else 0.32)
                patch.set_edgecolor(edge_col)
                patch.set_linewidth(1.6 if is_sff else 1.0)

                vals = np.array(box_data[idx], dtype=float)
                jitter = rng.uniform(-0.18, 0.18, size=len(vals))
                ax.scatter(
                    vals,
                    np.full(len(vals), idx, dtype=float) + jitter,
                    color=dot_col,
                    alpha=0.58 if is_sff else 0.36,
                    s=15 if is_sff else 10,
                    zorder=5,
                )

            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(mticker.NullFormatter())
            ax.set_xlabel("Seconds per Fold (log scale)", fontsize=10)
            ax.set_title(title_str, fontsize=11, fontweight="bold")
            ax.grid(True, axis="x", which="both", linestyle="--", linewidth=0.5, alpha=0.45)
            _style_clean_axes(ax)

        axes[0].set_yticks(np.arange(len(ordered_models)))
        axes[0].set_yticklabels(ordered_models, fontsize=9)
        _style_sff_yticks(axes[0], "SFF_OD")

        fig.legend(
            handles=[
                Patch(facecolor=_SFF_GREEN, alpha=0.45, edgecolor=_SFF_GREEN, label="Proposed (SFF_OD*)"),
                Patch(facecolor=_BASELINE_BOX_FILL, alpha=0.35, edgecolor=_BASELINE_EDGE, label="Baseline Models"),
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, -0.04),
            ncol=2,
            fontsize=8.5,
            frameon=True,
        )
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
            figsize=(14.0, max(5.2, 0.42 * len(ordered_models) + 2.0)),
            sharey=True,
        )
        rng = np.random.default_rng(7)
        y_pos = np.arange(len(ordered_models))

        for idx_m, m_name in enumerate(ordered_models):
            if m_name.upper() == "SFF_OD":
                for ax in axes:
                    ax.axhspan(idx_m - 0.44, idx_m + 0.44, color=_SFF_ROW_TINT, alpha=0.55, zorder=0)

        # Left: Peak RSS distribution across datasets
        rss_data = [
            [float(r.peak_memory_mb_mean or 0.0) for r in by_model[m]]
            for m in ordered_models
        ]
        bp = _boxplot_horizontal(axes[0], rss_data, y_pos)
        for idx, (patch, m_name) in enumerate(zip(bp["boxes"], ordered_models)):
            is_sff = _is_sff_model(m_name)
            fill_col = _SFF_GREEN if is_sff else _BASELINE_BOX_FILL
            edge_col = _SFF_GREEN if is_sff else _BASELINE_EDGE
            dot_col = _SFF_GREEN if is_sff else _BASELINE_GRAY
            patch.set_facecolor(fill_col)
            patch.set_alpha(0.45 if is_sff else 0.32)
            patch.set_edgecolor(edge_col)
            patch.set_linewidth(1.6 if is_sff else 1.0)
            vals = np.array(rss_data[idx], dtype=float)
            axes[0].scatter(
                vals,
                np.full(len(vals), idx, dtype=float) + rng.uniform(-0.18, 0.18, size=len(vals)),
                color=dot_col,
                alpha=0.55 if is_sff else 0.36,
                s=14 if is_sff else 10,
                zorder=5,
            )
        axes[0].set_xlabel("Peak Resident Set Size (MB)", fontsize=10)
        axes[0].set_title("Peak Process RSS across Datasets", fontsize=11, fontweight="bold")
        axes[0].grid(True, axis="x", linestyle="--", linewidth=0.5, alpha=0.45)
        _style_clean_axes(axes[0])

        legend_y = -0.10 - 0.24 / max(len(ordered_models), 4)
        axes[0].legend(
            handles=[
                Patch(facecolor=_SFF_GREEN, alpha=0.45, edgecolor=_SFF_GREEN, label="Proposed (SFF_OD*)"),
                Patch(facecolor=_BASELINE_BOX_FILL, alpha=0.35, edgecolor=_BASELINE_EDGE, label="Baseline Models"),
            ],
            loc="upper center",
            bbox_to_anchor=(0.5, legend_y),
            ncol=2,
            fontsize=8.2,
            frameon=True,
        )

        # Right: Median 3-phase net memory footprint breakdown (Load / Fit / Predict)
        if has_3phase:
            load_meds = [
                float(np.median([max(float(r.load_memory_delta_mb_mean or 0.0), 0.0) for r in by_model[m]]))
                for m in ordered_models
            ]
            fit_meds = [
                float(np.median([max(float(r.fit_peak_memory_delta_mb_mean or 0.0), 0.0) for r in by_model[m]]))
                for m in ordered_models
            ]
            pred_meds = [
                float(np.median([max(float(r.predict_peak_memory_delta_mb_mean or 0.0), 0.0) for r in by_model[m]]))
                for m in ordered_models
            ]
            bar_h = 0.25
            axes[1].barh(
                y_pos + bar_h,
                load_meds,
                height=bar_h,
                color="#cbd5e1",
                edgecolor="#64748b",
                linewidth=0.5,
                label="Loading Peak Δ (MB)",
                zorder=3,
            )
            axes[1].barh(
                y_pos,
                fit_meds,
                height=bar_h,
                color="#64748b",
                edgecolor="#334155",
                linewidth=0.5,
                label="Fit Peak Δ (MB)",
                zorder=3,
            )
            axes[1].barh(
                y_pos - bar_h,
                pred_meds,
                height=bar_h,
                color="#1e293b",
                label="Predict Peak Δ (MB)",
                zorder=3,
            )
            max_bar = max([*load_meds, *fit_meds, *pred_meds, 1.0])
            if max_bar > 25.0:
                axes[1].set_xscale("symlog", linthresh=5.0, linscale=0.6)
                axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}"))
            axes[1].set_xlim(0.0, max_bar * 1.25)
            axes[1].legend(
                loc="upper center",
                bbox_to_anchor=(0.5, legend_y),
                ncol=3,
                fontsize=8.2,
                frameon=True,
            )
            axes[1].set_title("Median 3-Phase Net Memory Spike (Load / Fit / Predict)", fontsize=11, fontweight="bold")
            axes[1].set_xlabel(
                "Net Memory Above Clean Baseline (MB, symlog)" if max_bar > 25.0 else "Net Memory Above Clean Baseline (MB)",
                fontsize=10,
            )
        else:
            delta_meds = [
                float(np.median([max(float(r.peak_memory_delta_mb_mean or 0.0), 0.0) for r in by_model[m]]))
                for m in ordered_models
            ]
            delta_colors = [_SFF_GREEN if _is_sff_model(m) else _BASELINE_GRAY for m in ordered_models]
            axes[1].barh(y_pos, delta_meds, height=0.52, color=delta_colors, alpha=0.82, zorder=3)
            axes[1].set_title("Median Net Memory Delta Above Baseline", fontsize=11, fontweight="bold")
            axes[1].set_xlabel("Net Memory Above Clean Baseline (MB)", fontsize=10)

        axes[1].grid(True, axis="x", linestyle="--", linewidth=0.5, alpha=0.45, zorder=1)
        _style_clean_axes(axes[1])

        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(ordered_models, fontsize=9)
        _style_sff_yticks(axes[0], "SFF_OD")

        fig.suptitle(
            f"RQ4A Per-Model Memory Footprint across {n_ds} Datasets (N<=10k)",
            fontsize=13,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        return _save_both(fig, out_dir, "rq4a_memory_distribution_47datasets")

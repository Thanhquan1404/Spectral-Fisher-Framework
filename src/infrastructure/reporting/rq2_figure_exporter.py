"""Headless Matplotlib renderer exporting RQ2 degradation curves, heatmaps, and high-stress CD diagrams."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.domain.entities.experiment_results import (
    DatasetModelSummary,
    RQ2NoiseLevelSummary,
    RQ3ArchetypeSummary,
    StatisticalTestReport,
)
from src.domain.ports.experiment_ports import ReportingPort


COLOR_SFF = "#15803d"  # Highlight green for standard SFF_OD

# Distinct publication-quality styles for SFF-OD evolution models
SFF_MODEL_STYLES: dict[str, dict[str, Any]] = {
    "SFF_OD": {
        "color": "#15803d",  # Canonical green
        "marker": "o",
        "linewidth": 2.5,
        "markersize": 5.5,
        "zorder": 12,
    },
    "SFF": {
        "color": "#15803d",  # Canonical green
        "marker": "o",
        "linewidth": 2.5,
        "markersize": 5.5,
        "zorder": 12,
    },
    "SFF_OD_V1_2": {
        "color": "#2563eb",  # Royal Blue
        "marker": "^",
        "linewidth": 2.3,
        "markersize": 5.0,
        "zorder": 11,
    },
    "SFF_V1_2": {
        "color": "#2563eb",  # Royal Blue
        "marker": "^",
        "linewidth": 2.3,
        "markersize": 5.0,
        "zorder": 11,
    },
    "SFF_OD_V2": {
        "color": "#9333ea",  # Purple
        "marker": "D",
        "linewidth": 2.3,
        "markersize": 5.0,
        "zorder": 11,
    },
    "SFF_V2": {
        "color": "#9333ea",  # Purple
        "marker": "D",
        "linewidth": 2.3,
        "markersize": 5.0,
        "zorder": 11,
    },
    "SFF_OD_V2_2": {
        "color": "#ea580c",  # Vivid Orange
        "marker": "v",
        "linewidth": 2.3,
        "markersize": 5.0,
        "zorder": 11,
    },
    "SFF_V2_2": {
        "color": "#ea580c",  # Vivid Orange
        "marker": "v",
        "linewidth": 2.3,
        "markersize": 5.0,
        "zorder": 11,
    },
}

COLOR_PALETTE = [
    "#0891b2",  # cyan
    "#dc2626",  # red
    "#4f46e5",  # indigo
    "#b45309",  # amber
    "#475569",  # slate
    "#65a30d",  # lime
    "#db2777",  # pink
    "#0284c7",  # light blue
    "#7c3aed",  # violet
    "#d97706",  # yellow
    "#059669",  # emerald
    "#4b5563",  # gray
]


def _resolve_model_style(model_name: str, color_idx: int) -> tuple[dict[str, Any], bool]:
    norm_name = model_name.upper().replace("-", "_")
    if norm_name in SFF_MODEL_STYLES:
        return SFF_MODEL_STYLES[norm_name], True

    if "SFF" in norm_name:
        return {
            "color": "#16a34a",
            "marker": "o",
            "linewidth": 2.2,
            "markersize": 5.0,
            "zorder": 10,
        }, True

    return {
        "color": COLOR_PALETTE[color_idx % len(COLOR_PALETTE)],
        "marker": "s",
        "linewidth": 1.4,
        "markersize": 3.5,
        "zorder": 3,
    }, False


# Layout constants for pixel-precise Demsar Critical Difference diagrams
DPI = 150
FONT_PT = 10.5
ROW_GAP_PX = 20          # empty space between two consecutive model labels
OUTER_MARGIN_PX = 20
UNIT_PX = 70             # pixels per 1.0 rank on the axis
MIN_AXIS_PX = 320
LABEL_GAP_PX = 28        # axis end -> label column
TEXT_PAD_PX = 6          # line end -> text
CLIQUE_STEP_PX = 10
CLIQUE_THICK_PX = 4


def _pt(px: float) -> float:
    """pixels -> points (for linewidth)."""
    return px * 72.0 / DPI


def _maximal_cliques(ranks: list[float], cd: float) -> list[tuple[float, float]]:
    """ranks must be sorted ascending. Returns maximal (start, end) groups of size >= 2."""
    out: list[tuple[float, float]] = []
    last_end_idx = -1
    for i in range(len(ranks)):
        j = i
        while j + 1 < len(ranks) and ranks[j + 1] - ranks[i] <= cd:
            j += 1
        if j > i and j > last_end_idx:      # not contained in the previous clique
            out.append((ranks[i], ranks[j]))
            last_end_idx = j
    return out


def format_noise_level(level: float, stressor_name: str) -> str:
    """Format noise level according to stressor type.

    For ratios/probabilities: 0.01 -> '1%', 0.1 -> '10%', etc.
    For duplicate factors: 1 -> '1×', 2 -> '2×', etc.
    """
    if "duplicate" in stressor_name.lower():
        if abs(level - round(level)) < 1e-4:
            return f"{int(round(level))}×"
        return f"{level}×"
    pct = level * 100.0
    if abs(pct - round(pct)) < 1e-4:
        return f"{int(round(pct))}%"
    return f"{pct:.1f}%"


def _underline_text(
    ax: plt.Axes,
    text_artist: Any,
    renderer: Any,
    *,
    color: str,
    transform: Any,
    lw: float = 0.85,
    offset_px: float = 1.5,
) -> None:
    """Draw a crisp horizontal underline beneath a rendered Matplotlib Text artist."""
    bbox = text_artist.get_window_extent(renderer)
    inv = transform.inverted()
    x0, y0 = inv.transform((bbox.x0, bbox.y0 - offset_px))
    x1, _ = inv.transform((bbox.x1, bbox.y0 - offset_px))
    ax.plot([x0, x1], [y0, y0], transform=transform, color=color, lw=lw, clip_on=False)


class MatplotlibRQ2FigureExporter(ReportingPort):
    """Generates publication-quality RQ2 degradation curves, heatmaps, and high-stress CD diagrams."""

    def render_rq1_figures(
        self,
        *,
        figures_dir: str,
        total_summaries: Sequence[DatasetModelSummary],
        statistical_reports: Sequence[StatisticalTestReport],
    ) -> dict[str, str]:
        # RQ1 delegated to MatplotlibRQ1FigureExporter
        return {}

    def render_rq3_figures(
        self,
        *,
        figures_dir: str,
        archetype_summaries: Sequence[RQ3ArchetypeSummary],
        statistical_reports_by_archetype: dict[str, Sequence[StatisticalTestReport]],
    ) -> dict[str, str]:
        return {}

    def render_rq2_figures(
        self,
        *,
        figures_dir: str,
        stressor_name: str,
        noise_summaries: Sequence[RQ2NoiseLevelSummary],
        statistical_reports: Sequence[StatisticalTestReport],
    ) -> dict[str, str]:
        """Render RQ2 degradation curves, heatmaps, and high-stress CD diagrams into figures_dir."""
        out_dir = Path(figures_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rendered: dict[str, str] = {}

        # 1. Degradation line curves (AUCROC, AUCPR, F1)
        for metric, title in [("aucroc", "AUCROC"), ("aucpr", "AUCPR"), ("f1", "F1")]:
            line_path = self._render_degradation_curve(
                out_dir=out_dir,
                stressor_name=stressor_name,
                noise_summaries=noise_summaries,
                metric_field=metric,
                metric_title=title,
            )
            if line_path:
                rendered[f"{stressor_name}_{metric}_degradation"] = str(line_path)

        # 2. Heatmaps (AUCROC, AUCPR, F1)
        for metric, title in [("aucroc", "AUCROC"), ("aucpr", "AUCPR"), ("f1", "F1")]:
            heat_path = self._render_heatmap(
                out_dir=out_dir,
                stressor_name=stressor_name,
                noise_summaries=noise_summaries,
                metric_field=metric,
                metric_title=title,
            )
            if heat_path:
                rendered[f"{stressor_name}_{metric}_heatmap"] = str(heat_path)

        # 3. High-stress CD diagrams
        for report in statistical_reports:
            if report.avg_ranks and report.nemenyi_cd is not None:
                cd_path = self._render_high_stress_cd(
                    out_dir=out_dir,
                    stressor_name=stressor_name,
                    report=report,
                )
                if cd_path:
                    rendered[f"{stressor_name}_high_stress_cd_{report.metric}"] = str(cd_path)

        return rendered

    def _render_degradation_curve(
        self,
        *,
        out_dir: Path,
        stressor_name: str,
        noise_summaries: Sequence[RQ2NoiseLevelSummary],
        metric_field: str,
        metric_title: str,
    ) -> Path | None:
        """Render clean degradation curve without std shading, with dynamic Oy bounds and categorical Ox."""
        by_model: dict[str, list[RQ2NoiseLevelSummary]] = defaultdict(list)
        for s in noise_summaries:
            by_model[s.model_name].append(s)

        if not by_model:
            return None

        # Discover all unique noise levels
        all_levels: set[float] = set()
        for items in by_model.values():
            all_levels.update(s.noise_level for s in items)
        sorted_levels = sorted(all_levels)
        if not sorted_levels:
            return None

        level_to_x = {lvl: idx for idx, lvl in enumerate(sorted_levels)}

        # Find min and max values across all valid plotted means
        all_y_means: list[float] = []
        for items in by_model.values():
            for s in items:
                if metric_field == "aucroc":
                    val = s.aucroc_mean
                elif metric_field == "aucpr":
                    val = s.aucpr_mean
                else:
                    val = s.f1_mean
                if val is not None and np.isfinite(val):
                    all_y_means.append(float(val))

        if not all_y_means:
            return None

        min_val = min(all_y_means)
        max_val = max(all_y_means)

        # Oy bounds: min - 5% and max + 5%, bounded in [0.0, 1.0]
        y_lower = max(0.0, min_val - 0.05)
        y_upper = min(1.0, max_val + 0.05)
        if y_upper - y_lower < 0.10:
            y_lower = max(0.0, y_lower - 0.05)
            y_upper = min(1.0, y_upper + 0.05)

        fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=DPI)
        color_idx = 0

        for model_name, items in sorted(by_model.items()):
            sorted_items = sorted(items, key=lambda x: x.noise_level)
            valid_pts: list[tuple[float, float]] = []
            for s in sorted_items:
                if metric_field == "aucroc":
                    y = s.aucroc_mean
                elif metric_field == "aucpr":
                    y = s.aucpr_mean
                else:
                    y = s.f1_mean
                if y is not None and np.isfinite(y):
                    valid_pts.append((level_to_x[s.noise_level], float(y)))

            if not valid_pts:
                continue

            xs = np.array([p[0] for p in valid_pts])
            ys = np.array([p[1] for p in valid_pts])

            style, is_sff = _resolve_model_style(model_name, color_idx)

            ax.plot(
                xs,
                ys,
                label=model_name,
                color=style["color"],
                linewidth=style["linewidth"],
                marker=style["marker"],
                markersize=style["markersize"],
                zorder=style["zorder"],
            )
            # Note: No fill_between (std shading removed for clarity)

            if not is_sff:
                color_idx += 1

        # X-axis ticks & labels with categorical equidistant spacing
        ax.set_xticks(range(len(sorted_levels)))
        ax.set_xticklabels(
            [format_noise_level(lvl, stressor_name) for lvl in sorted_levels],
            fontsize=9.5,
        )
        ax.set_xlim(-0.25, len(sorted_levels) - 0.75)

        # Dynamic Y-axis limits
        ax.set_ylim(y_lower, y_upper)

        # Axis formatting
        x_label_map = {
            "irrelevant_features": "Noise Ratio ρ (Irrelevant Features)",
            "duplicate_features": "Anomaly Duplication Factor t",
            "duplicated_anomalies": "Anomaly Duplication Factor t",
            "label_contamination": "Label Contamination Probability p",
        }
        ax.set_xlabel(
            x_label_map.get(stressor_name, "Noise / Stress Level"),
            fontsize=11,
            fontweight="bold",
        )
        ax.set_ylabel(f"Mean {metric_title}", fontsize=11, fontweight="bold")
        clean_stressor_title = stressor_name.replace("_", " ").title()
        ax.set_title(
            f"RQ2 Robustness: {clean_stressor_title} vs. {metric_title}",
            fontsize=12,
            fontweight="bold",
            pad=12,
        )

        ax.grid(True, linestyle="--", alpha=0.5)

        ax.legend(
            loc="lower left",
            bbox_to_anchor=(1.02, 0.0),
            borderaxespad=0.0,
            frameon=True,
            fontsize=8.5,
        )

        plt.tight_layout()
        save_path = out_dir / f"{stressor_name}_{metric_field}_degradation.png"
        fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
        plt.close(fig)
        return save_path

    def _render_heatmap(
        self,
        *,
        out_dir: Path,
        stressor_name: str,
        noise_summaries: Sequence[RQ2NoiseLevelSummary],
        metric_field: str,
        metric_title: str,
    ) -> Path | None:
        """Render heatmap showing Oy=Models and Ox=Ratio/Level with RdYlGn colormap."""
        by_model: dict[str, dict[float, float]] = defaultdict(dict)
        all_levels: set[float] = set()

        for s in noise_summaries:
            if metric_field == "aucroc":
                v = s.aucroc_mean
            elif metric_field == "aucpr":
                v = s.aucpr_mean
            else:
                v = s.f1_mean
            if v is not None and np.isfinite(v):
                by_model[s.model_name][s.noise_level] = float(v)
                all_levels.add(s.noise_level)

        if not by_model or not all_levels:
            return None

        sorted_levels = sorted(all_levels)

        # Sort models by overall mean score (descending) so best performers are at the top
        def model_mean(m: str) -> float:
            vals = by_model[m].values()
            return sum(vals) / len(vals) if vals else -1.0

        sorted_models = sorted(by_model.keys(), key=model_mean, reverse=True)

        n_rows = len(sorted_models)
        n_cols = len(sorted_levels)

        matrix = np.full((n_rows, n_cols), np.nan)
        for i, m in enumerate(sorted_models):
            for j, lvl in enumerate(sorted_levels):
                if lvl in by_model[m]:
                    matrix[i, j] = by_model[m][lvl]

        valid_vals = matrix[~np.isnan(matrix)]
        if len(valid_vals) == 0:
            return None

        v_min = max(0.0, float(np.min(valid_vals)) - 0.02)
        v_max = min(1.0, float(np.max(valid_vals)) + 0.02)
        if v_max <= v_min:
            v_max = v_min + 0.1

        fig_width = max(7.5, n_cols * 1.2 + 3.0)
        fig_height = max(5.0, n_rows * 0.45 + 2.0)
        fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=DPI)

        cmap = plt.cm.RdYlGn
        norm = matplotlib.colors.Normalize(vmin=v_min, vmax=v_max)
        im = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto")

        # Set ticks & labels
        ax.set_xticks(np.arange(n_cols))
        ax.set_yticks(np.arange(n_rows))
        ax.set_xticklabels(
            [format_noise_level(lvl, stressor_name) for lvl in sorted_levels],
            fontsize=10,
            fontweight="bold",
        )
        ax.set_yticklabels(sorted_models, fontsize=10, fontweight="normal", color="#0f172a")
        y_tick_labels = ax.get_yticklabels()
        if y_tick_labels:
            y_tick_labels[0].set_fontweight("bold")

        # Determine per-column best and second-best values for cell emphasis
        col_best: list[float | None] = [None] * n_cols
        col_second: list[float | None] = [None] * n_cols
        for j in range(n_cols):
            col_vals = sorted(
                {float(matrix[i, j]) for i in range(n_rows) if not np.isnan(matrix[i, j])},
                reverse=True,
            )
            if col_vals:
                col_best[j] = col_vals[0]
                for cand in col_vals[1:]:
                    if cand < col_vals[0] - 1e-9:
                        col_second[j] = cand
                        break

        # Add text annotations in each cell with luminance-based contrast
        underlined_cells: list[tuple[Any, str]] = []
        for i in range(n_rows):
            for j in range(n_cols):
                val = matrix[i, j]
                if np.isnan(val):
                    continue
                rgba = cmap(norm(val))
                luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                text_color = "white" if luminance < 0.45 else "black"
                best_v = col_best[j]
                second_v = col_second[j]
                is_best = best_v is not None and val >= best_v - 1e-9
                is_second = not is_best and second_v is not None and abs(val - second_v) <= 1e-9
                t_artist = ax.text(
                    j,
                    i,
                    f"{val:.3f}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=9,
                    fontweight="bold" if is_best else "normal",
                )
                if is_second:
                    underlined_cells.append((t_artist, text_color))

        x_label_map = {
            "irrelevant_features": "Noise Ratio ρ (Irrelevant Features)",
            "duplicate_features": "Anomaly Duplication Factor t",
            "duplicated_anomalies": "Anomaly Duplication Factor t",
            "label_contamination": "Label Contamination Probability p",
        }
        ax.set_xlabel(
            x_label_map.get(stressor_name, "Noise / Stress Level"),
            fontsize=11,
            fontweight="bold",
            labelpad=8,
        )
        ax.set_ylabel("Model", fontsize=11, fontweight="bold", labelpad=8)

        clean_stressor_title = stressor_name.replace("_", " ").title()
        ax.set_title(
            f"RQ2 Robustness Heatmap: {clean_stressor_title} vs. {metric_title}",
            fontsize=12,
            fontweight="bold",
            pad=14,
        )

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(f"Mean {metric_title}", fontsize=10, fontweight="bold")

        plt.tight_layout()
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        if len(y_tick_labels) >= 2:
            _underline_text(
                ax,
                y_tick_labels[1],
                renderer,
                color="#0f172a",
                transform=ax.transAxes,
                lw=0.95,
                offset_px=1.5,
            )
        for t_artist, t_color in underlined_cells:
            _underline_text(
                ax,
                t_artist,
                renderer,
                color=t_color,
                transform=ax.transData,
                lw=0.85,
                offset_px=1.2,
            )

        save_path = out_dir / f"{stressor_name}_{metric_field}_heatmap.png"
        fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
        plt.close(fig)
        return save_path

    def _render_high_stress_cd(
        self,
        *,
        out_dir: Path,
        stressor_name: str,
        report: StatisticalTestReport,
    ) -> Path | None:
        """Render high-stress Demsar Critical Difference diagram (self-contained implementation)."""
        items = sorted(report.avg_ranks.items(), key=lambda kv: kv[1])  # best -> worst
        if not items or len(items) < 2:
            return None
        names = [n for n, _ in items]
        ranks = [r for _, r in items]
        k = len(items)

        # best half on the right, worst half on the left
        n_right = math.ceil(k / 2)
        right = list(zip(names[:n_right], ranks[:n_right]))  # best at top
        left = list(zip(names[n_right:], ranks[n_right:]))[::-1]  # worst at top

        font_px = FONT_PT * DPI / 72.0
        pitch = font_px + ROW_GAP_PX

        # measure text so canvas fits exactly
        fig = plt.figure(dpi=DPI)
        renderer = fig.canvas.get_renderer()

        def text_w(s: str, fs: float = FONT_PT, **kw: Any) -> float:
            t = fig.text(0, 0, s, fontsize=fs, **kw)
            w = t.get_window_extent(renderer).width
            t.remove()
            return w

        right_lbls = [f"{r:.4f}  {n}" for n, r in right]
        left_lbls = [f"{n}  {r:.4f}" for n, r in left]
        right_w = max((text_w(s) for s in right_lbls), default=0)
        left_w = max((text_w(s) for s in left_lbls), default=0)

        clean_stressor_title = stressor_name.replace("_", " ").title()
        p_str = f" | Friedman p={report.friedman_p:.2e}" if report.friedman_p is not None else ""
        cd_str = f" | CD={report.nemenyi_cd:.2f}" if report.nemenyi_cd is not None else ""
        title = f"High-Stress CD Diagram: {clean_stressor_title} ({report.metric.upper()}) (N={report.n_datasets}{cd_str}{p_str})"
        title_w = text_w(title, fs=12.0, fontweight="bold")

        # horizontal layout
        lo = math.floor(min(ranks))
        hi = math.ceil(max(ranks))
        if hi == lo:
            hi = lo + 1
        axis_w = max(MIN_AXIS_PX, (hi - lo) * UNIT_PX)
        unit = axis_w / (hi - lo)

        x_axis_left = OUTER_MARGIN_PX + left_w + LABEL_GAP_PX
        x_axis_right = x_axis_left + axis_w
        width = max(
            x_axis_right + LABEL_GAP_PX + right_w + OUTER_MARGIN_PX,
            title_w + 2 * OUTER_MARGIN_PX,
        )

        def X(rank: float) -> float:  # rank 'lo' on the right, 'hi' on the left
            return x_axis_right - (rank - lo) * unit

        # vertical layout
        y_title = OUTER_MARGIN_PX
        y_cd = y_title + font_px + 28  # CD reference bar
        y_axis = y_cd + font_px + 22   # main axis
        cd = report.nemenyi_cd
        cliques = _maximal_cliques(ranks, cd) if cd is not None else []
        y_band_end = y_axis + 14 + max(len(cliques), 1) * CLIQUE_STEP_PX
        y_row0 = y_band_end + 28
        n_rows = max(len(right), len(left))
        height = y_row0 + (n_rows - 1) * pitch + font_px / 2 + OUTER_MARGIN_PX

        # canvas in pixel coordinates
        fig.set_size_inches(width / DPI, height / DPI)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, width)
        ax.set_ylim(height, 0)  # y grows downward, 1 unit = 1 px
        ax.axis("off")

        lw_axis, lw_line = _pt(1.8), _pt(1.2)

        # title
        ax.text(
            width / 2,
            y_title,
            title,
            ha="center",
            va="top",
            fontsize=12,
            fontweight="bold",
        )

        # CD reference bar
        if cd is not None and cd > 0:
            cd_len_px = cd * unit
            cd_x_start = x_axis_left
            cd_x_end = min(x_axis_right, cd_x_start + cd_len_px)
            ax.plot([cd_x_start, cd_x_end], [y_cd, y_cd], "k-", lw=lw_axis, zorder=3)
            ax.plot([cd_x_start, cd_x_start], [y_cd - 4, y_cd + 4], "k-", lw=lw_axis, zorder=3)
            ax.plot([cd_x_end, cd_x_end], [y_cd - 4, y_cd + 4], "k-", lw=lw_axis, zorder=3)
            ax.text(
                (cd_x_start + cd_x_end) / 2,
                y_cd - 6,
                f"CD = {cd:.2f}",
                ha="center",
                va="bottom",
                fontsize=FONT_PT,
                fontweight="bold",
            )

        # axis line + ticks
        ax.plot([x_axis_left, x_axis_right], [y_axis, y_axis], "k-", lw=lw_axis, zorder=3)
        for t in range(lo, hi + 1):
            ax.plot([X(t)] * 2, [y_axis, y_axis - 6], "k-", lw=lw_line, zorder=3)
            ax.text(X(t), y_axis - 9, str(t), ha="center", va="bottom", fontsize=FONT_PT)

        # drop lines + labels
        best_model_name = names[0]
        second_model_name = names[1] if len(names) >= 2 else None
        underlined_cd_labels: list[Any] = []

        def draw_side(group: list[tuple[str, float]], side: str) -> None:
            for row, (name, rank) in enumerate(group):
                y = y_row0 + row * pitch
                x = X(rank)
                x_end = x_axis_right + LABEL_GAP_PX if side == "right" else x_axis_left - LABEL_GAP_PX
                ax.plot([x, x], [y_axis, y], "k-", lw=lw_line, zorder=1)
                ax.plot([x, x_end], [y, y], "k-", lw=lw_line, zorder=1)
                font_weight = "bold" if name == best_model_name else "normal"
                font_color = "#0f172a"
                if side == "right":
                    t_lbl = ax.text(
                        x_end + TEXT_PAD_PX,
                        y,
                        f"{rank:.2f}  {name}",
                        ha="left",
                        va="center",
                        fontsize=FONT_PT,
                        fontweight=font_weight,
                        color=font_color,
                    )
                else:
                    t_lbl = ax.text(
                        x_end - TEXT_PAD_PX,
                        y,
                        f"{name}  {rank:.2f}",
                        ha="right",
                        va="center",
                        fontsize=FONT_PT,
                        fontweight=font_weight,
                        color=font_color,
                    )
                if second_model_name is not None and name == second_model_name:
                    underlined_cd_labels.append(t_lbl)

        draw_side(right, "right")
        draw_side(left, "left")

        if underlined_cd_labels:
            fig.canvas.draw()
            cd_renderer = fig.canvas.get_renderer()
            for t_lbl in underlined_cd_labels:
                _underline_text(
                    ax,
                    t_lbl,
                    cd_renderer,
                    color="#0f172a",
                    transform=ax.transData,
                    lw=0.9,
                    offset_px=1.5,
                )

        # clique bars (models not significantly different)
        for idx, (a, b) in enumerate(cliques):
            y = y_axis + 14 + idx * CLIQUE_STEP_PX
            ax.plot(
                [X(a) + 2, X(b) - 2],
                [y, y],
                color="black",
                lw=_pt(CLIQUE_THICK_PX),
                solid_capstyle="butt",
                zorder=4,
            )

        output_path = out_dir / f"high_stress_cd_{stressor_name}_{report.metric}.png"
        fig.savefig(output_path, dpi=DPI, facecolor="white")
        plt.close(fig)
        return output_path


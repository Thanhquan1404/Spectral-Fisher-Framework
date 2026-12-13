"""Headless Matplotlib renderer exporting RQ3 Radar charts, Grouped Bars, Heatmaps, and 2x2 CD grids."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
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

_ARCHETYPE_ORDER: tuple[str, ...] = ("global", "cluster", "local", "dependency")
_ARCHETYPE_LABELS: dict[str, str] = {
    "global": "Global",
    "cluster": "Cluster",
    "local": "Local",
    "dependency": "Dependency",
}

# Distinct publication-quality styles for SFF-OD family and baselines
_SFF_MODEL_STYLES: dict[str, dict[str, Any]] = {
    "SFF_OD": {"color": "#15803d", "marker": "o", "linewidth": 2.5, "markersize": 5.5, "zorder": 12},
    "SFF": {"color": "#15803d", "marker": "o", "linewidth": 2.5, "markersize": 5.5, "zorder": 12},
    "SFF_OD_V1_2": {"color": "#2563eb", "marker": "^", "linewidth": 2.3, "markersize": 5.0, "zorder": 11},
    "SFF_V1_2": {"color": "#2563eb", "marker": "^", "linewidth": 2.3, "markersize": 5.0, "zorder": 11},
    "SFF_OD_V2": {"color": "#9333ea", "marker": "D", "linewidth": 2.3, "markersize": 5.0, "zorder": 11},
    "SFF_V2": {"color": "#9333ea", "marker": "D", "linewidth": 2.3, "markersize": 5.0, "zorder": 11},
    "SFF_OD_V2_2": {"color": "#ea580c", "marker": "v", "linewidth": 2.3, "markersize": 5.0, "zorder": 11},
    "SFF_V2_2": {"color": "#ea580c", "marker": "v", "linewidth": 2.3, "markersize": 5.0, "zorder": 11},
}

_COLOR_PALETTE: list[str] = [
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
    "#4b5563",
]

# Layout constants for 2x2 RQ3 Critical Difference grid
CD_DPI = 300
CD_FONT_PT = 8.5
CD_ROW_GAP_PX = 4.5
CD_LABEL_GAP_PX = 44.0
CD_TEXT_PAD_PX = 5.5
CD_OUTER_MARGIN_PX = 12.0
CD_MIN_AXIS_PX = 295.0
CD_UNIT_PX = 21.0
CD_CLIQUE_STEP_PX = 6.5
CD_CLIQUE_THICK_PX = 2.6


def _resolve_model_style(model_name: str, color_idx: int) -> tuple[dict[str, Any], bool]:
    norm_name = model_name.upper().replace("-", "_")
    if norm_name in _SFF_MODEL_STYLES:
        return _SFF_MODEL_STYLES[norm_name], True
    if "SFF" in norm_name:
        return {
            "color": "#16a34a",
            "marker": "o",
            "linewidth": 2.2,
            "markersize": 5.0,
            "zorder": 10,
        }, True
    return {
        "color": _COLOR_PALETTE[color_idx % len(_COLOR_PALETTE)],
        "marker": "s",
        "linewidth": 1.4,
        "markersize": 3.5,
        "zorder": 3,
    }, False


def _pt(px: float) -> float:
    return px * 72.0 / CD_DPI


def _maximal_cliques(sorted_ranks: Sequence[float], cd: float) -> list[tuple[float, float]]:
    """Find maximal contiguous cliques of models within critical difference `cd`."""
    k = len(sorted_ranks)
    raw_intervals: list[tuple[int, int]] = []
    for i in range(k):
        j = i
        while j + 1 < k and (sorted_ranks[j + 1] - sorted_ranks[i]) < cd - 1e-12:
            j += 1
        if j > i:
            raw_intervals.append((i, j))

    maximal: list[tuple[int, int]] = []
    for i, j in raw_intervals:
        if not any(i2 <= i and j <= j2 and (i2, j2) != (i, j) for i2, j2 in raw_intervals):
            maximal.append((i, j))

    return [(sorted_ranks[i], sorted_ranks[j]) for i, j in maximal]


def _underline_text(
    ax: plt.Axes,
    text_artist: Any,
    renderer: Any,
    *,
    color: str = "#0f172a",
    lw: float = 0.85,
    offset_px: float = 1.6,
) -> None:
    """Draw an underline cleanly beneath `text_artist` in data coordinates."""
    bbox = text_artist.get_window_extent(renderer)
    inv = ax.transData.inverted()
    (x0, y_under), (x1, _) = inv.transform(
        [(bbox.x0, bbox.y0 - offset_px), (bbox.x1, bbox.y0 - offset_px)]
    )
    ax.plot([x0, x1], [y_under, y_under], color=color, lw=lw, zorder=5)


def _format_mean_metric(val: float | None, as_percentage: bool = True) -> str:
    if val is None or not np.isfinite(val):
        return ""
    if as_percentage:
        disp = val * 100.0 if val <= 1.0001 else val
        return f"{disp:.2f}"
    return f"{val:.3f}"


def _draw_single_cd_panel(
    ax: plt.Axes,
    fig: plt.Figure,
    renderer: Any,
    *,
    report: StatisticalTestReport,
    mean_scores: Mapping[str, float] | None,
    panel_caption: str,
    as_percentage: bool = True,
    highlight_sff: bool = True,
) -> None:
    """Render one Demsar CD panel with left-to-right rank axis and mean metric annotations."""
    if not report.avg_ranks or len(report.avg_ranks) < 2:
        ax.axis("off")
        return

    items = sorted(report.avg_ranks.items(), key=lambda kv: (kv[1], kv[0]))
    names = [n for n, _ in items]
    ranks = [float(r) for _, r in items]
    k = len(items)

    n_right = math.ceil(k / 2)
    right = list(zip(names[:n_right], ranks[:n_right]))
    left = list(zip(names[n_right:], ranks[n_right:]))[::-1]

    def text_w(s: str, fs: float = CD_FONT_PT, **kw: Any) -> float:
        t = fig.text(0, 0, s, fontsize=fs, **kw)
        w = t.get_window_extent(renderer).width
        t.remove()
        return w

    font_px = CD_FONT_PT * CD_DPI / 78.0
    pitch = font_px + CD_ROW_GAP_PX

    right_w = max((text_w(n, fontweight="bold") for n, _ in right), default=0.0)
    left_w = max((text_w(n, fontweight="bold") for n, _ in left), default=0.0)
    avg_rank_lbl_w = text_w("Avg.Rank", fs=CD_FONT_PT)

    lo = 1
    hi = max(math.ceil(max(ranks)), 2)
    axis_w = max(CD_MIN_AXIS_PX, (hi - lo) * CD_UNIT_PX * 1.75)
    unit = axis_w / (hi - lo)

    left_margin = max(left_w + CD_TEXT_PAD_PX, avg_rank_lbl_w + 14.0)
    x_axis_left = CD_OUTER_MARGIN_PX + left_margin + CD_LABEL_GAP_PX
    x_axis_right = x_axis_left + axis_w
    panel_w = x_axis_right + CD_LABEL_GAP_PX + right_w + CD_TEXT_PAD_PX + CD_OUTER_MARGIN_PX

    def X(rank: float) -> float:
        return x_axis_right - (rank - lo) * unit

    y_axis = CD_OUTER_MARGIN_PX + font_px + 14.0
    cd = report.nemenyi_cd
    cliques = _maximal_cliques(ranks, cd) if (cd is not None and cd > 0) else []
    n_clique_rows = max(len(cliques), 1)
    y_band_end = y_axis + 10.0 + n_clique_rows * CD_CLIQUE_STEP_PX
    y_row0 = y_band_end + 18.0
    n_rows = max(len(right), len(left))
    y_last_row = y_row0 + (n_rows - 1) * pitch
    y_caption = y_last_row + font_px * 0.85 + 14.0
    panel_h = y_caption + 11.0 * CD_DPI / 72.0 + CD_OUTER_MARGIN_PX * 0.5

    ax.set_xlim(0, panel_w)
    ax.set_ylim(panel_h, 0)
    ax.axis("off")

    lw_axis = _pt(1.4)
    lw_tick = _pt(1.0)
    lw_line = _pt(0.95)

    ax.plot([x_axis_left, x_axis_right], [y_axis, y_axis], color="#111827", lw=lw_axis, zorder=3)
    ax.text(
        x_axis_left - 10.0,
        y_axis - 2.0,
        "Avg.Rank",
        ha="right",
        va="bottom",
        fontsize=CD_FONT_PT,
        color="#111827",
    )

    for t in range(lo, hi + 1):
        xt = X(t)
        ax.plot([xt, xt], [y_axis, y_axis - 6.5], color="#111827", lw=lw_tick, zorder=3)
        ax.text(xt, y_axis - 8.5, str(t), ha="center", va="bottom", fontsize=CD_FONT_PT, color="#111827")
        if t < hi:
            xh = X(t + 0.5)
            ax.plot([xh, xh], [y_axis, y_axis - 3.8], color="#111827", lw=lw_tick * 0.85, zorder=3)

    best_model = names[0]
    second_model = names[1] if len(names) >= 2 else None
    underlined_artists: list[tuple[Any, str]] = []

    def draw_side(group: list[tuple[str, float]], side: str) -> None:
        for row_idx, (name, rank) in enumerate(group):
            y = y_row0 + row_idx * pitch
            x = X(rank)
            x_end = x_axis_right + CD_LABEL_GAP_PX if side == "right" else x_axis_left - CD_LABEL_GAP_PX

            is_sff = highlight_sff and ("SFF" in name.upper())
            is_best = name == best_model
            is_second = name == second_model

            line_color = "#111827"
            text_color = "#111827"
            fw = "bold" if (is_best or is_sff) else "normal"
            branch_lw = lw_line * 1.45 if is_sff else lw_line

            ax.plot([x, x], [y_axis, y], color=line_color, lw=branch_lw, zorder=2 if is_sff else 1)
            ax.plot([x, x_end], [y, y], color=line_color, lw=branch_lw, zorder=2 if is_sff else 1)

            mean_val = mean_scores.get(name) if mean_scores is not None else None
            mean_str = _format_mean_metric(mean_val, as_percentage=as_percentage)

            if side == "right":
                t_lbl = ax.text(
                    x_end + CD_TEXT_PAD_PX,
                    y,
                    name,
                    ha="left",
                    va="center",
                    fontsize=CD_FONT_PT,
                    fontweight=fw,
                    color=text_color,
                )
                if mean_str:
                    ax.text(
                        x_end - 2.5,
                        y - 1.8,
                        mean_str,
                        ha="right",
                        va="bottom",
                        fontsize=CD_FONT_PT - 0.7,
                        fontweight=fw,
                        color=text_color,
                    )
            else:
                t_lbl = ax.text(
                    x_end - CD_TEXT_PAD_PX,
                    y,
                    name,
                    ha="right",
                    va="center",
                    fontsize=CD_FONT_PT,
                    fontweight=fw,
                    color=text_color,
                )
                if mean_str:
                    ax.text(
                        x_end + 2.5,
                        y - 1.8,
                        mean_str,
                        ha="left",
                        va="bottom",
                        fontsize=CD_FONT_PT - 0.7,
                        fontweight=fw,
                        color=text_color,
                    )

            if is_second:
                underlined_artists.append((t_lbl, text_color))

    draw_side(right, "right")
    draw_side(left, "left")

    for idx, (r_best, r_worst) in enumerate(cliques):
        yc = y_axis + 9.5 + idx * CD_CLIQUE_STEP_PX
        ax.plot(
            [X(r_worst) - 2.0, X(r_best) + 2.0],
            [yc, yc],
            color="#000000",
            lw=_pt(CD_CLIQUE_THICK_PX),
            solid_capstyle="butt",
            zorder=4,
        )

    ax.text(
        (x_axis_left + x_axis_right) / 2.0,
        y_caption,
        panel_caption,
        ha="center",
        va="top",
        fontsize=10.5,
        family="serif",
        color="#111827",
    )

    if underlined_artists:
        fig.canvas.draw()
        curr_renderer = fig.canvas.get_renderer()
        for t_lbl, col in underlined_artists:
            _underline_text(ax, t_lbl, curr_renderer, color=col, lw=0.85, offset_px=1.6)


class MatplotlibRQ3FigureExporter(ReportingPort):
    """Generates publication-quality RQ3 figures across Global, Cluster, Local, and Dependency."""

    def render_rq1_figures(
        self,
        *,
        figures_dir: str,
        total_summaries: Sequence[DatasetModelSummary],
        statistical_reports: Sequence[StatisticalTestReport],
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
        return {}

    def render_rq3_figures(
        self,
        *,
        figures_dir: str,
        archetype_summaries: Sequence[RQ3ArchetypeSummary],
        statistical_reports_by_archetype: dict[str, Sequence[StatisticalTestReport]],
    ) -> dict[str, str]:
        """Render RQ3 radar charts, grouped bar charts, heatmaps, and 2x2 CD diagram grids."""
        out_dir = Path(figures_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rendered: dict[str, str] = {}

        for metric, title in [("aucroc", "AUCROC"), ("aucpr", "AUCPR"), ("f1", "F1")]:
            radar_path = self._render_radar_chart(
                out_dir=out_dir,
                archetype_summaries=archetype_summaries,
                metric_field=metric,
                metric_title=title,
            )
            if radar_path:
                rendered[f"rq3_radar_{metric}"] = str(radar_path)

            bar_path = self._render_grouped_bar(
                out_dir=out_dir,
                archetype_summaries=archetype_summaries,
                metric_field=metric,
                metric_title=title,
            )
            if bar_path:
                rendered[f"rq3_grouped_bar_{metric}"] = str(bar_path)

            heat_path = self._render_heatmap(
                out_dir=out_dir,
                archetype_summaries=archetype_summaries,
                metric_field=metric,
                metric_title=title,
            )
            if heat_path:
                rendered[f"rq3_heatmap_{metric}"] = str(heat_path)

            cd_grid_path = self.render_rq3_cd_grid(
                out_dir=out_dir,
                metric_field=metric,
                archetype_summaries=archetype_summaries,
                statistical_reports_by_archetype=statistical_reports_by_archetype,
                as_percentage=(metric in ("aucroc", "aucpr")),
            )
            if cd_grid_path:
                rendered[f"rq3_cd_grid_{metric}"] = str(cd_grid_path)

        return rendered

    def render_rq3_cd_grid(
        self,
        *,
        out_dir: Path,
        metric_field: str,
        archetype_summaries: Sequence[RQ3ArchetypeSummary],
        statistical_reports_by_archetype: Mapping[str, Sequence[StatisticalTestReport]],
        archetype_order: Sequence[str] = ("local", "global", "dependency", "cluster"),
        as_percentage: bool = True,
    ) -> Path | None:
        """Render standalone 2x2 Critical Difference grid across the 4 synthetic archetypes."""
        caption_map = {
            "local": "(a) Local anomalies",
            "global": "(b) Global anomalies",
            "dependency": "(c) Dependency anomalies",
            "cluster": "(d) Clustered anomalies",
        }

        mean_lookup: dict[str, dict[str, float]] = {a: {} for a in archetype_order}
        field_name = f"{metric_field}_mean"
        for s in archetype_summaries:
            arch_key = s.archetype.lower()
            val = getattr(s, field_name, None)
            if arch_key in mean_lookup and val is not None and np.isfinite(val):
                mean_lookup[arch_key][s.model_name] = float(val)

        report_lookup: dict[str, StatisticalTestReport] = {}
        for arch, reports in statistical_reports_by_archetype.items():
            arch_key = arch.lower()
            for rep in reports:
                if rep.metric.lower() == metric_field.lower() and rep.avg_ranks:
                    report_lookup[arch_key] = rep
                    break

        if not report_lookup:
            return None

        fig, axes = plt.subplots(2, 2, figsize=(12.6, 6.6), dpi=CD_DPI)
        fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.03, wspace=0.0, hspace=0.0)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        for idx, arch in enumerate(archetype_order[:4]):
            r, c = divmod(idx, 2)
            ax = axes[r, c]
            rep = report_lookup.get(arch)
            if rep is None:
                ax.axis("off")
                continue
            _draw_single_cd_panel(
                ax,
                fig,
                renderer,
                report=rep,
                mean_scores=mean_lookup.get(arch),
                panel_caption=caption_map.get(arch, f"({chr(97 + idx)}) {arch.title()} anomalies"),
                as_percentage=as_percentage,
            )

        out_dir.mkdir(parents=True, exist_ok=True)
        save_path = out_dir / f"rq3_cd_grid_{metric_field.lower()}.png"
        fig.savefig(save_path, dpi=CD_DPI, facecolor="white", bbox_inches="tight", pad_inches=0.08)
        plt.close(fig)
        return save_path

    @staticmethod
    def _build_matrix(
        archetype_summaries: Sequence[RQ3ArchetypeSummary],
        metric_field: str,
    ) -> tuple[list[str], list[str], np.ndarray]:
        field_name = f"{metric_field}_mean"
        present_archs = [
            a for a in _ARCHETYPE_ORDER if any(s.archetype == a for s in archetype_summaries)
        ]
        if not present_archs:
            return [], [], np.empty((0, 0), dtype=np.float64)

        lookup: dict[tuple[str, str], float] = {}
        model_means: dict[str, list[float]] = defaultdict(list)
        for s in archetype_summaries:
            val = getattr(s, field_name, None)
            if val is not None:
                v = float(val)
                lookup[(s.model_name, s.archetype)] = v
                model_means[s.model_name].append(v)

        def _sort_key(m: str) -> tuple[int, float, str]:
            is_sff = 0 if "SFF" in m.upper() else 1
            mean_v = float(np.mean(model_means[m])) if model_means[m] else 0.0
            return (is_sff, -mean_v, m)

        models = sorted(model_means.keys(), key=_sort_key)
        mat = np.full((len(models), len(present_archs)), np.nan, dtype=np.float64)
        for i, m in enumerate(models):
            for j, a in enumerate(present_archs):
                if (m, a) in lookup:
                    mat[i, j] = lookup[(m, a)]
        return models, present_archs, mat

    def _render_radar_chart(
        self,
        *,
        out_dir: Path,
        archetype_summaries: Sequence[RQ3ArchetypeSummary],
        metric_field: str,
        metric_title: str,
    ) -> Path | None:
        models, archs, mat = self._build_matrix(archetype_summaries, metric_field)
        if len(models) == 0 or len(archs) < 3:
            return None

        selected_indices: list[int] = []
        for idx, m in enumerate(models):
            if "SFF" in m.upper() or len(selected_indices) < 7:
                selected_indices.append(idx)

        n_axes = len(archs)
        angles = np.linspace(0, 2 * np.pi, n_axes, endpoint=False).tolist()
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(6.8, 6.2), subplot_kw={"polar": True}, dpi=150)
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(
            [_ARCHETYPE_LABELS.get(a, a.title()) for a in archs],
            fontsize=11,
            fontweight="bold",
        )
        ax.set_ylim(0.0, 1.05)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=8.5, color="#475569")
        ax.grid(color="#cbd5e1", linestyle="--", linewidth=0.8)

        base_color_idx = 0
        for idx in selected_indices:
            m = models[idx]
            vals = np.nan_to_num(mat[idx], nan=0.0).tolist()
            vals += vals[:1]
            style, is_sff = _resolve_model_style(m, base_color_idx)
            if not is_sff:
                base_color_idx += 1
            ax.plot(
                angles,
                vals,
                label=m,
                color=style["color"],
                linewidth=style["linewidth"],
                marker=style["marker"],
                markersize=style["markersize"],
                zorder=style["zorder"],
            )
            if is_sff:
                ax.fill(angles, vals, color=style["color"], alpha=0.12)

        ax.set_title(
            f"RQ3 Synthetic Archetype Profile — {metric_title}",
            fontsize=12.5,
            fontweight="bold",
            pad=18,
        )
        ax.legend(
            loc="upper right",
            bbox_to_anchor=(1.32, 1.12),
            frameon=True,
            fontsize=8.5,
        )
        fig.tight_layout()
        out_path = out_dir / f"rq3_radar_{metric_field}.png"
        fig.savefig(out_path, dpi=150, facecolor="white", bbox_inches="tight")
        plt.close(fig)
        return out_path

    def _render_grouped_bar(
        self,
        *,
        out_dir: Path,
        archetype_summaries: Sequence[RQ3ArchetypeSummary],
        metric_field: str,
        metric_title: str,
    ) -> Path | None:
        models, archs, mat = self._build_matrix(archetype_summaries, metric_field)
        if len(models) == 0 or len(archs) == 0:
            return None

        n_models = len(models)
        n_archs = len(archs)
        x = np.arange(n_archs)
        width = min(0.8 / max(n_models, 1), 0.16)

        fig, ax = plt.subplots(figsize=(max(8.5, n_archs * 2.2), 5.2), dpi=150)
        base_color_idx = 0
        for i, m in enumerate(models):
            offset = (i - (n_models - 1) / 2.0) * width
            style, is_sff = _resolve_model_style(m, base_color_idx)
            if not is_sff:
                base_color_idx += 1
            vals = np.nan_to_num(mat[i], nan=0.0)
            ax.bar(
                x + offset,
                vals,
                width=width * 0.92,
                label=m,
                color=style["color"],
                alpha=0.92 if is_sff else 0.78,
                edgecolor="#0f172a" if is_sff else "none",
                linewidth=0.8 if is_sff else 0.0,
                zorder=4 if is_sff else 2,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(
            [_ARCHETYPE_LABELS.get(a, a.title()) for a in archs],
            fontsize=11,
            fontweight="bold",
        )
        ax.set_ylabel(metric_title, fontsize=11, fontweight="bold")
        ax.set_ylim(0.0, 1.08)
        ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
        ax.set_title(
            f"RQ3 Detection {metric_title} Across Synthetic Outlier Archetypes",
            fontsize=12.5,
            fontweight="bold",
        )
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.13),
            ncol=min(5, max(2, n_models)),
            fontsize=8.5,
            frameon=False,
        )
        fig.tight_layout()
        out_path = out_dir / f"rq3_grouped_bar_{metric_field}.png"
        fig.savefig(out_path, dpi=150, facecolor="white", bbox_inches="tight")
        plt.close(fig)
        return out_path

    def _render_heatmap(
        self,
        *,
        out_dir: Path,
        archetype_summaries: Sequence[RQ3ArchetypeSummary],
        metric_field: str,
        metric_title: str,
    ) -> Path | None:
        models, archs, mat = self._build_matrix(archetype_summaries, metric_field)
        if len(models) == 0 or len(archs) == 0:
            return None

        fig_h = max(4.0, 0.45 * len(models) + 1.8)
        fig, ax = plt.subplots(figsize=(6.8, fig_h), dpi=150)
        im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=1.0)

        ax.set_xticks(np.arange(len(archs)))
        ax.set_xticklabels(
            [_ARCHETYPE_LABELS.get(a, a.title()) for a in archs],
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_yticks(np.arange(len(models)))
        ax.set_yticklabels(models, fontsize=9.5)
        for tick_lbl in ax.get_yticklabels():
            if "SFF" in tick_lbl.get_text().upper():
                tick_lbl.set_fontweight("bold")
                tick_lbl.set_color("#15803d")

        for i in range(len(models)):
            for j in range(len(archs)):
                val = mat[i, j]
                txt = f"{val:.3f}" if np.isfinite(val) else "—"
                text_color = "white" if (np.isfinite(val) and val > 0.62) else "#0f172a"
                ax.text(j, i, txt, ha="center", va="center", color=text_color, fontsize=8.5)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(metric_title, fontsize=10)
        ax.set_title(
            f"RQ3 {metric_title} Heatmap (Models × Synthetic Archetypes)",
            fontsize=12,
            fontweight="bold",
            pad=10,
        )
        fig.tight_layout()
        out_path = out_dir / f"rq3_heatmap_{metric_field}.png"
        fig.savefig(out_path, dpi=150, facecolor="white", bbox_inches="tight")
        plt.close(fig)
        return out_path

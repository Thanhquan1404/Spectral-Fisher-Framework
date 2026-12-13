"""Headless Matplotlib renderer exporting RQ2 degradation curves, heatmaps, and high-stress CD diagrams."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
import math
from pathlib import Path
from typing import Any
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D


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

# Visual styles matching SFF (default) + Top 3 baselines
HIGHLIGHT_STYLES: list[dict[str, object]] = [
    # 0: Default SFF model
    {
        "color": "#1E78D6",
        "marker": "o",
        "linewidth": 2.5,
        "markersize": 6.2,
        "zorder": 10,
    },
    # 1: Rank 1 baseline
    {
        "color": "#E8681C",
        "marker": "s",
        "linewidth": 1.9,
        "markersize": 5.6,
        "zorder": 9,
    },
    # 2: Rank 2 baseline
    {
        "color": "#179E75",
        "marker": "^",
        "linewidth": 1.9,
        "markersize": 6.0,
        "zorder": 8,
    },
    # 3: Rank 3 baseline
    {
        "color": "#F0A518",
        "marker": "D",
        "linewidth": 1.9,
        "markersize": 5.4,
        "zorder": 7,
    },
]

GRAY_BASELINE_STYLE: dict[str, object] = {
    "color": "#B5B5B5",
    "linewidth": 1.05,
    "alpha": 0.85,
    "zorder": 2,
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

def _normalize_stressor_key(stressor: str) -> str:
    """Map stressor aliases to canonical keys."""
    key = stressor.strip().lower()
    if key in {"duplicate_features", "duplicated_anomalies", "duplication"}:
        return "duplication"
    return key


def _format_noise_tick(level: float, canonical_stressor: str) -> str:
    """Format categorical x-axis ticks cleanly (e.g., 0, 1, 5, 10, 25, 50 or 1..6)."""
    if canonical_stressor in {"irrelevant_features", "label_contamination"}:
        # Support both proportions (0.05) and percentages (5.0)
        pct = level * 100.0 if level <= 1.0 else level
        return f"{int(round(pct))}" if np.isclose(pct, round(pct)) else f"{pct:g}"
    return f"{int(round(level))}" if np.isclose(level, round(level)) else f"{level:g}"


def _select_highlighted_models(
    noise_summaries: Sequence[RQ2NoiseLevelSummary],
    *,
    sff_prefix: str = "SFF",
    top_k: int = 3,
    explicit_top_models: Sequence[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Return (highlighted_models_in_legend_order, remaining_baseline_models)."""
    all_models = sorted({s.model_name for s in noise_summaries})
    if not all_models:
        return [], []

    sff_models = [m for m in all_models if m.upper().startswith(sff_prefix.upper())]
    sff_model = sff_models[0] if sff_models else None

    if explicit_top_models is not None:
        chosen = [m for m in explicit_top_models if m in all_models and m != sff_model][:top_k]
    else:
        # Rank non-SFF models by balanced mean across AUCROC and AUCPR
        roc_scores: dict[str, list[float]] = defaultdict(list)
        pr_scores: dict[str, list[float]] = defaultdict(list)
        for s in noise_summaries:
            if s.model_name == sff_model:
                continue
            if s.aucroc_mean is not None and np.isfinite(s.aucroc_mean):
                roc_scores[s.model_name].append(float(s.aucroc_mean))
            if s.aucpr_mean is not None and np.isfinite(s.aucpr_mean):
                pr_scores[s.model_name].append(float(s.aucpr_mean))

        candidates = [m for m in all_models if m != sff_model]

        def _composite_score(model: str) -> float:
            parts: list[float] = []
            if roc_scores[model]:
                parts.append(float(np.mean(roc_scores[model])))
            if pr_scores[model]:
                parts.append(float(np.mean(pr_scores[model])))
            return float(np.mean(parts)) if parts else -np.inf

        chosen = sorted(candidates, key=_composite_score, reverse=True)[:top_k]

    highlighted: list[str] = ([sff_model] if sff_model else []) + chosen
    highlighted_set = set(highlighted)
    others = [m for m in all_models if m not in highlighted_set]
    return highlighted, others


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

        # 1. Unified degradation curve grid (SFF + top-3 baselines)
        grid_path = self._render_degradation_curve(
            out_dir=out_dir,
            noise_summaries=noise_summaries,
        )
        if grid_path:
            rendered["rq2_degradation_grid"] = str(grid_path)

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
        noise_summaries: Sequence[RQ2NoiseLevelSummary],
        stressor_order: Sequence[str] = (
            "irrelevant_features",
            "label_contamination",
            "duplication",
        ),
        metrics: Sequence[tuple[str, str]] = (
            ("aucroc", "Mean AUCROC"),
            ("aucpr", "Mean AUCPR"),
        ),
        sff_prefix: str = "SFF",
        top_k: int = 3,
        explicit_top_models: Sequence[str] | None = None,
        filename: str = "rq2_degradation_grid.png",
    ) -> Path | None:
        """Render a 2x3 degradation curve grid highlighting SFF + top-3 baselines over gray baselines."""
        if not noise_summaries:
            return None

        highlighted_models, other_models = _select_highlighted_models(
            noise_summaries,
            sff_prefix=sff_prefix,
            top_k=top_k,
            explicit_top_models=explicit_top_models,
        )
        if not highlighted_models and not other_models:
            return None

        # Group records by (canonical_stressor, model_name)
        grouped: dict[tuple[str, str], list[RQ2NoiseLevelSummary]] = defaultdict(list)
        for s in noise_summaries:
            c_stressor = _normalize_stressor_key(s.stressor)
            grouped[(c_stressor, s.model_name)].append(s)

        canonical_cols = [_normalize_stressor_key(st) for st in stressor_order]
        n_rows = len(metrics)
        n_cols = len(canonical_cols)

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(13.2, 7.6),
            dpi=DPI,
            sharex="col",
            sharey=False,
        )
        axes_grid = np.atleast_2d(axes)

        x_label_map = {
            "irrelevant_features": "Irrelevant features (%)",
            "label_contamination": "Label contamination (%)",
            "duplication": "Duplication factor",
        }

        for col_idx, c_stressor in enumerate(canonical_cols):
            # Discover sorted categorical noise levels for this stressor column
            col_levels = sorted(
                {
                    s.noise_level
                    for (st, _), items in grouped.items()
                    if st == c_stressor
                    for s in items
                }
            )
            if not col_levels:
                for row_idx in range(n_rows):
                    axes_grid[row_idx, col_idx].set_visible(False)
                continue

            level_to_x = {lvl: idx for idx, lvl in enumerate(col_levels)}

            for row_idx, (metric_field, metric_ylabel) in enumerate(metrics):
                ax = axes_grid[row_idx, col_idx]
                all_y_vals: list[float] = []

                def _extract_xy(model: str) -> tuple[np.ndarray, np.ndarray] | None:
                    items = sorted(
                        grouped.get((c_stressor, model), []),
                        key=lambda item: item.noise_level,
                    )
                    pts: list[tuple[int, float]] = []
                    for item in items:
                        if metric_field == "aucroc":
                            val = item.aucroc_mean
                        elif metric_field == "aucpr":
                            val = item.aucpr_mean
                        else:
                            val = item.f1_mean
                        if val is not None and np.isfinite(val):
                            pts.append((level_to_x[item.noise_level], float(val)))
                    if not pts:
                        return None
                    xs = np.array([p[0] for p in pts], dtype=float)
                    ys = np.array([p[1] for p in pts], dtype=float)
                    all_y_vals.extend(ys.tolist())
                    return xs, ys

                # 1. Plot unhighlighted baselines first in subtle neutral gray
                for model in other_models:
                    xy = _extract_xy(model)
                    if xy is None:
                        continue
                    xs, ys = xy
                    ax.plot(
                        xs,
                        ys,
                        color=GRAY_BASELINE_STYLE["color"],
                        linewidth=GRAY_BASELINE_STYLE["linewidth"],
                        alpha=GRAY_BASELINE_STYLE["alpha"],
                        zorder=GRAY_BASELINE_STYLE["zorder"],
                    )

                # 2. Plot SFF + Top 3 in reverse order so SFF stays visually on top
                for rank_idx in range(len(highlighted_models) - 1, -1, -1):
                    model = highlighted_models[rank_idx]
                    xy = _extract_xy(model)
                    if xy is None:
                        continue
                    xs, ys = xy
                    style = HIGHLIGHT_STYLES[min(rank_idx, len(HIGHLIGHT_STYLES) - 1)]
                    ax.plot(
                        xs,
                        ys,
                        color=style["color"],
                        linewidth=style["linewidth"],
                        marker=style["marker"],
                        markersize=style["markersize"],
                        markeredgecolor="white",
                        markeredgewidth=0.9,
                        zorder=style["zorder"],
                    )

                # Categorical X-axis formatting
                ax.set_xticks(range(len(col_levels)))
                ax.set_xlim(-0.35, len(col_levels) - 0.65)
                if row_idx == n_rows - 1:
                    ax.set_xticklabels(
                        [_format_noise_tick(lvl, c_stressor) for lvl in col_levels],
                        fontsize=10,
                        color="#333333",
                    )
                    ax.set_xlabel(
                        x_label_map.get(c_stressor, c_stressor.replace("_", " ").title()),
                        fontsize=11,
                        color="#222222",
                        labelpad=6,
                    )
                else:
                    ax.tick_params(axis="x", labelbottom=False)

                # Dynamic Y-axis bounds with clean tick spacing
                if all_y_vals:
                    y_min, y_max = min(all_y_vals), max(all_y_vals)
                    span = max(y_max - y_min, 0.04)
                    pad = span * 0.07
                    ax.set_ylim(max(0.0, y_min - pad), min(1.0, y_max + pad))
                    ax.yaxis.set_major_locator(
                        mticker.MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10])
                    )

                ax.tick_params(axis="y", labelsize=10, colors="#333333")
                if col_idx == 0:
                    ax.set_ylabel(metric_ylabel, fontsize=11, color="#222222", labelpad=6)

                # Clean publication spines & horizontal-only gridlines
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.spines["left"].set_color("#555555")
                ax.spines["bottom"].set_color("#555555")
                ax.spines["left"].set_linewidth(0.85)
                ax.spines["bottom"].set_linewidth(0.85)
                ax.yaxis.grid(True, linestyle="-", linewidth=0.6, alpha=0.25, color="#888888")
                ax.xaxis.grid(False)

        # Build unified top legend matching SFF + Top 3 + "Other N baselines"
        legend_handles: list[Line2D] = []
        for idx, model in enumerate(highlighted_models):
            style = HIGHLIGHT_STYLES[min(idx, len(HIGHLIGHT_STYLES) - 1)]
            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=style["color"],
                    linewidth=style["linewidth"],
                    marker=style["marker"],
                    markersize=style["markersize"] + 0.6,
                    markeredgecolor="white",
                    markeredgewidth=0.9,
                    label=model,
                )
            )

        if other_models:
            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=GRAY_BASELINE_STYLE["color"],
                    linewidth=1.2,
                    label=f"Other {len(other_models)} baselines",
                )
            )

        fig.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.995),
            ncol=len(legend_handles),
            frameon=False,
            fontsize=10.5,
            handlelength=2.4,
            columnspacing=1.8,
        )

        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
        out_dir.mkdir(parents=True, exist_ok=True)
        save_path = out_dir / filename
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


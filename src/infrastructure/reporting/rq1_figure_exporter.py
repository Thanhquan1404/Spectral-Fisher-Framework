"""Headless Matplotlib renderer exporting RQ1 CD diagrams & boxplots to statistic/figures/."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
import math
import shutil
from dataclasses import dataclass
from matplotlib.patches import Rectangle


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.domain.entities.experiment_results import (
    DatasetModelSummary,
    RQ2NoiseLevelSummary,
    RQ3ArchetypeSummary,
    StatisticalTestReport,
)

@dataclass(frozen=True)
class MetricSpec:
    field: str      # attribute name on DatasetModelSummary
    title: str      # figure title
    suffix: str     # file-name suffix

METRICS: tuple[MetricSpec, ...] = (
    MetricSpec("aucpr_mean", "AUCPR", "aucpr"),
    MetricSpec("aucroc_mean", "AUCROC", "aucroc"),
    MetricSpec("f1_mean", "F1", "f1"),
)

COLOR_HIGHLIGHT = "#0ee90e"
COLOR_DEFAULT = "#94a3b8"
COLOR_TEXT = "#0f172a"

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

def _collect(
    summaries: Sequence[DatasetModelSummary], field: str
) -> dict[str, np.ndarray]:
    """model_name -> array of valid (non-None, finite) values for `field`."""
    buckets: dict[str, list[float]] = defaultdict(list)
    for row in summaries:
        v = getattr(row, field)
        if v is not None and np.isfinite(v):
            buckets[row.model_name].append(float(v))
    return {m: np.asarray(v) for m, v in buckets.items() if v}

def _box_stats(values: np.ndarray) -> dict[str, float | np.ndarray]:
    q1, med, q3 = np.percentile(values, [25, 50, 75])
    iqr = q3 - q1
    lo_fence, hi_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    inside = values[(values >= lo_fence) & (values <= hi_fence)]
    return {
        "q1": q1, "med": med, "q3": q3,
        "whisk_lo": inside.min(), "whisk_hi": inside.max(),
        "mean": values.mean(),
        "fliers": values[(values < lo_fence) | (values > hi_fence)],
    }

def _draw_one(
    ax: plt.Axes, y: float, values: np.ndarray, color: str,
    rng: np.random.Generator, box_h: float = 0.52,
) -> None:
    s = _box_stats(values)
    ec = COLOR_TEXT

    # whiskers
    ax.plot([s["whisk_lo"], s["q1"]], [y, y], color=ec, lw=1.0, zorder=2)
    ax.plot([s["q3"], s["whisk_hi"]], [y, y], color=ec, lw=1.0, zorder=2)
    for x in (s["whisk_lo"], s["whisk_hi"]):
        ax.plot([x, x], [y - box_h / 4, y + box_h / 4], color=ec, lw=1.0, zorder=2)

    # IQR box
    ax.add_patch(Rectangle((s["q1"], y - box_h / 2), s["q3"] - s["q1"], box_h,
                           facecolor=color, edgecolor=ec, lw=1.0, alpha=0.55, zorder=3))

    # Vertical line inside box now represents the MEAN (was median)
    ax.plot([s["mean"]] * 2, [y - box_h / 2, y + box_h / 2], color=ec, lw=2.0, zorder=4)


class MatplotlibRQ1FigureExporter:
    """Implements ReportingPort generating PNG statistical figures under statistic/figures/."""

    def render_rq1_figures(
        self,
        *,
        figures_dir: str,
        total_summaries: Sequence[DatasetModelSummary],
        statistical_reports: Sequence[StatisticalTestReport],
    ) -> dict[str, str]:
        out_dir = Path(figures_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        saved: dict[str, str] = {}

        for report in statistical_reports:
            if len(report.avg_ranks) >= 2:
                fig_path = out_dir / f"cd_diagram_{report.metric}.png"
                self._plot_cd_diagram(fig_path, report)
                saved[f"figure_cd_{report.metric}"] = str(fig_path)

        if total_summaries:
            cmp_path = out_dir
            self._plot_score_boxplot(cmp_path, total_summaries)
            saved["figure_models_score_comparison"] = str(cmp_path)
            primary_score = out_dir / "rq1_score_aucpr.png"
            if primary_score.is_file():
                cmp_file = out_dir / "models_score_comparison.png"
                shutil.copy2(primary_score, cmp_file)
                saved["figure_models_score_comparison"] = str(cmp_file)

        return saved

    def _plot_cd_diagram(self, output_path: Path, report: StatisticalTestReport) -> None:
        items = sorted(report.avg_ranks.items(), key=lambda kv: kv[1])   # best -> worst
        if not items:
            raise ValueError("report.avg_ranks is empty")
        names = [n for n, _ in items]
        ranks = [r for _, r in items]
        k = len(items)
    
        # best half on the right, worst half on the left
        n_right = math.ceil(k / 2)
        right = list(zip(names[:n_right], ranks[:n_right]))             # best at top
        left = list(zip(names[n_right:], ranks[n_right:]))[::-1]        # worst at top
    
        font_px = FONT_PT * DPI / 72.0
        pitch = font_px + ROW_GAP_PX
    
        # ---------- measure text so the canvas fits exactly ----------
        fig = plt.figure(dpi=DPI)
        renderer = fig.canvas.get_renderer()
    
        def text_w(s: str, **kw) -> float:
            t = fig.text(0, 0, s, fontsize=FONT_PT, **kw)
            w = t.get_window_extent(renderer).width
            t.remove()
            return w
    
        right_lbls = [f"{r:.4f}  {n}" for n, r in right]
        left_lbls = [f"{n}  {r:.4f}" for n, r in left]
        right_w = max((text_w(s) for s in right_lbls), default=0)
        left_w = max((text_w(s) for s in left_lbls), default=0)
    
        p_str = f" | Friedman p={report.friedman_p:.2e}" if report.friedman_p is not None else ""
        title = f"Critical Difference Diagram for {str(report.metric).upper()} (N={report.n_datasets}{p_str})"
        title_w = text_w(title)
    
        # ---------- horizontal layout ----------
        lo = math.floor(min(ranks))
        hi = math.ceil(max(ranks))
        if hi == lo:
            hi = lo + 1
        axis_w = max(MIN_AXIS_PX, (hi - lo) * UNIT_PX)
        unit = axis_w / (hi - lo)
    
        x_axis_left = OUTER_MARGIN_PX + left_w + LABEL_GAP_PX
        x_axis_right = x_axis_left + axis_w
        width = max(x_axis_right + LABEL_GAP_PX + right_w + OUTER_MARGIN_PX,
                    title_w + 2 * OUTER_MARGIN_PX)
    
        def X(rank: float) -> float:          # rank 'lo' on the right, 'hi' on the left
            return x_axis_right - (rank - lo) * unit
    
        # ---------- vertical layout ----------
        y_title = OUTER_MARGIN_PX
        y_cd = y_title + font_px + 28                       # CD reference bar
        y_axis = y_cd + font_px + 22                        # main axis (tick labels above it)
        cd = report.nemenyi_cd
        cliques = _maximal_cliques(ranks, cd) if cd is not None else []
        y_band_end = y_axis + 14 + max(len(cliques), 1) * CLIQUE_STEP_PX
        y_row0 = y_band_end + 28
        n_rows = max(len(right), len(left))
        height = y_row0 + (n_rows - 1) * pitch + font_px / 2 + OUTER_MARGIN_PX
    
        # ---------- canvas in pixel coordinates ----------
        fig.set_size_inches(width / DPI, height / DPI)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, width)
        ax.set_ylim(height, 0)                              # y grows downward, 1 unit = 1 px
        ax.axis("off")
    
        lw_axis, lw_line = _pt(1.8), _pt(1.2)
    
        # title
        ax.text(width / 2, y_title, title, ha="center", va="top",
                fontsize=12, fontweight="bold")
    
        # axis line + ticks (only over the real rank range)
        ax.plot([x_axis_left, x_axis_right], [y_axis, y_axis], "k-", lw=lw_axis, zorder=3)
        for t in range(lo, hi + 1):
            ax.plot([X(t)] * 2, [y_axis, y_axis - 6], "k-", lw=lw_line, zorder=3)
            ax.text(X(t), y_axis - 9, str(t), ha="center", va="bottom", fontsize=FONT_PT)
            
        # drop lines + labels
        def draw_side(group, side: str):
            for row, (name, rank) in enumerate(group):
                y = y_row0 + row * pitch
                x = X(rank)
                x_end = x_axis_right + LABEL_GAP_PX if side == "right" else x_axis_left - LABEL_GAP_PX
                ax.plot([x, x], [y_axis, y], "k-", lw=lw_line, zorder=1)
                ax.plot([x, x_end], [y, y], "k-", lw=lw_line, zorder=1)
                if side == "right":
                    ax.text(x_end + TEXT_PAD_PX, y, f"{rank:.2f}  {name}",
                            ha="left", va="center", fontsize=FONT_PT)
                else:
                    ax.text(x_end - TEXT_PAD_PX, y, f"{name}  {rank:.2f}",
                            ha="right", va="center", fontsize=FONT_PT)
    
        draw_side(right, "right")
        draw_side(left, "left")
    
        # clique bars (models not significantly different)
        for idx, (a, b) in enumerate(cliques):
            y = y_axis + 14 + idx * CLIQUE_STEP_PX
            ax.plot([X(a) + 2, X(b) - 2], [y, y], color="black",
                    lw=_pt(CLIQUE_THICK_PX), solid_capstyle="butt", zorder=4)
    
        fig.savefig(output_path, dpi=DPI, facecolor="white")   # no bbox_inches: size is already exact
        plt.close(fig)
        print(f"Plot successfully saved to: {output_path}")

    def _plot_score_boxplot(
        self, output_path: Path, total_summaries: Sequence[DatasetModelSummary],
        prefix: str = "rq1_score",
        highlight_model: str | None = "SFF_OD",
        metrics: Sequence[MetricSpec] = METRICS,
        dpi: int = 160,
        seed: int = 0,
    ) -> None:
        """Write one standalone figure per metric. Returns {suffix: file path}."""
        written: dict[str, Path] = {}
    
        for spec in metrics:
            data = _collect(total_summaries, spec.field)
            if not data:
                print(f"[skip] no valid values for {spec.field}")
                continue
    
            # rank models by median, best on top
            order = sorted(data, key=lambda m: float(np.mean(data[m])), reverse=True)
            n = len(order)
    
            fig_h = max(3.2, 0.48 * n + 1.8)
            fig, ax = plt.subplots(figsize=(8.0, fig_h), dpi=dpi)
            rng = np.random.default_rng(seed)
    
            for i, model in enumerate(order):
                color = COLOR_HIGHLIGHT if model == highlight_model else COLOR_DEFAULT
                _draw_one(ax, float(i), data[model], color, rng)
                ax.text(1.03, i, f"{np.mean(data[model]):.2f}", transform=ax.get_yaxis_transform(),
                        va="center", ha="left", fontsize=8.5, color=COLOR_TEXT)
    
            ax.set_yticks(range(n))
            ax.set_yticklabels(order, fontsize=9.5)
            for lbl in ax.get_yticklabels():
                if lbl.get_text() == highlight_model:
                    lbl.set_fontweight("bold")
            ax.set_ylim(n - 0.4, -0.7)                 # best model at the top
            ax.set_xlim(-0.02, 1.05)
            ax.set_xlabel(f"{spec.title}", fontsize=9.5)
            
            # Title centralized
            ax.set_title(f"RQ1 — {spec.title} distribution across datasets", fontsize=12,
                            fontweight="bold", loc="center", pad=22)
            
            ax.text(1.03, -0.045, "mean", transform=ax.transAxes, fontsize=8.5,
                    color="#475569", ha="left", va="bottom")
            
            ax.grid(axis="x", linestyle=":", alpha=0.5, zorder=0)
            ax.set_axisbelow(True)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.tick_params(axis="y", length=0)
    
            out = output_path / f"{prefix}_{spec.suffix}.png"
            fig.savefig(out, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            written[spec.suffix] = out
            print(f"Saved: {out}")

    def render_rq2_figures(
        self,
        *,
        figures_dir: str,
        stressor_name: str,
        noise_summaries: Sequence[Any],
        statistical_reports: Sequence[Any],
    ) -> dict[str, str]:
        return {}

    def render_rq3_figures(
        self,
        *,
        figures_dir: str,
        archetype_summaries: Sequence[RQ3ArchetypeSummary],
        statistical_reports_by_archetype: dict[str, Sequence[StatisticalTestReport]],
    ) -> dict[str, str]:
        return {}
        

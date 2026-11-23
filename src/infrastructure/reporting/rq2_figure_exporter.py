"""Headless Matplotlib renderer exporting RQ2 degradation curves and high-stress CD diagrams."""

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

DPI = 150


class MatplotlibRQ2FigureExporter(ReportingPort):
    """Generates publication-quality RQ2 degradation curves and high-stress CD diagrams."""

    def render_rq1_figures(
        self,
        *,
        figures_dir: str,
        total_summaries: Sequence[DatasetModelSummary],
        statistical_reports: Sequence[StatisticalTestReport],
    ) -> dict[str, str]:
        # RQ1 delegated to MatplotlibRQ1FigureExporter
        return {}

    def render_rq2_figures(
        self,
        *,
        figures_dir: str,
        stressor_name: str,
        noise_summaries: Sequence[RQ2NoiseLevelSummary],
        statistical_reports: Sequence[StatisticalTestReport],
    ) -> dict[str, str]:
        """Render RQ2 degradation curves and high-stress CD diagrams into figures_dir."""
        out_dir = Path(figures_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rendered: dict[str, str] = {}

        # 1. AUCROC degradation line curve
        roc_path = self._render_degradation_curve(
            out_dir=out_dir,
            stressor_name=stressor_name,
            noise_summaries=noise_summaries,
            metric_field="aucroc",
            metric_title="AUCROC",
        )
        if roc_path:
            rendered[f"{stressor_name}_aucroc_degradation"] = str(roc_path)

        # 2. AUCPR degradation line curve
        pr_path = self._render_degradation_curve(
            out_dir=out_dir,
            stressor_name=stressor_name,
            noise_summaries=noise_summaries,
            metric_field="aucpr",
            metric_title="AUCPR",
        )
        if pr_path:
            rendered[f"{stressor_name}_aucpr_degradation"] = str(pr_path)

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
        # Group points by model
        by_model: dict[str, list[RQ2NoiseLevelSummary]] = defaultdict(list)
        for s in noise_summaries:
            by_model[s.model_name].append(s)

        if not by_model:
            return None

        fig, ax = plt.subplots(figsize=(8.0, 5.5), dpi=DPI)

        color_idx = 0
        all_x: set[float] = set()

        for model_name, items in sorted(by_model.items()):
            sorted_items = sorted(items, key=lambda x: x.noise_level)
            x_vals = [s.noise_level for s in sorted_items]
            all_x.update(x_vals)

            if metric_field == "aucroc":
                y_means = [s.aucroc_mean for s in sorted_items]
                y_stds = [s.aucroc_std or 0.0 for s in sorted_items]
            else:
                y_means = [s.aucpr_mean for s in sorted_items]
                y_stds = [s.aucpr_std or 0.0 for s in sorted_items]

            valid_pts = [
                (x, y, std)
                for x, y, std in zip(x_vals, y_means, y_stds)
                if y is not None and np.isfinite(y)
            ]
            if not valid_pts:
                continue

            xs = np.array([p[0] for p in valid_pts])
            ys = np.array([p[1] for p in valid_pts])
            stds = np.array([p[2] for p in valid_pts])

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
            ax.fill_between(
                xs,
                np.clip(ys - stds, 0.0, 1.0),
                np.clip(ys + stds, 0.0, 1.0),
                color=style["color"],
                alpha=0.15 if is_sff else 0.06,
                zorder=style["zorder"] - 1,
            )

            if not is_sff:
                color_idx += 1

        # Axis formatting
        x_label_map = {
            "irrelevant_features": "Noise Ratio ρ (Irrelevant Features)",
            "duplicate_features": "Anomaly Duplication Factor t",
            "duplicated_anomalies": "Anomaly Duplication Factor t",
            "label_contamination": "Label Contamination Probability p",
        }
        ax.set_xlabel(x_label_map.get(stressor_name, "Stress Level"), fontsize=11, fontweight="bold")
        ax.set_ylabel(f"Mean {metric_title}", fontsize=11, fontweight="bold")
        clean_stressor_title = stressor_name.replace("_", " ").title()
        ax.set_title(
            f"RQ2 Robustness: {clean_stressor_title} vs. {metric_title}",
            fontsize=12,
            fontweight="bold",
            pad=12,
        )

        ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_ylim(0.0, 1.02)
        if all_x:
            ax.set_xticks(sorted(all_x))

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

    def _render_high_stress_cd(
        self,
        *,
        out_dir: Path,
        stressor_name: str,
        report: StatisticalTestReport,
    ) -> Path | None:
        ranks = report.avg_ranks
        cd = report.nemenyi_cd
        if not ranks or cd is None or len(ranks) < 2:
            return None

        sorted_ranks = sorted(ranks.items(), key=lambda x: x[1])
        model_names = [m for m, r in sorted_ranks]
        rank_vals = [r for m, r in sorted_ranks]

        k = len(model_names)
        fig_height = max(4.0, k * 0.35 + 2.0)
        fig, ax = plt.subplots(figsize=(7.5, fig_height), dpi=DPI)

        y_positions = np.arange(k)[::-1]

        for idx, (m, r) in enumerate(zip(model_names, rank_vals)):
            style, is_sff = _resolve_model_style(m, idx)
            bar_color = style["color"] if is_sff else "#64748b"
            ax.barh(
                y_positions[idx],
                r,
                height=0.55,
                color=bar_color,
                alpha=0.85 if is_sff else 0.65,
                edgecolor="none",
            )
            ax.text(
                r + 0.1,
                y_positions[idx],
                f"{r:.2f}",
                va="center",
                fontsize=9,
                fontweight="bold" if is_sff else "normal",
            )

        ax.set_yticks(y_positions)
        ax.set_yticklabels(model_names, fontsize=9.5)
        ax.set_xlabel("Average Rank across Datasets (Lower is Better)", fontsize=10.5, fontweight="bold")
        ax.set_title(
            f"High-Stress CD Ranking: {stressor_name} ({report.metric.upper()})\n"
            f"Nemenyi CD = {cd:.2f} (α=0.05, k={k})",
            fontsize=11,
            fontweight="bold",
            pad=10,
        )
        ax.grid(axis="x", linestyle="--", alpha=0.5)
        ax.set_xlim(0.0, max(rank_vals) + 1.5)

        plt.tight_layout()
        save_path = out_dir / f"high_stress_cd_{stressor_name}_{report.metric}.png"
        fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
        plt.close(fig)
        return save_path

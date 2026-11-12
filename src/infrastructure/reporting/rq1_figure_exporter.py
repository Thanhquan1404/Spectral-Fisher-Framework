"""Headless Matplotlib renderer exporting RQ1 CD diagrams & boxplots to statistic/figures/."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.domain.entities.experiment_results import DatasetModelSummary, StatisticalTestReport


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
            cmp_path = out_dir / "models_score_comparison.png"
            self._plot_score_boxplot(cmp_path, total_summaries)
            saved["figure_models_score_comparison"] = str(cmp_path)

        return saved

    def _plot_cd_diagram(self, output_path: Path, report: StatisticalTestReport) -> None:
        sorted_items = sorted(report.avg_ranks.items(), key=lambda kv: kv[1])
        models = [k for k, _ in sorted_items]
        ranks = [v for _, v in sorted_items]
        k = len(models)

        fig_height = max(3.2, 0.55 * k + 1.6)
        fig, ax = plt.subplots(figsize=(8.8, fig_height), dpi=160)
        y_positions = np.arange(k)[::-1]

        colors = ["#0284c7" if m == "SFF_OD" else "#64748b" for m in models]
        ax.hlines(y=y_positions, xmin=1.0, xmax=ranks, color="#cbd5e1", linestyle="--", linewidth=1.0)
        ax.scatter(ranks, y_positions, s=90, c=colors, zorder=3)

        for y_pos, model_name, r_val in zip(y_positions, models, ranks):
            ax.text(
                r_val + 0.08,
                y_pos,
                f"{r_val:.2f}",
                va="center",
                ha="left",
                fontsize=9,
                fontweight="bold" if model_name == "SFF_OD" else "normal",
                color="#0f172a",
            )

        if report.nemenyi_cd is not None and ranks:
            cd_val = report.nemenyi_cd
            y_cd = k - 0.15
            x_start = 1.0
            x_end = min(float(k), x_start + cd_val)
            ax.hlines(y=y_cd, xmin=x_start, xmax=x_end, color="#dc2626", linewidth=2.5)
            ax.plot([x_start, x_end], [y_cd, y_cd], "|", color="#dc2626", markersize=10)
            ax.text(
                (x_start + x_end) / 2.0,
                y_cd + 0.12,
                f"CD = {cd_val:.2f} (alpha={report.alpha})",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#b91c1c",
                fontweight="bold",
            )

        ax.set_yticks(y_positions)
        ax.set_yticklabels(models, fontsize=9.5)
        ax.set_xlim(0.8, max(float(k) + 0.8, 2.2))
        ax.set_ylim(-0.6, k + 0.45)
        ax.set_xlabel("Average Rank (Lower is Better)", fontsize=10)

        p_str = f" | Friedman p={report.friedman_p:.2e}" if report.friedman_p is not None else ""
        ax.set_title(
            f"RQ1 Average Ranks & Nemenyi CD — {report.metric.upper()} (N={report.n_datasets}{p_str})",
            fontsize=11,
            pad=10,
        )
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(output_path, bbox_inches="tight")
        plt.close(fig)

    def _plot_score_boxplot(
        self, output_path: Path, total_summaries: Sequence[DatasetModelSummary]
    ) -> None:
        panels = [("aucpr_mean", "AUCPR [0, 1]"), ("aucroc_mean", "AUCROC [0, 1]"), ("f1_mean", "F1 [0, 1]")]
        models_present = sorted({row.model_name for row in total_summaries})
        by_model: dict[str, list[DatasetModelSummary]] = defaultdict(list)
        for row in total_summaries:
            by_model[row.model_name].append(row)

        if "SFF_OD" in models_present:
            models_present = ["SFF_OD"] + [m for m in models_present if m != "SFF_OD"]

        fig, axes = plt.subplots(1, 3, figsize=(13.5, max(4.2, 0.35 * len(models_present) + 2.5)), dpi=160)
        for ax, (field_name, title) in zip(axes, panels):
            data_series = [
                [
                    float(getattr(item, field_name))
                    for item in by_model[m]
                    if getattr(item, field_name) is not None
                ]
                for m in models_present
            ]
            # Filter empty models cleanly
            non_empty = [(m, vals) for m, vals in zip(models_present, data_series) if vals]
            if non_empty:
                labels, vals_list = zip(*non_empty)
                bp = ax.boxplot(vals_list, tick_labels=labels, patch_artist=True, showmeans=True)
                for box_patch, lbl in zip(bp["boxes"], labels):
                    box_patch.set_facecolor("#38bdf8" if lbl == "SFF_OD" else "#cbd5e1")
                    box_patch.set_alpha(0.75)
                ax.tick_params(axis="x", rotation=40, labelsize=8.5)
            ax.set_ylim(-0.02, 1.05)
            ax.set_title(title, fontsize=10.5)
            ax.grid(axis="y", linestyle=":", alpha=0.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        fig.suptitle("RQ1 Cross-Dataset Score Distribution (Normalized [0, 1])", fontsize=12, y=1.02)
        fig.tight_layout()
        fig.savefig(output_path, bbox_inches="tight")
        plt.close(fig)

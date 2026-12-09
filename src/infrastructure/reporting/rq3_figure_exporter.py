"""Headless Matplotlib renderer exporting RQ3 Radar charts, Grouped Bars, Heatmaps, and CD diagrams."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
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
from src.infrastructure.reporting.rq2_figure_exporter import (
    _resolve_model_style,
    MatplotlibRQ2FigureExporter,
)

_ARCHETYPE_ORDER: tuple[str, ...] = ("global", "cluster", "local", "dependency")
_ARCHETYPE_LABELS: dict[str, str] = {
    "global": "Global",
    "cluster": "Cluster",
    "local": "Local",
    "dependency": "Dependency",
}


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
        """Render RQ3 radar charts, grouped bar charts, heatmaps, and per-archetype CD diagrams."""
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

        # Per-archetype Critical Difference diagrams (reusing RQ2's pixel-precise CD renderer)
        cd_helper = MatplotlibRQ2FigureExporter()
        for archetype, reports in statistical_reports_by_archetype.items():
            for report in reports:
                if report.avg_ranks and report.nemenyi_cd is not None:
                    cd_path = cd_helper._render_high_stress_cd(
                        out_dir=out_dir,
                        stressor_name=archetype,
                        report=report,
                    )
                    if cd_path:
                        target_cd = out_dir / f"rq3_cd_{archetype}_{report.metric}.png"
                        if cd_path != target_cd:
                            cd_path.replace(target_cd)
                        rendered[f"rq3_cd_{archetype}_{report.metric}"] = str(target_cd)

        return rendered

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

        # Sort models with SFF* first, then descending overall mean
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

        # Keep SFF* + top baselines (up to 7 lines total for readability)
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

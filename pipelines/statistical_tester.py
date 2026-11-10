"""
Tier 3 Statistical Hypothesis Testing and Academic Visualization Suite.

Implements Demšar (2006) protocol:
- Average Rankings per metric
- Friedman Test with Iman-Davenport correction (F_F)
- Nemenyi Post-Hoc Test & Critical Difference (CD) computation
- Wilcoxon Signed-Rank Test with Holm-Bonferroni correction (control vs baselines)
- Critical Difference (CD) diagram rendering
- Stability violin/box plots, Distance sensitivity curves, and Noise degradation plots
- Publication-ready LaTeX tables
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Studentized range critical values q_alpha / sqrt(2) for alpha = 0.05
# Index = k (number of algorithms)
NEMENYI_Q_ALPHA_005 = {
    2: 1.960,
    3: 2.343,
    4: 2.569,
    5: 2.728,
    6: 2.850,
    7: 2.949,
    8: 3.031,
    9: 3.102,
    10: 3.164,
}


class StatisticalTester:
    """Statistical evaluation and academic visualization engine."""

    @staticmethod
    def compute_ranks(matrix: pd.DataFrame, higher_is_better: bool = True) -> pd.DataFrame:
        """
        Rank algorithms per dataset (row).
        Best algorithm receives rank 1.0; worst receives rank k.
        """
        df = matrix.copy()
        if higher_is_better:
            # Ascending rank on negative values assigns rank 1 to highest
            return (-df).rank(axis=1, method="average")
        return df.rank(axis=1, method="average")

    @classmethod
    def compute_friedman_test(
        cls,
        matrix: pd.DataFrame,
        higher_is_better: bool = True
    ) -> Dict[str, Any]:
        """
        Conducts Friedman test with Iman-Davenport F_F correction.
        
        Args:
            matrix: Rows = Datasets, Columns = Models.
            higher_is_better: If True, higher metric values are ranked best (rank 1).
            
        Returns:
            Dictionary with average ranks, chi2_f, f_stat, p_value, and reject_null flag.
        """
        N, k = matrix.shape
        if N < 2 or k < 2:
            raise ValueError(f"Friedman test requires at least 2 datasets and 2 models (got {N}x{k})")

        rank_df = cls.compute_ranks(matrix, higher_is_better=higher_is_better)
        avg_ranks = rank_df.mean(axis=0).to_dict()

        # Friedman Chi-Square
        sum_r2 = sum(r ** 2 for r in avg_ranks.values())
        chi2_f = (12.0 * N / (k * (k + 1))) * (sum_r2 - (k * (k + 1) ** 2) / 4.0)

        # Iman-Davenport F_F statistic
        denominator = N * (k - 1) - chi2_f
        if abs(denominator) < 1e-12:
            f_stat = float("inf")
            p_val = 0.0
        else:
            f_stat = ((N - 1) * chi2_f) / denominator
            df1 = k - 1
            df2 = (k - 1) * (N - 1)
            p_val = float(stats.f.sf(f_stat, df1, df2))

        return {
            "n_datasets": N,
            "k_models": k,
            "average_ranks": avg_ranks,
            "chi2_f": float(chi2_f),
            "f_stat": float(f_stat),
            "df1": k - 1,
            "df2": (k - 1) * (N - 1),
            "p_value": p_val,
            "reject_null": p_val < 0.05,
        }

    @staticmethod
    def compute_nemenyi_cd(k: int, N: int, alpha: float = 0.05) -> float:
        """
        Computes the Critical Difference (CD) threshold for Nemenyi test.
        CD = q_alpha * sqrt(k * (k + 1) / (6 * N))
        """
        q_alpha = NEMENYI_Q_ALPHA_005.get(k)
        if q_alpha is None:
            # Fallback approximation for k > 10 using normal percentile
            q_alpha = stats.norm.ppf(1.0 - alpha / (2.0 * k))
        return float(q_alpha * np.sqrt((k * (k + 1)) / (6.0 * N)))

    @staticmethod
    def compute_wilcoxon_tests(
        matrix: pd.DataFrame,
        control_model: str = "SFF_OD",
        higher_is_better: bool = True
    ) -> pd.DataFrame:
        """
        Conducts pairwise Wilcoxon signed-rank tests of control_model vs each baseline.
        Applies Holm-Bonferroni family-wise error rate correction.
        """
        if control_model not in matrix.columns:
            raise ValueError(f"Control model '{control_model}' not found in matrix columns: {list(matrix.columns)}")

        baselines = [c for c in matrix.columns if c != control_model]
        results = []

        for b in baselines:
            diffs = matrix[control_model].to_numpy() - matrix[b].to_numpy()
            if not higher_is_better:
                diffs = -diffs

            wins = int(np.sum(diffs > 0))
            losses = int(np.sum(diffs < 0))
            ties = int(np.sum(diffs == 0))

            non_zero = diffs[diffs != 0]
            if len(non_zero) < 3:
                # Not enough paired differences for asymptotic Wilcoxon
                p_val = 1.0
                w_plus = float(np.sum(non_zero > 0))
                w_minus = float(np.sum(non_zero < 0))
            else:
                try:
                    res = stats.wilcoxon(matrix[control_model], matrix[b], alternative="two-sided")
                    p_val = float(res.pvalue)
                    # Signed rank sum
                    ranks = stats.rankdata(np.abs(non_zero))
                    w_plus = float(np.sum(ranks[non_zero > 0]))
                    w_minus = float(np.sum(ranks[non_zero < 0]))
                except Exception:
                    p_val = 1.0
                    w_plus, w_minus = 0.0, 0.0

            results.append({
                "baseline": b,
                "win": wins,
                "loss": losses,
                "tie": ties,
                "w_plus": w_plus,
                "w_minus": w_minus,
                "raw_p_value": p_val,
            })

        df_res = pd.DataFrame(results)
        if df_res.empty:
            return df_res

        # Holm-Bonferroni correction
        df_res = df_res.sort_values(by="raw_p_value", ascending=True).reset_index(drop=True)
        m = len(df_res)
        adjusted_p = []
        for i, row in df_res.iterrows():
            multiplier = m - i
            adj_p = min(1.0, row["raw_p_value"] * multiplier)
            adjusted_p.append(adj_p)

        # Enforce monotonicity in Holm correction
        for i in range(1, m):
            adjusted_p[i] = max(adjusted_p[i], adjusted_p[i - 1])

        df_res["adj_p_value"] = adjusted_p
        df_res["significant"] = df_res["adj_p_value"] < 0.05
        return df_res

    # ==========================================
    # Visualizations
    # ==========================================

    @classmethod
    def plot_cd_diagram(
        cls,
        average_ranks: Dict[str, float],
        cd: float,
        output_path: str | Path,
        title: str = "Critical Difference (CD) Diagram (Nemenyi alpha=0.05)"
    ) -> None:
        """
        Renders an academic horizontal Critical Difference diagram.
        Groups of models whose rank differences are < CD are connected by horizontal clique bars.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        models = list(average_ranks.keys())
        ranks = list(average_ranks.values())
        k = len(models)

        # Sort by rank ascending (best rank 1 on left)
        sorted_pairs = sorted(zip(ranks, models), key=lambda x: x[0])
        sorted_ranks = [p[0] for p in sorted_pairs]
        sorted_models = [p[1] for p in sorted_pairs]

        fig, ax = plt.subplots(figsize=(9, 4.5), dpi=300)

        # Main axis from 1 to k
        ax.plot([1, k], [0, 0], color="black", lw=1.5)
        for i in range(1, k + 1):
            ax.plot([i, i], [-0.05, 0.05], color="black", lw=1.2)
            ax.text(i, 0.1, f"{i}", ha="center", va="bottom", fontsize=10, fontweight="bold")

        ax.text(1, 0.35, "◄ Better Rank", ha="left", va="bottom", fontsize=9, color="#2563eb", fontweight="semibold")
        ax.text(k, 0.35, "Worse Rank ►", ha="right", va="bottom", fontsize=9, color="#6b7280", fontweight="semibold")

        # CD Ruler bar on top
        cd_left = 1.0
        cd_right = min(float(k), cd_left + cd)
        ax.plot([cd_left, cd_right], [0.8, 0.8], color="#dc2626", lw=2.5)
        ax.plot([cd_left, cd_left], [0.75, 0.85], color="#dc2626", lw=2)
        ax.plot([cd_right, cd_right], [0.75, 0.85], color="#dc2626", lw=2)
        ax.text((cd_left + cd_right) / 2.0, 0.9, f"CD = {cd:.2f}", ha="center", va="bottom",
                fontsize=9.5, color="#dc2626", fontweight="bold")

        # Plot model ticks and text
        y_text_offsets = [-0.3, -0.6, -0.9, -1.2, -1.5, -1.8]
        for idx, (r, name) in enumerate(zip(sorted_ranks, sorted_models)):
            y_pos = y_text_offsets[idx % len(y_text_offsets)]
            ax.plot([r, r], [0, y_pos * 0.4], color="#4b5563", lw=0.8, linestyle="--")
            ax.scatter([r], [0], color="#2563eb" if name == "SFF_OD" else "#4b5563", s=40, zorder=5)
            font_wt = "bold" if name == "SFF_OD" else "normal"
            ax.text(r, y_pos * 0.4 - 0.05, f"{name}\n({r:.2f})", ha="center", va="top",
                    fontsize=8.5, fontweight=font_wt)

        # Detect cliques: maximal subsets where max(rank) - min(rank) < CD
        cliques: List[Tuple[float, float, int]] = []
        for i in range(k):
            for j in range(i + 1, k):
                if sorted_ranks[j] - sorted_ranks[i] < cd:
                    cliques.append((sorted_ranks[i], sorted_ranks[j], j - i))

        # Filter to maximal cliques
        maximal_cliques = []
        for c in sorted(cliques, key=lambda x: -x[2]):
            c_start, c_end, _ = c
            is_sub = False
            for m_start, m_end in maximal_cliques:
                if c_start >= m_start and c_end <= m_end:
                    is_sub = True
                    break
            if not is_sub:
                maximal_cliques.append((c_start, c_end))

        # Draw clique lines below axis
        clique_y = -0.95
        for c_start, c_end in maximal_cliques:
            ax.plot([c_start, c_end], [clique_y, clique_y], color="#059669", lw=3.0, solid_capstyle="round")
            ax.text((c_start + c_end) / 2.0, clique_y - 0.08, "p > 0.05", ha="center", va="top",
                    fontsize=7.5, color="#059669")
            clique_y -= 0.15

        ax.set_ylim(-1.5, 1.2)
        ax.set_xlim(0.5, k + 0.5)
        ax.axis("off")
        ax.set_title(title, fontsize=12, fontweight="bold", pad=15)

        fig.tight_layout()
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        if output_path.suffix.lower() != ".pdf":
            fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)

    plot_critical_difference_diagram = plot_cd_diagram

    @classmethod
    def plot_stability_violins(
        cls,
        df_folds: pd.DataFrame,
        metric: str,
        output_path: str | Path,
        title: Optional[str] = None
    ) -> None:
        """
        Renders stability violin plots showing metric variance across folds/seeds per model.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if metric not in df_folds.columns:
            return

        models = list(df_folds["model"].unique())
        data_per_model = [df_folds[df_folds["model"] == m][metric].dropna().to_numpy() for m in models]

        fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
        parts = ax.violinplot(data_per_model, positions=range(len(models)), showmeans=True, showextrema=True)

        for pc in parts["bodies"]:
            pc.set_facecolor("#3b82f6")
            pc.set_edgecolor("#1d4ed8")
            pc.set_alpha(0.6)

        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, fontweight="semibold")
        ax.set_ylabel(metric.upper(), fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.set_title(title or f"Stability Distribution: {metric.upper()} Across Folds & Seeds",
                     fontsize=11, fontweight="bold")

        fig.tight_layout()
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    @classmethod
    def plot_distance_sensitivity_curves(
        cls,
        df_folds: pd.DataFrame,
        output_path: str | Path,
        title: str = "Empirical Detection Recall vs. Centroid Distance Band"
    ) -> None:
        """
        Plots recall across 4 relative distance bands:
        [5%, 15%], [15%, 30%], [30%, 60%], >60%.
        Highlights subtle near-anomaly detection performance.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        bands = [
            ("recall_near_5_15pct", "5% - 15%\n(Subtle Near)"),
            ("recall_near_15_30pct", "15% - 30%\n(Local Boundary)"),
            ("recall_medium_30_60pct", "30% - 60%\n(Intermediate)"),
            ("recall_far_60pct_plus", "> 60%\n(Far Outlier)"),
        ]

        band_cols = [b[0] for b in bands]
        band_labels = [b[1] for b in bands]

        fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
        models = list(df_folds["model"].unique())
        colors = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed"]

        for idx, model in enumerate(models):
            sub = df_folds[df_folds["model"] == model]
            means = [sub[col].dropna().mean() if col in sub.columns else 0.0 for col in band_cols]
            stds = [sub[col].dropna().std() if col in sub.columns else 0.0 for col in band_cols]

            c = colors[idx % len(colors)]
            lw = 2.5 if model == "SFF_OD" else 1.5
            marker = "o" if model == "SFF_OD" else "s"
            ax.plot(range(4), means, label=model, color=c, lw=lw, marker=marker)
            ax.fill_between(range(4), np.array(means) - np.array(stds), np.array(means) + np.array(stds),
                            color=c, alpha=0.15)

        ax.set_xticks(range(4))
        ax.set_xticklabels(band_labels, fontweight="semibold")
        ax.set_ylabel("Empirical Recall", fontweight="bold")
        ax.set_xlabel("Relative Distance from Normal Distribution Centroid (delta)", fontweight="bold")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="lower right", frameon=True)
        ax.set_title(title, fontsize=11, fontweight="bold")

        fig.tight_layout()
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    @classmethod
    def plot_noise_curves(
        cls,
        df_noise: pd.DataFrame,
        noise_type: str,
        metric: str,
        output_path: str | Path,
        title: Optional[str] = None
    ) -> None:
        """
        Plots metric degradation curves under noise sweeps (RQ2).
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        sub = df_noise[df_noise["noise_type"] == noise_type]
        if sub.empty or metric not in sub.columns:
            return

        fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
        models = list(sub["model"].unique())
        colors = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed"]

        for idx, model in enumerate(models):
            m_sub = sub[sub["model"] == model]
            grouped = m_sub.groupby("noise_value")[metric].agg(["mean", "std"]).reset_index()
            grouped = grouped.sort_values(by="noise_value")

            x = grouped["noise_value"].to_numpy()
            y_mean = grouped["mean"].to_numpy()
            y_std = grouped["std"].fillna(0.0).to_numpy()

            c = colors[idx % len(colors)]
            lw = 2.5 if model == "SFF_OD" else 1.5
            ax.plot(x, y_mean, label=model, color=c, lw=lw, marker="o")
            ax.fill_between(x, y_mean - y_std, y_mean + y_std, color=c, alpha=0.15)

        ax.set_xlabel(f"Noise Parameter: {noise_type}", fontweight="bold")
        ax.set_ylabel(metric.upper(), fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="best", frameon=True)
        ax.set_title(title or f"Robustness Sweep under {noise_type} ({metric.upper()})",
                     fontsize=11, fontweight="bold")

        fig.tight_layout()
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    @staticmethod
    def generate_latex_table(
        mean_matrix: pd.DataFrame,
        std_matrix: Optional[pd.DataFrame] = None,
        output_path: Optional[str | Path] = None,
        caption: str = "Benchmark Performance Comparison across Datasets",
        label: str = "tab:benchmark_results"
    ) -> str:
        """
        Generates an academic paper-ready LaTeX table with bold best and underlined second-best.
        """
        datasets = list(mean_matrix.index)
        models = list(mean_matrix.columns)

        lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{" + caption + "}",
            r"\label{" + label + "}",
            r"\resizebox{\textwidth}{!}{",
            r"\begin{tabular}{l" + "c" * len(models) + "}",
            r"\toprule",
            r"\textbf{Dataset} & " + " & ".join([f"\\textbf{{{m}}}" for m in models]) + r" \\",
            r"\midrule",
        ]

        for d in datasets:
            row_vals = mean_matrix.loc[d].to_numpy()
            sorted_indices = np.argsort(-row_vals)  # Highest first
            best_idx = sorted_indices[0] if len(sorted_indices) > 0 else -1
            second_idx = sorted_indices[1] if len(sorted_indices) > 1 else -1

            cells = [str(d)]
            for idx, m in enumerate(models):
                mean_v = mean_matrix.loc[d, m]
                std_v = std_matrix.loc[d, m] if (std_matrix is not None and d in std_matrix.index and m in std_matrix.columns) else None

                if pd.isna(mean_v):
                    cell_text = "-"
                elif std_v is not None and not pd.isna(std_v):
                    cell_text = f"{mean_v:.3f} $\\pm$ {std_v:.3f}"
                else:
                    cell_text = f"{mean_v:.3f}"

                if idx == best_idx:
                    cell_text = f"\\textbf{{{cell_text}}}"
                elif idx == second_idx:
                    cell_text = f"\\underline{{{cell_text}}}"

                cells.append(cell_text)

            lines.append(" & ".join(cells) + r" \\")

        lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"}",
            r"\end{table*}",
        ])

        latex_str = "\n".join(lines)
        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(latex_str, encoding="utf-8")

        return latex_str


# Convenience alias
StatisticalSuite = StatisticalTester


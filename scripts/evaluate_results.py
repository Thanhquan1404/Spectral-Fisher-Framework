"""
CLI Script for Statistical Hypothesis Testing and Academic Visualizations.

Computes Friedman tests, Nemenyi Critical Difference (CD) diagrams,
Holm-corrected Wilcoxon signed-rank tests, distance sensitivity curves,
and LaTeX summary tables.

Usage:
    python scripts/evaluate_results.py --rq RQ1_realworld --domain Classical --metric aucroc
"""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import pandas as pd

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipelines.statistical_tester import StatisticalTester


def evaluate_rq(
    results_dir: str | Path = "results",
    rq_name: str = "RQ1_realworld",
    domain: str | None = None,
    metric: str = "aucroc",
    control_model: str = "SFF_OD",
) -> None:
    results_root = Path(results_dir) / rq_name
    raw_dir = results_root / "raw_folds"
    
    if domain:
        out_dir = results_root / "statistical_analysis" / domain
    else:
        out_dir = results_root / "statistical_analysis"
    fig_dir = out_dir / "figures"

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f"============================================================")
    print(f" Evaluating Statistical Significance for: {rq_name}")
    print(f" Target Metric: {metric.upper()} | Control Model: {control_model}")
    if domain:
        print(f" Domain Filter: {domain}")
    print(f"============================================================")

    # 1. Load Tier 1 Fold Data
    if domain:
        fold_files = list((raw_dir / domain).glob("*_folds.csv"))
    else:
        fold_files = list(raw_dir.glob("**/*_folds.csv"))

    if not fold_files:
        print(f"[!] No raw fold CSV files found in {raw_dir}")
        return

    dfs = [pd.read_csv(f) for f in fold_files]
    df_all_folds = pd.concat(dfs, ignore_index=True)

    if domain and "domain" in df_all_folds.columns:
        df_all_folds = df_all_folds[df_all_folds["domain"] == domain]

    if metric not in df_all_folds.columns:
        print(f"[!] Metric '{metric}' not found in results columns: {list(df_all_folds.columns)}")
        return

    # Pivot matrix: Datasets x Models (Mean metric per dataset and model)
    pivot_matrix = df_all_folds.groupby(["dataset", "model"])[metric].mean().unstack()
    pivot_matrix = pivot_matrix.dropna()

    print(f"\n[+] Loaded Performance Matrix ({metric.upper()}):")
    print(pivot_matrix.round(4).to_string())

    # Generate LaTeX Summary Table
    latex_path = out_dir / f"benchmark_table_{metric}.tex"
    StatisticalTester.generate_latex_table(
        mean_matrix=pivot_matrix,
        output_path=latex_path,
        caption=f"Benchmark Performance Comparison ({metric.upper()})",
        label=f"tab:results_{metric}",
    )
    print(f"\n[✓] Generated LaTeX Table: {latex_path}")

    # Plot Stability Distributions
    violin_path = fig_dir / f"stability_violin_{metric}.png"
    StatisticalTester.plot_stability_violins(
        df_folds=df_all_folds,
        metric=metric,
        output_path=violin_path,
    )
    print(f"[✓] Saved Stability Violin Plot: {violin_path}")

    # Plot Centroid Distance Sensitivity Curves
    dist_curve_path = fig_dir / "distance_sensitivity_curves.png"
    StatisticalTester.plot_distance_sensitivity_curves(
        df_folds=df_all_folds,
        output_path=dist_curve_path,
    )
    print(f"[✓] Saved Centroid Distance Sensitivity Curve: {dist_curve_path}")

    # Non-parametric tests require at least 2 datasets and 2 models
    if pivot_matrix.shape[0] < 2 or pivot_matrix.shape[1] < 2:
        print(f"\n[i] Note: Multi-dataset hypothesis tests (Friedman / Nemenyi CD) require >= 2 datasets.")
        print(f"    Current run evaluated {pivot_matrix.shape[0]} dataset(s). Run across 2+ datasets to generate CD diagram.")
        return

    # 2. Friedman Test & Average Ranks
    friedman_res = StatisticalTester.compute_friedman_test(pivot_matrix, higher_is_better=True)
    avg_ranks = friedman_res["average_ranks"]
    k = friedman_res["k_models"]
    N = friedman_res["n_datasets"]

    print("\n--- Average Rankings (Rank 1 = Best) ---")
    for m_name, r in sorted(avg_ranks.items(), key=lambda x: x[1]):
        print(f"  {m_name:15s}: {r:.2f}")

    print(f"\n--- Friedman Test ---")
    print(f"  Chi-Square (F)     : {friedman_res['chi2_f']:.4f}")
    print(f"  Iman-Davenport (FF): {friedman_res['f_stat']:.4f}")
    print(f"  p-value            : {friedman_res['p_value']:.4e}")
    print(f"  H0 Rejected (a=0.05): {friedman_res['reject_null']}")

    # Save Friedman JSON
    friedman_path = out_dir / f"friedman_test_{metric}.json"
    with open(friedman_path, "w", encoding="utf-8") as f:
        json.dump(friedman_res, f, indent=2)
    print(f"[✓] Saved Friedman Results: {friedman_path}")

    # 3. Nemenyi Critical Difference (CD)
    cd_val = StatisticalTester.compute_nemenyi_cd(k=k, N=N, alpha=0.05)
    print(f"\n--- Nemenyi Post-Hoc Test ---")
    print(f"  Critical Difference (CD): {cd_val:.4f} (alpha = 0.05)")

    cd_fig_path = fig_dir / f"nemenyi_cd_diagram_{metric}.png"
    StatisticalTester.plot_critical_difference_diagram(
        average_ranks=avg_ranks,
        cd=cd_val,
        output_path=cd_fig_path,
        title=f"Nemenyi Critical Difference Diagram ({metric.upper()})",
    )
    print(f"[✓] Saved Critical Difference Diagram: {cd_fig_path}")

    # 4. Pairwise Wilcoxon Signed-Rank Tests (Control vs Baselines)
    if control_model in pivot_matrix.columns and pivot_matrix.shape[1] > 1:
        wilcoxon_df = StatisticalTester.compute_wilcoxon_tests(
            matrix=pivot_matrix,
            control_model=control_model,
            higher_is_better=True,
        )
        wilcoxon_path = out_dir / f"wilcoxon_tests_{metric}.csv"
        wilcoxon_df.to_csv(wilcoxon_path, index=False)
        print(f"\n--- Pairwise Wilcoxon Tests ({control_model} vs Baselines) ---")
        print(wilcoxon_df.to_string(index=False))
        print(f"[✓] Saved Wilcoxon Tests: {wilcoxon_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate statistical significance for SFF-OD benchmarks.")
    parser.add_argument("--results_dir", type=str, default="results", help="Root results directory")
    parser.add_argument("--rq", type=str, default="RQ1_realworld", help="Research question scope")
    parser.add_argument("--domain", type=str, default=None, help="Domain filter (e.g. Classical, CV_by_Res18)")
    parser.add_argument("--metric", type=str, default="aucroc", help="Evaluation metric to analyze")
    parser.add_argument("--control", type=str, default="SFF_OD", help="Control model for Wilcoxon tests")
    args = parser.parse_args()

    evaluate_rq(
        results_dir=args.results_dir,
        rq_name=args.rq,
        domain=args.domain,
        metric=args.metric,
        control_model=args.control,
    )


if __name__ == "__main__":
    main()

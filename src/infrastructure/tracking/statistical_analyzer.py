"""Non-parametric statistical test analyzer implementing Domain StatisticalTestPort."""

from __future__ import annotations

from collections.abc import Sequence

from src.domain.entities.experiment_results import (
    DatasetModelSummary,
    PairwiseStatComparison,
    StatisticalTestReport,
)
from src.shared_helpers.stats_math import (
    compute_average_ranks,
    compute_friedman_test,
    compute_holm_wilcoxon,
    compute_nemenyi_cd,
    extract_complete_matrix,
)

_METRIC_ALIASES: dict[str, tuple[str, str]] = {
    "roc_auc": ("aucroc", "aucroc_mean"),
    "aucroc": ("aucroc", "aucroc_mean"),
    "pr_auc": ("aucpr", "aucpr_mean"),
    "aucpr": ("aucpr", "aucpr_mean"),
    "accuracy": ("accuracy", "accuracy_mean"),
    "mcc": ("mcc", "mcc_mean"),
    "f1": ("f1", "f1_mean"),
    "precision": ("precision", "precision_mean"),
    "recall": ("recall", "recall_mean"),
}


class ScipyStatisticalAnalyzer:
    """Computes Friedman, Nemenyi CD, average ranks, and Holm-Wilcoxon comparisons."""

    def analyze(
        self,
        dataset_summaries: Sequence[DatasetModelSummary],
        *,
        reference_model: str = "SFF_OD",
        metrics: Sequence[str] = ("aucpr", "aucroc", "f1"),
        alpha: float = 0.05,
        tests: Sequence[str] = ("friedman", "nemenyi", "wilcoxon"),
    ) -> tuple[StatisticalTestReport, ...]:
        reports: list[StatisticalTestReport] = []
        seen_metrics: set[str] = set()
        normalized_tests = {t.lower() for t in tests}

        for metric in metrics:
            canonical, field_name = _METRIC_ALIASES.get(metric, (metric, f"{metric}_mean"))
            if canonical in seen_metrics:
                continue
            seen_metrics.add(canonical)

            score_matrix: dict[str, dict[str, float | None]] = {}
            for row in dataset_summaries:
                score_matrix.setdefault(row.dataset_name, {})[row.model_name] = getattr(
                    row, field_name, None
                )

            complete_ds, complete_models, _ = extract_complete_matrix(score_matrix)
            avg_ranks = compute_average_ranks(score_matrix, higher_is_better=True)

            friedman_stat: float | None = None
            friedman_p: float | None = None
            if "friedman" in normalized_tests:
                friedman_stat, friedman_p = compute_friedman_test(score_matrix)

            nemenyi_cd: float | None = None
            if "nemenyi" in normalized_tests:
                nemenyi_cd = compute_nemenyi_cd(
                    n_models=len(complete_models),
                    n_datasets=len(complete_ds),
                    alpha=alpha,
                )

            pairwise: tuple[PairwiseStatComparison, ...] = ()
            if "wilcoxon" in normalized_tests:
                raw_pw = compute_holm_wilcoxon(
                    score_matrix,
                    reference_model=reference_model,
                    alpha=alpha,
                    higher_is_better=True,
                )
                pairwise = tuple(
                    PairwiseStatComparison(
                        reference_model=str(item["reference_model"]),
                        baseline_name=str(item["baseline_name"]),
                        metric=canonical,
                        n_datasets=int(item["n_datasets"]),
                        statistic=item["statistic"],
                        p_value_raw=item["p_value_raw"],
                        p_value_holm=item["p_value_holm"],
                        significant_holm=bool(item["significant_holm"]),
                        wins=int(item["wins"]),
                        ties=int(item["ties"]),
                        losses=int(item["losses"]),
                        mean_diff=float(item["mean_diff"]),
                    )
                    for item in raw_pw
                )

            reports.append(
                StatisticalTestReport(
                    metric=canonical,
                    n_datasets=len(complete_ds),
                    n_models=len(complete_models),
                    friedman_stat=friedman_stat,
                    friedman_p=friedman_p,
                    nemenyi_cd=nemenyi_cd,
                    alpha=alpha,
                    avg_ranks=avg_ranks,
                    pairwise_wilcoxon=pairwise,
                )
            )

        return tuple(reports)

"""Stateless non-parametric statistical test math (Friedman, Nemenyi CD, Holm-Wilcoxon)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy import stats

# Fallback Demsar (2006) Table 5(a) Nemenyi critical values q_alpha for alpha=0.05, k=2..20
_NEMENYI_Q_005: dict[int, float] = {
    2: 1.960,
    3: 2.344,
    4: 2.569,
    5: 2.728,
    6: 2.850,
    7: 2.949,
    8: 3.031,
    9: 3.102,
    10: 3.164,
    11: 3.219,
    12: 3.268,
    13: 3.313,
    14: 3.354,
    15: 3.391,
    16: 3.426,
    17: 3.458,
    18: 3.489,
    19: 3.517,
    20: 3.544,
}


def extract_complete_matrix(
    score_matrix: Mapping[str, Mapping[str, float | None]],
) -> tuple[list[str], list[str], np.ndarray]:
    """Extract sorted datasets & common models where all datasets have finite scores."""
    if not score_matrix:
        return [], [], np.empty((0, 0), dtype=np.float64)

    datasets = sorted(score_matrix.keys())
    all_models = sorted({m for row in score_matrix.values() for m in row.keys()})
    valid_models = [
        m
        for m in all_models
        if all(
            score_matrix[ds].get(m) is not None and math.isfinite(float(score_matrix[ds][m]))  # type: ignore[arg-type]
            for ds in datasets
        )
    ]
    if not valid_models:
        return datasets, [], np.empty((len(datasets), 0), dtype=np.float64)

    matrix = np.array(
        [[float(score_matrix[ds][m]) for m in valid_models] for ds in datasets],  # type: ignore[arg-type]
        dtype=np.float64,
    )
    return datasets, valid_models, matrix


def compute_average_ranks(
    score_matrix: Mapping[str, Mapping[str, float | None]],
    *,
    higher_is_better: bool = True,
) -> dict[str, float]:
    """Compute per-dataset ranks (1 = best) averaged across datasets."""
    _, models, matrix = extract_complete_matrix(score_matrix)
    if matrix.shape[0] == 0 or len(models) == 0:
        return {}

    ranks_per_row = []
    for row in matrix:
        signed = -row if higher_is_better else row
        ranks_per_row.append(stats.rankdata(signed, method="average"))
    mean_ranks = np.mean(np.vstack(ranks_per_row), axis=0)
    return {model: float(rank) for model, rank in zip(models, mean_ranks)}


def compute_friedman_test(
    score_matrix: Mapping[str, Mapping[str, float | None]],
) -> tuple[float | None, float | None]:
    """Compute Friedman chi-square statistic and p-value across k >= 3 models."""
    _, models, matrix = extract_complete_matrix(score_matrix)
    if matrix.shape[0] < 2 or len(models) < 3:
        return None, None
    columns = [matrix[:, idx] for idx in range(len(models))]
    # Constant rows or identical columns across datasets yield NaN in scipy
    stat, pval = stats.friedmanchisquare(*columns)
    if not (math.isfinite(float(stat)) and math.isfinite(float(pval))):
        return None, None
    return float(stat), float(pval)


def compute_nemenyi_cd(
    n_models: int,
    n_datasets: int,
    *,
    alpha: float = 0.05,
) -> float | None:
    """Compute Nemenyi Critical Difference CD = q_alpha * sqrt(k*(k+1) / (6*N))."""
    if n_models < 2 or n_datasets < 1:
        return None
    if math.isclose(alpha, 0.05, rel_tol=1e-6) and n_models in _NEMENYI_Q_005:
        q_alpha = _NEMENYI_Q_005[n_models]
    else:
        q_alpha = float(stats.studentized_range.ppf(1.0 - alpha, n_models, np.inf) / math.sqrt(2.0))
    return float(q_alpha * math.sqrt(n_models * (n_models + 1) / (6.0 * n_datasets)))


def compute_holm_wilcoxon(
    score_matrix: Mapping[str, Mapping[str, float | None]],
    *,
    reference_model: str = "SFF_OD",
    alpha: float = 0.05,
    higher_is_better: bool = True,
) -> list[dict[str, Any]]:
    """Run pairwise two-sided Wilcoxon tests comparing reference_model against every baseline with Holm step-down."""
    datasets = sorted(score_matrix.keys())
    all_models = sorted({m for row in score_matrix.values() for m in row.keys()})
    if reference_model not in all_models:
        return []

    raw_rows: list[dict[str, Any]] = []
    for baseline in all_models:
        if baseline == reference_model:
            continue
        ref_vals: list[float] = []
        base_vals: list[float] = []
        for ds in datasets:
            rv = score_matrix[ds].get(reference_model)
            bv = score_matrix[ds].get(baseline)
            if rv is not None and bv is not None and math.isfinite(float(rv)) and math.isfinite(float(bv)):
                ref_vals.append(float(rv))
                base_vals.append(float(bv))

        n_pairs = len(ref_vals)
        if n_pairs == 0:
            continue

        ref_arr = np.asarray(ref_vals, dtype=np.float64)
        base_arr = np.asarray(base_vals, dtype=np.float64)
        diff = (ref_arr - base_arr) if higher_is_better else (base_arr - ref_arr)
        wins = int(np.sum(diff > 1e-12))
        ties = int(np.sum(np.abs(diff) <= 1e-12))
        losses = int(np.sum(diff < -1e-12))
        mean_diff = float(np.mean(diff))

        stat_val: float | None = None
        p_raw: float | None = None
        if np.any(np.abs(diff) > 1e-12):
            res = stats.wilcoxon(ref_arr, base_arr, zero_method="wilcox", alternative="two-sided")
            stat_val = float(res.statistic)
            p_raw = float(res.pvalue) if math.isfinite(float(res.pvalue)) else 1.0
        elif n_pairs > 0:
            stat_val = 0.0
            p_raw = 1.0

        raw_rows.append(
            {
                "reference_model": reference_model,
                "baseline_name": baseline,
                "n_datasets": n_pairs,
                "statistic": stat_val,
                "p_value_raw": p_raw,
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "mean_diff": mean_diff,
            }
        )

    # Holm-Bonferroni step-down adjusted p-values
    valid_indices = [idx for idx, row in enumerate(raw_rows) if row["p_value_raw"] is not None]
    sorted_indices = sorted(valid_indices, key=lambda idx: float(raw_rows[idx]["p_value_raw"]))
    m = len(sorted_indices)
    running_max = 0.0
    for rank_idx, orig_idx in enumerate(sorted_indices):
        raw_p = float(raw_rows[orig_idx]["p_value_raw"])
        adj = min(1.0, (m - rank_idx) * raw_p)
        running_max = max(running_max, adj)
        raw_rows[orig_idx]["p_value_holm"] = running_max
        raw_rows[orig_idx]["significant_holm"] = bool(running_max < alpha)

    for row in raw_rows:
        row.setdefault("p_value_holm", None)
        row.setdefault("significant_holm", False)

    return raw_rows

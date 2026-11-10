"""
Gaussian Mixture Model Estimation with Automatic BIC Model Selection.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture


def fit_best_gmm(
    X_normal: np.ndarray | pd.DataFrame,
    seed: int = 42,
    max_components: int = 9,
) -> GaussianMixture:
    """
    Fits Gaussian Mixture Models over components k in [1, max_components]
    and selects the model minimizing the Bayesian Information Criterion (BIC).

    Parameters
    ----------
    X_normal : ndarray or DataFrame
        Clean normal instances.
    seed : int, default=42
    max_components : int, default=9

    Returns
    -------
    best_gm : GaussianMixture fitted on X_normal.
    """
    X_data = np.asarray(X_normal)
    n_samples = X_data.shape[0]
    n_components_list = list(range(1, min(max_components + 1, n_samples)))

    if not n_components_list:
        n_components_list = [1]

    metric_list = []
    gm_candidates = []

    for k in n_components_list:
        try:
            gm = GaussianMixture(n_components=k, random_state=seed, covariance_type="full").fit(X_data)
            metric_list.append(gm.bic(X_data))
            gm_candidates.append(gm)
        except Exception:
            pass

    if not gm_candidates:
        # Fallback to single diagonal component
        return GaussianMixture(n_components=1, random_state=seed, covariance_type="diag").fit(X_data)

    best_idx = int(np.argmin(metric_list))
    return gm_candidates[best_idx]

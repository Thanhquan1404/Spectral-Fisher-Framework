"""
Core Synthetic Generation Algorithms for the Four Outlier Scenarios.

Scenarios:
1. Global Outliers (Uniform distribution outside empirical bounding box).
2. Local Outliers (GMM with inflated covariances: cov = alpha * cov).
3. Cluster Outliers (GMM with shifted cluster means: mean = alpha * mean).
4. Dependency Outliers (Vine Copula joint dependency vs. independent marginal KDE).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from .gmm_model import fit_best_gmm
from .copula_model import fit_and_sample_copula

VALID_MODES = {"global", "local", "cluster", "dependency"}


def generate_scenario_dataset(
    X: np.ndarray | pd.DataFrame,
    y: np.ndarray | pd.Series,
    mode: str,
    alpha: float,
    percentage: float,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic inliers and anomalies for a specified scenario.

    Parameters
    ----------
    X : ndarray or DataFrame
        Input features.
    y : ndarray or Series
        Binary labels (0 for normal, 1 for anomaly).
    mode : {'global', 'local', 'cluster', 'dependency'}
    alpha : float
        Scaling factor for covariances or means.
    percentage : float
        Offset percentage for global bounds.
    seed : int, default=42

    Returns
    -------
    X_combined, y_combined : ndarrays of synthetic features and labels.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown synthetic mode '{mode}'. Valid modes: {VALID_MODES}")

    y_arr = np.asarray(y).reshape(-1)
    df_X = pd.DataFrame(X)

    pts_n = int((y_arr == 0).sum())
    pts_a = int((y_arr == 1).sum())

    if pts_n == 0 or pts_a == 0:
        raise ValueError("Dataset must contain both inliers (0) and outliers (1).")

    X_normal = df_X[y_arr == 0]

    if mode in ["local", "cluster", "global"]:
        gm = fit_best_gmm(X_normal, seed=seed)
        X_synthetic_normal = gm.sample(pts_n)[0]

        if mode == "local":
            gm.covariances_ = alpha * gm.covariances_
            X_synthetic_anomalies = gm.sample(pts_a)[0]

        elif mode == "cluster":
            gm.means_ = alpha * gm.means_
            X_synthetic_anomalies = gm.sample(pts_a)[0]

        elif mode == "global":
            X_synthetic_anomalies = []
            for j in range(X_synthetic_normal.shape[1]):
                col_min = np.min(X_synthetic_normal[:, j])
                col_max = np.max(X_synthetic_normal[:, j])
                low = col_min * (1.0 + percentage) if col_min >= 0 else col_min * (1.0 - percentage)
                high = col_max * (1.0 + percentage) if col_max >= 0 else col_max * (1.0 - percentage)
                if low > high:
                    low, high = high, low
                noise = np.random.RandomState(seed).uniform(low=low, high=high, size=pts_a)
                X_synthetic_anomalies.append(noise)
            X_synthetic_anomalies = np.array(X_synthetic_anomalies).T

    elif mode == "dependency":
        X_synthetic_normal, X_synthetic_anomalies = fit_and_sample_copula(
            X_normal=X_normal,
            n_samples_normal=pts_n,
            n_samples_anomaly=pts_a,
            seed=seed,
        )

    X_combined = np.concatenate((X_synthetic_normal, X_synthetic_anomalies), axis=0)
    y_combined = np.append(
        np.repeat(0, X_synthetic_normal.shape[0]),
        np.repeat(1, X_synthetic_anomalies.shape[0]),
    )

    return X_combined, y_combined

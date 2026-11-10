"""
Vine Copula & Gaussian KDE Estimators for Dependency Outliers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from copulas.multivariate import VineCopula
    from copulas.univariate import GaussianKDE
    COPULAS_AVAILABLE = True
except ImportError:
    COPULAS_AVAILABLE = False


def fit_and_sample_copula(
    X_normal: pd.DataFrame,
    n_samples_normal: int,
    n_samples_anomaly: int,
    seed: int = 42,
    max_dim: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fits a Vine Copula on normal joint correlations and independent Gaussian KDE
    on marginal features to generate dependency outliers.

    Parameters
    ----------
    X_normal : pd.DataFrame
        Normal data instances.
    n_samples_normal : int
        Number of synthetic normal samples to generate.
    n_samples_anomaly : int
        Number of synthetic anomaly samples to generate.
    seed : int, default=42
    max_dim : int, default=50
        Max dimension limit to prevent numerical degeneracy.

    Returns
    -------
    X_synth_normal, X_synth_anomaly : ndarrays
    """
    if not COPULAS_AVAILABLE:
        raise RuntimeError("The 'copulas' package is required for dependency outliers.")

    df_norm = pd.DataFrame(X_normal)

    # Subsample dimensions if D > max_dim to avoid degeneracy
    if df_norm.shape[1] > max_dim:
        rng = np.random.RandomState(seed)
        selected_idx = rng.choice(np.arange(df_norm.shape[1]), max_dim, replace=False)
        df_norm = df_norm.iloc[:, selected_idx]

    # Subsample rows for stable vine copula fitting (max 2000)
    sampled_norm = df_norm.sample(n=min(2000, len(df_norm)), random_state=seed)
    copula = VineCopula("center")
    copula.fit(sampled_norm)

    X_synth_normal = copula.sample(int(n_samples_normal)).values

    # Generate dependency anomalies: independent marginal Gaussian KDE
    n_features = df_norm.shape[1]
    X_synth_anomaly = np.zeros((int(n_samples_anomaly), n_features))

    for j in range(n_features):
        kde = GaussianKDE()
        kde.fit(df_norm.iloc[:, j])
        X_synth_anomaly[:, j] = kde.sample(int(n_samples_anomaly))

    return X_synth_normal, X_synth_anomaly

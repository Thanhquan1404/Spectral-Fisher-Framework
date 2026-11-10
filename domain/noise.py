"""
Noise Injection Engine for Robustness Testing.

Implements three empirical noise injection techniques:
1. Irrelevant Features (adding uncorrelated uniform noise dimensions)
2. Duplicated Anomalies (bursty anomaly clusters)
3. Label Contamination (flipping training labels to simulate imperfect cleaning)
"""

from __future__ import annotations
from typing import Optional, Tuple, Union
import numpy as np


class NoiseTechnique:
    """Provides methods to inject controlled noise into datasets."""

    @staticmethod
    def add_duplicated_anomalies(
        X: np.ndarray,
        y: np.ndarray,
        duplicate_times: int = 2,
        seed: int = 42
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Oversample anomalies by duplicate_times factor.
        """
        if duplicate_times <= 1:
            return X.copy(), y.copy()

        rng = np.random.default_rng(seed)
        idx_n = np.where(y == 0)[0]
        idx_a = np.where(y == 1)[0]

        if len(idx_a) == 0:
            return X.copy(), y.copy()

        n_dup = int(len(idx_a) * duplicate_times)
        dup_a = rng.choice(idx_a, size=n_dup, replace=True)

        idx = np.append(idx_n, dup_a)
        rng.shuffle(idx)

        return X[idx].copy(), y[idx].copy()

    @staticmethod
    def add_irrelevant_features(
        X: np.ndarray,
        y_or_ratio: Optional[Union[np.ndarray, float]] = None,
        noise_ratio: float = 0.05,
        seed: int = 42
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Concatenate uniform random noise columns and permute feature order.
        Supports both (X, y, noise_ratio) returning (X_new, y) and (X, noise_ratio) returning X_new.
        """
        y_arr = None
        ratio = noise_ratio

        if isinstance(y_or_ratio, np.ndarray):
            y_arr = y_or_ratio
        elif isinstance(y_or_ratio, (float, int)):
            ratio = float(y_or_ratio)

        if ratio <= 0.0:
            return (X.copy(), y_arr.copy()) if y_arr is not None else X.copy()

        rng = np.random.default_rng(seed)
        n_features = X.shape[1]
        noise_dim = int((ratio / (1.0 - ratio)) * n_features)

        if noise_dim <= 0:
            noise_dim = 1

        X_noise_cols = []
        for _ in range(noise_dim):
            ref_col = rng.choice(n_features)
            col_min = float(np.min(X[:, ref_col]))
            col_max = float(np.max(X[:, ref_col]))
            noise_col = rng.uniform(col_min, col_max, size=(X.shape[0], 1))
            X_noise_cols.append(noise_col)

        X_noise = np.hstack(X_noise_cols)
        X_augmented = np.concatenate([X, X_noise], axis=1)

        # Shuffle feature dimensions
        perm = rng.permutation(X_augmented.shape[1])
        X_final = X_augmented[:, perm]

        if y_arr is not None:
            return X_final, y_arr.copy()
        return X_final

    @staticmethod
    def add_label_contamination(
        X_or_y: np.ndarray,
        y_or_ratio: Optional[Union[np.ndarray, float]] = None,
        noise_ratio: float = 0.05,
        seed: int = 42
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Flip labels (0 -> 1, 1 -> 0) with probability noise_ratio.
        Supports both (X, y, noise_ratio) returning (X, y_new) and (y, noise_ratio) returning y_new.
        """
        if isinstance(y_or_ratio, np.ndarray):
            # Called with (X, y)
            X_arr = X_or_y
            y_arr = y_or_ratio
            ratio = noise_ratio
            returns_pair = True
        else:
            # Called with (y, noise_ratio)
            X_arr = None
            y_arr = X_or_y
            ratio = float(y_or_ratio) if isinstance(y_or_ratio, (float, int)) else noise_ratio
            returns_pair = False

        if ratio <= 0.0:
            return (X_arr.copy(), y_arr.copy()) if returns_pair else y_arr.copy()

        rng = np.random.default_rng(seed)
        y_contaminated = y_arr.copy()
        n_flips = int(len(y_arr) * ratio)

        if n_flips > 0:
            flip_indices = rng.choice(len(y_arr), size=n_flips, replace=False)
            y_contaminated[flip_indices] = 1 - y_contaminated[flip_indices]

        if returns_pair:
            return X_arr.copy(), y_contaminated
        return y_contaminated

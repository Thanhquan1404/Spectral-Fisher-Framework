"""ADBench-aligned noise injection adapter implementing Domain NoiseInjectorPort."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.domain.ports.experiment_ports import NoiseInjectorPort


class AdbenchNoiseInjector(NoiseInjectorPort):
    """Concrete adapter injecting RQ2 data stressors: irrelevant features, duplicates, and label flips."""

    def inject_irrelevant_features(
        self,
        X_train: Any,
        X_test: Any,
        *,
        noise_ratio: float,
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Append floor(rho / (1 - rho) * d) uniform noise features fitted strictly on X_train.

        Args:
            X_train: Nominal or full training fold feature matrix.
            X_test: Test fold feature matrix.
            noise_ratio: Ratio rho in [0.0, 1.0).
            seed: RNG seed for reproducible feature selection and uniform sampling.

        Returns:
            Tuple of (X_train_aug, X_test_aug, n_added_dims).
        """
        X_tr = np.asarray(X_train, dtype=np.float32)
        X_te = np.asarray(X_test, dtype=np.float32)

        if noise_ratio <= 0.0:
            return X_tr, X_te, 0

        if not (0.0 <= noise_ratio < 1.0):
            raise ValueError(f"noise_ratio must lie in [0.0, 1.0), got {noise_ratio!r}.")

        d = int(X_tr.shape[1])
        if d == 0:
            return X_tr, X_te, 0

        d_noise = int(math.floor(noise_ratio / (1.0 - noise_ratio) * d))
        if d_noise <= 0:
            return X_tr, X_te, 0

        rng = np.random.default_rng(int(seed))
        tr_noise_cols: list[np.ndarray] = []
        te_noise_cols: list[np.ndarray] = []

        n_train = len(X_tr)
        n_test = len(X_te)

        for _ in range(d_noise):
            col_idx = int(rng.integers(0, d))
            col_tr = X_tr[:, col_idx]
            col_min = float(np.min(col_tr))
            col_max = float(np.max(col_tr))

            # Protect against degenerate zero-spread columns
            if math.isclose(col_min, col_max, abs_tol=1e-7):
                col_min -= 1.0
                col_max += 1.0

            tr_noise_cols.append(rng.uniform(col_min, col_max, size=(n_train, 1)).astype(np.float32))
            te_noise_cols.append(rng.uniform(col_min, col_max, size=(n_test, 1)).astype(np.float32))

        X_tr_noise = np.hstack(tr_noise_cols)
        X_te_noise = np.hstack(te_noise_cols)

        X_tr_aug = np.concatenate([X_tr, X_tr_noise], axis=1)
        X_te_aug = np.concatenate([X_te, X_te_noise], axis=1)

        # Consistent column permutation between train and test
        perm = rng.permutation(X_tr_aug.shape[1])
        X_tr_aug = X_tr_aug[:, perm]
        X_te_aug = X_te_aug[:, perm]

        return X_tr_aug, X_te_aug, d_noise

    def inject_duplicated_anomalies(
        self,
        X_test: Any,
        y_test: Any,
        *,
        duplicate_factor: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Replicate test anomaly instances (y_test == 1) duplicate_factor times total.

        Args:
            X_test: Test fold feature matrix.
            y_test: Test fold ground truth binary labels.
            duplicate_factor: Integer factor t >= 1.

        Returns:
            Tuple of (X_test_dup, y_test_dup).
        """
        X_te = np.asarray(X_test, dtype=np.float32)
        y_te = np.asarray(y_test, dtype=int)

        if duplicate_factor < 1:
            raise ValueError(f"duplicate_factor must be >= 1, got {duplicate_factor!r}.")

        if duplicate_factor == 1:
            return X_te, y_te

        anom_idx = np.where(y_te == 1)[0]
        if len(anom_idx) == 0:
            return X_te, y_te

        n_copies = int(duplicate_factor - 1)
        X_anom_dup = np.repeat(X_te[anom_idx], n_copies, axis=0)
        y_anom_dup = np.ones(len(X_anom_dup), dtype=y_te.dtype)

        X_out = np.vstack([X_te, X_anom_dup])
        y_out = np.concatenate([y_te, y_anom_dup])

        return X_out, y_out

    def inject_label_contamination(
        self,
        X_train: Any,
        y_train: Any,
        *,
        contamination_ratio: float,
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Contaminate training fold by flipping a fraction of anomalies to nominal and nominals to anomaly.

        Args:
            X_train: Training fold feature matrix.
            y_train: Training fold binary ground-truth labels.
            contamination_ratio: Flip probability p in [0.0, 1.0).
            seed: RNG seed for reproducible flip selection.

        Returns:
            Tuple of (X_train, y_train_flipped).
        """
        X_tr = np.asarray(X_train, dtype=np.float32)
        y_tr = np.asarray(y_train, dtype=int)

        if contamination_ratio <= 0.0:
            return X_tr, y_tr.copy()

        if not (0.0 <= contamination_ratio < 1.0):
            raise ValueError(f"contamination_ratio must lie in [0.0, 1.0), got {contamination_ratio!r}.")

        rng = np.random.default_rng(int(seed))
        y_out = y_tr.copy()

        anom_idx = np.where(y_tr == 1)[0]
        norm_idx = np.where(y_tr == 0)[0]

        n_flip_anom = int(math.floor(contamination_ratio * len(anom_idx)))
        n_flip_norm = int(math.floor(contamination_ratio * len(norm_idx)))

        if n_flip_anom > 0:
            chosen_anom = rng.choice(anom_idx, size=n_flip_anom, replace=False)
            y_out[chosen_anom] = 0

        if n_flip_norm > 0:
            chosen_norm = rng.choice(norm_idx, size=n_flip_norm, replace=False)
            y_out[chosen_norm] = 1

        return X_tr, y_out

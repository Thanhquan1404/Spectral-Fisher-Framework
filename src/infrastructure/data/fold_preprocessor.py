"""Leakage-free fold preprocessor implementing Domain PreprocessorPort."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import (
    MaxAbsScaler,
    MinMaxScaler,
    Normalizer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)


def _build_scaler(scaler_name: str, *, seed: int, n_train: int) -> Any:
    if scaler_name == "StandardScaler":
        return StandardScaler()
    if scaler_name == "MinMaxScaler":
        return MinMaxScaler()
    if scaler_name == "RobustScaler":
        return RobustScaler()
    if scaler_name == "Normalizer":
        return Normalizer()
    if scaler_name == "QuantileTransformer":
        return QuantileTransformer(
            n_quantiles=max(2, min(1000, n_train)),
            output_distribution="normal",
            random_state=int(seed),
        )
    if scaler_name == "MaxAbsScaler":
        return MaxAbsScaler()
    raise ValueError(f"Unsupported scaler: {scaler_name!r}")


class SklearnFoldPreprocessor:
    """Fits VarianceThreshold + configured scaler strictly on nominal training data."""

    def fit_transform_fold(
        self,
        X_train: Any,
        X_test: Any,
        *,
        scaler_name: str,
        seed: int = 42,
        drop_constant: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        X_tr = np.asarray(X_train, dtype=np.float32)
        X_te = np.asarray(X_test, dtype=np.float32)
        dropped_cols = 0

        if drop_constant and X_tr.shape[1] > 1:
            vt = VarianceThreshold(threshold=0.0)
            vt.fit(X_tr)
            support = vt.get_support()
            # Keep original features only if at least one non-constant column remains
            if bool(np.any(support)):
                dropped_cols = int(np.sum(~support))
                X_tr = X_tr[:, support]
                X_te = X_te[:, support]

        scaler = _build_scaler(scaler_name, seed=seed, n_train=len(X_tr))
        X_tr_scaled = np.asarray(scaler.fit_transform(X_tr), dtype=np.float32)
        X_te_scaled = np.asarray(scaler.transform(X_te), dtype=np.float32)
        return X_tr_scaled, X_te_scaled, dropped_cols

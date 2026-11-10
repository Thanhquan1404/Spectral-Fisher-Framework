"""
Preprocessing Pipeline for Anomaly Detection.

Handles feature selection (VarianceThreshold), multi-scaler normalization,
stratified downsampling, and clean normal training set extraction.
"""

from __future__ import annotations
import numpy as np
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    StandardScaler, RobustScaler, MinMaxScaler,
    Normalizer, QuantileTransformer, MaxAbsScaler
)


def get_scaler(name: str = "StandardScaler", seed: int = 42):
    """
    Factory returning the configured scikit-learn feature scaler.
    """
    name_clean = name.strip() if name else "StandardScaler"

    if name_clean == "StandardScaler":
        return StandardScaler()
    elif name_clean == "RobustScaler":
        return RobustScaler()
    elif name_clean == "MinMaxScaler":
        return MinMaxScaler()
    elif name_clean == "Normalizer":
        return Normalizer()
    elif name_clean == "QuantileTransformer":
        return QuantileTransformer(output_distribution="normal", random_state=seed)
    elif name_clean == "MaxAbsScaler":
        return MaxAbsScaler()
    else:
        raise ValueError(
            f"Unsupported scaler '{name}'. Valid options are: "
            f"StandardScaler, RobustScaler, MinMaxScaler, Normalizer, QuantileTransformer, MaxAbsScaler"
        )


class DataPreprocessor:
    """Preprocesses fold datasets in compliance with the semi-supervised protocol."""

    def __init__(
        self,
        scaler_name: str = "StandardScaler",
        variance_threshold: float = 1e-6,
        max_samples: int = 10000,
        seed: int = 42
    ):
        self.scaler_name = scaler_name
        self.variance_threshold = variance_threshold
        self.max_samples = max_samples
        self.seed = seed

    def downsample_if_needed(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Downsample large datasets to max_samples using stratified splitting.
        """
        n_samples = len(y)
        if n_samples > self.max_samples:
            _, X_sub, _, y_sub = train_test_split(
                X, y,
                test_size=self.max_samples,
                random_state=self.seed,
                stratify=y
            )
            return X_sub, y_sub
        return X, y

    def fit_transform_folds(
        self,
        X_train_fold: np.ndarray,
        y_train_fold: np.ndarray,
        X_test_fold: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Applies feature selection and feature scaling to train and test folds.

        Returns
        -------
        X_train_normal : ndarray
            Scaled training samples filtered strictly for normal class (y == 0).
        X_test_scaled : ndarray
            Scaled test samples containing both normal and anomaly instances.
        X_train_all_scaled : ndarray
            All training fold samples scaled (useful for spectral comparisons).
        """
        # 1. Variance Threshold
        selector = VarianceThreshold(threshold=self.variance_threshold)
        try:
            X_train_filtered = selector.fit_transform(X_train_fold)
            X_test_filtered = selector.transform(X_test_fold)
        except ValueError:
            # Fallback if no feature has variance above threshold
            X_train_filtered = X_train_fold
            X_test_filtered = X_test_fold

        # 2. Scaler Normalization
        scaler = get_scaler(self.scaler_name, seed=self.seed)
        X_train_scaled = scaler.fit_transform(X_train_filtered)
        X_test_scaled = scaler.transform(X_test_filtered)

        # 3. Semi-supervised Normal Filter
        normal_mask = (y_train_fold == 0)
        X_train_normal = X_train_scaled[normal_mask]

        if len(X_train_normal) == 0:
            # Fallback in extreme contamination case
            X_train_normal = X_train_scaled

        return X_train_normal, X_test_scaled, X_train_scaled

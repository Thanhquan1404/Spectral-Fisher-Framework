"""
Pipeline Preprocessing Module.
Handles feature variance thresholding, multi-scaler transformations, stratified downsampling,
and normal-class training set filtering.
"""
from __future__ import annotations

from typing import Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    MaxAbsScaler,
    MinMaxScaler,
    Normalizer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)


def get_scaler(name: str):
    """
    Factory resolving configured feature scaler instances.

    Supported:
    - StandardScaler
    - RobustScaler
    - MinMaxScaler
    - Normalizer
    - QuantileTransformer
    - MaxAbsScaler
    """
    scalers = {
        "StandardScaler": StandardScaler(),
        "RobustScaler": RobustScaler(),
        "MinMaxScaler": MinMaxScaler(),
        "Normalizer": Normalizer(),
        "QuantileTransformer": QuantileTransformer(output_distribution="normal", random_state=42),
        "MaxAbsScaler": MaxAbsScaler(),
    }
    return scalers.get(name, StandardScaler())


class DataPreprocessor:
    """Preprocesses fold datasets with variance filtering, scaling, and train/test partition."""

    def __init__(
        self,
        scaler_name: str = "StandardScaler",
        variance_threshold: float = 1e-6,
        max_samples: int = 10000,
        random_state: int = 42,
    ):
        self.scaler_name = scaler_name
        self.variance_threshold = variance_threshold
        self.max_samples = max_samples
        self.random_state = random_state

        self.selector = VarianceThreshold(threshold=self.variance_threshold)
        self.scaler = get_scaler(self.scaler_name)

    def downsample_if_needed(
        self, X: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Stratified sample reduction if data exceeds max_samples."""
        if len(y) > self.max_samples:
            df_X = pd.DataFrame(X)
            df_y = pd.Series(y)
            _, X_sub, _, y_sub = train_test_split(
                df_X, df_y, test_size=self.max_samples, random_state=self.random_state, stratify=df_y
            )
            return X_sub.to_numpy(), y_sub.to_numpy()
        return X, y

    def fit_transform_fold(
        self,
        X_train_fold: np.ndarray,
        y_train_fold: np.ndarray,
        X_test_fold: np.ndarray,
        y_test_fold: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Applies VarianceThreshold and configured Scaler fitted strictly on training fold,
        transforms test fold, and extracts clean normal instances (y == 0) for training.

        Returns
        -------
        X_train_clean : ndarray (normal inliers only, scaled)
        y_train_clean : ndarray (all 0s)
        X_test_scaled : ndarray (mixed test instances, scaled)
        y_test : ndarray (ground truth labels)
        """
        # 1. Variance Threshold
        try:
            X_train_var = self.selector.fit_transform(X_train_fold)
            X_test_var = self.selector.transform(X_test_fold)
        except ValueError:
            # Fallback if all features have low variance
            X_train_var = X_train_fold
            X_test_var = X_test_fold

        # 2. Scaler fit on training fold, transform both
        X_train_scaled = self.scaler.fit_transform(X_train_var)
        X_test_scaled = self.scaler.transform(X_test_var)

        # 3. Extract normal class (y == 0) for semi-supervised training
        normal_mask = (y_train_fold == 0)
        X_train_clean = X_train_scaled[normal_mask]
        y_train_clean = y_train_fold[normal_mask]

        return X_train_clean, y_train_clean, X_test_scaled, y_test_fold

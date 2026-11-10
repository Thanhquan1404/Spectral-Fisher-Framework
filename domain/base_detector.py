"""
Base Anomaly Detector Interface.

Defines the contract for all outlier detection models within the
Spectral Fisher Framework. Enforces scikit-learn compatible fit,
decision_function, and predict signatures.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np


class BaseAnomalyDetector(ABC):
    """
    Abstract Base Class for all anomaly and outlier detection models.
    """

    @abstractmethod
    def fit(self, X_train: np.ndarray) -> "BaseAnomalyDetector":
        """
        Fit the detector to clean normal training data.

        Parameters
        ----------
        X_train : ndarray of shape (n_samples, n_features)
            Preprocessed normal training instances (assumed mostly inliers).

        Returns
        -------
        self : BaseAnomalyDetector
            The fitted detector instance.
        """
        pass

    @abstractmethod
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        Compute continuous outlier scores for query samples.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Input features to evaluate.

        Returns
        -------
        scores : ndarray of shape (n_samples,)
            1D continuous outlier scores. Higher values denote greater anomaliness.
        """
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Predict binary labels and probability/confidence estimates.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Input features to evaluate.

        Returns
        -------
        y_predict : ndarray of shape (n_samples,)
            Binary class labels (0 for normal inliers, 1 for outliers).
        y_scores : ndarray of shape (n_samples, 2)
            Two-column array where column 0 represents normal probability
            and column 1 represents anomaly probability.
        """
        pass

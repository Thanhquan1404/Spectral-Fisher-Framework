"""
Spectral Fisher Framework for Outlier Detection - Version 2.2 (SFF-OD v2.2).

Standalone model definition stored under models/ outside src/.
Pairs Algorithm 2 (direct regularized intrinsic scatter spectral decomposition without S_glob)
with the Origin 1-NN Euclidean distance anomaly scoring algorithm.
Completes the 2x2 factorial ablation matrix across projection and scoring strategies.
Feature scaling is handled strictly upstream in src/ preprocessing pipelines.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from sklearn.neighbors import NearestNeighbors

from ._base import StandaloneDetectorBase
from .w_matrix import construct_W


class SFF_OD_v2_2(StandaloneDetectorBase):
    """
    Spectral Fisher Framework for Outlier Detection - Version 2.2 (SFF-OD v2.2).

    Integrates Algorithm 2 direct intrinsic scatter spectral decomposition with the
    origin 1-NN Euclidean distance scoring metric.
    """

    def __init__(
        self,
        k_neighbors: int = 10,
        contamination: float = 0.01,
        gamma: float = 1e-3,
        metric: str = "binary",
        min_eigenvalue: float = 1e-6,
        n_jobs: int = -1,
    ) -> None:
        """
        Parameters
        ----------
        k_neighbors : int, default=10
            Number of neighbors for manifold graph and nearest neighbor queries.
        contamination : float, default=0.01
            Expected outlier proportion in nominal data for threshold calibration.
        gamma : float, default=1e-3
            Stability constant epsilon for adaptive regularization gamma = (epsilon / d) * Tr(S_int).
        metric : {'identity', 'binary', 'heat', 'cosine'}, default='binary'
            Graph metric for constructing the affinity weight matrix W.
        min_eigenvalue : float, default=1e-6
            Positive floor for eigenvalue regularization.
        n_jobs : int, default=-1
            Number of processor threads for graph construction and nearest neighbor queries.
        """
        self.k_neighbors = k_neighbors
        self.contamination = contamination
        self.gamma = gamma
        self.metric = metric
        self.min_eigenvalue = min_eigenvalue
        self.n_jobs = n_jobs

        self.theta: np.ndarray | None = None
        self.threshold: float | None = None
        self.nn_model: NearestNeighbors | None = None
        self.projected_train_: np.ndarray | None = None

    def _compute_intrinsic_scatter(self, X: np.ndarray) -> np.ndarray:
        """
        Construct intrinsic Laplacian scatter matrix S_int = X^T * L * X (Algorithm 2).

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Preprocessed input features.

        Returns
        -------
        S_int : ndarray of shape (n_features, n_features)
            Symmetric intrinsic scatter matrix.
        """
        n_samples = X.shape[0]
        k_graph = min(self.k_neighbors, max(1, n_samples - 1))
        W = construct_W(
            X,
            k_neighbors=k_graph,
            metric=self.metric,
            n_jobs=self.n_jobs,
        )

        d_vec = np.array(W.sum(axis=1)).flatten()
        D_mat = sparse.diags(d_vec)
        L = D_mat - W

        S_int = X.T @ (L @ X)
        # Symmetrize to eliminate floating point numerical drift
        return 0.5 * (S_int + S_int.T)

    def _compute_projection_matrix(self, S_int: np.ndarray) -> np.ndarray:
        """
        Compute projection matrix Theta according to Algorithm 2.

        Parameters
        ----------
        S_int : ndarray of shape (d, d)
            Intrinsic scatter matrix.

        Returns
        -------
        theta : ndarray of shape (d, d)
            Optimal projection matrix.
        """
        d = S_int.shape[0]
        # Adaptive regularization scaled by average manifold edge scatter (Eq. 12 / Alg 2)
        gamma_scaled = (self.gamma / max(d, 1)) * float(np.trace(S_int))
        S_reg = S_int + gamma_scaled * np.eye(d, dtype=np.float64)

        # Decompose regularized intrinsic matrix in float64 for absolute eigenvalue stability
        eigvals, V = eigh(S_reg.astype(np.float64))

        # Sort eigenvalues ascending
        idx = np.argsort(eigvals)
        eigvals = eigvals[idx]
        V = V[:, idx]

        # Invert square root of eigenvalues with numerical safety floor
        inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, self.min_eigenvalue))
        theta = V @ np.diag(inv_sqrt)

        return theta.astype(np.float32)

    def fit(self, X_train: Any) -> "SFF_OD_v2_2":
        """
        Fit SFF-OD v2.2 to nominal training data.

        Parameters
        ----------
        X_train : ndarray of shape (n_samples, n_features)
            Training features from nominal distribution.

        Returns
        -------
        self : SFF_OD_v2_2
            Fitted detector instance.
        """
        X_arr = np.asarray(X_train, dtype=np.float32)
        n_samples = X_arr.shape[0]

        S_int = self._compute_intrinsic_scatter(X_arr)
        self.theta = self._compute_projection_matrix(S_int)

        projected_train = self.transform(X_arr)
        self.projected_train_ = projected_train

        k_eff = min(max(2, self.k_neighbors), n_samples)
        self.nn_model = NearestNeighbors(
            n_neighbors=k_eff,
            algorithm="auto",
            n_jobs=self.n_jobs,
        ).fit(projected_train)

        # Compute 1st nearest neighbor distance (excluding self at index 0)
        train_scores = self.training_scores(X_arr)
        self.threshold = float(np.quantile(train_scores, 1.0 - self.contamination))

        return self

    def transform(self, X: Any) -> np.ndarray:
        """
        Project features into the regularized intrinsic Laplacian subspace.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Features to project.

        Returns
        -------
        projected : ndarray of shape (n_samples, n_features)
            Data coordinates in the learned subspace.

        Raises
        ------
        RuntimeError
            If model is not yet fitted.
        """
        if self.theta is None:
            raise RuntimeError("Model is not fitted. Please call fit() before transform().")
        X_arr = np.asarray(X, dtype=np.float32)
        return (X_arr @ self.theta).astype(np.float32)

    def training_scores(self, X_train: Any) -> np.ndarray:
        """
        Compute leave-one-out 1-NN nominal distances for training calibration.

        Parameters
        ----------
        X_train : ndarray of shape (n_samples, n_features)
            Nominal training data.

        Returns
        -------
        scores : ndarray of shape (n_samples,)
            1-NN Euclidean distance to nearest non-self nominal neighbor.
        """
        if self.theta is None or self.nn_model is None or self.projected_train_ is None:
            raise RuntimeError("Model is not fitted. Please call fit() before training_scores().")

        projected = self.transform(X_train)
        n_samples = len(projected)

        if n_samples <= 1:
            return np.zeros(n_samples, dtype=np.float32)

        k_query = min(2, n_samples)
        distances, _ = self.nn_model.kneighbors(projected, n_neighbors=k_query)
        if distances.shape[1] > 1:
            return distances[:, 1].astype(np.float32)
        return distances[:, 0].astype(np.float32)

    def decision_function(self, X: Any) -> np.ndarray:
        """
        Compute 1-NN Euclidean distance anomaly score in the regularized intrinsic subspace.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Query sample features.

        Returns
        -------
        scores : ndarray of shape (n_samples,)
            1-NN distance to nominal subspace training set. Higher values indicate outliers.

        Raises
        ------
        RuntimeError
            If model is not yet fitted.
        """
        if self.theta is None or self.nn_model is None:
            raise RuntimeError("Model is not fitted. Please call fit() before decision_function().")
        projected_test = self.transform(X)
        distances, _ = self.nn_model.kneighbors(projected_test, n_neighbors=1)
        return distances.ravel().astype(np.float32)

    def predict(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """
        Predict binary anomaly classes and probability estimates.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Features of query samples.

        Returns
        -------
        y_predict : ndarray of shape (n_samples,)
            Binary class labels (1 for outlier, 0 for inlier).
        y_scores : ndarray of shape (n_samples, 2)
            Probability estimates of shape (n_samples, 2) where column 0 is nominal
            and column 1 is outlier probability.

        Raises
        ------
        RuntimeError
            If model is not yet fitted.
        """
        if self.theta is None or self.threshold is None:
            raise RuntimeError("Model is not fitted. Please call fit() before predict().")
        scores = self.decision_function(X).ravel()

        threshold_val = max(self.threshold, 1e-10)
        prob_anomaly = np.clip(scores / threshold_val, 0.0, 1.0).ravel()
        prob_normal = (1.0 - prob_anomaly).ravel()
        y_scores = np.column_stack([prob_normal, prob_anomaly]).astype(np.float32)

        y_predict = (scores > self.threshold).astype(int)
        return y_predict, y_scores

"""
Spectral Fisher Framework for Outlier Detection (SFF-OD).

Standalone model definition stored under models/ outside src/.
Learns a low-dimensional projection subspace preserving local manifold structures
while maximizing global separability. Outlier scores are computed via nearest-neighbor
distance calculations in the projection subspace.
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


class SFF_OD(StandaloneDetectorBase):
    """
    Spectral Fisher Framework for Outlier Detection (SFF-OD).

    Transforms input features into a lower-dimensional structural subspace that
    preserves local manifold structures while amplifying deviations from that structure.
    Outliers are identified by high Reconstruction Error (Structural Deviance Score)
    in the learned subspace.
    """

    def __init__(
        self,
        k_neighbors: int = 10,
        contamination: float = 0.01,
        min_eigenvalue: float = 1e-6,
        gamma: float = 1e-3,
        metric: str = "binary",
        n_jobs: int = -1,
    ) -> None:
        """
        Parameters
        ----------
        k_neighbors : int, default=10
            Number of neighbors for building the manifold graph.
        contamination : float, default=0.01
            Expected proportion of outliers in the training set, used to set the decision threshold.
        min_eigenvalue : float, default=1e-6
            Small positive constant to prevent division-by-zero during spectral decomposition.
        gamma : float, default=1e-3
            Regularization strength parameter for local diffusion scatter.
        metric : {'identity', 'binary', 'heat', 'cosine'}, default='binary'
            Graph metric utilized for constructing the weight matrix.
        """
        self.k_neighbors = k_neighbors
        self.contamination = contamination
        self.min_eigenvalue = min_eigenvalue
        self.gamma = gamma
        self.metric = metric
        self.n_jobs = n_jobs

        self.theta: np.ndarray | None = None
        self.threshold: float | None = None
        self.nn_model: NearestNeighbors | None = None

    def _compute_manifold_matrices(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Construct intrinsic (Laplacian) scatter and global (degree) scatter matrices.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Preprocessed input data matrix.

        Returns
        -------
        S_int : ndarray of shape (n_features, n_features)
            Intrinsic scatter matrix (X^T * L * X).
        S_glob : ndarray of shape (n_features, n_features)
            Global scatter matrix (X^T * D_mat * X).
        """
        W = construct_W(X, k_neighbors=self.k_neighbors, metric=self.metric, n_jobs=self.n_jobs)

        # Compute degree vector and diagonal degree matrix
        d_vec = np.array(W.sum(axis=1)).flatten()
        D_mat = sparse.diags(d_vec)
        L = D_mat - W

        S_int = X.T @ L @ X
        S_glob = X.T @ D_mat @ X

        return S_int, S_glob

    def _compute_projection_matrix(self, S_int: np.ndarray, S_glob: np.ndarray) -> np.ndarray:
        """
        Compute the optimal projection matrix Theta using Spectral Fisher optimization.

        Parameters
        ----------
        S_int : ndarray
            Intrinsic scatter matrix.
        S_glob : ndarray
            Global scatter matrix.

        Returns
        -------
        theta : ndarray of shape (n_features, n_components)
            Optimal projection matrix.
        """
        # Decompose the global degree scatter matrix (in float64 for absolute eigenvalue stability)
        eigvals_g, Q = eigh(S_glob.astype(np.float64))
        idx_g = np.argsort(eigvals_g)[::-1]
        eigvals_g = eigvals_g[idx_g]
        Q = Q[:, idx_g]

        # Apply threshold mask to keep only robust eigenvectors
        mask = eigvals_g > self.min_eigenvalue
        Sigma_k = eigvals_g[mask]
        Q_k = Q[:, mask]
        k = len(Sigma_k)

        if k == 0:
            # Fallback in case of degenerate global scatter matrix
            return np.zeros((S_glob.shape[0], 1))

        inv_sqrt_Sigma = 1.0 / np.sqrt(Sigma_k)
        D_inv_sqrt = np.diag(inv_sqrt_Sigma)

        # Project intrinsic scatter into normalized global space
        S_projected = D_inv_sqrt @ (Q_k.T @ S_int @ Q_k) @ D_inv_sqrt

        # Regularize the projected intrinsic matrix
        gamma_scaled = self.gamma * np.trace(S_projected) / k
        S_reg = S_projected + gamma_scaled * np.eye(k)

        # Decompose the regularized intrinsic matrix (in float64)
        eigvals_prime, B = eigh(S_reg.astype(np.float64))
        idx_p = np.argsort(eigvals_prime)
        B_sorted = B[:, idx_p]
        eigvals_prime_sorted = eigvals_prime[idx_p]

        # Combine projection steps into a single mapping matrix Theta
        inv_sqrt_prime = 1.0 / np.sqrt(np.maximum(eigvals_prime_sorted, self.min_eigenvalue))
        theta = Q_k @ D_inv_sqrt @ B_sorted @ np.diag(inv_sqrt_prime)

        return theta.astype(np.float32)

    def fit(self, X_train: Any) -> "SFF_OD":
        """
        Fit SFF-OD to preprocessed training data.

        Parameters
        ----------
        X_train : ndarray of shape (n_samples, n_features)
            Training data already cleaned and scaled by the external preprocessing pipeline.
            Assumed to consist cleanly of normal instances.

        Returns
        -------
        self : SFF_OD
            Fitted estimator instance.
        """
        X_arr = np.asarray(X_train, dtype=np.float32)

        S_int, S_glob = self._compute_manifold_matrices(X_arr)
        self.theta = self._compute_projection_matrix(S_int, S_glob)

        projected_train = self.transform(X_arr)

        # Initialize the Nearest Neighbors indexing model on the subspace coordinates
        k_eff = min(self.k_neighbors, len(projected_train))
        self.nn_model = NearestNeighbors(
            n_neighbors=k_eff,
            algorithm="auto",
            n_jobs=self.n_jobs,
        ).fit(projected_train)

        # Compute 1st nearest neighbor distance (ignoring self at index 0)
        distances, _ = self.nn_model.kneighbors(projected_train)
        if distances.shape[1] > 1:
            train_scores = distances[:, 1]
        else:
            train_scores = distances[:, 0]

        # Set the anomaly score decision threshold
        self.threshold = float(np.quantile(train_scores, 1.0 - self.contamination))

        return self

    def transform(self, X: Any) -> np.ndarray:
        """
        Project data features into the learned SFF structural subspace.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Features to project.

        Returns
        -------
        projected : ndarray of shape (n_samples, n_components)
            Data representations in the learned subspace.

        Raises
        ------
        RuntimeError
            If model is not yet fitted.
        """
        if self.theta is None:
            raise RuntimeError("Model is not fitted. Please call fit() before transform().")
        X_arr = np.asarray(X, dtype=np.float32)
        return (X_arr @ self.theta).astype(np.float32)

    def decision_function(self, X: Any) -> np.ndarray:
        """
        Compute the Structural Deviance Score for each input sample.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Features of query samples.

        Returns
        -------
        scores : ndarray of shape (n_samples,)
            Outlier/anomaly scores. Higher values denote anomalous characteristics.

        Raises
        ------
        RuntimeError
            If model is not yet fitted.
        """
        if self.theta is None or self.nn_model is None:
            raise RuntimeError("Model is not fitted. Please call fit() before decision_function().")
        projected_test = self.transform(X)
        distances, _ = self.nn_model.kneighbors(projected_test, n_neighbors=1)
        return distances.ravel()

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
            Binary class labels (1 for anomalous outliers, 0 for normal inliers).
        y_scores : ndarray of shape (n_samples, 2)
            Probability estimates of shape (n_samples, 2), where column 0 denotes the
            probability of being normal, and column 1 denotes the probability of being an outlier.

        Raises
        ------
        RuntimeError
            If model is not yet fitted.
        """
        if self.theta is None or self.threshold is None:
            raise RuntimeError("Model is not fitted. Please call fit() before predict().")
        scores = self.decision_function(X).ravel()

        # Compute probability scores bounded by 0 and 1
        threshold_val = max(self.threshold, 1e-10)
        prob_anomaly = np.clip(scores / threshold_val, 0.0, 1.0).ravel()
        prob_normal = (1.0 - prob_anomaly).ravel()
        y_scores = np.column_stack([prob_normal, prob_anomaly])

        y_predict = (scores > self.threshold).astype(int)
        return y_predict, y_scores

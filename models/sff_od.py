"""
Spectral Fisher Framework for Outlier Detection (SFF-OD).

Projects data into an optimal low-dimensional manifold subspace that preserves
intrinsic local structures while amplifying deviations. Outliers are identified
via high Structural Deviance Scores in the projection subspace.
"""

from __future__ import annotations
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from sklearn.neighbors import NearestNeighbors

from domain.base_detector import BaseAnomalyDetector
from domain.manifold import construct_W


class SFF_OD(BaseAnomalyDetector):
    """
    Spectral Fisher Framework for Outlier Detection (SFF-OD).

    Inherits from BaseAnomalyDetector and operates directly on preprocessed features.
    """

    def __init__(
        self,
        k_neighbors: int = 10,
        contamination: float = 0.01,
        min_eigenvalue: float = 1e-6,
        gamma: float = 1e-3,
        metric: str = "binary",
        t: float = 1.0,
    ):
        """
        Parameters
        ----------
        k_neighbors : int, default=10
            Number of neighbors for building the manifold graph.
        contamination : float, default=0.01
            Expected proportion of outliers in the training set (sets decision threshold).
        min_eigenvalue : float, default=1e-6
            Constant to prevent division by zero during spectral decomposition.
        gamma : float, default=1e-3
            Regularization parameter for local diffusion scatter.
        metric : {'identity', 'binary', 'heat', 'cosine'}, default='binary'
            Graph metric utilized for constructing the weight matrix.
        t : float, default=1.0
            Bandwidth parameter for the heat kernel (if metric='heat').
        """
        self.k_neighbors = k_neighbors
        self.contamination = contamination
        self.min_eigenvalue = min_eigenvalue
        self.gamma = gamma
        self.metric = metric
        self.t = t

        self.theta: np.ndarray | None = None
        self.threshold: float | None = None
        self.nn_model: NearestNeighbors | None = None

    def _compute_manifold_matrices(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Construct intrinsic (Laplacian) scatter and global (degree) scatter matrices.
        """
        W = construct_W(X, k_neighbors=self.k_neighbors, metric=self.metric, t=self.t)

        d_vec = np.array(W.sum(axis=1)).flatten()
        D_mat = sparse.diags(d_vec)
        L = D_mat - W

        S_int = X.T @ L @ X
        S_glob = X.T @ D_mat @ X

        return S_int, S_glob

    def _compute_projection_matrix(self, S_int: np.ndarray, S_glob: np.ndarray) -> np.ndarray:
        """
        Compute optimal projection matrix Theta via regularized generalized eigen-decomposition.
        """
        eigvals_g, Q = eigh(S_glob)
        idx_g = np.argsort(eigvals_g)[::-1]
        eigvals_g = eigvals_g[idx_g]
        Q = Q[:, idx_g]

        mask = eigvals_g > self.min_eigenvalue
        Sigma_k = eigvals_g[mask]
        Q_k = Q[:, mask]
        k = len(Sigma_k)

        if k == 0:
            # Fallback for degenerate scatter matrix
            return np.eye(S_glob.shape[0], 1)

        inv_sqrt_Sigma = 1.0 / np.sqrt(Sigma_k)
        D_inv_sqrt = np.diag(inv_sqrt_Sigma)

        S_projected = D_inv_sqrt @ (Q_k.T @ S_int @ Q_k) @ D_inv_sqrt
        gamma_scaled = self.gamma * np.trace(S_projected) / k
        S_reg = S_projected + gamma_scaled * np.eye(k)

        eigvals_prime, B = eigh(S_reg)
        idx_p = np.argsort(eigvals_prime)
        B_sorted = B[:, idx_p]
        eigvals_prime_sorted = eigvals_prime[idx_p]

        inv_sqrt_prime = 1.0 / np.sqrt(np.maximum(eigvals_prime_sorted, self.min_eigenvalue))
        theta = Q_k @ D_inv_sqrt @ B_sorted @ np.diag(inv_sqrt_prime)

        return theta

    def fit(self, X_train: np.ndarray) -> "SFF_OD":
        """
        Fit SFF-OD to preprocessed normal training data.
        """
        X_train = np.asarray(X_train, dtype=np.float64)

        S_int, S_glob = self._compute_manifold_matrices(X_train)
        self.theta = self._compute_projection_matrix(S_int, S_glob)

        projected_train = self.transform(X_train)

        k_eff = min(self.k_neighbors, len(projected_train))
        k_eff = max(1, k_eff)

        self.nn_model = NearestNeighbors(
            n_neighbors=k_eff,
            algorithm="auto",
            n_jobs=-1
        ).fit(projected_train)

        distances, _ = self.nn_model.kneighbors(projected_train)
        if distances.shape[1] > 1:
            train_scores = distances[:, 1]
        else:
            train_scores = distances[:, 0]

        self.threshold = float(np.quantile(train_scores, 1.0 - self.contamination))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Project features into the learned SFF structural subspace.
        """
        if self.theta is None:
            raise RuntimeError("Model is not fitted. Please call fit() before transform().")
        X = np.asarray(X, dtype=np.float64)
        return X @ self.theta

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        Compute Structural Deviance Scores in the projection subspace.
        """
        if self.theta is None or self.nn_model is None:
            raise RuntimeError("Model is not fitted. Please call fit() before decision_function().")
        projected_test = self.transform(X)
        distances, _ = self.nn_model.kneighbors(projected_test, n_neighbors=1)
        return distances.ravel()

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Predict binary labels and probability scores.
        """
        if self.theta is None or self.threshold is None:
            raise RuntimeError("Model is not fitted. Please call fit() before predict().")
        scores = self.decision_function(X).ravel()

        threshold_val = max(self.threshold, 1e-10)
        prob_anomaly = np.clip(scores / threshold_val, 0.0, 1.0).ravel()
        prob_normal = (1.0 - prob_anomaly).ravel()
        y_scores = np.column_stack([prob_normal, prob_anomaly])

        y_predict = (scores > self.threshold).astype(int)
        return y_predict, y_scores

    def get_subspace_representations(self, X: np.ndarray) -> np.ndarray:
        """Alias for transform(X), returning coordinates in learned subspace."""
        return self.transform(X)

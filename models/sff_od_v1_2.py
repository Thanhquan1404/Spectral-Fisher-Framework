"""
Spectral Fisher Framework for Outlier Detection - Version 1.2 (SFF-OD v1.2).

Standalone model definition stored under models/ outside src/.
Ablation variant combining Algorithm 1 (two-stage global-intrinsic spectral projection)
with Algorithm 3 (Local Tangent-Plane PCA deviance scoring, Eq. 10) from
AD_with_Quan_revised_v2.pdf.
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


def _compute_tangent_score(
    z: np.ndarray,
    nbrs: np.ndarray,
    variance_ratio: float = 0.90,
) -> float:
    """
    Compute Algorithm 3 (Eq. 10) Local Tangent-Plane PCA anomaly score for a single query point.

    Parameters
    ----------
    z : ndarray of shape (r,)
        Projected query point in the learned subspace.
    nbrs : ndarray of shape (k, r)
        Projected k-nearest training neighbors.
    variance_ratio : float, default=0.90
        Threshold for cumulative explained variance to determine tangent plane dimensionality q.

    Returns
    -------
    score : float
        Combined orthogonal manifold error and out-of-boundary tangent displacement.
    """
    z_bar = np.mean(nbrs, axis=0)
    delta = z - z_bar  # shape (r,)

    # Centered local neighborhood matrix
    y_centered = nbrs - z_bar  # shape (k, r)

    # Compute SVD of centered neighborhood: Y = U * S * Vt
    try:
        _, s, vt = np.linalg.svd(y_centered, full_matrices=False)
    except np.linalg.LinAlgError:
        # Fallback to standard Euclidean distance if SVD fails to converge
        return float(np.linalg.norm(delta))

    var_sq = s ** 2
    total_var = float(np.sum(var_sq))

    if total_var <= 1e-12 or len(s) == 0:
        # Zero variance: neighborhood collapses to a single point
        return float(np.linalg.norm(delta))

    # Find smallest q explaining at least variance_ratio of local variance
    cum_var = np.cumsum(var_sq)
    q = int(np.searchsorted(cum_var, variance_ratio * total_var) + 1)
    q = max(1, min(q, len(s)))

    # Orthonormal basis for the local tangent plane U_q: shape (r, q)
    u_q = vt[:q, :].T

    # Tangent space projection: Delta_tangent = U_q^T @ Delta, shape (q,)
    delta_tangent = u_q.T @ delta
    norm_delta_tangent = float(np.linalg.norm(delta_tangent))

    # Perpendicular component: Delta_perp = (I - U_q @ U_q^T) @ Delta
    delta_perp = delta - u_q @ delta_tangent
    norm_delta_perp_sq = float(np.sum(delta_perp ** 2))

    # Tangent radius: r_k = max_{p in N_k(z)} || U_q^T (p - z_bar) ||
    nbrs_tangent = y_centered @ u_q  # shape (k, q)
    r_k = float(np.max(np.linalg.norm(nbrs_tangent, axis=1)))

    # Eq. (10): s(x) = sqrt( ||Delta_perp||^2 + max(0, ||Delta_tangent|| - r_k)^2 )
    tangent_excess = max(0.0, norm_delta_tangent - r_k)
    total_error_sq = norm_delta_perp_sq + (tangent_excess ** 2)

    return float(np.sqrt(max(0.0, total_error_sq)))


class SFF_OD_v1_2(StandaloneDetectorBase):
    """
    Spectral Fisher Framework for Outlier Detection - Version 1.2 (SFF-OD v1.2).

    Hybrid ablation model: learns the projection subspace using the two-stage
    Fisher Rayleigh quotient on (S_glob, S_int + gamma * I) (Algorithm 1),
    and computes anomaly deviance scores via Local Tangent-Plane PCA (Algorithm 3 / Eq. 10).
    """

    def __init__(
        self,
        k_neighbors: int = 10,
        contamination: float = 0.01,
        min_eigenvalue: float = 1e-6,
        gamma: float = 1e-3,
        variance_ratio: float = 0.90,
        metric: str = "binary",
        n_jobs: int = -1,
    ) -> None:
        """
        Parameters
        ----------
        k_neighbors : int, default=10
            Number of neighbors for manifold graph and local tangent planes.
        contamination : float, default=0.01
            Expected outlier proportion in nominal data for threshold calibration.
        min_eigenvalue : float, default=1e-6
            Positive floor for eigenvalue filtering during global spectral decomposition.
        gamma : float, default=1e-3
            Regularization parameter for projected intrinsic scatter.
        variance_ratio : float, default=0.90
            Explained variance threshold for local tangent plane dimensionality q.
        metric : {'identity', 'binary', 'heat', 'cosine'}, default='binary'
            Graph metric for constructing the affinity weight matrix W.
        n_jobs : int, default=-1
            Number of processor threads for graph construction and nearest neighbor queries.
        """
        self.k_neighbors = k_neighbors
        self.contamination = contamination
        self.min_eigenvalue = min_eigenvalue
        self.gamma = gamma
        self.variance_ratio = variance_ratio
        self.metric = metric
        self.n_jobs = n_jobs

        self.theta: np.ndarray | None = None
        self.threshold: float | None = None
        self.nn_model: NearestNeighbors | None = None
        self.projected_train_: np.ndarray | None = None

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
        S_glob = X.T @ (D_mat @ X)

        # Symmetrize to protect from floating point drift
        S_int = 0.5 * (S_int + S_int.T)
        S_glob = 0.5 * (S_glob + S_glob.T)

        return S_int, S_glob

    def _compute_projection_matrix(self, S_int: np.ndarray, S_glob: np.ndarray) -> np.ndarray:
        """
        Compute optimal projection matrix Theta using Algorithm 1 (two-stage Fisher Rayleigh).

        Parameters
        ----------
        S_int : ndarray of shape (d, d)
            Intrinsic scatter matrix.
        S_glob : ndarray of shape (d, d)
            Global scatter matrix.

        Returns
        -------
        theta : ndarray of shape (d, r)
            Optimal projection matrix.
        """
        # Decompose global degree scatter matrix in float64 for absolute eigenvalue stability
        eigvals_g, Q = eigh(S_glob.astype(np.float64))
        idx_g = np.argsort(eigvals_g)[::-1]
        eigvals_g = eigvals_g[idx_g]
        Q = Q[:, idx_g]

        mask = eigvals_g > self.min_eigenvalue
        Sigma_k = eigvals_g[mask]
        Q_k = Q[:, mask]
        k = len(Sigma_k)

        if k == 0:
            return np.zeros((S_glob.shape[0], 1), dtype=np.float32)

        inv_sqrt_Sigma = 1.0 / np.sqrt(Sigma_k)
        D_inv_sqrt = np.diag(inv_sqrt_Sigma)

        # Project intrinsic scatter into normalized global space
        S_projected = D_inv_sqrt @ (Q_k.T @ S_int @ Q_k) @ D_inv_sqrt

        # Regularize projected intrinsic matrix
        gamma_scaled = self.gamma * float(np.trace(S_projected)) / max(k, 1)
        S_reg = S_projected + gamma_scaled * np.eye(k, dtype=np.float64)

        # Decompose regularized intrinsic matrix in float64
        eigvals_prime, B = eigh(S_reg.astype(np.float64))
        idx_p = np.argsort(eigvals_prime)
        B_sorted = B[:, idx_p]
        eigvals_prime_sorted = eigvals_prime[idx_p]

        inv_sqrt_prime = 1.0 / np.sqrt(np.maximum(eigvals_prime_sorted, self.min_eigenvalue))
        theta = Q_k @ D_inv_sqrt @ B_sorted @ np.diag(inv_sqrt_prime)

        return theta.astype(np.float32)

    def fit(self, X_train: Any) -> "SFF_OD_v1_2":
        """
        Fit SFF-OD v1.2 to nominal training data.

        Parameters
        ----------
        X_train : ndarray of shape (n_samples, n_features)
            Training data from inlier distribution.

        Returns
        -------
        self : SFF_OD_v1_2
            Fitted detector instance.
        """
        X_arr = np.asarray(X_train, dtype=np.float32)
        n_samples = X_arr.shape[0]

        S_int, S_glob = self._compute_manifold_matrices(X_arr)
        self.theta = self._compute_projection_matrix(S_int, S_glob)

        projected_train = self.transform(X_arr)
        self.projected_train_ = projected_train

        k_eff = min(self.k_neighbors + 1, n_samples)
        self.nn_model = NearestNeighbors(
            n_neighbors=k_eff,
            algorithm="auto",
            n_jobs=self.n_jobs,
        ).fit(projected_train)

        # Calibrate decision threshold via leave-one-out nominal training scores
        train_scores = self.training_scores(X_arr)
        self.threshold = float(np.quantile(train_scores, 1.0 - self.contamination))

        return self

    def transform(self, X: Any) -> np.ndarray:
        """
        Project features into the learned two-stage Fisher projection subspace.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Features to project.

        Returns
        -------
        projected : ndarray of shape (n_samples, r)
            Subspace coordinates.
        """
        if self.theta is None:
            raise RuntimeError("Model is not fitted. Please call fit() before transform().")
        X_arr = np.asarray(X, dtype=np.float32)
        return (X_arr @ self.theta).astype(np.float32)

    def training_scores(self, X_train: Any) -> np.ndarray:
        """
        Compute leave-one-out nominal scores for training calibration.

        Parameters
        ----------
        X_train : ndarray of shape (n_samples, n_features)
            Training data.

        Returns
        -------
        scores : ndarray of shape (n_samples,)
            Deviance scores excluding self.
        """
        if self.theta is None or self.nn_model is None or self.projected_train_ is None:
            raise RuntimeError("Model is not fitted. Please call fit() before training_scores().")

        projected = self.transform(X_train)
        n_samples = len(projected)

        if n_samples <= 1:
            return np.zeros(n_samples, dtype=np.float32)

        k_query = min(self.k_neighbors + 1, n_samples)
        indices = self.nn_model.kneighbors(projected, n_neighbors=k_query, return_distance=False)

        scores = np.empty(n_samples, dtype=np.float32)
        for i in range(n_samples):
            # Exclude self at index 0
            nbr_idx = indices[i, 1:]
            nbrs = self.projected_train_[nbr_idx]
            scores[i] = _compute_tangent_score(
                projected[i],
                nbrs,
                variance_ratio=self.variance_ratio,
            )

        return scores

    def decision_function(self, X: Any) -> np.ndarray:
        """
        Compute Local Tangent-Plane PCA anomaly deviance scores (Algorithm 3 / Eq. 10).

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Features of query samples.

        Returns
        -------
        scores : ndarray of shape (n_samples,)
            Outlier scores. Higher values denote higher anomaly deviance.
        """
        if self.theta is None or self.nn_model is None or self.projected_train_ is None:
            raise RuntimeError("Model is not fitted. Please call fit() before decision_function().")

        projected_test = self.transform(X)
        n_queries = len(projected_test)

        if len(self.projected_train_) == 0 or n_queries == 0:
            return np.zeros(n_queries, dtype=np.float32)

        k_eff = min(self.k_neighbors, len(self.projected_train_))
        indices = self.nn_model.kneighbors(projected_test, n_neighbors=k_eff, return_distance=False)

        scores = np.empty(n_queries, dtype=np.float32)
        for i in range(n_queries):
            nbrs = self.projected_train_[indices[i]]
            scores[i] = _compute_tangent_score(
                projected_test[i],
                nbrs,
                variance_ratio=self.variance_ratio,
            )

        return scores

    def predict(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """
        Predict binary labels and calibrated probability estimates.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Query features.

        Returns
        -------
        y_predict : ndarray of shape (n_samples,)
            Binary class labels (1=outlier, 0=normal).
        y_scores : ndarray of shape (n_samples, 2)
            Probability array where column 0 is normal and column 1 is outlier.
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

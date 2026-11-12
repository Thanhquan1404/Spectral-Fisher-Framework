"""
Weight Matrix Construction Module for SFF-AD.

This module provides functions to construct adjacency and similarity-based weight matrices
for manifold graph construction in the Spectral Fisher Framework. Supports identity,
binary connectivity, heat kernel, and cosine similarity weighting configurations.
All returned matrices are structured in Compressed Sparse Row (CSR) format to optimize
downstream sparse matrix calculations.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.neighbors import kneighbors_graph


def construct_W(
    X: np.ndarray,
    k_neighbors: int = 10,
    metric: str = "binary",
    t: float = 1.0
) -> sparse.csr_matrix:
    """
    Construct the graph adjacency/weight matrix W for manifold learning.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        The input data matrix.
    k_neighbors : int, default=10
        The number of nearest neighbors to search for each sample.
    metric : {'identity', 'binary', 'heat', 'cosine'}, default='binary'
        The type of weights to assign to the manifold graph edges:
        - 'identity': Returns an identity matrix.
        - 'binary': Connections are represented as 1s, non-connections as 0s.
        - 'heat': Applies the Heat (Gaussian) kernel weight exp(-d^2 / t).
        - 'cosine': Computes the Cosine similarity on the neighborhood graph.
    t : float, default=1.0
        The bandwidth parameter for the heat kernel. Only utilized if metric='heat'.

    Returns
    -------
    W : csr_matrix of shape (n_samples, n_samples)
        The symmetric neighborhood graph weight matrix in Compressed Sparse Row (CSR) format.

    Raises
    ------
    ValueError
        If an unsupported metric configuration is specified.
    """
    n_samples = X.shape[0]

    # Handle the trivial identity configuration
    if metric == "identity":
        return sparse.eye(n_samples, format="csr")

    # Guard against unsupported weight configurations
    valid_metrics = {"binary", "heat", "cosine"}
    if metric not in valid_metrics:
        raise ValueError(
            f"Unsupported weight matrix metric '{metric}'. "
            f"Valid options are: {sorted(valid_metrics | {'identity'})}"
        )

    # Resolve effective number of neighbors, bounded by total samples (excluding self)
    k_eff = min(k_neighbors, n_samples - 1)
    if k_eff <= 0:
        return sparse.csr_matrix((n_samples, n_samples))

    if metric == "binary":
        # Construct connectivity graph using k-nearest neighbors
        W = kneighbors_graph(X, n_neighbors=k_eff, mode="connectivity", include_self=False)
        # Ensure symmetric graph property by taking element-wise minimum with transpose
        W = W.minimum(W.T)
        return W.tocsr()

    elif metric == "heat":
        # Extract distances to nearest neighbors
        W_dist = kneighbors_graph(X, n_neighbors=k_eff, mode="distance", include_self=False)
        # Calculate heat kernel value for computed distances
        W_data = np.exp(-(W_dist.data ** 2) / t)
        W = sparse.csr_matrix((W_data, W_dist.indices, W_dist.indptr), shape=W_dist.shape)
        W = W.minimum(W.T)
        return W.tocsr()

    elif metric == "cosine":
        # Build neighbor graph topology
        adj = kneighbors_graph(X, n_neighbors=k_eff, mode="connectivity", include_self=False)
        adj = adj.tocsr()

        # Compute sample norms with numeric protection against division by zero
        norms = np.linalg.norm(X, axis=1)
        norms[norms == 0.0] = 1e-10
        X_normalized = X / norms[:, np.newaxis]

        # Extract active edge indices
        rows, cols = adj.nonzero()
        # Compute cosine similarity as dot product on normalized coordinate arrays
        cos_similarities = np.sum(X_normalized[rows] * X_normalized[cols], axis=1)

        # Generate sparse weight matrix
        W = sparse.csr_matrix((cos_similarities, (rows, cols)), shape=(n_samples, n_samples))
        W = W.minimum(W.T)
        return W.tocsr()

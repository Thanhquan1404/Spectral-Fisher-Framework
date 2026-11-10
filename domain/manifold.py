"""
Weight Matrix Construction Module for Manifold Learning.

Constructs adjacency and similarity-based weight matrices for manifold graph
learning in the Spectral Fisher Framework. Supports identity, binary connectivity,
heat kernel, and cosine similarity metrics.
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
        The input feature matrix.
    k_neighbors : int, default=10
        The number of nearest neighbors for each sample.
    metric : {'identity', 'binary', 'heat', 'cosine'}, default='binary'
        The type of weights to assign to graph edges:
        - 'identity': Returns sparse identity matrix.
        - 'binary': Connectivity indicator (1 if neighbor, 0 otherwise).
        - 'heat': Gaussian heat kernel exp(-d^2 / t).
        - 'cosine': Cosine similarity on the neighborhood graph.
    t : float, default=1.0
        Bandwidth parameter for the heat kernel.

    Returns
    -------
    W : csr_matrix of shape (n_samples, n_samples)
        Symmetric neighborhood weight matrix in Compressed Sparse Row format.
    """
    n_samples = X.shape[0]

    if metric == "identity":
        return sparse.eye(n_samples, format="csr")

    valid_metrics = {"binary", "heat", "cosine"}
    if metric not in valid_metrics:
        raise ValueError(
            f"Unsupported weight matrix metric '{metric}'. "
            f"Valid options are: {sorted(valid_metrics | {'identity'})}"
        )

    k_eff = min(k_neighbors, n_samples - 1)
    if k_eff <= 0:
        return sparse.csr_matrix((n_samples, n_samples))

    if metric == "binary":
        W = kneighbors_graph(X, n_neighbors=k_eff, mode="connectivity", include_self=False)
        W = W.minimum(W.T)
        return W.tocsr()

    elif metric == "heat":
        W_dist = kneighbors_graph(X, n_neighbors=k_eff, mode="distance", include_self=False)
        t_safe = max(t, 1e-10)
        W_data = np.exp(-(W_dist.data ** 2) / t_safe)
        W = sparse.csr_matrix((W_data, W_dist.indices, W_dist.indptr), shape=W_dist.shape)
        W = W.minimum(W.T)
        return W.tocsr()

    elif metric == "cosine":
        adj = kneighbors_graph(X, n_neighbors=k_eff, mode="connectivity", include_self=False).tocsr()
        norms = np.linalg.norm(X, axis=1)
        norms[norms == 0.0] = 1e-10
        X_normalized = X / norms[:, np.newaxis]

        rows, cols = adj.nonzero()
        cos_similarities = np.sum(X_normalized[rows] * X_normalized[cols], axis=1)
        W = sparse.csr_matrix((cos_similarities, (rows, cols)), shape=(n_samples, n_samples))
        W = W.minimum(W.T)
        return W.tocsr()

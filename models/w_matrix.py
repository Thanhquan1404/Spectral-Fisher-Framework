"""
Weight Matrix Construction Module for SFF-OD.

Constructs adjacency and similarity-based weight matrices for manifold graph
construction in the Spectral Fisher Framework. Supports identity, binary connectivity,
heat kernel, and cosine similarity weighting configurations.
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
    t: float = 1.0,
    n_jobs: int = -1,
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

    if metric == "identity":
        return sparse.identity(n_samples, format="csr", dtype=np.float64)

    if metric == "binary":
        W = kneighbors_graph(
            X,
            n_neighbors=k_neighbors,
            mode="connectivity",
            include_self=False,
            n_jobs=n_jobs,
        )
        W = 0.5 * (W + W.T)
        return W.tocsr()

    if metric == "heat":
        dist_graph = kneighbors_graph(
            X,
            n_neighbors=k_neighbors,
            mode="distance",
            include_self=False,
            n_jobs=n_jobs,
        )
        dist_graph.data = np.exp(-1.0 * (dist_graph.data ** 2) / t)
        W = 0.5 * (dist_graph + dist_graph.T)
        return W.tocsr()

    if metric == "cosine":
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        X_normalized = X / norms

        conn_graph = kneighbors_graph(
            X_normalized,
            n_neighbors=k_neighbors,
            mode="connectivity",
            include_self=False,
            n_jobs=n_jobs,
        )
        cos_sim = conn_graph.multiply(X_normalized @ X_normalized.T)
        W = 0.5 * (cos_sim + cos_sim.T)
        return W.tocsr()

    raise ValueError(
        f"Unsupported metric: {metric!r}. Expected one of: "
        f"['identity', 'binary', 'heat', 'cosine']."
    )

"""
Dual-Vector Model for Anomaly Detection (DVM-AD) Adapter.

Implements BaseAnomalyDetector, supporting scikit-learn compatible
fit, decision_function, and predict methods.
"""

from __future__ import annotations
import numpy as np
from domain.base_detector import BaseAnomalyDetector

try:
    import faiss
    FAISS_AVAILABLE = True
except Exception:
    FAISS_AVAILABLE = False


class DVM_AD_Adapter(BaseAnomalyDetector):
    """
    Dual-Vector Model for Outlier Detection (DVM-AD).
    """

    def __init__(
        self,
        mode: str = "both",
        eps: float = 0.1,
        artificial_mode: str = "max",
        use_faiss: bool = True,
        faiss_float32: bool = True,
        chunk_size: int = 4096,
        contamination: float = 0.01
    ):
        assert mode in {"min", "max", "both"}
        assert artificial_mode in {"max", "min", "farthest"}
        assert 0.0 < eps < 0.5, "eps should be in (0, 0.5) for two-tailed selection."

        self.mode = mode
        self.eps = float(eps)
        self.artificial_mode = artificial_mode
        self.use_faiss = bool(use_faiss) and FAISS_AVAILABLE
        self.faiss_float32 = bool(faiss_float32)
        self.chunk_size = int(chunk_size)
        self.contamination = float(contamination)

        self.npd: np.ndarray | None = None
        self.basepoint_X: np.ndarray | None = None
        self.threshold: float | None = None
        self.faiss_index = None

    def _construct_reference_point(self, X: np.ndarray) -> np.ndarray:
        if self.artificial_mode == "max":
            return np.max(X, axis=0)
        if self.artificial_mode == "min":
            return np.min(X, axis=0)
        if self.artificial_mode == "farthest":
            mu = np.mean(X, axis=0)
            idx = np.argmax(np.linalg.norm(X - mu, axis=1))
            return X[idx]
        raise ValueError("Invalid artificial_mode")

    def compute_discriminants(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        n, d = X.shape
        classes = np.unique(y)

        # Total scatter
        mu_total = np.mean(X, axis=0)
        X_centered = X - mu_total
        S_t = X_centered.T @ X_centered

        # SVD of total scatter
        U, s, Vt = np.linalg.svd(S_t, full_matrices=False)
        tol = 1e-12
        mask_s = s > tol
        if not np.any(mask_s):
            return np.eye(d, 1)

        Q_S = U[:, mask_s] / np.sqrt(s[mask_s])

        # Between-class scatter
        S_b = np.zeros((d, d), dtype=np.float64)
        for c in classes:
            Xc = X[y == c]
            nc = Xc.shape[0]
            if nc == 0:
                continue
            mu_c = np.mean(Xc, axis=0)
            diff = (mu_c - mu_total).reshape(-1, 1)
            S_b += nc * (diff @ diff.T)

        K = Q_S.T @ S_b @ Q_S
        eigvals, eigvecs = np.linalg.eigh(K)

        eps = self.eps
        if self.mode == "max":
            mask = eigvals > (1.0 - eps)
        elif self.mode == "min":
            mask = eigvals < eps
        elif self.mode == "both":
            mask = (eigvals < eps) | (eigvals > (1.0 - eps))
        else:
            mask = np.ones_like(eigvals, dtype=bool)

        if not np.any(mask):
            mask = np.ones_like(eigvals, dtype=bool)

        theta = Q_S @ eigvecs[:, mask]
        return theta

    def fit(self, X_train: np.ndarray) -> "DVM_AD_Adapter":
        X_train = np.asarray(X_train, dtype=np.float64)
        n, d = X_train.shape

        y_train = np.zeros(n, dtype=int)
        x_ref = self._construct_reference_point(X_train)

        X_aug = np.vstack([X_train, x_ref])
        y_aug = np.hstack([y_train, 1])

        self.npd = self.compute_discriminants(X_aug, y_aug)

        Z_aug = X_aug @ self.npd
        if self.faiss_float32:
            Z_aug = Z_aug.astype(np.float32)
        self.basepoint_X = Z_aug

        if self.use_faiss and FAISS_AVAILABLE:
            m = self.basepoint_X.shape[1]
            index = faiss.IndexFlatL2(m)
            index.add(self.basepoint_X.astype(np.float32))
            self.faiss_index = index

        # Compute training scores to establish decision threshold
        train_scores = self.decision_function(X_train)
        self.threshold = float(np.quantile(train_scores, 1.0 - self.contamination))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.npd is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        return np.asarray(X, dtype=np.float64) @ self.npd

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.basepoint_X is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        Z = self.transform(X)
        if self.faiss_float32:
            Z = Z.astype(np.float32)

        if self.use_faiss and self.faiss_index is not None:
            D, _ = self.faiss_index.search(Z.astype(np.float32), k=1)
            return np.sqrt(np.maximum(D[:, 0], 0.0)).ravel()

        # Chunked min L2 distance to basepoints
        A = np.asarray(Z)
        B = np.asarray(self.basepoint_X)
        nA = A.shape[0]
        norm_B = np.sum(B ** 2, axis=1)[None, :]
        out = np.empty(nA, dtype=A.dtype)

        for s in range(0, nA, self.chunk_size):
            e = min(s + self.chunk_size, nA)
            Ac = A[s:e]
            norm_A = np.sum(Ac ** 2, axis=1)[:, None]
            dot = Ac @ B.T
            dist2 = norm_A + norm_B - 2.0 * dot
            out[s:e] = np.sqrt(np.maximum(dist2.min(axis=1), 0.0))

        return out.ravel()

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scores = self.decision_function(X)
        thresh = max(self.threshold if self.threshold is not None else 1.0, 1e-10)

        prob_anomaly = np.clip(scores / thresh, 0.0, 1.0).ravel()
        prob_normal = (1.0 - prob_anomaly).ravel()
        y_scores = np.column_stack([prob_normal, prob_anomaly])

        y_predict = (scores > thresh).astype(int)
        return y_predict, y_scores

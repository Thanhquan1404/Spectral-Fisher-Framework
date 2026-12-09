"""
Deep Representation Learning for Anomaly Detection (DRL-AD) Adapter.

Wraps the DRLAD neural architecture in a scikit-learn compatible
BaseAnomalyDetector estimator.
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from ._base import StandaloneDetectorBase


class _TorchDataset(Dataset):
    def __init__(self, data: np.ndarray):
        self.data = np.asarray(data, dtype=np.float32)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return torch.from_numpy(self.data[idx]).float()


def _random_orthogonal_vectors(num_vectors: int, vector_dim: int) -> np.ndarray:
    while True:
        random_matrix = np.random.randn(num_vectors, vector_dim)
        if np.linalg.matrix_rank(random_matrix) == num_vectors:
            break

    orthogonal_vectors = np.zeros((num_vectors, vector_dim), dtype=np.float32)
    for i in range(num_vectors):
        v = random_matrix[i].astype(np.float32)
        for j in range(i):
            v = v - np.dot(v, orthogonal_vectors[j]) * orthogonal_vectors[j]
        orthogonal_vectors[i] = v / (np.linalg.norm(v) + 1e-12)
    return orthogonal_vectors


class _DRLADNetwork(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 128,
        en_nlayers: int = 3,
        basis_vector_num: int = 5,
        diversity: bool = True,
        device: str = "cpu"
    ):
        super().__init__()
        self.device = device
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.basis_vector_num = basis_vector_num

        if not diversity:
            init_b = np.random.rand(basis_vector_num, hidden_dim).astype(np.float32)
        else:
            init_b = _random_orthogonal_vectors(basis_vector_num, hidden_dim)

        self.basis_vector = nn.Parameter(
            torch.tensor(init_b, dtype=torch.float32),
            requires_grad=False
        )

        # Phi projection
        phi_layers = []
        dim = in_features
        for _ in range(en_nlayers - 2):
            phi_layers.append(nn.Linear(dim, hidden_dim, bias=False))
            phi_layers.append(nn.LeakyReLU(0.2, inplace=True))
            dim = hidden_dim
        phi_layers.append(nn.Linear(dim, basis_vector_num, bias=False))
        self.phi = nn.Sequential(*phi_layers)

        # Encoder
        enc_layers = []
        dim = in_features
        for _ in range(en_nlayers - 1):
            enc_layers.append(nn.Linear(dim, hidden_dim, bias=False))
            enc_layers.append(nn.LeakyReLU(0.2, inplace=True))
            dim = hidden_dim
        self.encoder = nn.Sequential(*enc_layers)

        self.to(self.device)

    def score(self, X: torch.Tensor) -> torch.Tensor:
        X = X.to(self.device)
        h = self.encoder(X)
        weight = F.softmax(self.phi(X), dim=1)
        h_basis = weight @ self.basis_vector
        mse = F.mse_loss(h, h_basis, reduction="none")
        return mse.sum(dim=1)


class DRLAD_Adapter(StandaloneDetectorBase):
    """Scikit-learn compatible wrapper for DRLAD."""

    def __init__(
        self,
        epochs: int = 50,
        batch_size: int = 64,
        lr: float = 0.001,
        hidden_dim: int = 128,
        basis_vector_num: int = 5,
        contamination: float = 0.01,
        device: str = "auto",
        random_seed: int = 42
    ):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.hidden_dim = hidden_dim
        self.basis_vector_num = basis_vector_num
        self.contamination = contamination
        self.device_pref = device
        self.random_seed = random_seed

        self.net: _DRLADNetwork | None = None
        self.resolved_device: str = "cpu"
        self.threshold: float | None = None

    def _get_device(self) -> str:
        if self.device_pref != "auto":
            return self.device_pref
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def fit(self, X_train: np.ndarray) -> "DRLAD_Adapter":
        X_train = np.asarray(X_train, dtype=np.float32)
        n_samples, in_features = X_train.shape
        self.resolved_device = self._get_device()

        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)

        self.net = _DRLADNetwork(
            in_features=in_features,
            hidden_dim=self.hidden_dim,
            basis_vector_num=self.basis_vector_num,
            device=self.resolved_device,
        )

        effective_bs = max(1, min(self.batch_size, n_samples))
        use_fused = "cuda" in self.resolved_device and torch.cuda.is_available() and hasattr(optim.Adam, "fused")
        opt_kwargs: dict[str, Any] = {"lr": self.lr}
        if use_fused:
            opt_kwargs["fused"] = True
        optimizer = optim.Adam(self.net.parameters(), **opt_kwargs)

        # Keep training dataset strictly in Host RAM and stream mini-batches to GPU.
        X_cpu = torch.from_numpy(np.ascontiguousarray(X_train, dtype=np.float32))

        self.net.train()
        for _ in range(self.epochs):
            perm_cpu = torch.randperm(n_samples)
            for i in range(0, n_samples, effective_bs):
                batch = X_cpu[perm_cpu[i : i + effective_bs]].to(self.resolved_device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = self.net.score(batch).mean()
                loss.backward()
                optimizer.step()

        train_scores = self.decision_function(X_train)
        self.threshold = float(np.quantile(train_scores, 1.0 - self.contamination))
        return self

    def offload_to_cpu(self) -> None:
        """Move PyTorch weights to Host RAM so cached models occupy 0 VRAM."""
        if self.net is not None:
            self.net.to("cpu")
            self.net.device = "cpu"
        self.resolved_device = "cpu"

    def release_resources(self) -> None:
        """Release PyTorch module references from GPU/RAM."""
        self.net = None

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        self.net.eval()
        X_arr = np.asarray(X, dtype=np.float32)
        n_samples = len(X_arr)
        eval_bs = 2048

        scores_list = []
        with torch.no_grad():
            for i in range(0, n_samples, eval_bs):
                batch = torch.from_numpy(X_arr[i : i + eval_bs]).to(self.resolved_device)
                s = self.net.score(batch).cpu().numpy()
                scores_list.append(s)

        return np.concatenate(scores_list, axis=0).ravel() if scores_list else np.empty(0, dtype=np.float32)

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scores = self.decision_function(X)
        thresh = max(self.threshold if self.threshold is not None else 1.0, 1e-10)

        prob_anomaly = np.clip(scores / thresh, 0.0, 1.0).ravel()
        prob_normal = (1.0 - prob_anomaly).ravel()
        y_scores = np.column_stack([prob_normal, prob_anomaly])

        y_predict = (scores > thresh).astype(int)
        return y_predict, y_scores

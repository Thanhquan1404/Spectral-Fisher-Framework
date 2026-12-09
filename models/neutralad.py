"""
NeuTraL-AD (Neural Transformation Learning for Anomaly Detection) Adapter.

Wraps the PyTorch NeuTraL-AD architecture in a scikit-learn compatible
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


class _NeuTraLADNetwork(nn.Module):
    def __init__(
        self,
        in_features: int,
        fc_1_out: int = 128,
        fc_last_out: int = 32,
        compression_unit: int = 16,
        n_transforms: int = 4,
        n_layers: int = 3,
        temperature: float = 0.07,
        device: str = "cpu"
    ):
        super().__init__()
        self.device = device
        self.in_features = in_features
        self.n_transforms = n_transforms
        self.temperature = temperature
        self.fc_1_out = fc_1_out
        self.fc_last_out = fc_last_out
        self.compression_unit = compression_unit
        self.n_layers = n_layers

        # Encoder layers
        out_dims = [0] * self.n_layers
        out_feats = self.fc_1_out
        for i in range(self.n_layers - 1):
            out_dims[i] = max(16, out_feats)
            out_feats -= self.compression_unit
        out_dims[-1] = self.fc_last_out

        enc = []
        prev_dim = in_features
        for dim in out_dims:
            enc.append(nn.Linear(prev_dim, dim))
            enc.append(nn.ReLU())
            prev_dim = dim
        self.enc = nn.Sequential(*enc[:-1]).to(self.device)

        # Transformation masks
        self.masks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_features, in_features, bias=False),
                nn.Sigmoid()
            ).to(self.device)
            for _ in range(n_transforms)
        ])
        self.register_buffer(
            "mask_not_k",
            (~torch.eye(self.n_transforms, dtype=torch.bool)).float(),
        )
        self.to(self.device)

    def _compute_xk(self, X: torch.Tensor) -> torch.Tensor:
        transformed = [mask(X) * X for mask in self.masks]
        return torch.stack(transformed, dim=0)

    def score(self, X: torch.Tensor) -> torch.Tensor:
        X = X.to(self.device)
        Xk = self._compute_xk(X).permute((1, 0, 2))  # (B, K, D)

        Zk = self.enc(Xk)
        Zk = F.normalize(Zk, dim=-1)

        Z = self.enc(X)
        Z = F.normalize(Z, dim=-1)

        # Pairwise cosine similarities
        hij = F.cosine_similarity(Zk.unsqueeze(2), Zk.unsqueeze(1), dim=3)
        exp_hij = torch.exp(hij / self.temperature)

        hx_xk = F.cosine_similarity(Z.unsqueeze(1), Zk, dim=2)
        exp_hx_xk = torch.exp(hx_xk / self.temperature)

        denominator = exp_hx_xk + (self.mask_not_k * exp_hij).sum(dim=2)
        scores_v = exp_hx_xk / (denominator + 1e-10)
        return (-torch.log(scores_v + 1e-10)).sum(dim=1)


class NeuTraLAD_Adapter(StandaloneDetectorBase):
    """Scikit-learn compatible wrapper for NeuTraL-AD."""

    def __init__(
        self,
        epochs: int = 50,
        batch_size: int = 64,
        lr: float = 0.001,
        n_transforms: int = 4,
        temperature: float = 0.07,
        contamination: float = 0.01,
        device: str = "auto"
    ):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.n_transforms = n_transforms
        self.temperature = temperature
        self.contamination = contamination
        self.device_pref = device

        self.net: _NeuTraLADNetwork | None = None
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

    def fit(self, X_train: np.ndarray) -> "NeuTraLAD_Adapter":
        X_train = np.asarray(X_train, dtype=np.float32)
        n_samples, in_features = X_train.shape
        self.resolved_device = self._get_device()

        self.net = _NeuTraLADNetwork(
            in_features=in_features,
            n_transforms=self.n_transforms,
            temperature=self.temperature,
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
                score_tensor = self.net.score(batch)
                scores_list.append(score_tensor.cpu().numpy())

        return np.concatenate(scores_list, axis=0).ravel() if scores_list else np.empty(0, dtype=np.float32)

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scores = self.decision_function(X)
        thresh = max(self.threshold if self.threshold is not None else 1.0, 1e-10)

        prob_anomaly = np.clip(scores / thresh, 0.0, 1.0).ravel()
        prob_normal = (1.0 - prob_anomaly).ravel()
        y_scores = np.column_stack([prob_normal, prob_anomaly])

        y_predict = (scores > thresh).astype(int)
        return y_predict, y_scores

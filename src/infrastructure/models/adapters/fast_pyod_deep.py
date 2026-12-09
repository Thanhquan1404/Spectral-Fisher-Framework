"""Accelerated, crash-resilient drop-in replacements for PyOD deep models on CUDA.

Includes:
- AcceleratedDeepSVDD: Pure PyTorch DeepSVDD executing on CUDA/GPU with Fused Adam.
- AcceleratedAutoEncoder: PyTorch AutoEncoder with dynamic batch sizing fixing 15_Hepatitis crash.
- AcceleratedDIF: Vectorized CSR/NumPy scoring for Deep Isolation Forest.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from pyod.models.base import BaseDetector
from pyod.models.dif import DIF


class _DeepSVDDNetwork(nn.Module):
    """PyTorch representation network for Deep SVDD matching PyOD InnerDeepSVDD."""

    def __init__(
        self,
        n_features: int,
        hidden_neurons: list[int] | None = None,
        dropout_rate: float = 0.2,
    ) -> None:
        super().__init__()
        neurons = hidden_neurons or [64, 32]
        layers: list[nn.Module] = []

        # First layer
        layers.append(nn.Linear(n_features, neurons[0], bias=False))
        layers.append(nn.ReLU())

        # Intermediate layers
        for i in range(1, len(neurons) - 1):
            layers.append(nn.Linear(neurons[i - 1], neurons[i], bias=False))
            layers.append(nn.ReLU())
            if dropout_rate > 0.0:
                layers.append(nn.Dropout(dropout_rate))

        # Output layer
        if len(neurons) > 1:
            layers.append(nn.Linear(neurons[-2], neurons[-1], bias=False))
            layers.append(nn.ReLU())

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class AcceleratedDeepSVDD(BaseDetector):
    """CUDA-accelerated Deep SVDD adhering to PyOD BaseDetector contract."""

    def __init__(
        self,
        epochs: int = 50,
        batch_size: int = 64,
        lr: float = 0.001,
        hidden_neurons: list[int] | None = None,
        dropout_rate: float = 0.2,
        contamination: float = 0.1,
        device: str = "auto",
        random_state: int | None = 42,
    ) -> None:
        super().__init__(contamination=contamination)
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.hidden_neurons = hidden_neurons or [64, 32]
        self.dropout_rate = dropout_rate
        self.device = device
        self.random_state = random_state

        self.net: _DeepSVDDNetwork | None = None
        self.c: torch.Tensor | None = None
        self.resolved_device: torch.device = torch.device("cpu")
        self.threshold_: float = 0.0
        self.decision_scores_: np.ndarray | None = None

    def _resolve_device(self) -> torch.device:
        if self.device != "auto":
            return torch.device(self.device)
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def fit(self, X: np.ndarray, y: Any = None) -> "AcceleratedDeepSVDD":
        if self.random_state is not None:
            torch.manual_seed(self.random_state)
            np.random.seed(self.random_state)

        X_arr = np.asarray(X, dtype=np.float32)
        n_samples, n_features = X_arr.shape
        self.resolved_device = self._resolve_device()

        self.net = _DeepSVDDNetwork(
            n_features=n_features,
            hidden_neurons=self.hidden_neurons,
            dropout_rate=self.dropout_rate,
        ).to(self.resolved_device)

        # Keep training dataset strictly in Host RAM and stream mini-batches to GPU.
        X_cpu = torch.from_numpy(np.ascontiguousarray(X_arr, dtype=np.float32))

        # Initialize center c to mean representation via chunked Host-RAM streaming
        self.net.eval()
        with torch.no_grad():
            eval_bs = 2048
            sum_rep: torch.Tensor | None = None
            for i in range(0, n_samples, eval_bs):
                chunk = X_cpu[i : i + eval_bs].to(self.resolved_device, non_blocking=True)
                rep = self.net(chunk)
                chunk_sum = torch.sum(rep, dim=0)
                sum_rep = chunk_sum if sum_rep is None else (sum_rep + chunk_sum)
            self.c = sum_rep / float(max(1, n_samples))
            eps = 0.1
            self.c[(torch.abs(self.c) < eps) & (self.c < 0)] = -eps
            self.c[(torch.abs(self.c) < eps) & (self.c > 0)] = eps

        effective_bs = max(1, min(self.batch_size, n_samples))
        use_fused = self.resolved_device.type == "cuda" and hasattr(torch.optim.Adam, "fused")
        opt_kwargs: dict[str, Any] = {"lr": self.lr, "weight_decay": 1e-6}
        if use_fused:
            opt_kwargs["fused"] = True
        optimizer = optim.Adam(self.net.parameters(), **opt_kwargs)

        best_loss = float("inf")
        best_state = None

        self.net.train()
        for _ in range(self.epochs):
            perm_cpu = torch.randperm(n_samples)
            epoch_loss = 0.0
            for i in range(0, n_samples, effective_bs):
                idx_cpu = perm_cpu[i : i + effective_bs]
                batch = X_cpu[idx_cpu].to(self.resolved_device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                rep = self.net(batch)
                dist = torch.sum((rep - self.c) ** 2, dim=1)
                loss = torch.mean(dist)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item())

            if epoch_loss < best_loss:
                best_loss = epoch_loss
                best_state = {k: v.cpu().clone() for k, v in self.net.state_dict().items()}

        if best_state is not None:
            self.net.load_state_dict({k: v.to(self.resolved_device) for k, v in best_state.items()})

        self.decision_scores_ = self.decision_function(X_arr)
        self.threshold_ = float(np.quantile(self.decision_scores_, 1.0 - self.contamination))
        return self

    def offload_to_cpu(self) -> None:
        """Move PyTorch weights and buffers to Host RAM so cached models occupy 0 VRAM."""
        if self.net is not None:
            self.net.to("cpu")
        if self.c is not None:
            self.c = self.c.cpu()
        self.resolved_device = torch.device("cpu")

    def release_resources(self) -> None:
        """Release PyTorch module references from GPU/RAM."""
        self.net = None
        self.c = None
        self.decision_scores_ = None

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.net is None or self.c is None:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        self.net.eval()
        X_arr = np.asarray(X, dtype=np.float32)
        n_samples = len(X_arr)
        eval_bs = 2048

        scores_list: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, n_samples, eval_bs):
                batch = torch.from_numpy(X_arr[i : i + eval_bs]).to(self.resolved_device)
                rep = self.net(batch)
                dist = torch.sum((rep - self.c) ** 2, dim=1)
                scores_list.append(dist.cpu().numpy())

        return np.concatenate(scores_list, axis=0).ravel() if scores_list else np.empty(0, dtype=np.float32)


class _LinearBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        batch_norm: bool = True,
        dropout_rate: float = 0.2,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(in_dim, out_dim)]
        if batch_norm:
            layers.append(nn.BatchNorm1d(out_dim))
        layers.append(nn.ReLU())
        if dropout_rate > 0.0:
            layers.append(nn.Dropout(dropout_rate))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _AutoEncoderNetwork(nn.Module):
    """AutoEncoder architecture matching PyOD AutoEncoderModel."""

    def __init__(
        self,
        feature_size: int,
        hidden_neuron_list: list[int] | None = None,
        batch_norm: bool = True,
        dropout_rate: float = 0.2,
    ) -> None:
        super().__init__()
        hidden_list = hidden_neuron_list or [64, 32]

        enc_layers: list[nn.Module] = []
        last_dim = feature_size
        for h_dim in hidden_list:
            enc_layers.append(_LinearBlock(last_dim, h_dim, batch_norm, dropout_rate))
            last_dim = h_dim
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers: list[nn.Module] = []
        for h_dim in reversed(hidden_list[:-1]):
            dec_layers.append(_LinearBlock(last_dim, h_dim, batch_norm, dropout_rate))
            last_dim = h_dim
        dec_layers.append(nn.Linear(last_dim, feature_size))
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class AcceleratedAutoEncoder(BaseDetector):
    """CUDA-accelerated, crash-resilient AutoEncoder fixing 15_Hepatitis bug."""

    def __init__(
        self,
        epoch_num: int = 50,
        batch_size: int = 64,
        lr: float = 0.001,
        hidden_neuron_list: list[int] | None = None,
        batch_norm: bool = True,
        dropout_rate: float = 0.2,
        contamination: float = 0.1,
        device: str = "auto",
        random_state: int | None = 42,
    ) -> None:
        super().__init__(contamination=contamination)
        self.epoch_num = epoch_num
        self.batch_size = batch_size
        self.lr = lr
        self.hidden_neuron_list = hidden_neuron_list or [64, 32]
        self.batch_norm = batch_norm
        self.dropout_rate = dropout_rate
        self.device = device
        self.random_state = random_state

        self.net: _AutoEncoderNetwork | None = None
        self.resolved_device: torch.device = torch.device("cpu")
        self.threshold_: float = 0.0
        self.decision_scores_: np.ndarray | None = None

    def _resolve_device(self) -> torch.device:
        if self.device != "auto":
            return torch.device(self.device)
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def fit(self, X: np.ndarray, y: Any = None) -> "AcceleratedAutoEncoder":
        if self.random_state is not None:
            torch.manual_seed(self.random_state)
            np.random.seed(self.random_state)

        X_arr = np.asarray(X, dtype=np.float32)
        n_samples, n_features = X_arr.shape
        self.resolved_device = self._resolve_device()

        # Disable batch_norm if n_samples <= 2 to avoid single-element BN crash
        effective_bn = self.batch_norm and n_samples > 3

        self.net = _AutoEncoderNetwork(
            feature_size=n_features,
            hidden_neuron_list=self.hidden_neuron_list,
            batch_norm=effective_bn,
            dropout_rate=self.dropout_rate,
        ).to(self.resolved_device)

        # Keep training dataset strictly in Host RAM and stream mini-batches to GPU.
        X_cpu = torch.from_numpy(np.ascontiguousarray(X_arr, dtype=np.float32))

        # Resilient batch sizing preventing empty DataLoader or single-sample BN collapse
        effective_bs = max(1, min(self.batch_size, n_samples))
        use_fused = self.resolved_device.type == "cuda" and hasattr(torch.optim.Adam, "fused")
        opt_kwargs: dict[str, Any] = {"lr": self.lr, "weight_decay": 1e-5}
        if use_fused:
            opt_kwargs["fused"] = True
        optimizer = optim.Adam(self.net.parameters(), **opt_kwargs)

        self.net.train()
        for _ in range(self.epoch_num):
            perm_cpu = torch.randperm(n_samples)
            # Never drop all batches! Only drop single trailing item if n_samples > effective_bs
            for i in range(0, n_samples, effective_bs):
                batch_indices = perm_cpu[i : i + effective_bs]
                # If trailing batch has size 1 and we have other samples, skip trailing 1 to prevent BN error
                if len(batch_indices) == 1 and n_samples > 1 and effective_bn:
                    continue
                batch = X_cpu[batch_indices].to(self.resolved_device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                recon = self.net(batch)
                loss = F.mse_loss(recon, batch)
                loss.backward()
                optimizer.step()

        self.decision_scores_ = self.decision_function(X_arr)
        self.threshold_ = float(np.quantile(self.decision_scores_, 1.0 - self.contamination))
        return self

    def offload_to_cpu(self) -> None:
        """Move PyTorch weights to Host RAM so cached models occupy 0 VRAM."""
        if self.net is not None:
            self.net.to("cpu")
        self.resolved_device = torch.device("cpu")

    def release_resources(self) -> None:
        """Release PyTorch module references from GPU/RAM."""
        self.net = None
        self.decision_scores_ = None

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        self.net.eval()
        X_arr = np.asarray(X, dtype=np.float32)
        n_samples = len(X_arr)
        eval_bs = 2048

        scores_list: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, n_samples, eval_bs):
                batch = torch.from_numpy(X_arr[i : i + eval_bs]).to(self.resolved_device)
                recon = self.net(batch)
                err = torch.sum((recon - batch) ** 2, dim=1)
                scores_list.append(err.cpu().numpy())

        return np.concatenate(scores_list, axis=0).ravel() if scores_list else np.empty(0, dtype=np.float32)


class AcceleratedDIF(DIF):
    """Deep Isolation Forest with vectorized sparse dot products scoring and CPU multi-threading."""

    def __init__(
        self,
        batch_size: int = 1024,
        representation_dim: int = 20,
        hidden_neurons: list[int] | None = None,
        hidden_activation: str = "tanh",
        skip_connection: bool = False,
        n_ensemble: int = 50,
        n_estimators: int = 6,
        max_samples: int = 256,
        contamination: float = 0.1,
        random_state: int | None = None,
        device: str | None = None,
        n_jobs: int = 10,
    ) -> None:
        super().__init__(
            batch_size=batch_size,
            representation_dim=representation_dim,
            hidden_neurons=hidden_neurons,
            hidden_activation=hidden_activation,
            skip_connection=skip_connection,
            n_ensemble=n_ensemble,
            n_estimators=n_estimators,
            max_samples=max_samples,
            contamination=contamination,
            random_state=random_state,
            device=device,
        )
        self.n_jobs = n_jobs

    def fit(self, X: np.ndarray, y: Any = None) -> "AcceleratedDIF":
        """Fit detector using multi-threaded IsolationForest workers across CPU cores."""
        from sklearn.ensemble import IsolationForest
        from sklearn.preprocessing import MinMaxScaler
        from sklearn.utils import check_array
        from pyod.models.dif import MLPnet

        X = check_array(X)
        self._set_n_classes(y)
        n_samples, n_features = X.shape[0], X.shape[1]

        self.minmax_scaler = MinMaxScaler()
        self.minmax_scaler.fit(X)
        X_raw = X
        X_scaled = self.minmax_scaler.transform(X)

        network_params = {
            "n_features": n_features,
            "n_hidden": self.hidden_neurons,
            "n_output": self.representation_dim,
            "activation": self.hidden_activation,
            "skip_connection": self.skip_connection,
        }

        self.net_lst = []
        self.iForest_lst = []
        self.x_reduced_lst = []
        if self.random_state is not None:
            np.random.seed(self.random_state)
        ensemble_seeds = np.random.randint(0, 100000, self.n_ensemble)

        for i in range(self.n_ensemble):
            net = MLPnet(**network_params)
            torch.manual_seed(int(ensemble_seeds[i]))

            for name, param in net.named_parameters():
                if name.endswith("weight"):
                    torch.nn.init.normal_(param, mean=0.0, std=1.0)

            x_reduced = self._deep_representation(net, X_scaled)
            self.x_reduced_lst.append(x_reduced)
            self.net_lst.append(net)

            # Parallelize tree construction across 10 CPU cores
            eff_jobs = min(self.n_jobs, self.n_estimators)
            forest = IsolationForest(
                n_estimators=self.n_estimators,
                max_samples=min(self.max_samples, n_samples),
                random_state=int(ensemble_seeds[i]),
                n_jobs=eff_jobs,
            )
            forest.fit(x_reduced)
            self.iForest_lst.append(forest)

        self.decision_scores_ = self.decision_function(X_raw)
        self._process_decision_scores()
        return self

    def _deep_representation(self, net: Any, X: np.ndarray) -> np.ndarray:
        """Temporarily place ensemble MLP on self.device for forward chunks, then offload to CPU."""
        target_device = self.device
        moved = False
        if target_device is not None and str(target_device) != "cpu":
            net.to(target_device)
            moved = True
        try:
            return super()._deep_representation(net, X)
        finally:
            if moved:
                net.to("cpu")

    def offload_to_cpu(self) -> None:
        """Ensure all ensemble networks sit in Host RAM rather than VRAM."""
        for net in getattr(self, "net_lst", []):
            if hasattr(net, "to"):
                net.to("cpu")
        self.device = "cpu"

    def release_resources(self) -> None:
        """Release ensemble networks and cached representations."""
        self.net_lst = []
        self.iForest_lst = []
        self.x_reduced_lst = []
        self.decision_scores_ = None

    def _cal_score(self, ensemble_leaves: np.ndarray) -> np.ndarray:
        """Vectorized NumPy + CSR evaluation replacing O(N*nodes) dense Python loop."""
        n_samples = ensemble_leaves.shape[0]
        n_trees = self.n_ensemble * self.n_estimators
        total_scores = np.zeros(n_samples, dtype=np.float64)

        for tree_idx in range(n_trees):
            leaves = ensemble_leaves[:, tree_idx]
            n_nodes = int(np.max(leaves)) + 1

            rows = np.arange(n_samples, dtype=np.int32)
            cols = leaves.astype(np.int32)
            data = np.ones(n_samples, dtype=np.float64)
            leaf_membership = sp.csr_matrix((data, (rows, cols)), shape=(n_samples, n_nodes))

            counts = np.asarray(leaf_membership.sum(axis=0)).ravel()
            inv_counts = np.zeros_like(counts)
            np.divide(1.0, counts, out=inv_counts, where=counts > 0)

            tree_scores = leaf_membership.dot(inv_counts)
            total_scores += tree_scores

        return - (total_scores / n_trees)

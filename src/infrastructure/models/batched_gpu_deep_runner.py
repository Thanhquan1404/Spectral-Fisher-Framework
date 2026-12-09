"""Batched multi-model GPU training runner leveraging PyTorch BMM, Fused Adam, and Host-RAM streaming.

Executes M parallel (fold, seed) model units simultaneously along a leading batch
dimension on CUDA while keeping datasets deduplicated in Host RAM and streaming
only active mini-batches to GPU VRAM.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from src.domain.entities.model_runtime import BatchedUnitResult, BatchedUnitSpec


def _can_use_cudagraph(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.is_available()


def _is_low_vram_gpu(device: torch.device, threshold_gb: float = 6.5) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        idx = device.index if device.index is not None else 0
        total_bytes = torch.cuda.get_device_properties(idx).total_memory
        return float(total_bytes) <= threshold_gb * (1024.0 ** 3)
    except Exception:
        return False


def _is_cuda_oom_error(exc: BaseException) -> bool:
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def _cleanup_cuda() -> None:
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


# =========================================================================
# Batched DRLAD
# =========================================================================

class _BatchedDRLAD(nn.Module):
    def __init__(
        self,
        M: int,
        in_features: int,
        hidden_dim: int = 128,
        basis_vector_num: int = 5,
        seeds: list[int] | None = None,
        device: torch.device = torch.device("cuda:0"),
    ) -> None:
        super().__init__()
        self.M = M
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.basis_vector_num = basis_vector_num
        self.device = device

        basis_tensors = []
        for i in range(M):
            s = (seeds[i] if seeds else 42) + i
            rng = np.random.RandomState(s)
            rand_mat = rng.randn(basis_vector_num, hidden_dim).astype(np.float32)
            q, _ = np.linalg.qr(rand_mat.T)
            ortho = q.T[:basis_vector_num].astype(np.float32)
            basis_tensors.append(torch.from_numpy(ortho))
        self.basis_vector = nn.Parameter(torch.stack(basis_tensors, dim=0).to(device), requires_grad=False)

        self.phi_w1 = nn.Parameter(torch.empty(M, hidden_dim, in_features, device=device))
        self.phi_w2 = nn.Parameter(torch.empty(M, basis_vector_num, hidden_dim, device=device))

        self.enc_w1 = nn.Parameter(torch.empty(M, hidden_dim, in_features, device=device))
        self.enc_w2 = nn.Parameter(torch.empty(M, hidden_dim, hidden_dim, device=device))

        for w in (self.phi_w1, self.phi_w2, self.enc_w1, self.enc_w2):
            nn.init.kaiming_uniform_(w, a=math.sqrt(5) if hasattr(math, "sqrt") else 2.236)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.leaky_relu(torch.bmm(x, self.enc_w1.transpose(1, 2)), negative_slope=0.2)
        h = F.leaky_relu(torch.bmm(h, self.enc_w2.transpose(1, 2)), negative_slope=0.2)

        p = F.leaky_relu(torch.bmm(x, self.phi_w1.transpose(1, 2)), negative_slope=0.2)
        p = torch.bmm(p, self.phi_w2.transpose(1, 2))
        weight = F.softmax(p, dim=-1)

        h_basis = torch.bmm(weight, self.basis_vector)
        return h, h_basis

    def score(self, x: torch.Tensor) -> torch.Tensor:
        h, h_basis = self.forward(x)
        return torch.sum((h - h_basis) ** 2, dim=-1)


# =========================================================================
# Batched DeepSVDD
# =========================================================================

class _BatchedDeepSVDD(nn.Module):
    def __init__(
        self,
        M: int,
        n_features: int,
        hidden_neurons: list[int] | None = None,
        device: torch.device = torch.device("cuda:0"),
    ) -> None:
        super().__init__()
        self.M = M
        self.n_features = n_features
        self.device = device
        neurons = hidden_neurons or [64, 32]

        self.w1 = nn.Parameter(torch.empty(M, neurons[0], n_features, device=device))
        self.w2 = nn.Parameter(torch.empty(M, neurons[1], neurons[0], device=device))

        for w in (self.w1, self.w2):
            nn.init.kaiming_uniform_(w, a=math.sqrt(5) if hasattr(math, "sqrt") else 2.236)

        self.register_buffer("c", torch.zeros(M, neurons[-1], device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(torch.bmm(x, self.w1.transpose(1, 2)))
        h = F.relu(torch.bmm(h, self.w2.transpose(1, 2)))
        return h

    def score(self, x: torch.Tensor) -> torch.Tensor:
        h = self.forward(x)
        dist = torch.sum((h - self.c.unsqueeze(1)) ** 2, dim=-1)
        return dist


# =========================================================================
# Batched AutoEncoder
# =========================================================================

class _BatchedAutoEncoder(nn.Module):
    def __init__(
        self,
        M: int,
        feature_size: int,
        hidden_neuron_list: list[int] | None = None,
        device: torch.device = torch.device("cuda:0"),
    ) -> None:
        super().__init__()
        self.M = M
        self.feature_size = feature_size
        self.device = device
        h = hidden_neuron_list or [64, 32]

        self.enc_w1 = nn.Parameter(torch.empty(M, h[0], feature_size, device=device))
        self.enc_b1 = nn.Parameter(torch.zeros(M, 1, h[0], device=device))
        self.enc_w2 = nn.Parameter(torch.empty(M, h[1], h[0], device=device))
        self.enc_b2 = nn.Parameter(torch.zeros(M, 1, h[1], device=device))

        self.dec_w1 = nn.Parameter(torch.empty(M, h[0], h[1], device=device))
        self.dec_b1 = nn.Parameter(torch.zeros(M, 1, h[0], device=device))
        self.dec_w2 = nn.Parameter(torch.empty(M, feature_size, h[0], device=device))
        self.dec_b2 = nn.Parameter(torch.zeros(M, 1, feature_size, device=device))

        for w in (self.enc_w1, self.enc_w2, self.dec_w1, self.dec_w2):
            nn.init.kaiming_uniform_(w, a=math.sqrt(5) if hasattr(math, "sqrt") else 2.236)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(torch.bmm(x, self.enc_w1.transpose(1, 2)) + self.enc_b1)
        h = F.relu(torch.bmm(h, self.enc_w2.transpose(1, 2)) + self.enc_b2)
        d = F.relu(torch.bmm(h, self.dec_w1.transpose(1, 2)) + self.dec_b1)
        recon = torch.bmm(d, self.dec_w2.transpose(1, 2)) + self.dec_b2
        return recon

    def score(self, x: torch.Tensor) -> torch.Tensor:
        recon = self.forward(x)
        return torch.sum((recon - x) ** 2, dim=-1)


# =========================================================================
# Batched NeuTraL-AD
# =========================================================================

class _BatchedNeuTraLAD(nn.Module):
    def __init__(
        self,
        M: int,
        in_features: int,
        n_transforms: int = 4,
        temperature: float = 0.07,
        device: torch.device = torch.device("cuda:0"),
    ) -> None:
        super().__init__()
        self.M = M
        self.in_features = in_features
        self.n_transforms = n_transforms
        self.temperature = temperature
        self.device = device

        self.mask_w = nn.Parameter(torch.empty(M, n_transforms, in_features, in_features, device=device))

        self.enc_w1 = nn.Parameter(torch.empty(M, 128, in_features, device=device))
        self.enc_w2 = nn.Parameter(torch.empty(M, 112, 128, device=device))
        self.enc_w3 = nn.Parameter(torch.empty(M, 32, 112, device=device))

        for w in (self.enc_w1, self.enc_w2, self.enc_w3):
            nn.init.kaiming_uniform_(w, a=math.sqrt(5) if hasattr(math, "sqrt") else 2.236)
        nn.init.xavier_uniform_(self.mask_w)

        self.register_buffer(
            "mask_not_k",
            (~torch.eye(n_transforms, dtype=torch.bool, device=device)).float().unsqueeze(0).unsqueeze(0),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(torch.bmm(x, self.enc_w1.transpose(1, 2)))
        h = F.relu(torch.bmm(h, self.enc_w2.transpose(1, 2)))
        out = torch.bmm(h, self.enc_w3.transpose(1, 2))
        return F.normalize(out, dim=-1)

    def score(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[1]
        Z = self.encode(x)

        M, K, D, _ = self.mask_w.shape
        x_exp = x.unsqueeze(1)
        x_flat = x_exp.expand(M, K, B, D).reshape(M * K, B, D)
        w_flat = self.mask_w.reshape(M * K, D, D)
        masks = torch.sigmoid(torch.bmm(x_flat, w_flat.transpose(1, 2)))
        xk = (masks * x_flat).reshape(M, K, B, D)

        zk_list = [self.encode(xk[:, k]) for k in range(K)]
        Zk = torch.stack(zk_list, dim=2)

        hij = torch.sum(Zk.unsqueeze(3) * Zk.unsqueeze(2), dim=-1)
        exp_hij = torch.exp(hij / self.temperature)

        hx_xk = torch.sum(Z.unsqueeze(2) * Zk, dim=-1)
        exp_hx_xk = torch.exp(hx_xk / self.temperature)

        denominator = exp_hx_xk + (self.mask_not_k * exp_hij).sum(dim=-1)
        scores_v = exp_hx_xk / (denominator + 1e-10)
        return (-torch.log(scores_v + 1e-10)).sum(dim=-1)

    def score_unit(self, x_single: torch.Tensor, m_idx: int) -> torch.Tensor:
        """Score a single (1, B, D) chunk using only unit m_idx's parameters (no M-way expansion)."""
        B = x_single.shape[1]
        K = self.n_transforms
        D = self.in_features

        w1 = self.enc_w1[m_idx : m_idx + 1]
        w2 = self.enc_w2[m_idx : m_idx + 1]
        w3 = self.enc_w3[m_idx : m_idx + 1]

        def _enc(inp: torch.Tensor) -> torch.Tensor:
            h = F.relu(torch.bmm(inp, w1.transpose(1, 2)))
            h = F.relu(torch.bmm(h, w2.transpose(1, 2)))
            return F.normalize(torch.bmm(h, w3.transpose(1, 2)), dim=-1)

        Z = _enc(x_single)  # (1, B, 32)
        mw = self.mask_w[m_idx]  # (K, D, D)
        x_flat = x_single.expand(K, B, D)
        masks = torch.sigmoid(torch.bmm(x_flat, mw.transpose(1, 2)))
        xk = masks * x_flat  # (K, B, D)

        zk_list = [_enc(xk[k : k + 1]).squeeze(0) for k in range(K)]
        Zk = torch.stack(zk_list, dim=1).unsqueeze(0)  # (1, B, K, 32)

        hij = torch.sum(Zk.unsqueeze(3) * Zk.unsqueeze(2), dim=-1)
        exp_hij = torch.exp(hij / self.temperature)

        hx_xk = torch.sum(Z.unsqueeze(2) * Zk, dim=-1)
        exp_hx_xk = torch.exp(hx_xk / self.temperature)

        denominator = exp_hx_xk + (self.mask_not_k * exp_hij).sum(dim=-1)
        scores_v = exp_hx_xk / (denominator + 1e-10)
        return (-torch.log(scores_v + 1e-10)).sum(dim=-1)


# =========================================================================
# Batched Dispatcher & Execution Engine
# =========================================================================

class BatchedGpuDeepRunner:
    """Executes homogenous groups of deep models on CUDA with Host-RAM streaming."""

    def __init__(
        self,
        device: str = "cuda:0",
        use_cuda_graphs: bool = True,
        max_batched_models: int = 25,
        allow_tf32: bool = False,
        amp_enabled: bool = False,
        eval_batch_size: int = 2048,
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        low_vram = _is_low_vram_gpu(self.device)
        self.use_cuda_graphs = (
            bool(use_cuda_graphs)
            and _can_use_cudagraph(self.device)
            and not low_vram
        )
        self.max_batched_models = max_batched_models
        self.allow_tf32 = bool(allow_tf32)
        self.amp_enabled = bool(amp_enabled)
        self.eval_batch_size = max(256, int(eval_batch_size))
        if self.device.type == "cuda" and self.allow_tf32 and torch.cuda.is_available():
            try:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            except Exception:
                pass

    def run_slice(self, units: list[BatchedUnitSpec]) -> list[BatchedUnitResult]:
        """Execute a homogenous slice of units with automatic CUDA OOM split-half retry."""
        if not units:
            return []
        try:
            return self._run_slice_core(units)
        except RuntimeError as exc:
            if _is_cuda_oom_error(exc) and len(units) > 1:
                _cleanup_cuda()
                mid = len(units) // 2
                return self.run_slice(units[:mid]) + self.run_slice(units[mid:])
            raise

    def _run_slice_core(self, units: list[BatchedUnitSpec]) -> list[BatchedUnitResult]:
        M = len(units)
        first = units[0]
        model_name = first.model_name
        n_samples, n_features = first.X_train.shape
        epochs = int(first.params.get("epochs", first.params.get("epoch_num", 50)))
        batch_size = int(first.params.get("batch_size", 64))
        lr = float(first.params.get("lr", 0.001))
        contamination = float(first.params.get("contamination", 0.01 if "DRLAD" in model_name else 0.1))
        seeds = [u.seed for u in units]

        # Keep training datasets strictly in Host RAM and deduplicated by fold identity.
        shared_fold = all(u.X_train is units[0].X_train for u in units)
        X_fold_host: torch.Tensor | None = None
        unique_folds_host: list[torch.Tensor] = []
        unit_fold_indices: list[int] = []

        if shared_fold:
            X_fold_host = torch.from_numpy(np.ascontiguousarray(units[0].X_train, dtype=np.float32))
        else:
            fold_id_map: dict[int, int] = {}
            for u in units:
                obj_id = id(u.X_train)
                if obj_id not in fold_id_map:
                    fold_id_map[obj_id] = len(unique_folds_host)
                    unique_folds_host.append(
                        torch.from_numpy(np.ascontiguousarray(u.X_train, dtype=np.float32))
                    )
                unit_fold_indices.append(fold_id_map[obj_id])

        def _fetch_train_batch(idx_cpu: torch.Tensor) -> torch.Tensor:
            if shared_fold and X_fold_host is not None:
                chunk_gpu = X_fold_host[idx_cpu].to(self.device, non_blocking=True)
                return chunk_gpu.unsqueeze(0).expand(M, -1, -1)
            stacked_cpu = torch.stack(
                [unique_folds_host[f_idx][idx_cpu] for f_idx in unit_fold_indices],
                dim=0,
            )
            return stacked_cpu.to(self.device, non_blocking=True)

        effective_bs = max(1, min(batch_size, n_samples))
        eval_bs = self.eval_batch_size

        net: nn.Module | None = None
        optimizer: optim.Optimizer | None = None
        g: torch.cuda.CUDAGraph | None = None
        static_batch: torch.Tensor | None = None

        try:
            if model_name == "DRLAD":
                net = _BatchedDRLAD(M, n_features, seeds=seeds, device=self.device)
            elif model_name == "DeepSVDD":
                net = _BatchedDeepSVDD(M, n_features, device=self.device)
                # Stream Host-RAM chunks to initialize center c without uploading full dataset.
                with torch.no_grad():
                    repr_dim = int(net.c.shape[1])
                    sum_h = torch.zeros((M, repr_dim), device=self.device, dtype=torch.float32)
                    for start in range(0, n_samples, eval_bs):
                        idx_chunk = torch.arange(start, min(start + eval_bs, n_samples), dtype=torch.long)
                        batch_chunk = _fetch_train_batch(idx_chunk)
                        sum_h += net.forward(batch_chunk).sum(dim=1)
                    c_init = sum_h / float(max(1, n_samples))
                    eps = 0.1
                    c_init[(torch.abs(c_init) < eps) & (c_init < 0)] = -eps
                    c_init[(torch.abs(c_init) < eps) & (c_init > 0)] = eps
                    net.c.copy_(c_init)
            elif model_name == "AutoEncoder":
                net = _BatchedAutoEncoder(M, n_features, device=self.device)
            elif model_name == "NeuTraL_AD":
                net = _BatchedNeuTraLAD(M, n_features, device=self.device)
            else:
                raise ValueError(f"Batched GPU runner does not support model {model_name!r}.")

            opt_kwargs: dict[str, Any] = {"lr": lr}
            if self.device.type == "cuda" and hasattr(optim.Adam, "fused"):
                opt_kwargs["fused"] = True
                if self.use_cuda_graphs:
                    opt_kwargs["capturable"] = True
            optimizer = optim.Adam(net.parameters(), **opt_kwargs)

            graph_active = False
            if self.use_cuda_graphs and self.device.type == "cuda":
                try:
                    static_batch = torch.empty((M, effective_bs, n_features), device=self.device)
                    s = torch.cuda.Stream()
                    s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s):
                        for _ in range(3):
                            optimizer.zero_grad(set_to_none=True)
                            loss = net.score(static_batch).mean()
                            loss.backward()
                            optimizer.step()
                    torch.cuda.current_stream().wait_stream(s)

                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        optimizer.zero_grad(set_to_none=True)
                        loss = net.score(static_batch).mean()
                        loss.backward()
                        optimizer.step()
                    graph_active = True
                except Exception:
                    graph_active = False
                    g = None
                    static_batch = None

            net.train()
            for _ in range(epochs):
                perm_cpu = torch.randperm(n_samples)
                for i in range(0, n_samples, effective_bs):
                    idx_cpu = perm_cpu[i : i + effective_bs]
                    curr_bs = len(idx_cpu)
                    batch_gpu = _fetch_train_batch(idx_cpu)
                    if curr_bs == effective_bs and graph_active and g is not None and static_batch is not None:
                        static_batch.copy_(batch_gpu)
                        g.replay()
                    else:
                        optimizer.zero_grad(set_to_none=True)
                        loss = net.score(batch_gpu).mean()
                        loss.backward()
                        optimizer.step()

            # Score train (via Host-RAM chunks) and test sets.
            net.eval()
            results: list[BatchedUnitResult] = []

            with torch.no_grad():
                train_score_chunks: list[np.ndarray] = []
                for start in range(0, n_samples, eval_bs):
                    idx_chunk = torch.arange(start, min(start + eval_bs, n_samples), dtype=torch.long)
                    batch_chunk = _fetch_train_batch(idx_chunk)
                    train_score_chunks.append(net.score(batch_chunk).cpu().numpy())
                train_scores_stack = (
                    np.concatenate(train_score_chunks, axis=1)
                    if train_score_chunks
                    else np.empty((M, 0), dtype=np.float32)
                )

                for m in range(M):
                    u = units[m]
                    tr_scores = train_scores_stack[m].ravel()
                    thresh = float(np.quantile(tr_scores, 1.0 - contamination))

                    X_test_arr = np.asarray(u.X_test, dtype=np.float32)
                    n_test = len(X_test_arr)
                    test_scores_list: list[np.ndarray] = []

                    for i in range(0, n_test, eval_bs):
                        sub = torch.from_numpy(
                            np.ascontiguousarray(X_test_arr[i : i + eval_bs])
                        ).to(self.device).unsqueeze(0)  # (1, B, D)
                        if model_name == "DRLAD":
                            h = F.leaky_relu(torch.bmm(sub, net.enc_w1[m : m + 1].transpose(1, 2)), 0.2)
                            h = F.leaky_relu(torch.bmm(h, net.enc_w2[m : m + 1].transpose(1, 2)), 0.2)
                            p = F.leaky_relu(torch.bmm(sub, net.phi_w1[m : m + 1].transpose(1, 2)), 0.2)
                            p = torch.bmm(p, net.phi_w2[m : m + 1].transpose(1, 2))
                            w = F.softmax(p, dim=-1)
                            h_b = torch.bmm(w, net.basis_vector[m : m + 1])
                            s_arr = torch.sum((h - h_b) ** 2, dim=-1).cpu().numpy().ravel()
                        elif model_name == "DeepSVDD":
                            h = F.relu(torch.bmm(sub, net.w1[m : m + 1].transpose(1, 2)))
                            h = F.relu(torch.bmm(h, net.w2[m : m + 1].transpose(1, 2)))
                            s_arr = torch.sum((h - net.c[m : m + 1].unsqueeze(1)) ** 2, dim=-1).cpu().numpy().ravel()
                        elif model_name == "AutoEncoder":
                            h = F.relu(torch.bmm(sub, net.enc_w1[m : m + 1].transpose(1, 2)) + net.enc_b1[m : m + 1])
                            h = F.relu(torch.bmm(h, net.enc_w2[m : m + 1].transpose(1, 2)) + net.enc_b2[m : m + 1])
                            d = F.relu(torch.bmm(h, net.dec_w1[m : m + 1].transpose(1, 2)) + net.dec_b1[m : m + 1])
                            recon = torch.bmm(d, net.dec_w2[m : m + 1].transpose(1, 2)) + net.dec_b2[m : m + 1]
                            s_arr = torch.sum((recon - sub) ** 2, dim=-1).cpu().numpy().ravel()
                        elif model_name == "NeuTraL_AD":
                            s_arr = net.score_unit(sub, m).cpu().numpy().ravel()
                        else:
                            raise ValueError(f"Unsupported model {model_name!r}")

                        test_scores_list.append(s_arr)

                    te_scores = (
                        np.concatenate(test_scores_list, axis=0).ravel()
                        if test_scores_list
                        else np.empty(0, dtype=np.float32)
                    )

                    results.append(
                        BatchedUnitResult(
                            unit_id=u.unit_id,
                            model_name=model_name,
                            seed=u.seed,
                            train_scores=tr_scores,
                            test_scores=te_scores,
                            threshold=thresh,
                        )
                    )

            return results
        finally:
            del net, optimizer, g, static_batch, X_fold_host
            unique_folds_host.clear()
            if self.device.type == "cuda":
                _cleanup_cuda()

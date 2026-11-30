"""Verification tests for accelerated deep models, crash fixes, and score equivalence."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.infrastructure.models.adapters.fast_pyod_deep import (
    AcceleratedAutoEncoder,
    AcceleratedDeepSVDD,
    AcceleratedDIF,
)
from pyod.models.dif import DIF


def test_accelerated_deep_svdd_fit_and_predict() -> None:
    rng = np.random.RandomState(42)
    X = rng.randn(60, 8).astype(np.float32)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    clf = AcceleratedDeepSVDD(
        epochs=5,
        batch_size=32,
        lr=0.001,
        contamination=0.1,
        device=device,
        random_state=42,
    )
    clf.fit(X)

    assert clf.decision_scores_ is not None
    assert clf.decision_scores_.shape == (60,)
    assert clf.threshold_ > 0.0

    scores = clf.decision_function(X)
    assert scores.shape == (60,)
    assert np.all(np.isfinite(scores))
    assert np.all(scores >= 0.0)


def test_accelerated_autoencoder_fixes_small_dataset_crash() -> None:
    # 15_Hepatitis edge case: small dataset where batch_size >= n_samples
    rng = np.random.RandomState(42)
    tiny_X = rng.randn(15, 6).astype(np.float32)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    clf = AcceleratedAutoEncoder(
        epoch_num=5,
        batch_size=64,  # larger than n_samples
        lr=0.001,
        contamination=0.1,
        device=device,
        random_state=42,
    )
    # Must not raise UnboundLocalError: cannot access local variable 'loss'
    clf.fit(tiny_X)

    assert clf.decision_scores_ is not None
    assert clf.decision_scores_.shape == (15,)
    scores = clf.decision_function(tiny_X)
    assert scores.shape == (15,)
    assert np.all(np.isfinite(scores))


def test_accelerated_dif_scores_match_exact() -> None:
    rng = np.random.RandomState(42)
    X = rng.randn(80, 10).astype(np.float32)

    dif_fast = AcceleratedDIF(
        batch_size=1024,
        n_ensemble=10,
        n_estimators=3,
        random_state=42,
    )
    dif_fast.fit(X)
    fast_scores = dif_fast.decision_function(X)

    # Compare fast CSR scores with original DIF.decision_function on the same fitted attributes
    orig_scores = DIF.decision_function(dif_fast, X)
    assert np.allclose(fast_scores, orig_scores, atol=1e-10)
    assert all(next(net.parameters()).device.type == "cpu" for net in dif_fast.net_lst)


@pytest.mark.parametrize("model_name", ["DRLAD", "DeepSVDD", "AutoEncoder", "NeuTraL_AD"])
def test_batched_gpu_deep_runner_shared_fold_host_ram_streaming(model_name: str) -> None:
    from src.domain.entities.model_runtime import BatchedUnitSpec
    from src.infrastructure.models.batched_gpu_deep_runner import BatchedGpuDeepRunner

    rng = np.random.RandomState(42)
    X_train = rng.randn(40, 6).astype(np.float32)
    X_test = rng.randn(20, 6).astype(np.float32)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    runner = BatchedGpuDeepRunner(device=device, use_cuda_graphs=False, max_batched_models=5)

    # All 3 units reference the exact same Host-RAM X_train array (per-fold seed batching)
    specs = [
        BatchedUnitSpec(
            unit_id=f"{model_name}_{s}",
            model_name=model_name,
            seed=s,
            X_train=X_train,
            X_test=X_test,
            params={"epochs": 2, "batch_size": 16, "lr": 0.001},
        )
        for s in (42, 43, 44)
    ]

    results = runner.run_slice(specs)
    assert len(results) == 3
    for res in results:
        assert res.train_scores.shape == (40,)
        assert res.test_scores.shape == (20,)
        assert np.all(np.isfinite(res.train_scores))
        assert np.all(np.isfinite(res.test_scores))
        assert np.isfinite(res.threshold)


def test_batched_gpu_deep_runner_oom_split_half_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.domain.entities.model_runtime import BatchedUnitResult, BatchedUnitSpec
    from src.infrastructure.models.batched_gpu_deep_runner import BatchedGpuDeepRunner

    rng = np.random.RandomState(42)
    X_train = rng.randn(20, 4).astype(np.float32)
    X_test = rng.randn(10, 4).astype(np.float32)

    runner = BatchedGpuDeepRunner(device="cpu", use_cuda_graphs=False, max_batched_models=5)
    specs = [
        BatchedUnitSpec(
            unit_id=f"u_{s}",
            model_name="AutoEncoder",
            seed=s,
            X_train=X_train,
            X_test=X_test,
            params={"epochs": 1, "batch_size": 8},
        )
        for s in (1, 2, 3, 4)
    ]

    seen_sizes: list[int] = []

    def _fake_core(units: list[BatchedUnitSpec]) -> list[BatchedUnitResult]:
        seen_sizes.append(len(units))
        if len(units) > 1:
            raise RuntimeError("CUDA out of memory. Tried to allocate 512.00 MiB")
        u = units[0]
        return [
            BatchedUnitResult(
                unit_id=u.unit_id,
                model_name=u.model_name,
                seed=u.seed,
                train_scores=np.zeros(len(u.X_train), dtype=np.float32),
                test_scores=np.zeros(len(u.X_test), dtype=np.float32),
                threshold=0.5,
            )
        ]

    monkeypatch.setattr(runner, "_run_slice_core", _fake_core)
    out = runner.run_slice(specs)
    assert len(out) == 4
    assert seen_sizes == [4, 2, 1, 1, 2, 1, 1]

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

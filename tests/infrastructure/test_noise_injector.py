"""Unit tests for ADBench-aligned noise injector adapter verifying mathematical protocols."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.domain.ports.experiment_ports import NoiseInjectorPort
from src.infrastructure.data.noise_injector import AdbenchNoiseInjector


@pytest.fixture
def injector() -> AdbenchNoiseInjector:
    return AdbenchNoiseInjector()


def test_injector_satisfies_domain_port(injector: AdbenchNoiseInjector) -> None:
    assert isinstance(injector, NoiseInjectorPort)


def test_inject_irrelevant_features_zero_ratio(injector: AdbenchNoiseInjector) -> None:
    X_tr = np.ones((10, 4), dtype=np.float32)
    X_te = np.ones((5, 4), dtype=np.float32)
    tr_out, te_out, added = injector.inject_irrelevant_features(X_tr, X_te, noise_ratio=0.0)
    assert added == 0
    assert tr_out.shape == (10, 4)
    assert te_out.shape == (5, 4)


def test_inject_irrelevant_features_formula_and_bounds(injector: AdbenchNoiseInjector) -> None:
    # d = 6, rho = 0.50 -> d_noise = floor(0.50 / 0.50 * 6) = 6 -> total d = 12
    X_tr = np.random.default_rng(42).uniform(-2.0, 5.0, size=(30, 6)).astype(np.float32)
    X_te = np.random.default_rng(42).uniform(-2.0, 5.0, size=(10, 6)).astype(np.float32)

    tr_aug, te_aug, added = injector.inject_irrelevant_features(X_tr, X_te, noise_ratio=0.50, seed=123)
    assert added == 6
    assert tr_aug.shape == (30, 12)
    assert te_aug.shape == (10, 12)

    # Determinism with same seed
    tr_aug2, te_aug2, added2 = injector.inject_irrelevant_features(X_tr, X_te, noise_ratio=0.50, seed=123)
    assert np.allclose(tr_aug, tr_aug2)
    assert np.allclose(te_aug, te_aug2)
    assert added == added2


def test_inject_irrelevant_features_low_ratio_zero_addition(injector: AdbenchNoiseInjector) -> None:
    # d = 2, rho = 0.01 -> floor(0.01 / 0.99 * 2) = 0 -> added = 0
    X_tr = np.zeros((10, 2), dtype=np.float32)
    X_te = np.zeros((5, 2), dtype=np.float32)
    tr_aug, te_aug, added = injector.inject_irrelevant_features(X_tr, X_te, noise_ratio=0.01, seed=42)
    assert added == 0
    assert tr_aug.shape == (10, 2)


def test_inject_duplicated_anomalies_exact_replication_and_aucroc_invariance(
    injector: AdbenchNoiseInjector,
) -> None:
    X_te = np.array([[1.0], [2.0], [10.0], [11.0]], dtype=np.float32)
    y_te = np.array([0, 0, 1, 1], dtype=int)
    scores = np.array([0.1, 0.2, 0.8, 0.9])  # Dummy deterministic detector scores

    # Factor 1 -> no change
    X_dup1, y_dup1 = injector.inject_duplicated_anomalies(X_te, y_te, duplicate_factor=1)
    assert len(X_dup1) == 4
    assert np.array_equal(y_dup1, y_te)

    # Factor 3 -> each anomaly duplicated 3x total (adding 2 extra copies each)
    # Total samples: 2 normal + 2 * 3 = 8 samples
    X_dup3, y_dup3 = injector.inject_duplicated_anomalies(X_te, y_te, duplicate_factor=3)
    assert len(X_dup3) == 8
    assert np.sum(y_dup3 == 1) == 6
    assert np.sum(y_dup3 == 0) == 2

    # Verify paper statement: deterministic detector AUCROC is invariant under exact duplication!
    # Scores for duplicated samples match original anomaly scores
    dup_scores = np.concatenate([scores, [0.8, 0.9], [0.8, 0.9]])
    orig_aucroc = roc_auc_score(y_te, scores)
    dup_aucroc = roc_auc_score(y_dup3, dup_scores)
    assert orig_aucroc == pytest.approx(dup_aucroc)


def test_inject_label_contamination_stratified_counts(injector: AdbenchNoiseInjector) -> None:
    X_tr = np.ones((120, 3), dtype=np.float32)
    y_tr = np.array([0] * 100 + [1] * 20, dtype=int)

    # Ratio 0.0 -> no flips
    _, y_clean = injector.inject_label_contamination(X_tr, y_tr, contamination_ratio=0.0)
    assert np.array_equal(y_clean, y_tr)

    # Ratio 0.10 -> floor(0.10 * 20) = 2 anomalies flipped to 0; floor(0.10 * 100) = 10 normals flipped to 1
    _, y_flipped = injector.inject_label_contamination(X_tr, y_tr, contamination_ratio=0.10, seed=42)

    # Originally: index 0..99 are 0, index 100..119 are 1
    anom_flipped_to_zero = np.sum(y_flipped[100:120] == 0)
    norm_flipped_to_one = np.sum(y_flipped[0:100] == 1)

    assert anom_flipped_to_zero == 2
    assert norm_flipped_to_one == 10

    # Total nominal inliers (y == 0) now available for train filtering: (100 - 10) + 2 = 92
    nominal_inliers = np.sum(y_flipped == 0)
    assert nominal_inliers == 92

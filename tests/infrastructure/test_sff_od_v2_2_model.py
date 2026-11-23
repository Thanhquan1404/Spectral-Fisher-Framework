"""Unit tests for standalone SFF_OD_v2_2 model implementation."""

from __future__ import annotations

import numpy as np
import pytest

from models.sff_od_v2_2 import SFF_OD_v2_2


def test_sff_od_v2_2_fit_transform_and_predict() -> None:
    rng = np.random.default_rng(42)
    # Generate 60 normal samples around the origin in 5 dimensions
    X_train = rng.normal(loc=0.0, scale=1.0, size=(60, 5)).astype(np.float32)

    detector = SFF_OD_v2_2(
        k_neighbors=8,
        gamma=1e-3,
        contamination=0.05,
        n_jobs=2,
    )

    # Before fitting, methods should raise RuntimeError
    with pytest.raises(RuntimeError, match="Model is not fitted"):
        detector.transform(X_train)
    with pytest.raises(RuntimeError, match="Model is not fitted"):
        detector.decision_function(X_train)
    with pytest.raises(RuntimeError, match="Model is not fitted"):
        detector.predict(X_train)
    with pytest.raises(RuntimeError, match="Model is not fitted"):
        detector.training_scores(X_train)

    fitted = detector.fit(X_train)
    assert fitted is detector
    assert detector.theta is not None
    assert detector.theta.shape == (5, 5)
    assert detector.theta.dtype == np.float32
    assert detector.threshold is not None
    assert detector.threshold > 0.0

    # Transform
    X_proj = detector.transform(X_train)
    assert X_proj.shape == (60, 5)
    assert X_proj.dtype == np.float32

    # Training scores
    tr_scores = detector.training_scores(X_train)
    assert tr_scores.shape == (60,)
    assert tr_scores.dtype == np.float32
    assert np.all(np.isfinite(tr_scores))
    assert np.all(tr_scores >= 0.0)

    # Test scoring: normal test points vs extreme outlier
    X_test_normal = rng.normal(loc=0.0, scale=1.0, size=(10, 5)).astype(np.float32)
    X_test_outlier = np.array([[20.0, -25.0, 30.0, -20.0, 15.0]], dtype=np.float32)

    scores_normal = detector.decision_function(X_test_normal)
    scores_outlier = detector.decision_function(X_test_outlier)

    assert scores_normal.shape == (10,)
    assert scores_outlier.shape == (1,)
    assert scores_outlier[0] > np.max(scores_normal)

    # Verify decision_function exactly equals minimum Euclidean distance to projected training set
    z_outlier = detector.transform(X_test_outlier)[0]
    expected_dist = float(np.min(np.linalg.norm(X_proj - z_outlier, axis=1)))
    assert np.isclose(scores_outlier[0], expected_dist, atol=1e-5)

    # Predict
    labels, probs = detector.predict(X_test_outlier)
    assert labels.shape == (1,)
    assert labels[0] == 1
    assert probs.shape == (1, 2)
    assert np.isclose(probs[0, 0] + probs[0, 1], 1.0)
    assert probs[0, 1] > 0.5


def test_sff_od_v2_2_small_samples_and_metrics() -> None:
    rng = np.random.default_rng(123)
    # Small sample test (n_samples < k_neighbors)
    X_small = rng.normal(size=(5, 3)).astype(np.float32)
    detector = SFF_OD_v2_2(k_neighbors=10, metric="cosine")
    detector.fit(X_small)

    assert detector.theta is not None
    assert detector.theta.shape == (3, 3)

    scores = detector.decision_function(X_small)
    assert scores.shape == (5,)
    assert np.all(np.isfinite(scores))

    # Single sample edge case for training_scores
    X_single = rng.normal(size=(1, 3)).astype(np.float32)
    det_single = SFF_OD_v2_2(k_neighbors=5)
    det_single.theta = np.eye(3, dtype=np.float32)
    det_single.projected_train_ = det_single.transform(X_single)
    from sklearn.neighbors import NearestNeighbors
    det_single.nn_model = NearestNeighbors(n_neighbors=1).fit(det_single.projected_train_)
    scores_single = det_single.training_scores(X_single)
    assert scores_single.shape == (1,)
    assert scores_single[0] == 0.0

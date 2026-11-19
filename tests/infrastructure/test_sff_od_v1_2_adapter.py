"""Integration tests for SffOdV12ModelAdapter and ModelAdapterFactory wiring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.domain.entities.experiment_config import HardwareProfile, ModelSpec
from src.domain.ports.model_ports import ModelPort
from src.infrastructure.models import (
    ModelAdapterFactory,
    StorageModelLoader,
    list_registered_adapters,
    resolve_model_source,
)
from src.infrastructure.models.adapters.sff_od_v1_2_adapter import SffOdV12ModelAdapter
from src.shared_helpers.config_loader import load_yaml_file

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_sff_od_v1_2_registered_in_source_map_and_config() -> None:
    assert "sff_od_v1_2" in list_registered_adapters()
    source = resolve_model_source("sff_od_v1_2")
    assert source.adapter_key == "sff_od_v1_2"
    assert source.origin == "models_folder"
    assert source.target == "sff_od_v1_2.py"
    assert source.symbol == "SFF_OD_v1_2"
    assert source.adapter_kind == "sff_od_v1_2"
    assert source.supports_transform is True

    cfg = load_yaml_file(REPO_ROOT / "configs" / "model" / "sff_od_v1_2.yaml")
    assert cfg["group"] == "sff_od_v1_2"
    assert "SFF_OD_v1_2" in cfg["models"]
    model_entry = cfg["models"]["SFF_OD_v1_2"]
    assert model_entry["adapter"] == "sff_od_v1_2"
    assert model_entry["family"] == "spectral"


def test_sff_od_v1_2_factory_adapter_e2e() -> None:
    rng = np.random.default_rng(88)
    X_train = rng.normal(loc=0.0, scale=1.0, size=(50, 4)).astype(np.float32)
    X_test_inliers = rng.normal(loc=0.0, scale=1.0, size=(10, 4)).astype(np.float32)
    X_test_outliers = np.array([[18.0, -20.0, 24.0, -16.0]], dtype=np.float32)
    X_test = np.vstack([X_test_inliers, X_test_outliers])

    spec = ModelSpec(
        name="SFF_OD_v1_2",
        group="sff_od_v1_2",
        family="spectral",
        adapter="sff_od_v1_2",
        deterministic=True,
        device_policy="cpu",
        params={
            "k_neighbors": 8,
            "gamma": 1e-3,
            "variance_ratio": 0.90,
            "contamination": 0.05,
        },
    )

    loader = StorageModelLoader()
    factory = ModelAdapterFactory(loader=loader)
    hardware = HardwareProfile(name="cpu_test", device="cpu", num_workers=2)

    detector = factory.create_detector(spec, hardware=hardware)
    assert isinstance(detector, SffOdV12ModelAdapter)
    assert isinstance(detector, ModelPort)
    assert detector.model_name == "SFF_OD_v1_2"
    assert detector.model_family == "spectral"
    assert detector.resolved_device == "cpu"
    assert detector.is_fitted is False
    assert detector.capabilities.supports_transform is True
    assert detector.projection_matrix is None

    # Before fitting, calling scoring raises RuntimeError
    with pytest.raises(RuntimeError, match="must be fitted"):
        detector.decision_function(X_test)

    # Fit detector
    fitted = detector.fit(X_train)
    assert fitted is detector
    assert detector.is_fitted is True
    assert detector.projection_matrix is not None
    assert detector.projection_matrix.shape[0] == 4

    # Transform
    X_proj = detector.transform(X_test)
    assert X_proj.shape[0] == 11

    # Training scores
    tr_scores = detector.training_scores(X_train)
    assert tr_scores.shape == (50,)
    assert np.all(np.isfinite(tr_scores))

    # Scoring & prediction
    scores = detector.decision_function(X_test)
    assert scores.shape == (11,)
    # Outlier at index 10 should have highest score
    assert scores[-1] > np.max(scores[:-1])

    labels, pred_scores = detector.predict_scores(X_test)
    assert labels.shape == (11,)
    assert labels[-1] == 1
    assert np.allclose(scores, pred_scores)

    # Hyperparameter inspection
    params = detector.get_params()
    assert params["k_neighbors"] == 8
    assert params["variance_ratio"] == 0.90

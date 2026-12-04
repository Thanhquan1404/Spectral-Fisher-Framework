"""Integration tests for Domain ModelLoaderPort, StorageModelLoader, and ModelPort adapters."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from src.domain.entities.experiment_config import HardwareProfile, ModelSpec
from src.domain.ports.model_ports import ModelAdapterFactoryPort, ModelLoaderPort, ModelPort
from src.infrastructure.models import (
    ModelAdapterFactory,
    StorageModelLoader,
    list_registered_adapters,
    resolve_model_source,
)
from src.shared_helpers.config_loader import load_yaml_file

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_synthetic_split(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X_train = rng.normal(loc=0.0, scale=1.0, size=(60, 6))
    X_test_inliers = rng.normal(loc=0.0, scale=1.0, size=(20, 6))
    X_test_outliers = rng.normal(loc=5.5, scale=0.8, size=(8, 6))
    X_test = np.vstack([X_test_inliers, X_test_outliers])
    return X_train, X_test


def test_loader_and_factory_satisfy_domain_ports_and_cover_rq1_to_rq5_configs() -> None:
    loader = StorageModelLoader()
    factory = ModelAdapterFactory(loader=loader)
    assert isinstance(loader, ModelLoaderPort)
    assert isinstance(factory, ModelAdapterFactoryPort)

    active_adapters = set(list_registered_adapters())
    model_files = [
        "sff_od.yaml",
        "classical_baselines.yaml",
        "spectral_baselines.yaml",
        "deep_baselines.yaml",
    ]
    for filename in model_files:
        raw = load_yaml_file(REPO_ROOT / "configs" / "model" / filename)
        for name, entry in raw["models"].items():
            adapter_key = entry["adapter"]
            assert adapter_key in active_adapters, f"{filename}:{name} adapter {adapter_key!r} unregistered"

    ablation_raw = load_yaml_file(REPO_ROOT / "configs" / "model" / "metric_ablation.yaml")
    assert ablation_raw["models"]["LDA_NoGraph"]["adapter"] in active_adapters

    with pytest.raises(NotImplementedError, match="RQ6"):
        resolve_model_source("nn_euclidean")


def test_sff_od_double_scaling_removed_and_adapter_runs_with_overrides() -> None:
    factory = ModelAdapterFactory()
    sff_yaml = load_yaml_file(REPO_ROOT / "configs" / "model" / "sff_od.yaml")["models"]["SFF_OD"]
    spec = ModelSpec(
        name="SFF_OD",
        group="sff_od",
        family=sff_yaml["family"],
        adapter=sff_yaml["adapter"],
        deterministic=bool(sff_yaml["deterministic"]),
        device_policy=sff_yaml["device_policy"],
        params=dict(sff_yaml["params"]),
    )

    hw = HardwareProfile(name="cpu_p2", device="cpu", num_workers=2)
    loaded = factory.loader.load_raw_model(
        spec,
        hardware=hw,
        params_override={"k_neighbors": 5, "gamma": 0.05, "metric": "heat"},
    )
    assert not hasattr(loaded.raw_instance, "scaler")
    assert loaded.resolved_params["k_neighbors"] == 5
    assert loaded.resolved_params["gamma"] == pytest.approx(0.05)
    assert loaded.resolved_params["metric"] == "heat"
    assert loaded.resolved_params["n_jobs"] == 2
    assert loaded.raw_instance.n_jobs == 2

    # Non-uniformly scaled features should NOT be invisibly re-standardized inside SFF_OD
    X_train, X_test = _make_synthetic_split(seed=7)
    scale_vec = np.array([15.0, 0.2, 5.0, 0.5, 3.0, 1.0])
    X_train_scaled = X_train * scale_vec
    X_test_scaled = X_test * scale_vec

    detector_scaled = factory.create_detector(spec, hardware=hw, params_override={"k_neighbors": 5})
    assert isinstance(detector_scaled, ModelPort)
    detector_scaled.fit(X_train_scaled)
    scores_aniso = detector_scaled.decision_function(X_test_scaled)
    proj_aniso = detector_scaled.transform(X_test_scaled)
    assert scores_aniso.dtype == np.float32
    assert proj_aniso.dtype == np.float32

    detector_unit = factory.create_detector(spec, params_override={"k_neighbors": 5})
    detector_unit.fit(X_train)
    scores_unit = detector_unit.decision_function(X_test)

    assert not np.allclose(scores_aniso, scores_unit)
    assert proj_aniso.shape[0] == X_test.shape[0]
    labels, scores = detector_scaled.predict_scores(X_test_scaled, threshold=1.0)
    assert scores.shape == (X_test.shape[0],)
    assert set(np.unique(labels)).issubset({0, 1})


def test_lda_nograph_and_external_author_baselines_run_via_port_loader() -> None:
    factory = ModelAdapterFactory()
    X_train, X_test = _make_synthetic_split(seed=11)

    nograph_spec = ModelSpec(
        name="LDA_NoGraph",
        group="metric_ablation",
        family="spectral",
        adapter="sff_od_nograph",
        deterministic=True,
        device_policy="cpu",
        params={"min_eigenvalue": 1e-6, "gamma": 1e-3, "metric": "identity", "contamination": 0.01},
    )
    nograph = factory.create_detector(nograph_spec)
    nograph.fit(X_train)
    assert nograph.decision_function(X_test).shape == (X_test.shape[0],)

    dvm_spec = ModelSpec(
        name="DVM_AD",
        group="spectral_baselines",
        family="spectral",
        adapter="dvm_ad",
        deterministic=True,
        device_policy="cpu",
        params={"mode": "both", "eps": 0.1, "use_faiss": False, "contamination": 0.01},
    )
    dvm = factory.create_detector(dvm_spec)
    dvm.fit(X_train)
    assert dvm.capabilities.supports_transform is True
    assert dvm.transform(X_test).shape[0] == X_test.shape[0]
    assert dvm.decision_function(X_test).shape == (X_test.shape[0],)

    knfst_spec = ModelSpec(
        name="KNFST",
        group="spectral_baselines",
        family="spectral",
        adapter="knfst",
        deterministic=True,
        device_policy="cpu",
        params={"gamma": "scale", "contamination": 0.01},
    )
    knfst = factory.create_detector(knfst_spec)
    knfst.fit(X_train)
    assert knfst.capabilities.supports_transform is True
    assert knfst.decision_function(X_test).shape == (X_test.shape[0],)


def test_deep_author_models_apply_hardware_profile_batch_cap_and_seed() -> None:
    factory = ModelAdapterFactory()
    hw = HardwareProfile(
        name="cpu_test_cap",
        device="cpu",
        max_deep_batch_size=16,
        classical_models_force_cpu=True,
    )
    X_train, X_test = _make_synthetic_split(seed=19)

    for adapter_key, model_name in (("drlad", "DRLAD"), ("neutral_ad", "NeuTraL_AD")):
        spec = ModelSpec(
            name=model_name,
            group="deep_baselines",
            family="deep",
            adapter=adapter_key,
            deterministic=False,
            device_policy="profile",
            params={"epochs": 1, "batch_size": 64, "lr": 0.001, "device": "auto"},
        )
        m1 = factory.create_detector(spec, hardware=hw, seed=123)
        m2 = factory.create_detector(spec, hardware=hw, seed=123)
        assert m1.resolved_device == "cpu"
        assert m1.get_params()["batch_size"] == 16

        m1.fit(X_train)
        m2.fit(X_train)
        s1 = m1.decision_function(X_test)
        s2 = m2.decision_function(X_test)
        assert s1.shape == (X_test.shape[0],)
        assert np.allclose(s1, s2, atol=1e-5)

        with pytest.raises(NotImplementedError):
            m1.transform(X_test)


def test_pyod_lazy_loader_and_adapter_with_mocked_pyod_module(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_pyod = types.ModuleType("pyod")
    fake_models = types.ModuleType("pyod.models")
    fake_iforest_mod = types.ModuleType("pyod.models.iforest")

    class _FakeIForest:
        def __init__(self, n_estimators: int = 100, random_state: int = 42) -> None:
            self.n_estimators = n_estimators
            self.random_state = random_state
            self.threshold_ = 0.0

        def fit(self, X: np.ndarray) -> "_FakeIForest":
            self.threshold_ = float(np.mean(np.linalg.norm(X, axis=1)))
            return self

        def decision_function(self, X: np.ndarray) -> np.ndarray:
            return np.linalg.norm(X, axis=1)

    fake_iforest_mod.IForest = _FakeIForest  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pyod", fake_pyod)
    monkeypatch.setitem(sys.modules, "pyod.models", fake_models)
    monkeypatch.setitem(sys.modules, "pyod.models.iforest", fake_iforest_mod)

    factory = ModelAdapterFactory()
    hw = HardwareProfile(name="gpu_test", device="cuda:0", classical_models_force_cpu=True)
    spec = ModelSpec(
        name="IForest",
        group="classical_baselines",
        family="classical",
        adapter="pyod_iforest",
        deterministic=False,
        device_policy="cpu",
        params={"n_estimators": 50, "random_state": 42},
    )
    detector = factory.create_detector(spec, hardware=hw, seed=99)
    assert detector.resolved_device == "cpu"
    assert detector.get_params()["random_state"] == 99

    X_train, X_test = _make_synthetic_split(seed=3)
    detector.fit(X_train)
    labels, scores = detector.predict_scores(X_test)
    assert scores.shape == (X_test.shape[0],)
    assert labels.shape == (X_test.shape[0],)


def test_pyod_deepsvdd_dynamic_in_features_and_alias_resolution() -> None:
    factory = ModelAdapterFactory()
    deep_yaml = load_yaml_file(REPO_ROOT / "configs" / "model" / "deep_baselines.yaml")["models"]["DeepSVDD"]
    assert "in_features" not in deep_yaml["params"], "Static in_features should not be present in deep_baselines.yaml"
    assert "n_features" not in deep_yaml["params"], "Static n_features should not be present in deep_baselines.yaml"

    spec = ModelSpec(
        name="DeepSVDD",
        group="deep_baselines",
        family=deep_yaml["family"],
        adapter=deep_yaml["adapter"],
        deterministic=bool(deep_yaml["deterministic"]),
        device_policy=deep_yaml["device_policy"],
        params=dict(deep_yaml["params"]),
    )

    # 1. Verify dynamic in_features override maps to n_features and lr maps to learning_rate
    loaded = factory.loader.load_raw_model(
        spec,
        params_override={"in_features": 8, "epochs": 2, "batch_size": 16, "verbose": 0},
    )
    assert loaded.resolved_params["n_features"] == 8
    assert loaded.resolved_params["epochs"] == 2
    assert loaded.resolved_params["learning_rate"] == pytest.approx(0.001)

    # 2. Verify fallback default avoids crash when loaded without prior knowledge of features
    loaded_default = factory.loader.load_raw_model(
        spec,
        params_override={"epochs": 1, "verbose": 0},
    )
    assert loaded_default.resolved_params["n_features"] == 1

    # 3. Verify detector fit() dynamically adapts to actual X_train feature dimension
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(24, 7)).astype(np.float64)
    X_test = rng.normal(size=(10, 7)).astype(np.float64)

    detector = factory.create_detector(
        spec,
        params_override={"epochs": 2, "batch_size": 8, "verbose": 0},
    )
    assert isinstance(detector, ModelPort)
    detector.fit(X_train)
    assert detector.is_fitted is True

    test_scores = detector.decision_function(X_test)
    assert test_scores.shape == (10,)
    assert np.all(np.isfinite(test_scores))

    labels, scores = detector.predict_scores(X_test, threshold=0.5)
    assert labels.shape == (10,)
    assert scores.shape == (10,)


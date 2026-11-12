"""Unit tests for Domain model runtime entities and loader/adapter ports."""

from __future__ import annotations

import pytest

from src.domain.entities.experiment_config import HardwareProfile, ModelSpec
from src.domain.entities.model_runtime import LoadedRawModel, ModelCapabilities, ModelSourceSpec
from src.domain.ports.model_ports import ModelAdapterFactoryPort, ModelLoaderPort, ModelPort


def test_model_runtime_entities_validate_invariants() -> None:
    src = ModelSourceSpec(
        adapter_key="sff_od",
        origin="sff_od_core",
        target="SFF-OD/models.py",
        symbol="SFF_OD",
        adapter_kind="sff_od",
        supports_transform=True,
    )
    assert src.origin == "sff_od_core"
    assert src.supports_transform is True

    with pytest.raises(ValueError, match="origin"):
        ModelSourceSpec(
            adapter_key="bad",
            origin="inside_src",
            target="src/bad.py",
            symbol="Bad",
            adapter_kind="sff_od",
        )

    with pytest.raises(ValueError, match="adapter_kind"):
        ModelSourceSpec(
            adapter_key="bad",
            origin="models_folder",
            target="models/x.py",
            symbol="X",
            adapter_kind="unknown_kind",
        )

    with pytest.raises(ValueError, match="device_policy"):
        ModelCapabilities(device_policy="tpu")

    with pytest.raises(ValueError, match="raw_instance"):
        LoadedRawModel(
            model_name="SFF_OD",
            adapter_key="sff_od",
            family="spectral",
            origin="sff_od_core",
            adapter_kind="sff_od",
            raw_instance=None,
        )


def test_model_ports_structural_protocols() -> None:
    class _FakeAdapter:
        model_name = "FakeDetector"
        model_family = "spectral"
        resolved_device = "cpu"
        is_fitted = False
        capabilities = ModelCapabilities(supports_transform=True, deterministic=True, device_policy="cpu")

        def fit(self, X_train, y_train=None):
            self.is_fitted = True
            return self

        def decision_function(self, X):
            return [0.1 for _ in X]

        def predict_scores(self, X, threshold=None):
            scores = self.decision_function(X)
            cutoff = 0.5 if threshold is None else threshold
            preds = [1 if s > cutoff else 0 for s in scores]
            return preds, scores

        def transform(self, X):
            return X

        def get_params(self):
            return {"k_neighbors": 10}

    class _FakeLoader:
        def describe_source(self, adapter_key: str) -> ModelSourceSpec:
            return ModelSourceSpec(
                adapter_key=adapter_key,
                origin="models_folder",
                target="models/fake.py",
                symbol="Fake",
                adapter_kind="author_baseline",
            )

        def load_raw_model(self, spec: ModelSpec, *, hardware: HardwareProfile | None = None, seed: int | None = None, params_override=None) -> LoadedRawModel:
            return LoadedRawModel(
                model_name=spec.name,
                adapter_key=spec.adapter,
                family=spec.family,
                origin="models_folder",
                adapter_kind="author_baseline",
                resolved_params=dict(spec.params),
                resolved_device="cpu",
                raw_instance=object(),
            )

    class _FakeFactory:
        def create_detector(self, spec: ModelSpec, *, hardware=None, seed=None, params_override=None) -> ModelPort:
            return _FakeAdapter()

    assert isinstance(_FakeAdapter(), ModelPort)
    assert isinstance(_FakeLoader(), ModelLoaderPort)
    assert isinstance(_FakeFactory(), ModelAdapterFactoryPort)

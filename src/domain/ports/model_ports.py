"""Abstract domain ports for loading external models and executing detectors cleanly."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from src.domain.entities.experiment_config import HardwareProfile, ModelSpec
from src.domain.entities.model_runtime import (
    LoadedRawModel,
    ModelCapabilities,
    ModelSourceSpec,
)


@runtime_checkable
class ModelPort(Protocol):
    """Uniform runtime detector contract consumed by Application scenarios and HPO."""

    @property
    def model_name(self) -> str:
        """Configured detector name (e.g., 'SFF_OD', 'DVM_AD', 'IForest')."""

    @property
    def model_family(self) -> str:
        """Detector family tag ('spectral', 'classical', 'deep')."""

    @property
    def resolved_device(self) -> str:
        """Actual device string active on the underlying model ('cpu', 'mps', 'cuda:0', ...)."""

    @property
    def is_fitted(self) -> bool:
        """Whether fit() has completed on nominal training samples."""

    @property
    def capabilities(self) -> ModelCapabilities:
        """Static/resolved capability metadata for this detector adapter."""

    def fit(self, X_train: Any, y_train: Any | None = None) -> "ModelPort":
        """Fit the detector on preprocessed one-class normal training features."""

    def decision_function(self, X: Any) -> Any:
        """Return 1D float outlier scores (higher score = more anomalous)."""

    def predict_scores(self, X: Any, threshold: float | None = None) -> tuple[Any, Any]:
        """Return binary predictions (0=normal, 1=outlier) and 1D anomaly scores."""

    def transform(self, X: Any) -> Any:
        """Project features into learned subspace when supported; raise NotImplementedError otherwise."""

    def get_params(self) -> dict[str, Any]:
        """Return effective resolved hyperparameters passed to the loaded external model."""


@runtime_checkable
class ModelLoaderPort(Protocol):
    """Port connecting Infrastructure adapters to external model definitions outside src/."""

    def describe_source(self, adapter_key: str) -> ModelSourceSpec:
        """Resolve the external storage descriptor for a configured adapter identifier."""

    def load_raw_model(
        self,
        spec: ModelSpec,
        *,
        hardware: HardwareProfile | None = None,
        seed: int | None = None,
        params_override: dict[str, Any] | None = None,
    ) -> LoadedRawModel:
        """Dynamically load and instantiate an unadapted external model with resolved hyperparameters."""


@runtime_checkable
class ModelAdapterFactoryPort(Protocol):
    """Factory port used to build initialized ModelPort adapters from ModelSpec configs."""

    def create_detector(
        self,
        spec: ModelSpec,
        *,
        hardware: HardwareProfile | None = None,
        seed: int | None = None,
        params_override: dict[str, Any] | None = None,
    ) -> ModelPort:
        """Load the configured external model via ModelLoaderPort and wrap it in a ModelPort adapter."""

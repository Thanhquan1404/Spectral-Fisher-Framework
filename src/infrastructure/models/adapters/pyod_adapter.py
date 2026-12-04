"""ModelPort adapter wrapping PyOD baseline detectors loaded lazily outside src/."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.domain.entities.model_runtime import LoadedRawModel, ModelCapabilities
from src.domain.ports.model_ports import ModelPort
from src.infrastructure.models.adapters import seed_runtime_generators


class PyOdModelAdapter:
    """Adapts PyOD classical, spectral, and deep anomaly detectors behind Domain ModelPort."""

    def __init__(self, loaded: LoadedRawModel, *, seed: int | None = None) -> None:
        self._loaded = loaded
        self._raw = loaded.raw_instance
        self._seed = seed
        self._fitted = False
        self._capabilities = ModelCapabilities(
            supports_transform=False,
            deterministic=loaded.deterministic,
            device_policy=loaded.device_policy,
        )

    @property
    def model_name(self) -> str:
        return self._loaded.model_name

    @property
    def model_family(self) -> str:
        return self._loaded.family

    @property
    def resolved_device(self) -> str:
        return self._loaded.resolved_device

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._capabilities

    def fit(self, X_train: Any, y_train: Any | None = None) -> ModelPort:
        seed_runtime_generators(self._seed)
        X_arr = np.asarray(X_train, dtype=np.float32)
        if hasattr(self._raw, "n_features") and getattr(self._raw, "n_features", None) != X_arr.shape[1]:
            raw_cls = type(self._raw)
            reinst_params = dict(self._loaded.resolved_params)
            reinst_params["n_features"] = int(X_arr.shape[1])
            self._raw = raw_cls(**reinst_params)
        self._raw.fit(X_arr)
        self._fitted = True
        return self

    def decision_function(self, X: Any) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError(f"Detector {self.model_name!r} must be fitted before scoring.")
        X_arr = np.asarray(X, dtype=np.float32)
        scores = self._raw.decision_function(X_arr)
        return np.asarray(scores, dtype=np.float32).ravel()

    def training_scores(self, X_train: Any) -> np.ndarray:
        """Return PyOD in-sample decision_scores_ when available to avoid NN self-match."""
        if not self._fitted:
            raise RuntimeError(f"Detector {self.model_name!r} must be fitted before scoring.")
        stored = getattr(self._raw, "decision_scores_", None)
        if stored is not None:
            return np.asarray(stored, dtype=np.float32).ravel()
        return self.decision_function(X_train)

    def predict_scores(
        self, X: Any, threshold: float | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        scores = self.decision_function(X)
        cutoff = (
            float(threshold)
            if threshold is not None
            else float(getattr(self._raw, "threshold_", 0.0) or 0.0)
        )
        labels = (scores > cutoff).astype(np.int64)
        return labels, scores

    def transform(self, X: Any) -> Any:
        raise NotImplementedError(
            f"PyOD detector {self.model_name!r} does not expose a latent projection transform()."
        )

    def get_params(self) -> dict[str, Any]:
        return dict(self._loaded.resolved_params)

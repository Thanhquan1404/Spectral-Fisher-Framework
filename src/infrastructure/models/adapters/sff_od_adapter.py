"""ModelPort adapter wrapping SFF_OD (and LDA_NoGraph) loaded from SFF-OD/models.py."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.domain.entities.model_runtime import LoadedRawModel, ModelCapabilities
from src.domain.ports.model_ports import ModelPort


class SffOdModelAdapter:
    """Adapts SFF-OD/models.py::SFF_OD behind Domain ModelPort for RQ1-RQ5 execution."""

    def __init__(self, loaded: LoadedRawModel) -> None:
        self._loaded = loaded
        self._raw = loaded.raw_instance
        self._fitted = False
        self._capabilities = ModelCapabilities(
            supports_transform=True,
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

    @property
    def projection_matrix(self) -> np.ndarray | None:
        """Expose learned Theta projection matrix for RQ5 spectral diagnostics."""
        return getattr(self._raw, "theta", None)

    def fit(self, X_train: Any, y_train: Any | None = None) -> ModelPort:
        X_arr = np.asarray(X_train, dtype=np.float64)
        self._raw.fit(X_arr)
        self._fitted = True
        return self

    def decision_function(self, X: Any) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError(f"Detector {self.model_name!r} must be fitted before scoring.")
        X_arr = np.asarray(X, dtype=np.float64)
        return np.asarray(self._raw.decision_function(X_arr), dtype=np.float64).ravel()

    def training_scores(self, X_train: Any) -> np.ndarray:
        """Compute non-self nominal training deviance scores for (1 - nu) calibration."""
        if not self._fitted:
            raise RuntimeError(f"Detector {self.model_name!r} must be fitted before scoring.")
        nn_model = getattr(self._raw, "nn_model", None)
        X_arr = np.asarray(X_train, dtype=np.float64)
        if nn_model is not None and len(X_arr) > 1:
            projected = self.transform(X_arr)
            distances, _ = nn_model.kneighbors(projected, n_neighbors=2)
            return np.asarray(distances[:, 1], dtype=np.float64).ravel()
        return self.decision_function(X_arr)

    def predict_scores(
        self, X: Any, threshold: float | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        scores = self.decision_function(X)
        cutoff = (
            float(threshold)
            if threshold is not None
            else float(getattr(self._raw, "threshold", 0.0) or 0.0)
        )
        labels = (scores > cutoff).astype(np.int64)
        return labels, scores

    def transform(self, X: Any) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError(f"Detector {self.model_name!r} must be fitted before transform.")
        X_arr = np.asarray(X, dtype=np.float64)
        return np.asarray(self._raw.transform(X_arr), dtype=np.float64)

    def get_params(self) -> dict[str, Any]:
        return dict(self._loaded.resolved_params)

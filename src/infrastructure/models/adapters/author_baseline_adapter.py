"""ModelPort adapter wrapping author baselines loaded from /models (DVM_AD, KNFST, DRLAD, NeuTraLAD)."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.domain.entities.model_runtime import LoadedRawModel, ModelCapabilities
from src.domain.ports.model_ports import ModelPort
from src.infrastructure.models.adapters import seed_runtime_generators


class AuthorBaselineModelAdapter:
    """Adapts standalone external baseline implementations stored in /models behind ModelPort."""

    def __init__(self, loaded: LoadedRawModel, *, seed: int | None = None) -> None:
        self._loaded = loaded
        self._raw = loaded.raw_instance
        self._seed = seed
        self._fitted = False
        self._capabilities = ModelCapabilities(
            supports_transform=loaded.supports_transform and hasattr(self._raw, "transform"),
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
        seed_runtime_generators(self._seed, seed_torch=(self._loaded.family == "deep"))
        X_arr = np.asarray(X_train)
        self._raw.fit(X_arr)
        self._fitted = True
        return self

    def decision_function(self, X: Any) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError(f"Detector {self.model_name!r} must be fitted before scoring.")
        scores = self._raw.decision_function(np.asarray(X))
        return np.asarray(scores, dtype=np.float64).ravel()

    def training_scores(self, X_train: Any) -> np.ndarray:
        """Return training nominal scores, excluding exact self-matches for basepoint models."""
        if not self._fitted:
            raise RuntimeError(f"Detector {self.model_name!r} must be fitted before scoring.")
        stored = getattr(self._raw, "train_scores_", None)
        if stored is not None:
            return np.asarray(stored, dtype=np.float64).ravel()
        basepoints = getattr(self._raw, "basepoint_X", None)
        if basepoints is not None and len(basepoints) > 1 and self._capabilities.supports_transform:
            from sklearn.neighbors import NearestNeighbors

            projected = np.asarray(self.transform(X_train), dtype=np.asarray(basepoints).dtype)
            nn = NearestNeighbors(n_neighbors=2).fit(basepoints)
            distances, _ = nn.kneighbors(projected)
            return np.asarray(distances[:, 1], dtype=np.float64).ravel()
        return self.decision_function(X_train)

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
        if not self._capabilities.supports_transform:
            raise NotImplementedError(
                f"Detector {self.model_name!r} ({self._loaded.adapter_key}) does not implement transform()."
            )
        if not self._fitted:
            raise RuntimeError(f"Detector {self.model_name!r} must be fitted before transform.")
        return np.asarray(self._raw.transform(np.asarray(X)), dtype=np.float64)

    def get_params(self) -> dict[str, Any]:
        return dict(self._loaded.resolved_params)

    def offload_to_cpu(self) -> None:
        """Move underlying PyTorch modules to Host RAM to free GPU VRAM."""
        if hasattr(self._raw, "offload_to_cpu"):
            self._raw.offload_to_cpu()
            return
        for attr in ("net", "model", "network"):
            mod = getattr(self._raw, attr, None)
            if mod is not None and hasattr(mod, "to"):
                mod.to("cpu")

    def release_resources(self) -> None:
        """Release underlying GPU/RAM model references after unit completion."""
        if hasattr(self._raw, "release_resources"):
            self._raw.release_resources()
            return
        self.offload_to_cpu()
        self._raw = None

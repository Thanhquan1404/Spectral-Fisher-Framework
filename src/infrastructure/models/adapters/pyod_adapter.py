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
        self._seed = seed
        self._fitted = False
        self._capabilities = ModelCapabilities(
            supports_transform=False,
            deterministic=loaded.deterministic,
            device_policy=loaded.device_policy,
        )

        # Route deep PyOD baselines to CUDA-accelerated, crash-resilient implementations
        params = dict(loaded.resolved_params)
        model_name = loaded.model_name
        adapter_type = getattr(loaded, "adapter_key", None) or getattr(loaded, "adapter", "")

        if model_name == "DeepSVDD" or adapter_type == "pyod_deepsvdd":
            from src.infrastructure.models.adapters.fast_pyod_deep import AcceleratedDeepSVDD

            self._raw = AcceleratedDeepSVDD(
                epochs=int(params.get("epochs", 50)),
                batch_size=int(params.get("batch_size", 64)),
                lr=float(params.get("lr", params.get("learning_rate", 0.001))),
                contamination=float(params.get("contamination", 0.1)),
                device=loaded.resolved_device,
                random_state=seed,
            )
        elif model_name == "AutoEncoder" or adapter_type == "pyod_autoencoder":
            from src.infrastructure.models.adapters.fast_pyod_deep import AcceleratedAutoEncoder

            self._raw = AcceleratedAutoEncoder(
                epoch_num=int(params.get("epoch_num", params.get("epochs", 50))),
                batch_size=int(params.get("batch_size", 64)),
                lr=float(params.get("lr", 0.001)),
                contamination=float(params.get("contamination", 0.1)),
                hidden_neuron_list=params.get("hidden_neuron_list", [64, 32]),
                device=loaded.resolved_device,
                random_state=seed,
            )
        elif model_name == "DIF" or adapter_type == "pyod_dif":
            from src.infrastructure.models.adapters.fast_pyod_deep import AcceleratedDIF

            self._raw = AcceleratedDIF(
                batch_size=int(params.get("batch_size", 1024)),
                n_ensemble=int(params.get("n_ensemble", 50)),
                n_estimators=int(params.get("n_estimators", 6)),
                contamination=float(params.get("contamination", 0.1)),
                device=loaded.resolved_device if loaded.resolved_device != "cpu" else None,
                random_state=seed,
                n_jobs=int(params.get("n_jobs", 10)),
            )
        else:
            self._raw = loaded.raw_instance
            if model_name == "LUNAR" and hasattr(self._raw, "n_jobs"):
                setattr(self._raw, "n_jobs", int(params.get("n_jobs", 10)))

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

    def offload_to_cpu(self) -> None:
        """Move underlying PyTorch modules to Host RAM to free GPU VRAM."""
        if hasattr(self._raw, "offload_to_cpu"):
            self._raw.offload_to_cpu()
            return
        for attr in ("net", "model", "network"):
            mod = getattr(self._raw, attr, None)
            if mod is not None and hasattr(mod, "to"):
                mod.to("cpu")
        if hasattr(self._raw, "device"):
            try:
                setattr(self._raw, "device", "cpu")
            except Exception:
                pass

    def release_resources(self) -> None:
        """Release underlying GPU/RAM model references after unit completion."""
        if hasattr(self._raw, "release_resources"):
            self._raw.release_resources()
            return
        self.offload_to_cpu()
        self._raw = None

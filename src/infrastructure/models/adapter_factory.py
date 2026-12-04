"""Infrastructure ModelAdapterFactoryPort combining ModelLoaderPort and ModelPort wrappers."""

from __future__ import annotations

from typing import Any

from src.domain.entities.experiment_config import HardwareProfile, ModelSpec
from src.domain.ports.model_ports import ModelLoaderPort, ModelPort
from src.infrastructure.models.adapters.author_baseline_adapter import AuthorBaselineModelAdapter
from src.infrastructure.models.adapters.pyod_adapter import PyOdModelAdapter
from src.infrastructure.models.adapters.sff_od_adapter import SffOdModelAdapter
from src.infrastructure.models.adapters.sff_od_v1_2_adapter import SffOdV12ModelAdapter
from src.infrastructure.models.adapters.sff_od_v2_adapter import SffOdV2ModelAdapter
from src.infrastructure.models.adapters.sff_od_v2_2_adapter import SffOdV22ModelAdapter
from src.infrastructure.models.storage_model_loader import StorageModelLoader


class ModelAdapterFactory:
    """Implements ModelAdapterFactoryPort by loading raw models via ModelLoaderPort."""

    def __init__(self, loader: ModelLoaderPort | None = None) -> None:
        self._loader: ModelLoaderPort = loader if loader is not None else StorageModelLoader()

    @property
    def loader(self) -> ModelLoaderPort:
        return self._loader

    def create_detector(
        self,
        spec: ModelSpec,
        *,
        hardware: HardwareProfile | None = None,
        seed: int | None = None,
        params_override: dict[str, Any] | None = None,
    ) -> ModelPort:
        loaded = self._loader.load_raw_model(
            spec,
            hardware=hardware,
            seed=seed,
            params_override=params_override,
        )
        if loaded.adapter_kind == "sff_od":
            return SffOdModelAdapter(loaded)
        if loaded.adapter_kind == "sff_od_v1_2":
            return SffOdV12ModelAdapter(loaded)
        if loaded.adapter_kind == "sff_od_v2":
            return SffOdV2ModelAdapter(loaded)
        if loaded.adapter_kind == "sff_od_v2_2":
            return SffOdV22ModelAdapter(loaded)
        if loaded.adapter_kind == "author_baseline":
            return AuthorBaselineModelAdapter(loaded, seed=seed)
        if loaded.adapter_kind == "pyod":
            return PyOdModelAdapter(loaded, seed=seed)
        raise ValueError(f"Unsupported adapter_kind: {loaded.adapter_kind!r}")

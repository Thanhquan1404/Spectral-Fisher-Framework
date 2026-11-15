"""Concrete ModelLoaderPort loading raw models from /models and SFF-OD/ outside src/."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

from src.domain.entities.experiment_config import HardwareProfile, ModelSpec
from src.domain.entities.model_runtime import LoadedRawModel, ModelSourceSpec
from src.infrastructure.models.hyperparameter_resolver import resolve_constructor_params
from src.infrastructure.models.model_source_map import resolve_model_source

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]


def _ensure_directory_package(pkg_name: str, directory: Path) -> None:
    """Register a lightweight namespace-like package module so relative imports inside external folders succeed."""
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(directory)]  # type: ignore[attr-defined]
        pkg.__package__ = pkg_name
        sys.modules[pkg_name] = pkg


def _load_symbol_from_directory_file(
    package_prefix: str,
    directory: Path,
    relative_file: str,
    symbol: str,
) -> type[Any]:
    file_path = (directory / relative_file).resolve()
    if not file_path.exists():
        raise FileNotFoundError(
            f"External model file not found at {file_path} while loading {symbol!r}."
        )

    dir_digest = hashlib.sha1(str(directory.resolve()).encode("utf-8")).hexdigest()[:8]
    pkg_name = f"{package_prefix}_{dir_digest}"
    _ensure_directory_package(pkg_name, directory.resolve())

    module_stem = file_path.stem
    qualified_name = f"{pkg_name}.{module_stem}"
    if qualified_name in sys.modules:
        module = sys.modules[qualified_name]
    else:
        spec = importlib.util.spec_from_file_location(qualified_name, file_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not build import spec for external model at {file_path}.")
        module = importlib.util.module_from_spec(spec)
        module.__package__ = pkg_name
        sys.modules[qualified_name] = module
        spec.loader.exec_module(module)

    if not hasattr(module, symbol):
        raise AttributeError(f"Symbol {symbol!r} not found in external model file {file_path}.")
    return getattr(module, symbol)


class StorageModelLoader:
    """Implements Domain ModelLoaderPort over /models, SFF-OD/, and lazy PyOD modules."""

    def __init__(
        self,
        *,
        repo_root: str | Path | None = None,
        models_dir: str | Path = "models",
        sff_od_dir: str | Path = "models",
    ) -> None:
        self._repo_root = Path(repo_root).resolve() if repo_root else _DEFAULT_REPO_ROOT
        raw_models = Path(models_dir)
        self._models_dir = raw_models if raw_models.is_absolute() else (self._repo_root / raw_models)
        raw_sff = Path(sff_od_dir)
        self._sff_od_dir = raw_sff if raw_sff.is_absolute() else (self._repo_root / raw_sff)

    @property
    def models_dir(self) -> Path:
        return self._models_dir

    @property
    def sff_od_dir(self) -> Path:
        return self._sff_od_dir

    def describe_source(self, adapter_key: str) -> ModelSourceSpec:
        return resolve_model_source(adapter_key)

    def _load_target_class(self, source: ModelSourceSpec) -> type[Any]:
        if source.origin == "sff_od_core":
            search_dir = self._models_dir if (self._models_dir / source.target).exists() else self._sff_od_dir
            prefix = "_ext_models_storage" if search_dir == self._models_dir else "_ext_sff_od_core"
            return _load_symbol_from_directory_file(
                prefix,
                search_dir,
                source.target,
                source.symbol,
            )
        if source.origin == "models_folder":
            return _load_symbol_from_directory_file(
                "_ext_models_storage",
                self._models_dir,
                source.target,
                source.symbol,
            )
        if source.origin == "external_pyod":
            try:
                mod = importlib.import_module(source.target)
            except ImportError as exc:
                raise ImportError(
                    f"Optional dependency 'pyod' is required for adapter {source.adapter_key!r} "
                    f"({source.target}.{source.symbol}). Run setup or `uv sync` to install PyOD."
                ) from exc
            return getattr(mod, source.symbol)
        raise ValueError(f"Unsupported model origin: {source.origin!r}")

    def load_raw_model(
        self,
        spec: ModelSpec,
        *,
        hardware: HardwareProfile | None = None,
        seed: int | None = None,
        params_override: dict[str, Any] | None = None,
    ) -> LoadedRawModel:
        source = self.describe_source(spec.adapter)
        target_cls = self._load_target_class(source)
        resolved_params, resolved_device = resolve_constructor_params(
            spec,
            target_cls,
            hardware=hardware,
            seed=seed,
            params_override=params_override,
        )
        raw_instance = target_cls(**resolved_params)
        return LoadedRawModel(
            model_name=spec.name,
            adapter_key=spec.adapter,
            family=spec.family,
            origin=source.origin,
            adapter_kind=source.adapter_kind,
            resolved_params=resolved_params,
            resolved_device=resolved_device,
            supports_transform=source.supports_transform,
            deterministic=spec.deterministic,
            device_policy=spec.device_policy,
            raw_instance=raw_instance,
        )

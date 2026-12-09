"""Pure domain value objects describing external model loading and runtime metadata.

Zero external framework or I/O dependencies (standard library only).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

_VALID_MODEL_ORIGINS: tuple[str, ...] = ("sff_od_core", "models_folder", "external_pyod")
_VALID_ADAPTER_KINDS: tuple[str, ...] = ("sff_od", "sff_od_v1_2", "sff_od_v2", "sff_od_v2_2", "author_baseline", "pyod")


@dataclass(frozen=True)
class ModelSourceSpec:
    """Metadata mapping a ModelSpec.adapter key to external storage outside src/."""

    adapter_key: str
    origin: str
    target: str
    symbol: str
    adapter_kind: str
    supports_transform: bool = False

    def __post_init__(self) -> None:
        if not self.adapter_key:
            raise ValueError("ModelSourceSpec.adapter_key must be non-empty.")
        if self.origin not in _VALID_MODEL_ORIGINS:
            raise ValueError(
                f"Unsupported ModelSourceSpec.origin: {self.origin!r}. Valid: {_VALID_MODEL_ORIGINS}"
            )
        if not self.target or not self.symbol:
            raise ValueError("ModelSourceSpec requires non-empty target and symbol.")
        if self.adapter_kind not in _VALID_ADAPTER_KINDS:
            raise ValueError(
                f"Unsupported ModelSourceSpec.adapter_kind: {self.adapter_kind!r}. "
                f"Valid: {_VALID_ADAPTER_KINDS}"
            )


@dataclass(frozen=True)
class ModelCapabilities:
    """Runtime behavioral capabilities reported by an initialized ModelPort adapter."""

    supports_transform: bool = False
    deterministic: bool = True
    device_policy: str = "cpu"

    def __post_init__(self) -> None:
        if self.device_policy not in ("cpu", "profile"):
            raise ValueError(
                f"ModelCapabilities.device_policy must be 'cpu' or 'profile', got {self.device_policy!r}."
            )


@dataclass(frozen=True)
class LoadedRawModel:
    """Loaded unadapted external model instance plus resolved hyperparameters and runtime device."""

    model_name: str
    adapter_key: str
    family: str
    origin: str
    adapter_kind: str
    resolved_params: dict[str, Any] = field(default_factory=dict)
    resolved_device: str = "cpu"
    supports_transform: bool = False
    deterministic: bool = True
    device_policy: str = "cpu"
    raw_instance: Any = None

    def __post_init__(self) -> None:
        if not self.model_name or not self.adapter_key:
            raise ValueError("LoadedRawModel requires non-empty model_name and adapter_key.")
        if self.origin not in _VALID_MODEL_ORIGINS:
            raise ValueError(f"Unsupported LoadedRawModel.origin: {self.origin!r}")
        if self.adapter_kind not in _VALID_ADAPTER_KINDS:
            raise ValueError(f"Unsupported LoadedRawModel.adapter_kind: {self.adapter_kind!r}")
        if self.raw_instance is None:
            raise ValueError("LoadedRawModel.raw_instance must not be None.")


@dataclass
class BatchedUnitSpec:
    """Specification of a single unit within a batched execution slice."""

    unit_id: str
    model_name: str
    seed: int
    X_train: Any
    X_test: Any
    params: dict[str, Any]


@dataclass
class BatchedUnitResult:
    """Output scores and threshold for a single unit within a batched slice."""

    unit_id: str
    model_name: str
    seed: int
    train_scores: Any
    test_scores: Any
    threshold: float

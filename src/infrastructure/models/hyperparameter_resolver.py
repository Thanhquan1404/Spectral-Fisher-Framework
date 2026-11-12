"""Hyperparameter, device policy, and constructor-signature resolver for loaded models."""

from __future__ import annotations

import inspect
from copy import deepcopy
from typing import Any

from src.domain.entities.experiment_config import HardwareProfile, ModelSpec

_SEED_PARAM_ALIASES: tuple[str, ...] = ("random_state", "random_seed", "seed")


def resolve_effective_device(
    spec: ModelSpec,
    hardware: HardwareProfile | None,
) -> str:
    """Resolve runtime device ('cpu', 'mps', 'cuda', ...) respecting ModelSpec.device_policy."""
    if spec.device_policy == "cpu" or hardware is None:
        return "cpu"
    if spec.family != "deep" and hardware.classical_models_force_cpu:
        return "cpu"
    return hardware.device


def resolve_constructor_params(
    spec: ModelSpec,
    target_cls: type[Any],
    *,
    hardware: HardwareProfile | None = None,
    seed: int | None = None,
    params_override: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    """Merge YAML params + runtime overrides + device/seed and filter to target signature."""
    resolved_device = resolve_effective_device(spec, hardware)
    merged: dict[str, Any] = deepcopy(spec.params)
    if params_override:
        merged.update(deepcopy(params_override))

    if merged.get("device") == "auto" or ("device" in merged and spec.device_policy == "profile"):
        merged["device"] = resolved_device

    if spec.device_policy == "profile" and hardware is not None and "batch_size" in merged:
        merged["batch_size"] = min(int(merged["batch_size"]), int(hardware.max_deep_batch_size))

    sig = inspect.signature(target_cls.__init__)
    params = sig.parameters
    accepts_var_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    accepted_names = set(params.keys()) - {"self"}

    if seed is not None:
        for alias in _SEED_PARAM_ALIASES:
            if alias in accepted_names:
                merged[alias] = int(seed)

    if accepts_var_kwargs:
        return merged, resolved_device

    filtered = {key: val for key, val in merged.items() if key in accepted_names}
    return filtered, resolved_device

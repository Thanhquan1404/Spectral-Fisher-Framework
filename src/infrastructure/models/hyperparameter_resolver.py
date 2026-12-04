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

    # Resolve parameter name aliases across diverse model implementations
    if "n_features" in accepted_names and "n_features" not in merged:
        if "in_features" in merged:
            merged["n_features"] = merged["in_features"]
    if "in_features" in accepted_names and "in_features" not in merged:
        if "n_features" in merged:
            merged["in_features"] = merged["n_features"]

    if "learning_rate" in accepted_names and "learning_rate" not in merged:
        if "lr" in merged:
            merged["learning_rate"] = merged["lr"]
    if "lr" in accepted_names and "lr" not in merged:
        if "learning_rate" in merged:
            merged["lr"] = merged["learning_rate"]

    if "epoch_num" in accepted_names and "epoch_num" not in merged:
        if "epochs" in merged:
            merged["epoch_num"] = merged["epochs"]
    if "num_epochs" in accepted_names and "num_epochs" not in merged:
        if "epochs" in merged:
            merged["num_epochs"] = merged["epochs"]

    if "n_jobs" in accepted_names and "n_jobs" not in merged:
        if hardware is not None and hardware.num_workers > 0:
            merged["n_jobs"] = int(hardware.num_workers)

    # Provide safe fallback for mandatory dimension parameters lacking defaults (e.g. PyOD DeepSVDD)
    for dim_param in ("n_features", "in_features"):
        if dim_param in accepted_names and dim_param not in merged:
            p_obj = params[dim_param]
            if p_obj.default == inspect.Parameter.empty:
                merged[dim_param] = 1

    if accepts_var_kwargs:
        return merged, resolved_device

    filtered = {key: val for key, val in merged.items() if key in accepted_names}
    return filtered, resolved_device

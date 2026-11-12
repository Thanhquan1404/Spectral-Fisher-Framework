"""Single-responsibility runtime hardware detector and profile resolver."""

from __future__ import annotations

import os
import platform
from typing import Any, Mapping

from src.domain.entities.experiment_config import HardwareProfile


def _detect_torch_backends() -> tuple[bool, bool]:
    """Safely check CUDA and MPS availability without requiring torch."""
    try:
        import torch  # type: ignore import-not-found
    except Exception:
        return False, False

    cuda_ok = bool(torch.cuda.is_available())
    mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
    mps_ok = bool(mps_backend is not None and mps_backend.is_available())
    return cuda_ok, mps_ok


def probe_runtime_hardware(
    *,
    os_name: str | None = None,
    cuda_available: bool | None = None,
    mps_available: bool | None = None,
    cpu_count: int | None = None,
) -> dict[str, Any]:
    """Return observed or injected OS, CPU, CUDA, and MPS capabilities."""
    detected_os = os_name if os_name is not None else platform.system()
    detected_cpus = cpu_count if cpu_count is not None else (os.cpu_count() or 1)

    if cuda_available is None or mps_available is None:
        torch_cuda, torch_mps = _detect_torch_backends()
        resolved_cuda = torch_cuda if cuda_available is None else cuda_available
        resolved_mps = torch_mps if mps_available is None else mps_available
    else:
        resolved_cuda = cuda_available
        resolved_mps = mps_available

    return {
        "os_name": detected_os,
        "cpu_count": int(detected_cpus),
        "cuda_available": bool(resolved_cuda),
        "mps_available": bool(resolved_mps),
    }


def _select_auto_profile_name(probe: Mapping[str, Any], profiles: Mapping[str, Any]) -> str:
    if probe.get("cuda_available") and "nvidia_cuda" in profiles:
        return "nvidia_cuda"
    if probe.get("os_name") == "Darwin" and probe.get("mps_available") and "apple_silicon_mps" in profiles:
        return "apple_silicon_mps"
    if "cpu_only" in profiles:
        return "cpu_only"
    raise KeyError("Hardware profiles must include 'cpu_only' as a safe fallback.")


def resolve_hardware_profile(
    hardware_cfg: Mapping[str, Any],
    *,
    explicit_profile: str | None = None,
    env_var: str = "SFF_HARDWARE_PROFILE",
    probe: Mapping[str, Any] | None = None,
) -> HardwareProfile:
    """Resolve explicit, env-var, or 'auto' hardware config into HardwareProfile."""
    profiles = hardware_cfg.get("profiles", {})
    if not isinstance(profiles, Mapping) or not profiles:
        raise ValueError("hardware.profiles mapping must be non-empty.")

    env_override = os.environ.get(env_var)
    requested = explicit_profile or env_override or str(hardware_cfg.get("active_profile", "auto"))

    runtime_probe = probe if probe is not None else probe_runtime_hardware()
    profile_name = (
        _select_auto_profile_name(runtime_probe, profiles)
        if requested == "auto"
        else requested
    )

    if profile_name not in profiles:
        available = ", ".join(sorted(profiles.keys()))
        raise KeyError(f"Unknown hardware profile {profile_name!r}. Available: {available}")

    raw = profiles[profile_name]
    return HardwareProfile(
        name=profile_name,
        device=str(raw.get("device", "cpu")),
        num_workers=int(raw.get("num_workers", 4)),
        vram_limit_gb=float(raw["vram_limit_gb"]) if raw.get("vram_limit_gb") is not None else None,
        amp_enabled=bool(raw.get("amp_enabled", False)),
        max_deep_batch_size=int(raw.get("max_deep_batch_size", 256)),
        pin_memory=bool(raw.get("pin_memory", False)),
        clear_cuda_cache_per_fold=bool(raw.get("clear_cuda_cache_per_fold", False)),
        mps_fallback_to_cpu=bool(raw.get("mps_fallback_to_cpu", False)),
        classical_models_force_cpu=bool(hardware_cfg.get("classical_models_force_cpu", True)),
    )

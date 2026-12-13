"""Single-responsibility runtime hardware detector and profile resolver."""

from __future__ import annotations

import os
import platform
import subprocess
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


def _detect_detailed_gpu_info() -> dict[str, Any]:
    """Extract GPU name, VRAM in GB, and compute capability when CUDA is active."""
    info: dict[str, Any] = {
        "cuda_device_name": None,
        "cuda_vram_gb": None,
        "cuda_compute_capability": None,
        "cuda_version": None,
    }
    try:
        import torch  # type: ignore import-not-found
        if torch.cuda.is_available():
            info["cuda_device_name"] = str(torch.cuda.get_device_name(0))
            props = torch.cuda.get_device_properties(0)
            info["cuda_vram_gb"] = round(float(props.total_memory) / (1024.0 ** 3), 2)
            info["cuda_compute_capability"] = f"{props.major}.{props.minor}"
            info["cuda_version"] = getattr(getattr(torch, "version", None), "cuda", None)
    except Exception:
        pass
    return info


def _detect_host_ram_gb() -> float | None:
    """Extract total host RAM in GB safely using psutil."""
    try:
        import psutil
        return round(float(psutil.virtual_memory().total) / (1024.0 ** 3), 2)
    except Exception:
        return None


def _detect_cpu_brand() -> str | None:
    """Best-effort CPU model brand string across macOS, Linux, and Windows."""
    sys_name = platform.system()
    try:
        if sys_name == "Darwin":
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=0.5,
            ).strip()
            if out:
                return out
        elif sys_name == "Linux":
            cpuinfo = "/proc/cpuinfo"
            if os.path.exists(cpuinfo):
                with open(cpuinfo, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        if line.lower().startswith("model name"):
                            parts = line.split(":", 1)
                            if len(parts) == 2 and parts[1].strip():
                                return parts[1].strip()
        elif sys_name == "Windows":
            try:
                import winreg  # type: ignore[import-not-found]
                with winreg.OpenKey(
                    winreg.HKEY_LOCAL_MACHINE,
                    r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
                ) as key:
                    val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                    if str(val).strip():
                        return str(val).strip()
            except Exception:
                pass
    except Exception:
        pass
    proc = platform.processor().strip()
    return proc or None


def _detect_cpu_physical_cores() -> int | None:
    try:
        import psutil
        return psutil.cpu_count(logical=False)
    except Exception:
        return None


def _detect_library_versions() -> dict[str, str | None]:
    """Collect installed runtime versions for reproducibility declarations."""
    libs = ("numpy", "scipy", "sklearn", "pyod", "torch", "faiss", "psutil")
    versions: dict[str, str | None] = {}
    for mod_name in libs:
        try:
            mod = __import__(mod_name)
            versions[mod_name] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            versions[mod_name] = None
    return versions


def resolve_host_tag(
    explicit_tag: str | None = None,
    probe: Mapping[str, Any] | None = None,
) -> str:
    """Resolve a human-readable host identifier tag for multi-host experiment tracking."""
    if explicit_tag and explicit_tag.strip():
        return explicit_tag.strip()
    runtime = dict(probe) if probe is not None else probe_runtime_hardware()
    os_name = str(runtime.get("os_name") or platform.system()).lower()
    if runtime.get("cuda_available") and runtime.get("cuda_device_name"):
        gpu_slug = (
            str(runtime["cuda_device_name"])
            .lower()
            .replace("nvidia", "")
            .replace("geforce", "")
            .replace("tesla", "")
            .strip()
            .replace(" ", "_")
        )
        gpu_slug = "_".join(tok for tok in gpu_slug.split("_") if tok)
        return f"{os_name}_{gpu_slug or 'cuda'}"
    if runtime.get("mps_available"):
        return f"{os_name}_mps"
    return f"{os_name}_cpu"


def probe_runtime_hardware(
    *,
    os_name: str | None = None,
    cuda_available: bool | None = None,
    mps_available: bool | None = None,
    cpu_count: int | None = None,
    cuda_vram_gb: float | None = None,
    cuda_device_name: str | None = None,
    cuda_compute_capability: str | None = None,
    host_ram_gb: float | None = None,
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

    gpu_details = _detect_detailed_gpu_info() if resolved_cuda else {}

    return {
        "os_name": detected_os,
        "cpu_count": int(detected_cpus),
        "cuda_available": bool(resolved_cuda),
        "mps_available": bool(resolved_mps),
        "cuda_device_name": cuda_device_name if cuda_device_name is not None else gpu_details.get("cuda_device_name"),
        "cuda_vram_gb": cuda_vram_gb if cuda_vram_gb is not None else gpu_details.get("cuda_vram_gb"),
        "cuda_compute_capability": cuda_compute_capability if cuda_compute_capability is not None else gpu_details.get("cuda_compute_capability"),
        "cuda_version": gpu_details.get("cuda_version"),
        "host_ram_gb": host_ram_gb if host_ram_gb is not None else _detect_host_ram_gb(),
    }


def _select_auto_profile_name(probe: Mapping[str, Any], profiles: Mapping[str, Any]) -> str:
    if probe.get("cuda_available"):
        vram_gb = probe.get("cuda_vram_gb")
        if vram_gb is not None:
            if vram_gb <= 6.5 and "nvidia_cuda_6gb" in profiles:
                return "nvidia_cuda_6gb"
            if vram_gb > 32.0 and "nvidia_cuda_a100" in profiles:
                return "nvidia_cuda_a100"
            if vram_gb > 20.0 and "nvidia_cuda_l4" in profiles:
                return "nvidia_cuda_l4"
            if vram_gb > 12.5 and "nvidia_cuda_t4" in profiles:
                return "nvidia_cuda_t4"
        if "nvidia_cuda" in profiles:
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
        max_hardware_usage_pct=float(raw.get("max_hardware_usage_pct", 90.0)),
        max_batched_models=int(raw.get("max_batched_models", 25)),
        use_cuda_graphs=bool(raw.get("use_cuda_graphs", True)),
        cpu_thread_cap_pct=float(raw.get("cpu_thread_cap_pct", 90.0)),
        gpu_thermal_soft_limit_c=float(raw.get("gpu_thermal_soft_limit_c", 83.0)),
        gpu_thermal_hard_limit_c=float(raw.get("gpu_thermal_hard_limit_c", 90.0)),
        clear_cuda_cache_every_n_units=int(raw.get("clear_cuda_cache_every_n_units", 25)),
        allow_tf32=bool(raw.get("allow_tf32", False)),
    )


def collect_hardware_declaration(
    profile: HardwareProfile,
    probe: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    """Capture comprehensive hardware signature and generate copy-pasteable paper declaration."""
    runtime_probe = dict(probe) if probe is not None else probe_runtime_hardware()
    os_name = str(runtime_probe.get("os_name") or platform.system())
    os_release = str(platform.release())
    cpu_count = int(runtime_probe.get("cpu_count") or os.cpu_count() or 1)
    host_ram = runtime_probe.get("host_ram_gb")
    py_ver = platform.python_version()

    gpu_name = runtime_probe.get("cuda_device_name")
    gpu_vram = runtime_probe.get("cuda_vram_gb")
    gpu_cc = runtime_probe.get("cuda_compute_capability")
    cuda_ver = runtime_probe.get("cuda_version")
    cpu_brand = _detect_cpu_brand()
    cpu_physical = _detect_cpu_physical_cores()
    lib_versions = _detect_library_versions()
    thread_env = {
        k: os.environ.get(k)
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        if os.environ.get(k) is not None
    }

    details: dict[str, Any] = {
        "profile_name": profile.name,
        "device": profile.device,
        "num_workers": profile.num_workers,
        "vram_limit_gb": profile.vram_limit_gb,
        "amp_enabled": profile.amp_enabled,
        "max_deep_batch_size": profile.max_deep_batch_size,
        "pin_memory": profile.pin_memory,
        "clear_cuda_cache_per_fold": profile.clear_cuda_cache_per_fold,
        "classical_models_force_cpu": profile.classical_models_force_cpu,
        "max_hardware_usage_pct": profile.max_hardware_usage_pct,
        "max_batched_models": profile.max_batched_models,
        "use_cuda_graphs": profile.use_cuda_graphs,
        "allow_tf32": profile.allow_tf32,
        "os_name": os_name,
        "os_release": os_release,
        "os_platform": platform.platform(),
        "python_version": py_ver,
        "cpu_brand": cpu_brand,
        "cpu_physical_cores": cpu_physical,
        "cpu_count": cpu_count,
        "host_ram_gb": host_ram,
        "cuda_available": bool(runtime_probe.get("cuda_available")),
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram,
        "gpu_compute_capability": gpu_cc,
        "cuda_version": cuda_ver,
        "library_versions": lib_versions,
        "thread_env": thread_env,
    }

    # Generate academic experimental setup declaration string
    ram_str = f" with {host_ram} GB host RAM" if host_ram else ""
    if "cuda" in profile.device and runtime_probe.get("cuda_available"):
        gpu_str = gpu_name or "NVIDIA CUDA GPU"
        vram_str = f" ({gpu_vram} GB VRAM" if gpu_vram else " ("
        cc_str = f", Compute Capability {gpu_cc}" if gpu_cc else ""
        cuda_str = f", CUDA {cuda_ver}" if cuda_ver else ""
        amp_str = "FP16 Automatic Mixed Precision (AMP)" if profile.amp_enabled else "FP32 precision"
        declaration = (
            f"All deep anomaly detection benchmarks were executed on a {os_name} system ({cpu_count} logical CPU cores{ram_str}) "
            f"equipped with an {gpu_str}{vram_str}{cc_str}{cuda_str}). Deep detectors operated on {profile.device} "
            f"with {amp_str} and a capped batch size of {profile.max_deep_batch_size}. Spectral and classical "
            f"baseline detectors were executed strictly on host CPU cores using scikit-learn and SciPy LAPACK routines "
            f"under deterministic evaluation protocols."
        )
    elif "mps" in profile.device and runtime_probe.get("mps_available"):
        declaration = (
            f"All experiments were conducted on macOS ({cpu_count} CPU cores{ram_str}) utilizing Apple Silicon MPS "
            f"hardware acceleration. Deep anomaly detectors operated on the MPS device via PyTorch with a capped "
            f"batch size of {profile.max_deep_batch_size}. Spectral and classical baseline detectors were executed "
            f"strictly on host CPU cores using scikit-learn and SciPy LAPACK routines."
        )
    else:
        declaration = (
            f"All experiments were conducted on a {os_name} host ({cpu_count} CPU cores{ram_str}, Python {py_ver}) "
            f"in CPU-only execution mode. All detectors were evaluated using standardized scikit-learn, SciPy, "
            f"and PyTorch CPU runtimes."
        )

    return details, declaration

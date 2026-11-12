"""Fast, non-destructive environment diagnostic for SFF-OD.

Inspects Python version, uv availability, installed/missing dependencies,
OS/CPU resources, Apple MPS / NVIDIA CUDA GPU availability (plus VRAM),
and reports the recommended hardware profile from ``configs/default.yaml``.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import sys
from typing import Any

CORE_PACKAGES: tuple[str, ...] = (
    "numpy",
    "scipy",
    "pandas",
    "scikit-learn",
    "torch",
    "pyod",
    "copulas",
    "PyYAML",
    "pydantic",
    "rich",
    "psutil",
    "matplotlib",
    "seaborn",
    "optuna",
)

DEV_PACKAGES: tuple[str, ...] = (
    "pytest",
    "pytest-cov",
    "ruff",
)


def _package_versions(names: tuple[str, ...]) -> tuple[dict[str, str], list[str]]:
    installed: dict[str, str] = {}
    missing: list[str] = []
    for pkg in names:
        try:
            installed[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            missing.append(pkg)
    return installed, missing


def _probe_torch_hardware() -> dict[str, Any]:
    info: dict[str, Any] = {
        "torch_installed": False,
        "torch_version": None,
        "cuda_available": False,
        "cuda_device_count": 0,
        "cuda_devices": [],
        "mps_available": False,
        "tensor_smoke_ok": False,
        "tensor_smoke_device": "none",
        "tensor_smoke_error": None,
    }
    try:
        import torch  # type: ignore import-not-found
    except Exception as exc:
        info["tensor_smoke_error"] = f"torch import failed: {exc}"
        return info

    info["torch_installed"] = True
    info["torch_version"] = getattr(torch, "__version__", "unknown")

    cuda_ok = bool(torch.cuda.is_available())
    info["cuda_available"] = cuda_ok
    if cuda_ok:
        count = int(torch.cuda.device_count())
        info["cuda_device_count"] = count
        devices = []
        for idx in range(count):
            props = torch.cuda.get_device_properties(idx)
            vram_gb = round(float(props.total_memory) / (1024**3), 2)
            devices.append({"index": idx, "name": str(props.name), "vram_gb": vram_gb})
        info["cuda_devices"] = devices

    mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
    mps_ok = bool(mps_backend is not None and mps_backend.is_available())
    info["mps_available"] = mps_ok

    target_device = "cuda:0" if cuda_ok else ("mps" if mps_ok else "cpu")
    try:
        tensor = torch.ones((4, 4), dtype=torch.float32, device=target_device)
        _ = float(tensor.sum().item())
        info["tensor_smoke_ok"] = True
        info["tensor_smoke_device"] = target_device
    except Exception as exc:
        info["tensor_smoke_error"] = f"{target_device} tensor smoke test failed: {exc}"

    return info


def recommend_hardware_profile(system_name: str, torch_info: dict[str, Any]) -> str:
    if torch_info.get("cuda_available"):
        return "nvidia_cuda"
    if system_name == "Darwin" and torch_info.get("mps_available"):
        return "apple_silicon_mps"
    return "cpu_only"


def collect_diagnostics() -> dict[str, Any]:
    system_name = platform.system()
    core_installed, core_missing = _package_versions(CORE_PACKAGES)
    dev_installed, dev_missing = _package_versions(DEV_PACKAGES)
    torch_info = _probe_torch_hardware()
    recommended_profile = recommend_hardware_profile(system_name, torch_info)

    return {
        "os": system_name,
        "os_release": platform.release(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "cpu_logical_cores": os.cpu_count() or 1,
        "uv_path": shutil.which("uv"),
        "core_installed": core_installed,
        "core_missing": core_missing,
        "dev_installed": dev_installed,
        "dev_missing": dev_missing,
        "torch": torch_info,
        "recommended_hardware_profile": recommended_profile,
    }


def _print_human_report(report: dict[str, Any]) -> None:
    print("=== SFF-OD Environment Diagnostic ===")
    print(
        f"OS / Arch        : {report['os']} ({report['machine']}, "
        f"cores={report['cpu_logical_cores']})"
    )
    print(f"Python           : {report['python_version']} ({report['python_executable']})")
    print(f"uv               : {report['uv_path'] or 'not found on PATH'}")
    print(
        f"Core packages    : {len(report['core_installed'])}/{len(CORE_PACKAGES)} installed"
        + (f" (missing: {', '.join(report['core_missing'])})" if report["core_missing"] else "")
    )
    print(
        f"Dev packages     : {len(report['dev_installed'])}/{len(DEV_PACKAGES)} installed"
        + (f" (missing: {', '.join(report['dev_missing'])})" if report["dev_missing"] else "")
    )

    t = report["torch"]
    if not t["torch_installed"]:
        print(f"PyTorch          : NOT INSTALLED ({t['tensor_smoke_error']})")
    else:
        print(f"PyTorch          : {t['torch_version']}")
        print(f"CUDA available   : {t['cuda_available']}")
        for dev in t["cuda_devices"]:
            print(f"  - cuda:{dev['index']}   : {dev['name']} ({dev['vram_gb']} GB VRAM)")
        print(f"MPS available    : {t['mps_available']}")
        smoke_status = "PASS" if t["tensor_smoke_ok"] else f"FAIL ({t['tensor_smoke_error']})"
        print(f"Tensor smoke     : {smoke_status} on {t['tensor_smoke_device']}")

    print(f"Resolved profile : {report['recommended_hardware_profile']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify SFF-OD cross-platform runtime environment.")
    parser.add_argument("--json", action="store_true", help="Print diagnostics as JSON.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any core package is missing or tensor check fails.",
    )
    args = parser.parse_args(argv)

    report = collect_diagnostics()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_human_report(report)

    if args.strict:
        has_missing_core = bool(report["core_missing"])
        smoke_failed = not bool(report["torch"]["tensor_smoke_ok"])
        if has_missing_core or smoke_failed:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

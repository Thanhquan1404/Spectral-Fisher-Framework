"""
Hardware Detection & Resource Telemetry Engine.

Resolves execution device (cuda, mps, cpu) and monitors CPU, RAM, and GPU/VRAM.
"""

from __future__ import annotations
import os
import platform
import psutil
import torch


class HardwareManager:
    """Manages computing hardware resolution and resource telemetry."""

    @staticmethod
    def resolve_device(preferred_device: str = "auto") -> torch.device:
        """
        Auto-detects the optimal available computing device.
        Priority: CUDA (NVIDIA VRAM) -> MPS (Apple Silicon) -> CPU.
        """
        if preferred_device != "auto":
            return torch.device(preferred_device)

        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            cpu_count = os.cpu_count() or 4
            torch.set_num_threads(max(1, cpu_count - 1))
            return torch.device("cpu")

    @staticmethod
    def get_system_telemetry() -> dict:
        """
        Polls instantaneous CPU, RAM, and GPU/VRAM utilization.
        """
        stats = {
            "os": platform.system(),
            "cpu_percent": float(psutil.cpu_percent(interval=None)),
            "ram_percent": float(psutil.virtual_memory().percent),
            "ram_used_gb": round(psutil.virtual_memory().used / (1024**3), 2),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
            "gpu_available": False,
            "gpu_name": "None",
            "vram_used_gb": 0.0,
            "vram_total_gb": 0.0,
            "vram_percent": 0.0,
        }

        if torch.cuda.is_available():
            stats["gpu_available"] = True
            stats["gpu_name"] = torch.cuda.get_device_name(0)
            allocated = torch.cuda.memory_allocated(0)
            total = torch.cuda.get_device_properties(0).total_memory
            stats["vram_used_gb"] = round(allocated / (1024**3), 2)
            stats["vram_total_gb"] = round(total / (1024**3), 2)
            stats["vram_percent"] = round((allocated / total) * 100.0, 1) if total > 0 else 0.0

        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            stats["gpu_available"] = True
            stats["gpu_name"] = "Apple Silicon (MPS Unified Memory)"
            stats["vram_used_gb"] = stats["ram_used_gb"]
            stats["vram_total_gb"] = stats["ram_total_gb"]
            stats["vram_percent"] = stats["ram_percent"]

        return stats

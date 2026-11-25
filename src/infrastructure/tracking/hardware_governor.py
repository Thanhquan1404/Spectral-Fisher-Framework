"""Two-tier hardware governor enforcing <=90% ceiling across RAM, VRAM, CPU threads, and GPU thermals."""

from __future__ import annotations

import os
import platform
import time
from typing import Any

import psutil

from src.domain.entities.experiment_config import HardwareProfile
from src.domain.entities.hardware_exceptions import (
    GpuPressureExceededException,
    MemoryPressureExceededException,
    ThermalThresholdExceededException,
)
from src.domain.entities.observability import HardwareTelemetry
from src.infrastructure.tracking.hardware_telemetry_tracker import HardwareTelemetryTracker


class HardwareGovernor:
    """Proactively regulates execution concurrency, batching, and CUDA graph allocation."""

    def __init__(
        self,
        profile: HardwareProfile,
        telemetry_tracker: HardwareTelemetryTracker | None = None,
    ) -> None:
        self.profile = profile
        self.max_hw_pct = profile.max_hardware_usage_pct
        self.soft_thermal_limit_c = profile.gpu_thermal_soft_limit_c
        self.hard_thermal_limit_c = profile.gpu_thermal_hard_limit_c
        self.tracker = telemetry_tracker or HardwareTelemetryTracker(
            ram_limit_pct=self.max_hw_pct,
            thermal_limit_c=self.hard_thermal_limit_c,
            gpu_thermal_limit_c=self.hard_thermal_limit_c,
            vram_limit_pct=self.max_hw_pct,
        )
        self._last_governor_action = "STEADY"

    def apply_process_caps(self) -> dict[str, Any]:
        """Apply OS process and library caps: CPU thread ceiling <= 90%."""
        total_cpus = os.cpu_count() or 1
        thread_cap = max(1, int(total_cpus * (self.profile.cpu_thread_cap_pct / 100.0)))

        try:
            import torch
            torch.set_num_threads(thread_cap)
            if hasattr(torch, "set_num_interop_threads"):
                torch.set_num_interop_threads(max(1, thread_cap // 2))
        except Exception:
            pass

        for var in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            os.environ[var] = str(thread_cap)

        return {
            "total_cpus": total_cpus,
            "thread_cap": thread_cap,
            "max_hw_pct": self.max_hw_pct,
        }

    def compute_dynamic_m(self, n_samples: int, n_features: int, base_m: int = 25) -> int:
        """Dynamically compute safe M <= max_batched_models based on available VRAM headroom."""
        target_m = min(base_m, self.profile.max_batched_models)
        if "cuda" not in self.profile.device:
            return 1

        try:
            import torch
            if not torch.cuda.is_available():
                return 1
            free_bytes, total_bytes = torch.cuda.mem_get_info(0)
            free_mb = free_bytes / (1024.0 * 1024.0)
            total_mb = total_bytes / (1024.0 * 1024.0)
            used_mb = total_mb - free_mb
            cap_mb = (self.max_hw_pct / 100.0) * total_mb
            headroom_mb = cap_mb - used_mb

            if headroom_mb < 300.0:
                self._last_governor_action = "THROTTLE_VRAM"
                return max(1, target_m // 4)
            elif headroom_mb < 700.0:
                self._last_governor_action = "THROTTLE_VRAM"
                return max(1, target_m // 2)
            else:
                self._last_governor_action = "STEADY"
                return target_m
        except Exception:
            return target_m

    def gate_before_step(self, step_name: str = "") -> str:
        """Evaluate pre-step hardware safety. Trips if >= 90%, soft throttles if near limit."""
        self.tracker.check_safety_tripwires(
            ram_limit_pct=self.max_hw_pct,
            thermal_limit_c=self.hard_thermal_limit_c,
            gpu_thermal_limit_c=self.hard_thermal_limit_c,
            vram_limit_pct=self.max_hw_pct,
        )

        gpu_telemetry = self.tracker.query_gpu_telemetry()
        gpu_temp = gpu_telemetry.get("gpu_temperature_c")
        if gpu_temp is not None and gpu_temp >= self.soft_thermal_limit_c:
            self._last_governor_action = "THROTTLE_COOLING"
            time.sleep(2.0)
            return "THROTTLE_COOLING"

        vm = psutil.virtual_memory()
        if vm.percent >= (self.max_hw_pct - 2.0):
            self._last_governor_action = "THROTTLE_RAM"
            time.sleep(1.0)
            return "THROTTLE_RAM"

        self._last_governor_action = "STEADY"
        return "STEADY"

    @property
    def last_action(self) -> str:
        return self._last_governor_action

"""Two-tier hardware governor enforcing <=90% ceiling across RAM, VRAM, CPU threads, and GPU thermals."""

from __future__ import annotations

import gc
import os
import time
from typing import Any, Callable

import psutil

from src.domain.entities.experiment_config import HardwareProfile
from src.domain.entities.hardware_exceptions import GpuPressureExceededException
from src.infrastructure.tracking.hardware_telemetry_tracker import HardwareTelemetryTracker


def estimate_batched_unit_vram_mb(
    *,
    n_samples: int,
    n_features: int,
    model_name: str | None = None,
    batch_size: int = 64,
) -> float:
    """Estimate per-unit GPU VRAM footprint (MB) for Host-RAM mini-batch streaming.

    Assumes training data lives in Host RAM; GPU holds model weights, optimizer states,
    gradients, and one active mini-batch of activations.
    """
    d = max(1, int(n_features))
    bs = max(1, min(int(batch_size), max(1, int(n_samples))))
    name = (model_name or "").strip()

    if name == "NeuTraL_AD":
        param_count = 4 * d * d + 128 * d + 17_920
        act_bytes = bs * (d * 6 + 128 * 8) * 16
    elif name == "DRLAD":
        param_count = 256 * d + 17_024
        act_bytes = bs * max(d, 128) * 16
    elif name == "AutoEncoder":
        param_count = 128 * d + 4_096
        act_bytes = bs * max(d, 64) * 16
    elif name == "DeepSVDD":
        param_count = 64 * d + 2_048
        act_bytes = bs * max(d, 64) * 16
    else:
        param_count = 256 * d + 16_384
        act_bytes = bs * max(d, 128) * 16

    # 16 bytes/param covers fp32 weights + gradients + Adam first/second moments.
    param_bytes = param_count * 16
    est_mb = (param_bytes + act_bytes) / (1024.0 * 1024.0)
    # Include a minimum per-unit CUDA allocator overhead floor.
    return max(8.0, est_mb)


class HardwareGovernor:
    """Proactively regulates execution concurrency, batching, and CUDA memory recovery."""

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

    def compute_dynamic_m(
        self,
        n_samples: int,
        n_features: int,
        base_m: int = 25,
        *,
        model_name: str | None = None,
        batch_size: int = 64,
    ) -> int:
        """Compute safe M <= max_batched_models from byte-level VRAM budget and headroom."""
        target_m = max(1, min(base_m, self.profile.max_batched_models))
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
            headroom_mb = min(free_mb, cap_mb - used_mb)

            reserve_mb = 600.0 if total_mb <= 6656.0 else 1024.0
            usable_mb = headroom_mb - reserve_mb
            if usable_mb <= 0.0:
                self._last_governor_action = "THROTTLE_VRAM"
                return 1

            est_unit_mb = estimate_batched_unit_vram_mb(
                n_samples=n_samples,
                n_features=n_features,
                model_name=model_name,
                batch_size=batch_size,
            )
            budget_m = max(1, int(usable_mb // est_unit_mb))
            chosen_m = max(1, min(target_m, budget_m))
            self._last_governor_action = "THROTTLE_VRAM" if chosen_m < target_m else "STEADY"
            return chosen_m
        except Exception:
            return target_m

    def reclaim_vram(self, reclaim_callback: Callable[[], Any] | None = None) -> None:
        """Evict optional runtime caches, run GC, and release cached CUDA blocks."""
        if reclaim_callback is not None:
            try:
                reclaim_callback()
            except Exception:
                pass
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
        except Exception:
            pass

    def gate_before_step(
        self,
        step_name: str = "",
        *,
        reclaim_callback: Callable[[], Any] | None = None,
    ) -> str:
        """Evaluate pre-step hardware safety with two-stage VRAM recovery before aborting."""
        gpu_telemetry = self.tracker.query_gpu_telemetry()
        vram_pct = gpu_telemetry.get("vram_system_pct")
        if vram_pct is not None and vram_pct >= (self.max_hw_pct - 3.0):
            self._last_governor_action = "RECLAIM_VRAM"
            self.reclaim_vram(reclaim_callback)

        try:
            self.tracker.check_safety_tripwires(
                ram_limit_pct=self.max_hw_pct,
                thermal_limit_c=self.hard_thermal_limit_c,
                gpu_thermal_limit_c=self.hard_thermal_limit_c,
                vram_limit_pct=self.max_hw_pct,
            )
        except GpuPressureExceededException as exc:
            if "VRAM" not in str(exc):
                raise
            self._last_governor_action = "RECLAIM_VRAM"
            self.reclaim_vram(reclaim_callback)
            time.sleep(1.0)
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
            gc.collect()
            self._last_governor_action = "THROTTLE_RAM"
            time.sleep(1.0)
            return "THROTTLE_RAM"

        self._last_governor_action = "STEADY"
        return "STEADY"

    @property
    def last_action(self) -> str:
        return self._last_governor_action

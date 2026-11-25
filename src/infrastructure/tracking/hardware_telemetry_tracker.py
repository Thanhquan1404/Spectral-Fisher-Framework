"""Hardware telemetry tracker implementing Domain HardwareTelemetryPort."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import time
from typing import Any

import psutil

from src.domain.entities.hardware_exceptions import (
    GpuPressureExceededException,
    MemoryPressureExceededException,
    ThermalThresholdExceededException,
)
from src.domain.entities.observability import HardwareTelemetry


class HardwareTelemetryTracker:
    """Measures system memory, CPU thermal level, and trips hardware safety exceptions."""

    def __init__(
        self,
        *,
        ram_limit_pct: float = 90.0,
        thermal_limit_c: float = 90.0,
        gpu_thermal_limit_c: float = 90.0,
        vram_limit_pct: float = 90.0,
        smctemp_bin: str | None = None,
    ) -> None:
        self.ram_limit_pct = ram_limit_pct
        self.thermal_limit_c = thermal_limit_c
        self.gpu_thermal_limit_c = gpu_thermal_limit_c
        self.vram_limit_pct = vram_limit_pct
        self._os_type = platform.system()
        self._smctemp_bin = smctemp_bin or self._resolve_smctemp_binary()
        self._last_gpu_query_time: float = 0.0
        self._cached_gpu_info: dict[str, Any] = {}

    def _resolve_smctemp_binary(self) -> str | None:
        """Locate smctemp binary on macOS systems."""
        found = shutil.which("smctemp")
        if found:
            return found
        for candidate in ("/opt/homebrew/bin/smctemp", "/usr/local/bin/smctemp"):
            if os.path.exists(candidate) and os.access(candidate, os.X_OK):
                return candidate
        return None

    def _read_smctemp(self, max_retries: int = 3) -> float | None:
        """Reads CPU temperature using 'smctemp' tool with bug workaround from thermal.py."""
        binary = self._smctemp_bin
        if not binary:
            return None
        for attempt in range(max_retries):
            try:
                output = subprocess.check_output(
                    [binary, "-c"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=1.0,
                )
                temp = float(output.strip())
                # Workaround for known smctemp bug returning 40.0°C incorrectly (from thermal.py)
                if temp == 40.0 and attempt < max_retries - 1:
                    time.sleep(0.05)
                    continue
                return temp
            except (subprocess.CalledProcessError, ValueError, FileNotFoundError, subprocess.TimeoutExpired):
                return None
        return None

    def query_cpu_temperature(self) -> tuple[float | None, bool, str]:
        """Query CPU temperature (°C), throttling status, and thermal alert level."""
        # 1. macOS native SMC sensor via smctemp (as defined in thermal.py)
        if self._os_type == "Darwin":
            temp = self._read_smctemp()
            if temp is not None:
                is_throttled = temp >= self.thermal_limit_c
                try:
                    res = subprocess.run(
                        ["pmset", "-g", "therm"],
                        capture_output=True,
                        text=True,
                        timeout=0.5,
                    )
                    out_lower = res.stdout.lower()
                    if "thermal warning level" in out_lower and "no thermal warning" not in out_lower:
                        is_throttled = True
                except Exception:
                    pass

                status = (
                    "CRITICAL"
                    if (temp >= self.thermal_limit_c or is_throttled)
                    else ("WARM" if temp >= 75.0 else "NORMAL")
                )
                return temp, is_throttled, status

        # 2. Standard psutil sensors (Linux / supported Windows)
        if hasattr(psutil, "sensors_temperatures"):
            try:
                sensors = psutil.sensors_temperatures()
                if sensors:
                    for name in ("coretemp", "cpu_thermal", "k10temp", "zenpower", "cpu-thermal"):
                        if name in sensors and sensors[name]:
                            entries = sensors[name]
                            current_temps = [e.current for e in entries if getattr(e, "current", None) is not None]
                            if current_temps:
                                max_temp = float(max(current_temps))
                                status = (
                                    "CRITICAL"
                                    if max_temp >= self.thermal_limit_c
                                    else ("WARM" if max_temp >= 75.0 else "NORMAL")
                                )
                                return max_temp, max_temp >= self.thermal_limit_c, status
            except Exception:
                pass

        # 3. macOS thermal fallback via pmset -g therm if smctemp is unavailable
        if self._os_type == "Darwin":
            try:
                res = subprocess.run(
                    ["pmset", "-g", "therm"],
                    capture_output=True,
                    text=True,
                    timeout=0.5,
                )
                output = res.stdout.lower()
                is_throttled = "thermal warning level" in output and "no thermal warning" not in output
                status = "CRITICAL" if is_throttled else "NORMAL"
                estimated_temp = 85.0 if is_throttled else 55.0
                return estimated_temp, is_throttled, status
            except Exception:
                pass

        return None, False, "NORMAL"

    def query_gpu_telemetry(self) -> dict[str, Any]:
        """Query GPU VRAM capacity, allocation, headroom, temperature, and utilization."""
        info: dict[str, Any] = {
            "gpu_temperature_c": None,
            "gpu_utilization_pct": None,
            "vram_total_mb": None,
            "vram_used_mb": None,
            "vram_system_pct": None,
            "vram_hard_cap_mb": None,
            "vram_headroom_mb": None,
            "gpu_thermal_status": "NORMAL",
        }
        try:
            import torch
            if torch.cuda.is_available():
                free_bytes, total_bytes = torch.cuda.mem_get_info(0)
                total_mb = total_bytes / (1024.0 * 1024.0)
                free_mb = free_bytes / (1024.0 * 1024.0)
                used_mb = total_mb - free_mb
                sys_pct = (used_mb / total_mb * 100.0) if total_mb > 0 else 0.0
                hard_cap_mb = (self.vram_limit_pct / 100.0) * total_mb
                headroom_mb = max(0.0, hard_cap_mb - used_mb)

                info["vram_total_mb"] = round(total_mb, 1)
                info["vram_used_mb"] = round(used_mb, 1)
                info["vram_system_pct"] = round(sys_pct, 1)
                info["vram_hard_cap_mb"] = round(hard_cap_mb, 1)
                info["vram_headroom_mb"] = round(headroom_mb, 1)
        except Exception:
            pass

        now = time.monotonic()
        if (now - self._last_gpu_query_time < 1.5) and self._cached_gpu_info:
            info.update(self._cached_gpu_info)
            return info

        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=1.0,
            )
            if res.returncode == 0 and res.stdout.strip():
                parts = [p.strip() for p in res.stdout.strip().split(",")]
                if len(parts) >= 2:
                    temp_c = float(parts[0])
                    util_pct = float(parts[1])
                    th_status = (
                        "CRITICAL"
                        if temp_c >= self.gpu_thermal_limit_c
                        else ("WARM" if temp_c >= 83.0 else "NORMAL")
                    )
                    self._cached_gpu_info = {
                        "gpu_temperature_c": temp_c,
                        "gpu_utilization_pct": util_pct,
                        "gpu_thermal_status": th_status,
                    }
                    self._last_gpu_query_time = now
                    info.update(self._cached_gpu_info)
        except Exception:
            pass

        return info

    def capture_telemetry(
        self,
        *,
        allocated_processors: int,
        policy_label: str,
        data_loading_rss_mb: float = 0.0,
        model_runtime_rss_mb: float = 0.0,
        active_batched_models: int = 1,
        cuda_graphs_active: bool = False,
        governor_action: str = "STEADY",
    ) -> HardwareTelemetry:
        """Capture and return current hardware telemetry snapshot."""
        vm = psutil.virtual_memory()
        total_ram_gb = vm.total / (1024.0 ** 3)
        used_ram_gb = vm.used / (1024.0 ** 3)
        ram_percent = float(vm.percent)
        is_mem_critical = ram_percent >= self.ram_limit_pct

        temp_c, is_throttled, thermal_status = self.query_cpu_temperature()
        cpu_pct = float(psutil.cpu_percent(interval=None))

        gpu_info = self.query_gpu_telemetry()

        return HardwareTelemetry(
            cpu_temperature_c=temp_c,
            thermal_status=thermal_status,
            is_throttled=is_throttled,
            allocated_processors=max(1, allocated_processors),
            max_allowed_processors=2 if policy_label == "CRITICAL_MAX_2" else (10 if policy_label == "GPU_GOVERNED_90" else 3),
            policy_label=policy_label,
            cpu_percent=cpu_pct,
            total_ram_gb=round(total_ram_gb, 2),
            used_ram_gb=round(used_ram_gb, 2),
            system_ram_percent=min(100.0, max(0.0, ram_percent)),
            is_memory_critical=is_mem_critical,
            data_loading_rss_mb=round(data_loading_rss_mb, 2),
            model_runtime_rss_mb=round(model_runtime_rss_mb, 2),
            gpu_temperature_c=gpu_info.get("gpu_temperature_c"),
            gpu_utilization_pct=gpu_info.get("gpu_utilization_pct"),
            vram_total_mb=gpu_info.get("vram_total_mb"),
            vram_used_mb=gpu_info.get("vram_used_mb"),
            vram_system_pct=gpu_info.get("vram_system_pct"),
            vram_hard_cap_mb=gpu_info.get("vram_hard_cap_mb"),
            vram_headroom_mb=gpu_info.get("vram_headroom_mb"),
            gpu_thermal_status=gpu_info.get("gpu_thermal_status", "NORMAL"),
            active_batched_models=active_batched_models,
            cuda_graphs_active=cuda_graphs_active,
            governor_action=governor_action,
        )

    def check_safety_tripwires(
        self,
        *,
        ram_limit_pct: float | None = None,
        thermal_limit_c: float | None = None,
        gpu_thermal_limit_c: float | None = None,
        vram_limit_pct: float | None = None,
    ) -> None:
        """Check hardware tripwires and raise exception if tripped."""
        ram_limit = ram_limit_pct if ram_limit_pct is not None else self.ram_limit_pct
        thermal_limit = thermal_limit_c if thermal_limit_c is not None else self.thermal_limit_c
        gpu_t_limit = gpu_thermal_limit_c if gpu_thermal_limit_c is not None else self.gpu_thermal_limit_c
        vram_limit = vram_limit_pct if vram_limit_pct is not None else self.vram_limit_pct

        vm = psutil.virtual_memory()
        if vm.percent >= ram_limit:
            raise MemoryPressureExceededException(
                f"CRITICAL SAFETY TRIPWIRE: System RAM at {vm.percent:.1f}% capacity "
                f"(limit: {ram_limit:.1f}%). Aborting step to prevent OS swap lockup."
            )

        temp_c, is_throttled, status = self.query_cpu_temperature()
        if is_throttled or (temp_c is not None and temp_c >= thermal_limit):
            time.sleep(5.0)
            temp_retry, throttled_retry, _ = self.query_cpu_temperature()
            if throttled_retry or (temp_retry is not None and temp_retry >= thermal_limit):
                effective_temp = temp_retry if temp_retry is not None else temp_c
                raise ThermalThresholdExceededException(
                    f"CRITICAL SAFETY TRIPWIRE: CPU temperature sustained at {effective_temp}°C / throttled={throttled_retry} "
                    f"(limit: {thermal_limit}°C). Aborting step to protect fanless chassis."
                )

        gpu_info = self.query_gpu_telemetry()
        vram_pct = gpu_info.get("vram_system_pct")
        if vram_pct is not None and vram_pct >= vram_limit:
            raise GpuPressureExceededException(
                f"CRITICAL SAFETY TRIPWIRE: GPU VRAM at {vram_pct:.1f}% capacity "
                f"(limit: {vram_limit:.1f}%). Aborting step to prevent CUDA OOM / OS lockup."
            )

        gpu_temp = gpu_info.get("gpu_temperature_c")
        if gpu_temp is not None and gpu_temp >= gpu_t_limit:
            time.sleep(2.0)
            gpu_retry = self.query_gpu_telemetry()
            retried_temp = gpu_retry.get("gpu_temperature_c")
            if retried_temp is not None and retried_temp >= gpu_t_limit:
                raise GpuPressureExceededException(
                    f"CRITICAL SAFETY TRIPWIRE: GPU temperature sustained at {retried_temp}°C "
                    f"(limit: {gpu_t_limit}°C). Aborting step to prevent GPU thermal damage."
                )

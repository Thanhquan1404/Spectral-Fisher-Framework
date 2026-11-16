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
        smctemp_bin: str | None = None,
    ) -> None:
        self.ram_limit_pct = ram_limit_pct
        self.thermal_limit_c = thermal_limit_c
        self._os_type = platform.system()
        self._smctemp_bin = smctemp_bin or self._resolve_smctemp_binary()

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

    def capture_telemetry(
        self,
        *,
        allocated_processors: int,
        policy_label: str,
        data_loading_rss_mb: float = 0.0,
        model_runtime_rss_mb: float = 0.0,
    ) -> HardwareTelemetry:
        """Capture and return current hardware telemetry snapshot."""
        vm = psutil.virtual_memory()
        total_ram_gb = vm.total / (1024.0 ** 3)
        used_ram_gb = vm.used / (1024.0 ** 3)
        ram_percent = float(vm.percent)
        is_mem_critical = ram_percent >= self.ram_limit_pct

        temp_c, is_throttled, thermal_status = self.query_cpu_temperature()
        cpu_pct = float(psutil.cpu_percent(interval=None))

        return HardwareTelemetry(
            cpu_temperature_c=temp_c,
            thermal_status=thermal_status,
            is_throttled=is_throttled,
            allocated_processors=max(1, allocated_processors),
            max_allowed_processors=2 if policy_label == "CRITICAL_MAX_2" else 3,
            policy_label=policy_label,
            cpu_percent=cpu_pct,
            total_ram_gb=round(total_ram_gb, 2),
            used_ram_gb=round(used_ram_gb, 2),
            system_ram_percent=min(100.0, max(0.0, ram_percent)),
            is_memory_critical=is_mem_critical,
            data_loading_rss_mb=round(data_loading_rss_mb, 2),
            model_runtime_rss_mb=round(model_runtime_rss_mb, 2),
        )

    def check_safety_tripwires(
        self,
        *,
        ram_limit_pct: float | None = None,
        thermal_limit_c: float | None = None,
    ) -> None:
        """Check hardware tripwires and raise exception if tripped."""
        ram_limit = ram_limit_pct if ram_limit_pct is not None else self.ram_limit_pct
        thermal_limit = thermal_limit_c if thermal_limit_c is not None else self.thermal_limit_c

        vm = psutil.virtual_memory()
        if vm.percent >= ram_limit:
            raise MemoryPressureExceededException(
                f"CRITICAL SAFETY TRIPWIRE: System RAM at {vm.percent:.1f}% capacity "
                f"(limit: {ram_limit:.1f}%). Aborting step to prevent OS swap lockup."
            )

        temp_c, is_throttled, status = self.query_cpu_temperature()
        if is_throttled or (temp_c is not None and temp_c >= thermal_limit):
            # Grace pause to filter out transient single-reading spikes (<1s)
            time.sleep(5.0)
            temp_retry, throttled_retry, _ = self.query_cpu_temperature()
            if throttled_retry or (temp_retry is not None and temp_retry >= thermal_limit):
                effective_temp = temp_retry if temp_retry is not None else temp_c
                raise ThermalThresholdExceededException(
                    f"CRITICAL SAFETY TRIPWIRE: CPU temperature sustained at {effective_temp}°C / throttled={throttled_retry} "
                    f"(limit: {thermal_limit}°C). Aborting step to protect fanless chassis."
                )

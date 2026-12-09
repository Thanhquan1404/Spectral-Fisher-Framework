"""Domain exception types for hardware safety tripwires.

Zero external framework dependencies (standard library Exception only).
"""

from __future__ import annotations


class HardwareSafetyException(Exception):
    """Base exception for hardware protection tripwires."""


class MemoryPressureExceededException(HardwareSafetyException):
    """Raised when system RAM capacity reaches or exceeds the safety threshold (>= 90%)."""


class ThermalThresholdExceededException(HardwareSafetyException):
    """Raised when CPU temperature reaches or exceeds the safety threshold (>= 90°C)."""


class GpuPressureExceededException(HardwareSafetyException):
    """Raised when GPU VRAM or GPU temperature exceeds the safety threshold (>= 90%)."""

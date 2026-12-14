"""Wall-clock timing, high-frequency RSS polling, and CUDA VRAM tracker implementing ResourceTrackerPort."""

from __future__ import annotations

import gc
import sys
import threading
import time
from collections.abc import Callable
from typing import TypeVar

import psutil

_T = TypeVar("_T")
_BYTES_PER_MB = 1024.0 * 1024.0


def _sync_cuda_device() -> None:
    if "torch" not in sys.modules:
        return
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def _reset_cuda_peak_memory() -> bool:
    if "torch" not in sys.modules:
        return False
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            return True
    except Exception:
        pass
    return False


def _read_cuda_peak_memory_mb() -> float | None:
    if "torch" not in sys.modules:
        return None
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated()) / _BYTES_PER_MB
    except Exception:
        pass
    return None


class PsutilResourceTracker:
    """Measures execution elapsed seconds, true transient peak RSS MB, delta RSS MB, and CUDA VRAM."""

    def __init__(self, *, run_gc: bool = False) -> None:
        self._process = psutil.Process()
        self._run_gc = run_gc

    def current_rss_mb(self) -> float:
        """Return current resident set size in megabytes."""
        return float(self._process.memory_info().rss) / _BYTES_PER_MB

    def measure_call(
        self,
        fn: Callable[[], _T],
        *,
        sync_cuda: bool = True,
    ) -> tuple[_T, float, float, float]:
        """Backward-compatible ResourceTrackerPort signature returning (result, sec, peak_mb, delta_mb)."""
        result, elapsed_sec, peak_mb, delta_mb, _, _ = self.measure_call_detailed(
            fn,
            sync_cuda=sync_cuda,
            poll_interval_ms=0.0,
            track_vram=False,
        )
        return result, elapsed_sec, peak_mb, delta_mb

    def measure_call_detailed(
        self,
        fn: Callable[[], _T],
        *,
        sync_cuda: bool = True,
        poll_interval_ms: float = 15.0,
        track_vram: bool = True,
    ) -> tuple[_T, float, float, float, float, float | None]:
        """Measure fn() with optional high-frequency background RSS polling and CUDA VRAM peak tracking.

        Returns
        -------
        (result, elapsed_sec, peak_rss_mb, rss_delta_mb, peak_rss_delta_mb, peak_vram_mb)
        """
        if self._run_gc:
            gc.collect()
        if sync_cuda:
            _sync_cuda_device()
        cuda_active = _reset_cuda_peak_memory() if track_vram else False

        rss_before_mb = self._process.memory_info().rss / _BYTES_PER_MB
        sampled_peak_mb = rss_before_mb
        stop_event = threading.Event()
        sampler_thread: threading.Thread | None = None

        if poll_interval_ms > 0.0:
            interval_sec = max(poll_interval_ms / 1000.0, 0.002)

            def _poll_rss() -> None:
                nonlocal sampled_peak_mb
                while not stop_event.wait(interval_sec):
                    try:
                        rss_now = self._process.memory_info().rss / _BYTES_PER_MB
                        if rss_now > sampled_peak_mb:
                            sampled_peak_mb = rss_now
                    except Exception:
                        break

            sampler_thread = threading.Thread(target=_poll_rss, daemon=True)
            sampler_thread.start()

        t0 = time.perf_counter()
        try:
            result = fn()
            if sync_cuda:
                _sync_cuda_device()
        finally:
            elapsed_sec = max(time.perf_counter() - t0, 0.0)
            if sampler_thread is not None:
                stop_event.set()
                sampler_thread.join(timeout=0.5)

        rss_after_mb = self._process.memory_info().rss / _BYTES_PER_MB
        peak_rss_mb = max(rss_before_mb, rss_after_mb, sampled_peak_mb)
        rss_delta_mb = rss_after_mb - rss_before_mb
        peak_rss_delta_mb = max(0.0, peak_rss_mb - rss_before_mb)
        peak_vram_mb = _read_cuda_peak_memory_mb() if cuda_active else None
        return result, elapsed_sec, peak_rss_mb, rss_delta_mb, peak_rss_delta_mb, peak_vram_mb

"""Wall-clock timing and psutil RSS memory tracker implementing ResourceTrackerPort."""

from __future__ import annotations

import gc
import time
from collections.abc import Callable
from typing import TypeVar

import psutil

_T = TypeVar("_T")
_BYTES_PER_MB = 1024.0 * 1024.0


class PsutilResourceTracker:
    """Measures execution elapsed seconds, peak RSS MB, and delta RSS MB around calls."""

    def __init__(self, *, run_gc: bool = False) -> None:
        self._process = psutil.Process()
        self._run_gc = run_gc

    def measure_call(
        self,
        fn: Callable[[], _T],
        *,
        sync_cuda: bool = True,
    ) -> tuple[_T, float, float, float]:
        if self._run_gc:
            gc.collect()
        if sync_cuda:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            except Exception:
                pass
        rss_before_mb = self._process.memory_info().rss / _BYTES_PER_MB
        t0 = time.perf_counter()
        result = fn()
        if sync_cuda:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            except Exception:
                pass
        elapsed_sec = max(time.perf_counter() - t0, 0.0)
        rss_after_mb = self._process.memory_info().rss / _BYTES_PER_MB
        peak_mb = max(rss_before_mb, rss_after_mb)
        delta_mb = rss_after_mb - rss_before_mb
        return result, elapsed_sec, peak_mb, delta_mb

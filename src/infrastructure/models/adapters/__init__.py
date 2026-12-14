"""Shared seed and score formatting helpers for ModelPort infrastructure adapters."""

from __future__ import annotations

import random
import sys

import numpy as np


def seed_runtime_generators(seed: int | None, *, seed_torch: bool = False) -> None:
    """Apply deterministic RNG seeds prior to stochastic model fitting without eagerly importing torch."""
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    if not seed_torch and "torch" not in sys.modules:
        return
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

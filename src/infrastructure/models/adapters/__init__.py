"""Shared seed and score formatting helpers for ModelPort infrastructure adapters."""

from __future__ import annotations

import random

import numpy as np


def seed_runtime_generators(seed: int | None) -> None:
    """Apply deterministic RNG seeds prior to stochastic model fitting."""
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

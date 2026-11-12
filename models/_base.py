"""Standalone base contract for external baseline implementations stored under models/.

Kept completely decoupled from src/ to preserve Clean Architecture dependency boundaries.
"""

from __future__ import annotations

from typing import Any


class StandaloneDetectorBase:
    """Minimal scikit-learn style detector interface for standalone /models implementations."""

    def fit(self, X_train: Any) -> "StandaloneDetectorBase":
        raise NotImplementedError

    def decision_function(self, X: Any) -> Any:
        raise NotImplementedError

    def predict(self, X: Any) -> Any:
        raise NotImplementedError

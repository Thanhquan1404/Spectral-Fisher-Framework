"""Stratified K-Fold splitter implementing Domain CVSplitterPort."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold

from src.domain.entities.experiment_results import DataFold


class SklearnStratifiedSplitter:
    """Generates stratified cross-validation folds without mutating source arrays."""

    def split_stratified(
        self,
        X: Any,
        y: Any,
        *,
        n_splits: int,
        shuffle: bool = True,
        seed: int = 42,
    ) -> list[DataFold]:
        X_arr = np.asarray(X)
        y_arr = np.asarray(y, dtype=np.int64).ravel()
        splitter = StratifiedKFold(
            n_splits=n_splits,
            shuffle=shuffle,
            random_state=int(seed) if shuffle else None,
        )
        folds: list[DataFold] = []
        for idx, (train_idx, test_idx) in enumerate(splitter.split(X_arr, y_arr), start=1):
            folds.append(
                DataFold(
                    fold_index=idx,
                    X_train=X_arr[train_idx],
                    y_train=y_arr[train_idx],
                    X_test=X_arr[test_idx],
                    y_test=y_arr[test_idx],
                )
            )
        return folds

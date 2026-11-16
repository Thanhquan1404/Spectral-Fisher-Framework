"""ADBench .npz repository implementing Domain DataRepositoryPort."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from src.domain.entities.experiment_results import LoadedDataset


class AdbenchDataRepository:
    """Loads ADBench .npz datasets (X, y) from configured adbench root directory."""

    def __init__(self, data_root: str | Path = "adbench") -> None:
        self._data_root = Path(data_root)

    @property
    def data_root(self) -> Path:
        return self._data_root

    def list_available_datasets(self, subdir: str) -> tuple[str, ...]:
        folder = self._data_root / subdir
        if not folder.is_dir():
            return ()
        return tuple(sorted(p.stem for p in folder.glob("*.npz")))

    def load_dataset(
        self,
        subdir: str,
        dataset_name: str,
        *,
        max_samples: int | None = None,
        seed: int = 42,
    ) -> LoadedDataset:
        dataset_path = self._data_root / subdir / f"{dataset_name}.npz"
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

        with np.load(dataset_path, allow_pickle=True) as data:
            if "X" not in data or "y" not in data:
                raise KeyError(
                    f"Dataset {dataset_path} missing 'X' or 'y' arrays (found: {list(data.keys())})."
                )
            X = np.asarray(data["X"], dtype=np.float32)
            y = np.asarray(data["y"], dtype=np.int32).ravel()

        if X.ndim != 2:
            X = X.reshape(len(y), -1)
        if len(X) != len(y):
            raise ValueError(
                f"Mismatched feature/label lengths in {dataset_path}: X={len(X)}, y={len(y)}."
            )

        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        y = (y != 0).astype(np.int32)

        if max_samples is not None and len(y) > max_samples:
            _, counts = np.unique(y, return_counts=True)
            can_stratify = len(counts) >= 2 and int(np.min(counts)) >= 2
            if can_stratify:
                _, X, _, y = train_test_split(
                    X,
                    y,
                    test_size=int(max_samples),
                    stratify=y,
                    random_state=int(seed),
                )
            else:
                rng = np.random.default_rng(seed)
                idx = rng.choice(len(y), size=int(max_samples), replace=False)
                X = X[idx]
                y = y[idx]

        return LoadedDataset(
            name=dataset_name,
            subdir=subdir,
            X=X,
            y=y,
            n_samples=int(X.shape[0]),
            n_features=int(X.shape[1]),
            outlier_count=int(np.sum(y == 1)),
        )

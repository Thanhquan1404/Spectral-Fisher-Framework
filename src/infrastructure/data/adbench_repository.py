"""ADBench .npz repository implementing Domain DataRepositoryPort."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.domain.entities.experiment_results import LoadedDataset


class AdbenchDataRepository:
    """Loads ADBench .npz (and legacy _X.csv/_y.csv) datasets from configured adbench root."""

    def __init__(self, data_root: str | Path = "adbench") -> None:
        self._data_root = Path(data_root)

    @property
    def data_root(self) -> Path:
        return self._data_root

    def list_available_datasets(self, subdir: str) -> tuple[str, ...]:
        folder = self._data_root / subdir
        if not folder.is_dir():
            return ()
        stems = {p.stem for p in folder.glob("*.npz")}
        for p in folder.glob("*_X.csv"):
            stem = p.name[:-6]
            if (folder / f"{stem}_y.csv").is_file():
                stems.add(stem)
        return tuple(sorted(stems))

    def load_dataset(
        self,
        subdir: str,
        dataset_name: str,
        *,
        max_samples: int | None = None,
        seed: int = 42,
    ) -> LoadedDataset:
        folder = self._data_root / subdir
        npz_path = folder / f"{dataset_name}.npz"
        csv_x_path = folder / f"{dataset_name}_X.csv"
        csv_y_path = folder / f"{dataset_name}_y.csv"

        if npz_path.exists():
            with np.load(npz_path, allow_pickle=True) as data:
                if "X" not in data or "y" not in data:
                    raise KeyError(
                        f"Dataset {npz_path} missing 'X' or 'y' arrays (found: {list(data.keys())})."
                    )
                X = np.asarray(data["X"], dtype=np.float32)
                y = np.asarray(data["y"], dtype=np.int32).ravel()
        elif csv_x_path.exists() and csv_y_path.exists():
            X = pd.read_csv(csv_x_path).to_numpy(dtype=np.float32)
            y = pd.read_csv(csv_y_path).to_numpy(dtype=np.int32).ravel()
        else:
            raise FileNotFoundError(
                f"Dataset file not found: {npz_path} (or legacy {csv_x_path} / {csv_y_path})"
            )

        if X.ndim != 2:
            X = X.reshape(len(y), -1)
        if len(X) != len(y):
            raise ValueError(
                f"Mismatched feature/label lengths in {folder / dataset_name}: X={len(X)}, y={len(y)}."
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

"""
Loader for ADBench Compressed NumPy Archive (.npz) Datasets.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np

from data_loaders.base_loader import BaseDatasetLoader
from domain.entities import DatasetItem


class NpzDatasetLoader(BaseDatasetLoader):
    """Loads feature and label matrices from .npz files."""

    def __init__(self, base_dir: Path | str):
        self.base_dir = Path(base_dir)

    def load(self, name: str, domain: str) -> DatasetItem | None:
        """
        Load an .npz archive, returning a clean DatasetItem.
        """
        file_path = self.base_dir / f"{name}.npz"
        if not file_path.is_file():
            # Support case where name already includes .npz
            file_path = self.base_dir / name
            if not file_path.is_file():
                return None

        try:
            with np.load(file_path, allow_pickle=True) as data:
                X = np.asarray(data["X"], dtype=np.float32)
                y = np.asarray(data["y"]).ravel()

                # Ensure 2D features
                if X.ndim == 1:
                    X = X.reshape(-1, 1)

                # Ensure binary 0/1 labels (0 = inlier, 1 = outlier)
                unique_labels = np.unique(y)
                if len(unique_labels) == 2 and not np.array_equal(unique_labels, [0, 1]):
                    # Map minimum label to 0, maximum to 1
                    y_binary = np.zeros_like(y, dtype=np.int32)
                    y_binary[y == unique_labels[1]] = 1
                    y = y_binary
                else:
                    y = y.astype(np.int32)

                # Remove NaNs / Infs if any
                if np.isnan(X).any() or np.isinf(X).any():
                    X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)

                clean_name = file_path.stem
                return DatasetItem(name=clean_name, domain=domain, X=X, y=y)

        except Exception as exc:
            print(f"[!] Failed to load {domain} dataset '{name}': {exc}")
            return None

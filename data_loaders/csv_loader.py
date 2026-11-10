"""
Loader for Paired CSV Dataset Files ({name}_X.csv and {name}_y.csv).
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

from data_loaders.base_loader import BaseDatasetLoader
from domain.entities import DatasetItem


class CsvDatasetLoader(BaseDatasetLoader):
    """Loads feature and label matrices from separate CSV files."""

    def __init__(self, base_dir: Path | str):
        self.base_dir = Path(base_dir)

    def load(self, name: str, domain: str) -> DatasetItem | None:
        """
        Load {name}_X.csv and {name}_y.csv.
        """
        x_path = self.base_dir / f"{name}_X.csv"
        y_path = self.base_dir / f"{name}_y.csv"

        if not x_path.is_file() or not y_path.is_file():
            return None

        try:
            df_x = pd.read_csv(x_path)
            df_y = pd.read_csv(y_path)

            X = df_x.to_numpy(dtype=np.float32)
            y = df_y.to_numpy().ravel().astype(np.int32)

            return DatasetItem(name=name, domain=domain, X=X, y=y)
        except Exception as exc:
            print(f"[!] Failed to load CSV dataset '{name}': {exc}")
            return None

"""
Abstract Dataset Loader Interface.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from domain.entities import DatasetItem


class BaseDatasetLoader(ABC):
    """Abstract contract for loading benchmark datasets into DatasetItem entities."""

    @abstractmethod
    def load(self, name: str, domain: str) -> DatasetItem | None:
        """
        Load a dataset by name and domain.

        Parameters
        ----------
        name : str
            Dataset identifier (e.g. '14_glass', '20news_0').
        domain : str
            Benchmark category ('Classical', 'CV_by_Res18', 'NLP_by_BERT', 'Synthetic_datasets').

        Returns
        -------
        item : DatasetItem or None if loading failed.
        """
        pass

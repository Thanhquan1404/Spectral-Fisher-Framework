"""
Data Ingestion and Preprocessing Module.
"""

from data_loaders.base_loader import BaseDatasetLoader
from data_loaders.npz_loader import NpzDatasetLoader
from data_loaders.csv_loader import CsvDatasetLoader
from data_loaders.registry import DatasetRegistry
from data_loaders.preprocessor import DataPreprocessor, get_scaler

__all__ = [
    "BaseDatasetLoader",
    "NpzDatasetLoader",
    "CsvDatasetLoader",
    "DatasetRegistry",
    "DataPreprocessor",
    "get_scaler",
    "datasets_config"
]

"""
Data Preprocessing Module for SFF-AD.

This module provides data cleaning and parsing utilities to prepare datasets for
semi-supervised anomaly detection. The training features are filtered to retain
only standard, non-anomalous instances (label 0), establishing a robust baseline
for model training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def preprocess_data(
    train_data: pd.DataFrame | np.ndarray,
    test_data: pd.DataFrame | np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Process train and test sets by separating features and labels, and filtering the
    train set to retain only the normal class (label 0) instances.

    Parameters
    ----------
    train_data : DataFrame or ndarray of shape (n_train_samples, n_features + 1)
        Raw training data, where the last column represents labels.
    test_data : DataFrame or ndarray of shape (n_test_samples, n_features + 1)
        Raw test data, where the last column represents labels.

    Returns
    -------
    X_train : ndarray of shape (n_filtered_train_samples, n_features)
        Training features containing only normal class instances (label 0).
    y_train : ndarray of shape (n_filtered_train_samples,)
        Training labels, all containing class label 0.
    X_test : ndarray of shape (n_test_samples, n_features)
        Test features.
    y_test : ndarray of shape (n_test_samples,)
        Test labels containing both normal and anomalous classes.
    """
    # ---------------------------------------------------- Training Set Processing
    if isinstance(train_data, pd.DataFrame):
        X_train_total = train_data.iloc[:, :-1].to_numpy()
        y_train_total = train_data.iloc[:, -1].to_numpy()
    else:
        X_train_total = np.asarray(train_data[:, :-1], dtype=np.float64)
        y_train_total = np.asarray(train_data[:, -1], dtype=np.int64)

    # Filter training data to isolate the normal class instances (label 0)
    normal_mask = (y_train_total == 0)
    X_train = X_train_total[normal_mask]
    y_train = y_train_total[normal_mask]

    # -------------------------------------------------------- Test Set Processing
    if isinstance(test_data, pd.DataFrame):
        X_test = test_data.iloc[:, :-1].to_numpy()
        y_test = test_data.iloc[:, -1].to_numpy()
    else:
        X_test = np.asarray(test_data[:, :-1], dtype=np.float64)
        y_test = np.asarray(test_data[:, -1], dtype=np.int64)

    return X_train, y_train, X_test, y_test

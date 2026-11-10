"""
Pytest-compatible Dry-Run Test Suite for Spectral-Fisher-Framework.
Runs modular tests across all subsystems.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
import pytest

from utils.config_loader import load_yaml_config
from utils.hardware import HardwareManager
from utils.seeding import seed_everything
from domain.entities import DatasetItem, FoldTrialRecord
from domain.manifold import construct_W
from domain.noise import NoiseTechnique
from domain.metrics import compute_metrics
from domain.spectral_calculator import compute_spectral_centroid_metrics
from data_loaders.registry import DatasetRegistry
from pipelines.preprocessor import DataPreprocessor
from models.registry import get_model, MODEL_REGISTRY
from synthetic.modes import generate_scenario_dataset
from pipelines.kfold_runner import KFoldRunner
from pipelines.statistical_tester import StatisticalTester
from dashboard.broadcaster import broadcaster
from dashboard.app import app


def test_configurations():
    cfg = load_yaml_config("configs/config.yaml")
    assert "cross_validation" in cfg
    assert "preprocessing" in cfg

    d_cfg = load_yaml_config("configs/datasets.yaml")
    domains = d_cfg.get("domains", d_cfg)
    assert "Classical" in domains

    m_cfg = load_yaml_config("configs/models.yaml").get("models", {})
    for m in ["SFF_OD", "DVM_AD", "KNFST", "NeuTraLAD", "DRLAD"]:
        assert m in m_cfg


def test_hardware_manager():
    seed_everything(42)
    device = HardwareManager.resolve_device("auto")
    assert isinstance(device, torch.device)

    stats = HardwareManager.get_system_telemetry()
    assert "cpu_percent" in stats
    assert "ram_used_gb" in stats


def test_manifold_graphs():
    X = np.random.randn(20, 4)
    for metric in ["binary", "heat", "cosine", "identity"]:
        W = construct_W(X, metric=metric, k_neighbors=3)
        assert W.shape == (20, 20)
        assert abs(W - W.T).max() < 1e-5


def test_noise_injection():
    X = np.random.randn(25, 4)
    y = np.zeros(25, dtype=int)
    y[-3:] = 1

    X_irr, y_irr = NoiseTechnique.add_irrelevant_features(X, y, noise_ratio=0.1)
    assert X_irr.shape[1] > X.shape[1]

    X_dup, y_dup = NoiseTechnique.add_duplicated_anomalies(X, y, duplicate_times=2)
    assert (y_dup == 1).sum() > (y == 1).sum()

    X_con, y_con = NoiseTechnique.add_label_contamination(X, y, noise_ratio=0.1)
    assert len(y_con) == len(y)


def test_metrics_and_spectral_calc():
    y_true = np.array([0, 0, 0, 0, 1, 1, 0, 0, 1, 0])
    y_scores = np.array([0.1, 0.2, 0.1, 0.3, 0.8, 0.9, 0.2, 0.1, 0.7, 0.1])
    m = compute_metrics(y_true, y_scores)
    assert 0.0 <= m["aucroc"] <= 1.0

    Z_train = np.random.randn(30, 5)
    Z_test = np.random.randn(15, 5)
    y_test = np.array([0] * 12 + [1] * 3)
    y_pred = np.array([0] * 11 + [1] * 4)
    X_orig = np.random.randn(15, 5)

    spec = compute_spectral_centroid_metrics(Z_train, Z_test, y_test, y_pred, X_orig)
    assert spec["centroid_contrast_ratio"] >= 0.0
    assert 0.0 <= spec["recall_near_5_15pct"] <= 1.0


def test_all_models():
    X_norm = np.random.randn(40, 5)
    X_query = np.random.randn(8, 5)

    for m_name in ["SFF_OD", "DVM_AD", "KNFST", "NeuTraLAD", "DRLAD"]:
        kwargs = {"epochs": 1, "batch_size": 16} if m_name in ["NeuTraLAD", "DRLAD"] else {}
        model = get_model(m_name, **kwargs)
        model.fit(X_norm)
        scores = model.decision_function(X_query)
        preds, probs = model.predict(X_query)
        assert scores.shape == (8,)
        assert preds.shape == (8,)
        assert probs.shape == (8, 2)


def test_synthetic_scenarios():
    X_base = np.random.randn(50, 4)
    y_base = np.zeros(50, dtype=int)
    y_base[-5:] = 1

    for mode in ["cluster", "global", "local", "dependency"]:
        X_s, y_s = generate_scenario_dataset(X_base, y_base, mode=mode, alpha=1.2, percentage=0.1)
        assert len(X_s) == len(y_s)
        assert (y_s == 1).sum() > 0


def test_statistical_suite():
    data = {
        "SFF_OD": [0.92, 0.88, 0.95],
        "DVM_AD": [0.85, 0.82, 0.89],
        "KNFST":  [0.81, 0.80, 0.85],
    }
    df_perf = pd.DataFrame(data, index=["d1", "d2", "d3"])
    friedman = StatisticalTester.compute_friedman_test(df_perf)
    assert "p_value" in friedman
    cd = StatisticalTester.compute_nemenyi_cd(k=3, N=3)
    assert cd > 0.0

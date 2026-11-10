"""
Comprehensive Dry-Run Test Suite for Spectral-Fisher-Framework.
Verifies all code, math modules, loaders, models, pipelines, and dashboard endpoints end-to-end.
Usage:
    python scripts/dry_run_test.py
"""
from __future__ import annotations

import os
import sys
import time
import shutil
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch

from rich.console import Console
from rich.table import Table
from rich.panel import Panel

console = Console()

TEST_RESULTS_DIR = PROJECT_ROOT / "results" / "_dry_run_temp"


def test_section(name: str):
    console.print(f"\n[bold cyan]▶ Testing Subsystem: {name}[/bold cyan]")


def run_check(name: str, fn) -> bool:
    t0 = time.time()
    try:
        fn()
        elapsed = time.time() - t0
        console.print(f"  [bold green]✓[/bold green] {name:<55} [dim]({elapsed:.3f}s)[/dim]")
        return True
    except Exception as e:
        elapsed = time.time() - t0
        console.print(f"  [bold red]✗[/bold red] {name:<55} [bold red]FAILED[/bold red] [dim]({elapsed:.3f}s)[/dim]")
        console.print(f"    [red]{type(e).__name__}: {e}[/red]")
        import traceback
        traceback.print_exc()
        return False


def test_configurations():
    from utils.config_loader import load_yaml_config

    cfg = load_yaml_config("configs/config.yaml")
    assert "cross_validation" in cfg, "config.yaml missing cross_validation"
    assert "preprocessing" in cfg, "config.yaml missing preprocessing"

    d_cfg = load_yaml_config("configs/datasets.yaml")
    domains = d_cfg.get("domains", d_cfg)
    assert "Classical" in domains, "datasets.yaml missing Classical domain"

    m_raw = load_yaml_config("configs/models.yaml")
    m_cfg = m_raw.get("models", m_raw)
    for m in ["SFF_OD", "DVM_AD", "KNFST", "NeuTraLAD", "DRLAD"]:
        assert m in m_cfg, f"models.yaml missing config for {m}"

    n_raw = load_yaml_config("configs/noise.yaml")
    n_cfg = n_raw.get("noise_experiment", n_raw)
    assert "irrelevant_features" in n_cfg, "noise.yaml missing irrelevant_features"
    assert "duplicated_anomalies" in n_cfg, "noise.yaml missing duplicated_anomalies"
    assert "label_contamination" in n_cfg, "noise.yaml missing label_contamination"


def test_hardware_and_seeding():
    from utils.hardware import HardwareManager
    from utils.seeding import seed_everything

    seed_everything(42)
    device = HardwareManager.resolve_device("auto")
    assert isinstance(device, torch.device), "Device must be a torch.device"

    stats = HardwareManager.get_system_telemetry()
    assert "cpu_percent" in stats, "Telemetry missing cpu_percent"
    assert "ram_used_gb" in stats, "Telemetry missing ram_used_gb"
    assert "gpu_available" in stats, "Telemetry missing gpu_available"


def test_domain_entities_and_manifold():
    from domain.entities import DatasetItem, FoldTrialRecord
    from domain.manifold import construct_W

    item = DatasetItem(name="mock_test", domain="Mock", X=np.random.randn(20, 4), y=np.zeros(20))
    assert item.n_samples == 20
    assert item.n_features == 4

    X = np.random.randn(25, 5)
    for metric in ["binary", "heat", "cosine", "identity"]:
        W = construct_W(X, metric=metric, k_neighbors=4)
        assert W.shape == (25, 25), f"W shape mismatch for {metric}"
        assert abs(W - W.T).max() < 1e-5, f"W not symmetric for {metric}"


def test_domain_noise():
    from domain.noise import NoiseTechnique

    X = np.random.randn(30, 4)
    y = np.zeros(30)
    y[-3:] = 1

    # Irrelevant features
    X_irr, y_irr = NoiseTechnique.add_irrelevant_features(X, y, noise_ratio=0.1)
    assert X_irr.shape[1] > X.shape[1], "Features should have increased"

    # Duplicated anomalies
    X_dup, y_dup = NoiseTechnique.add_duplicated_anomalies(X, y, duplicate_times=2)
    assert (y_dup == 1).sum() > (y == 1).sum(), "Anomalies should be duplicated"

    # Label contamination
    X_con, y_con = NoiseTechnique.add_label_contamination(X, y, noise_ratio=0.1)
    assert len(y_con) == len(y), "Contamination sample count must remain same"


def test_domain_metrics_and_spectral_calc():
    from domain.metrics import compute_metrics
    from domain.spectral_calculator import compute_spectral_centroid_metrics

    y_true = np.array([0, 0, 0, 0, 1, 1, 0, 0, 1, 0])
    y_score = np.array([0.1, 0.2, 0.1, 0.3, 0.8, 0.9, 0.2, 0.1, 0.7, 0.1])
    m = compute_metrics(y_true, y_score)
    assert 0.0 <= m["aucroc"] <= 1.0, "aucroc out of range"
    assert -1.0 <= m["mcc"] <= 1.0, "mcc out of range"

    Z_train = np.random.randn(40, 6)
    Z_test = np.random.randn(20, 6)
    y_test = np.array([0] * 16 + [1] * 4)
    y_pred = np.array([0] * 15 + [1] * 5)
    X_orig = np.random.randn(20, 6)

    spec = compute_spectral_centroid_metrics(Z_train, Z_test, y_test, y_pred, X_orig)
    assert "centroid_contrast_ratio" in spec
    assert "recall_near_5_15pct" in spec
    assert "recall_near_15_30pct" in spec
    assert "recall_medium_30_60pct" in spec
    assert "recall_far_60pct_plus" in spec
    assert "spectral_amplification_factor" in spec


def test_data_loaders_and_preprocessor():
    from data_loaders.registry import DatasetRegistry
    from pipelines.preprocessor import DataPreprocessor

    reg = DatasetRegistry()
    available = reg.list_available("Classical")
    assert len(available) > 0, "No classical datasets found"
    assert "14_glass" in available, "14_glass not in available datasets"

    item = reg.load_dataset("14_glass", domain="Classical")
    assert item is not None, "Failed to load 14_glass"
    assert item.X.ndim == 2, "X must be 2D array"
    assert len(item.y) == len(item.X), "X and y length mismatch"

    prep = DataPreprocessor(scaler_name="StandardScaler", variance_threshold=1e-6)
    X_tr = item.X[:150]
    y_tr = item.y[:150]
    X_te = item.X[150:]
    y_te = item.y[150:]
    X_tr_clean, y_tr_clean, X_te_scaled, y_te_out = prep.fit_transform_fold(X_tr, y_tr, X_te, y_te)
    assert (y_tr_clean == 0).all(), "Train normal data must only contain inliers (y=0)"
    assert X_tr_clean.shape[1] == X_te_scaled.shape[1], "Processed feature dimensions must match"


def test_all_five_models():
    from models.registry import get_model, MODEL_REGISTRY

    # Check all 5 models registered
    for m in ["SFF_OD", "DVM_AD", "KNFST", "NeuTraLAD", "DRLAD"]:
        assert m in MODEL_REGISTRY, f"Model {m} not in MODEL_REGISTRY"

    np.random.seed(42)
    X_norm = np.random.randn(50, 6)
    X_query = np.random.randn(10, 6)

    # 1. SFF_OD
    sff = get_model("SFF_OD", k_neighbors=5, n_components=4)
    sff.fit(X_norm)
    df_sff = sff.decision_function(X_query)
    pred_sff, prob_sff = sff.predict(X_query)
    assert df_sff.shape == (10,), "SFF_OD decision_function shape mismatch"
    assert pred_sff.shape == (10,), "SFF_OD predict label shape mismatch"
    assert prob_sff.shape == (10, 2), "SFF_OD prob shape mismatch"

    # 2. DVM_AD
    dvm = get_model("DVM_AD", n_prototypes=4)
    dvm.fit(X_norm)
    df_dvm = dvm.decision_function(X_query)
    pred_dvm, prob_dvm = dvm.predict(X_query)
    assert df_dvm.shape == (10,), "DVM_AD decision_function shape mismatch"
    assert prob_dvm.shape == (10, 2), "DVM_AD prob shape mismatch"

    # 3. KNFST
    knf = get_model("KNFST")
    knf.fit(X_norm)
    df_knf = knf.decision_function(X_query)
    pred_knf, prob_knf = knf.predict(X_query)
    assert df_knf.shape == (10,), "KNFST decision_function shape mismatch"
    assert prob_knf.shape == (10, 2), "KNFST prob shape mismatch"

    # 4. NeuTraLAD (Fast test 1 epoch)
    neu = get_model("NeuTraLAD", epochs=1, batch_size=16)
    neu.fit(X_norm)
    df_neu = neu.decision_function(X_query)
    pred_neu, prob_neu = neu.predict(X_query)
    assert df_neu.shape == (10,), "NeuTraLAD decision_function shape mismatch"
    assert prob_neu.shape == (10, 2), "NeuTraLAD prob shape mismatch"

    # 5. DRLAD (Fast test 1 epoch)
    drl = get_model("DRLAD", epochs=1, batch_size=16)
    drl.fit(X_norm)
    df_drl = drl.decision_function(X_query)
    pred_drl, prob_drl = drl.predict(X_query)
    assert df_drl.shape == (10,), "DRLAD decision_function shape mismatch"
    assert prob_drl.shape == (10, 2), "DRLAD prob shape mismatch"


def test_synthetic_generation():
    from synthetic.modes import generate_scenario_dataset
    from synthetic.generator import SyntheticDataGenerator

    np.random.seed(42)
    X_base = np.random.randn(80, 5)
    y_base = np.zeros(80, dtype=int)
    y_base[-8:] = 1

    # Scenario 1: cluster
    X_c, y_c = generate_scenario_dataset(X_base, y_base, mode="cluster", alpha=5.0, percentage=0.1)
    assert (y_c == 1).sum() > 0, "Scenario 1 generated 0 anomalies"

    # Scenario 2: global
    X_g, y_g = generate_scenario_dataset(X_base, y_base, mode="global", alpha=1.1, percentage=0.1)
    assert (y_g == 1).sum() > 0, "Scenario 2 generated 0 anomalies"

    # Scenario 3: local
    X_l, y_l = generate_scenario_dataset(X_base, y_base, mode="local", alpha=5.0, percentage=0.1)
    assert (y_l == 1).sum() > 0, "Scenario 3 generated 0 anomalies"

    # Scenario 4: dependency
    X_d, y_d = generate_scenario_dataset(X_base, y_base, mode="dependency", alpha=1.1, percentage=0.1)
    assert (y_d == 1).sum() > 0, "Scenario 4 generated 0 anomalies"


def test_kfold_pipeline_and_exporter():
    from data_loaders.registry import DatasetRegistry
    from pipelines.kfold_runner import KFoldRunner

    reg = DatasetRegistry()
    item = reg.load_dataset("14_glass", domain="Classical")
    assert item is not None

    runner = KFoldRunner(
        n_splits=2,
        results_dir=str(TEST_RESULTS_DIR),
        seed=42,
    )

    records = runner.run_kfold(
        item=item,
        model_name="SFF_OD",
        rq_name="RQ_dry_run",
    )
    assert len(records) == 2, f"Expected 2 fold records, got {len(records)}"

    # Check Tier 1 file
    t1_file = TEST_RESULTS_DIR / "RQ_dry_run" / "raw_folds" / "Classical" / "SFF_OD_folds.csv"
    assert t1_file.exists(), f"Tier 1 file not found at {t1_file}"
    df_t1 = pd.read_csv(t1_file)
    assert len(df_t1) == 2, f"Tier 1 rows mismatch: {len(df_t1)}"

    # Check Tier 2 file
    t2_file = TEST_RESULTS_DIR / "RQ_dry_run" / "aggregated" / "Classical_stability_summary.csv"
    assert t2_file.exists(), f"Tier 2 file not found at {t2_file}"
    df_t2 = pd.read_csv(t2_file)
    assert len(df_t2) >= 1, "Tier 2 stability summary empty"
    assert "mean_aucroc" in df_t2.columns
    assert "cv_aucroc" in df_t2.columns
    assert "ci95_aucroc" in df_t2.columns


def test_statistical_suite():
    from pipelines.statistical_tester import StatisticalTester

    # Synthetic performance matrix (4 datasets x 3 models)
    data = {
        "SFF_OD": [0.92, 0.88, 0.95, 0.84],
        "DVM_AD": [0.85, 0.82, 0.89, 0.79],
        "KNFST":  [0.81, 0.80, 0.85, 0.76],
    }
    df_perf = pd.DataFrame(data, index=["ds1", "ds2", "ds3", "ds4"])

    # Friedman test
    res = StatisticalTester.compute_friedman_test(df_perf)
    assert "chi2_f" in res
    assert "f_stat" in res
    assert "p_value" in res

    # Nemenyi CD
    cd = StatisticalTester.compute_nemenyi_cd(k=3, N=4, alpha=0.05)
    assert cd > 0.0

    # Wilcoxon signed-rank test
    wx = StatisticalTester.compute_wilcoxon_tests(df_perf, control_model="SFF_OD")
    assert len(wx) == 2

    # LaTeX Table Generation
    latex = StatisticalTester.generate_latex_table(df_perf)
    assert r"\begin{table*}" in latex
    assert r"\end{table*}" in latex



def test_dashboard_and_broadcaster():
    from dashboard.broadcaster import broadcaster
    from dashboard.app import app

    # Test event broadcasting
    test_event = {"type": "test_event", "data": {"status": "ok"}}
    broadcaster.broadcast_sync(test_event)

    # Test FastAPI app routes
    route_paths = [r.path for r in app.routes]
    assert "/" in route_paths, "Root / route missing from dashboard"
    assert "/ws/stream" in route_paths, "/ws/stream WebSocket route missing from dashboard"


def main():
    console.print(Panel.fit(
        "[bold white]Spectral-Fisher-Framework (SFF-OD)[/bold white]\n"
        "[dim]Full Dry-Run End-to-End Verification Suite[/dim]",
        border_style="blue",
    ))

    # Clean previous dry run artifacts
    if TEST_RESULTS_DIR.exists():
        shutil.rmtree(TEST_RESULTS_DIR)

    checks = [
        ("1. Configurations (YAML Schemas & Parameters)", test_configurations),
        ("2. Hardware Manager & Telemetry Engine", test_hardware_and_seeding),
        ("3. Domain Layer (Entities & Manifold Graphs)", test_domain_entities_and_manifold),
        ("4. Domain Layer (Noise Corruption Techniques)", test_domain_noise),
        ("5. Domain Layer (Metrics & Spectral Distance Calculator)", test_domain_metrics_and_spectral_calc),
        ("6. Data Loaders & Preprocessor (StandardScaler + Filter)", test_data_loaders_and_preprocessor),
        ("7. All 5 Anomaly Detection Models & Adapters", test_all_five_models),
        ("8. Synthetic Scenario Generator (4 Anomaly Modes)", test_synthetic_generation),
        ("9. K-Fold Trial Pipeline & 3-Tier Results Exporter", test_kfold_pipeline_and_exporter),
        ("10. Statistical Analysis Suite (Demšar 2006 Protocol)", test_statistical_suite),
        ("11. Web Dashboard & Broadcaster Components", test_dashboard_and_broadcaster),
    ]

    results = []
    for desc, fn in checks:
        test_section(desc)
        success = run_check(desc, fn)
        results.append((desc, success))

    # Clean up test results directory
    if TEST_RESULTS_DIR.exists():
        shutil.rmtree(TEST_RESULTS_DIR)

    # Print summary table
    table = Table(title="SFF-OD Dry-Run Verification Summary", title_justify="center")
    table.add_column("Subsystem Test Component", style="white", justify="left")
    table.add_column("Status", justify="center")

    all_passed = True
    for desc, success in results:
        if success:
            table.add_row(desc, "[bold green]PASS[/bold green]")
        else:
            table.add_row(desc, "[bold red]FAIL[/bold red]")
            all_passed = False

    console.print("\n")
    console.print(table)

    if all_passed:
        console.print(Panel("[bold green]ALL DRY-RUN CHECKS PASSED SUCCESSFULLY! Codebase is 100% operational.[/bold green]", border_style="green"))
        sys.exit(0)
    else:
        console.print(Panel("[bold red]SOME DRY-RUN CHECKS FAILED. Review errors above.[/bold red]", border_style="red"))
        sys.exit(1)


if __name__ == "__main__":
    main()

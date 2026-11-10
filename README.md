# Spectral Fisher Framework for Outlier Detection (SFF-OD)

[![Python 3.10 | 3.11](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![Hardware Acceleration](https://img.shields.io/badge/Hardware-Apple%20Silicon%20MPS%20%7C%20NVIDIA%20CUDA-green.svg)](https://pytorch.org/)
[![UI Aesthetic](https://img.shields.io/badge/Dashboard-Clean%20Light%20Research%20Portal-informational.svg)]()
[![Architecture](https://img.shields.io/badge/Architecture-Clean%20Architecture%20Basement-orange.svg)]()

> **SFF-OD** is a spectral graph-theoretic outlier detection model paired with 4 leading benchmark baselines (**DVM-AD**, **KNFST**, **NeuTraL-AD**, **DRLAD**). The framework operates across heterogeneous hardware (macOS Apple Silicon MPS/CPU and Windows NVIDIA CUDA/VRAM) with real-time live web observability.

---

## 🚀 Quick Start: Run Classical Domain & View Dashboard in 3 Steps

If you want to run the project right now, view the dashboard, and see your Classical domain benchmark results, follow these 3 steps:

### Step 1: Activate Environment

```bash
# On macOS:
source .venv/bin/activate

# On Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
```
*(If you have not set up the environment yet, run `./scripts/setup/setup_mac.sh` on macOS or `.\scripts\setup\setup_win.ps1` on Windows).*

---

### Step 2: Run Classical Experiment with Live Dashboard

Run all 5 models (`SFF_OD`, `DVM_AD`, `KNFST`, `NeuTraLAD`, `DRLAD`) on the `14_glass` classical benchmark dataset with the live dashboard enabled:

```bash
python scripts/run_experiment.py --models all --datasets 14_glass --domain Classical --dashboard
```

> **Tip for quick testing (10 seconds)**:
> If you want an ultra-fast smoke run across the two fastest models:
> ```bash
> python scripts/run_experiment.py --models SFF_OD DVM_AD --datasets 14_glass --domain Classical --dashboard
> ```

---

### Step 3: View the Live Dashboard in Browser

When you pass `--dashboard`, the framework automatically starts the research portal and opens your browser at:
👉 **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

#### What You Will See in the Research Portal:
1. **Computing Telemetry**: Real-time CPU usage, RAM utilization, and GPU/MPS device status.
2. **Live Metric Cards**:
   - **AUCROC**: Area under ROC curve (threshold-independent ranking quality).
   - **AUCPR**: Area under Precision-Recall curve (critical for heavily imbalanced anomaly sets).
   - **MCC**: Matthews Correlation Coefficient (balanced correlation score between $-1.0$ and $+1.0$).
   - **Accuracy & F1-Score**: Threshold-dependent classification performance.
3. **Spectral Centroid Distance Tiers**:
   - **Subtle Anomalies (5% – 15% from normal centroid)**: Measures model sensitivity to hard, near-boundary anomalies.
   - **Near Anomalies (15% – 30%)**: Intermediate boundary outliers.
   - **Far Anomalies (> 60%)**: Extreme isolated anomalies.
4. **Fold Metric Progression Chart**: Live Chart.js curve updating fold by fold ($1 \rightarrow 5$).
5. **Flagged Output Console**: Real-time experiment logs with `ALL`, `FLAGGED`, and `WARNING` filters.

---

### Step 4: Successfully Know & Inspect Your Classical Results

Once the run completes, all results are saved in `results/RQ1_realworld/`:

```text
results/RQ1_realworld/
├── raw_folds/
│   └── Classical/
│       ├── SFF_OD_folds.csv               # Tier 1: Detailed per-fold results for SFF_OD
│       ├── DVM_AD_folds.csv               # Tier 1: Detailed per-fold results for DVM_AD
│       ├── KNFST_folds.csv                # Tier 1: Detailed per-fold results for KNFST
│       ├── NeuTraLAD_folds.csv            # Tier 1: Detailed per-fold results for NeuTraLAD
│       └── DRLAD_folds.csv                # Tier 1: Detailed per-fold results for DRLAD
└── aggregated/
    └── Classical_stability_summary.csv    # Tier 2: Mean, Std, CV%, CI95 stability summary
```

#### How to Read the Generated CSV Files:

1. **Inspect Fold Trials (Tier 1)**:
   ```bash
   head -n 5 results/RQ1_realworld/raw_folds/Classical/SFF_OD_folds.csv
   ```
   Key columns:
   - `aucroc`, `aucpr`, `mcc`: Core performance metrics.
   - `centroid_contrast_ratio`: Ratio of average anomaly distance to average normal inlier distance. Higher values (>1.5x) indicate strong spectral manifold separation.
   - `recall_near_5_15pct`: Recall specifically on subtle anomalies situated within 5% to 15% of the normal centroid.
   - `time_train_sec`, `time_test_sec`: Training and inference elapsed time.

2. **Inspect Aggregated Stability Summary (Tier 2)**:
   ```bash
   head -n 5 results/RQ1_realworld/aggregated/Classical_stability_summary.csv
   ```
   Key columns:
   - `mean_aucroc` ± `std_aucroc`: Average performance and standard deviation across folds.
   - `cv_aucroc`: **Coefficient of Variation** ($\text{CV} = \frac{\sigma}{\mu} \times 100\%$). Lower values indicate high stability.
   - `ci95_aucroc`: $95\%$ Confidence Interval margin ($\pm 1.96 \frac{\sigma}{\sqrt{N}}$).
   - `fold_var_aucroc`: Variance across folds (sensitivity to data partitioning).

3. **Generate Publication Figures & LaTeX Comparison Table (Tier 3)**:
   Run the evaluation script to automatically compute Friedman rankings, Nemenyi Critical Difference diagrams, and paper-ready LaTeX tables:
   ```bash
   python scripts/evaluate_results.py --rq RQ1_realworld --domain Classical --metric aucroc
   ```
   Outputs generated in `results/RQ1_realworld/statistical_analysis/Classical/`:
   - 📊 `figures/stability_violin_aucroc.png`: Cross-fold stability distribution violins.
   - 📈 `figures/distance_sensitivity_curves.png`: Centroid distance sensitivity curve (recall vs distance band).
   - 📉 `figures/nemenyi_cd_diagram_aucroc.png`: Nemenyi Critical Difference diagram (when $\ge 2$ datasets are evaluated).
   - 📄 `benchmark_table_aucroc.tex`: Academic LaTeX table with bold best and underlined second-best.

---

## 📖 Complete Table of Contents

1. [Quick Start: Run Classical Domain & View Dashboard](#-quick-start-run-classical-domain--view-dashboard-in-3-steps)
2. [Architecture & Design Principles](#2-architecture--design-principles)
3. [Multi-Dimensional Spectral Calculator](#3-multi-dimensional-spectral-calculator)
4. [Cross-Platform Environment Setup](#4-cross-platform-environment-setup)
5. [End-to-End Dry-Run Verification](#5-end-to-end-dry-run-verification)
6. [Advanced Experiment Execution Guide](#6-advanced-experiment-execution-guide)
   - [Running Multiple Datasets](#running-multiple-datasets)
   - [Running Entire 47 Classical Datasets](#running-entire-47-classical-datasets)
   - [RQ2: Noise Stress Testing](#rq2-noise-stress-testing)
   - [RQ3: 4-Scenario Synthetic Benchmark](#rq3-4-scenario-synthetic-benchmark)
7. [Web Dashboard Operational Modes](#7-web-dashboard-operational-modes)
8. [Configuration Guide (`configs/`)](#8-configuration-guide-configs)
9. [Project Directory Layout](#9-project-directory-layout)

---

## 2. Architecture & Design Principles

The repository strictly enforces **Clean Architecture in the Basement** (root-level layout without arbitrary `src/` wrappers) and the **Single Responsibility Principle (SRP)**:

- **Pure Domain Layer (`domain/`)**: Standalone mathematical primitives, graph manifold weights, noise corruption mechanisms, evaluation metrics, and the Spectral Calculator. Zero external ML framework couplings.
- **Decoupled Preprocessing (`pipelines/preprocessor.py`)**: Models (including SFF-OD) never internally scale features. Feature hygiene (`VarianceThreshold(1e-6)`, choice of 6 scalers, stratified downsampling) is executed exclusively by the pipeline.
- **Unified Model Interface (`domain/base_detector.py`)**: All 5 models adhere to the identical contract:
  - `fit(X_train)`: Fits strictly on clean normal training instances ($y = 0$).
  - `decision_function(X)`: Returns continuous 1D anomaly scores $(\mathbb{R}^N)$.
  - `predict(X)`: Returns binary classifications $(y \in \{0, 1\})$ and calibrated 2-column class probabilities.
- **Universal Evaluation Rule**: For every research question (RQ1, RQ2, RQ3), **all 5 benchmark models** are executed systematically to ensure statistical rigor.

---

## 3. Multi-Dimensional Spectral Calculator

A central contribution of SFF-OD is evaluating detector sensitivity to anomalies situated **near the normal manifold boundary** versus **far in extreme tail space**.

The Spectral Calculator computes multi-dimensional Euclidean distances relative to the normal manifold centroid $\mu_{\text{normal}}$ and reference dispersion radius $R_{\text{normal}}$:

$$\mu_{\text{normal}} = \frac{1}{N_{\text{train}}} \sum_{i=1}^{N_{\text{train}}} z_i, \quad R_{\text{normal}} = \frac{1}{N_{\text{train}}} \sum_{i=1}^{N_{\text{train}}} \|z_i - \mu_{\text{normal}}\|_2$$

For each test sample $z$, the relative distance offset is defined as:

$$\delta(z) = \frac{\|z - \mu_{\text{normal}}\|_2 - R_{\text{normal}}}{R_{\text{normal}}} \times 100\%$$

Performance is tracked across four standardized distance bands:
- **Subtle / Boundary Anomalies ($5\% \le \delta \le 15\%$)**: `recall_near_5_15pct`
- **Near Anomalies ($15\% < \delta \le 30\%$)**: `recall_near_15_30pct`
- **Intermediate Anomalies ($30\% < \delta \le 60\%$)**: `recall_medium_30_60pct`
- **Far / Extreme Anomalies ($\delta > 60\%$)**: `recall_far_60pct_plus`

Additionally, the **Centroid Contrast Ratio** ($R = \frac{\bar{d}_{\text{anomaly}}}{\bar{d}_{\text{normal}}}$) and **Spectral Amplification Factor** ($\kappa = \frac{\delta_{\text{spectral}}}{\delta_{\text{original}}}$) quantify the geometric separation achieved by graph-Laplacian embedding.

---

## 4. Cross-Platform Environment Setup

### macOS (Apple Silicon MPS / Multi-Threaded CPU)
```bash
chmod +x scripts/setup/setup_mac.sh
./scripts/setup/setup_mac.sh
source .venv/bin/activate
```

### Windows 10/11 (NVIDIA CUDA Acceleration & VRAM)
Launch PowerShell as Administrator or standard user:
```powershell
.\scripts\setup\setup_win.ps1
.\.venv\Scripts\Activate.ps1
```
*Or via Windows Command Prompt (`cmd.exe`):*
```cmd
.\scripts\setup\setup_win.cmd
call .venv\Scripts\activate.bat
```

The Windows setup script automatically detects NVIDIA GPUs via `nvidia-smi` and installs official PyTorch with CUDA 12.1 (`cu121`).

---

## 5. End-to-End Dry-Run Verification

Before launching large-scale benchmark suites, verify all 11 subsystems with the automated dry-run test:

```bash
python scripts/dry_run_test.py
```

*Or via Pytest:*
```bash
pytest tests/test_dry_run.py -v
```

Expected output:
```text
                 SFF-OD Dry-Run Verification Summary                 
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━┓
┃ Subsystem Test Component                                 ┃ Status ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━┩
│ 1. Configurations (YAML Schemas & Parameters)            │  PASS  │
│ 2. Hardware Manager & Telemetry Engine                   │  PASS  │
│ 3. Domain Layer (Entities & Manifold Graphs)             │  PASS  │
│ 4. Domain Layer (Noise Corruption Techniques)            │  PASS  │
│ 5. Domain Layer (Metrics & Spectral Distance Calculator) │  PASS  │
│ 6. Data Loaders & Preprocessor (StandardScaler + Filter) │  PASS  │
│ 7. All 5 Anomaly Detection Models & Adapters             │  PASS  │
│ 8. Synthetic Scenario Generator (4 Anomaly Modes)        │  PASS  │
│ 9. K-Fold Trial Pipeline & 3-Tier Results Exporter       │  PASS  │
│ 10. Statistical Analysis Suite (Demšar 2006 Protocol)    │  PASS  │
│ 11. Web Dashboard & Broadcaster Components               │  PASS  │
└──────────────────────────────────────────────────────────┴────────┘
ALL DRY-RUN CHECKS PASSED SUCCESSFULLY! Codebase is 100% operational.
```

---

## 6. Advanced Experiment Execution Guide

### Running Multiple Datasets
Specify multiple dataset names separated by space:
```bash
python scripts/run_experiment.py \
  --models all \
  --datasets 14_glass 15_Hepatitis 42_WBC 45_wine \
  --domain Classical \
  --dashboard
```

### Running Entire 47 Classical Datasets
To run across all 47 classical benchmarks, simply omit `--datasets` (it defaults to all datasets enabled in `configs/datasets.yaml`):
```bash
python scripts/run_experiment.py --models all --domain Classical --rq RQ1_realworld
```

### RQ2: Noise Stress Testing
Evaluates model robustness against 3 noise corruption paradigms across parameter sweeps on **all 5 models**:

```bash
# 1. Irrelevant features sweep (0.01 to 0.10 noise ratio)
python scripts/run_noise_experiment.py --noise-type irrelevant_features --datasets 14_glass

# 2. Duplicated anomalies sweep (2x to 10x oversampling)
python scripts/run_noise_experiment.py --noise-type duplicated_anomalies --datasets 14_glass

# 3. Label contamination sweep (0.01 to 0.10 flip ratio)
python scripts/run_noise_experiment.py --noise-type label_contamination --datasets 14_glass

# 4. Run all three sweeps across multiple datasets
python scripts/run_noise_experiment.py --noise-type all --datasets 14_glass 42_WBC
```
Outputs are saved in `results/RQ2_realworld_noise_experiment_result/`.

### RQ3: 4-Scenario Synthetic Benchmark
1. **Generate Synthetic Benchmarks** (Cluster, Global, Local, Dependency):
   ```bash
   python scripts/generate_synthetic.py --datasets 14_glass 15_Hepatitis 42_WBC
   ```
2. **Run Evaluation on Synthetic Scenarios**:
   ```bash
   python scripts/run_experiment.py --models all --domain Synthetic_datasets --rq RQ3_synthetic
   ```

---

## 7. Web Dashboard Operational Modes

The dashboard uses the **Clean Light Academic Research Portal** aesthetic:

### Mode A: Embedded with Experiment Runner
Passing `--dashboard` boots the FastAPI + WebSocket server in a background daemon thread and opens your browser:
```bash
python scripts/run_experiment.py --models all --datasets 14_glass --domain Classical --dashboard
```

### Mode B: Standalone Observer Service
Run independently to inspect past and active experiment runs:
```bash
python scripts/run_dashboard.py --host 127.0.0.1 --port 8000
```
Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser.

---

## 8. Configuration Guide (`configs/`)

Configurations are strictly managed via YAML files:

### 1. `configs/config.yaml`
```yaml
system:
  device: "auto"              # Options: auto, cuda, mps, cpu
  num_threads: 4

preprocessing:
  scaler: "StandardScaler"     # Options: StandardScaler, RobustScaler, MinMaxScaler, Normalizer, QuantileTransformer, MaxAbsScaler
  variance_threshold: 1e-6
  max_samples: 10000

cross_validation:
  n_splits: 5
  shuffle: true
  seeds: [42]
```

### 2. `configs/datasets.yaml`
Controls domain activation and dataset filtering:
```yaml
domains:
  Classical:
    enabled: true
    type: "npz"
    dir: "data/Classical"
    selected_datasets: []      # Empty = run all 47 datasets; or list e.g. ["14_glass", "15_Hepatitis"]

  Synthetic_datasets:
    enabled: false
    type: "csv"
    base_dir: "data/Synthetic_datasets"
    scenarios:
      - "cluster_outliers_datasets"
      - "global_outliers_datasets"
      - "local_outliers_datasets"
      - "dependency_outliers_datasets"
    selected_datasets: []
```

### 3. `configs/models.yaml`
Hyperparameters for all 5 models:
```yaml
models:
  SFF_OD:
    params:
      k_neighbors: 10
      contamination: 0.01
      min_eigenvalue: 1e-6
      gamma: 1e-3
      metric: "binary"         # Options: binary, heat, cosine, identity
      t: 1.0

  DVM_AD:
    params:
      mode: "both"
      eps: 0.1
      artificial_mode: "max"

  KNFST:
    params:
      rcond: 1e-6

  NeuTraLAD:
    params:
      epochs: 50
      batch_size: 64
      lr: 0.001

  DRLAD:
    params:
      epochs: 50
      batch_size: 64
      lr: 0.001
```

---

## 9. Project Directory Layout

```text
Spectral-Fisher-Framework/
├── configs/                         # Hierarchical YAML configuration files
├── dashboard/                       # FastAPI app, WebSockets & Clean Light Portal HTML/CSS/JS
├── data/                            # Classical, CV (ResNet-18), NLP (BERT), Synthetic
├── data_loaders/                    # NPZ and CSV dataset loaders and discovery registry
├── domain/                          # Pure mathematical layer (Laplacian, metrics, Spectral Calculator)
├── models/                          # All 5 detectors (SFF_OD, DVM_AD, KNFST, NeuTraLAD, DRLAD)
├── pipelines/                       # Stratified K-Fold runner, noise sweeps, 3-tier exporter, statistics
├── scripts/                         # Command-line entry points and cross-platform setup scripts
├── synthetic/                       # GMM and Vine Copula synthetic scenario generators
├── tests/                           # Pytest dry-run test suite
└── results/                         # Standardized 3-tier results hierarchy
```

---

## License & Research Attribution

Developed for anomaly detection research at University of Information Technology (UIT). When citing this framework or experimental results, please reference the SFF-OD research study.

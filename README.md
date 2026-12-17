# Spectral Fisher Framework for Outlier Detection (SFF-OD)

A Clean Architecture benchmark, evaluation, and reproducibility suite for the **Spectral Fisher Framework for Outlier Detection (`SFF-OD`)** and its 2×2 evolution family across real-world tabular datasets, noise stress tests, synthetic anomaly archetypes, and large-scale computational scalability benchmarks.

---

## Overview

`SFF-OD` formulates unsupervised tabular outlier detection through spectral intrinsic graph scatter decomposition and regularized subspace projection. This repository provides:

- **Standalone detector implementations** decoupled from orchestration code (`models/`), including the complete **SFF-OD 2×2 factorial evolution matrix** (`v1.0`, `v1.2`, `v2.0`, `v2.2`) and author baselines (`DVM_AD`, `KNFST`, `DRLAD`, `NeuTraL_AD`).
- **Declarative YAML configuration** (`configs/`) separating datasets, model groups, hardware profiles, research scenarios (`RQ1`–`RQ6`), and isolated HPO studies.
- **Leakage-free experimental protocol**: stratified K-fold cross-validation, fit-on-train-only feature scaling, unified $(1 - \nu)$ empirical quantile thresholding on nominal training scores, and multi-seed stochastic evaluation.
- **Crash-resilient execution & hardware governance**: JSONL streaming checkpoints with `--resume`, cross-host run merging (`scripts/combine_rq*.py`), subprocess OOM/timeout isolation, and automatic CPU / Apple Silicon MPS / NVIDIA CUDA hardware profiling.
- **Two-terminal live observability**: structured log streaming in Terminal 1 paired with a live Rich TUI progress dashboard in Terminal 2 (`scripts/run_dashboard.py`).
- **Automated reporting**: summary CSV tables, Friedman/Nemenyi/Holm-Wilcoxon statistical test reports, and publication-ready PNG/PDF figures.

---

## Repository Structure

```text
Spectral-Fisher-Framework/
├── models/                 # Standalone detectors (SFF-OD v1.0/v1.2/v2.0/v2.2, DVM_AD, KNFST, DRLAD, NeuTraL_AD)
├── configs/                # Declarative YAML configs (default, adbench pools, models, scenarios, presets, hpo)
├── src/
│   ├── domain/             # Pure Python entities & port protocols (AST-enforced zero outer dependencies)
│   ├── application/        # RQ1–RQ4 scenario use cases, aggregation, fold prep, progress tracking
│   ├── infrastructure/     # Data loaders, model adapters, isolated/batched runners, persistence, figures, stats
│   ├── external/           # Structured terminal logger (Channel 1) & Rich live dashboard (Channel 2)
│   └── shared_helpers/     # Config merging, hardware profile resolver, quantile calibration, stats math
├── docs/                   # Architecture, hardware/observability, protocol/HPO, and testing guides
├── scripts/                # CLI runners (run_rq1..4.py, combine_rq1..4.py, run_dashboard.py, generate_synthetic.py)
├── set-up/                 # Cross-platform uv environment bootstrap scripts & verify_env.py
├── notebooks/              # Cloud GPU notebooks (rq1_experiment.ipynb .. rq4_experiment.ipynb) for Colab/Drive
├── tests/                  # Unit, integration, and Clean Architecture boundary test suite
├── adbench/                # ADBench Classical, Synthetic, CV (ResNet-18), and NLP (BERT) .npz datasets
└── pyproject.toml          # Project metadata, dependencies, pytest & ruff configuration
```

Documentation guides:
- [`docs/architecture.md`](docs/architecture.md) — Clean Architecture layers, domain ports, and model/scenario extension guide
- [`docs/hardware_and_observability.md`](docs/hardware_and_observability.md) — Hardware profiles, GPU/CPU governance, RQ4 isolation, and live dashboard
- [`docs/protocol_and_hpo.md`](docs/protocol_and_hpo.md) — Leakage-free CV protocol, $(1-\nu)$ calibration, statistical tests, and isolated HPO
- [`docs/testing_and_contributing.md`](docs/testing_and_contributing.md) — Test suite matrix, Ruff/pytest verification, and contributor checklist
- [`models/README.md`](models/README.md) — Mathematical formulation and 2×2 evolution matrix for `SFF-OD`
- [`configs/README.md`](configs/README.md) — YAML hierarchy, override precedence, and hardware profile reference
- [`scripts/README.md`](scripts/README.md) — Detailed CLI arguments and output directory layouts for RQ1–RQ4
- [`set-up/README.md`](set-up/README.md) — OS-specific CUDA/MPS/CPU installation and verification
- [`notebooks/README.md`](notebooks/README.md) — Running RQ1–RQ4 on Google Colab with Google Drive checkpointing

---

## Models & SFF-OD Evolution Matrix

The benchmark compares **19 detectors** across four families:

| Family | Models | Execution Device |
| :--- | :--- | :--- |
| **Proposed (`SFF-OD` family)** | `SFF_OD` (v1.0), `SFF_OD_v1_2` (v1.2), `SFF_OD_v2` (v2.0), `SFF_OD_v2_2` (v2.2) | CPU |
| **Spectral / Subspace** | `DVM_AD`, `KNFST`, `PCA` | CPU |
| **Classical (PyOD)** | `OCSVM`, `KNN`, `IForest`, `LOF`, `ECOD`, `COPOD` | CPU |
| **Deep Learning** | `DRLAD`, `NeuTraL_AD`, `DeepSVDD`, `AutoEncoder`, `LUNAR`, `DIF` | Auto (`CUDA` / `MPS` / `CPU`) |

### SFF-OD 2×2 Factorial Design

| Variant | Module | Projection Algorithm | Scoring Rule | CLI `--evolution` Key |
| :--- | :--- | :--- | :--- | :--- |
| **SFF-OD v1.0** | `models/sff_od.py` | Alg. 1: Two-stage $(\mathbf{S}_{\text{glob}}, \mathbf{S}_{\text{int}} + \gamma\mathbf{I})$ | 1-NN Euclidean distance | *(default)* |
| **SFF-OD v1.2** | `models/sff_od_v1_2.py` | Alg. 1: Two-stage $(\mathbf{S}_{\text{glob}}, \mathbf{S}_{\text{int}} + \gamma\mathbf{I})$ | Alg. 3: Local Tangent-Plane PCA | `sff_v1_2` |
| **SFF-OD v2.0** | `models/sff_od_v2.py` | Alg. 2: Single-stage direct $\mathbf{S}_{\text{int}} + \gamma\mathbf{I}$ | Alg. 3: Local Tangent-Plane PCA | `sff_v2` |
| **SFF-OD v2.2** | `models/sff_od_v2_2.py` | Alg. 2: Single-stage direct $\mathbf{S}_{\text{int}} + \gamma\mathbf{I}$ | 1-NN Euclidean distance | `sff_v2_2` |

Pass `--evolution all` to any RQ runner to inject all four variants side-by-side on identical folds and seeds.

---

## Installation & Environment Setup

Requires **Python 3.10+** (Python 3.11 recommended) and [`uv`](https://docs.astral.sh/uv/).

### Bootstrap Scripts (Recommended)

| Platform | Hardware | Command |
| :--- | :--- | :--- |
| **macOS** | CPU / Apple Silicon MPS | `bash set-up/setup_macos.sh` |
| **Linux** | CPU-only | `bash set-up/setup_linux.sh` |
| **Linux** | NVIDIA CUDA (`cu124`) | `bash set-up/setup_linux.sh --cuda cu124` |
| **Windows (PowerShell)** | NVIDIA CUDA (`cu124`) | `powershell -ExecutionPolicy Bypass -File set-up\setup_windows_cuda.ps1` |
| **Windows (PowerShell)** | CPU-only | `powershell -ExecutionPolicy Bypass -File set-up\setup_windows_cuda.ps1 -CpuOnly` |
| **Windows (CMD)** | NVIDIA CUDA (`cu124`) | `set-up\setup_windows_cuda.cmd` |

### Manual Setup with `uv`

```bash
uv sync --extra dev
# Optional: FAISS acceleration for DVM_AD
uv sync --extra dev --extra fast-knn
```

### Verify Installation

```bash
uv run python set-up/verify_env.py --strict
```

---

## Research Scenarios & Quickstart

All scenarios share `configs/experiment/paper_rq1_to_rq6.yaml` and write self-contained outputs under `outputs/<RQ>/<run_id>/`.

### Quick Smoke Check

```bash
uv run python scripts/run_rq1.py \
  --preset experiment/quick_smoke.yaml \
  --models SFF_OD \
  --datasets 14_glass \
  --n-splits 2
```

### Live Two-Terminal Monitoring

Start the Rich TUI dashboard in a second terminal at any time:

```bash
uv run python scripts/run_dashboard.py --dashboard-config configs/external/dashboard.yaml
```

### RQ1 — Multi-Dataset Detection Effectiveness

Evaluates 19 selected or all 47 ADBench Classical tabular datasets with 5-fold stratified CV, $(1 - \nu)$ quantile calibration, Friedman/Nemenyi Critical Difference diagrams, and Holm-Wilcoxon tests:

```bash
# 19 primary datasets
uv run python scripts/run_rq1.py --preset experiment/paper_rq1_to_rq6.yaml --run-name rq1_selected_19

# All 47 ADBench Classical datasets (with all SFF-OD evolutions)
uv run python scripts/run_rq1.py --preset experiment/paper_rq1_to_rq6.yaml --run-name rq1_all_47 --evolution all
```

### RQ2 — Noise & Contamination Robustness

Stress-tests detectors across three perturbation regimes (`irrelevant_features`, `duplicate_features`, `label_contamination`) with JSONL checkpointing and `--resume`:

```bash
uv run python scripts/run_rq2.py \
  --preset experiment/paper_rq1_to_rq6.yaml \
  --run-name rq2_selected_19 \
  --stressor irrelevant_features \
  --resume
```

### RQ3 — Synthetic Outlier Archetypes

Diagnoses performance across four anomaly archetypes (`global`, `cluster`, `local`, `dependency`) with radar, grouped-bar, heatmap, and 2×2 Critical Difference plots:

```bash
# Generate synthetic benchmarks if not already present under adbench/Synthetic_datasets/
uv run python scripts/generate_synthetic.py

# Run RQ3 across all four archetypes
uv run python scripts/run_rq3.py --preset experiment/paper_rq1_to_rq6.yaml --run-name rq3_all_47 --resume
```

### RQ4 — Computational Efficiency & Large-Scale Scalability

Supports two dedicated modes with subprocess isolation, OOM/timeout guards, 3-phase (Loading/Fit/Predict) RSS/VRAM tracking, and 1.0× relative time/memory comparison figures anchored on `SFF_OD`:

```bash
# RQ4A: Multi-dataset computational efficiency across 47 datasets (N <= 10k, 5 folds x 5 repeats)
uv run python scripts/run_rq4.py --preset experiment/paper_rq1_to_rq6.yaml --run-name rq4_efficiency_47 --resume

# RQ4B: 11_donors sample-size scaling ladder (10k to 500k)
uv run python scripts/run_rq4.py --preset experiment/paper_rq1_to_rq6.yaml --run-name rq4_scalability_donors --resume
```

### Combining Multi-Host or Sharded Runs

Classical/spectral CPU shards, evolution shards, and deep GPU shards can be merged into unified summaries, statistical reports, and figures:

```bash
# RQ1 / RQ2 / RQ3 combiners
uv run python scripts/combine_rq1_runs.py --run-dirs outputs/RQ1/<run_a> outputs/RQ1/<run_b> --output-dir outputs/RQ1/combined
uv run python scripts/combine_rq2_runs.py --run-dirs outputs/RQ2/<run_a> outputs/RQ2/<run_b> --output-dir outputs/RQ2/combined
uv run python scripts/combine_rq3_runs.py --run-dirs outputs/RQ3/<run_a> outputs/RQ3/<run_b> --output-dir outputs/RQ3/combined

# RQ4 combiner (supports separate --rq4a-runs and --rq4b-runs shards)
uv run python scripts/combine_rq4_runs.py \
  --rq4a-runs outputs/RQ4/<cpu_shard> outputs/RQ4/<evo_shard> outputs/RQ4/<gpu_shard> \
  --output-dir outputs/RQ4/47datasets_all_evo
```

### RQ5 & RQ6 Configurations

Scenario and ablation manifests for neighborhood/graph/regularization ablations (`configs/scenario/rq5_ablation_viz.yaml`) and 1-NN metric ablations (`configs/scenario/rq6_metric_ablation.yaml`, `configs/model/metric_ablation.yaml`) are defined in `configs/experiment/paper_rq1_to_rq6.yaml`.

---

## Architecture & Quality Checks

Layer boundaries follow strict Clean Architecture rules verified statically by AST tests (`tests/architecture/test_layer_boundaries.py`):
- `src/domain/` has zero imports from `src/application/`, `src/infrastructure/`, `src/external/`, or third-party ML/IO libraries.
- `src/application/` depends only on `src/domain/` and `src/shared_helpers/`.
- `models/` contains pure standalone detector implementations with zero imports from `src/`.

Run the test suite and linter:

```bash
# Full test suite (unit, integration, schema, and architecture boundary tests)
uv run pytest

# Code style & lint checks
uv run ruff check src tests
```

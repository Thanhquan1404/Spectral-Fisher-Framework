# Experiment Scripts & Execution Guide

This directory contains composable CLI runners and observability tools for the SFF-OD benchmark suite.

## Available Scripts

| Script | Purpose |
| :--- | :--- |
| `scripts/run_rq1.py` | Run the **RQ1 Effectiveness Benchmark** (leak-free K-fold CV, multi-seed evaluation, `(1 - nu)` quantile calibration, Friedman/Nemenyi/Holm-Wilcoxon tests, statistical plots, and Terminal 1 logs). |
| `scripts/run_rq2.py` | Run the **RQ2 Robustness Benchmark** (noise stress tests: irrelevant features, duplicate features, and training label contamination across noise ratios; degradation curves, retention rates, and high-stress Friedman/Nemenyi tests). |
| `scripts/run_rq3.py` | Run the **RQ3 Synthetic Outlier Archetypes Benchmark** across `global`, `cluster`, `local`, and `dependency` anomaly mechanisms with CUDA batched execution, `--order sjf`, `--resume`, radar/bar/heatmap/2×2 CD figures. |
| `scripts/run_rq4.py` | Run the **RQ4 Computational Efficiency & Scalability Benchmark** (`dataset_efficiency` on 19/47 datasets capped at 10k, and `donors_ladder` 10k–500k on `11_donors`) with Adaptive Hybrid physical-core isolation, 3-phase RSS/VRAM tracking, OOM/timeout guards, and 1.0× time/memory figures. |
| `scripts/combine_rq1_runs.py` | Combine multiple **RQ1** run directories (e.g., classical/spectral CPU run + deep GPU run) into unified summaries, statistical tests, and figures. |
| `scripts/combine_rq2_runs.py` | Combine multiple **RQ2** run/stressor directories across all discovered stressors into unified fold CSVs, noise/degradation summaries, high-stress statistical tests, and figures. |
| `scripts/combine_rq3_runs.py` | Combine multiple **RQ3** run directories across archetypes into unified per-archetype summaries, cross-archetype rankings, statistical tests, and figures. |
| `scripts/combine_rq4_runs.py` | Combine multi-host or sharded **RQ4A** (`--rq4a-runs`) and/or **RQ4B** (`--rq4b-runs`) runs into unified CSVs, cross-host calibrations, power-law scaling exponents, protocol docs, and PNG/PDF figures. |
| `scripts/run_dashboard.py` | Launch **Terminal 2 Live Rich Dashboard** showing overall completion, per-model success %, dataset progress, and `SFF_OD` vs. best baseline comparisons configured via `configs/external/dashboard.yaml`. |
| `scripts/generate_synthetic.py` | Generate 4-archetype synthetic `.npz` datasets (`global`, `cluster`, `local`, `dependency`) from ADBench Classical pools with parallel workers and integrity verification. |

---

## Two-Terminal Live Monitoring Workflow

Open two terminals in the repository root:

**Terminal 2 (Live Dashboard — start first or anytime during a run):**
```bash
.venv/bin/python scripts/run_dashboard.py --dashboard-config configs/external/dashboard.yaml
```
Optional flags:
- `--snapshot logs/progress_state.json`: Path to snapshot JSON emitted by Terminal 1.
- `--refresh-hz 4.0`: Polling refresh rate.
- `--once`: Render a single static frame and exit (useful in CI/headless inspection).

**Terminal 1 (RQ1 Execution Runner):**
Run any execution mode below in Terminal 1 while Terminal 2 updates in real time.

---

## Clean RQ1 Execution Modes (`scripts/run_rq1.py`)

### 1. Quick Smoke Mode (fast verification)
Runs `configs/experiment/quick_smoke.yaml`:
```bash
.venv/bin/python scripts/run_rq1.py --preset experiment/quick_smoke.yaml
```
Fastest single-model smoke verification:
```bash
.venv/bin/python scripts/run_rq1.py --preset experiment/quick_smoke.yaml --models SFF_OD --datasets 14_glass --n-splits 2
```

### 2. Paper Preset Modes (`paper_rq1_to_rq6.yaml`)
Run the curated 19-dataset benchmark (`rq1_selected_19`) or the complete 47-dataset benchmark (`rq1_all_47`):
```bash
# Curated 19 ADBench classical datasets
.venv/bin/python scripts/run_rq1.py --preset experiment/paper_rq1_to_rq6.yaml --run-name rq1_selected_19

# Full 47 ADBench classical datasets
.venv/bin/python scripts/run_rq1.py --preset experiment/paper_rq1_to_rq6.yaml --run-name rq1_all_47
```

### 3. Custom Composed Subset Mode (explicit config + CLI overrides)
Compose specific data pool, model groups, hardware profile, or CV protocol overrides cleanly:
```bash
.venv/bin/python scripts/run_rq1.py \
  --preset experiment/paper_rq1_to_rq6.yaml \
  --run-name rq1_selected_19 \
  --data-config adbench/classical_selected_19.yaml \
  --model-configs model/sff_od.yaml model/spectral_baselines.yaml model/deep_baselines.yaml \
  --models SFF_OD DVM_AD KNFST DRLAD NeuTraL_AD \
  --datasets 2_annthyroid 6_cardio 14_glass \
  --hardware auto \
  --scaler StandardScaler \
  --nu 0.1 \
  --n-splits 5 \
  --seeds 42 43 44 45 46 \
  --max-samples 0
```

### 4. SFF-OD Evolution Benchmark Modes (`--evolution`)
Execute research evaluations across the SFF-OD evolution models without mutating existing experiment presets. The `--evolution` flag dynamically injects the chosen evolution variant into the model roster:

```bash
# Evolution 1.0 (Baseline SFF-OD: Algorithm 1 projection + 1-NN Euclidean scoring)
.venv/bin/python scripts/run_rq1.py --preset experiment/quick_smoke.yaml --models SFF_OD

# Evolution 1.2 (Hybrid SFF-OD: Algorithm 1 projection + Algorithm 3 Local Tangent-Plane PCA scoring)
.venv/bin/python scripts/run_rq1.py --preset experiment/quick_smoke.yaml --evolution sff_v1_2 --models SFF_OD_v1_2

# Evolution 2.0 (Streamlined SFF-OD: Algorithm 2 direct intrinsic projection + Algorithm 3 scoring)
.venv/bin/python scripts/run_rq1.py --preset experiment/quick_smoke.yaml --evolution sff_v2 --models SFF_OD_v2

# Evolution 2.2 (Streamlined SFF-OD: Algorithm 2 direct intrinsic projection + 1-NN Euclidean scoring)
.venv/bin/python scripts/run_rq1.py --preset experiment/quick_smoke.yaml --evolution sff_v2_2 --models SFF_OD_v2_2

# Full 4-Way 2×2 Factorial Comparison (Run v1.0, v1.2, v2.0, and v2.2 side-by-side on identical folds & seeds)
.venv/bin/python scripts/run_rq1.py \
  --preset experiment/paper_rq1_to_rq6.yaml \
  --run-name rq1_selected_19 \
  --evolution all \
  --models SFF_OD SFF_OD_v1_2 SFF_OD_v2 SFF_OD_v2_2

# Smoke verification comparing all evolution versions on a single dataset
.venv/bin/python scripts/run_rq1.py \
  --preset experiment/quick_smoke.yaml \
  --evolution all \
  --models SFF_OD SFF_OD_v1_2 SFF_OD_v2 SFF_OD_v2_2 \
  --datasets 14_glass \
  --no-figures
```

---

## CLI Parameter Reference (`scripts/run_rq1.py`)

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `--config-root` | `configs` | Root directory containing `default.yaml`, presets, data, model, and scenario YAMLs. |
| `--preset` | `experiment/quick_smoke.yaml` | Experiment preset YAML relative to `--config-root`. |
| `--evolution` | `None` | Inject SFF-OD evolution models into the benchmark roster (`sff_v1_2`, `sff_v2`, `sff_v2_2`, or `all`). |
| `--run-name` | `None` | Sub-run key inside a multi-run preset (`rq1_selected_19`, `rq1_all_47`, etc.). |
| `--scenario` | `None` | Override scenario YAML (e.g. `scenario/rq1_effectiveness.yaml`). |
| `--data-config` | `None` | Override ADBench pool YAML (`adbench/classical_selected_19.yaml`, `adbench/classical_all_47.yaml`). |
| `--model-configs` | `None` | Override model YAML list (`model/sff_od.yaml`, `model/spectral_baselines.yaml`, `model/classical_baselines.yaml`, `model/deep_baselines.yaml`). |
| `--models` | `None` | Subset filter of model names (e.g. `SFF_OD DVM_AD KNFST OCSVM IForest DRLAD NeuTraL_AD`). |
| `--datasets` | `None` | Subset filter of dataset stems (e.g. `2_annthyroid 6_cardio`). |
| `--hardware` | `None` | Hardware profile (`auto`, `cpu_dev`, `mac_m4_mps`, `rtx3090_cuda`). |
| `--scaler` | `None` | Fit-on-train-only feature scaler (`StandardScaler`, `RobustScaler`, `MinMaxScaler`, `PowerTransformer`). |
| `--nu` | `0.1` (from config) | Quantile threshold calibration fraction `1 - nu` computed strictly on nominal train scores (`y == 0`). |
| `--n-splits` | `5` (from config) | Number of stratified CV folds (`>= 2`). |
| `--seeds` | `42..46` (from config) | Seeds for stochastic models (`SFF_OD`, deep baselines); deterministic models run once using `base_seed`. |
| `--max-samples` | from preset | Sample cap per dataset (`> 0`), or `0` to disable capping and load full datasets. |
| `--run-id` | UTC `YYYYMMDD_HHMMSS` | Custom `run_time_id` directory name under `outputs/RQ1/`. |
| `--output-dir` | `outputs` | Override root output folder (`{output-dir}/RQ1/{run_time_id}/`). |
| `--log-dir` | `logs` | Directory for Terminal 1 plain-text logs (`rq1_{run_time_id}.log`). |
| `--snapshot` | `logs/progress_state.json` | JSON state path watched by Terminal 2 `run_dashboard.py`. |
| `--no-figures` | `False` | Skip generating PNG plots in `statistic/figures/`. |
| `--no-archive` | `False` | Skip copying `progress_state.json` into `outputs/RQ1/{run_time_id}/`. |
| `--fail-fast` | `False` | Abort immediately on the first failing unit instead of logging `FAIL` and continuing. |

---

## Generated Output Structure & Metric Scales

Every RQ1 execution writes a self-contained directory under `outputs/RQ1/{run_time_id}/`:

```text
outputs/RQ1/{run_time_id}/
├── progress_state.json                         # Archived final dashboard state
├── folds/
│   ├── SFF_OD_rq1_experiment.csv               # Raw per-(dataset, fold, seed) rows + calibration threshold
│   ├── DVM_AD_rq1_experiment.csv
│   └── ...
└── statistic/
    ├── run_setup.json                          # Resolved preset, protocol, models, and datasets
    ├── models_kfold_summary.csv                # Mean & std across seeds per (dataset, model, fold)
    ├── models_seed_summary.csv                 # Per-dataset and overall ("ALL") seed stability summary
    ├── models_total_summary.csv                # Overall (dataset, model) benchmark table across folds & seeds
    ├── statistical_tests.csv                   # Long-format Friedman, Nemenyi CD, average ranks & Holm-Wilcoxon
    ├── statistical_tests.json                  # Full nested statistical test report
    └── figures/
        ├── cd_diagram_aucpr.png                # Critical Difference diagram (AUCPR)
        ├── cd_diagram_aucroc.png               # Critical Difference diagram (AUCROC)
        ├── cd_diagram_f1.png                   # Critical Difference diagram (F1)
        └── models_score_comparison.png         # Distribution boxplot across evaluated datasets
```

**Metric Scale Convention:**
- `aucroc`, `aucpr`, `accuracy`, `f1`, `precision`, `recall` are strictly stored in `[0, 1]`.
- `mcc` (Matthews Correlation Coefficient) is strictly stored in `[-1, 1]`.
- Timing fields (`time_train`, `time_test`, `time_total`) are reported in seconds; memory fields (`peak_memory_mb`, `memory_delta_mb`) are reported in MiB.

---

## Clean RQ2 Robustness Execution Modes (`scripts/run_rq2.py`)

RQ2 investigates detector resilience against three distinct noise stressors:
1. **Irrelevant Features (`irrelevant_features`)**: Gaussian noise features drawn from $\mathcal{N}(0, 1)$ appended to the feature space at ratios $\{0\%, 10\%, 25\%, 50\%\}$.
2. **Duplicate Features (`duplicate_features`)**: Existing informative features randomly cloned $\{1\times, 2\times, 4\times\}$ to test susceptibility to collinearity.
3. **Training Label Contamination (`label_contamination`)**: Unlabeled anomaly contamination injected into the training set at ratios $\{0\%, 5\%, 10\%, 15\%, 20\%\}$, violating clean-nominal assumptions.

### 1. Quick Smoke Mode (fast verification)
Run a fast smoke test on 1 dataset, 1 model, and 2 noise levels:
```bash
.venv/bin/python scripts/run_rq2.py \
  --preset experiment/quick_smoke.yaml \
  --models SFF_OD \
  --datasets 14_glass \
  --stressor irrelevant_features \
  --noise-levels 0.0 0.25 \
  --n-splits 2 \
  --no-figures
```

### 2. Paper Preset Modes (`paper_rq1_to_rq6.yaml`)
Execute the full multi-stressor suite across the 19 selected datasets or the complete 47 classical datasets:
```bash
# Curated 19 ADBench classical datasets across all 3 stressors
.venv/bin/python scripts/run_rq2.py --preset experiment/paper_rq1_to_rq6.yaml --run-name rq2_selected_19

# Complete 47 ADBench classical datasets across all 3 stressors
.venv/bin/python scripts/run_rq2.py --preset experiment/paper_rq1_to_rq6.yaml --run-name rq2_all_47
```

### 3. Focused Single Stressor & Noise Level Overrides
Isolate one specific noise stressor or customize the evaluation grid via CLI:
```bash
# Evaluate only irrelevant noise features with custom noise ratios
.venv/bin/python scripts/run_rq2.py \
  --preset experiment/paper_rq1_to_rq6.yaml \
  --run-name rq2_selected_19 \
  --stressor irrelevant_features \
  --noise-levels 0.0 0.10 0.25 0.50

# Evaluate duplicate features collinearity stress
.venv/bin/python scripts/run_rq2.py \
  --preset experiment/paper_rq1_to_rq6.yaml \
  --run-name rq2_selected_19 \
  --stressor duplicate_features \
  --noise-levels 1 2 4

# Evaluate training contamination resilience
.venv/bin/python scripts/run_rq2.py \
  --preset experiment/paper_rq1_to_rq6.yaml \
  --run-name rq2_selected_19 \
  --stressor label_contamination \
  --noise-levels 0.0 0.05 0.10 0.15 0.20
```

### 4. SFF-OD Evolution Robustness Modes (`--evolution`)
Benchmark the resilience of the 4 SFF-OD evolution variants under noise stress. In generated figures, each SFF-OD variant is automatically rendered with its distinct canonical color:
- **`SFF_OD`** (v1.0): Canonical Emerald Green (`#15803d`, circle marker)
- **`SFF_OD_v1_2`** (v1.2): Royal Blue (`#2563eb`, triangle up marker)
- **`SFF_OD_v2`** (v2.0): Vivid Purple (`#9333ea`, diamond marker)
- **`SFF_OD_v2_2`** (v2.2): Vivid Orange (`#ea580c`, triangle down marker)

```bash
# Evaluate all 4 SFF-OD evolution variants under irrelevant noise features
.venv/bin/python scripts/run_rq2.py \
  --preset experiment/paper_rq1_to_rq6.yaml \
  --run-name rq2_selected_19 \
  --evolution all \
  --models SFF_OD SFF_OD_v1_2 SFF_OD_v2 SFF_OD_v2_2 \
  --stressor irrelevant_features

# Quick smoke test comparing all evolution models under contamination
.venv/bin/python scripts/run_rq2.py \
  --preset experiment/quick_smoke.yaml \
  --evolution all \
  --models SFF_OD SFF_OD_v1_2 SFF_OD_v2 SFF_OD_v2_2 \
  --datasets 14_glass \
  --stressor label_contamination \
  --noise-levels 0.0 0.10 \
  --n-splits 2
```

---

## CLI Parameter Reference (`scripts/run_rq2.py`)

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `--config-root` | `configs` | Root directory containing configuration YAMLs. |
| `--preset` | `experiment/paper_rq1_to_rq6.yaml` | Experiment preset YAML relative to `--config-root`. |
| `--run-name` | `rq2_robustness` | Sub-run preset key (`rq2_selected_19`, `rq2_all_47`, `rq2_robustness`). |
| `--stressor` | `None` | Filter execution to a single stressor (`irrelevant_features`, `duplicate_features`, `label_contamination`). Default: run all configured stressors. |
| `--noise-levels` | `None` | Override noise ratios/factors for the selected stressor (e.g. `0.0 0.10 0.25 0.50` or `1 2 4`). |
| `--evolution` | `None` | Inject SFF-OD evolution models into the benchmark roster (`sff_v1_2`, `sff_v2`, `sff_v2_2`, or `all`). |
| `--models` | `None` | Filter to specific configured model names (e.g. `SFF_OD DVM_AD KNFST`). |
| `--datasets` | `None` | Filter to specific dataset stems (e.g. `2_annthyroid 14_glass`). |
| `--hardware` | `None` | Hardware profile (`auto`, `cpu_dev`, `mac_m4_mps`, `rtx3090_cuda`). |
| `--scaler` | `None` | Preprocessing scaler (`StandardScaler`, `RobustScaler`, `MinMaxScaler`). |
| `--nu` | `0.1` (from config) | Quantile calibration parameter $\nu \in (0, 1)$ computed on nominal training scores. |
| `--n-splits` | `5` (from config) | Number of stratified CV folds (`>= 2`). |
| `--seeds` | `42..46` (from config) | Stochastic model evaluation seeds. |
| `--max-samples` | from preset | Sample cap per dataset (`> 0`), or `0` for full datasets. |
| `--run-id` | UTC `YYYYMMDD_HHMMSS` | Custom run identifier for output and log directories. |
| `--output-dir` | `outputs` | Base output directory (`{output-dir}/RQ2/{run_id}/{stressor}/`). |
| `--log-dir` | `logs` | Directory for execution logs (`rq2_{run_id}.log`). |
| `--snapshot` | `logs/progress_state.json` | JSON snapshot path watched by Terminal 2 dashboard. |
| `--no-figures` | `False` | Skip exporting PNG degradation curves and high-stress CD bar charts. |
| `--no-archive` | `False` | Skip archiving `progress_state.json` into the run output root. |
| `--fail-fast` | `False` | Abort immediately on the first failed unit instead of continuing. |

---

## RQ2 Output Directory Hierarchy (`outputs/RQ2/{run_id}/{stressor}`)

RQ2 organizes experimental outputs by `run_id` first, grouping all evaluated stressors of that run cleanly underneath:

```text
outputs/RQ2/{run_id}/
├── progress_state.json                                # Archived final dashboard state
├── irrelevant_features/
│   ├── folds/
│   │   ├── SFF_OD_rq2_experiment.csv                  # Raw per-(dataset, noise_level, fold, seed) metrics
│   │   ├── DVM_AD_rq2_experiment.csv
│   │   └── ...
│   └── statistic/
│       ├── run_setup.json                             # Experiment configuration metadata
│       ├── irrelevant_features_noise_summary.csv      # Mean & std metrics per (model, noise_level) across datasets
│       ├── irrelevant_features_degradation_summary.csv# Performance delta & retention rate relative to baseline
│       ├── statistical_tests.csv                      # Friedman & Nemenyi CD tests at maximum noise stress
│       ├── statistical_tests.json                     # Structured test results and pairwise comparisons
│       └── figures/
│           ├── irrelevant_features_aucpr_degradation.png    # Multi-model degradation curve (AUCPR)
│           ├── irrelevant_features_aucroc_degradation.png   # Multi-model degradation curve (AUCROC)
│           ├── irrelevant_features_f1_degradation.png       # Multi-model degradation curve (F1)
│           ├── irrelevant_features_aucpr_heatmap.png        # Performance heatmap (Oy: Models, Ox: Noise Ratio)
│           ├── irrelevant_features_aucroc_heatmap.png       # Performance heatmap (Oy: Models, Ox: Noise Ratio)
│           ├── irrelevant_features_f1_heatmap.png           # Performance heatmap (Oy: Models, Ox: Noise Ratio)
│           └── high_stress_cd_irrelevant_features_aucpr.png # Demsar Critical Difference diagram at max noise stress
├── duplicate_features/
│   └── ...
└── label_contamination/
    └── ...
```

**Key Metric Summaries & Retention Rates:**
- **Noise Summary (`*_noise_summary.csv`)**: Averages AUCPR, AUCROC, F1, MCC, accuracy, and runtime across datasets for each noise level.
- **Degradation Summary (`*_degradation_summary.csv`)**: Computes metric delta ($\Delta = \text{metric}_{\text{noise}} - \text{metric}_{\text{baseline}}$) and retention rate ($\text{Retention} = \frac{\text{metric}_{\text{noise}}}{\text{metric}_{\text{baseline}}}$) relative to uncorrupted data ($\text{noise} = 0$).
- **High-Stress Statistical Evaluation**: Friedman and Nemenyi tests evaluate model rankings at the highest noise stress level to assess whether SFF-OD maintains statistically significant superiority when data is corrupted.

---

## Combining Separate Model Runs (`combine_rq1_runs.py` & `combine_rq2_runs.py`)

When classical/spectral models and deep learning models are executed in separate runs (for example, CPU vs. GPU machines), merge them into a unified benchmark directory without modifying the original source directories.

### Combining RQ2 Stressor Runs (`scripts/combine_rq2_runs.py`)

Provide the source RQ2 run (or direct stressor) directories via `--run-dirs`; all discovered stressors are combined automatically under `<output-dir>/<stressor>/`:

```bash
.venv/bin/python scripts/combine_rq2_runs.py \
  --run-dirs outputs/RQ2/47datasets outputs/RQ2/47datasets-deepmodels \
  --output-dir outputs/RQ2/combined
```

Useful options:
- `--reference-model SFF_OD`: Reference detector for Holm-Wilcoxon pairwise tests (default: `SFF_OD`).
- `--metrics aucroc aucpr f1`: Metrics evaluated in high-stress statistical tests (default: `aucroc aucpr f1`).
- `--stat-noise-level`: Override the noise level used for high-stress statistical tests (default: maximum evaluated noise level).
- `--common-datasets-only`: Restrict noise-level summaries and degradation curves strictly to datasets where every model succeeded (statistical tests always use the common dataset intersection across all models so no model is dropped).
- `--no-figures`: Skip rendering PNG degradation curves, heatmaps, and high-stress CD diagrams.

---

## Clean RQ3 Synthetic Archetype Modes (`scripts/run_rq3.py` & `scripts/generate_synthetic.py`)

RQ3 diagnoses detector behavior across four controlled anomaly generation mechanisms:
1. **Global (`global`)**: Uniform outliers sampled outside normal support bounds with margin `global_margin`.
2. **Cluster (`cluster`)**: GMM-based shifted cluster anomalies scaled by `alpha_cluster`.
3. **Local (`local`)**: Local covariance-perturbed anomalies around GMM components scaled by `alpha_local`.
4. **Dependency (`dependency`)**: Multivariate dependency-breaking anomalies (e.g., `gaussian_copula` correlation inversion).

### 1. Generate Synthetic Datasets (`scripts/generate_synthetic.py`)

```bash
# Generate all 47 datasets x 4 archetypes cleanly and verify finite shapes/labels
.venv/bin/python scripts/generate_synthetic.py --config configs/adbench/synthetic.yaml --all --clean --verify
```

Key flags: `--source-root`, `--source-subdir`, `--output-dir`, `--datasets`, `--scenarios`, `--seed`, `--max-samples`, `--workers`, `--overwrite`, `--clean`, `--verify`.

### 2. Run RQ3 Benchmark (`scripts/run_rq3.py`)

```bash
# Full RQ3 preset with Shortest-Job-First dataset ordering and checkpoint resume
.venv/bin/python scripts/run_rq3.py \
  --preset experiment/paper_rq1_to_rq6.yaml \
  --run-name rq3_all_47 \
  --order sjf \
  --resume

# Focus on specific archetypes and SFF-OD evolutions
.venv/bin/python scripts/run_rq3.py \
  --preset experiment/paper_rq1_to_rq6.yaml \
  --run-name rq3_all_47 \
  --archetype global dependency \
  --evolution all \
  --models SFF_OD SFF_OD_v1_2 SFF_OD_v2 SFF_OD_v2_2
```

Additional RQ3-specific flags:
- `--archetype`: Filter to one or more of `global`, `cluster`, `local`, `dependency`.
- `--order`: `"default"` (pool order) or `"sjf"` (Shortest-Job-First by sample count).
- `--max-batched-models`: Override parallel CUDA deep-model batching width; `--no-cuda-graphs` disables CUDA Graph capture.
- `--resume`: Fast-skip already-completed units from `checkpoints/<archetype>_units.jsonl`.

### 3. Combine RQ3 Runs (`scripts/combine_rq3_runs.py`)

```bash
.venv/bin/python scripts/combine_rq3_runs.py \
  --run-dirs outputs/RQ3/rq3_cpu outputs/RQ3/rq3_gpu \
  --output-dir outputs/RQ3/combined \
  --reference-model SFF_OD
```

Outputs are organized under `outputs/RQ3/<run_id>/`:
- Per-archetype folders (`global/`, `cluster/`, `local/`, `dependency/`) containing `folds/`, `statistic/models_{kfold,total}_summary.csv`, `statistical_tests.{csv,json}`, and `statistic/figures/`.
- Unified `summary/` containing `archetype_model_summary.csv`, `cross_archetype_ranking.csv`, and `summary/figures/` (radar, grouped bars, heatmap, and 2×2 CD grids).

---

## Clean RQ4 Efficiency & Scalability Modes (`scripts/run_rq4.py` & `scripts/combine_rq4_runs.py`)

RQ4 evaluates computational efficiency and memory scaling across two dedicated modes:
- **RQ4A (`dataset_efficiency`)**: Multi-dataset runtime, throughput, and memory profiling across 19 or 47 ADBench Classical datasets (capped at `N <= 10,000`, `5` folds × `5` timing repeats + `1` warmup pass).
- **RQ4B (`donors_ladder`)**: Sample-size scaling ladder on `11_donors` (`10k, 25k, 50k, 100k, ..., 500k`) measuring empirical power-law exponents $\hat{\alpha}$ ($T(N) \propto N^{\hat{\alpha}}$) and OOM/timeout breakdown points.

### 1. Run RQ4 Benchmarks (`scripts/run_rq4.py`)

```bash
# RQ4A: 47 datasets efficiency benchmark (N <= 10k)
.venv/bin/python scripts/run_rq4.py \
  --preset experiment/paper_rq1_to_rq6.yaml \
  --run-name rq4_efficiency_47 \
  --host-tag local_workstation \
  --resume

# RQ4B: 11_donors scalability ladder (10k to 500k)
.venv/bin/python scripts/run_rq4.py \
  --preset experiment/paper_rq1_to_rq6.yaml \
  --run-name rq4_scalability_donors \
  --sample-sizes 10000 25000 50000 100000 250000 500000 \
  --host-tag local_workstation \
  --resume
```

Key RQ4 flags:
- `--mode`: Override `dataset_efficiency` or `donors_ladder`.
- `--timing-repeats`, `--warmup-runs`: Control timed repeat count (default `5`) and untimed warmup passes (default `1`).
- `--fit-timeout-sec`, `--predict-timeout-sec`, `--no-skip-larger-on-failure`: Per-unit timeout guards (`0` disables) and automatic skip of larger $N$ after OOM/TIMEOUT.
- `--isolate-subprocess` / `--no-isolate-subprocess`, `--isolate-min-samples`, `--heap-drift-recycle-mb`: Subprocess isolation and post-GC heap-drift worker recycling.
- `--model-threads`, `--max-cpu-workers`, `--parallel-max-samples`, `--skip-calibration`, `--no-concurrent-gpu-lane`: Adaptive Hybrid CPU/GPU scheduling controls.
- `--uncap-knfst`: Remove the default `max_train_size=3000` cap on `KNFST` to profile full $O(N^2)$ scaling.
- `--host-tag`: Explicit hardware identifier recorded on every unit for cross-host calibration.

### 2. Combine RQ4 Shards (`scripts/combine_rq4_runs.py`)

```bash
.venv/bin/python scripts/combine_rq4_runs.py \
  --rq4a-runs outputs/RQ4/RQ4_47datasets_machinemodels outputs/RQ4/RQ4_47datasets_evolutions outputs/RQ4/RQ4_47datasets_deepmodels \
  --output-dir outputs/RQ4/47datasets_all_evo \
  --reference-model SFF_OD
```

Pass `--rq4b-runs` alongside `--rq4a-runs` to produce a unified gallery under `<output-dir>/figures/`.

### 3. RQ4 Outputs & Paper-Aligned Figures

Under `<output-dir>/rq4a_efficiency/statistic/` (and `rq4b_scalability/statistic/` when RQ4B runs are included):
- **CSV summaries**: `rq4a_dataset_model_summary.csv`, `rq4a_model_efficiency_summary.csv`, `rq4b_donors_scale_summary.csv`, `rq4b_scaling_exponents.csv`, `rq4_cross_host_calibration.csv`, `parallel_calibration.json`.
- **Protocol disclosure**: `rq4_environment_protocol.md` (host hardware, library versions, execution policy, and cross-host calibration summary).
- **Publication PNG & PDF figures** (highlighting `SFF_OD` / `SFF*` in green `#15803d` against neutral grayscale baselines):
  - `rq4a_time_comparison_vs_sff.{png,pdf}` — Train/inference throughput + relative train time ratio (`SFF_OD = 1.0x`)
  - `rq4a_memory_comparison_vs_sff.{png,pdf}` — Peak RSS & memory spike + relative peak memory ratio (`SFF_OD = 1.0x`)
  - `rq4a_memory_spike_comparison_vs_sff.{png,pdf}` — Relative net memory spike ratio (`SFF_OD = 1.0x`)
  - `rq4a_accuracy_efficiency_pareto.{png,pdf}` — AUCROC / AUCPR vs. total latency Pareto frontier
  - `rq4a_time_distribution_47datasets.{png,pdf}` — Per-model train/inference runtime boxplots across datasets
  - `rq4a_memory_distribution_47datasets.{png,pdf}` — Peak RSS boxplots + 3-phase (Loading/Fit/Predict) net memory spike breakdown
  - `rq4b_temporal_scaling_curves.{png,pdf}`, `rq4b_temporal_scaling_lightweight.{png,pdf}`, `rq4b_memory_scaling_curves.{png,pdf}`, `rq4b_scale_resilience_curves.{png,pdf}` (when RQ4B multi-size runs are present)



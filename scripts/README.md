# Experiment Scripts & Execution Guide

This directory contains composable CLI runners and observability tools for the SFF-OD benchmark suite.

## Available Scripts

| Script | Purpose |
| :--- | :--- |
| `scripts/run_rq1.py` | Run the **RQ1 Effectiveness Benchmark** (leak-free K-fold CV, multi-seed evaluation, `(1 - nu)` quantile calibration, Friedman/Nemenyi/Holm-Wilcoxon tests, statistical plots, and Terminal 1 logs). |
| `scripts/run_rq2.py` | Run the **RQ2 Robustness Benchmark** (noise stress tests: irrelevant features, duplicate features, and training label contamination across noise ratios; degradation curves, retention rates, and high-stress Friedman/Nemenyi tests). |
| `scripts/regenerate_figures.py` | **Standalone figure generator** to re-render publication-quality figures (degradation curves, heatmaps, CD diagrams, score boxplots) into `new-figures/` from existing output directories without refitting models. |
| `scripts/run_dashboard.py` | Launch **Terminal 2 Live Rich Dashboard** showing overall completion, per-model success %, dataset progress, and `SFF_OD` vs. best baseline comparisons configured via `configs/external/dashboard.yaml`. |
| `scripts/run_windows_experiment.cmd` / `.ps1` | **Windows one-click runner** with automatic UTF-8 console, PyTorch `expandable_segments:True` allocator, and `nvidia_cuda_6gb` profile for 6GB VRAM cards. |
| `scripts/preview_observability.py` | Simulate a fast Terminal 1 run without fitting real models (useful for testing logging formatting and dashboard layout). |
| `scripts/generate_synthetic.py` | Generate synthetic tabular benchmark datasets for robustness/scalability experiments. |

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

## Standalone Figure Re-generation (`scripts/regenerate_figures.py`)

When styling, colors, colormaps, axis scaling, or CD diagrams need refinement, use `scripts/regenerate_figures.py` to re-render publication-quality figures directly from existing output CSVs and JSONs **without re-running model training or statistical tests**.

### Key Figure Capabilities:
1. **Clean Degradation Curves**:
   - Standard deviation shading bands are omitted so lines and markers remain crisp, distinct, and uncluttered.
   - **Dynamic Oy (Y-axis) Scaling**: Automatically spans $[ \max(0, \text{min} - 5\%), \min(1, \text{max} + 5\%) ]$ across all evaluated models and noise levels, fully utilizing vertical canvas space instead of squishing curves into $[0, 1]$.
   - **Categorical Ox (X-axis) Spacing**: Formats ratios as clean percentages (`0%`, `1%`, `5%`, `10%`, `25%`, `50%`) and duplicate factors as multipliers (`1×`, `2×`...). Discrete equidistant columns prevent tick label collisions (e.g., `0.00` and `0.01`).
2. **Performance Heatmaps**:
   - **Oy**: Models (sorted with top-performing models at the top).
   - **Ox**: Noise ratios or stress levels.
   - **Colormap**: `RdYlGn` (Green = High performance, Yellow = Medium, Red = Low performance).
   - Contrast-aware numeric annotations inside each cell (white text on dark green/red, black on yellow).
3. **True Demsar Critical Difference (CD) Diagrams**:
   - Replicates the publication-quality Demšar layout: rank axis, best half on the right, worst half on the left, drop lines, Nemenyi critical difference indicator bar, and horizontal clique bars linking non-significantly different models.
4. **Target Directory (`new-figures/`)**:
   - By default, newly generated figures are placed in `<run-dir>/[<stressor>/]new-figures/`, leaving existing experiment artifacts untouched.

### Usage Examples:

```bash
# Re-generate all figures for an RQ2 run (processes all stressors found in the run)
.venv/bin/python scripts/regenerate_figures.py --rq RQ2 --run-dir outputs/RQ2/20261123_113056

# Re-generate figures for a single isolated stressor folder
.venv/bin/python scripts/regenerate_figures.py --rq RQ2 --run-dir outputs/RQ2/20261123_113056/irrelevant_features

# Re-generate figures and redirect them to a custom output directory
.venv/bin/python scripts/regenerate_figures.py --rq RQ2 --run-dir outputs/RQ2/20261123_113056 --figures-dir custom_paper_figures/

# Re-generate figures for an RQ1 run (Demsar CD diagrams & score boxplots)
.venv/bin/python scripts/regenerate_figures.py --rq RQ1 --run-dir outputs/RQ1/20261119_120900
```

